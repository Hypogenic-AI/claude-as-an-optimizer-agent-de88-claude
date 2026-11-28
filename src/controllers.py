"""Controllers: frozen, rule-based, random, and the Claude Code CLI agent.
Each returns {"action": str, "ops": [op dicts], "tools_used": [...], ...} at a decision point."""
import json, os, random, re, subprocess, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def action_name(ops):
    if not ops:
        return "continue"
    return ops[0]["op"] if len(ops) == 1 else "compound"


class Frozen:
    backend = "frozen"
    def decide(self, di, rep, tr):
        return dict(action="continue", ops=[], rationale="frozen: keep planned recipe")


class Rule:
    """Reduce-LR-on-plateau + rollback-on-spike + fixed-point decay start + EMA finish if better."""
    backend = "rule"
    def __init__(self):
        self.decayed = False
    def decide(self, di, rep, tr):
        vals = [v["val"] for v in rep["val_history"]]
        ops, why = [], []
        if len(vals) >= 2 and vals[-1] > min(vals[:-1]) + 0.03:
            best = int(np.argmin(vals[:-1]))
            ops += [dict(op="rollback", to_decision=best), dict(op="set_lr", lr_mult=0.5)]; why.append("spike->rollback")
        elif len(vals) >= 2 and (vals[-2] - vals[-1]) / vals[-2] < 0.01 and rep["progress"] < 0.6:
            ops.append(dict(op="set_lr", lr_mult=0.7)); why.append("plateau->lr*0.7")
        if rep["progress"] >= 0.6 and not self.decayed and rep["current_recipe"]["decay_start"] > rep["progress"]:
            ops.append(dict(op="start_decay", at_fraction="now", shape="linear", min_lr_ratio=0.0)); why.append("fixed-point decay at 60%")
            self.decayed = True
        if rep["progress"] >= 0.85:
            e = tr.tool_ema_eval()
            if e is not None and e < vals[-1]:
                ops.append(dict(op="set_final_weights", mode="ema")); why.append("ema better")
        return dict(action=action_name(ops), ops=ops, rationale="; ".join(why) or "no rule fired",
                    tools_used=["ema_eval"] if rep["progress"] >= 0.85 else [])


class Random:
    backend = "random"
    def __init__(self, seed):
        self.rng = random.Random(10_000 + seed)
    def decide(self, di, rep, tr):
        if self.rng.random() < 0.5:
            return dict(action="continue", ops=[], rationale="random: continue")
        choice = self.rng.choice(["lr", "decay", "wd", "clip", "ema"])
        op = {"lr": dict(op="set_lr", lr_mult=self.rng.choice([0.5, 0.7, 1.4, 2.0])),
              "decay": dict(op="start_decay", at_fraction="now", shape=self.rng.choice(["linear", "cosine", "sqrt"]), min_lr_ratio=0.0),
              "wd": dict(op="set_wd", value=self.rng.choice([0.0, 0.05, 0.1, 0.2])),
              "clip": dict(op="set_clip", value=self.rng.choice([0.5, 1.0, 0.0])),
              "ema": dict(op="set_final_weights", mode="ema")}[choice]
        return dict(action=action_name([op]), ops=[op], rationale="random action")


ACTIONS_DOC = """ACTIONS (return a list of ops; an empty list means "continue the planned recipe"; several ops = a compound action):
  {"op":"set_lr","peak_lr":<float>} or {"op":"set_lr","lr_mult":<float>}   # changes the peak LR of the schedule (applies immediately)
  {"op":"start_decay","at_fraction":<float in (0,1)> or "now","shape":"linear"|"cosine"|"sqrt","min_lr_ratio":<0..1>}
        # WSD decay start as a fraction of the TOTAL token budget; "now" decays from the current LR to min at the end of budget
  {"op":"set_wd","value":<float>}          # AdamW weight decay on matrices
  {"op":"set_clip","value":<float>}        # grad-norm clip (0 = off)
  {"op":"set_batch","batch_mult":1|2|4}    # gradient accumulation multiplier (tokens/step x mult; fewer optimizer steps)
  {"op":"set_beta2","beta2":<float>}
  {"op":"rollback","to_decision":<int>}    # restore weights+optimizer from snapshot taken at that decision (only rollback_ok ones); tokens already spent stay spent
  {"op":"set_final_weights","mode":"last"|"ema"|"avg_last_k","k":<int>}  # which weights are scored at the end of budget (EMA ~250-step horizon; avg_last_k averages current weights with the last k decision snapshots)"""

TOOLS_DOC = """EVIDENCE TOOLS (optional, used BEFORE you commit to an action; you then get the results and decide):
  {"tool":"branch_probe","steps":<20..300>,"configs":[<config>, ...up to 2]}
      Branches from the current weights/optimizer, trains each config for `steps` steps on the SAME upcoming data, and reports
      validation loss. A config is a dict with any of: peak_lr, lr_mult, at_fraction/"now"+shape+min_lr_ratio, wd, clip, batch_mult, beta2
      ({} = control: the current recipe). COST: every probe step consumes 32,768 tokens of the shared budget
      (e.g. 2 configs x 150 steps = 9.8M tokens = 3.3% of budget), which shortens the remaining main run.
      Note: short probes favour LR decreases (immediate loss drop); compare against the {} control and think about the
      full remaining horizon (an LR cut now gives a quick gain that a later decay would give anyway).
  {"tool":"ema_eval"}            # free: val loss of the EMA weights
  {"tool":"avg_eval","k":<int>}  # free: val loss of the average of current weights and the last k snapshots"""

# Same as TOOLS_DOC without the branch_probe entry (shown only when --probe_min_frac blocks probes at a decision point)
TOOLS_DOC_NOPROBE = TOOLS_DOC.split('  {"tool":"branch_probe"')[0] + '  {"tool":"ema_eval"}' + TOOLS_DOC.split('  {"tool":"ema_eval"}')[1]


class Claude:
    backend = "claude_cli"

    def __init__(self, args):
        self.model = args.model
        self.variant = args.variant
        self.tools_on = self.variant not in ("notools",)
        self.memory_on = self.variant not in ("stateless",)
        self.pilot_on = False  # 6.5M-token pilot table from attempt 1 is not representative at 300M; disabled
        self.memory = []
        self.calls_log = os.path.join(ROOT, "results/agent_raw", f"{args.arm}_{args.arch}_s{args.seed}.jsonl")
        os.makedirs(os.path.dirname(self.calls_log), exist_ok=True)
        if os.path.exists(self.calls_log):
            os.remove(self.calls_log)
        self.pilot = None
        self.cadence = args.cadence
        self.dec_points = None  # set by the harness (includes any --extra_decision_fracs)
        self.lr_prior_on = bool(getattr(args, "lr_prior", False))
        self.probe_min_frac = float(getattr(args, "probe_min_frac", 0.0) or 0.0)
        self.uw_fix = bool(getattr(args, "uw_fix", False))
        self.tmp = tempfile.mkdtemp(prefix="claude_agent_")

    def _call(self, prompt):
        t0 = time.time()
        for attempt in range(3):
            try:
                r = subprocess.run(["claude", "-p", prompt, "--output-format", "json", "--model", self.model],
                                   capture_output=True, text=True, timeout=400, cwd=self.tmp)
                out = json.loads(r.stdout)
                txt = out.get("result", "")
                u = out.get("usage", {})
                tok = sum(int(u.get(k, 0) or 0) for k in ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"])
                m = re.search(r"\{.*\}", txt, re.S)
                js = json.loads(m.group(0))
                with open(self.calls_log, "a") as f:
                    f.write(json.dumps(dict(prompt_chars=len(prompt), response=txt, usage=u, cost=out.get("total_cost_usd"))) + "\n")
                return js, tok, time.time() - t0
            except Exception as e:  # noqa
                err = repr(e)[:300]
                with open(self.calls_log, "a") as f:
                    f.write(json.dumps(dict(error=err, stdout=(r.stdout[:500] if 'r' in dir() else None))) + "\n")
                time.sleep(3)
        return None, 0, time.time() - t0

    def set_decision_points(self, pts):
        self.dec_points = list(pts)

    def _schedule_text(self):
        regular = [(i + 1) * self.cadence for i in range(int(round(1 / self.cadence)) - 1)]
        pts = self.dec_points or regular
        extra = [x for x in pts if all(abs(x - r) > 1e-6 for r in regular)]
        txt = f"{len(pts)} decision points (every {int(self.cadence*100)}% of the budget"
        early = [x for x in extra if x < 0.5]
        late = [x for x in extra if x >= 0.5]
        if early:
            txt += ", plus an extra early point at " + ", ".join(f"{x*100:g}%" for x in early) + " of the budget, right after warmup"
        if late:
            txt += ", plus a late finalization point at " + ", ".join(f"{x*100:g}%" for x in late) + " of the budget"
        return txt + ")"

    def _lr_prior_text(self):
        import glob
        rows = []
        for f in sorted(glob.glob(os.path.join(ROOT, "results/archive_6M/runs/adamw_*_lr*_gpt2_small_s0.json"))):
            d = json.load(open(f))
            sched = "wsd(linear decay over last 40% to 0)" if "_wsd_" in os.path.basename(f) else "cosine(to 0.1x)"
            rows.append(dict(schedule=sched, peak_lr=d["start_recipe"]["peak_lr"], final_val_loss=d["val_loss"]))
        rows.sort(key=lambda r: (r["schedule"], r["peak_lr"]))
        return (
            "PRIOR EVIDENCE (not from this run; use your own judgement on how much weight it deserves):\n"
            "(a) The transferred peak LR 6e-4 was tuned for ~0.5M tokens/step over ~10B tokens. This run uses 32K tokens/step "
            "(16x smaller batch) and a ~33x shorter horizon. Common small-batch practice for 124M-parameter AdamW models trained "
            "for a few hundred million tokens uses peak LRs of roughly 1e-3 to 3e-3; the right value for this run is not known.\n"
            "(b) An archived, very short sweep from an earlier pilot of this project (GPT-2 small, same data, seed 0, complete runs of "
            "only 6.5M tokens = 400 steps at 16K tokens/step, 20-step warmup; final validation loss was still ~6.3-6.9, i.e. very "
            "early training). Final validation loss by peak LR:\n" + json.dumps(rows) + "\n"
            "Caveat: this is short-horizon, different-batch evidence from a regime dominated by early-training dynamics; it may "
            "not reflect the best LR over 300M tokens (in either direction).\n"
            "(c) Mechanics: warmup (200 steps) has already ended at the first decision point; set_lr changes the peak LR immediately "
            "(the constant phase then runs at the new value, and any planned decay starts from it). start_decay's min_lr_ratio may be "
            "set to 0. A branch_probe can compare candidate peak LRs (e.g. {} control vs {\"peak_lr\": x}) on the same upcoming data, "
            "at the token cost stated in the EVIDENCE TOOLS section; remember short probes measure only the next few hundred steps."
        )

    def _probe_blocked(self, rep):
        return self.probe_min_frac > 0 and rep.get("progress", 1.0) < self.probe_min_frac

    def _probe_availability_text(self):
        nxt = [x for x in (self.dec_points or []) if x >= self.probe_min_frac - 1e-9]
        where = f"the {nxt[0]*100:g}% decision point" if nxt else f"{self.probe_min_frac*100:g}% of the budget"
        return ("PROBE AVAILABILITY: branch_probe is not available at this decision point; look-ahead probes become available from "
                f"{where} onward, because probes of a few hundred constant-LR steps right after warmup systematically favour "
                "lower peak LRs and do not predict end-of-run loss at this horizon.")

    def _final_review_text(self, fr):
        return (
            "FINALIZATION DECISION (this is your LAST decision point; it is the last chance to change the outcome).\n"
            f"About {fr['remaining_main_steps']} optimizer steps ({fr['remaining_tokens']:,} tokens, {100*(1-fr['progress']):.1f}% of the budget) remain. "
            "Branch probes are no longer available (insufficient budget). The following forward-only evaluations were run for free "
            "just now on the decision validation split (no training tokens):\n" + json.dumps(fr) + "\n"
            "How to read them: val_current_weights = the weights right now. val_ema_weights = the EMA weights (beta 0.98 every 5 steps, "
            "~250-step horizon). avg_current_with_prev_k_snapshots = current weights averaged with the k decision snapshots before this one; "
            "set_final_weights {\"mode\":\"avg_last_k\",\"k\":k} would score the END-of-budget weights averaged with the k most recent "
            "snapshots (the most recent being the one taken now). Training continues for the remaining steps whatever you choose, so the "
            "end-of-budget weights will differ from the current ones; weigh how much the remaining anneal is still expected to improve them.\n"
            "Levers available now:\n"
            "  - set_final_weights (mode last / ema / avg_last_k) selects WHICH weights are scored at the end of the budget.\n"
            "  - start_decay with at_fraction \"now\" re-anchors the remaining anneal: it decays from the CURRENT LR over the remaining "
            "steps to min_lr_ratio x current LR (min_lr_ratio may be 0), with the shape you choose.\n"
            "  - \"continue\" (an empty ops list) is a valid choice if you judge that neither helps."
        )

    def _prompt(self, rep, tool_results=None):
        rep = dict(rep)
        fr = rep.pop("final_review", None)
        parts = [
            "You are the optimization controller for a running GPT-style language-model pretraining job. You make the in-training "
            "decisions a careful practitioner would make. Objective: the LOWEST POSSIBLE held-out loss at the END of a fixed token "
            "budget (every token processed counts, including probes and work discarded by rollbacks). You will be called at "
            f"{self._schedule_text()}.",
            "SETUP: model " + ("GPT-2 small (124M, LayerNorm/GELU)" if "gpt2" in rep.get("arch", "gpt2") else "Llama-style 124M (RoPE/RMSNorm/SwiGLU/QK-norm)") +
            ", FineWeb, context 1024, 32 seqs x 1024 tokens per step, AdamW(beta1=0.9), bf16. Budget = 9156 steps worth of tokens (300M). "
            "Warmup is 200 steps. The schedule is warmup -> constant peak LR -> decay (from decay_start, as a fraction of total budget) to "
            "min_lr_ratio*peak at the end of the budget.",
            "IMPORTANT CONTEXT: the starting recipe was TRANSFERRED from a much longer run at a different budget (the standard nanoGPT GPT-2 "
            "124M recipe for ~10B tokens at 0.5M tokens/step: peak LR 6e-4, wd 0.1, decay only in the last 10%). It was not tuned for this 300M-token, "
            "32K-tokens/step budget and may be miscalibrated (LR, decay timing/length, weight decay, final-weight choice). Leaving it unchanged is itself a decision with consequences; so is changing it. Choose whatever you "
            "expect to give the lowest final loss. You may change things at any decision point, and you can revisit later.",
            ACTIONS_DOC,
            "Separate, independently motivated changes may be issued at separate decision points, so that the effect of each can be "
            "attributed in the validation history; combining several ops in one decision is also allowed.",
        ]
        if self.tools_on and tool_results is None:
            parts.append(TOOLS_DOC_NOPROBE if self._probe_blocked(rep) else TOOLS_DOC)
        if self._probe_blocked(rep):
            parts.append(self._probe_availability_text())
        if self.lr_prior_on:
            parts.append(self._lr_prior_text())
        if self.pilot is not None:
            parts.append("PILOT TABLE (prior evidence, NOT from this run): complete short runs at 25% of this budget (100 steps, different seed), "
                         "warmup 20, WSD with linear decay over the last 40% to 0. Final validation loss by peak LR:\n" + json.dumps(self.pilot))
        if self.memory_on and self.memory:
            parts.append("YOUR MEMORY (your own previous decisions in THIS run, with hypotheses and evidence; check whether your "
                         "hypotheses were borne out):\n" + json.dumps(self.memory[-12:], indent=0))
        if self.uw_fix:
            parts.append("FIELD NOTE: update_to_weight_ratio_since_last_decision is the relative weight change ||W_now - W_prev|| / ||W_now|| "
                         "since the previous decision (since step 0 at the first decision), measured on the main trajectory, for 5 tensors; "
                         "segment_main_steps and segment_mean_lr describe that segment, and total_over_sqrt_steps / total_over_steps are the "
                         "total divided by sqrt(steps) / steps. It can be compared across tensors and decisions as a gauge of effective step size; "
                         "per-step update/weight ratios around 1e-3 are commonly cited for AdamW pretraining, but this is a heuristic, not a target.")
        parts.append("CURRENT TRAINING STATE (validation split only):\n" + json.dumps(rep))
        if fr is not None:
            parts.append(self._final_review_text(fr))
        if tool_results is not None:
            parts.append("RESULTS OF THE TOOLS YOU REQUESTED AT THIS DECISION POINT:\n" + json.dumps(tool_results) +
                         "\nNow commit to an action (no more tools at this decision point).")
            fmt = '{"hypothesis": "<what you expect and why>", "ops": [ ... ], "rationale": "<short>"}'
        elif self.tools_on:
            fmt = ('{"hypothesis": "<what you expect and why>", "tools": [ ...tool requests, or [] ], "ops": [ ...ops; used only if tools is empty ], '
                   '"rationale": "<short>"}')
        else:
            fmt = '{"hypothesis": "<what you expect and why>", "ops": [ ... ], "rationale": "<short>"}'
        parts.append("Do not use any tools of your own environment (no file reads, no shell). Think it through, then reply with ONLY one JSON object:\n" + fmt)
        return "\n\n".join(parts)

    def load_pilot(self):
        import glob
        for _ in range(60):
            fs = sorted(glob.glob(os.path.join(ROOT, "results/pilot/runs/*.json")))
            if len(fs) >= 4:
                tab = []
                for f in fs:
                    d = json.load(open(f))
                    tab.append(dict(peak_lr=d["start_recipe"]["peak_lr"], val_loss_at_100_steps=d["val_loss"]))
                self.pilot = sorted(tab, key=lambda r: r["peak_lr"])
                return
            time.sleep(5)

    def decide(self, di, rep, tr):
        if self.pilot_on and self.pilot is None:
            self.load_pilot()
        rep = dict(rep); rep["arch"] = tr.arch
        js, tok, wt = self._call(self._prompt(rep))
        tools_used, tool_results = [], None
        if js is None:
            self.backend_err = True
            return dict(action="continue", ops=[], rationale="CLI failure -> continue", agent_tokens=0, agent_error=True)
        if self.tools_on and js.get("tools"):
            tool_results = []
            for t in js["tools"][:3]:
                name = t.get("tool")
                if name == "branch_probe" and not tr.probe_available():
                    # flag-gated (--probe_min_frac): refused like probes past 97%; no tokens charged, not counted in tools_used
                    tool_results.append(dict(tool=name, probe_refused="branch_probe is not available at this decision point (no tokens charged)"))
                    continue
                if name == "branch_probe":
                    tool_results.append(dict(tool=name, results=tr.tool_branch_probe(t.get("configs", [{}]), t.get("steps", 20))))
                elif name == "ema_eval":
                    tool_results.append(dict(tool=name, val_loss=tr.tool_ema_eval()))
                elif name == "avg_eval":
                    tool_results.append(dict(tool=name, k=t.get("k", 2), val_loss=tr.tool_avg_eval(t.get("k", 2))))
                else:
                    continue
                tools_used.append(name)
            rep2 = tr.report(rep["main_step"]); rep2["arch"] = tr.arch
            if "final_review" in rep:
                rep2["final_review"] = rep["final_review"]
            js2, tok2, wt2 = self._call(self._prompt(rep2, tool_results))
            tok += tok2
            if js2 is not None:
                js = js2
        ops = [o for o in (js.get("ops") or []) if isinstance(o, dict) and "op" in o]
        self.memory.append(dict(decision=di, progress=rep["progress"], val=rep["val_history"][-1]["val"] if rep["val_history"] else None,
                                hypothesis=js.get("hypothesis", ""), tools=tool_results, ops=ops))
        return dict(action=action_name(ops), ops=ops, tools_used=tools_used, tool_results=tool_results, agent_tokens=tok,
                    hypothesis=js.get("hypothesis", ""), rationale=js.get("rationale", ""))


def make_controller(a):
    return {"frozen": lambda: Frozen(), "rule": lambda: Rule(), "random": lambda: Random(a.seed), "claude": lambda: Claude(a)}[a.controller]()
