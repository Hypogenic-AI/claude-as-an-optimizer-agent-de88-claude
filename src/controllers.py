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


class Scripted:
    """SMOKE/GATE ONLY (iteration 16 schedule-equivalence gate): returns pre-declared ops {decision_index: [ops]} through the
    normal decision path (step-0 filter, apply_ops, logging). Never used for a scored arm."""
    backend = "scripted"
    def __init__(self, spec):
        self.ops = {int(k): v for k, v in json.loads(spec or "{}").items()}
        self.refused = []
    def note_refused(self, di, ops):
        self.refused.append(dict(decision=di, ops=ops))
    def decide(self, di, rep, tr):
        ops = list(self.ops.get(di, []))
        return dict(action=action_name(ops), ops=ops, rationale="scripted gate ops")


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

# --ema_extra_betas only: the set_final_weights line with the optional EMA beta (other lines of ACTIONS_DOC unchanged)
_SFW_LINE = ACTIONS_DOC.split("\n")[-1]


def actions_doc_with_betas(betas):
    hz = ", ".join(f"beta {b:g} ~{int(round(5 / (1 - b)))}-step horizon" for b in betas)
    line = ('  {"op":"set_final_weights","mode":"last"|"ema"|"avg_last_k","k":<int>,"beta":<float, optional, mode ema only>}  '
            f'# which weights are scored at the end of budget (EMAs are updated every 5 steps; available betas: {hz}; '
            'a missing beta means 0.98; avg_last_k averages current weights with the last k decision snapshots)')
    return ACTIONS_DOC.replace(_SFW_LINE, line)


# Same as TOOLS_DOC without the branch_probe entry (shown only when --probe_min_frac blocks probes at a decision point)
TOOLS_DOC_NOPROBE = TOOLS_DOC.split('  {"tool":"branch_probe"')[0] + '  {"tool":"ema_eval"}' + TOOLS_DOC.split('  {"tool":"ema_eval"}')[1]


class Claude:
    backend = "claude_cli"

    def __init__(self, args):
        self.model = args.model
        self.variant = args.variant
        # generalization study (src/tasks.py): factual task strings; "gpt2_fineweb" (default) = every legacy string unchanged
        import tasks as _tasks
        self.task = _tasks.get(getattr(args, "task", "gpt2_fineweb") or "gpt2_fineweb")
        self.legacy_task = self.task["name"] == "gpt2_fineweb"
        self.tools_on = self.variant not in ("notools",)
        self.memory_on = self.variant not in ("stateless",)
        self.pilot_on = False  # 6.5M-token pilot table from attempt 1 is not representative at 300M; disabled
        self.memory = []
        # generalization study: runs with out_dir != results keep their raw CLI logs under <out_dir>/agent_raw (legacy path otherwise)
        od = getattr(args, "out_dir", "results") or "results"
        raw_dir = os.path.join(ROOT, "results/agent_raw") if od == "results" else os.path.join(ROOT, od, "agent_raw")
        self.calls_log = os.path.join(raw_dir, f"{args.arm}_{args.arch}_s{args.seed}.jsonl")
        os.makedirs(os.path.dirname(self.calls_log), exist_ok=True)
        if os.path.exists(self.calls_log):
            os.remove(self.calls_log)
        self.pilot = None
        self.cadence = args.cadence
        self.dec_points = None  # set by the harness (includes any --extra_decision_fracs)
        self.lr_prior_on = bool(getattr(args, "lr_prior", False))
        # Iteration 14: --lr_prior_v3 <prior_table.json> replaces paragraph (b) (6.5M-token sweep) of the --lr_prior block with a
        # full-budget tuning-seed table + OBJECTIVE sentence + FIELD NOTE. None = off (prompt byte-identical to iteration 12).
        self.lr_prior_v3 = getattr(args, "lr_prior_v3", None)
        self.prior_v3_logged = None
        if self.lr_prior_v3:
            assert self.lr_prior_on, "--lr_prior_v3 replaces paragraph (b) of --lr_prior; pass --lr_prior too"
            self.prior_v3_logged = self._lr_prior_v3_b_text()
        # Iteration 19: --cooldown_opt_prior <prior_table_v5.json> adds one COOLDOWN OPTIMIZER EVIDENCE paragraph (paired branches
        # from identical 60% states on tuning seeds 100-103; every screened candidate incl. C0 and losers). None = prompt byte-identical.
        self.cooldown_opt_prior = getattr(args, "cooldown_opt_prior", None)
        self.cooldown_opt_text = self._cooldown_opt_text() if self.cooldown_opt_prior else None
        # Iteration 15: --lr_ramp_steps N > 0 (harness ramps LR increases over N steps); only the paragraph-(c) mechanics sentence
        # changes. 0 = off (prompt byte-identical).
        self.lr_ramp_steps = int(getattr(args, "lr_ramp_steps", 0) or 0)
        # Iteration 16: --step0_decision (first decision at step 0, before warmup; only set_lr = warmup target). Off = prompt
        # byte-identical to iteration 15.
        self.step0 = bool(getattr(args, "step0_decision", False))
        self.probe_min_frac = float(getattr(args, "probe_min_frac", 0.0) or 0.0)
        self.uw_fix = bool(getattr(args, "uw_fix", False))
        extra = [float(x) for x in (getattr(args, "ema_extra_betas", "") or "").split(",") if x.strip()]
        self.ema_betas = [0.98] + extra if extra else None  # None = legacy prompt (byte-identical)
        self.final_at_end = bool(getattr(args, "final_at_end", False))
        self.tmp = tempfile.mkdtemp(prefix="claude_agent_")
        self.replay = None  # --replay_decisions: logged responses of an earlier run, replayed for all but the last decision
        if getattr(args, "replay_decisions", None):
            self.replay = load_replay(args.replay_decisions, getattr(args, "replay_arm", "claude_agent"), args.arch, args.seed)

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
        if self.step0:  # --step0_decision: the 0.0 point is described separately (not "right after warmup")
            extra = [x for x in extra if x > 1e-9]
            txt += ", plus a first point at step 0, before training starts"
        early = [x for x in extra if x < 0.5]
        late = [x for x in extra if x >= 0.5]
        if early:
            txt += ", plus an extra early point at " + ", ".join(f"{x*100:g}%" for x in early) + " of the budget, right after warmup"
        if late and self.final_at_end and all(x >= 1.0 - 1e-9 for x in late):
            txt += ", plus a finalization point at 100% of the budget, after the last training step"
        elif late:
            txt += ", plus a late finalization point at " + ", ".join(f"{x*100:g}%" for x in late) + " of the budget"
        return txt + ")"

    def _lr_prior_v3_b_text(self):
        """Iteration 14: paragraph (b) of the prior block, built from results/tuning/prior_table.json (src/make_prior_table.py;
        tuning seeds 100-103 only). Parts: (i) per-seed table + per-LR summary, (ii) OBJECTIVE sentence (a true description of
        scoring/interface.md: mean paired per-seed held-out loss; no targets, no values), (iii) FIELD NOTE from the tuning runs.
        No number from the scored seeds 0-5, the test split or the scorer enters it. No action is prescribed."""
        p = self.lr_prior_v3 if os.path.isabs(self.lr_prior_v3) else os.path.join(ROOT, self.lr_prior_v3)
        tab = json.load(open(p))
        assert tab["rows"] and all(int(r["seed"]) >= 100 for r in tab["rows"]), "prior table must only contain tuning seeds (>=100)"
        rows = [dict(peak_lr=r["peak_lr"], seed=r["seed"], final_val_loss=r["final_val_loss"]) for r in tab["rows"]]
        summ = [dict(peak_lr=x["peak_lr"], n=x["n"], mean=x["mean_final_val"], sd=x["sd_final_val"], min=x["min_final_val"],
                     max=x["max_final_val"], n_diverged=x["n_diverged"]) for x in tab["summary"]]
        seeds = sorted({r["seed"] for r in rows})
        src = tab.get("task", "gpt2_fineweb")  # tables written before the generalization study carry no task key (= gpt2_fineweb)
        if src == self.task["name"] and self.legacy_task:
            same = "same model, data, batch and 300M-token budget"
        elif src == self.task["name"]:
            same = f"same model, data, batch and {self.task['budget_text']}-token budget"
        else:  # transfer setting: evidence from a DIFFERENT task, labelled as such
            import tasks as _tasks
            same = (f"FROM A DIFFERENT TASK: {_tasks.get(src)['label']}; NOT this run's model/data/budget; same batch of 32 x 1024 "
                    "tokens per step")
        self.prior_v3_source = src
        return (
            "(b) Full-budget AdamW-WSD peak-LR sweep (constant peak LR after the 200-step warmup, then linear decay to 0 from 60% of "
            f"the budget, i.e. over the last 40%; {same}; wd 0.1, clip 1.0, final weights = "
            f"last weights), separate tuning seeds {seeds[0]}-{seeds[-1]}, not this run. Final validation loss per run:\n"
            + json.dumps(rows) + "\n"
            "Per peak LR (sd = sample standard deviation across seeds; n_diverged = runs whose final loss exceeded 5):\n"
            + json.dumps(summ) + "\n"
            "OBJECTIVE: This run is scored together with other seeds by the mean final held-out loss across seeds. There is no "
            "penalty for variance itself. Choose what minimises expected final loss.\n"
            + tab.get("field_note",
                      "FIELD NOTE (from these tuning runs): In these runs mid-run training loss was lower at lower peak LR; the higher-LR runs "
                      "gained only during the decay. Mid-run loss-curve comparisons between peak LRs are therefore biased toward lower LR.")
            + "\n")

    def _cooldown_opt_text(self):
        """Iteration 19: neutral evidence paragraph built from results/tuning/prior_table_v5.json (`cooldown_opt_paired`, written by
        src/make_prior_table.py from tuning seeds >= 100 only). Lists every screened candidate (and the C0 reference) with per-seed
        gains, mean, sd and n for the last weights and the beta-0.99 EMA. No action is recommended."""
        p = self.cooldown_opt_prior if os.path.isabs(self.cooldown_opt_prior) else os.path.join(ROOT, self.cooldown_opt_prior)
        co = json.load(open(p))["cooldown_opt_paired"]
        assert all(int(s) >= 100 for s in co["c0"]) and all(int(b["seed"]) >= 100 for b in co["branches"]), "tuning seeds only"
        rows = [dict(candidate="C0", ops_at_60pct=[], gain_vs_C0="0 by definition (reference)", n=len(co["c0"]))]
        for r in co["paired"]:
            rows.append(dict(candidate=r["label"].split(" ")[0], ops_at_60pct=r["ops"], n=r["n"], seeds=r["seeds"],
                             gain_last_weights=dict(per_seed=r["last"]["per_seed_gain"], mean=r["last"]["mean_gain"], sd=r["last"]["sd_gain"]),
                             gain_ema_0_99=dict(per_seed=r["ema_0.99"]["per_seed_gain"], mean=r["ema_0.99"]["mean_gain"], sd=r["ema_0.99"]["sd_gain"])))
        seeds = sorted(int(s) for s in co["c0"])
        tab = json.load(open(p))
        src = tab.get("task", "gpt2_fineweb")
        self.cooldown_source = src
        lr_txt = tab.get("screen_peak_lr_text", "2e-3")
        if src == self.task["name"]:
            where = f"COOLDOWN OPTIMIZER EVIDENCE (tuning seeds {seeds[0]}-{seeds[-1]}, not from this run): on separate tuning seeds, a static "
        else:  # transfer setting: evidence from a DIFFERENT task, labelled as such
            import tasks as _tasks
            where = (f"COOLDOWN OPTIMIZER EVIDENCE FROM A DIFFERENT TASK ({_tasks.get(src)['label']}; NOT this run's model/data/budget; "
                     f"tuning seeds {seeds[0]}-{seeds[-1]}): on separate tuning seeds of that task, a static ")
        return (
            where +
            f"run (peak LR {lr_txt} after the 200-step warmup, wd 0.1, AdamW beta2 0.95, clip 1.0, 32 seqs x 1024 tokens per step) was "
            "trained to 60% of the budget and its full state (weights, optimizer state, EMAs) saved. Every branch below resumed that "
            f"identical state, used the same linear decay of the LR from {lr_txt} to 0 over the last 40% of the budget, and differed only "
            "in the op(s) applied at the 60% point; these ops are ordinary actions available at a decision point. gain = final "
            "validation loss of the no-op branch C0 minus that of the candidate on the same seed (positive = lower loss than C0), for "
            "the last weights and for the EMA with beta 0.99; per-seed values, mean, sample sd and n (fewer seeds = screened out "
            "after the first two seeds):\n" + json.dumps(rows) + "\n")

    def _lr_prior_text(self):
        import glob
        rows = []
        for f in sorted(glob.glob(os.path.join(ROOT, "results/archive_6M/runs/adamw_*_lr*_gpt2_small_s0.json"))):
            d = json.load(open(f))
            sched = "wsd(linear decay over last 40% to 0)" if "_wsd_" in os.path.basename(f) else "cosine(to 0.1x)"
            rows.append(dict(schedule=sched, peak_lr=d["start_recipe"]["peak_lr"], final_val_loss=d["val_loss"]))
        rows.sort(key=lambda r: (r["schedule"], r["peak_lr"]))
        if self.lr_prior_v3:
            para_b = self.prior_v3_logged
        else:
            para_b = (
                "(b) An archived, very short sweep from an earlier pilot of this project (GPT-2 small, same data, seed 0, complete runs of "
                "only 6.5M tokens = 400 steps at 16K tokens/step, 20-step warmup; final validation loss was still ~6.3-6.9, i.e. very "
                "early training). Final validation loss by peak LR:\n" + json.dumps(rows) + "\n"
                "Caveat: this is short-horizon, different-batch evidence from a regime dominated by early-training dynamics; it may "
                "not reflect the best LR over 300M tokens (in either direction).\n")
        if self.step0:
            mech = ("the first decision point is at step 0, before training starts; only the peak LR (the warmup target, reached at "
                    "step 200) can be set there, and the 200-step warmup then rises directly to it. ")
            later = "Later "
        else:
            mech = "warmup (200 steps) has already ended at the first decision point; "
            later = ""
        if self.lr_ramp_steps > 0:
            setlr = (later + f"set_lr increases are applied as a linear ramp from the current LR to the new peak over the next {self.lr_ramp_steps} "
                     f"steps (~{self.lr_ramp_steps * 32768 / 1e6:.1f}M tokens, no extra token cost); decreases are immediate ")
        else:
            setlr = later + "set_lr changes the peak LR immediately "
        return (
            "PRIOR EVIDENCE (not from this run; use your own judgement on how much weight it deserves):\n"
            "(a) The transferred peak LR 6e-4 was tuned for ~0.5M tokens/step over ~10B tokens. This run uses 32K tokens/step "
            f"(16x smaller batch) and a {self.task['horizon_ratio_text']}. "
            + (self.task["lr_practice_text"] or "Common small-batch practice for 124M-parameter AdamW models trained "
               "for a few hundred million tokens uses peak LRs of roughly 1e-3 to 3e-3; the right value for this run is not known.") + "\n"
            + para_b +
            "(c) Mechanics: " + mech + setlr +
            "(the constant phase then runs at the new value, and any planned decay starts from it). start_decay's min_lr_ratio may be "
            "set to 0. A branch_probe can compare candidate peak LRs (e.g. {} control vs {\"peak_lr\": x}) on the same upcoming data, "
            "at the token cost stated in the EVIDENCE TOOLS section; remember short probes measure only the next few hundred steps."
        )

    STEP0_TEXT = ("STEP-0 DECISION: This decision is before training starts; only the peak LR (the warmup target, reached at step 200) "
                  "can be set now; schedule/decay, wd, clip and other ops become available from the 10% decision, where in-run evidence exists.")

    def _is_step0(self, rep):
        return self.step0 and rep.get("main_step", None) == 0 and rep.get("tokens_total", None) == 0

    def note_refused(self, di, ops):
        """--step0_decision: ops refused at the step-0 decision are recorded in the agent's memory (shown at later decisions)."""
        for m in reversed(self.memory):
            if m.get("decision") == di:
                m["op_refused"] = dict(ops=ops, reason="only set_lr (peak LR / warmup target) is applied at the step-0 decision; "
                                       "other ops are available from the 10% decision")
                break

    def _probe_blocked(self, rep):
        return self.probe_min_frac > 0 and rep.get("progress", 1.0) < self.probe_min_frac

    def _probe_availability_text(self):
        nxt = [x for x in (self.dec_points or []) if x >= self.probe_min_frac - 1e-9]
        where = f"the {nxt[0]*100:g}% decision point" if nxt else f"{self.probe_min_frac*100:g}% of the budget"
        return ("PROBE AVAILABILITY: branch_probe is not available at this decision point; look-ahead probes become available from "
                f"{where} onward, because probes of a few hundred constant-LR steps right after warmup systematically favour "
                "lower peak LRs and do not predict end-of-run loss at this horizon.")

    def _final_review_end_text(self, fr):
        betas = self.ema_betas or [0.98]
        hz = "; ".join(f"beta {b:g} = ~{int(round(5 / (1 - b)))}-step horizon" for b in betas)
        return (
            "FINALIZATION DECISION (this is your LAST decision point). The training budget is exhausted: all budget "
            "tokens have been processed and no further training will happen. The weights evaluated below ARE the "
            "candidate final weights. The following forward-only evaluations were run for free just now on the decision validation split "
            "(no training tokens):\n" + json.dumps(fr) + "\n"
            "How to read them: val_current_weights = the last weights of training. val_ema_weights = the beta 0.98 EMA; "
            "val_ema_weights_by_beta lists every available EMA, all updated every 5 steps (" + hz + "). "
            "avg_current_with_prev_k_snapshots = the last weights averaged with the k decision snapshots before this one; "
            "set_final_weights {\"mode\":\"avg_last_k\",\"k\":k} scores exactly that average.\n"
            "Only set_final_weights has any effect now: {\"mode\":\"last\"}, {\"mode\":\"ema\",\"beta\":<one of the available betas>} "
            "(a missing beta means 0.98), or {\"mode\":\"avg_last_k\",\"k\":<1 or 2>}. Any other op is ignored. "
            "\"continue\" (an empty ops list) keeps the currently selected mode (final_weights_mode_now)."
        )

    def _final_review_text(self, fr):
        if self.final_at_end:
            return self._final_review_end_text(fr)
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

    def _task_doc(self, doc):
        """the probe-cost example ("2 configs x 150 steps = 9.8M tokens = 3.3% of budget") restated for the task's budget"""
        if self.legacy_task:
            return doc
        pct = 100 * 2 * 150 * 32768 / self.task["budget_tokens"]
        return doc.replace("= 3.3% of budget", f"= {pct:.1f}% of budget")

    def _setup_text(self, rep):
        if self.legacy_task:
            return ("SETUP: model " + ("GPT-2 small (124M, LayerNorm/GELU)" if "gpt2" in rep.get("arch", "gpt2") else "Llama-style 124M (RoPE/RMSNorm/SwiGLU/QK-norm)") +
                    ", FineWeb, context 1024, 32 seqs x 1024 tokens per step, AdamW(beta1=0.9), bf16. Budget = 9156 steps worth of tokens (300M). "
                    "Warmup is 200 steps. The schedule is warmup -> constant peak LR -> decay (from decay_start, as a fraction of total budget) to "
                    "min_lr_ratio*peak at the end of the budget.")
        t = self.task
        model = t["model_text"] or "GPT-2 small (124M, LayerNorm/GELU)"
        return ("SETUP: model " + model + f", {t['data_text']}, context 1024, 32 seqs x 1024 tokens per step, AdamW(beta1=0.9), bf16. "
                f"Budget = {t['budget_steps']} steps worth of tokens ({t['budget_text']}). "
                f"Warmup is {t['warmup']} steps. The schedule is warmup -> constant peak LR -> decay (from decay_start, as a fraction of total budget) to "
                "min_lr_ratio*peak at the end of the budget.")

    def _prompt(self, rep, tool_results=None):
        rep = dict(rep)
        fr = rep.pop("final_review", None)
        actions_doc = actions_doc_with_betas(self.ema_betas) if self.ema_betas else ACTIONS_DOC
        parts = [
            "You are the optimization controller for a running GPT-style language-model pretraining job. You make the in-training "
            "decisions a careful practitioner would make. Objective: the LOWEST POSSIBLE held-out loss at the END of a fixed token "
            "budget (every token processed counts, including probes and work discarded by rollbacks). You will be called at "
            f"{self._schedule_text()}.",
            self._setup_text(rep),
            "IMPORTANT CONTEXT: the starting recipe was TRANSFERRED from a much longer run at a different budget (the standard nanoGPT GPT-2 "
            "124M recipe for ~10B tokens at 0.5M tokens/step: peak LR 6e-4, wd 0.1, decay only in the last 10%). It was not tuned for this "
            f"{self.task['budget_text']}-token, "
            "32K-tokens/step budget and may be miscalibrated (LR, decay timing/length, weight decay, final-weight choice). Leaving it unchanged is itself a decision with consequences; so is changing it. Choose whatever you "
            "expect to give the lowest final loss. You may change things at any decision point, and you can revisit later.",
            actions_doc,
            "Separate, independently motivated changes may be issued at separate decision points, so that the effect of each can be "
            "attributed in the validation history; combining several ops in one decision is also allowed.",
        ]
        if self.tools_on and tool_results is None:
            parts.append(self._task_doc(TOOLS_DOC_NOPROBE if self._probe_blocked(rep) else TOOLS_DOC))
        if self._probe_blocked(rep):
            parts.append(self._probe_availability_text())
        if self.lr_prior_on:
            parts.append(self._lr_prior_text())
        if self.cooldown_opt_text:  # iteration 19, flag-gated
            parts.append(self.cooldown_opt_text)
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
        if self._is_step0(rep):
            parts.append(self.STEP0_TEXT)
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

    def _replayed(self, di, rep):
        """--replay_decisions: return the logged response of the source run for decision `di` (no CLI call).
        Any mismatch is a hard failure; there is never a silent fallback to a live call or to "continue"."""
        R = self.replay
        if di >= len(R["decisions"]):
            raise ReplayError(f"replay: no logged decision {di} in {R['decisions_path']}")
        d, js = R["decisions"][di], R["parsed"][di]
        if d["decision_index"] != di:
            raise ReplayError(f"replay: decision_index {d['decision_index']} != {di} in {R['decisions_path']}")
        if abs(float(d["progress"]) - float(rep["progress"])) > 5e-4:  # full runs are also checked exactly on tokens_seen (harness)
            raise ReplayError(f"replay: decision {di} progress {rep['progress']} != logged {d['progress']}")
        ops = [o for o in (js.get("ops") or []) if isinstance(o, dict) and "op" in o]
        # same memory entry the live agent appended (val is this run's own validation value, as the agent would see it)
        self.memory.append(dict(decision=di, progress=rep["progress"], val=rep["val_history"][-1]["val"] if rep["val_history"] else None,
                                hypothesis=js.get("hypothesis", ""), tools=None, ops=ops))
        with open(self.calls_log, "a") as f:  # provenance: the original raw CLI response, marked as replayed
            f.write(json.dumps(dict(R["raw"][di], replayed=True, replay_source=f"{R['raw_path']}#{di}", replay_job=R["job"])) + "\n")
        return dict(action=action_name(ops), ops=ops, tools_used=[], tool_results=None, agent_tokens=d.get("agent_tokens", 0),
                    hypothesis=js.get("hypothesis", ""), rationale=js.get("rationale", ""),
                    replay=dict(replay_source=f"{R['decisions_path']}#{di}", replay_job=R["job"], agent_backend=d["agent_backend"],
                                model=d["model"], wall_clock_s=d["wall_clock_s"], logged_tokens_seen=d["tokens_seen"],
                                logged_val_loss=d["val_loss"]))

    def decide(self, di, rep, tr):
        if self.replay is not None:
            if self.dec_points is None:
                raise ReplayError("replay: decision points not set")
            if di < len(self.dec_points) - 1:
                return self._replayed(di, rep)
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


class ReplayError(RuntimeError):
    pass


def load_replay(src_dir, arm, arch, seed):
    """Load and cross-check the decision log and raw CLI responses of an earlier run (e.g. results/archive_iter6_agent).
    Raises ReplayError on anything missing, unparsable or inconsistent."""
    rel = lambda q: os.path.relpath(q, ROOT)
    base = src_dir if os.path.isabs(src_dir) else os.path.join(ROOT, src_dir)
    dp = os.path.join(base, "decisions", f"{arm}_{arch}_s{seed}.jsonl")
    rp = os.path.join(base, "agent_raw", f"{arm}_{arch}_s{seed}.jsonl")
    jp = os.path.join(base, "job.json")
    for q in (dp, rp, jp):
        if not os.path.exists(q):
            raise ReplayError(f"replay: missing {q}")
    try:
        job = int(json.load(open(jp))["job_id"])
        decs = [json.loads(l) for l in open(dp) if l.strip()]
        raws = [json.loads(l) for l in open(rp) if l.strip()]
    except Exception as e:  # noqa
        raise ReplayError(f"replay: cannot parse source logs: {e!r}")
    if len(raws) != len(decs):  # one CLI call per decision is required (no tool round-trips in the source run)
        raise ReplayError(f"replay: {len(raws)} raw responses vs {len(decs)} decisions in {dp}")
    parsed = []
    for i, (d, r) in enumerate(zip(decs, raws)):
        if d.get("decision_index") != i or "error" in r or "response" not in r:
            raise ReplayError(f"replay: bad entry {i} in {dp} / {rp}")
        # tools_used may only hold the free pre-computed evidence of a finalization decision (final_review), never requested tools
        if d.get("agent_backend") != "claude_cli" or (d.get("tools_used") and not d.get("final_review")):
            raise ReplayError(f"replay: decision {i} is not a tool-free claude_cli decision")
        m = re.search(r"\{.*\}", r["response"], re.S)
        try:
            js = json.loads(m.group(0))
        except Exception as e:  # noqa
            raise ReplayError(f"replay: cannot parse raw response {i}: {e!r}")
        if js.get("tools"):
            raise ReplayError(f"replay: raw response {i} requested tools")
        ops = [o for o in (js.get("ops") or []) if isinstance(o, dict) and "op" in o]
        if ops != (d.get("action_args") or {}).get("ops", []) or js.get("hypothesis", "") != d.get("hypothesis", ""):
            raise ReplayError(f"replay: raw response {i} does not match the decision log")
        parsed.append(js)
    return dict(decisions=decs, raw=raws, parsed=parsed, job=job, decisions_path=rel(dp), raw_path=rel(rp))


def make_controller(a):
    return {"frozen": lambda: Frozen(), "rule": lambda: Rule(), "random": lambda: Random(a.seed), "claude": lambda: Claude(a),
            "scripted": lambda: Scripted(getattr(a, "scripted_ops", None))}[a.controller]()
