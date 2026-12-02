"""Generalization study planner: the run list of every task and stage, resolved at job start (so later stages can depend on the
tuning results without a login-node step), plus the evidence-table builder and the modal-recipe extractor.

  python src/gen_plan.py args   TASK STAGE IDX   -> harness arguments of array task IDX (prints SKIP if that run already finished)
  python src/gen_plan.py count  TASK STAGE       -> number of array tasks
  python src/gen_plan.py tables TASK             -> <task>/tuning/prior_table.json + prior_table_v5.json (tuning seeds only)
  python src/gen_plan.py modal  TASK [ARM]       -> <task>/static_agent_recipe[_transfer].json from the agent's decision logs
  python src/gen_plan.py select TASK             -> print the tuning-seed selection (best WSD LR, cosine, best static)

PRE-DECLARED PROTOCOL (written before any generalization run; see REPORT.md "Generalization study"):
- Evaluation seeds 0-3 (paired: same seed = same init and data order in every arm). Tuning seeds 100-101 (disjoint).
- Frozen agent design = AutoResearch best 89febca (FROZEN_AGENT_FLAGS below, byte-identical prompt template; only the factual task
  strings of src/tasks.py differ). Every agent decision is a live claude-opus-5-5 call; no replay, no re-runs on outcome.
- Two information variants of the agent (user item 6):
    claude_transfer : NO full-budget tuning table of this task. Its LR table and cooldown screen are the GPT-2-small/FineWeb ones
                      (results/tuning/prior_table.json, prior_table_v5.json), labelled in the prompt as coming from a DIFFERENT task.
    claude_tuned    : this task's own full-budget LR table (tuning seeds) and this task's own cooldown-optimizer screen.
- Static baselines tuned at the full budget on the tuning seeds, chosen by mean validation loss: AdamW-WSD peak-LR sweep (3 values,
  linear decay to 0 over the last 40%) and AdamW-cosine (decay right after the 200-step warmup to 0) at the best WSD LR. Both are
  evaluated on the evaluation seeds; the pre-declared "best tuned static" arm is the one with the lower tuning-seed mean.
- Cooldown screen (same candidates as GPT-2 small): from the 60% state of the best-LR WSD tuning run of each tuning seed, branches
  C0 no-op, C1 wd 0.2, C2 wd 0, C3 beta2 0.99, C4 batch x2, all with the same linear decay to 0.
- static_agent_recipe (user item 7): a fixed schedule = the modal final recipe of claude_tuned (rule in modal()), applied at the same
  progress points through the same apply_ops, no LLM call. (A second one from claude_transfer if its modal recipe differs.)
"""
import glob, json, os, sys
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import tasks  # noqa: E402

EVAL_SEEDS = [0, 1, 2, 3]
TUNE_SEEDS = [100, 101]
GPT2_EVAL_SEEDS = [0, 1, 2, 3, 4, 5]  # GPT-2 small static_agent_recipe: the 6 scored seeds of the main study
LR_GRID = {"llama_fineweb": [1e-3, 2e-3, 4e-3], "gpt2_edu": [1e-3, 2e-3, 3e-3], "gpt2_code_cpt": [1e-4, 3e-4, 1e-3],
           "gpt2m_fineweb": [5e-4, 1e-3, 2e-3]}
TRANSFERRED = json.dumps(tasks.TRANSFERRED_RECIPE, separators=(",", ":"))
# the 89febca live agent flags (scripts/runs_opus_cooldown_opt.txt) minus the evidence tables, which are variant-specific
FROZEN_AGENT_FLAGS = ("--controller claude --cadence 0.1 --extra_decision_fracs 1.0 --step0_decision --final_review --final_at_end "
                      "--ema_extra_betas 0.99,0.995 --lr_prior --lr_ramp_steps 300 --probe_min_frac 0.08 --uw_fix --model claude-opus-5-5")
GPT2_TABLES = ("results/tuning/prior_table.json", "results/tuning/prior_table_v5.json")
CANDS = [("co_c0_none", []), ("co_c1_wd0.2", [{"op": "set_wd", "wd": 0.2}]), ("co_c2_wd0", [{"op": "set_wd", "wd": 0.0}]),
         ("co_c3_beta2_0.99", [{"op": "set_beta2", "beta2": 0.99}]), ("co_c4_batch2", [{"op": "set_batch", "batch_mult": 2}])]
CAND_LABEL = {"co_c1_wd0.2": "C1 set_wd 0.2", "co_c2_wd0": "C2 set_wd 0.0", "co_c3_beta2_0.99": "C3 set_beta2 0.99",
              "co_c4_batch2": "C4 set_batch batch_mult 2 (64 seqs/step)"}
DIVERGED = 5.0
EXT_GRID = {"gpt2_code_cpt": [2e-3], "llama_fineweb": [5e-4]}  # added after the 3-point grid put the best LR at its upper edge (reported as such)


def tdir(task):
    return f"results/generalization/{task}"


def lrs(x):
    return f"{x:.1e}".replace("e-0", "e-")  # 0.002 -> 2.0e-3 (arm naming of the main study)


def wsd(lr):
    return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=0.6, decay_shape="linear", min_lr_ratio=0.0)


def cosine(task, lr):
    t = tasks.get(task)
    return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=round(t["warmup"] / t["budget_steps"], 6), decay_shape="cosine", min_lr_ratio=0.0)


def J(d):
    return "'" + json.dumps(d, separators=(",", ":")) + "'"


def run_json(task, arm, seed, tuning=False):
    arch = tasks.get(task)["arch"]
    return os.path.join(ROOT, tdir(task), "tuning" if tuning else "", "runs", f"{arm}_{arch}_s{seed}.json")


def load_run(task, arm, seed, tuning=False):
    p = run_json(task, arm, seed, tuning)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d if d.get("tokens_processed_total", 0) >= tasks.get(task)["budget_tokens"] - 2 * 65536 else None


# ------------------------------------------------------------------------------------------------------------------ selection
def select(task, need_cos=False):
    grid = LR_GRID[task]
    res = {}
    for lr in grid:
        v = [load_run(task, f"tune_wsd_lr{lrs(lr)}", s, True) for s in TUNE_SEEDS]
        if any(x is None for x in v):
            raise SystemExit(f"DEPENDENCY: tuning run tune_wsd_lr{lrs(lr)} missing for {task}")
        res[lr] = [x["val_loss"] for x in v]
    best = min(grid, key=lambda lr: float(np.mean(res[lr])))
    out = dict(task=task, tuning_seeds=TUNE_SEEDS, wsd_val=({lrs(k): v for k, v in res.items()}), best_wsd_lr=best,
               best_wsd_mean=float(np.mean(res[best])), best_at_grid_edge=best in (grid[0], grid[-1]))
    if need_cos:
        c = [load_run(task, f"tune_cos_lr{lrs(best)}", s, True) for s in TUNE_SEEDS]
        if any(x is None for x in c):
            raise SystemExit(f"DEPENDENCY: cosine tuning runs missing for {task}")
        out["cos_val"] = [x["val_loss"] for x in c]
        out["cos_mean"] = float(np.mean(out["cos_val"]))
        out["best_static"] = f"adamw_cos_lr{lrs(best)}" if out["cos_mean"] < out["best_wsd_mean"] else f"adamw_wsd_lr{lrs(best)}"
    return out


# ------------------------------------------------------------------------------------------------------------------ tables
def train_at(hist, p, budget):
    step_p = max(x["s"] for x in hist if x["t"] <= p * budget)
    return float(np.mean([x["l"] for x in hist if step_p - 50 < x["s"] <= step_p]))


def tables(task):
    t = tasks.get(task)
    sel = select(task)
    out_dir = os.path.join(ROOT, tdir(task), "tuning")
    rows = []
    for lr in LR_GRID[task]:
        for s in TUNE_SEEDS:
            d = load_run(task, f"tune_wsd_lr{lrs(lr)}", s, True)
            rows.append(dict(peak_lr=lr, seed=s, final_val_loss=d["val_loss"],
                             source=os.path.relpath(run_json(task, f"tune_wsd_lr{lrs(lr)}", s, True), ROOT),
                             train_loss_at={f"{int(p*100)}%": round(train_at(d["hist"], p, t["budget_tokens"]), 4) for p in (0.3, 0.6, 0.9)}))
    summary = []
    for lr in LR_GRID[task]:
        g = [x for x in rows if x["peak_lr"] == lr]
        v = np.array([x["final_val_loss"] for x in g])
        summary.append(dict(peak_lr=lr, n=len(g), seeds=[x["seed"] for x in g], mean_final_val=round(float(v.mean()), 4),
                            sd_final_val=round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                            min_final_val=round(float(v.min()), 4), max_final_val=round(float(v.max()), 4), n_diverged=int((v > DIVERGED).sum()),
                            mean_train_loss_smoothed50_at={k: round(float(np.mean([x["train_loss_at"][k] for x in g])), 4) for k in g[0]["train_loss_at"]}))
    # FIELD NOTE, mechanical rule (pre-declared): the legacy GPT-2 sentence iff at 30%, 60% and 90% the lowest mean smoothed training
    # loss belongs to the LOWEST peak LR and the best final mean is NOT the lowest LR; otherwise the numbers themselves.
    lowest = min(LR_GRID[task])
    mid_low = all(min(summary, key=lambda r: r["mean_train_loss_smoothed50_at"][k])["peak_lr"] == lowest for k in ("30%", "60%", "90%"))
    best_final = min(summary, key=lambda r: r["mean_final_val"])["peak_lr"]
    if mid_low and best_final != lowest:
        note = ("FIELD NOTE (from these tuning runs): In these runs mid-run training loss was lower at lower peak LR; the higher-LR runs "
                "gained only during the decay. Mid-run loss-curve comparisons between peak LRs are therefore biased toward lower LR.")
    else:
        note = ("FIELD NOTE (from these tuning runs): mean 50-step-smoothed training loss at 30%/60%/90% of the budget by peak LR: "
                + json.dumps({f"{r['peak_lr']:g}": r["mean_train_loss_smoothed50_at"] for r in summary})
                + f"; the lowest mean final validation loss was at peak LR {best_final:g}.")
    tab = dict(task=task, rows=rows, summary=summary, seeds=TUNE_SEEDS, field_note=note,
               note=f"{task}: tuning seeds {TUNE_SEEDS} only; final val_loss on the task's agent validation split; static WSD recipe "
                    "(warmup 200, constant, linear decay over the last 40% to 0, wd 0.1, clip 1.0); never on evaluation seeds")
    # cooldown screen (same schema as results/tuning/prior_table_v5.json -> cooldown_opt_paired)
    best = sel["best_wsd_lr"]
    keys = ("last", "ema_0.98", "ema_0.99", "ema_0.995")
    c0, br = {}, []
    for arm, ops in CANDS:
        for s in TUNE_SEEDS:
            d = load_run(task, f"{arm}_lr{lrs(best)}", s, True)
            if d is None:
                raise SystemExit(f"DEPENDENCY: screen branch {arm} s{s} missing for {task}")
            fv = {k: d["branch_eval_val_final_split"][k] for k in keys}
            if arm == "co_c0_none":
                c0[str(s)] = dict(source=os.path.relpath(run_json(task, f"{arm}_lr{lrs(best)}", s, True), ROOT), final_val=fv)
            else:
                br.append(dict(arm=arm, seed=s, ops=ops, final_val=fv, main_steps=d["main_steps"], gpu=d["gpu"]))
    paired = []
    for arm, ops in CANDS[1:]:
        g = [b for b in br if b["arm"] == arm]
        row = dict(candidate=arm, label=CAND_LABEL[arm], ops=ops, vs="C0 (no-op branch, same seed, same state)", n=len(g), seeds=[b["seed"] for b in g])
        for k in keys:
            gain = np.array([c0[str(b["seed"])]["final_val"][k] - b["final_val"][k] for b in g])
            row[k] = dict(per_seed_gain=[round(float(x), 4) for x in gain], mean_gain=round(float(gain.mean()), 4),
                          sd_gain=round(float(gain.std(ddof=1)), 4) if len(gain) > 1 else None, n_seeds_better_than_c0=int((gain > 0).sum()))
        paired.append(row)
    tab5 = dict(tab, screen_peak_lr=best, screen_peak_lr_text=f"{best:g}",
                cooldown_opt_paired=dict(c0=c0, branches=br, paired=paired,
                                         note=f"{task}: tuning seeds only; branches resume the identical 60% state of the best-LR "
                                              f"({best:g}) WSD tuning run; gain = C0 - candidate (positive = better)"))
    for name, obj in (("prior_table.json", tab), ("prior_table_v5.json", tab5)):
        tmp = os.path.join(out_dir, name + f".tmp{os.getpid()}")
        json.dump(obj, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(out_dir, name))
    return tab5


# ------------------------------------------------------------------------------------------------------------------ modal recipe
def modal(task, arm="claude_tuned", seeds=None):
    """Modal final recipe of an agent arm, as a scripted schedule (pre-declared rule):
    - start recipe: modal step-0 peak LR (else the transferred one), modal final (decay_start, shape, min_lr_ratio) when every
      start_decay was issued for a future point (otherwise the 'now' decay point is scheduled as an op), wd/clip as transferred;
    - every other recipe op (set_lr after step 0, set_beta2, set_batch, set_wd, set_clip, start_decay 'now'): included iff at least
      half of the seeds issued it; value = modal value; progress point = modal decision point among those seeds (tie -> earliest);
    - final weights: modal final_mode (mode, beta). Probes and rollbacks cannot be scripted and are only counted."""
    seeds = seeds or (GPT2_EVAL_SEEDS if task == "gpt2_fineweb" else EVAL_SEEDS)
    arch = tasks.get(task)["arch"]
    per = []
    for s in seeds:
        if task == "gpt2_fineweb" and arm == "claude_agent":  # main-study agent (read-only)
            rj = os.path.join(ROOT, "results/runs", f"{arm}_{arch}_s{s}.json")
            dp = os.path.join(ROOT, "results/decisions", f"{arm}_{arch}_s{s}.jsonl")
        else:
            rj = run_json(task, arm, s)
            dp = os.path.join(ROOT, tdir(task), "decisions", f"{arm}_{arch}_s{s}.jsonl")
        if not (os.path.exists(rj) and os.path.exists(dp)):
            raise SystemExit(f"DEPENDENCY: {arm} s{s} not finished for {task}")
        decs = [json.loads(l) for l in open(dp) if l.strip()]
        run = json.load(open(rj))
        ev, n_roll, n_probe, peak0 = [], 0, 0, None
        for d in decs:
            n_probe += "branch_probe" in (d.get("tools_used") or [])
            for o in (d.get("action_args") or {}).get("ops", []):
                op = o.get("op")
                if op == "rollback":
                    n_roll += 1
                elif d.get("step0_decision") and op == "set_lr":
                    peak0 = d["recipe_after"]["peak_lr"]
                elif op == "set_lr":
                    ev.append(("set_lr", d["progress"], round(d["recipe_after"]["peak_lr"], 8)))
                elif op == "start_decay" and (o.get("at_fraction") == "now" or o.get("now") or float(o.get("at_fraction", 0)) <= d["progress"]):
                    ev.append(("start_decay_now", d["progress"], (o.get("shape", "linear"), float(o.get("min_lr_ratio", d["recipe_after"].get("min_lr_ratio", 0))))))
                elif op in ("set_beta2", "set_batch", "set_wd", "set_clip"):
                    key = {"set_beta2": "beta2", "set_batch": "batch_mult", "set_wd": "wd", "set_clip": "clip"}[op]
                    ev.append((op, d["progress"], d["recipe_after"].get(key)))
        fr = run["final_recipe"]
        per.append(dict(seed=s, peak0=peak0, decay=(fr["decay_start"], fr["decay_shape"], fr["min_lr_ratio"]), events=ev,
                        final_mode=(run["final_mode"].get("mode", "last"), run["final_mode"].get("beta")), rollbacks=n_roll, probe_decisions=n_probe))
    n = len(per)
    p0 = [x["peak0"] for x in per if x["peak0"] is not None]
    peak = Counter(p0).most_common(1)[0][0] if len(p0) * 2 >= n else tasks.TRANSFERRED_RECIPE["peak_lr"]
    has_now = sum(any(e[0] == "start_decay_now" for e in x["events"]) for x in per) * 2 >= n
    rec = dict(tasks.TRANSFERRED_RECIPE, peak_lr=peak)
    if not has_now:
        ds, sh, mr = Counter(x["decay"] for x in per).most_common(1)[0][0]
        rec.update(decay_start=ds, decay_shape=sh, min_lr_ratio=mr)
    sched = {}
    for key in ("set_lr", "start_decay_now", "set_beta2", "set_batch", "set_wd", "set_clip"):
        firsts = [next(e for e in x["events"] if e[0] == key) for x in per if any(e[0] == key for e in x["events"])]
        if len(firsts) * 2 < n:
            continue
        val = Counter(e[2] for e in firsts).most_common(1)[0][0]
        pts = Counter(round(e[1], 4) for e in firsts if e[2] == val).most_common()
        top = max(c for _, c in pts)
        frac = min(p for p, c in pts if c == top)
        op = {"set_lr": {"op": "set_lr", "peak_lr": val}, "set_beta2": {"op": "set_beta2", "beta2": val},
              "set_batch": {"op": "set_batch", "batch_mult": val}, "set_wd": {"op": "set_wd", "value": val},
              "set_clip": {"op": "set_clip", "value": val},
              "start_decay_now": {"op": "start_decay", "at_fraction": "now", "shape": val[0] if isinstance(val, tuple) else "linear",
                                  "min_lr_ratio": val[1] if isinstance(val, tuple) else 0.0}}[key]
        sched.setdefault(f"{frac:g}", []).append(op)
    fm = Counter(x["final_mode"] for x in per).most_common(1)[0][0]
    if fm[0] != "last":
        o = {"op": "set_final_weights", "mode": fm[0]}
        if fm[1] is not None:
            o["beta"] = fm[1]
        sched.setdefault("1", []).append(o)
    out = dict(task=task, source_arm=arm, seeds=seeds, recipe=rec, scheduled_ops=sched,
               per_seed=[dict(x, decay=list(x["decay"]), final_mode=list(x["final_mode"]), events=[list(e) for e in x["events"]]) for x in per],
               rule=modal.__doc__)
    name = "static_agent_recipe.json" if arm in ("claude_tuned", "claude_agent") else f"static_agent_recipe_{arm.replace('claude_', '')}.json"
    p = os.path.join(ROOT, tdir(task), name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, p)
    return out


# ------------------------------------------------------------------------------------------------------------------ run lists
def stage_items(task, stage):
    """list of (arm, seed, args-builder) for the stage; builders may raise SystemExit('DEPENDENCY ...')."""
    out, td = [], tdir(task)
    tune = f"{td}/tuning"
    base = f"--task {task} --out_dir {td}"
    if stage == "tune":
        for s in TUNE_SEEDS:
            for lr in LR_GRID[task]:
                out.append((f"tune_wsd_lr{lrs(lr)}", s, True, lambda lr=lr, s=s: (
                    f"--arm tune_wsd_lr{lrs(lr)} --arm_type static --task {task} --seed {s} --recipe {J(wsd(lr))} --out_dir {tune} "
                    "--save_state_at_frac 0.6 --save_state_continue --ema_extra_betas 0.99,0.995")))
    elif stage == "screen":
        for s in TUNE_SEEDS:
            for arm, ops in CANDS:
                def b(arm=arm, ops=ops, s=s):
                    best = select(task)["best_wsd_lr"]
                    arch = tasks.get(task)["arch"]
                    st = f"{tune}/state/tune_wsd_lr{lrs(best)}_{arch}_s{s}_f0.6.pt"
                    if not os.path.exists(os.path.join(ROOT, st)):
                        raise SystemExit(f"DEPENDENCY: state {st} missing")
                    return (f"--arm {arm}_lr{lrs(best)} --arm_type static --task {task} --seed {s} --recipe {J(wsd(best))} --out_dir {tune} "
                            f"--init_state {st} --resume_ops {J(ops)} --ema_extra_betas 0.99,0.995")
                out.append((f"{arm}_lr*", s, True, b))
            def c(s=s):
                best = select(task)["best_wsd_lr"]
                return f"--arm tune_cos_lr{lrs(best)} --arm_type static --task {task} --seed {s} --recipe {J(cosine(task, best))} --out_dir {tune}"
            out.append(("tune_cos_lr*", s, True, c))
    elif stage == "fixed":  # no dependency on any tuning result
        for s in EVAL_SEEDS:
            out.append(("claude_transfer", s, False, lambda s=s: (
                f"--arm claude_transfer --arm_type agent --seed {s} {base} {FROZEN_AGENT_FLAGS} --lr_prior_v3 {GPT2_TABLES[0]} "
                f"--cooldown_opt_prior {GPT2_TABLES[1]} --recipe {J(tasks.TRANSFERRED_RECIPE)}")))
            for arm in ("frozen", "rule", "random"):
                out.append((arm, s, False, lambda s=s, arm=arm: (
                    f"--arm {arm} --arm_type {arm} --seed {s} {base} --controller {arm} --cadence 0.1 --recipe {J(tasks.TRANSFERRED_RECIPE)}")))
    elif stage == "static_wsd":
        for s in EVAL_SEEDS:
            def b(s=s):
                best = select(task)["best_wsd_lr"]
                return f"--arm adamw_wsd_lr{lrs(best)} --arm_type static --seed {s} {base} --recipe {J(wsd(best))}"
            out.append(("adamw_wsd_lr*", s, False, b))
    elif stage == "static_cos":
        for s in EVAL_SEEDS:
            def b(s=s):
                best = select(task, need_cos=True)["best_wsd_lr"]
                return f"--arm adamw_cos_lr{lrs(best)} --arm_type static --seed {s} {base} --recipe {J(cosine(task, best))}"
            out.append(("adamw_cos_lr*", s, False, b))
    elif stage == "tuned":
        for s in EVAL_SEEDS:
            def b(s=s):
                tables(task)
                return (f"--arm claude_tuned --arm_type agent --seed {s} {base} {FROZEN_AGENT_FLAGS} --lr_prior_v3 {tune}/prior_table.json "
                        f"--cooldown_opt_prior {tune}/prior_table_v5.json --recipe {J(tasks.TRANSFERRED_RECIPE)}")
            out.append(("claude_tuned", s, False, b))
    elif stage == "tune_ext":  # grid-edge extension check (reported; the pre-declared selection in select() is unchanged)
        for s in TUNE_SEEDS:
            for lr in EXT_GRID.get(task, []):
                out.append((f"tune_wsd_lr{lrs(lr)}", s, True, lambda lr=lr, s=s: (
                    f"--arm tune_wsd_lr{lrs(lr)} --arm_type static --task {task} --seed {s} --recipe {J(wsd(lr))} --out_dir {tune}")))
    elif stage == "static_ext":  # eval-seed runs of the extension LR (only submitted if it beats the grid best on tuning seeds)
        for s in EVAL_SEEDS:
            for lr in EXT_GRID.get(task, []):
                out.append((f"adamw_wsd_lr{lrs(lr)}", s, False, lambda lr=lr, s=s: (
                    f"--arm adamw_wsd_lr{lrs(lr)} --arm_type static --seed {s} {base} --recipe {J(wsd(lr))}")))
    elif stage == "notable":  # GPT-2 small only: frozen 89febca design WITHOUT the full-budget tables (variant i; 6.5M-token pilot sweep only)
        assert task == "gpt2_fineweb"
        for s in GPT2_EVAL_SEEDS:
            out.append(("claude_notable", s, False, lambda s=s: (
                f"--arm claude_notable --arm_type agent --seed {s} {base} {FROZEN_AGENT_FLAGS} --recipe {J(tasks.TRANSFERRED_RECIPE)}")))
    elif stage in ("sar", "sar_transfer"):
        arm_src = "claude_tuned" if stage == "sar" else "claude_transfer"
        name = "static_agent_recipe" if stage == "sar" else "static_agent_recipe_transfer"
        for s in (GPT2_EVAL_SEEDS if task == "gpt2_fineweb" else EVAL_SEEDS):
            def b(s=s):
                if task == "gpt2_fineweb":
                    m = gpt2_sar()
                else:
                    m = modal(task, arm_src)
                return (f"--arm {name} --arm_type static --seed {s} {base} --recipe {J(m['recipe'])} --scheduled_ops {J(m['scheduled_ops'])} "
                        "--ema_extra_betas 0.99,0.995")
            out.append((name, s, False, b))
    else:
        raise SystemExit(f"unknown stage {stage}")
    return out


def gpt2_sar():
    """GPT-2 small (AutoResearch best 89febca, live Opus s0-5, results/decisions/claude_agent_gpt2_small_s*.jsonl): modal final recipe
    = set_lr 2e-3 at step 0; start_decay 0.6/linear/0 issued at 10% (a future point, so it is the start recipe's decay); set_beta2 0.99
    at 60% (6/6 seeds); set_batch x2 (4/6 seeds: at 60% on s3/s5, at 70% on s0/s1 -> tie, earliest = 60%, as the user specified);
    final weights last (6/6). Recomputed from the logs with the same modal() rule and asserted equal."""
    sched = {"0.6": [{"op": "set_beta2", "beta2": 0.99}, {"op": "set_batch", "batch_mult": 2}]}
    rec = dict(tasks.TRANSFERRED_RECIPE, peak_lr=0.002, decay_start=0.6, decay_shape="linear", min_lr_ratio=0.0)
    m = modal("gpt2_fineweb", "claude_agent")
    assert m["recipe"] == rec and m["scheduled_ops"] == sched, (m["recipe"], m["scheduled_ops"])
    return dict(recipe=rec, scheduled_ops=sched)


def main():
    cmd, task = sys.argv[1], sys.argv[2]
    if cmd == "count":
        print(len(stage_items(task, sys.argv[3])))
    elif cmd == "args":
        arm, s, tuning, b = stage_items(task, sys.argv[3])[int(sys.argv[4])]
        a = b()
        name = a.split("--arm ")[1].split()[0]
        if load_run(task, name, s, tuning) is not None:
            print("SKIP")
        else:
            print(a)
    elif cmd == "tables":
        print(json.dumps(tables(task)["summary"], indent=1))
    elif cmd == "modal":
        print(json.dumps(modal(task, sys.argv[3] if len(sys.argv) > 3 else "claude_tuned"), indent=1))
    elif cmd == "select":
        print(json.dumps(select(task, need_cos=len(sys.argv) > 3), indent=1))


if __name__ == "__main__":
    main()
