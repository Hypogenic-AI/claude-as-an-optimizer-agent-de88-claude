"""Iteration 12/13: build results/tuning/prior_table.json from the tuning-seed sweep (results/tuning/runs/tune_wsd_lr*_s1NN.json).
Only tuning seeds (>=100) are read: final val_loss on the agent validation split + the logged training-loss trace (`hist`).
The scored seeds 0-5, the static scored arms, the test split and the scorer are never read. Run on the login node after the
tuning wave (text-only).

Iteration 13 (--lr_prior_v3) adds `summary`: per peak LR n / mean / sd (ddof=1) / min / max of the final val loss, the number of
diverged runs (final val > 5), and the mean 50-step-smoothed TRAINING loss at the 30/60/90% decision progress points. Static runs
log no intermediate validation evals (`evals` is empty), so the progress-point numbers come from `hist` (every 5th step), smoothed
over the 50 training steps ending at the point -- the same smoothing as the agent's own train_curve_smoothed50 report.
Pre-declared (iteration 13): every tuning run on disk is used whatever its loss; nothing is dropped.

Iteration 14 (branch b60a221): the 14 run JSONs are not on this branch's history; they were recovered verbatim with
`git show 148632f:results/tuning/runs/<f>` (the s100-101 files are byte-identical in dd92f2d). The checkpoints they name are on
disk under results/tuning/ckpt/ (md5s in results/md5/tuning_ckpts.md5). The table feeds --lr_prior_v3 (src/controllers.py)."""
import glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET = 300023808
PROGRESS = (0.3, 0.6, 0.9)
DIVERGED = 5.0


def train_at(hist, p):
    """mean training loss of the logged steps within the 50 training steps ending at progress p (hist holds every 5th step)."""
    step_p = max(x["s"] for x in hist if x["t"] <= p * BUDGET)
    w = [x["l"] for x in hist if step_p - 50 < x["s"] <= step_p]
    return float(np.mean(w))


rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results/tuning/runs/tune_wsd_lr*_gpt2_small_s*.json"))):
    d = json.load(open(f))
    assert d["seed"] >= 100, f
    assert d["tokens_processed_total"] == BUDGET, f
    r = d["start_recipe"]
    assert (r["decay_start"], r["decay_shape"], r["min_lr_ratio"], r["wd"], r["clip"]) == (0.6, "linear", 0.0, 0.1, 1.0), f
    rows.append(dict(peak_lr=r["peak_lr"], seed=d["seed"], final_val_loss=d["val_loss"], source=os.path.relpath(f, ROOT),
                     train_loss_at={f"{int(p*100)}%": round(train_at(d["hist"], p), 4) for p in PROGRESS}))
rows.sort(key=lambda x: (x["peak_lr"], x["seed"]))
seeds = sorted({x["seed"] for x in rows})
assert len(rows) == 14, len(rows)  # {1.0,1.5,2.0}e-3 x s100-103 + 3.0e-3 x s100-101
summary = []
for lr in sorted({x["peak_lr"] for x in rows}):
    g = [x for x in rows if x["peak_lr"] == lr]
    v = np.array([x["final_val_loss"] for x in g])
    summary.append(dict(peak_lr=lr, n=len(g), seeds=[x["seed"] for x in g], mean_final_val=round(float(v.mean()), 4),
                        sd_final_val=round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                        min_final_val=round(float(v.min()), 4), max_final_val=round(float(v.max()), 4),
                        n_diverged=int((v > DIVERGED).sum()),
                        mean_train_loss_smoothed50_at={k: round(float(np.mean([x["train_loss_at"][k] for x in g])), 4)
                                                      for k in g[0]["train_loss_at"]}))
out = dict(rows=rows, summary=summary, seeds=seeds,
           note=f"tuning seeds {seeds[0]}-{seeds[-1]} only; final val_loss on the agent validation split; static WSD recipe "
           "(warmup 200, constant, linear decay over the last 40% to 0, wd 0.1, clip 1.0); never scored, not in final_runs.json; "
           f"diverged = final val > {DIVERGED}; train_loss_at = 50-step-smoothed training loss at that budget fraction")
json.dump(out, open(os.path.join(ROOT, "results/tuning/prior_table.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------
# Iteration 18: paired cooldown-shape comparison (results/tuning/runs/cd_{linear,sqrt,cosine}_lr2.0e-3_gpt2_small_s10N.json).
# Every branch resumes the SAME 60% state of its tuning seed (cd_stable_lr2.0e-3, harness --save_state_at_frac 0.6 / --init_state),
# so within-seed differences isolate the cooldown shape. Written to results/tuning/prior_table_v4.json = prior_table.json + a
# `cooldown_paired` section (prior_table.json itself is left as is; --lr_prior_v3 keeps reading it). Pre-declared: every branch on
# disk is used whatever its loss. Differences are shape - linear (negative = lower loss than linear); gain = linear - shape.
SHAPES = ("linear", "sqrt", "cosine")
CD_KEYS = ("last", "ema_0.98", "ema_0.99", "ema_0.995")


def cooldown_paired():
    br = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results/tuning/runs/cd_*_lr2.0e-3_gpt2_small_s*.json"))):
        d = json.load(open(f))
        sh = d["arm"].split("_")[1]
        if sh not in SHAPES:
            continue
        assert d["seed"] >= 100 and d["tokens_processed_total"] == BUDGET, f
        r, st = d["final_recipe"], d["init_state"]
        assert (r["peak_lr"], r["decay_start"], r["decay_shape"], r["min_lr_ratio"], r["wd"], r["clip"]) == (0.002, 0.6, sh, 0.0, 0.1, 1.0), f
        assert st["resumed_step"] == 5494, f
        e = d["branch_eval_val_final_split"]
        br[(sh, d["seed"])] = dict(shape=sh, seed=d["seed"], source=os.path.relpath(f, ROOT), state=st["path"],
                                   final_val={k: e[k] for k in CD_KEYS},
                                   train_loss_smoothed50_at_end=round(train_at(d["hist"], 1.0), 4))
    if not br:
        return None
    seeds = sorted({s for (_, s) in br})
    assert all(("linear", s) in br for s in seeds), "every seed needs its linear (reference) branch"
    paired = []
    for sh in SHAPES[1:]:
        ss = [s for s in seeds if (sh, s) in br]
        if not ss:
            continue
        row = dict(shape=sh, vs="linear", n=len(ss), seeds=ss)
        for k in ("last", "ema_0.99"):
            dif = np.array([br[(sh, s)]["final_val"][k] - br[("linear", s)]["final_val"][k] for s in ss])
            row[k] = dict(per_seed_diff=[round(float(x), 4) for x in dif], mean_diff=round(float(dif.mean()), 4),
                          sd_diff=round(float(dif.std(ddof=1)), 4) if len(dif) > 1 else None,
                          n_seeds_lower_than_linear=int((dif < 0).sum()))
        paired.append(row)
    return dict(branches=sorted(br.values(), key=lambda x: (SHAPES.index(x["shape"]), x["seed"])), paired=paired, seeds=seeds,
                note="tuning seeds only; each seed: one static run (peak 2e-3 after 200-step warmup, wd 0.1, clip 1.0) trained to 60% of "
                     "the 300M-token budget, state saved; every branch resumes that identical state and decays 2e-3 -> 0 over the last "
                     "40% with the given shape (linear 1-q, sqrt 1-sqrt(q), cosine 0.5(1+cos(pi q))). final_val = validation loss "
                     "(agent split, 524K tokens) of the last weights and of each EMA; diff = shape - linear (negative = better than linear)")


cp = cooldown_paired()
if cp is not None:
    out4 = dict(out, cooldown_paired=cp)
    json.dump(out4, open(os.path.join(ROOT, "results/tuning/prior_table_v4.json"), "w"), indent=1)
    print(json.dumps(cp["paired"], indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------
# Iteration 19: paired cooldown-OPTIMIZER screen (results/tuning/runs/co_*_gpt2_small_s10N.json). Every branch resumes the SAME 60%
# state as iteration 18 (cd_stable_lr2.0e-3, step 5494), keeps the linear 0.6 -> 0 decay, and applies the candidate's agent ops right
# after resume through harness.apply_ops (--resume_ops = what the agent would issue at its 60% decision). Control C0 = the
# iteration-18 cd_linear branch of the same seed (no op); co_c0_none = a same-job rerun of C0 (nondeterminism check, NOT the control).
# gain = C0 - candidate (positive = candidate has LOWER val loss). Pre-declared gate (planning.md, iteration 19): GO iff some candidate
# has mean gain >= +0.002 on EMA-0.99 val AND gain > 0 on 4/4 seeds (s100-103). Every branch on disk is used whatever its loss.
CO_CANDS = {"co_c1_wd0.2": "C1 set_wd 0.2", "co_c2_wd0": "C2 set_wd 0.0", "co_c3_beta2_0.99": "C3 set_beta2 0.99",
            "co_c4_batch2": "C4 set_batch batch_mult 2 (64 seqs/step)"}
GATE_MIN_GAIN, GATE_KEY = 0.002, "ema_0.99"


def _co_branch(f):
    d = json.load(open(f))
    assert d["seed"] >= 100 and d["tokens_processed_total"] == BUDGET, f
    assert d["init_state"]["resumed_step"] == 5494, f
    return d


def cooldown_opt_paired():
    c0 = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results/tuning/runs/cd_linear_lr2.0e-3_gpt2_small_s*.json"))):
        d = _co_branch(f)
        c0[d["seed"]] = dict(source=os.path.relpath(f, ROOT), final_val={k: d["branch_eval_val_final_split"][k] for k in CD_KEYS})
    br, rerun = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "results/tuning/runs/co_*_gpt2_small_s*.json"))):
        d = _co_branch(f)
        arm = d["arm"]
        r = d["resume_ops"]
        assert (r["rec_before"]["peak_lr"], r["rec_before"]["decay_start"], r["rec_before"]["decay_shape"], r["rec_before"]["wd"]) == (0.002, 0.6, "linear", 0.1), f
        e = dict(arm=arm, seed=d["seed"], ops=r["ops"], rec_after=r["rec_after"], main_steps=d["main_steps"], source=os.path.relpath(f, ROOT),
                 final_val={k: d["branch_eval_val_final_split"][k] for k in CD_KEYS}, gpu=d["gpu"])
        (rerun if arm == "co_c0_none" else br).append(e)
    if not br and not rerun:
        return None
    paired = []
    for arm, label in CO_CANDS.items():
        g = sorted([b for b in br if b["arm"] == arm and b["seed"] in c0], key=lambda b: b["seed"])
        if not g:
            continue
        row = dict(candidate=arm, label=label, ops=g[0]["ops"], vs="C0 (iteration-18 cd_linear branch, same seed, no op)", n=len(g),
                   seeds=[b["seed"] for b in g])
        for k in CD_KEYS:
            gain = np.array([c0[b["seed"]]["final_val"][k] - b["final_val"][k] for b in g])
            row[k] = dict(per_seed_gain=[round(float(x), 4) for x in gain], mean_gain=round(float(gain.mean()), 4),
                          sd_gain=round(float(gain.std(ddof=1)), 4) if len(gain) > 1 else None, n_seeds_better_than_c0=int((gain > 0).sum()))
        gk = row[GATE_KEY]
        row["gate_pass"] = bool(len(g) == 4 and gk["mean_gain"] >= GATE_MIN_GAIN and gk["n_seeds_better_than_c0"] == 4)
        paired.append(row)
    nondet = [dict(seed=x["seed"], c0_rerun=x["final_val"], c0=c0[x["seed"]]["final_val"],
                   rerun_minus_c0={k: round(x["final_val"][k] - c0[x["seed"]]["final_val"][k], 4) for k in CD_KEYS}) for x in rerun if x["seed"] in c0]
    return dict(c0={str(s): v for s, v in sorted(c0.items())}, branches=sorted(br, key=lambda b: (b["arm"], b["seed"])), paired=paired,
                nondeterminism_check=nondet,
                gate=dict(rule=f"GO iff mean gain >= +{GATE_MIN_GAIN} on {GATE_KEY} val AND gain > 0 on 4/4 tuning seeds (s100-103)",
                          go=any(p["gate_pass"] for p in paired), passing=[p["candidate"] for p in paired if p["gate_pass"]]),
                note="tuning seeds only; every branch resumes the identical 60% state (static peak 2e-3, wd 0.1, beta2 0.95, clip 1.0, "
                     "32 seqs/step; step 5494) and decays 2e-3 -> 0 linearly over the last 40%; the candidate's ops are applied at the "
                     "resume point with the same apply_ops used for agent decisions. final_val = val loss (agent split, 524K tokens) of the "
                     "last weights and of each EMA; gain = C0 - candidate (positive = better than the static cooldown)")


co = cooldown_opt_paired()
if co is not None:
    out5 = dict(json.load(open(os.path.join(ROOT, "results/tuning/prior_table_v4.json"))), cooldown_opt_paired=co)
    json.dump(out5, open(os.path.join(ROOT, "results/tuning/prior_table_v5.json"), "w"), indent=1)
    print(json.dumps(dict(paired=[{k: p[k] for k in ("candidate", "n", "ema_0.99", "last", "gate_pass")} for p in co["paired"]],
                          nondeterminism=co["nondeterminism_check"], gate=co["gate"]), indent=1))
