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
