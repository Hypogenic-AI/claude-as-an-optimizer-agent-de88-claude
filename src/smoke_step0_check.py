"""Iteration 16 gate (c) check (reads the smoke run JSON; no training). Pre-declared: with scripted step-0 set_lr 2e-3, the
50-step-smoothed train loss at steps 400/600/1000 is within 0.02 of tune_wsd_lr2.0e-3_gpt2_small_s100 (same seed, static 2e-3),
and the applied LR (hist, every 5th step) equals the static run's logged LR exactly for every logged step < 1200."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p)))
D = sys.argv[1] if len(sys.argv) > 1 else "results/tuning/smoke_step0"
sm = J(f"{D}/runs/smoke_step0_gpt2_small_s100.json")
ref = J("results/tuning/runs/tune_wsd_lr2.0e-3_gpt2_small_s100.json")
tl = lambda h, k: round(float(np.mean([x["l"] for x in h if k - 50 < x["s"] <= k])), 4)
rl = {x["s"]: x["lr"] for x in ref["hist"]}
lr_d = [abs(x["lr"] - rl[x["s"]]) for x in sm["hist"] if x["s"] in rl]
dec = [json.loads(l) for l in open(os.path.join(ROOT, f"{D}/decisions/smoke_step0_gpt2_small_s100.jsonl"))]
out = dict(steps=[400, 600, 1000], n_hist=len(sm["hist"]), lr_max_abs_diff_vs_static=float(max(lr_d)), lr_n_compared=len(lr_d),
           decisions=[dict(i=d["decision_index"], step=d.get("tokens_seen", 0) // 32768, progress=d["progress"], action=d["action"],
                           ops=d["action_args"].get("ops", []), op_refused=d.get("op_refused"), recipe_after=d["recipe_after"]) for d in dec],
           lr_ramps=sm.get("lr_ramps"),
           train_loss_smoothed50={k: dict(smoke_step0=tl(sm["hist"], k), static2e3_s100=tl(ref["hist"], k)) for k in (100, 200, 400, 600, 1000, 1195)},
           diff_vs_static={k: round(tl(sm["hist"], k) - tl(ref["hist"], k), 4) for k in (400, 600, 1000)},
           val_at_1200=sm["val_loss"], gpu=[sm["gpu"], ref["gpu"]])
out["lr_pass"] = out["lr_max_abs_diff_vs_static"] < 1e-9 and not sm.get("lr_ramps")
out["loss_pass"] = all(abs(v) <= 0.02 for v in out["diff_vs_static"].values())
out["GATE_c"] = "PASS" if (out["lr_pass"] and out["loss_pass"]) else "FAIL"
# diagnostic only (fix attempt, job on the reference's GPU type): a no-controller static-2e-3 control on the same GPU in the same job.
# It does NOT change the pre-declared criterion above (smoke vs tune_wsd_lr2.0e-3_s100 within 0.02).
cp = os.path.join(ROOT, D, "runs/smoke_static2e3ctl_gpt2_small_s100.json")
if os.path.exists(cp):
    ct = json.load(open(cp))
    cl = {x["s"]: x["lr"] for x in ct["hist"]}
    out["diag_control"] = dict(gpu=ct["gpu"], lr_max_abs_diff_smoke_vs_control=float(max(abs(x["lr"] - cl[x["s"]]) for x in sm["hist"] if x["s"] in cl)),
                               control_vs_reference={k: round(tl(ct["hist"], k) - tl(ref["hist"], k), 4) for k in (400, 600, 1000)},
                               smoke_vs_control={k: round(tl(sm["hist"], k) - tl(ct["hist"], k), 4) for k in (400, 600, 1000)})
json.dump(out, open(os.path.join(ROOT, D, "smoke_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
