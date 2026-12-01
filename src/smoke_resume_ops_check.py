"""Iteration 19: checks for the --resume_ops smoke (scripts/smoke_resume_ops.sbatch). Login-node safe (reads JSON only)."""
import json, os, sys
import numpy as np

D = sys.argv[1]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = 32768
ref = json.load(open(os.path.join(ROOT, "results/tuning/runs/cd_stable_lr2.0e-3_gpt2_small_s100.json")))
out, ok = {}, True
for name, ops_key, want in (("smk_c1_wd0.2", "wd", 0.2), ("smk_c4_batch2", "batch_mult", 2)):
    d = json.load(open(os.path.join(D, "runs", f"{name}_gpt2_small_s100.json")))
    r = d["resume_ops"]
    h = d["hist"]  # every 5th step (restored pre-resume history + new steps)
    pre = [x for x in h if x["s"] < 5494][-10:]
    post = [x for x in h if x["s"] >= 5494][:10]
    dt = np.diff([x["t"] for x in post]) / np.diff([x["s"] for x in post])
    c = dict(resumed_step=d["init_state"]["resumed_step"], rec_after=r["rec_after"], applied_wd_last_step=d["applied_wd_last_step"],
             pre_loss_mean=round(float(np.mean([x["l"] for x in pre])), 4), post_loss_mean=round(float(np.mean([x["l"] for x in post])), 4),
             post_lr_first=post[0]["lr"], tokens_per_step_after=sorted(set(dt.tolist())), main_steps=d["main_steps"])
    c["op_applied"] = r["rec_after"][ops_key] == want and (ops_key != "wd" or d["applied_wd_last_step"] == want)
    c["loss_continues"] = abs(c["post_loss_mean"] - c["pre_loss_mean"]) < 0.15
    c["pre_matches_reference_hist"] = pre == [x for x in ref["hist"] if x["s"] < 5494][-10:]
    c["tokens_ok"] = c["tokens_per_step_after"] == [TOK * (2 if ops_key == "batch_mult" else 1)]
    c["lr_continues_decay"] = 0.0019 < c["post_lr_first"] <= 0.002
    for k in ("op_applied", "loss_continues", "pre_matches_reference_hist", "tokens_ok", "lr_continues_decay"):
        ok &= bool(c[k])
    out[name] = c
out["all_ok"] = bool(ok)
json.dump(out, open(os.path.join(D, "smoke_resume_ops_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
