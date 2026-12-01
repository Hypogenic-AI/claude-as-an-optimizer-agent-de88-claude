"""Iteration 18 smoke check for --save_state_at_frac / --init_state (job scripts/smoke_state.sbatch). Reads only the smoke run JSONs.
Pass criteria (pre-declared): (a) the stable run stopped at step 229 (first step with p >= 0.025); (b) the resumed runs' hist equals the
stable hist up to the save point and continues at data step 229 (same step indices as the control); (c) resumed-linear LR == control LR
at every logged step and its loss at the first logged resumed step is within 0.01 of the control (same GPU, same job), mean |diff|
over steps 230-399 <= 0.01, final val (vb_final) within 0.01 of the control; (d) resumed-sqrt LR follows 2e-3*(1-sqrt(q)) after step 275
and equals the control before it; (e) branch_eval holds last + EMA 0.98/0.99/0.995."""
import json, math, os, sys
import numpy as np
D = sys.argv[1]
L = lambda a: json.load(open(os.path.join(D, "runs", f"{a}_gpt2_small_s100.json")))
c, s, rl, rs = L("smk_control"), L("smk_stable"), L("smk_resume_linear"), L("smk_resume_sqrt")
BUD, TOK = 300023808, 32768
out, ok = {}, True
def chk(name, cond, val=None):
    global ok
    out[name] = dict(ok=bool(cond), value=val); ok &= bool(cond)
chk("a_stable_stopped_at_229", s["saved_state"]["step"] == 229 and s["main_steps"] == 229, s["saved_state"])
hc = {x["s"]: x for x in c["hist"]}; hl = {x["s"]: x for x in rl["hist"]}; hs = {x["s"]: x for x in rs["hist"]}; hst = {x["s"]: x for x in s["hist"]}
pre = [k for k in hst]
chk("b_prefix_identical", all(hl[k] == hst[k] and hs[k] == hst[k] for k in pre), len(pre))
chk("b_same_step_indices", sorted(hl) == sorted(hc) == sorted(hs) and rl["main_steps"] == c["main_steps"] == 400, [rl["main_steps"], c["main_steps"]])
chk("b_resumed_at_229", rl["init_state"]["resumed_step"] == 229 and rl["init_state"]["resumed_tokens_total"] == 229 * TOK, rl["init_state"])
post = [k for k in sorted(hc) if k >= 229]
chk("c_lr_identical", all(abs(hl[k]["lr"] - hc[k]["lr"]) < 1e-15 for k in hc), None)
d = [hl[k]["l"] - hc[k]["l"] for k in post]
chk("c_first_resumed_loss", abs(d[0]) <= 0.01, dict(step=post[0], resumed=hl[post[0]]["l"], control=hc[post[0]]["l"]))
chk("c_mean_abs_diff_230_399", float(np.mean(np.abs(d))) <= 0.01, round(float(np.mean(np.abs(d))), 5))
chk("c_final_val", abs(rl["val_loss_last_weights"] - c["val_loss_last_weights"]) <= 0.01, [rl["val_loss_last_weights"], c["val_loss_last_weights"]])
def sq(step):
    p = step * TOK / BUD
    if step < 200: return 2e-3 * (step + 1) / 200
    if p < 0.03: return 2e-3
    q = min(1.0, (p - 0.03) / 0.97); return 2e-3 * (1 - math.sqrt(q))
chk("d_sqrt_lr", all(abs(hs[k]["lr"] - sq(k)) < 1e-12 for k in hs), [(k, hs[k]["lr"]) for k in sorted(hs)[-2:]])
chk("d_sqrt_differs_after_275", all(hs[k]["lr"] < hc[k]["lr"] for k in hs if k > 280), None)
be = rl.get("branch_eval_val_final_split", {})
chk("e_branch_eval", set(be) == {"last", "ema_0.98", "ema_0.99", "ema_0.995"} and all(v is not None for v in be.values()), be)
out["PASS"] = bool(ok)
json.dump(out, open(os.path.join(D, "smoke_state_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)
