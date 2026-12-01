"""Iteration 16 schedule-equivalence tool (CPU only, no training; run inside Slurm).

Re-executes the harness main loop WITHOUT training: for every main step it records exactly what Trainer.train_step would apply
(lr = harness.lr_at(rec, step, p), weight decay of the matrix group = rec["wd"], clip = rec.get("clip", 1.0), AdamW beta2 from the
optimizer param groups as reset by apply_ops), and at every decision point it applies ops through the real harness functions
(harness.decision_points, harness.step0_filter, harness.apply_ops; the gate uses controllers.Scripted).

Modes
  --mode attempt2  : (a) replay the logged ops of attempt-2 (cf3bf83) agent seeds, diff vs the static 2e-3 rule, and cross-check the
                     reconstruction against the LR each run actually logged (run JSON hist, every 5th step).
  --mode gate      : (b) scripted ops step-0 set_lr 2e-3 + 10% start_decay(0.6, linear, floor 0) under the live flag set vs static 2e-3;
                     PASS iff max |dLR| < 1e-9 and wd/clip/beta2 identical over all 9156 steps. Also checks step-0 refusal/no-ramp.
  --mode live      : replay the logged ops of the iteration-16 live seeds (results/decisions) and diff vs static 2e-3 + own hist.
"""
import argparse, json, os, sys, types
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
from controllers import Scripted, action_name  # noqa: E402

ROOT = H.ROOT
START = {"peak_lr": 0.0006, "wd": 0.1, "clip": 1.0, "decay_start": 0.9, "decay_shape": "linear", "min_lr_ratio": 0.1}
STATIC2 = {"peak_lr": 0.002, "wd": 0.1, "clip": 1.0, "decay_start": 0.6, "decay_shape": "linear", "min_lr_ratio": 0.0}


class FakeTrainer:
    """The attributes of harness.Trainer that apply_ops / lr_at touch, without a model."""
    def __init__(self, rec, lr_ramp_steps=0):
        self.rec = dict(rec); self.step = 0; self.tokens_total = 0
        self.lr_ramp_steps = lr_ramp_steps; self.lr_ramps = []
        self.final_mode = {"mode": "last"}; self.ema_extra_betas = [0.99, 0.995]
        self.opt = types.SimpleNamespace(param_groups=[dict(betas=(0.9, rec.get("beta2", 0.95))), dict(betas=(0.9, rec.get("beta2", 0.95)))])
    p = property(lambda self: self.tokens_total / H.BUDGET)
    def accum(self):
        return int(self.rec.get("batch_mult", 1))
    def can_step(self):
        return self.tokens_total + H.TOK_PER_STEP * self.accum() <= H.BUDGET
    def ema_params(self, b):
        return [0]  # any non-None: set_final_weights beta accepted (irrelevant for the schedule)
    def rollback(self, di):
        raise RuntimeError("rollback in a logged run: schedule replay would need the data index; not supported")


def simulate(rec, args=None, controller=None, logged=None):
    """Mirror of harness.run()'s loop. `logged` = list of decision-log entries (ops re-issued per index, tokens_seen checked)."""
    tr = FakeTrainer(rec, int(getattr(args, "lr_ramp_steps", 0) or 0) if args else 0)
    dps = H.decision_points(args, controller) if args else []
    step0 = bool(args and getattr(args, "step0_decision", False))
    S = dict(lr=[], wd=[], clip=[], beta2=[], batch_mult=[])
    di, decisions = 0, []

    def decision():
        nonlocal di
        at0 = step0 and tr.step == 0 and tr.tokens_total == 0
        if logged is not None:
            e = logged[di]
            assert e["decision_index"] == di and e["tokens_seen"] == tr.tokens_total, (di, e["tokens_seen"], tr.tokens_total)
            assert "branch_probe" not in (e.get("tools_used") or []), "probe tokens would shift p; extend the replay"
            ops = list((e.get("action_args") or {}).get("ops", []))
            if e.get("op_refused"):
                ops = ops + list(e["op_refused"])  # re-issue what the agent asked for; the filter must refuse it again
        else:
            ops = controller.decide(di, dict(main_step=tr.step, tokens_total=tr.tokens_total, progress=round(tr.p, 4)), tr)["ops"]
        refused = None
        if at0:
            ops, refused = H.step0_filter(ops)
        if args and getattr(args, "final_at_end", False) and di == len(dps) - 1:
            ops = [o for o in ops if o.get("op") == "set_final_weights"]
        if logged is not None:
            assert ops == (logged[di].get("action_args") or {}).get("ops", []), (di, ops)
        tr.rec = H.apply_ops(tr.rec, ops, tr)
        decisions.append(dict(decision_index=di, step=tr.step, progress=round(tr.p, 4), action=action_name(ops), ops=ops,
                              refused=refused, recipe_after={k: v for k, v in tr.rec.items()}))
        di += 1

    if step0 and dps and dps[0] == 0.0:
        decision()
    while tr.can_step():
        S["lr"].append(H.lr_at(tr.rec, tr.step, tr.p))          # Trainer.train_step: lr for this step
        S["wd"].append(tr.rec["wd"])                               # param_groups[0]["weight_decay"] = rec["wd"]
        c = tr.rec.get("clip", 1.0); S["clip"].append(c if c and c > 0 else 1e9)
        S["beta2"].append(tr.opt.param_groups[0]["betas"][1])
        S["batch_mult"].append(tr.accum())
        tr.tokens_total += H.TOK_PER_STEP * tr.accum()
        tr.step += 1
        if dps and di < len(dps) and tr.p >= dps[di] - 1e-9:
            decision()
    if args and getattr(args, "final_at_end", False) and di == len(dps) - 1:
        decision()
    return {k: np.array(v, dtype=float) for k, v in S.items()}, decisions, tr


def diff(a, b, name_a="agent", name_b="static"):
    out = {}
    n = min(len(a["lr"]), len(b["lr"]))
    out["n_steps"] = [len(a["lr"]), len(b["lr"])]
    for k in ("lr", "wd", "clip", "beta2", "batch_mult"):
        d = np.abs(a[k][:n] - b[k][:n])
        idx = np.nonzero(d > 1e-12)[0]
        out[k] = dict(max_abs_diff=float(d.max()) if n else None, n_steps_differ=int(len(idx)),
                      first_step_differ=int(idx[0]) if len(idx) else None, last_step_differ=int(idx[-1]) if len(idx) else None)
    lr_a, lr_b = a["lr"][:n], b["lr"][:n]
    out["lr"]["end_lr"] = {name_a: float(lr_a[-1]), name_b: float(lr_b[-1])}
    out["lr"]["sum_lr_ratio"] = float(lr_a.sum() / lr_b.sum())
    # integrated LR difference by phase (first 600 steps / constant / decay)
    for lo, hi, nm in ((0, 600, "steps_0_600"), (600, 5493, "steps_600_5493"), (5493, n, "steps_5493_end")):
        out["lr"][f"sum_diff_{nm}"] = float((lr_a[lo:hi] - lr_b[lo:hi]).sum())
    return out


def vs_hist(S, run_json):
    """Reconstructed LR vs the LR the run logged (hist keeps every 5th step: s, lr)."""
    d = json.load(open(run_json))
    h = d["hist"]
    dd = np.array([abs(S["lr"][x["s"]] - x["lr"]) for x in h])
    return dict(run=os.path.relpath(run_json, ROOT), n_logged=len(h), max_abs_diff_vs_logged_lr=float(dd.max()),
                main_steps=d["main_steps"], tokens_processed_total=d["tokens_processed_total"])


def mk_args(**kw):
    a = dict(cadence=0.1, extra_decision_fracs="", step0_decision=False, lr_ramp_steps=0, final_at_end=False)
    a.update(kw); return types.SimpleNamespace(**a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["attempt2", "gate", "live"], required=True)
    ap.add_argument("--src", default=None, help="attempt2: directory with decisions/ and runs/ of cf3bf83 (extracted with git show)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    static, _, _ = simulate(STATIC2)  # static arm: no controller, no decisions
    res = dict(mode=a.mode, static_recipe=STATIC2, budget_steps=len(static["lr"]))
    st_hist = {s: os.path.join(ROOT, f"results/runs/adamw_wsd_lr2.0e-3_gpt2_small_s{s}.json") for s in range(6)}
    if a.mode in ("attempt2", "live"):
        base = a.src if a.mode == "attempt2" else os.path.join(ROOT, "results")
        flags = (mk_args(extra_decision_fracs="0.03,1.0", lr_ramp_steps=300, final_at_end=True) if a.mode == "attempt2" else
                 mk_args(extra_decision_fracs="1.0", step0_decision=True, lr_ramp_steps=300, final_at_end=True))
        res["flags"] = vars(flags); res["seeds"] = {}
        for s in range(6):
            logp = os.path.join(base, "decisions", f"claude_agent_gpt2_small_s{s}.jsonl")
            logged = [json.loads(l) for l in open(logp) if l.strip()]
            rj = json.load(open(os.path.join(base, "runs", f"claude_agent_gpt2_small_s{s}.json")))
            S, decs, tr = simulate(rj["start_recipe"], flags, controller=object(), logged=logged)
            assert tr.rec == {k: v for k, v in rj["final_recipe"].items()}, (s, tr.rec, rj["final_recipe"])
            r = dict(decisions=[dict(i=d["decision_index"], step=d["step"], progress=d["progress"], action=d["action"], ops=d["ops"],
                                     refused=d["refused"]) for d in decs if d["action"] != "continue" or d["refused"]],
                     final_recipe=tr.rec, lr_ramps=tr.lr_ramps,
                     diff_vs_static_2e3=diff(S, static),
                     reconstruction_vs_own_logged_lr=vs_hist(S, os.path.join(base, "runs", f"claude_agent_gpt2_small_s{s}.json")),
                     static_reconstruction_vs_static_logged_lr=vs_hist(static, st_hist[s]))
            lr = S["lr"]
            r["realised_lr_at"] = {str(k): float(lr[k]) for k in (0, 199, 200, 275, 425, 574, 575, 1000, 5492, 5493, 7000, 9000, 9155) if k < len(lr)}  # iter 19: batch_mult 2 => fewer steps
            r["static_lr_at"] = {k: float(static["lr"][int(k)]) for k in r["realised_lr_at"]}
            res["seeds"][str(s)] = r
    else:
        flags = mk_args(extra_decision_fracs="1.0", step0_decision=True, lr_ramp_steps=300, final_at_end=True)
        res["flags"] = vars(flags)
        assert H.decision_points(flags, object()) == [0.0] + [round(0.1 * i, 6) for i in range(1, 10)] + [1.0] or \
            len(H.decision_points(flags, object())) == 11
        res["decision_points"] = H.decision_points(flags, object())
        script = {0: [dict(op="set_lr", peak_lr=0.002)], 1: [dict(op="start_decay", at_fraction=0.6, shape="linear", min_lr_ratio=0.0)],
                  10: [dict(op="set_final_weights", mode="ema", beta=0.99)]}
        ctrl = Scripted(json.dumps(script))
        S, decs, tr = simulate(START, flags, controller=ctrl)
        g = diff(S, static)
        ok = (len(S["lr"]) == len(static["lr"]) == H.BUDGET_STEPS and g["lr"]["max_abs_diff"] < 1e-9 and
              all(g[k]["max_abs_diff"] == 0.0 for k in ("wd", "clip", "beta2", "batch_mult")))
        res["gate_b"] = dict(script=script, n_decisions=len(decs), diff=g, lr_ramps=tr.lr_ramps, final_recipe=tr.rec,
                             decisions=[dict(i=d["decision_index"], step=d["step"], progress=d["progress"], action=d["action"]) for d in decs],
                             tolerance="max |dLR| < 1e-9; wd/clip/beta2/batch_mult identical", PASS=bool(ok))
        # refusal checks: step-0 compound -> only set_lr applied; start_decay/set_wd/set_final_weights refused; no ramp at step 0
        ctrl2 = Scripted(json.dumps({0: [dict(op="set_lr", peak_lr=0.002), dict(op="start_decay", at_fraction=0.6, shape="linear", min_lr_ratio=0.0),
                                         dict(op="set_wd", value=0.05), dict(op="set_final_weights", mode="ema")],
                                     1: [dict(op="start_decay", at_fraction=0.6, shape="linear", min_lr_ratio=0.0)]}))
        S2, decs2, tr2 = simulate(START, flags, controller=ctrl2)
        g2 = diff(S2, static)
        ok2 = (decs2[0]["action"] == "set_lr" and len(decs2[0]["refused"]) == 3 and decs2[0]["recipe_after"]["decay_start"] == 0.9
               and decs2[0]["recipe_after"]["wd"] == 0.1 and tr2.final_mode == {"mode": "last"} and not tr2.lr_ramps
               and g2["lr"]["max_abs_diff"] < 1e-9)
        res["refusal_check"] = dict(step0_ops=ctrl2.ops[0], applied=decs2[0]["ops"], refused=decs2[0]["refused"], lr_ramps=tr2.lr_ramps,
                                    max_abs_lr_diff_vs_static=g2["lr"]["max_abs_diff"], PASS=bool(ok2))
        # a later LR raise still ramps (the ramp code is kept for later set_lr increases)
        ctrl3 = Scripted(json.dumps({0: [dict(op="set_lr", peak_lr=0.001)], 1: [dict(op="set_lr", peak_lr=0.002)]}))
        S3, decs3, tr3 = simulate(START, flags, controller=ctrl3)
        res["later_raise_ramps"] = dict(lr_ramps=tr3.lr_ramps, PASS=bool(len(tr3.lr_ramps) == 1 and tr3.lr_ramps[0]["start_step"] > 0))
        # default flags (no step0) through decision_points: unchanged list
        res["default_points_unchanged"] = H.decision_points(mk_args(extra_decision_fracs="0.03,1.0"), object())
        res["static_reconstruction_vs_static_logged_lr"] = {str(s): vs_hist(static, st_hist[s]) for s in range(6)}
        res["PASS"] = bool(ok and ok2 and res["later_raise_ramps"]["PASS"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k in ("mode", "PASS", "gate_b", "refusal_check", "later_raise_ramps")}, indent=1)[:6000])
    if a.mode != "gate":
        for s, r in res["seeds"].items():
            d = r["diff_vs_static_2e3"]
            print(f"seed {s}: lr steps differ {d['lr']['n_steps_differ']} (first {d['lr']['first_step_differ']}, last {d['lr']['last_step_differ']}, "
                  f"max {d['lr']['max_abs_diff']:.3g}); wd/clip/beta2 differ {d['wd']['n_steps_differ']}/{d['clip']['n_steps_differ']}/"
                  f"{d['beta2']['n_steps_differ']}; sumLR ratio {d['lr']['sum_lr_ratio']:.5f}; recon vs logged max "
                  f"{r['reconstruction_vs_own_logged_lr']['max_abs_diff_vs_logged_lr']:.3g}")


if __name__ == "__main__":
    main()
