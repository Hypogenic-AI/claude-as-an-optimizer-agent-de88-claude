"""Iteration 16 login-node prompt check (string building only; no training, no Claude call).
(1) all new flags off (--lr_prior_v3 None, --lr_ramp_steps 0, --step0_decision off): every prompt == HEAD b60a221 byte-for-byte;
(2) --lr_prior_v3 + --lr_ramp_steps 300 on, --step0_decision off: every prompt == attempt-2 cf3bf83 byte-for-byte;
(3) --step0_decision on (live flag set): dumps the step-0 and 10% prompts and their diff vs the attempt-2 3% / 10% prompts."""
import difflib, importlib.util, itertools, os, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.ROOT = ROOT; return m
head = load(os.path.join(HERE, "controllers_b60a221.py"), "ctrl_head")
att2 = load(os.path.join(HERE, "controllers_cf3bf83.py"), "ctrl_att2")
new = load(os.path.join(ROOT, "src/controllers.py"), "ctrl_new")
def args(**kw):
    base = dict(model="claude-opus-5-5", variant="full", arm="promptdiff_tmp", arch="gpt2_small", seed=0, cadence=0.1, lr_prior=False,
                probe_min_frac=0.0, uw_fix=False, ema_extra_betas="", final_at_end=False, replay_decisions=None, lr_prior_v3=None,
                lr_ramp_steps=0, step0_decision=False)
    base.update(kw); return types.SimpleNamespace(**base)
DP_OLD = [0.03] + [round(0.1 * i, 6) for i in range(1, 10)] + [1.0]
DP_NEW = [0.0] + [round(0.1 * i, 6) for i in range(1, 10)] + [1.0]
rec = {"peak_lr": 0.0006, "wd": 0.1, "clip": 1.0, "decay_start": 0.9, "decay_shape": "linear", "min_lr_ratio": 0.1}
reps = [dict(progress=0.03, main_step=275, tokens_total=9011200, arch="gpt2_small", val_history=[dict(val=6.31)]),
        dict(progress=0.1, main_step=916, tokens_total=30015488, arch="gpt2_small", val_history=[dict(val=6.31), dict(val=5.0)]),
        dict(progress=0.5, main_step=4578, tokens_total=150011904, arch="gpt2_small", val_history=[dict(val=6.31), dict(val=4.2)]),
        dict(progress=1.0, main_step=9156, tokens_total=300023808, arch="gpt2_small", val_history=[dict(val=3.9)],
             final_review=dict(progress=1.0, remaining_main_steps=0, remaining_tokens=0, val_current_weights=3.9))]
n = 0
for lp, pm, uw, eb, fae, var in itertools.product([False, True], [0.0, 0.08], [False, True], ["", "0.99,0.995"], [False, True], ["full", "notools"]):
    for mod_ref, kw in ((head, {}), (att2, dict(lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300) if lp else None)):
        if kw is None:
            continue
        a = args(lr_prior=lp, probe_min_frac=pm, uw_fix=uw, ema_extra_betas=eb, final_at_end=fae, variant=var, **kw)
        cr, cn = mod_ref.Claude(a), new.Claude(a)
        for c in (cr, cn):
            c.set_decision_points(DP_OLD)
        for rep in reps:
            for tres in (None, {"x": 1}):
                assert cr._prompt(rep, tres) == cn._prompt(rep, tres), (mod_ref.__name__, lp, pm, uw, eb, fae, var, rep["progress"])
                n += 1
print(f"(1)+(2) OK: {n} prompts byte-identical (all new flags off vs HEAD b60a221; v3+ramp300 with step0 off vs cf3bf83)")
live = dict(lr_prior=True, probe_min_frac=0.08, uw_fix=True, ema_extra_betas="0.99,0.995", final_at_end=True,
            lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300)
c2 = att2.Claude(args(**live)); c2.set_decision_points(DP_OLD)
c16 = new.Claude(args(step0_decision=True, **live)); c16.set_decision_points(DP_NEW)
empty = "empty: no training steps yet (decision at step 0, before training starts)"
rep0 = dict(budget_tokens=300023808, tokens_total=0, progress=0.0, main_step=0, remaining_tokens=300023808, current_recipe=rec,
            current_lr=None, current_lr_note="no optimizer step has been taken yet; warmup step 1 will use peak_lr/200 and step 200 reaches peak_lr",
            val_history=[dict(tok_M=0.0, step=0, val=10.98)], val_history_note="the single entry is the validation loss of the initial (untrained) weights",
            train_curve_smoothed50_every200steps=[], train_curve_note=empty, segment_stats=empty,
            update_to_weight_ratio_since_last_decision=empty, snapshots_available=[dict(decision=0, step=0, val=10.98, rollback_ok=True)],
            final_weights_mode={"mode": "last"}, arch="gpt2_small")
p0 = c16._prompt(rep0); p2_3 = c2._prompt(reps[0])
assert c16.STEP0_TEXT in p0 and c16.STEP0_TEXT not in c16._prompt(reps[1])
p16_10, p2_10 = c16._prompt(reps[1]), c2._prompt(reps[1])
open(os.path.join(HERE, "prompt_step0.txt"), "w").write(p0)
open(os.path.join(HERE, "prompt_step0run_at_10pct.txt"), "w").write(p16_10)
open(os.path.join(HERE, "diff_att2_3pct_vs_step0.txt"), "w").write("".join(difflib.unified_diff(
    p2_3.splitlines(True), p0.splitlines(True), "attempt2_at_3pct", "iter16_at_step0")))
d10 = "".join(difflib.unified_diff(p2_10.splitlines(True), p16_10.splitlines(True), "attempt2_at_10pct", "iter16_at_10pct"))
open(os.path.join(HERE, "diff_att2_10pct_vs_iter16_10pct.txt"), "w").write(d10)
print("(3) step-0 prompt dumped; 10% prompt diff vs attempt 2 (should be schedule sentence + paragraph (c) only):\n" + d10)
