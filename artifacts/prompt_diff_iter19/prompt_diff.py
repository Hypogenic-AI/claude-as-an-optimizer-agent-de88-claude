"""Iteration 19 login-node prompt check (string building only; no training, no Claude call).
(1) --cooldown_opt_prior off: every prompt == parent b9837cf byte-for-byte, over all flag combinations used so far;
(2) live iteration-17 flags + --cooldown_opt_prior results/tuning/prior_table_v5.json: dumps the step-0 and 60% prompts and the
    diff vs the parent's (must be exactly one added paragraph)."""
import difflib, importlib.util, itertools, os, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.ROOT = ROOT; return m
head = load(os.path.join(HERE, "controllers_b9837cf.py"), "ctrl_head")
new = load(os.path.join(ROOT, "src/controllers.py"), "ctrl_new")
def args(**kw):
    base = dict(model="claude-opus-5-5", variant="full", arm="promptdiff_tmp", arch="gpt2_small", seed=0, cadence=0.1, lr_prior=False,
                probe_min_frac=0.0, uw_fix=False, ema_extra_betas="", final_at_end=False, replay_decisions=None, lr_prior_v3=None,
                lr_ramp_steps=0, step0_decision=False, cooldown_opt_prior=None)
    base.update(kw); return types.SimpleNamespace(**base)
DP = [0.0] + [round(0.1 * i, 6) for i in range(1, 10)] + [1.0]
reps = [dict(progress=0.1, main_step=916, tokens_total=30015488, arch="gpt2_small", val_history=[dict(val=6.31), dict(val=5.0)]),
        dict(progress=0.6, main_step=5494, tokens_total=180027392, arch="gpt2_small", val_history=[dict(val=6.31), dict(val=4.0)]),
        dict(progress=1.0, main_step=9156, tokens_total=300023808, arch="gpt2_small", val_history=[dict(val=3.9)],
             final_review=dict(progress=1.0, remaining_main_steps=0, remaining_tokens=0, val_current_weights=3.9))]
n = 0
for lp, pm, uw, eb, fae, var, s0 in itertools.product([False, True], [0.0, 0.08], [False, True], ["", "0.99,0.995"], [False, True],
                                                      ["full", "notools"], [False, True]):
    kw = dict(lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300) if lp else {}
    a = args(lr_prior=lp, probe_min_frac=pm, uw_fix=uw, ema_extra_betas=eb, final_at_end=fae, variant=var, step0_decision=s0, **kw)
    cr, cn = head.Claude(a), new.Claude(a)
    for c in (cr, cn):
        c.set_decision_points(DP)
    for rep in reps:
        for tres in (None, {"x": 1}):
            assert cr._prompt(rep, tres) == cn._prompt(rep, tres), (lp, pm, uw, eb, fae, var, s0, rep["progress"])
            n += 1
print(f"(1) OK: {n} prompts byte-identical with --cooldown_opt_prior off (vs parent b9837cf)")
live = dict(lr_prior=True, probe_min_frac=0.08, uw_fix=True, ema_extra_betas="0.99,0.995", final_at_end=True,
            lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300, step0_decision=True)
ch = head.Claude(args(**live)); ch.set_decision_points(DP)
cn = new.Claude(args(cooldown_opt_prior="results/tuning/prior_table_v5.json", **live)); cn.set_decision_points(DP)
ph, pn = ch._prompt(reps[1]), cn._prompt(reps[1])
open(os.path.join(HERE, "prompt_60pct_cooldown_opt.txt"), "w").write(pn)
d = "".join(difflib.unified_diff(ph.splitlines(True), pn.splitlines(True), "parent_b9837cf_at_60pct", "iter19_at_60pct"))
open(os.path.join(HERE, "diff_parent_vs_iter19_60pct.txt"), "w").write(d)
added = [l for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")]
removed = [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
assert not removed and cn.cooldown_opt_text in pn and pn.replace(cn.cooldown_opt_text + "\n\n", "", 1) == ph, "flag must only ADD the paragraph"
print("(2) OK: flag on only adds the COOLDOWN OPTIMIZER EVIDENCE paragraph:\n" + "\n".join(added))
