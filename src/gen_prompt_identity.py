"""Generalization study, login-node string check (no training, no Claude call).
(1) --task gpt2_fineweb (default): every prompt of the new src/controllers.py == the frozen AutoResearch-best controller (89febca,
    artifacts/generalization/controllers_89febca.py) byte-for-byte, over all flag combinations used in the study, including the exact
    89febca live flags (--lr_prior_v3 + --cooldown_opt_prior + step0 + final_at_end + ema betas + uw_fix + probe_min_frac + ramp).
(2) dumps the step-0 / 10% / 60% / end prompts of each new task and evidence variant to artifacts/generalization/prompts/ for review.
Usage: python src/gen_prompt_identity.py [table paths for (2) as task:variant=lr_table,cooldown_table ...]"""
import importlib.util, itertools, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "artifacts/generalization")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.ROOT = ROOT; return m


frozen = load(os.path.join(OUT, "controllers_89febca.py"), "ctrl_frozen")
new = load(os.path.join(ROOT, "src/controllers.py"), "ctrl_new")


def args(**kw):
    base = dict(model="claude-opus-5-5", variant="full", arm="promptdiff_tmp", arch="gpt2_small", seed=0, cadence=0.1, lr_prior=False,
                probe_min_frac=0.0, uw_fix=False, ema_extra_betas="", final_at_end=False, replay_decisions=None, lr_prior_v3=None,
                lr_ramp_steps=0, step0_decision=False, cooldown_opt_prior=None, out_dir="results/tuning/promptcheck")
    base.update(kw); return types.SimpleNamespace(**base)


DP = [0.0] + [round(0.1 * i, 6) for i in range(1, 10)] + [1.0]
def reps(arch, budget):
    return [dict(progress=0.0, main_step=0, tokens_total=0, arch=arch, val_history=[dict(val=10.9)]),
            dict(progress=0.1, main_step=916, tokens_total=int(0.1 * budget), arch=arch, val_history=[dict(val=6.31), dict(val=5.0)]),
            dict(progress=0.6, main_step=5494, tokens_total=int(0.6 * budget), arch=arch, val_history=[dict(val=6.31), dict(val=4.0)]),
            dict(progress=1.0, main_step=9156, tokens_total=budget, arch=arch, val_history=[dict(val=3.9)],
                 final_review=dict(progress=1.0, remaining_main_steps=0, remaining_tokens=0, val_current_weights=3.9))]


LIVE = dict(lr_prior=True, probe_min_frac=0.08, uw_fix=True, ema_extra_betas="0.99,0.995", final_at_end=True,
            lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300, step0_decision=True,
            cooldown_opt_prior="results/tuning/prior_table_v5.json")
n = 0
for lp, pm, uw, eb, fae, var, s0, co in itertools.product([False, True], [0.0, 0.08], [False, True], ["", "0.99,0.995"], [False, True],
                                                          ["full", "notools"], [False, True], [False, True]):
    kw = dict(lr_prior_v3="results/tuning/prior_table.json", lr_ramp_steps=300) if lp else {}
    if co:
        kw["cooldown_opt_prior"] = "results/tuning/prior_table_v5.json"
    a = args(lr_prior=lp, probe_min_frac=pm, uw_fix=uw, ema_extra_betas=eb, final_at_end=fae, variant=var, step0_decision=s0, **kw)
    cf, cn = frozen.Claude(a), new.Claude(a)
    for c in (cf, cn):
        c.set_decision_points(DP)
    for rep in reps("gpt2_small", 300023808):
        for tres in (None, {"x": 1}):
            assert cf._prompt(rep, tres) == cn._prompt(rep, tres), (lp, pm, uw, eb, fae, var, s0, co, rep["progress"])
            n += 1
print(f"(1) OK: {n} prompts for --task gpt2_fineweb byte-identical to the frozen 89febca controller (incl. the exact live flags)")

os.makedirs(os.path.join(OUT, "prompts"), exist_ok=True)
for spec in sys.argv[1:]:
    tv, tabs = spec.split("=")
    task, variant = tv.split(":")
    lrt, cot = tabs.split(",")
    import tasks
    tk = tasks.get(task)
    a = args(task=task, arch=tk["arch"], **dict(LIVE, lr_prior_v3=lrt, cooldown_opt_prior=cot))
    c = new.Claude(a); c.set_decision_points(DP)
    for rep in reps(tk["arch"], tk["budget_tokens"]):
        fn = os.path.join(OUT, "prompts", f"{task}_{variant}_p{int(rep['progress']*100):03d}.txt")
        open(fn, "w").write(c._prompt(rep))
    print(f"(2) wrote prompts for {task} / {variant} (lr table from {c.prior_v3_source}, cooldown table from {c.cooldown_source})")
