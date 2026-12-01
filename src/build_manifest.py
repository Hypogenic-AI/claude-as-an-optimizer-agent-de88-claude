"""Collect per-run summaries (results/runs/*.json) into results/final_runs.json and compute
paired validation-split statistics + tool-usage rates (results/analysis.json). Held-out test loss is
computed only by the external scorer from the checkpoints."""
import glob, json, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = []
# Slurm job that produced each Claude-agent checkpoint (iteration 11 provenance repair: s0-2 + c05 s0 rerun live in 2344465)
AGENT_JOB = {("claude_agent", 0): 2344465, ("claude_agent", 1): 2344465, ("claude_agent", 2): 2344465, ("claude_c05", 0): 2344465,
             ("claude_agent", 3): 2344426, ("claude_agent", 4): 2344426, ("claude_agent", 5): 2344426}
# Iteration 16: primary claude_agent s0-5 rerun LIVE with --step0_decision + --lr_prior_v3 + --lr_ramp_steps 300 (array id in
# results/array_jobid_iter16; one logged infrastructure resubmit allowed, results/array_jobid_iter16_resubmit maps "seed job" lines).
_p16 = os.path.join(ROOT, "results/array_jobid_iter16")
if os.path.exists(_p16):
    for s in range(6):
        AGENT_JOB[("claude_agent", s)] = int(open(_p16).read().strip())
    _r16 = os.path.join(ROOT, "results/array_jobid_iter16_resubmit")
    if os.path.exists(_r16):
        for l in open(_r16):
            if l.strip():
                AGENT_JOB[("claude_agent", int(l.split()[0]))] = int(l.split()[1])
# Iteration 19: primary claude_agent s0-5 rerun LIVE with --cooldown_opt_prior (array id in results/array_jobid_iter19)
_p19 = os.path.join(ROOT, "results/array_jobid_iter19")
if os.path.exists(_p19):
    for s in range(6):
        AGENT_JOB[("claude_agent", s)] = int(open(_p19).read().strip())
for f in sorted(glob.glob(os.path.join(ROOT, "results/runs/*.json"))):
    d = json.load(open(f))
    # tuning seeds (>=100, arm tune_*) live under results/tuning/ and must never enter the scored manifest
    assert d["seed"] < 100 and not d["arm"].startswith("tune_"), f"tuning-seed run must not enter the manifest: {f}"
    assert not d["checkpoint"].startswith("results/tuning"), f
    if not os.path.exists(os.path.join(ROOT, d["checkpoint"])):
        continue
    dl = os.path.join(ROOT, d["decision_log"]) if d["decision_log"] else None
    models = sorted({str(json.loads(l).get("model")) for l in open(dl)}) if dl and os.path.exists(dl) else []
    models = [m for m in models if m != "None"]
    n_rep = sum(bool(json.loads(l).get("replayed")) for l in open(dl)) if models else 0
    runs.append(dict(arm=d["arm"], arm_type=d["arm_type"], primary=(d["arm"] == "claude_agent"), arch=d["arch"], seed=d["seed"],
                     checkpoint=d["checkpoint"], token_budget=d["token_budget"], tokens_processed_total=d["tokens_processed_total"],
                     decision_log=d["decision_log"], paired_with=("claude_agent" if d["arm_type"] == "frozen" else None),
                     val_loss=d["val_loss"], notes=f"final_mode={d['final_mode']}; start={d['start_recipe']}; final={d['final_recipe']}; "
                     f"gpu={d['gpu']}; wall_s={d['wall_s']}" + (f"; agent_model={','.join(models)}; replayed_decisions={n_rep}" if models else "")
                     + (f"; job={AGENT_JOB[(d['arm'], d['seed'])]}" if (d["arm"], d["seed"]) in AGENT_JOB else "")))
json.dump(dict(runs=runs), open(os.path.join(ROOT, "results/final_runs.json"), "w"), indent=1)

by = {}
for r in runs:
    by.setdefault(r["arm"], {})[r["seed"]] = r["val_loss"]
an = dict(arms={a: dict(n=len(v), mean=float(np.mean(list(v.values()))), per_seed=v) for a, v in by.items()}, paired={})
ag = by.get("claude_agent", {})
for other in by:
    if other == "claude_agent":
        continue
    s = sorted(set(ag) & set(by[other]))
    if len(s) < 2:
        continue
    d = np.array([by[other][k] - ag[k] for k in s])  # >0 means agent better
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
    an["paired"][other] = dict(seeds=s, gain_mean=float(d.mean()), ci95=[float(ci[0]), float(ci[1])],
                               p_ttest=float(stats.ttest_1samp(d, 0).pvalue), per_seed=d.tolist())
# Iteration 12: full-budget static LR sweep. Every static arm (adamw_wsd_lr{1.0,1.5,2.0}e-3) is in the manifest regardless of
# loss; the best static arm is named here on VALIDATION only. The external scorer picks the best static arm on held-out test,
# and that choice is authoritative.
statics = sorted(a for a in by if any(r["arm"] == a and r["arm_type"] == "static" for r in runs))
if statics:
    best = min(statics, key=lambda a: an["arms"][a]["mean"])
    an["static_sweep"] = dict(arms=statics, best_static_on_val=best,
                              val_mean={a: an["arms"][a]["mean"] for a in statics},
                              agent_gain_vs_each_static={a: an["paired"].get(a, {}).get("gain_mean") for a in statics},
                              agent_gain_vs_best_static_val=an["paired"].get(best, {}),
                              note="validation split only; the scorer selects the best static arm on held-out test (authoritative)")
# decision / tool statistics per controller arm
an["decisions"] = {}
for r in runs:
    if not r["decision_log"]:
        continue
    L = [json.loads(l) for l in open(os.path.join(ROOT, r["decision_log"]))]
    tools = {}
    for e in L:
        for t in e["tools_used"]:
            tools[t] = tools.get(t, 0) + 1
    an["decisions"][f"{r['arm']}_s{r['seed']}"] = dict(
        n=len(L), nondefault=sum(e["action"] != "continue" for e in L), actions=[e["action"] for e in L],
        tool_counts=tools, decisions_with_any_tool=sum(bool(e["tools_used"]) for e in L),
        agent_tokens=sum(e.get("agent_tokens", 0) for e in L), agent_wall_s=round(sum(e.get("wall_clock_s", 0) for e in L), 1),
        budget_ratio=r["tokens_processed_total"] / r["token_budget"])
json.dump(an, open(os.path.join(ROOT, "results/analysis.json"), "w"), indent=1)
print(json.dumps(an, indent=1))
