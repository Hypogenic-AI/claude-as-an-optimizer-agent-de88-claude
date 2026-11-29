"""Iteration 10 (text only, reads logs written by Slurm jobs): per-seed decision summary and provenance checks for the
live Opus primary arm, plus validation-split numbers for the archived Sonnet variants. Writes results/opus_live_report.json."""
import json, os, sys
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p)))
L = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]


def summarize(dec_path, run_path):
    D, R = L(dec_path), J(run_path)
    ops = []
    for e in D:
        if e["action"] != "continue":
            ops.append(f"{e['progress']*100:g}% {e['action']} {json.dumps(e.get('action_args', {}).get('ops', []))}")
    return dict(val_loss=R["val_loss"], gpu=R["gpu"], wall_s=R["wall_s"], tokens=R["tokens_processed_total"],
                n_decisions=len(D), nondefault=sum(e["action"] != "continue" for e in D), final_mode=R["final_mode"],
                final_recipe=R["final_recipe"], models=sorted({str(e.get("model")) for e in D}),
                backends=sorted({str(e.get("agent_backend")) for e in D}), any_replayed=any(e.get("replayed") for e in D),
                tools=sorted({t for e in D for t in e["tools_used"]}), agent_wall_s=round(sum(e.get("wall_clock_s", 0) for e in D), 1),
                nondefault_ops=ops)


def paired(agent, other):
    s = sorted(set(agent) & set(other))
    d = np.array([other[k] - agent[k] for k in s])
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    return dict(seeds=s, per_seed=[round(x, 5) for x in d], mean=round(float(d.mean()), 5), ci95=[round(float(c), 4) for c in ci],
                p=round(float(stats.ttest_1samp(d, 0).pvalue), 4))


out = dict(primary={}, checks={})
for s in range(6):
    out["primary"][s] = summarize(f"results/decisions/claude_agent_gpt2_small_s{s}.jsonl", f"results/runs/claude_agent_gpt2_small_s{s}.json")
out["c05"] = summarize("results/decisions/claude_c05_gpt2_small_s0.jsonl", "results/runs/claude_c05_gpt2_small_s0.json")
bad = [s for s, v in out["primary"].items() if v["models"] != ["claude-opus-5-5"] or v["backends"] != ["claude_cli"] or v["any_replayed"]
       or v["tokens"] != 300023808 or v["n_decisions"] != 11]
out["checks"]["primary_all_live_opus_11_decisions_full_budget"] = not bad
out["checks"]["c05_opus"] = out["c05"]["models"] == ["claude-opus-5-5"]
fz = {s: J(f"results/runs/frozen_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
st = {s: J(f"results/runs/adamw_wsd_lr1.5e-3_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
ag = {s: v["val_loss"] for s, v in out["primary"].items()}
out["val_paired_opus"] = dict(vs_frozen=paired(ag, fz), vs_static=paired(ag, st))
# archived Sonnet variants (validation only)
son8 = {s: J(f"results/archive_iter8_replay_sonnet/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(3)}
son9 = {s: J(f"results/archive_seeds345_sonnet_live/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(3, 6)}
out["val_sonnet_variants"] = dict(iter8_replay_s0_2=dict(val=son8, vs_static=paired(son8, st), vs_frozen=paired(son8, fz)),
                                  live_s3_5=dict(val=son9, vs_static=paired(son9, st), vs_frozen=paired(son9, fz)))
json.dump(out, open(os.path.join(ROOT, "results/opus_live_report.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
