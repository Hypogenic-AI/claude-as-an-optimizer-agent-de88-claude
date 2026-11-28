"""Builds results/final_runs.json (scoring manifest), results/summary.json and figures from results/runs/*.json."""
import glob, json, os, collections
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results/runs/*.json")))]
by = collections.defaultdict(dict)  # (arch, arm) -> seed -> run
for r in R:
    by[(r["arch"], r["arm"])][r["seed"]] = r

# Select tuned static per (arch, shape) by seed-0 val (the tuning seed), keep only that LR's runs.
static_sel = {}
for (arch, arm), d in list(by.items()):
    if arm.startswith("adamw_"):
        shape = arm.split("_")[1]
        if 0 in d:
            k = (arch, shape)
            if k not in static_sel or d[0]["val_loss"] < by[(arch, static_sel[k])][0]["val_loss"]:
                static_sel[k] = arm
runs, summary = [], {}
for (arch, arm), d in sorted(by.items()):
    t = list(d.values())[0]["arm_type"]
    if t == "static":
        shape = arm.split("_")[1]
        if static_sel.get((arch, shape)) != arm:
            continue
        name = f"adamw_{shape}"
    else:
        name = arm
    for s, r in sorted(d.items()):
        runs.append(dict(arm=name, arm_type=t, primary=(arm == "claude_agent"), arch=arch, seed=s, checkpoint=r["checkpoint"],
                         token_budget=r["token_budget"], tokens_processed_total=r["tokens_processed_total"],
                         decision_log=r["decision_log"], paired_with=("claude_agent" if t == "frozen" else None),
                         val_loss=r["val_loss"], notes=f"source_arm={arm}; final_mode={r['final_mode']}; start={r['start_recipe']}; final={r['final_recipe']}"))
json.dump(dict(runs=runs), open(os.path.join(ROOT, "results/final_runs.json"), "w"), indent=1)

# ---------- statistics on validation loss ----------
tab = collections.defaultdict(dict)
for r in runs:
    tab[(r["arch"], r["arm"])][r["seed"]] = r
def paired(a, b, arch):
    A, Bd = tab.get((arch, a), {}), tab.get((arch, b), {})
    seeds = sorted(set(A) & set(Bd))
    if not seeds:
        return None
    d = np.array([Bd[s]["val_loss"] - A[s]["val_loss"] for s in seeds])  # positive = a better
    out = dict(a=a, b=b, seeds=seeds, per_seed_gain=[round(x, 4) for x in d], mean_gain=round(float(d.mean()), 4))
    if len(d) > 1:
        se = d.std(ddof=1) / np.sqrt(len(d)); tc = stats.t.ppf(0.975, len(d) - 1)
        out.update(ci95=[round(float(d.mean() - tc * se), 4), round(float(d.mean() + tc * se), 4)],
                   p=round(float(stats.ttest_1samp(d, 0).pvalue), 4) if se > 0 else None)
    return out
summary["arms"] = {f"{arch}/{arm}": dict(n=len(d), val_mean=round(float(np.mean([r["val_loss"] for r in d.values()])), 4),
                    val_std=round(float(np.std([r["val_loss"] for r in d.values()], ddof=1)) if len(d) > 1 else 0.0, 4),
                    per_seed={s: r["val_loss"] for s, r in sorted(d.items())},
                    max_budget_ratio=round(max(r["tokens_processed_total"] / r["token_budget"] for r in d.values()), 4))
                   for (arch, arm), d in sorted(tab.items())}
summary["static_selected"] = {f"{a}/{s}": v for (a, s), v in static_sel.items()}
summary["sweep_seed0"] = {f"{arch}/{arm}": d[0]["val_loss"] for (arch, arm), d in by.items() if arm.startswith("adamw_") and 0 in d}
comps = []
for arch in sorted({k[0] for k in tab}):
    statics = [k[1] for k in tab if k[0] == arch and k[1].startswith("adamw_")]
    best = min(statics, key=lambda a: summary["arms"][f"{arch}/{a}"]["val_mean"]) if statics else None
    summary.setdefault("best_static", {})[arch] = best
    for ag in sorted({k[1] for k in tab if k[0] == arch and tab[k] and list(tab[k].values())[0]["arm_type"] in ("agent", "rule", "random")}):
        for base in ["frozen"] + ([best] if best else []):
            c = paired(ag, base, arch)
            if c: comps.append(dict(arch=arch, **c))
summary["paired_comparisons"] = comps

# ---------- decision / tool statistics ----------
dec = {}
for r in runs:
    if not r["decision_log"]:
        continue
    L = [json.loads(l) for l in open(os.path.join(ROOT, r["decision_log"]))]
    key = f"{r['arch']}/{r['arm']}"
    e = dec.setdefault(key, dict(decisions=0, nondefault=0, tool_calls=collections.Counter(), decisions_with_tool=0,
                                 actions=collections.Counter(), ops=collections.Counter(), agent_tokens=0, wall_s=0.0, cli_failures=0))
    for x in L:
        e["decisions"] += 1; e["nondefault"] += x["action"] != "continue"; e["actions"][x["action"]] += 1
        for o in x.get("action_args", {}).get("ops", []):
            e["ops"][o.get("op")] += 1
        for t in x.get("tools_used", []):
            e["tool_calls"][t] += 1
        e["decisions_with_tool"] += bool(x.get("tools_used")); e["agent_tokens"] += x.get("agent_tokens", 0) or 0
        e["wall_s"] += x.get("wall_clock_s", 0) or 0; e["cli_failures"] += "CLI failure" in (x.get("rationale") or "")
for k, e in dec.items():
    e["nondefault_fraction"] = round(e["nondefault"] / max(1, e["decisions"]), 3)
    e["tool_use_rate_per_decision"] = {t: round(c / e["decisions"], 3) for t, c in e["tool_calls"].items()}
    for f in ["tool_calls", "actions", "ops"]:
        e[f] = dict(e[f])
summary["decision_stats"] = dec
json.dump(summary, open(os.path.join(ROOT, "results/summary.json"), "w"), indent=1)

# ---------- figures ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
for arch in sorted({k[0] for k in tab}):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for (a2, arm), d in sorted(tab.items()):
        if a2 != arch or 0 not in d: continue
        src = os.path.join(ROOT, "results/runs", os.path.basename(d[0]["checkpoint"]).replace(".pt", ".json"))
        rr = json.load(open(src))
        t = [h["t"] / 1e6 for h in rr["hist"]]; l = np.convolve([h["l"] for h in rr["hist"]], np.ones(4) / 4, mode="same")
        ax[0].plot(t, l, label=arm, lw=1); ax[1].plot(t, [h["lr"] for h in rr["hist"]], label=arm, lw=1)
    ax[0].set_ylim(3.6, 6.5); ax[0].set_xlabel("tokens processed (M, incl. probes)"); ax[0].set_ylabel("train loss (smoothed)")
    ax[1].set_xlabel("tokens processed (M)"); ax[1].set_ylabel("learning rate"); ax[0].legend(fontsize=7); ax[0].set_title(f"{arch}, seed 0")
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, f"figures/curves_{arch}.png"), dpi=120); plt.close()
    arms = [k[1] for k in tab if k[0] == arch]
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, arm in enumerate(arms):
        v = [r["val_loss"] for r in tab[(arch, arm)].values()]
        ax.scatter([i] * len(v), v, s=25); ax.errorbar(i + 0.15, np.mean(v), yerr=np.std(v), fmt="k_")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8); ax.set_ylabel("final val loss (nats/token)")
    ax.set_title(f"{arch}: final validation loss per seed"); plt.tight_layout(); plt.savefig(os.path.join(ROOT, f"figures/final_val_{arch}.png"), dpi=120); plt.close()
print(json.dumps({k: v for k, v in summary.items() if k != "decision_stats"}, indent=1)[:6000])
print(json.dumps(dec, indent=1)[:4000])
