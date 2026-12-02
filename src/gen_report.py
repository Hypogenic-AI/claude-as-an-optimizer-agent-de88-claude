"""Generalization study report: per-task and cross-task tables from run JSONs, decision logs, raw Claude-call logs and the
held-out test losses (src/gen_test_eval.py). Login-node safe (reads JSON only).

  python src/gen_report.py  -> results/generalization/summary.json + results/generalization/summary.md

Per task: mean test (and val) loss per arm; paired gains (reference - agent, positive = agent better) of each agent arm over
  (a) the PRE-DECLARED best tuned static arm (chosen on tuning-seed validation), (b) the best static arm on test (conservative,
  like scoring/eval.py), (c) frozen, (d) static_agent_recipe (gain attributable to in-run decisions); 95% t-CIs and per-seed values;
  non-default action fraction, action types, per-tool usage, Claude tokens / USD / decision wall-clock.
"""
import glob, json, math, os, sys
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import tasks  # noqa: E402
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]
TASK_ORDER = ["gpt2_fineweb", "llama_fineweb", "gpt2_edu", "gpt2m_fineweb", "gpt2_code_cpt"]
AGENTS = ["claude_tuned", "claude_transfer"]


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return dict(n=0)
    m = float(np.mean(xs))
    if n < 2:
        return dict(n=1, mean=m, per_seed=xs)
    sd = float(np.std(xs, ddof=1)); h = T975[min(n - 1, 10) - 1] * sd / math.sqrt(n)
    return dict(n=n, mean=m, sd=sd, ci95=[m - h, m + h], per_seed=[round(x, 5) for x in xs], n_positive=int(sum(x > 0 for x in xs)))


def paired(ref, ag):
    s = sorted(set(ref) & set(ag))
    r = ci([ref[k] - ag[k] for k in s])
    r["seeds"] = s
    return r


def agent_behaviour(task, arm, seeds):
    td = "results" if (task == "gpt2_fineweb" and arm == "claude_agent") else f"results/generalization/{task}"
    arch = tasks.get(task)["arch"]
    n_dec = n_nd = 0
    acts, ops, tools = Counter(), Counter(), Counter()
    tok = usd = wall = 0.0
    n_calls = n_err = 0
    for s in seeds:
        dp = os.path.join(ROOT, td, "decisions", f"{arm}_{arch}_s{s}.jsonl")
        rp = os.path.join(ROOT, td, "agent_raw", f"{arm}_{arch}_s{s}.jsonl")
        if not os.path.exists(dp):
            continue
        for l in open(dp):
            d = json.loads(l)
            n_dec += 1
            n_nd += d["action"] != "continue"
            acts[d["action"]] += 1
            for o in (d.get("action_args") or {}).get("ops", []):
                ops[o.get("op")] += 1
            for t in set(d.get("tools_used") or []):
                tools[t] += 1
            tok += d.get("agent_tokens", 0) or 0
            wall += d.get("wall_clock_s", 0) or 0
        if os.path.exists(rp):
            for l in open(rp):
                r = json.loads(l)
                n_calls += 1
                n_err += "error" in r
                usd += r.get("cost") or 0
    return dict(n_decisions=n_dec, nondefault_fraction=(n_nd / n_dec if n_dec else None), action_types=dict(acts), op_counts=dict(ops),
                tool_use_rate={k: v / n_dec for k, v in tools.items()} if n_dec else {}, tool_decisions=dict(tools),
                claude_calls=n_calls, claude_call_errors=n_err, claude_tokens=int(tok), claude_usd=round(usd, 2),
                decision_wall_clock_s=round(wall, 1), mean_s_per_decision=round(wall / n_dec, 1) if n_dec else None)


def task_report(task):
    tl_p = os.path.join(ROOT, f"results/generalization/{task}/test_losses.json")
    if not os.path.exists(tl_p):
        return None
    tl = json.load(open(tl_p))
    by = {}  # arm -> seed -> dict
    for k, v in tl.items():
        if v.get("arm_type") == "init":
            continue
        arm = v["arm"]
        if task == "gpt2_fineweb" and arm == "claude_notable":
            arm = "claude_transfer"  # GPT-2 small variant (i): frozen design without the full-budget tables
        if task == "gpt2_fineweb" and v["source"] == "main_study_read_only":
            arm = {"claude_agent": "claude_tuned"}.get(arm, arm)  # the 89febca agent saw the full-budget tuning tables (variant ii)
        by.setdefault(arm, {})[v["seed"]] = dict(test=v["test_loss"], val=v["val_loss"], arm_type=v["arm_type"])
    out = dict(task=task, label=tasks.get(task)["label"], arms={})
    for arm, d in sorted(by.items()):
        out["arms"][arm] = dict(arm_type=next(iter(d.values()))["arm_type"], n=len(d), seeds=sorted(d),
                                test_mean=float(np.mean([x["test"] for x in d.values()])),
                                val_mean=float(np.mean([x["val"] for x in d.values() if x["val"] is not None])) if any(x["val"] is not None for x in d.values()) else None,
                                test_per_seed={s: round(x["test"], 5) for s, x in sorted(d.items())})
    if "init_pretrained_gpt2" in tl:
        out["init_test_loss"] = tl["init_pretrained_gpt2"]["test_loss"]
    # pre-declared best tuned static (tuning-seed validation)
    sel_p = os.path.join(ROOT, f"results/generalization/{task}/selection.json")
    pre = json.load(open(sel_p)).get("best_static") if os.path.exists(sel_p) else None
    if task == "gpt2_fineweb":
        pre = "adamw_wsd_lr2.0e-3"  # main study: chosen on tuning seeds 100-103 (results/tuning/prior_table.json)
    statics = {a: v for a, v in out["arms"].items() if v["arm_type"] == "static" and not a.startswith("static_agent_recipe")}
    best_test = min(statics, key=lambda a: statics[a]["test_mean"]) if statics else None
    out["static_predeclared"] = pre
    out["static_best_on_test"] = best_test
    T = {a: {s: x["test"] for s, x in d.items()} for a, d in by.items()}
    out["gains"] = {}
    for ag in AGENTS:
        if ag not in T:
            continue
        g = {}
        for lab, ref in (("vs_predeclared_static", pre), ("vs_best_static_on_test", best_test), ("vs_frozen", "frozen"),
                         ("vs_static_agent_recipe", "static_agent_recipe"), ("vs_static_agent_recipe_transfer", "static_agent_recipe_transfer"),
                         ("vs_rule", "rule"), ("vs_random", "random"), ("vs_other_agent_variant", [a for a in AGENTS if a != ag][0])):
            if ref and ref in T:
                g[lab] = dict(ref=ref, **paired(T[ref], T[ag]))
        out["gains"][ag] = g
    if "static_agent_recipe" in T and pre in T:
        out["gains"]["static_agent_recipe"] = {"vs_predeclared_static": dict(ref=pre, **paired(T[pre], T["static_agent_recipe"]))}
    out["behaviour"] = {}
    for ag in AGENTS:
        if ag in by:
            src = {"claude_tuned": "claude_agent", "claude_transfer": "claude_notable"}[ag] if task == "gpt2_fineweb" else ag
            out["behaviour"][ag] = agent_behaviour(task, src, sorted(by[ag]))
    for b in ("rule", "random"):
        if b in by and task != "gpt2_fineweb":
            out["behaviour"][b] = agent_behaviour(task, b, sorted(by[b]))
    return out


def fmt(x, d=4):
    return "–" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)


def md_task(r):
    L = [f"### {r['task']}: {r['label']}", ""]
    if "init_test_loss" in r:
        L.append(f"Pretrained starting model (no training): test loss {r['init_test_loss']:.4f}.\n")
    L += ["| arm | type | n | mean test loss | mean val loss | per-seed test |", "|---|---|---|---|---|---|"]
    for a, v in sorted(r["arms"].items(), key=lambda kv: kv[1]["test_mean"]):
        mark = " (pre-declared best static)" if a == r["static_predeclared"] else ""
        L.append(f"| {a}{mark} | {v['arm_type']} | {v['n']} | {v['test_mean']:.4f} | {v['val_mean']:.4f} | "
                 + ", ".join(f"s{s}: {x:.4f}" for s, x in v["test_per_seed"].items()) + " |")
    L += ["", "Paired gains on test (reference − agent, nats/token; positive = agent lower loss):", "",
          "| agent arm | vs | mean | 95% CI | seeds better | per-seed |", "|---|---|---|---|---|---|"]
    for ag, g in r["gains"].items():
        for lab, x in g.items():
            if x.get("n", 0) == 0:
                continue
            c = x.get("ci95")
            L.append(f"| {ag} | {lab.replace('vs_', '')} ({x['ref']}) | {x['mean']:+.4f} | "
                     + (f"[{c[0]:+.4f}, {c[1]:+.4f}]" if c else "–") + f" | {x.get('n_positive', '–')}/{x['n']} | "
                     + ", ".join(f"{v:+.4f}" for v in x.get("per_seed", [])) + " |")
    L += ["", "| arm | decisions | non-default fraction | action types | op counts | tool use rate | Claude calls (errors) | tokens | USD | s/decision |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for ag, b in r["behaviour"].items():
        L.append(f"| {ag} | {b['n_decisions']} | {b['nondefault_fraction']:.2f} | {b['action_types']} | {b['op_counts']} | "
                 + ", ".join(f"{k} {v:.2f}" for k, v in b["tool_use_rate"].items()) + f" | {b['claude_calls']} ({b['claude_call_errors']}) | "
                 f"{b['claude_tokens']:,} | {b['claude_usd']} | {b['mean_s_per_decision']} |")
    return "\n".join(L) + "\n"


def main():
    reps = [r for r in (task_report(t) for t in TASK_ORDER) if r]
    json.dump(reps, open(os.path.join(ROOT, "results/generalization/summary.json"), "w"), indent=1)
    L = ["# Generalization study: summary (generated by src/gen_report.py)", "",
         "## Cross-task summary (test loss; gains = reference − agent, positive = agent better; 95% t-CI)", "",
         "| task | n | best static (pre-declared) | claude_tuned − vs static | claude_transfer − vs static | tuned vs frozen | transfer vs frozen | tuned vs static_agent_recipe (in-run decisions) | static_agent_recipe vs static |",
         "|---|---|---|---|---|---|---|---|---|"]
    def cell(r, ag, lab):
        x = r["gains"].get(ag, {}).get(lab)
        if not x or x.get("n", 0) == 0:
            return "–"
        c = x.get("ci95")
        return f"{x['mean']:+.4f} " + (f"[{c[0]:+.4f}, {c[1]:+.4f}]" if c else "") + f" ({x.get('n_positive','–')}/{x['n']})"
    for r in reps:
        n = max((v["n"] for v in r["arms"].values()), default=0)
        L.append(f"| {r['task']} | {n} | {r['static_predeclared']} | {cell(r, 'claude_tuned', 'vs_predeclared_static')} | "
                 f"{cell(r, 'claude_transfer', 'vs_predeclared_static')} | {cell(r, 'claude_tuned', 'vs_frozen')} | {cell(r, 'claude_transfer', 'vs_frozen')} | "
                 f"{cell(r, 'claude_tuned', 'vs_static_agent_recipe')} | {cell(r, 'static_agent_recipe', 'vs_predeclared_static')} |")
    L.append("")
    for r in reps:
        L.append(md_task(r))
    open(os.path.join(ROOT, "results/generalization/summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
