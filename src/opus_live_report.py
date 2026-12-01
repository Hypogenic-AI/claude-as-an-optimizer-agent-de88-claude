"""Iteration 10/11/14/15/16 (text only, reads logs written by Slurm jobs): per-seed decision summary and provenance checks for the
live Opus primary arm, plus validation-split numbers for the archived Sonnet variants. Writes results/opus_live_report.json."""
import glob, hashlib, json, os, sys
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


def md5(p):
    h = hashlib.md5()
    with open(os.path.join(ROOT, p), "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# Iteration 11 provenance check: no scored Claude checkpoint may be byte-identical to an archived Sonnet checkpoint (T18/T19/T24)
son_md5 = {md5(os.path.relpath(p, ROOT)) for d in ("archive_iter8_replay_sonnet", "archive_seeds345_sonnet_live")
           for p in glob.glob(os.path.join(ROOT, "results", d, "ckpt", "*.pt"))}
ck = {f"claude_agent_s{s}": md5(f"results/ckpt/claude_agent_gpt2_small_s{s}.pt") for s in range(6)}
ck["claude_c05_s0"] = md5("results/ckpt/claude_c05_gpt2_small_s0.pt")
out["ckpt_md5"] = ck
out["n_archived_sonnet_ckpts"] = len(son_md5)
out["checks"]["no_ckpt_equals_archived_sonnet"] = not (set(ck.values()) & son_md5)
fz = {s: J(f"results/runs/frozen_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
st = {s: J(f"results/runs/adamw_wsd_lr1.5e-3_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
ag = {s: v["val_loss"] for s, v in out["primary"].items()}
out["val_paired_opus"] = dict(vs_frozen=paired(ag, fz), vs_static=paired(ag, st))
# archived Sonnet variants (validation only)
son8 = {s: J(f"results/archive_iter8_replay_sonnet/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(3)}
son9 = {s: J(f"results/archive_seeds345_sonnet_live/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(3, 6)}
out["val_sonnet_variants"] = dict(iter8_replay_s0_2=dict(val=son8, vs_static=paired(son8, st), vs_frozen=paired(son8, fz)),
                                  live_s3_5=dict(val=son9, vs_static=paired(son9, st), vs_frozen=paired(son9, fz)))
# ---- Iteration 16 checks: primary claude_agent s0-5 rerun LIVE with --step0_decision + --lr_prior_v3 + --lr_ramp_steps 300 ----
def md5list(p):
    return {l.split()[1]: l.split()[0] for l in open(os.path.join(ROOT, p)) if l.strip()}


# Iteration 19: the "iter16_*" checks below always refer to the CURRENT generation of agent checkpoints. When the iteration-19 rerun
# lists exist (results/md5/iter19_{before,after}.md5), they are used, and the iteration-17 agent weights (archive_iter17_agent) join the
# archived set; otherwise the iteration-16/17 lists are used (output identical to before).
GEN = "iter19" if os.path.exists(os.path.join(ROOT, "results/md5/iter19_after.md5")) else "iter16"
if os.path.exists(os.path.join(ROOT, f"results/md5/{GEN}_after.md5")):
    before, after = md5list(f"results/md5/{GEN}_before.md5"), md5list(f"results/md5/{GEN}_after.md5")
    if GEN == "iter19":  # the iteration-19 lists also hold final_runs.json / analysis.json / tuning ckpts; compare scored ckpts only
        before = {k: v for k, v in before.items() if k.startswith("results/ckpt/")}
        after = {k: v for k, v in after.items() if k.startswith("results/ckpt/")}
    archived = {md5(os.path.relpath(p, ROOT)) for d in ("archive_iter14_opus_prior_v1", "archive_iter12_opus_oldprior",
                                                         "archive_iter13_opus_priorv2", "archive_iter8_replay_sonnet",
                                                         "archive_seeds345_sonnet_live", "archive_iter17_pre")
                + (("archive_iter17_agent",) if GEN == "iter19" else ())
                for p in glob.glob(os.path.join(ROOT, "results", d, "ckpt", "*.pt"))}
    archived |= {md5(os.path.relpath(p, ROOT)) for p in glob.glob(os.path.join(ROOT, "results/archive_iter16_pre/ckpt_attempt2_cf3bf83/*.pt"))}
    archived |= set(md5list("results/md5/iter15_new.md5").values())  # rejected attempt 2 (cf3bf83) weights
    archived |= set(md5list("results/md5/iter14_attempt1_new.md5").values())  # rejected 8aed123 weights (on disk at iteration start)
    new_agent = {k: v for k, v in after.items() if os.path.basename(k).startswith("claude_agent_")}
    it = out["iter16"] = dict(agent_ckpt_md5=new_agent, n_archived_ckpts_compared=len(archived))
    if GEN == "iter19":
        it["generation"] = "iter19 (live rerun with --cooldown_opt_prior); check names keep the iter16_ prefix"
    out["checks"]["iter16_agent_ckpts_new_not_archived"] = (len(new_agent) == 6 and len(set(new_agent.values())) == 6
                                                           and not (set(new_agent.values()) & archived)
                                                           and not (set(new_agent.values()) & set(before.values())))
    out["checks"]["iter16_agent_ckpt_md5_equals_current_file"] = all(md5(k) == v for k, v in new_agent.items())
    keep = [k for k in before if not os.path.basename(k).startswith("claude_agent_")]
    out["checks"]["iter16_non_agent_ckpts_unchanged"] = all(after.get(k) == before[k] for k in keep) and set(after) == set(before)
    it["n_non_agent_ckpts_checked"] = len(keep)
    tun = md5list("results/md5/tuning_ckpts.md5")
    out["checks"]["iter16_tuning_ckpts_unchanged"] = all(md5(k) == v for k, v in tun.items()) and len(tun) == 14
    D = {s: L(f"results/decisions/claude_agent_gpt2_small_s{s}.jsonl") for s in range(6)}
    out["checks"]["iter16_66_live_opus_decisions"] = all(len(v) == 11 for v in D.values()) and all(
        e.get("agent_backend") == "claude_cli" and e.get("model") == "claude-opus-5-5" and not e.get("replayed")
        for v in D.values() for e in v)
    raw = {s: L(f"results/agent_raw/claude_agent_gpt2_small_s{s}.jsonl") for s in range(6)}
    out["checks"]["iter16_raw_calls_live_not_replayed"] = all(not r.get("replayed") for v in raw.values() for r in v)
    R = {s: J(f"results/runs/claude_agent_gpt2_small_s{s}.json") for s in range(6)}
    out["checks"]["iter16_agent_runs_used_prior_v3"] = all(
        r.get("lr_prior_v3", {}).get("path") == "results/tuning/prior_table.json" for r in R.values())
    texts = sorted({r["lr_prior_v3"]["text"] for r in R.values() if "lr_prior_v3" in r})
    it["prior_v3_text"] = texts
    out["checks"]["iter16_prior_text_identical_across_seeds_and_has_objective"] = (
        len(texts) == 1 and "OBJECTIVE: This run is scored together with other seeds by the mean final held-out loss" in texts[0])
    man = J("results/final_runs.json")["runs"]
    out["checks"]["iter16_no_tuning_seed_in_manifest"] = all(r["seed"] < 100 and not r["arm"].startswith("tune_")
                                                             and "results/tuning" not in r["checkpoint"] for r in man)
    out["checks"]["iter16_primary_flags"] = sum(r["primary"] for r in man) == 6 and all(
        r["arm"] == "claude_agent" for r in man if r["primary"])
    OBJ = ("objective", "expected", "mean", "variance", "risk")
    first = {}
    for s in range(6):
        e = D[s][0]
        ops = e.get("action_args", {}).get("ops", [])
        js = {}
        try:
            import re
            js = json.loads(re.search(r"\{.*\}", raw[s][0]["response"], re.S).group(0))
        except Exception:  # noqa
            pass
        txt = (js.get("hypothesis", "") + " " + js.get("rationale", "")) or e.get("rationale", "")
        lrs = [o.get("peak_lr") for o in ops if o.get("op") == "set_lr"]
        first[s] = dict(progress=e["progress"], tokens_seen=e["tokens_seen"], step0_decision=e.get("step0_decision"),
                        op_refused=e.get("op_refused"), action=e["action"], ops=ops, peak_lr_set=(lrs[0] if lrs else None),
                        cites_objective_terms=[w for w in OBJ if w in txt.lower()], hypothesis=js.get("hypothesis"),
                        rationale=js.get("rationale", e.get("rationale")))
    it["first_decision_step0"] = first
    it["final_recipe"] = {s: R[s]["final_recipe"] for s in range(6)}
    it["final_mode"] = {s: R[s]["final_mode"] for s in range(6)}
    it["n_nondefault"] = sum(e["action"] != "continue" for v in D.values() for e in v)
    it["val_paired_vs_static"] = {}
    for lr in ("1.0e-3", "1.5e-3", "2.0e-3"):
        stl = {s: J(f"results/runs/adamw_wsd_lr{lr}_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
        it["val_paired_vs_static"][lr] = dict(static_mean=round(float(np.mean(list(stl.values()))), 5), **paired(ag, stl))
    prev = {s: J(f"results/archive_iter17_pre/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
    it["val_vs_parent_agent_b60a221"] = dict(parent_mean=round(float(np.mean(list(prev.values()))), 5), **paired(ag, prev))
    it["val_agent_mean"] = round(float(np.mean(list(ag.values()))), 5)
    STEP0 = ("(c) Mechanics: the first decision point is at step 0, before training starts; only the peak LR (the warmup target, "
             "reached at step 200) can be set there, and the 200-step warmup then rises directly to it. Later set_lr increases")
    out["checks"]["iter16_step0_mechanics_in_prompt"] = len(texts) == 1 and STEP0 in texts[0]
    out["checks"]["iter16_step0_decision_at_token0"] = all(D[s][0]["tokens_seen"] == 0 and D[s][0].get("step0_decision") for s in range(6))
    out["checks"]["iter16_step0_only_set_lr_applied"] = all(all(o.get("op") == "set_lr" for o in D[s][0].get("action_args", {}).get("ops", []))
                                                            for s in range(6))
    out["checks"]["iter16_no_ramp_at_step0"] = all(not any(r["start_step"] == 0 for r in (R[s].get("lr_ramps") or [])) for s in range(6))
    it["op_refused_total"] = sum(len(D[s][0].get("op_refused") or []) for s in range(6))
    sd = os.path.join(ROOT, f"results/tuning/schedule_gate/live_{GEN}_schedule_diff.json")
    if os.path.exists(sd):  # computed in Slurm by src/schedule_diff.py --mode live
        X = json.load(open(sd))
        it["realised_schedule_vs_static2e-3"] = {s: dict(lr=v["diff_vs_static_2e3"]["lr"], wd=v["diff_vs_static_2e3"]["wd"]["n_steps_differ"],
                                                         clip=v["diff_vs_static_2e3"]["clip"]["n_steps_differ"],
                                                         beta2=v["diff_vs_static_2e3"]["beta2"]["n_steps_differ"],
                                                         reconstruction_vs_logged=v["reconstruction_vs_own_logged_lr"]["max_abs_diff_vs_logged_lr"])
                                                 for s, v in X["seeds"].items()}
        out["checks"]["iter16_schedule_reconstruction_matches_logged_lr"] = all(
            v["reconstruction_vs_own_logged_lr"]["max_abs_diff_vs_logged_lr"] < 1e-12 for v in X["seeds"].values())
    RAMP = ("set_lr increases are applied as a linear ramp from the current LR to the new peak over the next 300 steps (~9.8M tokens, "
            "no extra token cost); decreases are immediate")
    out["checks"]["iter16_ramp_300_on_and_in_prompt"] = (len(texts) == 1 and RAMP in texts[0]
                                                         and all(r.get("lr_ramp_steps") == 300 for r in R.values()))
    out["checks"]["iter16_ramp_costs_no_tokens"] = all(r["tokens_processed_total"] == 300023808 for r in R.values())

    def tl(hist, step):  # 50-step-smoothed training loss ending at `step` (hist = every 5th step)
        w = [x["l"] for x in hist if step - 50 < x["s"] <= step]
        return round(float(np.mean(w)), 4)

    it["ramps"] = {s: R[s].get("lr_ramps") for s in range(6)}
    it["cites_ramp_at_step0"] = {}
    it["train_loss_vs_static2e-3"] = {}
    for s in range(6):
        txt = raw[s][0].get("response", "") if raw[s] else ""
        it["cites_ramp_at_step0"][s] = ("ramp" in txt.lower())
        sh = J(f"results/runs/adamw_wsd_lr2.0e-3_gpt2_small_s{s}.json")["hist"]
        it["train_loss_vs_static2e-3"][s] = {str(k): dict(agent=tl(R[s]["hist"], k), static2e3=tl(sh, k),
                                                          diff=round(tl(R[s]["hist"], k) - tl(sh, k), 4)) for k in (400, 600, 1000)}
    it["later_decisions"] = {s: [dict(progress=e["progress"], action=e["action"], ops=e.get("action_args", {}).get("ops", []))
                                 for e in D[s][1:] if e["action"] != "continue"] for s in range(6)}
# ---- Iteration 19: rerun with --cooldown_opt_prior (paired cooldown-optimizer evidence from tuning seeds) ----
if GEN == "iter19":
    R = {s: J(f"results/runs/claude_agent_gpt2_small_s{s}.json") for s in range(6)}
    D = {s: L(f"results/decisions/claude_agent_gpt2_small_s{s}.jsonl") for s in range(6)}
    i19 = out["iter19"] = {}
    texts = sorted({r["cooldown_opt_prior"]["text"] for r in R.values() if "cooldown_opt_prior" in r})
    i19["cooldown_opt_prior_text"] = texts
    out["checks"]["iter19_cooldown_opt_prior_on_all_seeds_identical"] = (
        len(texts) == 1 and all(r.get("cooldown_opt_prior", {}).get("path") == "results/tuning/prior_table_v5.json" for r in R.values())
        and texts[0].startswith("COOLDOWN OPTIMIZER EVIDENCE (tuning seeds 100-103, not from this run)"))
    out["checks"]["iter19_prior_v3_unchanged"] = all(r.get("lr_prior_v3", {}).get("path") == "results/tuning/prior_table.json" for r in R.values())
    out["checks"]["iter19_budget_exact"] = all(r["tokens_processed_total"] == 300023808 for r in R.values())
    i19["beta2_ops"] = {s: [dict(progress=e["progress"], decision=e["decision_index"], ops=[o for o in e.get("action_args", {}).get("ops", [])
                                                                                          if o.get("op") in ("set_beta2", "set_params", "set_batch", "set_wd")])
                            for e in D[s] if any(o.get("op") in ("set_beta2", "set_params", "set_batch", "set_wd")
                                                 for o in e.get("action_args", {}).get("ops", []))] for s in range(6)}
    i19["final_recipe"] = {s: R[s]["final_recipe"] for s in range(6)}
    i19["final_mode"] = {s: R[s]["final_mode"] for s in range(6)}
    i19["final_candidates_val_final_split"] = {s: R[s].get("final_candidates_val_final_split") for s in range(6)}
    i19["n_nondefault"] = sum(e["action"] != "continue" for v in D.values() for e in v)
    i19["decisions"] = {s: [dict(progress=e["progress"], action=e["action"], ops=e.get("action_args", {}).get("ops", []))
                            for e in D[s] if e["action"] != "continue"] for s in range(6)}
    ag19 = {s: R[s]["val_loss"] for s in range(6)}
    i19["val_agent_mean"] = round(float(np.mean(list(ag19.values()))), 5)
    i19["val_paired_vs_static"] = {}
    for lr in ("1.0e-3", "1.5e-3", "2.0e-3"):
        stl = {s: J(f"results/runs/adamw_wsd_lr{lr}_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
        i19["val_paired_vs_static"][lr] = dict(static_mean=round(float(np.mean(list(stl.values()))), 5), **paired(ag19, stl))
    i19["val_paired_vs_frozen"] = paired(ag19, fz)
    prev17 = {s: J(f"results/archive_iter17_agent/runs/claude_agent_gpt2_small_s{s}.json")["val_loss"] for s in range(6)}
    i19["val_vs_parent_agent_iter17"] = dict(parent_mean=round(float(np.mean(list(prev17.values()))), 5), **paired(ag19, prev17))
    a17 = md5list("results/archive_iter17_agent/md5.txt")
    out["checks"]["iter19_iter17_archive_intact"] = all(md5(os.path.join("results/archive_iter17_agent", k)) == v for k, v in a17.items()) \
        and len(a17) == 24
json.dump(out, open(os.path.join(ROOT, "results/opus_live_report.json"), "w"), indent=1)
assert all(out["checks"].values()), out["checks"]
print(json.dumps(out, indent=1))
