"""Iteration 8 (text only, reads logs written by Slurm jobs): fidelity of the replayed iteration-6 trajectory, the
end-of-budget finalization evidence, and the pre-declared acceptance rule. Writes results/replay_report.json.

Acceptance rule (declared before the runs): keep the replay agent only if
  (a) validation paired mean gain vs the static arm > iteration 6's +0.0140 (archive analysis.json),
  (b) >= 2 of 3 seeds have a lower vb_final val loss than the same seed in iteration 6,
  (c) non-default decision fraction >= 9/33.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, "results/archive_iter6_agent")
STATIC = "adamw_wsd_lr1.5e-3"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    old_an = json.load(open(os.path.join(ARCH, "analysis.json")))
    new_an = json.load(open(os.path.join(ROOT, "results/analysis.json")))
    out = dict(seeds={})
    better, nondef, ndec = 0, 0, 0
    for s in (0, 1, 2):
        n = f"claude_agent_gpt2_small_s{s}"
        od, nd = jl(os.path.join(ARCH, "decisions", n + ".jsonl")), jl(os.path.join(ROOT, "results/decisions", n + ".jsonl"))
        orun, nrun = json.load(open(os.path.join(ARCH, "runs", n + ".json"))), json.load(open(os.path.join(ROOT, "results/runs", n + ".json")))
        diffs = [dict(decision=e["decision_index"], progress=e["progress"], val_iter6=o["val_loss"], val_replay=e["val_loss"],
                      abs_diff=round(abs(e["val_loss"] - o["val_loss"]), 4), tokens_match=e["tokens_seen"] == o["tokens_seen"],
                      ops_match=e.get("action_args") == o.get("action_args"))
                 for e, o in zip(nd[:10], od[:10])]
        oh = {h["s"]: h["l"] for h in orun["hist"]}
        tl = [abs(h["l"] - oh[h["s"]]) for h in nrun["hist"] if h["s"] in oh]
        last = nd[-1]
        fr = last.get("final_review") or {}
        rec = dict(
            gpu_iter6=orun["gpu"], gpu_replay=nrun["gpu"],
            fidelity=diffs, max_abs_val_diff=max(d["abs_diff"] for d in diffs), val_diff_at_90=diffs[-1]["abs_diff"],
            drift_flag_at_90=diffs[-1]["abs_diff"] > 0.003, max_abs_train_loss_diff=round(max(tl), 4) if tl else None,
            mean_abs_train_loss_diff=round(sum(tl) / len(tl), 5) if tl else None,
            replayed=[e["decision_index"] for e in nd if e.get("replayed")], live=[e["decision_index"] for e in nd if e.get("replayed") is False],
            end_decision=dict(progress=last["progress"], tokens_seen=last["tokens_seen"], action=last["action"], ops=last.get("action_args"),
                              final_mode_after=last.get("final_mode_after"), ignored_ops=last.get("ignored_ops_after_budget"),
                              evidence_decision_split=dict(last=fr.get("val_current_weights"), ema_by_beta=fr.get("val_ema_weights_by_beta"),
                                                           avg_prev_1=fr.get("avg_current_with_prev_1_snapshots"),
                                                           avg_prev_2=fr.get("avg_current_with_prev_2_snapshots")),
                              rationale=last.get("rationale")),
            candidates_vb_final=nrun.get("final_candidates_val_final_split"),
            val_final_iter6=orun["val_loss"], val_final_replay=nrun["val_loss"], val_final_delta=round(nrun["val_loss"] - orun["val_loss"], 5),
            val_last_iter6=orun["val_loss_last_weights"], val_last_replay=nrun["val_loss_last_weights"])
        better += nrun["val_loss"] < orun["val_loss"]
        nondef += sum(e["action"] != "continue" for e in nd); ndec += len(nd)
        out["seeds"][s] = rec
    g_old = old_an["paired"][STATIC]["gain_mean"]; g_new = new_an["paired"][STATIC]["gain_mean"]
    out["validation"] = dict(gain_vs_static_iter6=g_old, gain_vs_static_replay=g_new,
                             per_seed_replay=new_an["paired"][STATIC]["per_seed"], per_seed_iter6=old_an["paired"][STATIC]["per_seed"],
                             gain_vs_frozen_replay=new_an["paired"]["frozen"]["gain_mean"], gain_vs_frozen_iter6=old_an["paired"]["frozen"]["gain_mean"],
                             seeds_better_than_iter6=better, nondefault=f"{nondef}/{ndec}")
    out["accept"] = bool(g_new > 0.0140 and better >= 2 and ndec and nondef / ndec >= 9 / 33 - 1e-12)
    out["rule"] = "keep iff val gain vs static > +0.0140 AND >=2/3 seeds lower vb_final val than iter 6 AND nondefault >= 9/33"
    json.dump(out, open(os.path.join(ROOT, "results/replay_report.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
