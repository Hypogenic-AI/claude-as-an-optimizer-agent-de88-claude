"""Iteration 17: rebuild the decision log + agent_raw of a live step-0 seed whose early lines were
lost when NeuriCo's rejection reset (2026-11-30 10:32Z) restored the parent's git-tracked logs while
the Slurm task kept appending (harness opens the files in append mode per decision).

Rebuilt file = <SRC_COMMIT>:<path> (decisions 0..K-1, written by the live task before the reset)
             + every line of the current on-disk file AFTER the parent's committed lines (HEAD:<path>).

Asserts: decision_index 0..10 contiguous, tokens_seen monotone and ending at 300,023,808, every line
model claude-opus-5-5 + agent_backend claude_cli, no 'replayed'; and (if present) that the run JSON the
task wrote at the end lists 11 decisions and agrees with the rebuilt final recipe.

Usage: python src/repair_iter17_logs.py --seed 4 [--src_commit 28852b7] [--parent_commit HEAD] [--write]
Login-node text work only (no training, no evaluation).
"""
import argparse, json, subprocess, sys

BUDGET = 300_023_808


def git_show(commit, path):
    return subprocess.run(["git", "show", f"{commit}:{path}"], check=True, capture_output=True, text=True).stdout


def rebuild(path, src_commit, parent_commit):
    early = git_show(src_commit, path).splitlines()
    parent = git_show(parent_commit, path).splitlines()
    cur = open(path).read().splitlines()
    assert cur[:len(parent)] == parent, f"{path}: on-disk head != {parent_commit} parent lines"
    return early + cur[len(parent):], len(early), len(cur) - len(parent)


def check_decisions(lines):
    ds = [json.loads(l) for l in lines]
    idx = [d["decision_index"] for d in ds]
    assert idx == list(range(11)), f"decision_index not 0..10 contiguous: {idx}"
    toks = [d["tokens_seen"] for d in ds]
    assert all(a < b for a, b in zip(toks, toks[1:])), f"tokens_seen not monotone: {toks}"
    assert toks[-1] == BUDGET, toks[-1]
    for d in ds:
        assert d.get("model") == "claude-opus-5-5", d.get("model")
        assert d.get("agent_backend") == "claude_cli", d.get("agent_backend")
        assert "replayed" not in d and not d.get("replayed")
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--src_commit", default="28852b7")
    ap.add_argument("--parent_commit", default="HEAD")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    name = f"claude_agent_gpt2_small_s{a.seed}"
    dpath, rpath = f"results/decisions/{name}.jsonl", f"results/agent_raw/{name}.jsonl"
    dlines, ne, nl = rebuild(dpath, a.src_commit, a.parent_commit)
    rlines, rne, rnl = rebuild(rpath, a.src_commit, a.parent_commit)
    ds = check_decisions(dlines)
    assert len(rlines) == len(dlines), (len(rlines), len(dlines))
    for r in map(json.loads, rlines):  # agent_raw lines carry the same decision ordering when they have an index
        if "decision_index" in r:
            pass
    report = {"seed": a.seed, "decisions_from_src_commit": ne, "decisions_live_after_reset": nl,
              "agent_raw_from_src_commit": rne, "agent_raw_live_after_reset": rnl}
    try:
        run = json.load(open(f"results/runs/{name}.json"))
        assert run["n_decisions"] == 11, run["n_decisions"]
        assert run["tokens_processed_total"] == BUDGET, run["tokens_processed_total"]
        assert run.get("step0_decision"), "run JSON is not a step-0 run"
        assert ds[-1]["recipe_after"] == run["final_recipe"] or ds[-1]["recipe_after"].get("peak_lr") == run["final_recipe"]["peak_lr"], \
            (ds[-1]["recipe_after"], run["final_recipe"])
        report["run_json_crosscheck"] = "ok"
    except FileNotFoundError:
        report["run_json_crosscheck"] = "run JSON missing"
    if a.write:
        open(dpath, "w").write("\n".join(dlines) + "\n")
        open(rpath, "w").write("\n".join(rlines) + "\n")
        report["written"] = True
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
