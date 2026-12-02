# Claude as an in-training optimizer agent for GPT-2-small pretraining

Claude, called through the Claude Code CLI (`claude -p --output-format json`), steers AdamW pretraining of GPT-2 small (124M)
on FineWeb from a transferred recipe. It acts at decision points every 10% of the budget (every 5% in a variant). Every run
has the same budget of 300,023,808 training tokens, and probes and rolled-back work are counted against it. Comparisons:
- a frozen-agent ablation (6 paired seeds);
- a static AdamW-WSD recipe, swept over peak LR 1.0e-3 / 1.5e-3 / 2.0e-3 at the full budget (6 seeds each, iteration 12);
- rule-based and random controllers.

Held-out test loss is scored externally from the saved checkpoints. See **REPORT.md** for the design, the agent behaviour and
the limitations.

## Key points
- **Main result (iteration 10):** the primary `claude_agent` arm is fully live **Claude Opus 5.5** (`claude-opus-5-5`, now the
  `--model` default) on paired seeds 0-5, with 11 live decisions per seed and no replay (Slurm array 2344426, run list
  `scripts/runs_opus_live.txt`, sbatch `scripts/run_opus_live.sbatch`; Opus preflight job 2344425). `claude_c05` is also Opus.
  Earlier Sonnet agent runs are archived as variants: `results/archive_iter8_replay_sonnet/` (replay variant) and
  `results/archive_seeds345_sonnet_live/` (model-comparison variant). Per-seed provenance summary: `results/opus_live_report.json`.
- 12 runs × 300M tokens, one GPU each, in a Slurm array (`scripts/run_array.sbatch`, run list in `scripts/runs_300M.txt`).
- Decision logs with action, tools, agent tokens, wall time and rationale: `results/decisions/*.jsonl`. Raw CLI replies: `results/agent_raw/`.
- Validation-split paired statistics and tool-usage counts: `results/analysis.json`. Manifest for the scorer: `results/final_runs.json`.
- Iteration 5: the 3 primary `claude_agent` seeds were rerun (Slurm array 2343620) with `branch_probe` disabled at the 3%
  decision (`--probe_min_frac 0.08`); iteration-3 agent artifacts are in `results/archive_iter3_agent/`.
- Iteration 3: the 3 primary `claude_agent` seeds were rerun again (Slurm array 2343539) with an added 97% finalization
  decision (`--extra_decision_fracs 0.03,0.97 --final_review`); iteration-2 agent artifacts are in `results/archive_iter2_agent/`.
- Iteration 2: the 3 primary `claude_agent` seeds were rerun (Slurm array 2343499, `scripts/run_agent_rerun.sbatch`,
  run list `scripts/runs_agent_rerun.txt`) with an extra agent-only decision at 3% (`--extra_decision_fracs 0.03`) and an LR
  prior-evidence block in the prompt (`--lr_prior`). The other arms are unchanged; the previous agent artifacts are in `results/archive_prev_agent/`.
- Limitations: the static arm is a 3-point full-budget peak-LR sweep only (iteration 12; decay fraction and floor not swept, Muon/Lion not run); the Llama transfer was not run at 300M. Attempt 1 used 6.5M tokens per run and is archived in `results/archive_6M/`.

## Generalization study (post-AutoResearch; REPORT.md "Generalization study")
- The frozen 89febca agent (live Opus, unchanged prompt template) was run on Llama-style ~162M / FineWeb, GPT-2 small /
  FineWeb-Edu, and continued pretraining of GPT-2 124M on Python code (4 paired seeds each). Arms: two information variants
  (with / without this task's full-budget tuning tables), frozen, rule, random, tuned static WSD and cosine, and
  `static_agent_recipe` (the agent's modal recipe, scripted). GPT-2 medium was not run (compute).
- **Result (held-out test).** The agent beats the best tuned static recipe on every new task (+0.015 to +0.059), even without
  the task's tuning tables. It **ties its own scripted modal recipe on every task** (in-run decision gain +0.0035 / +0.0012 /
  −0.0001 / +0.0009, all CIs include 0). The gain is a recipe gain, mostly AdamW β2 0.99 in the cooldown.
- **GPT-2 small without full-budget tables** (`claude_notable`): −0.015 vs static.
- **Reproduce.**
  - `scripts/gen/submit_task.sh <task>` runs the DAG; `src/gen_plan.py` holds the run lists.
  - `sbatch scripts/gen/test_eval.sbatch` computes test losses.
  - `src/gen_report.py` writes `results/generalization/summary.md`.

## Reproduce
```bash
uv venv .venv && uv sync            # torch 2.15 (cu132), numpy, tiktoken, scipy, matplotlib
uv python install 3.12 --install-dir .pyhdr   # Python.h for torch.compile/triton (system python lacks headers)
sbatch --chdir="$PWD" scripts/run_array.sbatch  # 12 tasks, ~46 min each on A100/H200
.venv/bin/python src/build_manifest.py && .venv/bin/python src/plot.py
```
Scoring entry point: `src/lm_eval_api.py` (`load_model`, `compute_logits`). It works on CPU and CUDA.

## Layout
- `src/harness.py`: segmented trainer, token accounting, tools and actions.
- `src/controllers.py`: the frozen, rule, random and Claude controllers.
- `src/model.py`: GPT-2 and Llama-style models.
- `src/build_manifest.py`, `src/plot.py`: manifest/statistics and figures.
- `planning.md`, `REPORT.md`, `literature_review.md`, `resources.md`: documentation.
