# Claude as an In-Training Optimizer Agent for LM Pretraining (pilot study)
This project uses Claude Opus 5.5, called through the Claude Code CLI (`claude -p`), to steer GPT-2-small and Llama-style 124M
pretraining at decision points every 10% (or 5%) of a fixed, fully accounted token budget of 6.55M tokens.
It compares the agent against a frozen-agent ablation, rule and random controllers, and AdamW cosine/WSD recipes tuned at the
full budget. 3 paired seeds per arm, 36 final runs. See **REPORT.md** for the full write-up.

## Key findings (validation split; test split is scored externally)
- The hypothesis is **not supported at this scale**. On GPT-2, the primary agent vs frozen was -0.017 nats (95% CI
  [-0.056, 0.022]) and vs the best static AdamW-WSD it was -0.014 (CI [-0.047, 0.020]).
- The agent acted on 15% of its decisions (it moved the WSD decay start earlier, to 50-60%). It never used the branch-probe
  tool, citing probe cost.
- Information matters: with a pilot table, Claude kept LR 6e-4. Without it (stateless variant), it raised the LR to 1.5-2e-3
  at 37% of decisions, against the evidence from the full-budget sweep. Final loss was similar.
- The transferred recipe (LR 6e-4) turned out to be near-optimal here, which left the agent little headroom.
  Rule and random controllers were also tied with frozen.
- Llama-style transfer: the agent's behaviour was similar and it did not beat frozen. The Llama static baseline is
  under-tuned.

## Reproduce
```bash
uv venv .venv && uv sync            # torch, numpy, scipy, matplotlib, tiktoken ...
.venv/bin/python src/make_queue.py  # writes results/queue.json (queue2.json adds low-LR sweep + follow-ups)
sbatch --chdir=$PWD --array=0-3 scripts/worker.sbatch   # GPU workers pull runs (src/worker.py -> src/harness.py)
.venv/bin/python src/analyze.py     # results/final_runs.json, results/summary.json, figures/
```

## Layout
- `src/model.py`: GPT-2 / Llama-style models (pure PyTorch, CPU-capable).
- `src/lm_eval_api.py`: scoring API (`load_model`, `compute_logits`).
- `src/harness.py`: segmented training loop, token accounting, tools and actions.
- `src/controllers.py`: frozen / rule / random / Claude CLI controllers.
- `src/worker.py`, `src/make_queue.py`: Slurm work queue.
- `src/analyze.py`: manifest, statistics, figures.
- `results/final_runs.json`: scoring manifest. `results/decisions/*.jsonl`: decision logs. `results/runs/*.json`: per-run
  summaries. `results/agent_raw/`: raw Claude responses. `results/ckpt/`: final checkpoints (git-ignored).
- `planning.md`: plan. `REPORT.md`: report. `figures/`: plots.
