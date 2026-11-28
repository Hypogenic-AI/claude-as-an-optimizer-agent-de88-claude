# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-11-28T14:22:32.030964Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/claude-as-an-optimizer-agent-de88-claude`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
**Phase: resource_finder — COMPLETE (2026-11-28).**
Done: venv `.venv` + pyproject (pypdf, requests, arxiv, httpx, huggingface_hub, numpy, tiktoken, datasets; torch NOT yet installed). 46 arXiv papers in papers/ (+ papers/README.md, papers/text/ for 7 core ones); FineWeb-10B GPT-2 shards (val + 30 train = 3.0B tokens, validated) in datasets/fineweb10B_gpt2/ with disjoint `splits/agent_val_000000.bin` (agent-visible) and `splits/heldout_test_000000.bin` (REPORT ONLY); WikiText-103 test (OOD) in datasets/wikitext103_test/; 8 repos in code/ (code/README.md). Docs: literature_review.md, resources.md.
Key findings: (1) Only prior in-run LLM steering (Interactive Training 2510.02297) beats broken baselines only. (2) Pure-LLM HPO loses to CMA-ES/TPE; CMA-ES+LLM hybrid wins (2603.24647), so give Claude structured state + a probe mechanism. (3) Testbed = modded-nanogpt Track-3 `records/track_3_optimization/train_gpt_simple.py` (12L/768 modern GPT, 524K tok/step); tuned static baseline #36 reaches 3.2787 at 3250 steps, σ≈0.0013; community record 2690 steps. The Track-3 rule forbids per-run decisions on reporting val, so we use separate splits.
Direction ranking (top 3 kept, see literature_review.md table): D1 checkpoint-segmented in-run knob steering (19); D2 budgeted branch-and-select / LLM-guided PBT with compute accounting (18); D3 transfer to Llama-style (SwiGLU) + ~350M scale (15). Pruned: between-run autoresearch code edits (already studied), agent-invented optimizers (infeasible), data curriculum (off-hypothesis), mid-run arch changes, learned optimizers.
Next phase (experiment_runner): install torch (≥2.11 on A100; NaN risk with 2.10+compile); symlink datasets/fineweb10B_gpt2 → code/modded-nanogpt/data/fineweb10B; add checkpoint/resume + JSON knob file + diagnostics to train_gpt_simple.py; reproduce #36 (possibly shortened budget) on Slurm GPUs (no nvidia-smi on login node); build the frozen held-out eval script; run D1 arms with ≥3 seeds, then the D2 PBT/AdaLRS baselines at equal compute, then D3.
Unresolved: no ANTHROPIC_API_KEY set. `claude` CLI exists (~/.local/bin/claude) for headless `claude -p` decisions, or the runner itself acts as controller between resumable segments. paper-finder service was down (manual arXiv search used).
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
**Phase: rule_maker — COMPLETE (2026-11-28).** Wrote scoring/{interface.md,eval.py,targets.json,rule_maker_log.md}. Runner must produce `src/lm_eval_api.py` (load_model/compute_logits, CPU-capable), `results/final_runs.json` manifest, final checkpoints in results/ckpt/, decision logs in results/decisions/ (see scoring/interface.md). Added torch (2.15.0+cu132) to the project via uv. Preflight passed; temp artifacts removed. **Revision 2 (attempt 2):** added property `min_token_budget` (≥300M tokens per compared GPT-2-small run, from the idea's new token-budget rule) and a 124M-class param-size guard; eval_version 2. Preflight on the existing 6.5M-token artifact: exit 0, no errors, min_token_budget correctly fails.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
**Phase: experiment_runner, attempt 2. COMPLETE (2026-11-28), over the 60-min limit by about 20 min because of the 300M runs.**
- Ran 12 GPT-2-small runs at 300,023,808 tokens each (Slurm array 2343418, all COMPLETED; array 2343406 failed because torch.compile needed Python.h).
  - claude_agent (primary, claude-sonnet-5-5, 10% cadence) ×3; frozen ×3; adamw_wsd_lr1.5e-3 static ×3; rule, random and claude_c05 ×1 each.
- Artifacts: results/final_runs.json, results/ckpt/ (12 .pt), results/decisions/, results/analysis.json, figures/curves_seed0.png, REPORT.md, README.md.
- Agent behaviour: on every seed it moved the decay start to 50-55% early in the run; it picked EMA/compound final weights on 2 of 3 seeds.
  It never used branch_probe; ema_eval and avg_eval ran once, on seed 1 only.
- Gaps: the static arm was not swept at 300M; no Llama run at 300M; the notools/stateless variants exist only at 6.5M (results/archive_6M/, 22 GB of old checkpoints that can be deleted after review).
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
