# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-11-28T05:14:41.608596Z`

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
**Phase: rule_maker — COMPLETE (2026-11-28).** Wrote scoring/{interface.md,eval.py,targets.json,rule_maker_log.md}. Runner must produce `src/lm_eval_api.py` (load_model/compute_logits, CPU-capable), `results/final_runs.json` manifest, final checkpoints in results/ckpt/, decision logs in results/decisions/ (see scoring/interface.md). Added torch (2.15.0+cu132) to the project via uv. Preflight passed; temp artifacts removed.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
**Phase: experiment_runner — COMPLETE (2026-11-28 05:15Z).**
Done: harness (src/harness.py, model.py, controllers.py, lm_eval_api.py), Slurm work-queue (src/worker.py, results/queue*.json), 45 runs on A100 (j004-ds).
Scale: 400 steps x 16x1024 = 6.55M tokens/run, all arms; probes/rollbacks counted (none used). 36 final runs in results/final_runs.json
(gpt2_small: claude_agent[primary], claude_c05, claude_notools, claude_stateless, frozen, rule, random, adamw_wsd(6e-4), adamw_cosine(6e-4), 3 seeds each;
llama_small: claude_agent[primary], frozen, adamw_wsd(3e-3, under-tuned) x3). Checkpoints in results/ckpt (git-ignored, keep for scoring).
Findings (val): agent does not beat frozen (-0.017, CI[-0.056,0.022]) or best static (-0.014); 15% non-continue actions (earlier WSD decay), zero probes;
stateless variant raised LR (info axis changes behaviour); transferred LR 6e-4 was near-optimal (headroom absent). Details: REPORT.md, results/summary.json.
API check job 2343098 passed (CPU load, causal). Unresolved: Muon/Lion not run; probe tool unused; Llama static sweep incomplete.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
