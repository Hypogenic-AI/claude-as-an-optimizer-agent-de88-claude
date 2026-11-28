# Resources Catalog

## Summary
Resources for testing whether Claude, steering GPT-2-small/Llama-style pretraining in-run, beats well-tuned static recipes at a fixed budget: 46 papers, 2 datasets (FineWeb-10B GPT-2 shards with agent/held-out splits, and WikiText-103 test), and 8 code repositories. The central testbed is the modded-nanogpt **Track-3 Optimization benchmark**: fixed arch/data/batch, with optimizer and schedule free to change, which matches "same tokens and compute".

## Papers
Total downloaded: 46 (all arXiv PDFs in `papers/`; text extractions of the 7 core papers in `papers/text/`). See `papers/README.md` for the full table.

| Title | Year | File | Key info |
|---|---|---|---|
| Interactive Training | 2025 | papers/2510.02297_interactive_training.pdf | Only prior LLM-in-the-loop training control; only rescues a bad LR in GPT-2 finetuning |
| Can LLMs Beat Classical HPO? (autoresearch) | 2026 | papers/2603.24647_llm_vs_classical_hpo_autoresearch.pdf | Classical HPO beats pure LLM; CMA-ES+LLM hybrid (Centaur, Opus 4.6) is best |
| Automated LLM Speedrunning Benchmark | 2025 | papers/2506.22419_automated_llm_speedrunning_benchmark.pdf | Agents struggle to reproduce NanoGPT records |
| AdaLRS | 2025 | papers/2506.13274_adalrs_loss_guided_lr_search.pdf | Non-LLM online LR search baseline |
| Population Based Training | 2017 | papers/1711.09846_population_based_training.pdf | Classic in-run exploit/explore baseline |
| Bilevel Autoresearch / Forking / Reward hacking | 2026 | papers/2603.23420…, 2610.00394…, 2609.28614… | Search-diversity and evaluation-hygiene cautions |
| Muon scalable; Benchmarking optimizers; Fantastic optimizers | 2025 | papers/2502.16982…, 2509.01440…, 2509.02046… | Strong static baselines; the tuning-fairness lesson |
| WSD / Straight-to-zero / Schedule-free / LAWA | 2024–25 | papers/2404.06395…, 2405.18392…, 2410.05192…, 2502.15938…, 2405.15682…, 2306.03241… | Schedule baselines and the agent's decision structure |
| LLaMA, RoPE, RMSNorm, SwiGLU, QK-Norm | 2019–23 | papers/2302.13971…, 2104.09864…, 1910.07467…, 2002.05202…, 2010.04245… | Llama-style transfer architecture |

## Datasets
Total: 2 (see `datasets/README.md`)

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| FineWeb-10B GPT-2 shards | HF `kjj0/fineweb10B-gpt2` | 3.0B train tokens (30 shards) + 100M val; ~6.2 GB | LM pretraining | datasets/fineweb10B_gpt2/ | Validated. Split val into `splits/agent_val_000000.bin` (50M, agent-visible) and `splits/heldout_test_000000.bin` (50M, report only) |
| WikiText-103 test | HF `Salesforce/wikitext` | 283K GPT-2 tokens | OOD LM eval | datasets/wikitext103_test/ | `wikitext103_test_gpt2.bin` uses the same shard format |

## Code Repositories
Total: 8 (see `code/README.md`)

| Name | URL | Purpose | Location |
|---|---|---|---|
| modded-nanogpt | github.com/KellerJordan/modded-nanogpt | **Testbed**: `records/track_3_optimization/train_gpt_simple.py` plus tuned baselines and logs | code/modded-nanogpt/ |
| nanoGPT | github.com/karpathy/nanoGPT | Vanilla GPT-2 124M; scaffold for a Llama-style variant | code/nanoGPT/ |
| autoresearch | github.com/karpathy/autoresearch | Between-run agent loop (contrast protocol) | code/autoresearch/ |
| autoresearch-automl | github.com/ferreirafabio/autoresearch-automl | Classical HPO vs LLM vs Centaur code | code/autoresearch-automl/ |
| interactive-training | github.com/yuntian-group/interactive-training | In-run control plane, LLM agent, Muon GPT example | code/interactive-training/ |
| llm-speedrunner | github.com/facebookresearch/llm-speedrunner | Speedrun-reproduction agent scaffolds | code/llm-speedrunner/ |
| Muon | github.com/KellerJordan/Muon | Reference optimizer | code/Muon/ |
| schedule_free | github.com/facebookresearch/schedule_free | Schedule-free baseline | code/schedule_free/ |

Helper scripts written in this phase: `scripts/arxiv_lookup.py`, `scripts/download_fineweb.py`, `scripts/validate_shards.py`, `scripts/make_splits.py`, `scripts/pdf2txt.py`, `scripts/papers.tsv`.

## Resource Gathering Notes

### Search strategy
The paper-finder service was unavailable ("service not running at localhost:8000"), so search was manual through the arXiv API (`scripts/arxiv_lookup.py`): keyword queries on agent-in-the-loop training, autoresearch, NanoGPT speedrun, LLM HPO and online LR adaptation. Known foundational papers were verified by ID. Repositories were found from paper links and the speedrun ecosystem.

### Selection criteria
Direct relevance to in-run LLM steering of LM pretraining; strong static baselines (optimizers and schedules) the agent must beat; evaluation-hygiene work; the architecture papers for the Llama-style transfer.

### Challenges
- Paper-finder unavailable (fell back to manual search).
- **No `ANTHROPIC_API_KEY` (or OpenAI/OpenRouter keys) is set in this environment.** The `claude` CLI exists at `~/.local/bin/claude`. Options for the experiment runner: (a) call Claude headless (`claude -p "<prompt>" --output-format json`) at each decision point; (b) the experiment-runner agent (itself Claude) acts as the controller, inspecting logs between training segments that are launched as resumable jobs; (c) set an API key. Option (b) needs checkpoint/resume segmentation, which the protocol requires anyway.
- `nvidia-smi` is not on the login node. GPUs are reached through Slurm (`general` partition: A100×4/8, A40, H100, H200 nodes; see the dsi-slurm-native skill).

### Gaps and workarounds
- No dataset was needed beyond FineWeb. Held-out test data was created by splitting the val shard into disjoint halves.
- A Llama-style trainer is not cloned as a separate repo. Build it by modifying `train_gpt_simple.py` (swap ReLU² MLP → SwiGLU; it already has RoPE, RMSNorm, QK-norm, no bias), or use HF `LlamaForCausalLM`.

## Recommendations for Experiment Design
1. **Primary dataset**: FineWeb GPT-2 shards. Train ≤1 epoch. The agent sees `agent_val` only. Report on `heldout_test` (fixed slice, frozen eval script) plus WikiText-103.
2. **Baselines**: Track-3 #36 tuned Muon+AdamW (3250 steps ⇒ 3.2787; or a proportionally shortened budget); a stronger static schedule (linear-to-zero/PowerCool + Tail-EMA); random-perturbation PBT and an AdaLRS-style rule at equal compute; static HPO with the agent's extra compute.
3. **Metrics**: held-out CE/perplexity at an equal step and token budget, mean±std over ≥3 seeds (σ≈0.0013); total compute including probes; OOD loss; intervention logs.
4. **Code to adapt**: `train_gpt_simple.py`. Add (i) checkpoint save/resume per segment, (ii) a JSON knob file read at segment boundaries (LR multipliers per param group, cooldown start/shape, WD, momentum, EMA), (iii) logging of train loss, grad norm and update/weight ratios, plus agent_val loss on a small fixed slice. Reuse Interactive Training's prompt structure and Centaur's "share structured optimizer state" idea.
5. **Compute estimate**: one full 3250-step run took ≈8.4 min train time in the #36 log (8-GPU machine, 155 ms/step). Expect roughly 25–40 min on 4×A100, so a 3-seed × 5-arm study fits in about a day of a 4-GPU node. A shortened budget (e.g., 1000 steps) cuts this by ~3×.
