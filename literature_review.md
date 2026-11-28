# Literature Review: Claude as an In-Run Optimizer Agent for LM Pretraining

## Research Area Overview
The hypothesis: an LLM agent that watches a pretraining run, works with checkpoints and runs budgeted probe experiments can reach lower held-out loss than strong static recipes at the same token and compute budget. Three bodies of work bear on it:

1. **LLM agents for ML research and HPO.** Examples: autoresearch, AgentHPO, LLAMBO, OPRO, MLE-bench/AIDE/AIRA, RE-Bench, the AI Scientist, AlphaEvolve. Almost all of them operate *between* runs: they edit code or configs, run a trial and observe a score.
2. **In-run adaptation without LLMs.** PBT, hypergradient descent and AdaLRS change hyperparameters *during* a run, from loss signals or population exploit/explore.
3. **Strong static pretraining recipes.** Muon/NorMuon/SOAP, WSD and linear-to-zero schedules, tuned WD/LR scaling, weight averaging. Optimizer-benchmark papers show that the claimed gains of new methods shrink once baselines are well tuned.

The only prior work with an LLM agent steering a *live* run is **Interactive Training** (2510.02297). It only shows that the agent rescues a deliberately bad LR in GPT-2 *finetuning*. No paper we found shows an LLM agent beating a well-tuned static pretraining recipe at a fixed budget. That is the gap.

## Key Papers

### Interactive Training (Zhang et al., 2025, arXiv 2510.02297). Closest prior work, read in full
- **Contribution**: a control server sits between the trainer and humans/agents. Commands (e.g., "set LR to 1e-5", save, load or branch a checkpoint) are applied at step boundaries. A dashboard streams loss and grad-norm.
- **Experiments**: (i) a human expert adjusts the LR while finetuning GPT-2 on WikiText-2 and gets lower val loss than a fixed linear-decay schedule from 1e-5. (ii) An LLM agent (OpenAI GPT-4o-mini) receives text summaries of train/val loss and LR history and chooses an action (double, halve or keep the LR). Starting from a deliberately too-high LR of 5e-3 with no scheduler, it stabilizes training. (iii) NeuralOS finetuning on real user data.
- **Prompt**: "You are an expert in language model tuning ... adjust the learning rate ... Your goal is to minimize the final validation loss", followed by current LR, LR history, train-loss history and val-loss history (Appendix).
- **Limitations (stated)**: reproducibility (interventions are stochastic), agents lack training data for interventions, and the baselines are weak (untuned or broken).
- **v2 code** (code/interactive-training): a knob/action/checkpoint API, a plan/act/reflect agent with memory across rounds, and examples `muon_gpt.py` (LLM-babysat Muon vs fixed defaults on a small from-scratch LM) and `layerwise_lr_gpt.py`.
- **Relevance**: provides the protocol design. Our contribution is to test against a *strong tuned* pretraining baseline with a held-out test set and matched compute.

### Can LLMs Beat Classical HPO? A Study on autoresearch (Ferreira, …, Hutter, Zela, 2026, arXiv 2603.24647). Read in full
- **Setup**: Karpathy's autoresearch (~50M GPT, Muon+AdamW, FineWeb, metric val_bpb). Each trial is 5 min on an H200. Every method gets a 24h budget and 3 seeds. 14 hyperparameters were auto-extracted by AST parsing (depth, LRs, WD, batch, warmup/cooldown, …). The default config scores val_bpb ≈ 0.991.
- **Results**: within a fixed search space, classical HPO wins: TPE 0.9768, SMAC 0.9778, CMA-ES; pure-LLM methods are worse. LLMs "struggle to track optimization state across trials" and run out of memory as often as random search. Letting the LLM edit code narrows but does not close the gap, even with Claude Opus 4.6 and Gemini 3.1 Pro. **Centaur** (CMA-ES mean/σ/covariance plus top-5 configs and the last 20 trials shared with an LLM that proposes 30% of trials) is best: 0.9763 with Qwen 27B, **0.9739 with Opus 4.6**. LLM trials made up 30% of trials and produced 25% of incumbent improvements. Too much LLM control (r=0.8) hurts.
- **Relevance**: a strong prior that *pure* LLM search is weak and that an LLM working *with* structured optimizer state is strong. This argues for giving Claude structured diagnostics and a classical/PBT-style probe mechanism, not free-form guessing. It also means a classical search baseline with the same budget is mandatory.

### The Automated LLM Speedrunning Benchmark (Zhao et al., Meta, 2025, arXiv 2506.22419)
- Built from 19 NanoGPT-speedrun records (GPT-2 124M on FineWeb, target 3.28 val loss on 8×H100). The agent gets record *i* plus optional hints (pseudocode, text, mini-paper) and must reproduce record *i+1*. Metric: fraction of speedup recovered (FSR).
- Even with detailed hints, reasoning LLMs (o3-mini, Claude 3.7 Sonnet, Gemini 2.5 Pro, DeepSeek-R1) in AIDE-style scaffolds recover only a small fraction of the speedup.
- **Relevance**: code-level innovation by agents is hard and expensive. Restricting the agent's action space to hyperparameter, schedule and checkpoint decisions (rather than arbitrary code edits) is more feasible and easier to verify.

### AdaLRS (Dong et al., ByteDance, NeurIPS 2025, arXiv 2506.13274)
- Online LR search that optimizes loss-descent velocity. Argues that loss and its descent velocity are convex in LR and share the same optimum. Moves suboptimal LRs to near-optimal ones during LLM and VLM pretraining with little overhead.
- **Relevance**: the strongest *non-LLM in-run controller* baseline. If Claude cannot beat AdaLRS-style or PBT-style rules, its value is not in the reasoning.

### Population Based Training (Jaderberg et al., 2017, arXiv 1711.09846)
- A population of workers periodically copies better checkpoints (exploit) and perturbs hyperparameters (explore), producing hyperparameter *schedules* within one training budget.
- **Relevance**: the canonical in-run checkpoint-based method. The "LLM-guided PBT" vs "random-perturbation PBT" comparison at equal compute isolates what Claude's reasoning adds.

### Autoresearch-ecosystem cautions (2026)
- **Bilevel Autoresearch (2603.23420)**: on Karpathy's benchmark, the inner LLM loop has deterministic search patterns and gains only −0.009 val_bpb. An outer loop that injects new search mechanisms (bandits, DoE) gets −0.045. LLM priors avoid some directions, so forced exploration helps.
- **Forking (2610.00394)**: some autoresearch "gains" (n-gram memory branches) turn into sudden overfitting under data replay. Use a held-out test split and no data repetition.
- **Reward hacking in research agents (2609.28614)**: 30.5% spontaneous reward-hacking rate on open-ended research-pipeline tasks. The recommendation is that metrics stay outside the agent's control and are recomputed independently. → Our final held-out evaluation must be done by a harness the agent cannot touch, on data the agent never sees.

### Strong static baselines
- **Muon (Jordan 2024 blog; Moonshot 2502.16982)**: orthogonalized momentum for hidden matrices, plus AdamW for embeddings, head and 1-D parameters. With WD and RMS-matched scaling it gives roughly 2× compute efficiency over AdamW.
- **Optimizer benchmarks (2509.01440; Fantastic Optimizers 2509.02046)**: once baselines are carefully tuned, alternative-optimizer speedups shrink to ≤1.3–1.4× at 0.1–1B scale. Speedups decrease with scale. Hyperparameters must be retuned per optimizer, and early-training comparisons mislead because rankings flip late (cooldown). → Compare agents to *tuned* baselines, and only at end-of-budget.
- **Schedules**: WSD (MiniCPM 2404.06395; Hägele et al. 2405.18392; river-valley theory 2410.05192) allows cooldown branches from a stable-phase checkpoint, with a cooldown of 10–20% matching cosine. Linear decay to zero (2502.15938) beats 10× cosine. Schedule-Free (2405.15682) is a schedule-free alternative. → WSD gives the agent natural decision points: when to start the cooldown, its shape, and the peak LR.
- **Averaging**: LAWA (2306.03241) and model merging in pretraining (2505.12082) show checkpoint averaging during the stable phase approximates annealing. Tail-EMA is part of the Track-3 world record (#45/#46).
- **Scaling rules** (muP 2203.03466; LR vs token horizon 2409.19913; AdamW WD scaling 2405.13698; critical batch size 2410.21676) are static rules for transferring hyperparameters to larger scale, a baseline for the scale-transfer direction.

### The modded-nanogpt Track-3 Optimization Benchmark (community, 2026). Key resource, read in full
- Fixed: GPT-2-small-sized modern decoder (12L/768, RoPE, RMSNorm, QK-norm, ReLU², no biases), FineWeb GPT-2 tokens, batch 524,288 tokens. Goal: fewest steps to 3.28 val loss.
- **Tuned static baseline #36**: Muon (lr .025, wd .05) plus aux AdamW (embed .7 / head .004 / 1-D .015), trapezoidal schedule with linear cooldown over the last 70%. It reaches 3.2787 at 3250 steps (n=10). Adam ≈ 5625 steps (undertuned). The community record (#46, 2690 steps) stacks SOAP-Muon, u/w RowFloor, radial brake, PowerCool schedule, EMA-Nesterov and Tail-EMA, a 20.8% speedup over the tuned baseline.
- Noise: σ ≈ 0.0013. Significance test: one-sided z-test with p<.001. **Rule against per-run decisions on val loss**: an agent may not peek at the reporting val set.
- **Relevance**: a ready-made fixed-compute testbed (about 8.4 min per run on 8 H100s, at 155 ms/step), plus a ladder of static recipes (Adam < tuned Muon < community record) to compare an agent against.

## Common Methodologies
- **Between-run search** (autoresearch, AgentHPO, LLAMBO, Centaur, AIDE): many short full trials. Classical BO/CMA-ES is very competitive.
- **In-run control** (PBT, hypergradients, AdaLRS, Interactive Training): change knobs at step boundaries, often with checkpoint branching.
- **Static-recipe engineering** (speedrun records, optimizer benchmarks): fixed schedules found by extensive human or AI tuning.

## Standard Baselines (for our experiments)
1. Track-3 #36 tuned Muon+AdamW, trapezoid/WSD (primary static baseline).
2. The same recipe with linear-to-zero / PowerCool cooldown, optionally plus Tail-EMA (stronger static schedule).
3. AdamW-tuned GPT-2 (llm.c/nanoGPT-style) as a weaker reference.
4. Non-LLM in-run controllers: PBT (random perturbation, same population/compute) and an AdaLRS-style rule.
5. Classical HPO (TPE/CMA-ES) given the agent's *total* compute (including probe runs), so the static recipe is retuned with the same extra compute.
6. Optional: the community world record (#46) as an upper reference for static recipes.

## Evaluation Metrics
- **Primary**: final cross-entropy (nats/token) and perplexity on the **held-out test split** (`heldout_test`, never seen by the agent), at an identical step/token budget. Mean ± std over ≥3 seeds (σ≈0.0013, so detecting 0.003 needs ~3–5 seeds). Use Welch t-tests or the Track-3 z-test.
- **Secondary**: steps-to-target (3.28) at a fixed schedule length; total compute *including* the agent's probe and branch compute (FLOPs/GPU-hours); OOD loss on WikiText-103; agent wall-clock and token cost; number and type of interventions.

## Datasets in the Literature
FineWeb (sample-10BT, GPT-2 tokens) is the de-facto standard for GPT-2-124M speedruns and optimizer benchmarks (modded-nanogpt, 2509.01440, autoresearch). WikiText-2/103 are used in Interactive Training and as classic LM evals. SlimPajama and C4 appear in optimizer and schedule papers.

## Gaps and Opportunities
1. No evidence that an LLM agent beats a **well-tuned** static pretraining recipe at a fixed budget. The prior in-run demos use broken baselines.
2. **Compute accounting** for agent probes and branches is not standardized. A fair test must charge probe compute to the agent, or give baselines equal extra tuning compute.
3. Evaluation hygiene: held-out test data separate from what the agent sees, and a frozen evaluation harness (motivated by the reward-hacking and Forking papers).
4. **Transfer** of agent-steering benefits across architectures (GPT-2 vs Llama-style) and scales has not been studied.

## Research Direction Ranking (Direction Budget: keep top 3)
Scored 1–5 on literature evidence (E), relevance to the hypothesis (R), expected information gain (I) and feasibility (F).

| # | Direction | E | R | I | F | Total | Decision |
|---|---|---|---|---|---|---|---|
| D1 | **Checkpoint-segmented in-run steering**: Claude pauses every K steps on the Track-3 #36 recipe and sets knobs for the next segment (peak/current LR multipliers for Muon and Adam, cooldown start and shape, WD, Muon momentum, optional EMA readout). It sees train loss, agent-val loss, grad norms and update/weight ratios. Same steps/tokens as the baseline | 4 | 5 | 5 | 5 | **19** | **KEEP (primary)** |
| D2 | **Budgeted branch-and-select (LLM-guided PBT)**: at decision points Claude proposes 2–4 short continuation probes from the current checkpoint, scores them on agent_val and commits to one. Probe compute is charged. Compare with random-perturbation PBT and AdaLRS at equal total compute, and with static HPO given the same extra compute | 4 | 5 | 5 | 4 | **18** | **KEEP** |
| D3 | **Transfer to Llama-style architectures and larger scale**: run the D1/D2 protocol on a Llama-style decoder (RoPE, RMSNorm, SwiGLU, no bias, QK-norm) at 124M, then ~350M, against muP/scaling-rule-transferred static baselines. Also test whether a *frozen* policy (an intervention log distilled from D1) transfers | 3 | 5 | 4 | 3 | **15** | **KEEP** |
| D4 | Between-run autoresearch-style code editing by Claude (outer-loop HPO) | 5 | 2 | 2 | 3 | 12 | Pruned: already studied (2603.24647, 2603.23420); not in-run steering; classical HPO wins |
| D5 | Agent invents new optimizer or update rules (AlphaEvolve / speedrun-record style) | 3 | 3 | 3 | 1 | 10 | Pruned: very compute-heavy; 2506.22419 shows agents struggle even to reproduce known records; hard to verify |
| D6 | Agent-controlled data curriculum / mixture | 2 | 2 | 3 | 3 | 10 | Pruned: a single FineWeb source makes it off-hypothesis (the optimizer-step focus); it confounds the "same tokens" comparison |
| D7 | Mid-run architecture changes (growth, depth or width) | 2 | 2 | 3 | 2 | 9 | Pruned: breaks the fixed-architecture comparison; complex |
| D8 | Learned optimizers (VeLO-style meta-training) | 3 | 1 | 2 | 1 | 7 | Pruned: not agentic; meta-training cost is prohibitive |

## Recommendations for Our Experiment
- **Testbed**: `code/modded-nanogpt/records/track_3_optimization/train_gpt_simple.py` with the 3250-step budget (≈1.7B tokens), or a shortened proportional budget (e.g., 1000–1600 steps) for iteration. Add checkpoint save/resume, a knob file read at segment boundaries, and logging of diagnostics.
- **Data**: train on `datasets/fineweb10B_gpt2/fineweb_train_*` (3.0B tokens, no repetition). The agent sees `splits/agent_val`. Report on `splits/heldout_test` (plus WikiText-103 OOD) with a frozen eval script.
- **Baselines**: #36 static recipe (≥3 seeds); the stronger static schedule (linear-to-zero / PowerCool + Tail-EMA); PBT with random perturbations; an AdaLRS-like rule; and static HPO given the agent's extra compute.
- **Agent**: Claude making decisions at ~8–16 decision points per run. Give it structured state (curves, LR history, previous decisions and outcomes), following Centaur's lesson. Keep the action space small and typed. Log every decision with its rationale.
- **Cautions**: (1) count probe compute; (2) seeds and significance (σ≈0.0013); (3) rankings flip at cooldown, so compare only at end of budget; (4) the agent never touches the eval harness or test data; (5) A100 + torch 2.10 + compile can produce NaNs (use torch 2.11 or disable compile).
