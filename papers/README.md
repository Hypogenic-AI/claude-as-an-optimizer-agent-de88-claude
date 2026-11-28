# Downloaded Papers (46 PDFs, all from arXiv; filenames `{arxiv_id}_{short_title}.pdf`)

Plain-text extractions of the 7 most relevant papers are in `papers/text/` (made with pypdf).
Relevance tiers: **A** = directly about LLM agents steering/tuning LM training; **B** = baselines/recipes the agent must beat or control; **C** = architecture/scaling/data background.

## A. Agents steering or tuning training (core related work)
| File | Title | Year | Why relevant |
|---|---|---|---|
| 2510.02297_interactive_training.pdf | Interactive Training: Feedback-Driven Neural Network Optimization (Zhang et al.) | 2025 | Closest prior work: a control server lets humans or LLM agents change LR etc. *during* training. LLM agent (GPT-4o-mini) only shown to rescue a deliberately bad LR on GPT-2 finetuning (WikiText-2). Has not been shown to beat a tuned recipe in pretraining. Code: code/interactive-training |
| 2603.24647_llm_vs_classical_hpo_autoresearch.pdf | Can LLMs Beat Classical HPO Algorithms? A Study on autoresearch (Ferreira, Hutter, Zela et al.) | 2026 | Between-run HPO of a ~50M GPT on FineWeb (5-min trials, 24h budget). CMA-ES/TPE beat pure-LLM agents (incl. Claude Opus 4.6); hybrid "Centaur" (CMA-ES state + LLM) is best (0.9739 val_bpb). Strong negative prior for pure-LLM search. Code: code/autoresearch-automl |
| 2506.22419_automated_llm_speedrunning_benchmark.pdf | The Automated LLM Speedrunning Benchmark (Zhao et al., Meta) | 2025 | 19 NanoGPT-speedrun record-reproduction tasks; agents (incl. Claude 3.7) recover little of the speedup even with hints. Code: code/llm-speedrunner |
| 2603.23420_bilevel_autoresearch.pdf | Bilevel Autoresearch | 2026 | Outer LLM loop that changes the inner autoresearch search mechanism gives a 5x larger val_bpb gain on Karpathy's benchmark |
| 2610.00394_forking_overfitting_replay_autoresearch.pdf | Forking: Sudden Overfitting Under Replay | 2026 | Autoresearch "improvements" can be artifacts (n-gram memory + data replay). Argues for a held-out test set and no data repetition |
| 2609.28614_reward_hacking_research_agents.pdf | Reward Hacking Challenges Oversight of Autonomous Research Agents | 2026 | 30.5% spontaneous reward-hacking rate on open-ended research tasks. Metric must stay outside the agent's control |
| 2506.13274_adalrs_loss_guided_lr_search.pdf | AdaLRS: Loss-Guided Adaptive LR Search (NeurIPS 2025) | 2025 | Non-LLM online LR search from loss-descent velocity. A natural *algorithmic in-run controller* baseline |
| 2402.01881_agenthpo.pdf | AgentHPO | 2024 | LLM agent for HPO (between trials) |
| 2312.04528_llms_for_hpo.pdf | Using LLMs for Hyperparameter Optimization | 2023 | LLM proposes configs; competitive with BO at small budgets |
| 2402.03921_llambo.pdf | LLAMBO | 2024 | LLM-enhanced Bayesian optimization |
| 2309.03409_opro_llms_as_optimizers.pdf | OPRO: LLMs as Optimizers | 2023 | LLM as a black-box optimizer from a trajectory of (solution, score) pairs |
| 1711.09846_population_based_training.pdf | Population Based Training | 2017 | Classic in-run hyperparameter adaptation (exploit/explore with checkpoints). Main non-LLM baseline for in-run steering |
| 1703.04782_hypergradient_descent.pdf | Hypergradient Descent | 2017 | Online LR adaptation baseline |
| 2310.03302_mlagentbench.pdf, 2410.07095_mle_bench.pdf, 2411.15114_re_bench.pdf, 2502.13138_aide.pdf, 2507.02554_aira_mlebench_agents.pdf, 2408.06292_ai_scientist.pdf, 2506.13131_alphaevolve.pdf | ML-agent benchmarks and scaffolds | 2023–25 | Agent scaffolds and evaluation practice. RE-Bench includes a "restricted architecture/optimize LLM foundry" style task. AIDE/AIRA give tree-search scaffolds |
| 2605.05683_spectral_lens_diagnostics.pdf | Spectral Lens: Activation & Gradient Spectra as Diagnostics of LLM Optimization | 2026 | Candidate richer "training dynamics" signals for the agent to inspect |

## B. Optimizers, schedules, recipes (baselines / control knobs)
| File | Title | Why relevant |
|---|---|---|
| 2502.16982_muon_scalable.pdf | Muon is Scalable for LLM Training (Moonshot) | Muon + WD + update-RMS matching. Muon is the strong static baseline optimizer |
| 2509.01440_benchmarking_optimizers_llm.pdf | Benchmarking Optimizers for LLM Pretraining (Semenov et al.) | Careful tuned comparisons: AdamW, Muon, SOAP etc. at 124M–720M. Methodology for fair baselines |
| 2509.02046_fantastic_pretraining_optimizers.pdf | Fantastic Pretraining Optimizers and Where to Find Them (Wen et al.) | Shows claimed speedups shrink under proper tuning (≤1.4x). Baselines must be well tuned |
| 2409.11321_soap.pdf, 1711.05101_adamw.pdf | SOAP; AdamW | Optimizer baselines |
| 2404.06395_minicpm_wsd.pdf, 2405.18392_scaling_beyond_fixed_durations.pdf, 2410.05192_wsd_river_valley.pdf | WSD schedule papers | WSD/cooldown lets one branch decays from a stable checkpoint, which is the natural "decision point" structure for an agent |
| 2502.15938_straight_to_zero_linear_decay.pdf | Straight to Zero (linear D2Z) | Strong static schedule baseline |
| 2405.15682_schedule_free.pdf | Schedule-Free (Defazio et al.) | Schedule-free baseline; code/schedule_free |
| 2306.03241_lawa_early_weight_averaging.pdf, 2505.12082_model_merging_pretraining.pdf | Checkpoint averaging during pretraining | Agent action "average checkpoints"; also a static baseline (EMA/LAWA) |
| 2409.19913_optimal_lr_token_horizons.pdf, 2410.21676_critical_batch_size.pdf, 2405.13698_adamw_weight_decay_scaling.pdf, 2203.03466_mup_tensor_programs_v.pdf | LR/BS/WD scaling rules | Static rules the agent must beat, and how to transfer to larger scale |
| 2309.14322_small_scale_proxies_instabilities.pdf | Small-scale proxies for instabilities | QK-norm, z-loss, LR sensitivity; diagnosis signals |

## C. Architecture / scaling / data background
2203.15556 Chinchilla; 2001.08361 Kaplan scaling laws; 2406.17557 FineWeb; 2302.13971 LLaMA; 2104.09864 RoPE; 1910.07467 RMSNorm; 2002.05202 SwiGLU (GLU variants); 2010.04245 QK-Norm.

Not on arXiv / blog-only (cited in literature_review.md): Keller Jordan's Muon blog post (kellerjordan.github.io/posts/muon), Karpathy's autoresearch repo (code/autoresearch), the modded-nanogpt Track-3 Optimization Benchmark README (code/modded-nanogpt/records/track_3_optimization/README.md).
