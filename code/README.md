# Cloned Repositories (shallow clones, `--depth 1`)

No code references were specified by the user, so all repositories below came from search.

## 1. modded-nanogpt (KellerJordan) — **primary testbed and baselines**
- URL: https://github.com/KellerJordan/modded-nanogpt · Location: `code/modded-nanogpt/`
- **Key file for this project: `records/track_3_optimization/train_gpt_simple.py`** (372 lines, single file, torchrun on {1,2,4,8}× A100/H100).
  - Fixed model: GPT-2-small-sized (12 layers, d=768, head_dim 128, vocab 50304). It is already modern: RoPE, RMSNorm, QK-norm, ReLU², no biases, untied embed/head, zero-init projections.
  - Fixed batch: 8×64×1024 = 524,288 tokens/step, seq len 1024. Data: `data/fineweb10B/fineweb_{train,val}_*.bin`.
  - Optimizer: Muon (hidden matrices, lr .025, wd .05) plus aux AdamW (embed .7 / head .004 / 1-D .015, betas (.8,.95), wd .001). Trapezoidal schedule: flat, then linear cooldown over the last 70% (`set_hparams(step, cooldown_frac=0.7)`).
  - Validation: first 10.5M tokens of the val shard.
- **Track-3 benchmark** (`records/track_3_optimization/README.md`): minimize *steps* to reach 3.28 val loss with fixed arch/data/batch. Optimizer, hyperparameters, schedules and init may change. This is exactly the "same tokens and compute" setting of our hypothesis.
  - Well-tuned static baselines with logs in `results/`: **#36 tuned Muon+AdamW = 3250 steps (3.2787, n=10)**; #2 AdamW ≈ 5625 steps; #21 Shampoo 4100; human/AI-community world record **#46 = 2690 steps** (SOAP-Muon + PowerCool + EMA-Nesterov + Tail-EMA …).
  - Noise: σ ≈ 0.0013. Rules forbid per-run decisions based on val loss ("no val spam"). An agent-steered run therefore needs a separate agent-visible split. We created one (see datasets/README.md).
  - Reference curve (#36 log): val 3.925 @375, 3.566 @1375, 3.398 @2375, 3.304 @3000, 3.277 @3250. That run took ≈503 s of train time at 155 ms/step on its 8-GPU machine.
  - Reproduce any result: the script is embedded in each log, before the `===` line.
- Other useful files: `records/track_1_short/2024-06-06_AdamW` (llm.c-style AdamW GPT-2 baseline log), `2024-10-10_Muon/train_gpt2.py`, `2024-10-14_ModernArch/train_gpt2.py` (simple single-file trainers), and `train_gpt.py` + `track_1_short/` (the current wallclock record, very complex, needs FA3/CUDA 13, **not recommended**).
- Requirements: torch ≥ 2.10 (track 3 says torch==2.11; beware NaNs on A100 with torch 2.10 + compile), huggingface_hub.

## 2. nanoGPT (karpathy)
- URL: https://github.com/karpathy/nanoGPT · `code/nanoGPT/`
- Classic GPT-2 (124M) trainer (`train.py`, `model.py`: LayerNorm, GELU, learned pos-emb, biases, AdamW, cosine). Use it as the *vanilla GPT-2* architecture baseline, or as a scaffold for a Llama-style variant (swap in RoPE / RMSNorm / SwiGLU / no-bias / QK-norm).

## 3. autoresearch (karpathy)
- URL: https://github.com/karpathy/autoresearch · `code/autoresearch/`
- An agent edits `train.py`, trains for a fixed 5 min, keeps or discards the change, and repeats (`program.md` = agent instructions). Metric: val_bpb. The model is a ~50M GPT with Muon+AdamW and a custom 8K BPE tokenizer (`prepare.py` downloads its own data).
- Relevance: this is the canonical *between-run* agent-optimization protocol, a contrast or ablation for our *in-run* steering. Single-GPU H100 assumed.

## 4. autoresearch-automl (ferreirafabio) — paper 2603.24647
- URL: https://github.com/ferreirafabio/autoresearch-automl · `code/autoresearch-automl/`
- Classical HPO (CMA-ES, TPE, SMAC, random) vs LLM agents vs the hybrid **Centaur** on the autoresearch task, with a 14-HP search space and logs. Use it for the "LLM vs classical search" baseline design and for prompt formats that expose optimizer state to the LLM.

## 5. interactive-training (yuntian-group) — paper 2510.02297
- URL: https://github.com/yuntian-group/interactive-training · `code/interactive-training/`
- v2 is a framework-independent control plane. `TrainingSession` registers "knobs" (LR, momentum, WD, …) and actions (checkpoint save/restore/branch). An optional plan/act/reflect `LLMAgent` (`src/interactive_training/agents/agent.py`, OpenAI-compatible client only) receives downsampled metric histories.
- Examples: `examples/muon_gpt.py` (LLM-babysat Muon on a small from-scratch LM; arms: agent / fixed default / hand warmup / AdamW, 3 seeds) and `examples/layerwise_lr_gpt.py` (FineWeb GPT with layerwise LR knobs).
- Its prompt template (paper appendix) is a good starting point for our agent's observation format. To use Claude, write an `LLMClient` adapter (`complete(system, user, tools)`). No ANTHROPIC_API_KEY is set in this environment (see resources.md).

## 6. llm-speedrunner (facebookresearch) — paper 2506.22419
- URL: https://github.com/facebookresearch/llm-speedrunner · `code/llm-speedrunner/`
- Automated LLM Speedrunning Benchmark: agent scaffolds (AIDE-style tree search, `launch_scientist.py`), the record scripts, and hints. It even has `setup_claude_openai_compatible_api.py`. Useful for scaffold design, not required.

## 7. Muon (KellerJordan)
- URL: https://github.com/KellerJordan/Muon · `code/Muon/` — reference Muon implementation (`muon.py`), incl. `MuonWithAuxAdam`.

## 8. schedule_free (facebookresearch)
- URL: https://github.com/facebookresearch/schedule_free · `code/schedule_free/` — Schedule-Free AdamW/SGD. An optional static "no schedule needed" baseline.

## Not cloned (pointers)
- karpathy/llm.c (GPT-2 124M reproduction reference: 3.28 val loss on 10B tokens) — not needed; its loss target is reproduced in modded-nanogpt.
- HF `transformers` `LlamaConfig`/`LlamaForCausalLM` (pip) — quickest way to get a reference Llama-style model (RoPE, RMSNorm, SwiGLU, no bias) for the transfer direction.
