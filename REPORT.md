# Claude as an In-Training Optimizer Agent for LM Pretraining: a compute-matched pilot study

## 1. Executive Summary
We tested whether Claude (Opus 5.5, called through the Claude Code CLI with `claude -p --output-format json --model claude-opus-5-5`)
can steer GPT-2-small pretraining while it runs and reach lower loss than (a) the same harness frozen on a transferred recipe and
(b) the best static recipe tuned at the full budget. Every token was counted, including probes and rolled-back work.
The run was heavily scaled down: a 1-hour session on a saturated GPU queue, with a 6.55M-token budget per run.
**At this scale the hypothesis is not supported on GPT-2 small.** The primary Claude agent changed the recipe at 15% of its
decisions (it moved the WSD decay start earlier). It never ran a probe. On validation it was slightly worse than the frozen arm
(mean paired gain -0.017 nats, 95% CI [-0.056, +0.022], 3 seeds) and slightly worse than the best tuned static recipe,
AdamW-WSD at LR 6e-4 (-0.014, CI [-0.047, +0.020]). Neither difference is significant.
On the Llama-style decoder the agent again did not beat frozen (-0.026, CI [-0.058, +0.005]).
The main lesson about the design space is that **the information the agent sees drives what it does**. With a pilot table of
short-horizon evidence, Claude kept the LR and only re-timed the decay. Without the table or memory, it fell back on priors
("short budgets want higher LR"), raised the LR to 1.5-2e-3 at 37% of its decisions, and ended up no better. In this unusual
regime the frozen 6e-4 transferred recipe was already close to the optimum, so the agent had little room to improve.
Held-out test loss is scored externally from the saved checkpoints (scoring mode). All numbers below are on the
agent-visible validation split.

## 2. Research Question & Motivation
Hypothesis: an LLM agent that inspects training dynamics, uses checkpoints and budgeted probes, and decides the next
optimization step lowers final held-out loss at a fixed token budget, compared with frozen and tuned static recipes.
The motivation is that practitioners already intervene by hand in long runs (WSD decay timing, LR cuts, rollbacks,
averaging). Prior LLM-for-HPO work (OPRO, AgentHPO, LLAMBO, 2603.24647) acts between runs. The one in-run study
(Interactive Training, 2510.02297) beat only deliberately broken baselines (see `literature_review.md`).
An earlier CIFAR-10 study found an agent that always answered "continue". We built in its fixes: memory of the agent's own
hypotheses, a pilot table, compound actions, a transferred start, and neutral wording about inaction.

## 3. Data Construction
- FineWeb-10B (GPT-2 BPE, uint16 `.bin` shards from `datasets/fineweb10B_gpt2/`).
  Train data is random 1025-token windows from the first 10 train shards (2B tokens). The window sequence is a deterministic
  function of (seed, step), so paired arms share the same init and data order.
- Decisions and tuning used only `splits/agent_val_000000.bin`: 197K tokens at decision points, 524K tokens for the final
  val_loss.
- `splits/heldout_test_000000.bin` was never read by this code. It is reserved for the external scorer.

## 4. Methodology
**Harness** (`src/harness.py`): pure-PyTorch GPT-2 small (124M, 12L/12H/768, tied embeddings, vocab padded to 50304) and a
Llama-style variant (`llama_small`: RoPE, RMSNorm, SwiGLU 2048, no biases, QK-norm, ~124M non-embedding-comparable).
Training used AdamW (β1 0.9, β2 0.95), bf16 autocast, 16×1024 tokens per step, 20 warmup steps, and a budget of
400 steps = **6,553,600 tokens for every run**. Schedule progress is (all tokens processed) / budget, so probes and rollbacks use
up schedule horizon.

**Start recipe for the agent, frozen, rule and random arms (transferred):** the nanoGPT GPT-2 124M ~10B-token recipe
(peak LR 6e-4, wd 0.1, clip 1.0), with WSD decay only in the last 10%.

**Static baselines (tuned at the full budget on val):** seed-0 sweep over LR ∈ {3e-4, 6e-4, 1.5e-3, 3e-3, 6e-3} for AdamW-cosine
(to 10%) and AdamW-WSD (last 40%, linear to 0). The best LR was then run on seeds 1 and 2.
| sweep (seed 0, val) | 3e-4 | 6e-4 | 1.5e-3 | 3e-3 | 6e-3 |
|---|---|---|---|---|---|
| AdamW-WSD | 6.377 | **6.329** | 6.535 | 6.733 | 6.874 |
| AdamW-cosine | 6.475 | **6.411** | 6.545 | 6.686 | 6.864 |
For Llama, only {3e-3, 6e-3} WSD were swept because of time, and 3e-3 was selected. **The Llama static baseline is therefore
under-tuned** (frozen at 6e-4 beats it).

**Claude agent** (`src/controllers.py`):
- Calls are one-shot CLI calls, run every 10% of the budget (9 decisions), or every 5% in a variant (19 decisions).
- Information: validation history, smoothed train curve with LR, grad-norm mean/max, clip rate, spike count, per-layer
  update/weight ratios, snapshots, current recipe, and remaining budget. The agent also sees its own memory of past hypotheses,
  actions and probe results, and a pilot table of 25%-budget runs at 4 LRs on a different seed.
- Tools: `branch_probe` (up to 3 configs × 5-40 steps from the current state; tokens counted), `ema_eval`, `avg_eval`.
- Actions: set_lr, start_decay (time, shape, min), set_wd, set_clip, set_batch, set_beta2, rollback, set_final_weights
  (last/EMA/average), and any compound list.

**Controls:**
- frozen: always "continue".
- rule: rollback + LR×0.5 on a val spike, LR×0.7 on a plateau, decay start fixed at 60%, finish on EMA if EMA is better.
- random: 50% continue, otherwise a random action.

**Agent design variants:** `claude_agent` (primary: full information + tools, 10%), `claude_c05` (5% cadence),
`claude_notools` (no evidence tools), `claude_stateless` (no memory and no pilot table).

**Statistics:** paired per-seed differences, 3 seeds, t-based 95% CI and paired t-test. No multiple-comparison correction
(exploratory).

**Hardware:** NVIDIA A100 80GB PCIe on DSI Slurm (`j004-ds`), plus one A40 worker that crashed before running anything.
Up to 3-5 runs shared each GPU, through a work-queue (`src/worker.py`, `results/queue*.json`).

## 5. Results (validation loss, nats/token; lower is better)
| arch / arm | type | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|---|
| gpt2 / adamw_wsd (lr 6e-4) | static (best) | 6.3285 | 6.3563 | 6.3116 | 6.332 ± 0.023 |
| gpt2 / adamw_cosine (lr 6e-4) | static | 6.4109 | 6.4436 | 6.3999 | 6.418 ± 0.023 |
| gpt2 / frozen | frozen | 6.3136 | 6.3832 | 6.2902 | 6.329 ± 0.048 |
| gpt2 / **claude_agent** (primary) | agent | 6.3431 | 6.3825 | 6.3113 | 6.346 ± 0.036 |
| gpt2 / claude_c05 | agent | 6.3596 | 6.3589 | 6.3084 | 6.342 ± 0.029 |
| gpt2 / claude_notools | agent | 6.3439 | 6.4245 | 6.3173 | 6.362 ± 0.056 |
| gpt2 / claude_stateless | agent | 6.3453 | 6.3475 | 6.3306 | 6.341 ± 0.009 |
| gpt2 / rule | rule | 6.3278 | 6.3669 | 6.3064 | 6.334 ± 0.031 |
| gpt2 / random | random | 6.3329 | 6.3671 | 6.3594 | 6.353 ± 0.018 |
| llama / adamw_wsd (lr 3e-3, under-tuned) | static | 6.0749 | 6.0244 | 6.0469 | 6.049 ± 0.025 |
| llama / frozen | frozen | 5.8851 | 5.9108 | 5.8811 | 5.892 ± 0.016 |
| llama / **claude_agent** | agent | 5.9173 | 5.9459 | 5.8931 | 5.919 ± 0.027 |

Paired gains (positive = arm A is better):
| comparison | per-seed | mean | 95% CI | p |
|---|---|---|---|---|
| gpt2 claude_agent vs frozen | -0.030, +0.001, -0.021 | -0.017 | [-0.056, 0.022] | 0.21 |
| gpt2 claude_agent vs best static (WSD) | -0.015, -0.026, +0.000 | -0.014 | [-0.047, 0.020] | 0.22 |
| gpt2 claude_c05 vs frozen | | -0.013 | [-0.101, 0.075] | 0.58 |
| gpt2 claude_notools vs frozen | -0.030, -0.041, -0.027 | -0.033 | [-0.051, -0.014] | 0.017 |
| gpt2 claude_stateless vs frozen | | -0.012 | [-0.116, 0.091] | 0.66 |
| gpt2 rule vs frozen | | -0.005 | [-0.050, 0.041] | 0.70 |
| gpt2 random vs frozen | | -0.024 | [-0.131, 0.082] | 0.43 |
| llama claude_agent vs frozen | -0.032, -0.035, -0.012 | -0.026 | [-0.058, 0.005] | 0.07 |
| llama claude_agent vs static (under-tuned) | | +0.130 | [0.019, 0.241] | 0.04 |

Every run processed exactly 6,553,600 tokens (budget ratio 1.0). No agent ran a probe, so there was no probe overhead.

### Agent design-space table (GPT-2 unless noted)
| variant | information | tools | cadence | decisions | non-"continue" | ops used | tool use | Claude tokens (3 seeds) | Δ vs frozen |
|---|---|---|---|---|---|---|---|---|---|
| claude_agent (primary) | full + memory + pilot | probe/ema/avg | 10% | 27 | 14.8% | start_decay ×4 | none (0%) | 0.71M | -0.017 |
| claude_c05 | full + memory + pilot | probe/ema/avg | 5% | 57 | 7.0% | start_decay ×4 | ema_eval 1.8%, avg_eval 1.8%, probe 0% | 1.63M | -0.013 |
| claude_notools | full + memory + pilot | none | 10% | 27 | 14.8% | start_decay ×4 | n/a | 0.71M | -0.033* |
| claude_stateless | no memory, no pilot | probe/ema/avg | 10% | 27 | 37.0% | set_lr ×7 (to 1-2e-3), start_decay ×7, final ×1 | none | 0.68M | -0.012 |
| llama claude_agent | full + memory + pilot | probe/ema/avg | 10% | 27 | 11.1% | start_decay ×3 | none | 0.72M | -0.026 |
| rule (non-LLM) | — | ema_eval | 10% | 27 | 11.1% | start_decay ×3 | ema_eval 11% | 0 | -0.005 |
| random (non-LLM) | — | — | 10% | 27 | 44.4% | set_lr/wd/decay/final | — | 0 | -0.024 |
(*CI excludes 0.) Claude CLI calls never failed (0 fallbacks). Raw prompts and responses are in `results/agent_raw/`.
Per-decision logs are in `results/decisions/`.

Figures:
- `figures/curves_gpt2_small.png`, `figures/curves_llama_small.png`: seed-0 train-loss and LR curves for all arms.
- `figures/final_val_*.png`: per-seed final val loss.

## 6. Analysis & Discussion
- **The agent did act, but in a narrow way.** Unlike the CIFAR-10 predecessor it did not answer "continue" every time:
  15-37% of decisions were non-default. Its typical move was sensible: at the first decision it moved the WSD decay start from
  90% to 50-60% (linear to 0), citing the pilot table and the short budget. It then kept that plan. In one seed it started the
  decay "now" at 50%.
- **The tools were essentially unused.** `branch_probe` was never called in any arm. The agent's stated reason, every time, was
  that probes cost 5-10% of a very small budget and that short probes favour lower LR. That is a rational reading of the cost
  model we gave it, and our own prompt text ("short probes favour LR decreases") may have discouraged probing. EMA and averaging
  evaluations were used only twice (c05 arm). By the user's standard, a tool the agent never uses is not an exploration of
  the design space, so the tool axis is effectively untested here.
- **Why no gain? In this regime the transferred recipe was already near-optimal.** The full-budget sweep put the optimum at
  6e-4, the same LR as the "transferred" recipe. Higher LRs were clearly worse at 400 small-batch steps. The only real
  miscalibration was the 10% decay. Frozen (10% decay) and the best static (40% decay) were statistically tied
  (6.329 vs 6.332), so re-timing the decay, which is exactly what the agent did, bought nothing measurable.
  The headroom we planned for did not exist. This is a flaw in our design (we assumed the transferred LR would be too
  low) rather than evidence about agents in general.
- **The information axis changes behaviour.** The pilot table showed lower LR winning at 25% budget. With it, Claude kept 6e-4.
  The stateless variant, without the pilot table or memory, followed the literature prior and raised the LR to 1.5-2e-3. The
  full-budget sweep says this is harmful, yet its final loss was similar (6.341), probably because it also decayed early.
  Seed variance (sd ≈ 0.02-0.05) is larger than any agent effect here.
- **No-tools was significantly worse than frozen** (-0.033, CI excludes 0, n=3). Its actions matched the primary agent's,
  so this is most likely seed-level noise around a small early-decay penalty and should not be over-read.
- **Llama transfer:** the same agent design behaved the same way on Llama (early decay at the first decision) and was not
  better than frozen. The large "win" over the Llama static baseline is an artifact of that baseline's under-tuned LR sweep
  and is **not** evidence for the hypothesis.
- **Rule and random controllers** were also tied with frozen. No controller beat the frozen arm.

## 7. Limitations
- Tiny scale: 6.55M tokens per run (final loss ~6.3, early in training). Conclusions about long-run pretraining control
  (spikes, rollbacks, optimizer switches) cannot be drawn. No loss spikes occurred, so rollback was never exercised.
- Only 3 seeds and no multiple-comparison correction. Effects of 0.01-0.03 nats are below the seed noise.
- The "transferred" recipe turned out to be near-optimal for this budget, which removed the headroom the design assumed.
- Missing baselines and actions from the plan: Muon and Lion statics, an optimizer-switch action, and a larger Llama model.
  The Llama static sweep was incomplete.
- Probe tool: never used, so its value is unmeasured. The prompt's cost warning may have been too strong.
- Operational issues, documented for honesty: the first workers crashed (a view/stride bug, then OOM from too many runs per
  GPU). Affected runs were re-queued and re-run from scratch. Some static runs were chained inside other runs' log files
  (`logs/runs/*.log`, look for `CHAIN ->`). The JSON summaries in `results/runs/` are authoritative.
- All numbers are validation-split numbers. Test-split scoring is done externally from `results/ckpt/` via `src/lm_eval_api.py`.

## 8. Conclusions & Next Steps
At a 6.5M-token GPT-2-small budget, a Claude CLI agent with memory, a pilot table and compound actions acted on 15% of its
decisions (an earlier WSD decay) but did not lower validation loss relative to either the frozen transferred recipe or the
tuned static WSD recipe. It never used the branch-probe tool. Next steps:
1. Use a budget of at least 100M tokens and a transferred recipe with real, verified headroom, for example tuned at a 10×
   shorter budget so the LR is mis-set.
2. Make probing cheaper or framed more neutrally, for example a free "pilot at matched horizon" tool, or let probes be
   continued as the main branch (branch-and-select) so their tokens are not wasted.
3. Add Muon/Lion statics and an optimizer-switch action, and use 5+ seeds.
4. Fully tune the Llama static baseline.

## References
nanoGPT / modded-nanogpt (code/), FineWeb (2406.17557), WSD / MiniCPM (2404.06395), river-valley WSD (2410.05192),
Interactive Training (2510.02297), LLM-vs-classical HPO (2603.24647), OPRO (2309.03409), AgentHPO (2402.01881),
AdamW (1711.05101), RoPE (2104.09864), RMSNorm (1910.07467), SwiGLU (2002.05202), QK-norm (2010.04245). PDFs are in `papers/`.

## Reproduction
`results/queue.json` + `results/queue2.json` (all run configs) → `sbatch --array=0-N scripts/worker.sbatch`
(each task runs `src/worker.py`, which calls `src/harness.py`). Then run `.venv/bin/python src/analyze.py`, which writes
`results/final_runs.json`, `results/summary.json` and `figures/`. Environment: `.venv` (uv), torch 2.15.0+cu132, Python 3.12.
The Claude CLI must be logged in.
