# Planning: Claude as an in-training optimizer agent for LM pretraining

## Motivation & Novelty Assessment
### Why This Research Matters
Pretraining runs are expensive and practitioners routinely intervene mid-run (WSD decay timing, LR cuts, rollbacks,
checkpoint averaging). If a strong LLM agent can make these interventions well, recipes transferred from another
budget/scale could be repaired online instead of by costly re-tuning.
### Gap in Existing Work
literature_review.md: LLM-for-HPO work (OPRO, AgentHPO, LLAMBO, 2603.24647) tunes *between* runs; the only in-run LLM
steering study (Interactive Training, 2510.02297) beats deliberately broken baselines. No study compares an in-run
LLM controller against a frozen-agent ablation AND a full-budget tuned static recipe at equal, fully accounted compute.
The earlier CIFAR-10 study found an agent that never acted (70/70 "continue").
### Our Novel Contribution
A compute-accounted harness (every probe/rollback token counted) where Claude (Claude Code CLI, `claude -p`) controls
GPT-2-small pretraining from a transferred recipe, with deliberately varied agent design (information, tools, actions,
cadence), compared with frozen, rule, random controllers and tuned static AdamW cosine/WSD.
### Experiment Justification
- E1 (primary agent vs frozen, 3 paired seeds): isolates the value of in-training decisions (same start, same harness).
- E2 (vs tuned static cosine/WSD, LR tuned at the full budget on val): can the agent match/beat the optimum.
- E3 (rule / random controllers): is an LLM needed, or does any controller with the same actions help?
- E4 (design-space variants: 5% cadence, no tools, stateless/no-pilot): which agent design choices matter.
- E5 (Llama-style decoder: RoPE/RMSNorm/SwiGLU/QK-norm): does the agent design transfer.

## Research Question
At a fixed, fully-accounted token budget, does a Claude agent that steers AdamW pretraining online reach lower held-out
loss than (a) the same harness frozen on the transferred recipe and (b) the best full-budget-tuned static recipe?

## Direction ranking (from resource_finder; top 3 kept)
1. D1 checkpoint-segmented in-run knob steering (kept: core of E1-E4).
2. D2 budgeted branch-and-select probes with compute accounting (kept: `branch_probe` tool, tokens counted).
3. D3 transfer to Llama-style decoder (kept: E5, same size only).
Pruned: between-run code-editing autoresearch (already studied), agent-invented optimizers (infeasible in 1 h),
data curricula (off-hypothesis), mid-run architecture changes, learned optimizers.

## Design (as executed; scaled to the 1-hour session and a saturated GPU queue)
- Data: FineWeb-10B GPT-2 tokens (uint16 shards). Train = first 10 train shards (random windows, order fixed by seed),
  decisions on `splits/agent_val_000000.bin` only; `splits/heldout_test_000000.bin` reserved for the external scorer.
- Model: GPT-2 small 124M (12L/12H/768, vocab padded 50304, tied embeddings), pure PyTorch SDPA, bf16 autocast.
- Budget: 400 steps x 16 x 1024 = 6.55M tokens per run, identical for every arm; probes and rolled-back work count.
- Transferred start (agent, frozen, rule, random): nanoGPT long-run recipe: AdamW peak LR 6e-4, wd 0.1, clip 1,
  warmup 20, WSD decay only in the last 10%.
- Static baselines tuned at the full budget on val (seed 0 sweep over LR {1.5e-3, 3e-3, 6e-3}) for AdamW-cosine
  (min 0.1) and AdamW-WSD (40% linear decay to 0); best LR re-run on seeds 1, 2.
- Agent: Claude Opus 5.5 via `claude -p --output-format json --model claude-opus-5-5`, every 10% (variant: 5%).
  Information: val history, smoothed train curve, grad-norm/clip rate, spike count, update/weight ratios,
  snapshots, own memory of hypotheses + probe results, pilot table (25%-budget runs at different LRs, other seed).
  Tools: branch_probe (budgeted), ema_eval, avg_eval. Actions: set_lr, start_decay (time/shape/min), set_wd, set_clip,
  set_batch, set_beta2, rollback, set_final_weights (last/EMA/average), any compound list.
  The prompt states the recipe is transferred and that inaction is also a decision (lesson from CIFAR-10 study).
- Not done (time): Muon / Lion static baselines, optimizer-switch action, larger Llama scale.

## Statistics
Paired per-seed differences (seed = same init + data order) on validation loss; mean, 95% t-CI over 3 seeds,
paired t-test. Held-out test loss is computed by the external scorer from the saved checkpoints.

## Success criteria
Agent beats frozen with CI excluding 0 (fixing the transferred recipe); stretch: agent <= best static.
Non-trivial action rate and non-zero tool usage.

## Ambiguities in scoring/interface.md
- "primary": exactly one agent arm per arch is primary (`claude_agent`).
- The best static arm is reported as `adamw_cosine` / `adamw_wsd` with the selected LR in `notes`.
