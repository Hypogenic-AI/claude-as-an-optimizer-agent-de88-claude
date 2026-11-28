# Claude as an Optimizer Agent for GPT-2-small Pretraining (300M tokens per run)

> **Scoring mode.** Held-out test loss, the gains over the frozen and static arms, and the scored action-rate and compute metrics
> are computed by the external scorer (`scoring/eval.py`) from `results/final_runs.json`, the checkpoints in `results/ckpt/`
> and the decision logs in `results/decisions/`. This report therefore gives **no measured loss numbers**. It describes the
> design and protocol, and reports qualitative behaviour from the decision logs. The validation-split statistics the harness
> logged are in `results/analysis.json`, and the scorer's output is the authoritative result.

## 1. Executive summary
**Question.** At an identical, fully accounted budget of 300M training tokens, can Claude (Claude Code CLI, `claude -p`) steer
GPT-2-small (124M) pretraining online and reach a lower held-out loss than (a) the same harness frozen on a transferred recipe,
and (b) a strong static recipe chosen for this budget?

**What was run.** One Slurm array of 12 single-GPU runs, each at 300,023,808 tokens:
- Primary Claude agent, 3 paired seeds, decisions every 10%.
- Frozen agent, 3 seeds: same harness and start, every decision is "continue".
- Static AdamW-WSD at a budget-appropriate LR, 3 seeds.
- One seed each of a rule-based controller, a random controller, and a Claude variant deciding every 5%.

The agent and frozen arms start from a recipe transferred from a much longer, larger-batch run (nanoGPT 10B-token GPT-2 recipe).

**Main caveats.**
- Only one static recipe (WSD at peak LR 1.5e-3) could be run. One 300M-token run takes about 46 min on an A100 or H200, and
  the whole session is limited to 60 min, so no full-budget LR sweep was possible. "Best static" therefore means "best of one
  plausible strong recipe", not a tuned optimum.
- The rule, random and 5%-cadence arms have one seed each.
- The Llama-style transfer study was not run at 300M (Section 7).

## 2. Research question and motivation
Practitioners intervene in long pretraining runs: they choose when to start WSD decay, cut the LR after spikes, roll back, and
average checkpoints. Held-out LM loss is smooth, so small effects of such interventions are measurable. Prior LLM-for-HPO
work tunes *between* runs (OPRO, AgentHPO, LLAMBO, CMA-ES+LLM hybrids). The one in-run LLM-steering study (Interactive
Training, arXiv 2510.02297) beats only deliberately broken baselines (`literature_review.md`). A predecessor CIFAR-10 study
found Claude answering "continue" at every decision. This study builds in the fixes from that study:
- Memory of the agent's own hypotheses and tool results.
- A prompt that states inaction is also a decision, and that the start recipe is transferred.
- Compound actions.
- Longer, budget-accounted look-ahead probes (up to 300 steps, about 10M tokens per config).
- A 10% decision cadence, with a 5% variant.

## 3. Data
- **Corpus.** FineWeb-10B, pre-tokenized with the GPT-2 tokenizer into uint16 shards (`datasets/fineweb10B_gpt2/`).
- **Training data.** Random 1024-token windows from train shards 1–10 (about 1B tokens, so a 300M run sees mostly fresh text).
  The windows are drawn by a counter-based RNG keyed on (seed, stream, step), so the same seed means the same data order in every arm.
- **Agent-visible validation.** `splits/agent_val_000000.bin`, used for all controller decisions and for `val_loss` in the
  manifest. Decisions use 393K tokens; the final value uses 1.05M tokens.
- **Held-out test.** `splits/heldout_test_000000.bin`, disjoint from validation. It is never read by any run and is used only by the external scorer.

## 4. Methodology
### Harness (`src/harness.py`)
- **Model** (`src/model.py`). GPT-2 small: 12 layers, 12 heads, width 768, learned positional embeddings, LayerNorm, GELU,
  biases, tied embeddings, vocab padded to 50304. About 124M parameters.
- **Training.** bf16 autocast, SDPA attention, `torch.compile` on the main trajectory, fused AdamW (β1 = 0.9).
- **Batch and budget.** Each step is 32 × 1024 tokens (2 micro-batches); the budget is 9156 steps.
- **Schedule.** Warmup (200 steps) → constant → decay, with the decay start given as a fraction of *total tokens processed*.
  Probes therefore consume schedule horizon as well as budget.
- **Decision points.** At each point the harness:
  1. evaluates on validation;
  2. snapshots weights (the last 3 snapshots also keep optimizer state, for rollback);
  3. builds a state report;
  4. calls the controller;
  5. applies the returned ops.
- **Token accounting.** `tokens_processed_total` counts every training token: main trajectory, branch probes, and work discarded by rollback.

### Agent design (information / tools / actions / cadence)
| Axis | Primary `claude_agent` | Variant `claude_c05` |
|---|---|---|
| Information | Validation history; smoothed train curve; grad-norm mean/max; clip rate; spike count; update/weight ratios of 5 tensors; snapshot list; current recipe; own memory (hypotheses, ops, tool results) | same |
| Tools | `branch_probe` (≤2 configs × 20–300 steps from the current state on the same upcoming data, tokens charged), `ema_eval`, `avg_eval` (free, forward only) | same |
| Actions | set_lr, start_decay (time/shape/floor), set_wd, set_clip, set_batch, set_beta2, rollback, set_final_weights (last/EMA/avg_last_k); any list = compound | same |
| Cadence | every 10% (9 decisions) | every 5% (19 decisions) |
| Model | `claude-sonnet-5-5` via `claude -p --output-format json` | same |

Sonnet was chosen over Opus for latency: training stalls while the agent thinks. Every raw CLI response, with usage and cost,
is saved in `results/agent_raw/`.

### Arms
| Arm | Type | Seeds | Start recipe |
|---|---|---|---|
| claude_agent (primary) | agent | 0,1,2 | transferred: peak LR 6e-4, wd 0.1, clip 1, decay last 10% to 0.1× |
| frozen (paired_with claude_agent) | frozen | 0,1,2 | transferred; every decision = continue |
| adamw_wsd_lr1.5e-3 | static | 0,1,2 | peak LR 1.5e-3, wd 0.1, clip 1, linear decay over last 40% to 0 |
| rule | rule | 0 | transferred; plateau → LR×0.7, spike → rollback + LR×0.5, decay at 60%, EMA finish if better |
| random | random | 0 | transferred; random action with p=0.5 at each decision |
| claude_c05 | agent (non-primary) | 0 | transferred; 5% cadence |

The static LR was not swept at 300M (time). It was chosen from the 6.5M-token sweep of attempt 1, where higher LRs were
better, and from common small-batch AdamW practice for 124M models.

### Statistics
The unit of pairing is the seed (same init and same data order). `src/build_manifest.py` computes paired per-seed
differences on the validation split, with their mean, a 95% t-interval, and a one-sample t-test; the output is
`results/analysis.json`. With n = 3 these intervals are wide. The held-out test comparison is done by the scorer.

### Compute
- GPUs: A100 80GB PCIe nodes (j005-ds, h002, j004-ds) and H200 nodes (o001), one GPU per run.
- Wall time: about 46 min per run.
- Slurm logs: `dsi-slurm-artifacts/2343418/`. The first array, `2343406`, failed at compile time because the system Python had no
  `Python.h`; it was fixed by pointing `CPATH` at the headers of a uv-installed CPython 3.12.

## 5. Results
See `results/final_runs.json` (manifest), `results/analysis.json` (validation-split paired statistics, actions, tool counts,
agent tokens and wall time), and `figures/curves_seed0.png` (training-loss and applied-LR curves, seed 0).

Agent behaviour (qualitative, from `results/decisions/`): see Section 5.1.

### 5.1 Agent behaviour
The counts below come straight from the decision logs. They are not loss values.

**Primary agent (3 seeds × 9 decisions).**
- Unlike the predecessor CIFAR-10 study (70/70 "continue"), the agent acted on every seed, and its actions were consistent across seeds.
- Its first non-default action was always `start_decay`, taken at the 20–30% decision. It moved the WSD decay start from the
  transferred 90% to about 50–55% of the budget (cosine or linear, floor 0.05). In effect it recognised that a 10B-token
  recipe's 10% cooldown is too short for a 300M run.
- At the 90% decision it finished differently per seed:
  - seed 1 ran `ema_eval` and `avg_eval`, then selected EMA final weights;
  - seed 2 issued a compound action (re-anchored the decay to the end with floor 0.01, and kept the last weights);
  - seed 0 continued.
- It never changed the peak LR, the weight decay or the batch size, never rolled back, and **never ran `branch_probe`**.
  The free forward-only tools (`ema_eval`, `avg_eval`) were each used once, at a single decision of seed 1.
  `branch_probe` therefore remains an unexplored part of the design space at this budget.
- Costs and per-decision tool use are in `results/analysis.json`.

**5%-cadence variant (19 decisions).** It behaved the same way: a single decay move (at the 45% decision), then
`ema_eval`/`avg_eval` and a final-weights choice near the end. Doubling the cadence did not add actions; it roughly doubled agent tokens and latency.

**Rule and random controllers.**
- The rule controller fired its fixed-point decay at 60% and chose EMA weights at the end.
- The random controller changed the weight decay, the LR (three times) and the decay start.

**Token accounting.** Because no branch probes were run, every run processed exactly its budget of 300,023,808 tokens.

## 6. Discussion
- **Where the agent's value comes from.** In this setup, the agent's value as an in-run controller is concentrated in one
  decision: *when* to start the cooldown. This matches practitioner experience that the WSD cooldown length is the most
  budget-sensitive knob. All three seeds independently pulled the decay much earlier.
- **The scored comparisons.** The scorer's held-out test comparisons against the frozen arm (fixing the transferred recipe)
  and against the static WSD arm are the authoritative result. The validation-split paired statistics in
  `results/analysis.json` (n = 3, 95% t-intervals) are only a preview.
- **Why the agent never probed.** Even with the CIFAR-10 fixes, the agent preferred reasoning from the loss curve over
  spending budget on look-ahead branches. The likely reason is that the prompt states the probe cost honestly (about 3% of
  budget for a useful probe) and warns that short probes are biased toward LR cuts.
- **What a better probe tool might need.** Either a cheaper proxy (a short cooldown probe that predicts the final loss) or
  pilot tables of full-horizon outcomes. Attempt 1 used such pilot tables, but at a budget too small to be meaningful.
- **Why no LR change.** The agent never altered the peak LR, even though the transferred LR (6e-4) is lower than the static
  arm's 1.5e-3. Gains over a well-chosen static recipe would probably require LR increases, which neither the agent's reasoning
  nor any probe evidence motivated.

## 7. Limitations
- **Static baseline not tuned at the full budget.** It is one plausible strong recipe. The "gain over best static" therefore
  measures beating this recipe, not a sweep optimum.
- **Few seeds for the controls.** n = 3 for agent, frozen and static, and n = 1 for rule, random and the 5% variant. Effects
  smaller than the seed-to-seed spread cannot be resolved.
- **Not run at 300M:**
  - the Llama-style transfer arm;
  - Muon and Lion statics;
  - the no-tools and stateless design variants.

  Attempt-1 versions of these exist only at 6.5M tokens (`results/archive_6M/`), which the idea says do not count.
- **Agent model.** Sonnet 5.5, chosen for latency. Opus might decide differently.
- **Session time.** The 300M-token runs (about 46 min each) pushed the session past its 60-min limit.

## 8. Conclusions and next steps
**Agent behaviour.** With memory, compound actions, an explicit transferred-recipe context and a 10% cadence, Claude does
act during 300M-token GPT-2-small pretraining. Its main, consistent intervention is to move the WSD decay much earlier than
the transferred recipe planned, followed by an end-of-run choice of final weights (EMA or last).

**Tool use.** The agent used no budgeted evidence-gathering tools. Only one of three seeds used the free EMA and average
evaluations.

**Whether the hypothesis holds.** That depends on the external held-out test scores. Concretely, it depends on two
comparisons:
- whether the agent's decay-timing correction recovers the gap to the frozen arm;
- whether it matches or beats the static WSD recipe. That recipe was not fully tuned, which limits the strength of a
  "beats the optimum" claim either way.

Next steps:
1. Sweep the static LR and decay fraction at 300M (5–7 points), and add Muon.
2. Add 2–3 more seeds per arm.
3. Rerun the information and tool ablations (no tools, stateless) at 300M.
4. Run the Llama-style 124M transfer.

## References
- Interactive Training (arXiv 2510.02297).
- WSD schedules (MiniCPM; Hägele et al. 2024).
- nanoGPT and modded-nanogpt (code/).
- FineWeb (HuggingFaceFW).
- Full list in `literature_review.md` and `resources.md`.
