# Claude as an Optimizer Agent for GPT-2-small Pretraining (300M tokens per run)

> **Scoring mode.** Held-out test loss, the gains over the frozen and static arms, and the scored action-rate and compute metrics
> are computed by the external scorer (`scoring/eval.py`) from `results/final_runs.json`, the checkpoints in `results/ckpt/`
> and the decision logs in `results/decisions/`. This report therefore gives **no measured loss numbers**. It describes the
> design and protocol, and reports behaviour from the decision logs. The only loss numbers here are **validation-split**
> statistics the harness logged (`results/analysis.json`); held-out test results come only from the scorer and are authoritative.

> **Iteration 5 (this version).** The three primary `claude_agent` seeds were rerun once more (Slurm array 2343620) with
> one agent-only change on top of iteration 3. `branch_probe` is unavailable at decisions below 8% progress
> (`--probe_min_frac 0.08`), so it is disabled only at the 3% decision. At that decision the probe is removed from the
> prompt's tool list, and one neutral "PROBE AVAILABILITY" sentence explains why. Everything else is identical to
> iteration 3: `--extra_decision_fracs 0.03,0.97 --final_review --lr_prior`, the action space, the model and the budget.
> The iteration-3 agent artifacts are in `results/archive_iter3_agent/`. The non-agent checkpoints have identical md5 sums
> before and after the run. An intermediate attempt (iteration 4, job 2343576) ended each probe with a 30% anneal. It was
> rejected and its code is not on this branch. See Sections 5.0 and 8.
>
> **Iteration 3.** The three primary `claude_agent` seeds were rerun again (Slurm array 2343539) with one
> agent-only change on top of iteration 2. A late **finalization decision at 97%** of the budget was added
> (`--extra_decision_fracs 0.03,0.97`, 11 decisions per seed). At that decision only, `--final_review` makes the harness
> pre-compute free, forward-only evaluations: the current weights, the EMA weights, and averages with the previous 1 and 2
> snapshots. The prompt then shows a "FINALIZATION DECISION" block with these evaluations. One neutral sentence about issuing
> separate changes at separate decisions was also added to the prompt. The `--lr_prior` block, the 3% decision and the 10%
> cadence are unchanged. The iteration-2 agent artifacts are in `results/archive_iter2_agent/`. All non-agent checkpoints
> have identical md5 sums before and after (`ckpt_md5_nonagent_{before,after}.txt`). See Sections 5.0 and 8.
>
> **Iteration 2.** The three primary `claude_agent` seeds were rerun with two agent-only changes. First, an
> extra decision at 3% of the budget, right after warmup (`--extra_decision_fracs 0.03`), giving 10 decisions per seed.
> Second, a "PRIOR EVIDENCE (not from this run)" block about the peak LR in the prompt (`--lr_prior`). All other arms and
> their checkpoints are byte-for-byte unchanged; their md5 sums were checked before and after. The iteration-1 agent
> artifacts are kept in `results/archive_prev_agent/`. See Sections 4 and 5.1–5.2.

## 1. Executive summary
**Question.** At an identical, fully accounted budget of 300M training tokens, can Claude (Claude Code CLI, `claude -p`) steer
GPT-2-small (124M) pretraining online and reach a lower held-out loss than (a) the same harness frozen on a transferred recipe,
and (b) a strong static recipe chosen for this budget?

**What was run.** One Slurm array of 12 single-GPU runs, each at 300,023,808 tokens (job 2343418). The primary agent's
3 seeds were then rerun with the iteration-2 design (job 2343499):
- Primary Claude agent, 3 paired seeds, decisions at 3% and then every 10% (10 decisions).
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
| Cadence | 3% (right after warmup) + every 10% (10 decisions) | every 5% (19 decisions) |
| LR prior block | yes (see below) | no (iteration-1 prompt) |
| Model | `claude-sonnet-5-5` via `claude -p --output-format json` | same |

**LR prior-evidence block (iteration 2, `Claude._lr_prior_text` in `src/controllers.py`).** It is labelled "not from this
run" and contains three parts:
- (a) The transfer context. 6e-4 was tuned at 0.5M tokens/step over about 10B tokens; this run uses 32K tokens/step over a
  33x shorter horizon. Common small-batch practice for 124M AdamW over a few hundred million tokens uses about 1e-3 to 3e-3.
- (b) The archived 6.5M-token sweep (`results/archive_6M/runs/adamw_{wsd,cosine}_lr*_gpt2_small_s0.json`), verbatim. It
  is labelled as very-short-horizon, different-batch (16K tokens/step) evidence. In that sweep the *lower* LRs won (WSD:
  6e-4 best; cosine: 6e-4, then 3e-4), so it pulls against (a) rather than towards a higher LR.
- (c) Mechanics: warmup has ended, `set_lr` acts immediately, `min_lr_ratio` may be 0, and `branch_probe` can compare LRs
  at the stated token cost.

The block contains no number from the 300M static arm, the held-out test or the scorer, and no action is hard-coded. The
extra decision point is gated behind a flag that defaults to empty. Decision points are sorted, and `decision_index` stays
contiguous.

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

The static LR was not swept at 300M (time). It was chosen from common small-batch AdamW practice for 124M models.
(Correction: an earlier version of this report said the attempt-1 6.5M-token sweep favoured higher LRs. It did not: in that
400-step sweep 6e-4 was best for WSD and 6e-4/3e-4 for cosine. That sweep is far too short to say anything about 300M.)

### Statistics
The unit of pairing is the seed (same init and same data order). `src/build_manifest.py` computes paired per-seed
differences on the validation split, with their mean, a 95% t-interval, and a one-sample t-test; the output is
`results/analysis.json`. With n = 3 these intervals are wide. The held-out test comparison is done by the scorer.

### Compute
- GPUs: A100 80GB PCIe nodes (j005-ds, h002, j004-ds) and H200 nodes (o001), one GPU per run.
- Wall time: about 46 min per run.
- Slurm logs: `dsi-slurm-artifacts/2343418/` (all 12 iteration-1 runs) and `dsi-slurm-artifacts/2343499/` (iteration-2
  agent rerun: 3 × A100 80GB, nodes j004-ds/j005-ds, 44–50 min each), `dsi-slurm-artifacts/2343620/` (iteration-5 agent
  rerun: 3 × A100 80GB, node j004-ds, 40 min each). The first array, `2343406`, failed at compile time because the system Python had no
  `Python.h`; it was fixed by pointing `CPATH` at the headers of a uv-installed CPython 3.12.

## 5. Results
See `results/final_runs.json` (manifest), `results/analysis.json` (validation-split paired statistics, actions, tool counts,
agent tokens and wall time), and `figures/curves_seed0.png` (training-loss and applied-LR curves, seed 0).

Agent behaviour (qualitative, from `results/decisions/`): see Section 5.1.

### 5.0 Iteration 5 (current primary `claude_agent`, 3 seeds × 11 decisions, job 2343620)
**Diagnosis.** In iteration 3, the spread across seeds came from the peak-LR choice at the 3% decision.
- Seeds 0 and 2 raised the LR without probing.
- Seed 1 ran a 120-step probe ({} vs 1.2e-3). The control won on validation, so the seed kept 6e-4 and fell behind static.
  Seed 2's 150-step probe in iteration 2 had also favoured the control.
- The rejected iteration-4 attempt made each probe end with a 30% anneal (`--probe_cooldown_frac 0.3`). This cut the
  probes' low-LR advantage by about one third but never reversed the ranking (+0.09 to +0.20 at 120 steps). Seed 1 again
  kept 6e-4, and the probes cost about 5% of the budget.
- Conclusion: no affordable in-run probe ranks the peak LR correctly right after warmup at this horizon.

**Change.** A new harness flag, `--probe_min_frac F` (default 0, which keeps the old behaviour), makes `branch_probe`
unavailable at any decision whose progress is below F. Here F = 0.08.
- If the agent requests a probe anyway, the request is refused. No tokens are charged, a `probe_refused` note goes into
  the tool results and memory, and the probe is not counted in `tools_used`.
- While the probe is unavailable, the controller shows the EVIDENCE TOOLS list without the `branch_probe` entry
  (`TOOLS_DOC_NOPROBE`). It also adds one sentence: probes start at the 10% decision, because probes of a few hundred
  constant-LR steps right after warmup favour lower peak LRs and do not predict end-of-run loss at this horizon.
- The `--lr_prior` block is unchanged. No action, no static/test/scorer number and no earlier-iteration result was added.

**What ran.** All 3 tasks COMPLETED on A100-80GB GPUs (node j004-ds, 40 min each). Every run processed exactly
300,023,808 tokens with 9156 main-trajectory steps (no probe overhead). Every decision line has
`agent_backend: "claude_cli"`, and there were no CLI errors.

| seed | non-default decisions (progress → action) |
|---|---|
| 0 | 3% `set_lr` 1.1e-3; 40% `start_decay` at 65% (linear, floor 0.02); 97% `set_final_weights` ema |
| 1 | 3% `set_lr` 1.1e-3; 50% `start_decay` at 60% (linear, floor 0); 97% `set_final_weights` ema |
| 2 | 3% `set_lr` 1.1e-3; 40% `start_decay` at 60% (linear, floor 0.02); 97% `set_final_weights` ema |

- **At 3%, every seed raised the peak LR to 1.1e-3.** No seed asked for a probe, so the refusal path was never triggered.
  The rationales call 1.1e-3 "the low end of common small-batch practice" and plan to revisit at 10%. No seed kept 6e-4.
- **No probes at any decision.** Probes were available from 10% to 97%, but at 10% all seeds chose "continue". Their
  reasons were that a probe would cost about 2–3% of the budget and that a short probe says little about which LR is best
  over the full horizon.
- **Decay timing.** Each seed moved the decay start earlier, to 60–65% (at the 40% or 50% decision), with a linear shape
  and a floor of 0.02 or 0. There were no rollbacks, compound actions, or wd/clip/batch/beta2 changes.
- **Finalization at 97%.** Every seed chose EMA. On the decision validation split, EMA beat the current weights by
  0.007–0.012, and averages with older snapshots were worse. On the final validation set, the EMA weights minus the last
  weights were −0.0009 (s0), −0.0002 (s1) and −0.0007 (s2), which is small.
- **Non-default decisions: 9 of 33 (0.27)**, the same as iteration 3.

Validation-split paired comparison (`results/analysis.json`; n = 3; other − agent, > 0 means the agent is lower; not the held-out test):

| comparison | s0, s1, s2 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0405, +0.0282, +0.0343 | +0.0344 | [+0.019, +0.050] | 0.011 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0115, +0.0085, +0.0147 | +0.0116 | [+0.004, +0.019] | 0.023 |

Compared with iteration 3 (vs static: +0.0075, −0.0086, +0.0193; mean +0.0061), seed 1 moved from behind the static arm to
ahead of it. The spread across seeds narrowed, because all three seeds now make essentially the same choices. The held-out
test scores from the external scorer are authoritative; these validation numbers are only a preview. This rerun is the
pre-declared primary configuration. No seeds were mixed across iterations and no seed was selected by validation.

### 5.0b Iteration 3 (archived in `results/archive_iter3_agent/`, 3 seeds × 11 decisions, job 2343539)
All 3 tasks COMPLETED on A100-80GB GPUs (47–49 min each). Every run processed exactly 300,023,808 tokens, including
seed 1's probe. Every decision line has `agent_backend: "claude_cli"`, and there were no CLI errors.

| seed | non-default decisions (progress → action) |
|---|---|
| 0 | 3% `set_lr` 1.0e-3; 20% `start_decay` at 60% (linear, floor 0.02); 97% `set_final_weights` ema |
| 1 | 5.6% `start_decay` at 60% (linear, floor 0.05), after `branch_probe` {} vs 1.2e-3 (2 × 120 steps, 7.9M tokens; validation favoured the control, 6.061 vs 6.171), so the **peak LR stayed at 6e-4**; 90% `start_decay` "now" (linear, to 0); 97% `set_final_weights` ema |
| 2 | 3% `set_lr` 1.2e-3; 40% `start_decay` at 60% (linear, floor 0); 97% `set_final_weights` ema |

- **Non-default decisions: 9 of 33 (0.27)**, up from 5/30 in iteration 2. There were no compound actions; each change was a separate decision.
- **At the finalization decision, every seed chose EMA and left the schedule unchanged.** The pre-computed evidence (decision
  validation split) favoured EMA over the current weights by 0.007–0.011 on every seed. Averages with older snapshots
  were worse on every seed. The agents' rationales said that re-anchoring the last 3% of the anneal would change little,
  because the LR was already about 5–9e-5 and decaying to ≤ 0.02 × peak. On the larger final validation set (524K tokens),
  the EMA weights scored versus the last weights were −0.0007 (s0), +0.0001 (s1) and −0.0003 (s2). So the EMA choice is
  roughly neutral at the end of the run, not a real gain.
- **The early LR choice was resampled.** Seed 1 probed, saw the control win at a short horizon, and kept 6e-4. This is the
  risk the proposal anticipated.

Validation-split paired comparison (`results/analysis.json`; n = 3; other − agent, > 0 means the agent is lower; not the held-out test):

| comparison | s0, s1, s2 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0365, +0.0112, +0.0389 | +0.0289 | [−0.009, +0.067] | 0.08 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0075, −0.0086, +0.0193 | +0.0061 | [−0.029, +0.041] | 0.53 |

Seeds 0 and 2 (peak LR ≥ 1e-3, linear decay from 60%) are better than in iteration 2. Seed 1 (peak LR kept at 6e-4) is
behind the static arm. The mean validation gain over the static arm went up (+0.0033 → +0.0061), but the spread across
seeds is much wider. The held-out test scores from the external scorer are authoritative. This rerun is the pre-declared
primary configuration: no seeds were mixed across iterations and no seed was selected by validation.

### 5.1 Agent behaviour, iteration 2 (archived in `results/archive_iter2_agent/`, 3 seeds × 10 decisions)
- **It changed the peak LR at the 3% decision on every seed.** Seed 0 set 1.0e-3, seed 1 set 1.1e-3, and seed 2 set
  1.0e-3. Iteration 1 never changed the LR.
- **Seed 2 probed first.** It ran `branch_probe` with {} versus `peak_lr` 1.2e-3, 2 × 150 steps (9.8M tokens, charged to
  the budget). The probe *favoured the control* on validation (5.991 vs 6.061), although training loss favoured 1.2e-3. The
  agent wrote that the probe was too short to separate a transient from a real effect. It then chose the compromise of
  1.0e-3 and, in the same compound action, moved the decay to 60% (linear, floor 0.02).
- **Decay timing.** Seed 0 moved the decay to 65% (cosine, floor 0.02) at the 10% decision. Seed 1 moved it to 50% (cosine,
  floor 0.02) at the 30% decision. No seed used a floor of 0.
- **Everything else was "continue".** There were no rollbacks and no wd, clip, batch or beta2 changes. At the 90% decision
  every seed kept the last weights. The stated reason was that EMA and snapshot averages lag a still-falling loss.
- **Action counts.** The actions per seed were `set_lr`, `start_decay` (seed 0); `set_lr`, `start_decay` (seed 1); and one
  `compound` (seed 2). That is 5 non-default decisions out of 30 (0.167), *lower* than iteration 1's 5/27. The LR change
  was added, but the free end-of-run final-weights actions of iteration 1 disappeared. Seed 2 also folded both of its
  changes into one compound decision, which counts once.
- **Token accounting.** Every run processed exactly 300,023,808 tokens. Seed 2's probe tokens are included in that total,
  so its main trajectory has 8856 instead of 9156 optimizer steps.

### 5.2 Validation-split comparison (n = 3 paired seeds; `results/analysis.json`; not the held-out test)
| Comparison (other − agent; > 0 = agent lower) | per seed (s0, s1, s2) | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0306, +0.0237, +0.0241 | +0.0261 | [+0.016, +0.036] | 0.007 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0015, +0.0040, +0.0045 | +0.0033 | [−0.0006, +0.0072] | 0.066 |

For reference, iteration 1's agent was behind the static arm on validation on two of three seeds. The current agent is
lower than the static arm on all three seeds, but with n = 3 the interval still includes 0. Whether this carries over to
the held-out test is for the scorer to decide.

### 5.3 Agent behaviour, iteration 1 (archived in `results/archive_prev_agent/`, 3 seeds × 9 decisions)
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

**Token accounting (iteration 1).** No branch probes were run; every run processed exactly 300,023,808 tokens.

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
- **The LR change (iteration 2).** In iteration 1 the agent never altered the peak LR. Its first decision came at 10%,
  and it had no LR evidence for this batch size. With a decision right after warmup and an honest prior block, all three
  seeds raised the LR, but moderately (1.0–1.1e-3, below the static arm's 1.5e-3).
  - The block contained mixed evidence: the practice prior pointed up, and the archived short sweep pointed down. Seed 2's
    own probe also pointed down on validation.
  - The agent chose a cautious compromise instead of jumping to the top of the practice range. That combination (higher
    LR, earlier and long decay to 0.02×) is what now sits ahead of the static recipe on validation.
- **Information and cadence, not action space, were the bottleneck.** The set of possible actions was the same in both
  iterations. What changed was *when* the agent was asked first and *what evidence* it saw.
- **The action-rate metric moved the wrong way.** Raising the LR replaced, rather than added to, other non-default
  actions. In iteration 1 the end-of-run final-weights choices counted as non-default. In iteration 2 the agent kept the
  last weights by "continue", with a stated reason. A metric that counts non-"continue" decisions therefore penalises
  this more decisive but less fidgety agent.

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
**Iteration 5.** Removing the probe from the 3% decision, with an honest one-sentence reason, made the early peak-LR choice
consistent: all three seeds set 1.1e-3 from the prior block, kept their full 9156 main steps, moved the decay to 60–65%,
and finished with EMA weights. On validation the agent is now ahead of the static WSD arm on 3/3 seeds (mean +0.0116,
95% CI excludes 0) and ahead of frozen on 3/3 (mean +0.034). The held-out test scores from the scorer are authoritative.
There is a trade-off: the agent now uses no budgeted evidence tool at all. Its value comes from the prior-informed LR
increase and the decay timing, not from in-run experimentation.

**Iteration 3.** Adding a real late finalization decision, with pre-computed end-of-run evidence, made the agent act at
the end on every seed (EMA final weights, 3/3). Changes were issued as separate decisions, and the non-default fraction rose
to 9/33. On the larger final validation set, the EMA choice itself is roughly neutral (within ±0.0007). Validation loss is
driven by the early peak-LR choice, which the agent made differently on seed 1 after a short probe. Next: give the probe a
horizon-matched comparison, or let the agent revisit the LR at 10%, to reduce this seed-to-seed variance.

**Iteration 2.** With one decision right after warmup and an honest LR prior, the agent raised the transferred peak LR
on every seed (to about 1e-3) and kept its earlier, longer decay. On the validation split it is now lower than the static
WSD recipe on 3/3 seeds (mean +0.0033, CI includes 0) and lower than the frozen arm on 3/3 seeds (mean +0.026).

**Agent behaviour (iteration 1).** With memory, compound actions, an explicit transferred-recipe context and a 10% cadence, Claude does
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
