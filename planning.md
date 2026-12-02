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

## Design (attempt 2, as executed: 300M tokens per run)
Attempt 1 (6.5M tokens per run, loss about 6.3) was archived in `results/archive_6M/` because the idea now requires ≥300M tokens per run.
- Data: FineWeb-10B GPT-2 tokens (uint16 shards). Train = random 1024-token windows from train shards 1-10, order fixed by seed.
  Decisions use `splits/agent_val_000000.bin` only; `splits/heldout_test_000000.bin` is reserved for the external scorer.
- Model: GPT-2 small 124M (12L/12H/768, vocab padded to 50304, tied embeddings), SDPA, bf16 autocast, torch.compile on the main trajectory.
- Budget: 9156 steps x 32 seqs x 1024 = 300,023,808 tokens per run for every arm. Probe and rolled-back tokens count against it.
- Transferred start (agent, frozen, rule, random): the nanoGPT 10B-token recipe (AdamW peak LR 6e-4, wd 0.1, clip 1, decay in the
  last 10% to 0.1x). It comes from a 33x longer run at a 16x larger batch. Warmup is 200 steps.
- Static baseline: AdamW-WSD, peak LR 1.5e-3, linear decay over the last 40% to 0, 3 seeds. There was **no time for a full-budget LR sweep**
  (one 300M run takes about 46 min and the session limit is 60 min). The LR was chosen from attempt 1's sweep plus
  small-batch AdamW practice, so this arm is a strong but not fully tuned static recipe. Documented as a limitation.
- Agent: Claude via `claude -p --output-format json --model claude-sonnet-5-5`, chosen over Opus for latency because every second
  of decision time stalls the GPU. Cadence: every 10% (9 decisions). Variant `claude_c05`: every 5% (19 decisions), 1 seed.
  The agent sees validation history, a smoothed train curve, grad-norm and clip rate, a spike count, update/weight ratios,
  snapshots, and memory of its own past hypotheses and tool results.
  Tools: branch_probe (2 configs x 20-300 steps, so up to about 10M tokens per config, all counted), ema_eval, avg_eval.
  Actions: set_lr, start_decay (time, shape, floor), set_wd, set_clip, set_batch, set_beta2, rollback, set_final_weights, and compounds of these.
  The 6.5M-token pilot table from attempt 1 was dropped because it is unrepresentative at 300M.
- Controls: frozen (3 seeds, paired with claude_agent), rule (1 seed), random (1 seed). 12 one-GPU tasks in one Slurm array.
- Not done (time): Muon/Lion statics, a full-budget static sweep, Llama transfer at 300M, notools/stateless variants at 300M
  (those exist only at 6.5M in the archive).

## Statistics
Paired per-seed differences (seed = same init + data order) on validation loss; mean, 95% t-CI over 3 seeds,
paired t-test. Held-out test loss is computed by the external scorer from the saved checkpoints.

## Success criteria
Agent beats frozen with CI excluding 0 (fixing the transferred recipe); stretch: agent <= best static.
Non-trivial action rate and non-zero tool usage.

## Ambiguities in scoring/interface.md
- "primary": exactly one agent arm per arch is primary (`claude_agent`).
- The static arm is `adamw_wsd_lr1.5e-3` (arm_type static). It is the only static arm, so it is the 'best static' by construction.
- `tokens_processed_total` counts every training token, including branch probes and rolled-back work.

## Iteration 2 design note (agent-only rerun, Slurm array 2343499)
Diagnosis from iteration 1 decision logs: the agent fixed the decay timing (90% -> ~50-55%) but never touched the transferred
peak LR (6e-4); its first decision came only at 10% and the prompt carried no LR evidence for this batch size.
Change (agent arm only; frozen/static/rule/random/claude_c05 runs and checkpoints untouched):
1. `--extra_decision_fracs 0.03` (harness): one extra decision right after warmup (~step 275). Points are sorted and
   de-duplicated, decision_index stays contiguous -> 10 decisions/seed. Default is empty, so other arms are byte-identical.
2. `--lr_prior` (controller): a "PRIOR EVIDENCE (not from this run)" block: (a) the 6e-4 transfer context and common
   small-batch practice (~1e-3..3e-3); (b) the archived 6.5M-token sweep (`results/archive_6M/runs/adamw_{wsd,cosine}_lr*_s0.json`)
   verbatim, with the caveat that it is very-short-horizon, different-batch (16K tok/step) evidence -- note that in that sweep
   the LOWER LRs (3e-4/6e-4) won, so it does not simply push the agent up; (c) mechanics (set_lr immediate, warmup over,
   min_lr_ratio may be 0, branch_probe can compare LRs at stated cost). No numbers from the 300M static arm or the held-out test.
   No action is hard-coded.
3. Rerun only claude_agent seeds 0-2 at the same 300,023,808-token budget; previous agent artifacts are archived in
   `results/archive_prev_agent/` for the before/after comparison.

## Iteration 3 design note (agent-only rerun, Slurm array 2343539)
Diagnosis from iteration 2 logs: every seed acted only early (3% LR change, 10-30% decay move; seed 2 merged both into one
compound) and then said "continue" at every later decision, including 90%, where the free final-weights choice of iteration 1
was no longer used (5/30 = 0.167 non-default). All seeds kept the decay floor at 0.02.
Change (primary agent arm only; all other runs and checkpoints untouched, md5-checked):
1. `--extra_decision_fracs 0.03,0.97`: an extra late decision at 97% of the budget (11 decisions/seed, contiguous indices).
2. `--final_review` (harness, default off): at the LAST decision, before the agent is called, the harness runs free,
   forward-only evals on the decision val split: current weights, EMA weights, and current weights averaged with the previous
   k = 1, 2 decision snapshots (`eval_avg_prev`). It excludes the snapshot just taken at 97% because it equals the current weights;
   this mirrors what `avg_last_k` scores at the end. It also reports the remaining tokens/steps, the current LR and the planned end LR. These are
   attached to the state (`final_review`), logged in the decision line, and counted in `tools_used` (`ema_eval`, `avg_eval`)
   only when actually computed. No training tokens are used.
3. Prompt (controller): a "FINALIZATION DECISION" block shown only at that decision. It lists the evals side by side,
   explains that `set_final_weights` selects the scored weights, that `start_decay` "now" re-anchors the last ~3% of the anneal
   to `min_lr_ratio` x current LR (0 allowed), and that "continue" is valid. One neutral sentence was added to the general
   prompt: separate, independently motivated changes may be issued at separate decisions for attribution; compounds remain allowed.
   The `--lr_prior` block, the 3% decision and the 10% cadence are unchanged. No action is hard-coded.
4. Iteration-2 agent artifacts are archived in `results/archive_iter2_agent/`.

## Iteration 5 design note (agent-only rerun, Slurm array 2343620)
Diagnosis. In iteration 3, the spread across seeds came from the peak-LR choice at the 3% decision. Seeds 0 and 2 raised the
LR without probing and beat the static arm. Seed 1 ran a 120-step `branch_probe` ({} vs 1.2e-3), the control won, it kept
6e-4, and it fell behind static. In iteration 2, seed 2's 150-step probe also favoured the control. A rejected attempt
(job 2343576) made each probe end with a 30% anneal (`--probe_cooldown_frac 0.3`). That cut the low-LR advantage in the
probes by about one third but never flipped the ranking, and probe overhead grew to about 5% of the budget. Conclusion: no
affordable in-run probe ranks the peak LR correctly right after warmup at this horizon.
Change (primary agent arm only; all other runs and checkpoints untouched, md5-checked):
1. `--probe_min_frac F` (harness, default 0 = old behaviour). When F > 0, `branch_probe` is unavailable at any decision whose
   progress is below F. A request is refused: no tokens are charged, a `probe_refused` note goes into tool-result memory,
   and the probe is not counted in `tools_used`. F = 0.08, so the probe is disabled only at the 3% decision.
2. Prompt (controller, only while the probe is unavailable): the `branch_probe` entry is removed from the EVIDENCE TOOLS list,
   and one "PROBE AVAILABILITY" sentence explains that probes start at the 10% decision, because short constant-LR probes
   right after warmup favour lower peak LRs and do not predict end-of-run loss. The `--lr_prior` block is unchanged, and no
   action, static/test/scorer number or earlier-iteration result is added.
3. Everything else is unchanged: `--extra_decision_fracs 0.03,0.97 --final_review --lr_prior`, the action space, the model,
   the budget, and probes from 10% to 97%. The `--probe_cooldown_frac` code is not on this branch. Iteration-3 agent artifacts
   are archived in `results/archive_iter3_agent/`. Pre-declared primary: seeds 0-2 of this run, with no seed mixing or selection.
Outcome (job 2343620, all COMPLETED): every seed set peak LR 1.1e-3 at 3% (no probe requested, so the refusal path was
never triggered), chose "continue" at 10% without probing, moved the decay to 60-65% at the 40%/50% decision, and chose
EMA at 97%. Non-default 9/33. Validation vs static: +0.0115/+0.0085/+0.0147 (mean +0.0116). Validation vs frozen: mean
+0.034. The scorer's held-out test numbers are authoritative.

## Iteration 6 design note (agent-only rerun, Slurm array 2343684)
Diagnosis. `update_to_weight_ratio_since_last_decision` in the agent's state report was always 0.0 in every earlier
iteration: the decision loop calls `tr.snapshot(di)` before `tr.report(...)`, and `report()` compared the current weights
with `self.snapshots[-1]`, i.e. the snapshot just taken. Seed 2 of iteration 5 flagged the zeros as a "logging artefact".
Change (primary agent arm only; all other runs and checkpoints untouched, md5-checked):
1. `--uw_fix` (harness, default off = legacy all-zero field, byte-identical behaviour). When on, the harness stores the 5
   reported tensors of the main-trajectory weights at step 0 and again after each decision's ops are applied (so a
   rollback is reflected; without rollbacks this equals the previous decision's snapshot). The report then gives, per tensor,
   `total_rel_change` = ||W_now - W_prev|| / ||W_now||, `total_over_sqrt_steps`, `total_over_steps`, plus
   `segment_main_steps`, `segment_mean_lr` and `reference` (initial weights at the first decision). 3 significant figures.
2. Prompt (controller, only with the flag): one neutral FIELD NOTE describing the field, saying it may be compared across
   tensors/decisions as an effective-step-size gauge, and that per-step update/weight ratios ~1e-3 are commonly cited for
   AdamW pretraining as a heuristic, not a target. No other prompt, action, tool, budget, model or schedule change.
3. Iteration-5 agent artifacts archived in `results/archive_iter5_agent/` (runs, decisions, agent_raw, ckpt, analysis files,
   md5 lists). Pre-declared primary: seeds 0-2 of this run, no seed mixing or selection.
Pre-declared acceptance rule: keep the iteration-6 agent only if the validation paired mean vs static is >= +0.0116
(the iteration-5 value); otherwise restore the iteration-5 artifacts from the archive and record the negative result.
Outcome (job 2343684, all COMPLETED, 300,023,808 tokens each): every seed set peak LR 1.2e-3 at 3% and chose "continue"
at 10%, 20% and 30% without changing the LR. The rationales cite per-step update/weight ratios ~1e-3 (10%), ~6e-4-9e-4 (20%)
and ~4e-4-7e-4 (30-50%) as "no sign the LR is too high". Decay moved to 60-65% at 40%, EMA at 97%; non-default 9/33. Validation
vs static: +0.0109/+0.0124/+0.0186 (mean +0.0140 >= +0.0116), so the rule says ACCEPT; vs frozen mean +0.0368. Non-agent
checkpoint md5s are identical. The exact report values were not logged in this run; a flag-gated `uw_report` field in the
decision log now records them.

## Iteration 8 design note (replay iteration 6, live end-of-budget finalization only; jobs 2344251 + 2344252)
- Motivation: attempt 7b showed the end-of-budget finalization picks a better EMA (beta 0.99, about 0.001-0.002 nats within
  run), but a full live rerun resamples the trajectory (run-to-run noise ~0.01) and hides it. So this time the trajectory is
  held fixed and only the finalization changes.
- Code: the attempt-7b finalization code (commit 01290898: `--final_at_end`, `--ema_extra_betas`, `beta` in
  `set_final_weights`/`final_state`, avg exclusion of the end snapshot, post-loop guard, smoke script) is ported verbatim.
- New `--replay_decisions results/archive_iter6_agent` (Claude controller):
  - Decisions 0-9 (3%, 10%, ..., 90%) re-issue the parsed iteration-6 response logged for the same decision index
    (ops, hypothesis, rationale; no tools were used). No CLI call is made. The memory entry is the one the live agent
    would have appended.
  - `load_replay` cross-checks the decision log against agent_raw: same count, ops and hypothesis, a tool-free
    claude_cli entry, and the job id from job.json.
  - The harness checks `tokens_seen` exactly against the log.
  - Any mismatch raises; there is no fallback to a live call.
  - Each replayed line keeps the original agent_backend / model / agent_tokens / wall_clock_s / rationale and adds
    `replayed`, `replay_source`, `replay_job` and `replay_fidelity` (val vs logged).
- Decision 10 is a live `claude -p` (claude-sonnet-5-5) call at p = 1.0 (300,023,808 tokens). Iteration 6's 97%
  decision is dropped. Only `set_final_weights` takes effect there.
- Hardware matched to iteration 6: s0 `--nodelist=j005-ds` (A100 80GB PCIe), s1/s2 `--nodelist=o001` (H200). Same
  compile/TF32/dtype settings. `run_agent_rerun.sbatch` reads `RUNS_FILE` (default = the iteration-6 run list).
- Pre-declared rule (`src/replay_report.py`): keep the run only if val gain vs static > +0.0140, at least 2/3 seeds
  have a lower vb_final val than iteration 6, and non-default >= 9/33. Otherwise restore iteration 6 from
  `results/archive_iter6_agent/` and verify md5.
- Result: all three tasks COMPLETED on the iteration-6 nodes, with decisions 0-9 replayed on every seed. The live end
  decision chose EMA beta 0.99 on all three seeds (-0.0014 vs EMA 0.98 within each run). Val vs static was +0.0166
  (> +0.0140), 2/3 seeds beat iteration 6, and non-default was 9/33, so the run was KEPT. Fidelity: the trajectory is not
  bit-reproducible (90% drift 0.0054 / 0.0022 / 0.0031), so most of the change against iteration 6 is noise
  (REPORT 5.000).

## Iteration 10 design note (fully live Claude Opus 5.5 primary arm, n = 6 paired seeds; preflight 2344425, array 2344426)
- Why: two user methodology rules. T18: the primary arm must call Claude live at every decision (no replay, no choosing
  among sampled trajectories). T19: every Claude agent arm must use `claude-opus-5-5`. The iteration-8 primary was Sonnet
  with decisions 0-9 replayed, so it violates both. This iteration is about validity, not a higher number.
- Code: only the `--model` default in `src/harness.py` (now `claude-opus-5-5`). Every agent line also passes `--model
  claude-opus-5-5` explicitly. Prompt, flags, action space, budget and start recipe are unchanged. `--replay_decisions`
  stays in the code but is not used by any reported arm.
- Run list `scripts/runs_opus_live.txt` (7 tasks): `claude_agent` s0-5 with the attempt-1 live flags (`--cadence 0.1
  --extra_decision_fracs 0.03,1.0 --final_review --final_at_end --ema_extra_betas 0.99,0.995 --lr_prior --probe_min_frac
  0.08 --uw_fix`, 11 live decisions), plus `claude_c05` s0 with its original flags. Sbatch: `scripts/run_opus_live.sbatch`
  (time 1h45, A40/L40S excluded, no pinning).
- Preflight: a one-token `claude -p --model claude-opus-5-5` call inside a Slurm job (`scripts/check_opus.sbatch`) succeeded
  on j005-ds (`canonicalModel: claude-opus-5-5`).
- Reuse, no retraining: frozen and static s3-5 come from attempt 1 (commit 46349cd, array 2344317). Their on-disk
  checkpoint md5s equal `results/md5/seeds345_new.md5`, the mtimes predate the commit, and the run JSONs have 300,023,808
  tokens. Frozen/static/rule/random s0-2 are unchanged.
- Archives: `results/archive_iter8_replay_sonnet/` (iter-8 replay ckpts/logs + Sonnet c05 s0) and
  `results/archive_seeds345_sonnet_live/` (attempt-1 live Sonnet s3-5). md5 lists: `results/md5/opus_live_{before,after}.md5`.
- Pre-declared rule: all 6 Opus seeds enter the manifest as `primary: true` whatever their loss. There are no reruns on
  loss and no seed dropping on loss. An infrastructure failure may be resubmitted once and is logged. Opus and Sonnet
  seeds are not compared to decide what to keep.

## Iteration 11 design note (provenance repair; preflight 2344455, failed array 2344459, array 2344465)
- Why: the agent s0-2 checkpoints on disk were the iteration-8 Sonnet-replay weights (md5 = archive_iter8_replay_sonnet), and
  the decision logs next to them were Opus iteration-10 logs (T18/T19/T24). The claude_c05 s0 checkpoint had the same defect
  (md5 187069ab = Sonnet archive). This is a validity repair, not a tuning step.
- Change: none to the agent, prompt, flags, budget or start recipe. Re-ran claude_agent s0-2 + claude_c05 s0 LIVE with
  claude-opus-5-5 (scripts/runs_opus_s012.txt = lines 1-3, 7 of runs_opus_live.txt). Small code additions:
  src/opus_live_report.py asserts that no scored Claude ckpt md5 equals any archived Sonnet ckpt md5; src/build_manifest.py
  adds the producing job id to the notes of each agent run.
- Pre-declared: the new seeds are primary whatever their loss; one infrastructure resubmit was allowed. It was used once:
  array 2344459 died on j004-ds with "user env retrieval failed" before training, and was resubmitted as 2344465 with
  j004-ds excluded.
- Outcome (validation, n = 6 all live Opus): +0.0074 [0.002, 0.013] vs static (5/6 seeds; s2 chose 1.5e-3 and lost by
  0.0016), +0.0336 [0.024, 0.043] vs frozen, 18/66 non-default. All md5/provenance checks pass.

## Iteration 12 design note (full-budget static LR sweep; array 2344517)
- Why: `scoring/interface.md` defines the static arm as "a static recipe tuned at the full budget", but up to iteration 11
  only one untuned static recipe (`adamw_wsd_lr1.5e-3`) existed. This iteration makes the static arm a 3-point full-budget
  peak-LR sweep. It is a baseline-validity change, not an agent change.
- Change: 2 new static arms, `adamw_wsd_lr1.0e-3` (peak_lr 0.001) and `adamw_wsd_lr2.0e-3` (peak_lr 0.002), seeds 0-5,
  otherwise byte-identical to the existing static lines (wd 0.1, clip 1.0, warmup 200, WSD linear decay from 60% to 0, same
  batch, 9156 steps = 300,023,808 tokens, same per-seed data order). Run list `scripts/runs_static_sweep.txt` (12 lines),
  sbatch `scripts/run_static_sweep.sbatch` (copy of run_seeds345.sbatch without the claude-CLI check; A40/L40S and j004-ds
  excluded; 1h45).
- Unchanged: agent, frozen, rule, random and claude_c05 arms (checkpoints, decision logs, run JSONs); no Claude calls.
- Pre-declared: every new run enters the manifest whatever its loss; no reruns on loss and no dropped seeds; one
  infrastructure resubmit allowed (logged). `results/analysis.json` names the best static arm on validation
  (`static_sweep.best_static_on_val`); the scorer picks the best static arm on held-out test, and that is authoritative.
- Integrity: md5 of all 21 pre-existing checkpoints before/after (`results/md5/static_sweep_{before,after}.md5`); Claude
  checkpoints re-checked against `opus_s012_new.md5` (s0-2, c05) and `opus_live_after.md5` (s3-5).
- Outcome (validation; array 2344517, 12/12 COMPLETED first try, md5 checks pass): static mean val 1.0e-3 = 3.8703,
  1.5e-3 = 3.8838, 2.0e-3 = 3.8580 (best on val; best on 5/6 seeds). Agent vs best static (2.0e-3): -0.0183
  [-0.039, +0.003] (agent worse on 5/6); vs 1.0e-3: -0.0060; vs 1.5e-3: +0.0074; vs frozen: +0.0336 (unchanged).
  The LR response is non-monotone (1.5e-3 worst on every seed), and the best LR is the edge of the sweep. The earlier "gain
  over best static" was a gain over the worst swept LR. Reported as observed; no rerun or re-tuning.
- Remaining limitations: decay fraction/floor not swept; LR not bracketed above 2e-3; Muon/Lion not run.

## Iteration 17 plan + outcome (harvest of in-flight step-0 array 2346163)
- Plan: no new design. Finish and harvest the live step-0 array 2346163 that attempt 4 launched (`--step0_decision
  --lr_prior_v3 --lr_ramp_steps 300`, live claude-opus-5-5, s0–5), with run list `scripts/runs_opus_step0.txt` unchanged.
  Code was ported from 28852b7 with `git show` (byte-identical). All 6 seeds are primary whatever their loss; preempted
  partials are never used.
- Deadline branch (pre-declared): if not all 6 seeds finished by 17:30 UTC, cancel, archive completed seeds to
  `results/archive_iter17_partial/` and restore the full parent state (`scripts/iter17_deadline_restore.sh`). **Not needed:
  6/6 completed by 15:03 UTC.**
- Slurm: the protected QOS allows 1 job per user (MaxJobsPU = MaxSubmitPU = 1), so the QOS change was refused for tasks 1–3.
  The protected slot was chained s0 → s1 → s2 → s3 (`scripts/iter17_babysit.sh`, `scripts/iter17_wait.sh`), with o001
  allowed for the protected task (monsoon preempts `general` only). No infrastructure resubmit was used.
- Logs: s5 restored from 28852b7; s4 rebuilt by `src/repair_iter17_logs.py` (28852b7 decisions 0–6 plus live 7–10, asserted
  contiguous and live).
- Outcome (val only; the test comes from the scorer):
  - 6/6 seeds: step-0 2e-3, then 10% `start_decay` 0.6/linear/0, then EMA 0.99. The realised schedule is identical to static
    2e-3 at every step (job 2347820).
  - Agent 3.8595 vs static 2e-3 3.8580: −0.0014 [−0.022, +0.019], 3/6 better. vs frozen +0.0505. 18/66 non-default.
    opus_live_report 20/20 checks pass.
  - The remaining gap is run-to-run bimodality of 2e-3 (about 0.03–0.05; s5 −0.033, s4 +0.028 with identical schedules).
    The EMA gain is about +0.003.

## Iteration 19 design note (paired cooldown-OPTIMIZER screen; gate pre-declared before any branch finished)
- Parent b9837cf (iteration 17 scored state). Attempt 1 at this node (iteration 18, 91ee73f, REJECTED, NO-GO) showed that linear-to-0
  is the best cooldown *shape* (paired branches from identical 60% states; paired sd ~0.0003). Its tuning-only harness hooks
  (`--save_state_at_frac` / `--init_state`), the 16 tuning run JSONs, `prior_table_v4.json` and the scripts were restored
  verbatim with `git show 91ee73f:<path>`; the `--cooldown_prior` controller flag was NOT restored (unused).
- Current recipe values (src/harness.py + static recipe): wd 0.1 (2-D params only), AdamW betas (0.9, 0.95) (beta2 default 0.95),
  clip 1.0, 32 seqs x 1024 tokens per step (batch_mult 1), 60% state at step 5494 (3662 steps left; 1831 at batch_mult 2 = exact budget).
- New hook `--resume_ops JSON` (harness; tuning only, asserted: needs `--init_state`, no controller, out_dir != results): applies the
  op list right after resume through the same `apply_ops()` used for agent decisions (the scripted controller cannot be combined
  with `--init_state`, which asserts controller None). Flag off -> no code path change; controllers.py/prompt untouched.
- Candidates (agent ops at the 60% decision; linear 0.6 -> 0 decay unchanged):
  C0 control = iteration-18 `cd_linear` branch (no op), plus one same-job rerun `co_c0_none` s100 (nondeterminism check);
  C1 `set_wd` 0.2; C2 `set_wd` 0.0; C3 `set_beta2` 0.99 (current 0.95); C4 `set_batch` batch_mult 2 (64 seqs).
- Stage A: C1-C4 on tuning s100, s101 (+ C0 rerun s100) = array of 9 (`scripts/runs_co_stageA.txt`). Stage B: best Stage-A
  candidate (+ runner-up if within 0.001 of best) on s102, s103. Ranking statistic for Stage A = mean EMA-0.99 gain over C0.
- PRE-DECLARED GATE (before any Claude call): GO iff a candidate has paired gain >= +0.002 on EMA-0.99 val AND gain > 0 on 4/4
  seeds (s100-103). Else NO-GO: no agent rerun, scored state left untouched (md5-verified), paired table reported as a negative
  result. Shortcut (pre-declared): if no Stage-A candidate has mean EMA-0.99 gain >= +0.002 with both seeds positive, the gate
  cannot pass and Stage B is still run for the best candidate only if capacity allows (it can only confirm NO-GO).
- If GO: controller flag `--cooldown_opt_prior <prior_table_v5.json>` (default off, prompt byte-identical when off) with one neutral
  paragraph listing every candidate incl. losers and C0, then live claude-opus-5-5 s0-5 with the iteration-17 flags + the new flag;
  all 6 seeds primary; one logged infrastructure resubmit.
- Data boundaries: tuning seeds >= 100 only, outputs only under results/tuning/; no scored seed or test data used.
- Slurm: smoke 2348711 (C1 100 steps + C4 50 steps from s100 60% state, `src/smoke_resume_ops_check.py`); Stage A array 2348712
  (afterok on the smoke). 1 CPU / 12 GB per task (MaxRSS ~4.8 GB) so tasks fit the A100s with free GPUs but few free CPUs.
- **Outcome (iteration 19).**
  - Smoke 2348711: every check passed.
  - Stage A 2348712 (EMA-0.99 gain vs C0):
    - C1 wd 0.2: −0.0038 (s100/101).
    - C2 wd 0: +0.0007.
    - C3 β2 0.99: +0.0493 / +0.0499.
    - C4 batch ×2: +0.0256.
    - C0 rerun differs by −0.0002 (nondeterminism floor).
  - Stage B 2348837: C3 on s102/s103, submitted speculatively while the s101 Stage-A branches ran; the pre-declared rule then
    selected C3 alone. Result +0.0499 / +0.0499.
  - **GATE: GO** (C3 +0.0498 ± 0.0003, 4/4).
  - Agent array 2348889 (6/6 COMPLETED, no resubmit): 6/6 seeds applied `set_beta2` 0.99 at 60%. 4/6 also applied `set_batch`
    ×2 (an unscreened combination). 6/6 kept last weights.
  - Validation vs static 2e-3: +0.0448 [0.029, 0.060], 6/6 seeds. vs frozen: +0.0967. 26/66 non-default.
  - All integrity checks pass (REPORT.md, Iteration 19).
  - Schedule diff: 2349051 failed (IndexError on fewer steps with batch ×2); fixed and rerun as 2349053.

## Generalization study (after AutoResearch; pre-declared 2026-12-01 before any generalization result)
- **Frozen agent** = AutoResearch best 89febca (iteration 19): the live flags of `scripts/runs_opus_cooldown_opt.txt`
  (`src/gen_plan.py` FROZEN_AGENT_FLAGS), claude-opus-5-5, live call at every decision, no replay, no reruns on outcome. Only
  factual task strings are substituted (`src/tasks.py`: model, data, budget, horizon ratio, LR-practice sentence, probe-cost %);
  with `--task gpt2_fineweb` 2048 prompts are byte-identical to 89febca (`src/gen_prompt_identity.py`).
- **Tasks** (`src/tasks.py`): (a) `llama_fineweb` Llama-style ~162M (RoPE/RMSNorm/SwiGLU/QK-norm, no biases, untied) FineWeb
  300M tokens; (b) `gpt2_edu` GPT-2 small on FineWeb-Edu 300M; (d) `gpt2_code_cpt` continued pretraining of the OpenAI GPT-2
  124M base on Python code (codeparrot-clean) 100M tokens; (c) `gpt2m_fineweb` GPT-2 medium 200M tokens only if compute allows
  (it will be stated as not run otherwise). All start from the same transferred nanoGPT recipe (6e-4, wd 0.1, decay at 90% to 0.1x).
- **Seeds**: evaluation 0-3 (paired), tuning 100-101 (disjoint). GPT-2 small static_agent_recipe on its 6 scored seeds 0-5.
- **Arms per task**: claude_transfer (variant i: no tuning table of this task; GPT-2-small/FineWeb tables labelled as a
  different task), claude_tuned (variant ii: this task's own full-budget LR table + cooldown screen, labelled), frozen, rule,
  random, adamw_wsd_lr<best>, adamw_cos_lr<best>, static_agent_recipe (modal final recipe of claude_tuned, scripted, no LLM).
- **Static tuning**: WSD peak-LR grid of 3 values per task (`LR_GRID`), linear decay to 0 over the last 40%; cosine (decay from
  the end of warmup to 0) at the best WSD LR; selection by mean tuning-seed validation loss; pre-declared best static = the lower
  of the two. If the best WSD LR is at a grid edge this is reported (no silent extension).
- **Cooldown screen** (same candidates as GPT-2 small): 60% state of each tuning seed's best-LR WSD run; C0 no-op, C1 wd 0.2,
  C2 wd 0, C3 beta2 0.99, C4 batch x2; gain = C0 - candidate on val (last weights and EMAs).
- **static_agent_recipe rule** (`gen_plan.modal`): modal step-0 LR; modal decay; each other op included iff issued on >= half of
  the seeds, modal value, modal point (tie -> earliest); modal final weights. Reproduces the GPT-2 recipe (2e-3, decay 0.6,
  beta2 0.99 + batch x2 at 60%, last weights) from the 89febca logs.
- **Metric**: held-out TEST loss on the first 4,194,304 tokens of each task's report-only split (`src/gen_test_eval.py`;
  FineWeb tasks: `splits/heldout_test_000000.bin`; GPT-2 small main-study ckpts read-only on the same split). Decisions and
  selection use validation only. Gains = reference - agent with 95% t-CIs over the paired seeds.
- **Outcome (2026-12-02).**
  - All pre-declared arms of (a), (b) and (d) completed on 4 paired seeds. (c) GPT-2 medium was not run (compute).
  - Grid-edge extensions (code 2e-3, Llama 5e-4) were worse, so the selections stand.
  - Agent vs `static_agent_recipe`: +0.0035 / +0.0012 / −0.0001 / +0.0009 (GPT-2 small / Llama / Edu / code; all CIs include 0).
  - Agent vs best static: +0.044 / +0.054 / +0.059 / +0.015 with tables, and −0.015 / +0.051 / +0.058 / +0.011 without.
  - Details: REPORT.md "Generalization study"; `results/generalization/summary.md`.
