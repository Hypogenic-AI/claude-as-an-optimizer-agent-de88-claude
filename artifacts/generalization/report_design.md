### Frozen agent design (commit 89febca, "AutoResearch candidate iteration 5" = iteration 19; unchanged for every new task)
- **Model / calls:** claude-opus-5-5 through `claude -p --output-format json`. Every decision is a live call: no replay, no
  selection among sampled trajectories, no reruns because of outcome.
- **Cadence:** 11 decisions. The first is at step 0 (only `set_lr` is applied there; it sets the warmup target). Then one every
  10% of the budget. The last is a finalization decision after the last training step, where only `set_final_weights` counts.
- **Information:**
  - Task SETUP and the transferred-recipe context.
  - The PRIOR EVIDENCE block: (a) LR practice; (b) a full-budget WSD peak-LR table, the OBJECTIVE sentence and a FIELD NOTE;
    (c) mechanics.
  - The COOLDOWN OPTIMIZER EVIDENCE paragraph (paired screen from 60% states).
  - The agent's own memory of earlier decisions and hypotheses.
  - Validation history, the smoothed training curve, segment statistics and update/weight ratios (`--uw_fix`).
  - Free end-of-run EMA (β 0.98 / 0.99 / 0.995) and checkpoint-average evaluations.
- **Tools:**
  - `branch_probe` (charged to the token budget; hidden below 8% of the budget).
  - `ema_eval` and `avg_eval` (free).
- **Actions:** set_lr (increases ramp over 300 steps), start_decay, set_wd, set_clip, set_batch, set_beta2, rollback,
  set_final_weights.
- **Compute accounting:** every training token counts, including probes and rolled-back work.
- **Flags:** `src/gen_plan.py` `FROZEN_AGENT_FLAGS` = the flags of `scripts/runs_opus_cooldown_opt.txt` minus the two table paths.
  The table paths are the variant-specific part.
- **What changes per task:** only factual strings (`src/tasks.py`): model description, data name, budget in steps and tokens,
  horizon ratio, the LR-practice sentence of paragraph (a) (only for GPT-2 medium and the continued-pretraining task), and the
  probe-cost percentage. Evidence tables that come from a different task are labelled "FROM A DIFFERENT TASK: <label>".
- **Byte-identity check:** `src/gen_prompt_identity.py` checks 2048 prompts, every flag combination including the exact 89febca
  live flags. With `--task gpt2_fineweb` (the default) all of them are byte-identical to the 89febca controller
  (`artifacts/generalization/controllers_89febca.py`). Example prompts for the new tasks are in `artifacts/generalization/prompts/`.
