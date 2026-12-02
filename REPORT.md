# Claude as an Optimizer Agent for GPT-2-small Pretraining (300M tokens per run)

> **Scoring mode.** Held-out test loss, the gains over the frozen and static arms, and the scored action-rate and compute metrics
> are computed by the external scorer (`scoring/eval.py`) from `results/final_runs.json`, the checkpoints in `results/ckpt/`
> and the decision logs in `results/decisions/`. This report therefore gives **no measured loss numbers**. It describes the
> design and protocol, and reports behaviour from the decision logs. The only loss numbers here are **validation-split**
> statistics the harness logged (`results/analysis.json`); held-out test results come only from the scorer and are authoritative.

## Generalization study (post-AutoResearch, after 89febca; tables regenerate with `src/gen_report.py`)

The GPT-2 small / FineWeb AutoResearch results below are unchanged: no scored checkpoint, manifest entry or decision log was
modified. All generalization outputs live under `results/generalization/<task>/`. The pre-registration is in `planning.md`
("Generalization study"), and the current tables are in `results/generalization/summary.md`.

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

<!-- GEN_RESULTS_START -->
### Protocol actually run (pre-registered in planning.md before any result)
- **Tasks run.**
  - (a) `llama_fineweb`: Llama-style decoder of about 162M parameters (12 layers, d=768, RoPE, RMSNorm, SwiGLU, QK-norm, no
    biases, untied embeddings) on FineWeb, 300M tokens.
  - (b) `gpt2_edu`: GPT-2 small on FineWeb-Edu (sample-10BT; 1.49B-token train pool), 300M tokens.
  - (d) `gpt2_code_cpt`: continued pretraining of the pretrained OpenAI GPT-2 124M base model on Python code (codeparrot-clean;
    930M-token train pool; held-out from the separate codeparrot-clean-valid file), 100M tokens. Training clearly improves on
    the starting model: test loss goes from 1.929 (pretrained GPT-2) to 1.069–1.112 in every arm. No task metric beyond
    held-out loss was computed.
  - (c) GPT-2 medium: **NOT RUN.** The cluster had most H100/H200 nodes down for most of the study, and my fairshare was 0.014.
    The 4×50-run DAG of (a), (b) and (d) plus the GPT-2 small additions took about 38 h of wall time. Code and task definition
    exist (`gpt2m_fineweb`, 200M tokens) but there are no results.
- **Seeds.** Evaluation seeds 0–3, paired across all arms. Tuning seeds 100–101 (disjoint). GPT-2 small additions use its 6
  scored seeds 0–5.
- **Agent decisions.** Every agent decision is a live claude-opus-5-5 call. 330 live decisions across 30 new agent runs (24 on the new tasks + 6 `claude_notable` on GPT-2 small), 0 CLI
  errors, no reruns on outcome.
  - Infrastructure reruns did occur. Some general-partition tasks were preempted and requeued by Slurm. Some tasks were lost when
    a protected "pack" worker hit its time limit, and these were resubmitted. Every scored run is the single completed run of its
    (arm, seed); none was chosen among several.
- **Static baselines** (tuning seeds only, chosen by mean validation loss).
  - WSD 3-point peak-LR grids: Llama {1, 2, 4}e-3, Edu {1, 2, 3}e-3, code {1e-4, 3e-4, 1e-3}.
  - When the best LR sat at a grid edge, one extra point was added and reported: code 2e-3 (val 1.068 vs 1.030 at 1e-3) and
    Llama 5e-4 (3.810 vs 3.784 at 1e-3). Both are worse, so the optima are bracketed and the selections stand.
  - Cosine (decay right after warmup, to 0) was run at the best WSD LR.
  - Pre-declared best static arm: WSD 1e-3 (Llama), WSD 2e-3 (Edu), cosine 1e-3 (code).
  - Muon was not run (compute).
- **Cooldown screen per task** (`results/generalization/<task>/tuning/prior_table_v5.json`; gain = C0 − candidate, last weights,
  seeds 100 / 101):

| candidate (op at 60%) | Llama | Edu | code |
|---|---|---|---|
| C1 wd 0.2 | −0.0016 / −0.0017 | −0.0049 / −0.0053 | −0.0010 / −0.0005 |
| C2 wd 0 | +0.0004 / +0.0005 | +0.0016 / +0.0017 | +0.0007 / +0.0006 |
| **C3 β2 0.95→0.99** | **+0.0515 / +0.0520** | **+0.0514 / +0.0515** | **+0.0165 / +0.0171** |
| C4 batch ×2 | +0.0329 / +0.0319 | +0.0362 / +0.0339 | +0.0138 / +0.0126 |

- **The two information variants (user item 6).**
  - `claude_tuned` sees this task's own full-budget LR table and cooldown screen. **It has access to the static tuning results.**
  - `claude_transfer` sees only the GPT-2-small/FineWeb tables, labelled "FROM A DIFFERENT TASK". It has **no access** to this
    task's tuning.
  - On GPT-2 small, the variant-(i) analogue is `claude_notable`: the frozen 89febca design without any full-budget table, so
    only the 6.5M-token pilot sweep is shown, which is information from a different budget.
- **static_agent_recipe (user item 7).** The modal final recipe of `claude_tuned` (rule in `src/gen_plan.py` `modal()`), run as
  a fixed schedule through the same `apply_ops` with no LLM call:

| task | modal recipe (all: wd 0.1, clip 1, linear decay from 60% to 0, last weights) |
|---|---|
| GPT-2 small | peak 2e-3; at 60%: β2 0.99 + batch ×2 |
| Llama | peak 1.2e-3 (2–2 tie with 1e-3; the rule took the first-seen value); at 60%: β2 0.99 + batch ×2 |
| Edu | peak 2e-3; at 60%: β2 0.99 + batch ×2 (4/4 seeds identical) |
| code | peak 8e-4; at 60%: β2 0.99 |

- **Test loss.** First 4,194,304 tokens of each task's report-only split (`src/gen_test_eval.py`; same reconstruction path as
  the scorer). For GPT-2 small, the main-study checkpoints are read-only on `splits/heldout_test_000000.bin`, not the scorer's
  private slice. The scorer's numbers in `scoring/results.json` remain the authoritative GPT-2 small result.

### Cross-task summary (held-out test loss; gain = reference − agent, positive = agent better; 95% t-CI; seeds better)
| task (n) | best tuned static (pre-declared) | **claude_tuned vs static** (sees tuning tables) | **claude_transfer vs static** (no tuning tables) | claude_tuned vs frozen | claude_transfer vs frozen | **claude_tuned vs static_agent_recipe** (in-run decisions) | static_agent_recipe vs static (recipe) |
|---|---|---|---|---|---|---|---|
| GPT-2 small / FineWeb (6) | WSD 2e-3 | +0.0435 [+0.029, +0.058] 6/6 | **−0.0152** [−0.034, +0.004] 1/6 | +0.0952 6/6 | +0.0365 6/6 | **+0.0035** [−0.016, +0.023] 3/6 | +0.0400 [+0.020, +0.061] 6/6 |
| Llama / FineWeb (4) | WSD 1e-3 | +0.0540 [+0.044, +0.064] 4/4 | +0.0514 [+0.043, +0.060] 4/4 | +0.0947 4/4 | +0.0921 4/4 | **+0.0012** [−0.006, +0.008] 3/4 | +0.0528 [+0.049, +0.057] 4/4 |
| GPT-2 small / FineWeb-Edu (4) | WSD 2e-3 | +0.0594 [+0.051, +0.068] 4/4 | +0.0577 [+0.054, +0.062] 4/4 | +0.1244 4/4 | +0.1227 4/4 | **−0.0001** [−0.006, +0.006] 2/4 | +0.0594 [+0.053, +0.066] 4/4 |
| GPT-2 CPT on Python code (4) | cosine 1e-3 | +0.0149 [+0.013, +0.017] 4/4 | +0.0107 [+0.006, +0.016] 4/4 | +0.0276 4/4 | +0.0234 4/4 | **+0.0009** [−0.001, +0.003] 2/4 | +0.0139 [+0.014, +0.014] 4/4 |

Mean test loss per arm (full per-seed tables, all paired gains and behaviour tables: `results/generalization/summary.md`):

| arm | GPT-2 small FW | Llama FW | GPT-2 Edu | GPT-2 code CPT |
|---|---|---|---|---|
| claude_tuned | 3.8076 | 3.7274 | 3.5712 | 1.0688 |
| claude_transfer (GPT-2: claude_notable) | 3.8663 | 3.7300 | 3.5728 | 1.0729 |
| static_agent_recipe | 3.8111 | 3.7286 | 3.5711 | 1.0697 |
| best tuned static WSD | 3.8511 (2e-3) | 3.7814 (1e-3) | 3.6306 (2e-3) | 1.0911 (1e-3) |
| static cosine at best LR | – (not run) | 3.8237 | 3.6797 | 1.0836 |
| frozen (transferred recipe) | 3.9028 | 3.8221 | 3.6956 | 1.0963 |
| rule | 3.8773 (s0 only) | 3.7962 | 3.6719 | 1.0796 |
| random | 3.8912 (s0 only) | 3.8060 | 3.6847 | 1.1117 |
| (pretrained start) | | | | 1.9290 |

On GPT-2 small, the other static WSD arms (1e-3: 3.8637; 1.5e-3: 3.8766) are from the main study.

### Agent behaviour, tools and cost (decision logs)
| task | arm | non-default fraction | what it did (per seed) | Claude calls / USD / s per decision |
|---|---|---|---|---|
| GPT-2 small | claude_tuned (89febca) | 0.39 | LR 2e-3 at step 0; decay 0.6→0 at 10%; β2 0.99 at 60% (6/6); batch ×2 (4/6); last weights | 66 / $9.70 / 7.4 |
| GPT-2 small | claude_notable | 0.30 | LR 1.0–1.5e-3 at step 0; decay 0.6–0.72→0; EMA 0.99 at end; never touched β2 or batch | 66 / $8.97 / 7.6 |
| Llama | tuned / transfer | 0.39 / 0.45 | LR 1.0–1.2e-3 (tuned) vs 2e-3 (transfer, read off the GPT-2 table); decay 0.6→0; β2 0.99 at 60% (s1 tuned at 20%); batch ×2 at 60/70% on 8/8 | 44 / $6.40; 44 / $6.68 / ~8 |
| Edu | tuned / transfer | 0.36 / 0.39 | LR 2e-3; decay 0.6→0; β2 0.99 at 60% (8/8); batch ×2 4/4 tuned, 2/4 transfer | 44 / $6.51; 44 / $6.48 / 7.4 |
| code | tuned / transfer | 0.39 / 0.50 | tuned: LR 7–8e-4 (1 seed kept 6e-4), β2 0.99 at 60%. transfer: LR 3–6e-4 at step 0, then raised mid-run on 3/4 seeds (to 5–10e-4 at 20–40%) from in-run evidence; β2 0.99; batch ×2 on 3/4 | 44 / $6.18; 44 / $6.58 / 7.6–9.0 |

- **Tool usage.** In all 330 new decisions no evidence tool was requested: 0 `branch_probe`, 0 `ema_eval` / `avg_eval` calls.
  The only "tool use" (rate 0.09 = 1 of 11 decisions) is the free, pre-computed EMA / averaging evidence at the finalization
  decision. No rollbacks.
- **Cost.**
  - About 30.5K Claude tokens per decision; about $0.15 per decision and $1.5–1.7 per 11-decision run.
  - In total, the 30 new agent runs cost $47.80 (about 1.35M Claude tokens per 4-seed task-variant).
  - Decisions add about 85 s of wall-clock per run.

### Discussion: where the agent helps, ties or hurts
1. **Against the best tuned static recipe**, the frozen agent wins on all four tasks: +0.015 to +0.059 nats, with every CI
   above 0.
   - Even without any tuning table of the task (`claude_transfer`), it wins on Llama (+0.051), Edu (+0.058) and code (+0.011).
     It does so by carrying the GPT-2 small evidence (peak LR about 2e-3, β2 0.99 in the cooldown, batch ×2) to the new task.
   - On GPT-2 small itself, the agent without a full-budget table **loses** to the tuned static recipe (−0.015 [−0.034, +0.004],
     1/6). It only gets the 6.5M-token pilot sweep, picks a peak LR of 1.0–1.5e-3 (static best 2e-3), and never discovers the
     β2 lever. So all of its advantage on the original task comes from the full-budget tuning information.
2. **Against the scripted replay of its own modal recipe (`static_agent_recipe`), the agent ties on every task.** Claude minus
   scripted is +0.0035 (GPT-2 small), +0.0012 (Llama), −0.0001 (Edu) and +0.0009 (code). Every CI includes 0; seeds better are
   3/6, 3/4, 2/4 and 2/4.
   - **The gain attributable to in-run decisions is therefore indistinguishable from zero** (|mean| ≤ 0.0035; CI half-widths
     0.002–0.02).
   - The whole gain over the LR-only static sweep is a **recipe** gain. `static_agent_recipe` vs static is +0.040 / +0.053 /
     +0.059 / +0.014, which equals the agent's gain within noise. The recipe gain comes mostly from β2 0.99 in the cooldown, as
     the per-task screens show (+0.05 on the three pretraining tasks, +0.017 on code).
   - The agent's real contributions are two:
     (i) reading and applying tuning evidence at the right progress point;
     (ii) transferring that evidence across tasks. In the transfer variant, evidence from one task beats each new task's
     LR-only tuned static baseline.
   - Any static recipe that adopts the β2 0.99 cooldown would very likely capture the same gain. The static sweeps here tuned
     only the peak LR (plus cosine), because that is what the protocol fixed.
3. **Small, consistent in-run adaptation appears only in the continued-pretraining transfer runs.** On 3/4 seeds the agent
   raised the LR mid-run after seeing in-run curves (a low start LR followed by an increase).
   - It still trails `claude_tuned` by 0.004 and the scripted recipe by 0.003 (CIs include 0). Adaptive behaviour without
     the task's tuning table recovers most, but not all, of the tuned recipe.
4. **Against the other controllers:**
   - The agent beats frozen by 0.024–0.124 nats, which is mostly the re-tuned LR and decay of the transferred recipe.
   - It beats rule by 0.007–0.10 and random by 0.039–0.11, on every task and seed. Rule and random have only 1 seed on GPT-2
     small.
5. **Behaviour.** The agent is decisive but formulaic: about 4 non-default actions per run, no probes, no rollbacks, the same
   op sequence on almost every seed.
   - Across seeds it varied mainly in peak LR. On code it also varied in mid-run LR raises and timing.

**For the paper (information confound).**
- Every positive "agent > best static" number for GPT-2 small (scorer +0.040; test +0.044 here) comes from a design that sees
  the static baseline's own full-budget LR sweep (tuning seeds 100–103) and a full-budget cooldown screen. It should be labelled
  "with full-budget tuning tables".
- The same design without those tables (`claude_notable`) is −0.015 vs static on GPT-2 small.
- On the new tasks, the claude_transfer rows are the only comparisons in which the agent has no access to the task's static
  tuning results.
- The in-run-decision effect (agent vs `static_agent_recipe`) is about 0 on all tasks and should be stated as such.

### Artifacts and Slurm
- **Code and scripts.**
  - Code: `src/tasks.py`, `src/gen_plan.py` (stages, tables, modal rule), `src/gen_prep_data.py`, `src/gen_test_eval.py`,
    `src/gen_report.py`, `src/gen_prompt_identity.py`, `src/gen_smoke_check.py`.
  - Harness flags: `--task`, `--save_state_continue`, `--scheduled_ops`.
  - Slurm scripts: `scripts/gen/`.
- **Outputs.**
  - Run JSONs, decision logs and raw Claude replies: `results/generalization/<task>/{runs,decisions,agent_raw}`.
  - Tuning runs and tables: `.../tuning/`.
  - Test losses with checkpoint md5s: `.../test_losses.json`.
- **Checkpoints and data.**
  - All generalization checkpoints (77 GB) and tuning states (126 GB) were deleted after scoring. Nothing reads them, and their
    md5s are in `test_losses.json`.
  - The main-study checkpoints in `results/ckpt` are untouched: all 6 agent and 74 non-agent/tuning md5s match
    `results/md5/iter19_new.md5` and `iter19_nonagent_after.md5`.
  - The new datasets are 7 large `.bin` shards per corpus under `datasets/` (git-ignored).
- **Jobs.**
  - Slurm job ids: `artifacts/generalization/jobs.txt`; each has a `dsi-slurm-artifacts/<id>/job.json`.
  - Smoke test 2349063 (all paths OK); data prep 2349061 and 2349062.
  - Final test eval 2353350; earlier test evals 2350281 (timed out, resumed from cache) and 2350804.
- **Deviation 1: protected pack workers.** Because the general queue was starved, the protected-QOS slot ran a 2-GPU "pack"
  worker (`scripts/gen/pack.sbatch`). Each GPU took one pending array task (scancel + identical command), so it was still one
  GPU per run. Those array tasks show `CANCELLED` in `sacct`; `artifacts/generalization/pack.log` lists where each one ran.
- **Deviation 2: lost items.** About 14 items were lost to pack time-outs or to dependencies satisfied too early (whiteboard
  T61) and were resubmitted (`scripts/gen/resubmit_missing.sh`).
- **Deviation 3: excluded nodes.** Nodes q001 and r001 failed instantly and were excluded.
<!-- GEN_RESULTS_END -->

## Iteration 19: paired cooldown-optimizer evidence → GO → live Opus rerun (Stage A 2348712, Stage B 2348837, agent array 2348889; current scored state)

**Change vs the parent b9837cf (information only).**
- The model, action space, tools, cadence, budget, `--lr_prior_v3` (with its OBJECTIVE sentence) and `--lr_ramp_steps 300`
  are all unchanged.
- One new flag-gated prompt paragraph, `--cooldown_opt_prior results/tuning/prior_table_v5.json`: "COOLDOWN OPTIMIZER
  EVIDENCE (tuning seeds 100–103, not from this run)".
  - It lists **every** screened candidate (C0, the losers C1/C2/C4, and C3) with per-seed paired gains, mean, sd and n.
  - It recommends no action.
  - With the flag off, the prompt is byte-identical to b9837cf: 768 prompts checked, `artifacts/prompt_diff_iter19/`.
    With it on, the only change is that one added paragraph.
  - The text shown to the agent is logged in each run JSON (`cooldown_opt_prior`).
- **Honest attribution.** The gain below comes from evidence about a **cooldown optimizer hyperparameter (AdamW β2 0.95 →
  0.99 at 60%)**. A static recipe could adopt it too, for example static 2e-3 with β2 0.99 in the cooldown. That arm was not
  run, so the gain is over the static recipes *as swept* (peak LR only; β2 fixed at 0.95). The agent's contribution was to
  read the paired evidence, apply it at the right point, and add an untested batch change on 4/6 seeds. It did not discover
  the lever. The evidence came from a screen the comment handler designed on tuning seeds.

### Paired cooldown-optimizer screen (tuning seeds 100–103 only; `results/tuning/prior_table_v5.json`)
**Method.**
- Every branch resumes the **identical** 60% state of its tuning seed (static peak 2e-3, wd 0.1, AdamW β2 0.95, clip 1.0,
  32 seqs/step, step 5494; saved in iteration 18).
- Every branch keeps the static linear decay 2e-3 → 0 over the last 40%.
- The only difference between branches is the op list applied at the resume point. It goes through the same `apply_ops()`
  the agent's decisions use (new tuning-only flag `--resume_ops`).
- C0 is the iteration-18 `cd_linear` branch of the same seed (no op).
- gain = C0 − candidate on the validation split (positive = lower loss).
- **Gate (pre-declared in planning.md before any result):** GO iff mean EMA-0.99 gain ≥ +0.002 and the gain is positive on
  4/4 seeds.

| candidate (op at 60%) | seeds | gain, last weights (mean ± sd) | gain, EMA 0.98 | gain, EMA 0.99 (gate) | gain, EMA 0.995 | gate |
|---|---|---|---|---|---|---|
| C0 no op (reference) | 100–103 | 0 | 0 | 0 | 0 | – |
| C1 `set_wd` 0.2 | 100, 101 | −0.0044 (−0.0049, −0.0039) | −0.0041 | −0.0038 (−0.0041, −0.0036) | −0.0080 | fail (screened out) |
| C2 `set_wd` 0 | 100, 101 | +0.0012 (+0.0008, +0.0016) | +0.0009 | +0.0007 (+0.0004, +0.0010) | +0.0039 | fail (screened out) |
| **C3 `set_beta2` 0.99** | 100–103 | **+0.0544 ± 0.0007** (+0.0535, +0.0543, +0.0551, +0.0546) | +0.0526 ± 0.0004 | **+0.0498 ± 0.0003** (+0.0493, +0.0499, +0.0499, +0.0499) | +0.0498 ± 0.0008 | **PASS (4/4)** |
| C4 `set_batch` ×2 (64 seqs, 1831 steps left) | 100, 101 | +0.0360 (+0.0362, +0.0357) | +0.0342 | +0.0256 (+0.0260, +0.0252) | −0.0021 | fail (not run on 102/103; 0.024 behind C3) |

- **Nondeterminism check.** A same-job rerun of C0 on s100 (`co_c0_none`) differs from the iteration-18 C0 by −0.0003
  (last weights), −0.0002 (EMA 0.99) and −0.0006 (EMA 0.995). The C3 effect is about 100× this noise floor.
- **C3 final val, last weights.** 3.8301 / 3.8234 / 3.8004 / 3.8326 on s100–103. The C0 values are 3.8836 / 3.8777 / 3.8555 / 3.8872.
  - For comparison, the earlier full-run static 2e-3 tuning runs ended at 3.875 / 3.841 / 3.843 / 3.891. Their "good mode" was
    about 3.84, so C3 is better than either mode.
- **Interpretation (hypothesis, not tested here).** At peak LR 2e-3 with β2 = 0.95, the second-moment estimate is noisy.
  A slower β2 = 0.99 for the cooldown (and, less so, a larger cooldown batch) reduces update noise while the LR anneals.
  The run-to-run "bimodality" of static 2e-3 (T33/T48/T50) was measured under β2 = 0.95; this screen does not test whether
  it persists under β2 = 0.99.
- **Larger EMA horizons get worse with a larger batch.** With C4, the EMA 0.995 is worse than C0. Doubling the batch
  halves the number of EMA updates, so a fixed-β EMA effectively averages over twice as many tokens.
- **Procedure note.** Stage B (C3 on s102/s103, array 2348837) was submitted while the s101 Stage-A branches were still
  running, because C3 led by +0.049 on s100 and capacity was scarce. The pre-declared rule (best Stage-A candidate plus any
  runner-up within 0.001) selected C3 alone once Stage A finished, so no other Stage-B branch was due.

### Live rerun (claude-opus-5-5, s0–5, 66 live decisions, no replay; array 2348889, 6/6 COMPLETED first try, no resubmit)
| seed | GPU | step 0 | 10% | 60% | 70% | end | val (last weights, chosen) | static 2e-3 val | agent − static (gain) | iter-17 agent val |
|---|---|---|---|---|---|---|---|---|---|---|
| s0 | H200 | `set_lr` 2e-3 | `start_decay` 0.6/linear/0 | `set_beta2` 0.99 | `set_batch` ×2 | last | 3.83218 | 3.85085 | +0.0187 | 3.84805 |
| s1 | H200 | same | same | `set_beta2` 0.99 | `set_batch` ×2 | last | 3.83532 | 3.88464 | +0.0493 | 3.88452 |
| s2 | A100 | same | same | `set_beta2` 0.99 | – | last | 3.79604 | 3.84477 | +0.0487 | 3.84748 |
| s3 | A100 | same | same | `set_beta2` 0.99 + `set_batch` ×2 | – | last | 3.79832 | 3.85348 | +0.0552 | 3.85731 |
| s4 | A100 | same | same | `set_beta2` 0.99 | – | last | 3.81234 | 3.87174 | +0.0594 | 3.84340 |
| s5 | A100 | same | same | `set_beta2` 0.99 + `set_batch` ×2 | – | last | 3.80530 | 3.84258 | +0.0373 | 3.87599 |

- **Validation outcome** (`results/analysis.json`, `results/opus_live_report.json`; held-out test numbers come only from the
  scorer, which is authoritative):
  - Agent mean 3.81325.
  - vs the best static arm (2e-3, 3.85801): **+0.0448 [0.029, 0.060], 6/6 seeds, p = 0.0007**.
  - vs static 1.0e-3: +0.0571. vs static 1.5e-3: +0.0705. vs frozen: +0.0967 [0.076, 0.117].
  - vs the iteration-17 agent: +0.0462 [0.026, 0.067].
  - Non-default decisions: 26/66 (0.39; iteration 17: 18/66). Tokens: 300,023,808 on every seed (budget ratio 1.0).
- **What the agent did with the evidence.**
  - 6/6 seeds applied `set_beta2` 0.99 at the 60% decision, which is exactly where the evidence was measured. Several
    rationales say so explicitly; at 10%, s0 wrote "the tuning evidence … comes from applying them at the 60% point".
  - 4/6 also applied `set_batch` ×2: s0 and s1 one decision later at 70% ("so its effect can be told apart"), s3 and s5
    together with β2 at 60%. The **β2 + batch combination was never screened**; it was the agent's own extrapolation.
  - No probes were used. 6/6 kept **last weights** at the end, where last weights were the best of the free evaluations on
    every seed (with β2 0.99, last weights beat every EMA).
  - Per recipe: β2-only seeds (s2, s4) gained +0.049 / +0.059; β2 + batch seeds (s0, s1, s3, s5) gained +0.019 / +0.049 /
    +0.055 / +0.037. n is too small to attribute anything to the batch change.
- **Realised schedule** (`src/schedule_diff.py --mode live`, job 2349053; `results/tuning/schedule_gate/live_iter19_schedule_diff.json`):
  - The reconstruction equals each run's logged LR exactly.
  - s2 and s4 are identical to static 2e-3 in LR, wd, clip and step count. They differ only in β2 = 0.99 on all 3662
    cooldown steps.
  - s0/s1 (batch ×2 from 70%) and s3/s5 (from 60%) take 7783 and 7325 optimizer steps for the same 300,023,808 tokens.
    The LR is a function of token progress, so their per-token LR schedule equals static. The step-indexed diff shows LR
    differences only because the steps are fewer.
- **Integrity.**
  - Before the rerun, the iteration-17 agent checkpoints matched `results/md5/iter17_new.md5` (6/6). They were archived with
    their decisions, runs and raw calls to `results/archive_iter17_agent/` (24 files, `md5.txt`).
  - All 33 non-agent scored checkpoints and all 41 tuning checkpoints (including the 11 from this screen) are md5-identical
    before and after the agent rerun
    (`results/md5/iter19_nonagent_{before,after}.md5`).
  - The new agent checkpoints (`results/md5/iter19_new.md5`) match no earlier checkpoint.
  - `opus_live_report.py`: 24/24 checks pass, including the new `iter19_*` checks: the prior text is identical across seeds,
    `--lr_prior_v3` is unchanged, the budget is exact, and the iteration-17 archive is intact.
- **Caveats.**
  1. The β2 lever is a property of the training recipe, not of agentic control. A static recipe with β2 0.99 in the cooldown
     (or throughout) would probably capture most of this gain. That static arm was not run, because the proposal fixed the
     static sweep. Its absence should be read as a limit on the claim "agent > best static recipe".
  2. All loss numbers here are validation-split numbers. The held-out test result from the scorer is authoritative.
  3. The screen used 4 tuning seeds and one starting state per seed. The paired sd is tiny (0.0003), but all seeds share the
     same recipe up to 60%.
- **Slurm jobs.**
  - Smoke 2348711: `--resume_ops` C1 100 steps plus C4 50 steps; every check passed (`results/tuning/smoke_resume_ops/smoke_resume_ops_check.json`).
  - Stage A 2348712 (9 tasks), Stage B 2348837 (2), agent array 2348889 (6). All COMPLETED; the protected-QOS slot was
    chained by `scripts/iter19_babysit_loop.sh`.
  - Schedule diff: 2349051 FAILED (IndexError on the shorter step count; fixed) and was rerun as 2349053 (COMPLETED). This was
    a CPU analysis job, not an agent resubmit.

## Iteration 17: step-0 peak-LR decision, live Opus, 6/6 seeds harvested (array 2346163; superseded as the scored agent arm by iteration 19, archived in results/archive_iter17_agent/)

**Change vs the parent b60a221 (agent design, carried over from attempts 3/4 without modification).**
- The first decision is offered at step 0, before the first optimizer step (`--step0_decision`). It replaces the 3% point
  (`--extra_decision_fracs 1.0`).
- Only `set_lr` is applied there: it sets the warmup target, so the 200-step warmup rises directly to the chosen peak.
  Any other op at step 0 is refused and logged as `op_refused`.
- It comes with the tuning-seed LR prior `--lr_prior_v3` (seeds 100–103, disjoint from the scored seeds; with the
  OBJECTIVE sentence "mean over seeds, no variance penalty") and `--lr_ramp_steps 300` for later LR raises.
- Code, run list and sbatch are those of commit 28852b7, ported with `git show` and byte-identical.
- With every new flag off, the prompt is byte-identical to b60a221 (`artifacts/prompt_diff_iter16/`). Gate (c) was
  re-declared as a same-job, same-GPU check and was met by job 2345782 (see planning.md and T45/T47).

**Pre-declared protocol.**
- All 6 seeds are primary whatever their loss: no reruns on loss and no seed selection.
- Live `claude-opus-5-5` at every one of the 66 decisions, with no replay (T18/T19).
- Preempted partial runs are never used.

### What each seed did (decision logs; validation split only)
| seed | GPU | step-0 LR | 10% decision | 90% → end | final weights | val (EMA) | val (last weights) | static 2e-3 val | agent − static |
|---|---|---|---|---|---|---|---|---|---|
| s0 | A100 | 2e-3 | `start_decay` 0.6 / linear / floor 0 | continue | EMA β 0.99 | 3.84805 | 3.85079 | 3.85085 | +0.0028 better |
| s1 | H200 | 2e-3 | same | continue | EMA β 0.99 | 3.88452 | 3.88731 | 3.88464 | +0.0001 better |
| s2 | H200 | 2e-3 | same | continue | EMA β 0.99 | 3.84748 | 3.85010 | 3.84477 | −0.0027 worse |
| s3 | A100 | 2e-3 | same | continue | EMA β 0.99 | 3.85731 | 3.86049 | 3.85348 | −0.0038 worse |
| s4 | A100 | 2e-3 | same | continue | EMA β 0.99 | 3.84340 | 3.84665 | 3.87174 | +0.0283 better |
| s5 | A100 | 2e-3 | same | continue | EMA β 0.99 | 3.87599 | 3.87855 | 3.84258 | −0.0334 worse |

- **Step 0.** 6/6 seeds chose `set_lr 2e-3`.
  - 4/6 rationales cite the objective explicitly (mean loss over seeds and/or no variance penalty): s1, s3, s4, s5.
  - s0 and s2 cite only "best mean final loss" in the sweep.
  - All 6 reject 3e-3 as a divergence risk.
- **10% decision.** 6/6 seeds set `start_decay` at 0.6, linear, floor 0, which is exactly the static WSD shape.
- **20–90%.** `continue` throughout. No probes were requested, so no budget tokens were spent.
- **Refused ops.** None: no seed tried a non-`set_lr` op at step 0.
- **LR ramps.** None were triggered (`lr_ramps = []`), since there was no later LR raise.
- **End of budget.** 6/6 chose EMA β 0.99 after the free `ema_eval` / `avg_eval`. EMA beat the last weights by
  0.0026–0.0033 on val in every seed.
- **Non-default actions.** 18/66 (3 per seed).
- **Tokens.** 300,023,808 per run (`budget_ratio` 1.0).

**Schedule diff (job 2347820, `MODE=live scripts/schedule_gate.sbatch` → `results/tuning/schedule_gate/live_iter16_schedule_diff.json`).**
- For all 6 seeds the realised per-step LR, wd, clip and beta2 are identical to static `adamw_wsd_lr2.0e-3` at every one
  of the 9156 steps: 0 differing steps, ∑LR ratio 1.00000.
- The reconstruction equals the logged LR exactly.
- **The agent arm is therefore the static-2e-3 recipe plus an EMA(0.99) finalization.** Every difference from static on a
  given seed is run-to-run trajectory variance plus the EMA gain.

### Validation outcome (`results/analysis.json`; held-out test numbers come only from the scorer)
- **Agent mean val 3.85946** vs best static `adamw_wsd_lr2.0e-3` 3.85801: **−0.0014 [−0.022, +0.019]** (3/6 seeds better).
  The parent b60a221 was −0.0183.
- vs 1.0e-3 static: +0.0109.
- vs 1.5e-3 static: +0.0243.
- **vs frozen: +0.0505 [0.030, 0.071]** (6/6 seeds).
- vs parent agent (b60a221, same seeds): +0.0169 [−0.008, +0.042].

**Run-to-run variance dominates the paired comparison.** With an identical recipe and seed, the 2e-3 runs are bimodal:
roughly 3.84–3.86 ("good" mode) vs 3.87–3.89 ("bad" mode).
- s5: the static run landed in the good mode (3.8426) and the agent run in the bad mode (3.8760), so the agent was 0.033
  worse on val with the same per-step schedule.
- s4: the reverse, +0.028.
- s1: both runs were in the bad mode.
- The 4 tuning seeds of 2e-3 show the same spread: 3.875 / 3.841 / 3.842 / 3.891.
- The systematic part of the agent's effect is the EMA gain, about +0.003 on val. The ±0.03 per-seed differences are
  noise (T16: training is not bit-reproducible).
- n = 6 cannot resolve a difference of a few thousandths against a per-seed sd of about 0.02.

### Infrastructure, preemption and log-repair history (all logged in `results/archive_iter17_preempted/`)
1. **Submission.** Submitted 2026-11-30 00:37 UTC on general QOS.
   - Tasks 0–3 were **preempted on o001 by monsoon QOS** (07:30–08:30 UTC) and auto-requeued. Their partial logs are in
     `s{0..3}_preempt_*`, unused.
   - o001 was then excluded for general tasks.
   - Task 5 got `qos=protected` and completed at 09:38 (A100, j005-ds).
2. **Attempt 4 was scored in a mixed state.** The previous comment handler hit its 8-hour limit with only s5 finished, and
   attempt 4 was scored with the step-0 s5 checkpoint mixed with the parent's s0–4 checkpoints and the parent's logs. It
   was rejected (−0.0188).
   - NeuriCo's reset (10:32) restored only git-tracked files. The new s5 checkpoint was left beside the parent's s5 logs,
     and running task 4 kept appending to the restored s4 logs. The reset also removed `dsi-slurm-artifacts/` (the
     pending tasks' stdout directory).
3. **This iteration (10:36 onwards).**
   - Recreated `dsi-slurm-artifacts/2346163/`.
   - `scontrol update qos=protected`: accepted for task 0 and refused for 1–3. `sacctmgr` shows
     protected MaxJobsPU = MaxSubmitPU = 1, so a protected resubmit would also be refused. **No resubmit was made.**
   - The single protected slot was chained s0 → s1 → s2 → s3 by `scripts/iter17_babysit.sh` (the `--start` estimates
     on general were 16:28 / tomorrow).
   - For the protected task, o001 was re-allowed. `sacctmgr` lists monsoon/interactive as preempting only `general`.
     s1 and s2 ran there on H200.
   - No further preemption occurred. Final placement:

     | task | node | GPU | elapsed |
     |---|---|---|---|
     | s0 | g002 | A100 | 1h14 |
     | s1 | o001 | H200 | 52m |
     | s2 | o001 | H200 | 44m |
     | s3 | j005-ds | A100 | 1h19 |
     | s4 | j005-ds | A100, general QOS | 1h25 |
     | s5 | j005-ds | A100 | 1h30 |

     Per-task states are in `dsi-slurm-artifacts/2346163/job.json` and `results/iter17_array_state{,_final}.txt`.
4. **Log repair (login node, text only).**
   - **s5.** Run JSON, decisions and agent_raw were restored from 28852b7. Its checkpoint mtime 09:38:09 is inside the
     task's Start–End window, and its md5 is in no archived list.
   - **s4.** `src/repair_iter17_logs.py --seed 4 --write` rebuilt the logs as 28852b7's decisions 0–6 plus the 4 lines
     appended after the parent's 11.
     - It asserts `decision_index` 0..10 contiguous, monotone `tokens_seen` ending at 300,023,808, all `claude-opus-5-5`
       via `claude_cli`, and no replay.
     - It cross-checked the result against the task's run JSON.
     - The pre-repair files are in `s4_prerepair/`.
   - **s0–s3** wrote fresh logs. The parent copies are in git HEAD and `results/archive_iter17_pre/`.
5. **Integrity (`results/opus_live_report.json`, 20/20 checks pass).**
   - 66 live Opus decisions, raw calls not replayed, all runs used prior v3.
   - All 6 new agent checkpoint md5s (`results/md5/iter17_new.md5`) are new: they equal no archived agent checkpoint.
   - Non-agent checkpoints are unchanged vs `iter16_before.md5` / `iter17_nonagent_before.md5`, and tuning checkpoints
     are unchanged.
   - No tuning seed is in the manifest.
   - The static sweep stays at 1.0/1.5/2.0e-3 × 6. The `adamw_wsd_lr3.0e-3_*` checkpoints stay out of the manifest.

## Iteration 12: full-budget static LR sweep (static arms still current; array 2344517)

**Why.** `scoring/interface.md` defines the static arm as "a static recipe tuned at the full budget". Up to iteration 11 the
static arm was one untuned recipe (`adamw_wsd_lr1.5e-3`), so "gain over best static" meant "gain over one plausible recipe".
This iteration turns the static arm into a 3-point full-budget peak-LR sweep. **No agent, frozen, rule, random or `claude_c05`
run was touched, and Claude was not called.**

**What ran.**
- **Two new static arms × seeds 0–5.**
  - `adamw_wsd_lr1.0e-3` (peak_lr 0.001) and `adamw_wsd_lr2.0e-3` (peak_lr 0.002).
  - Everything else matches the existing `adamw_wsd_lr1.5e-3` lines exactly: wd 0.1, clip 1.0, warmup 200, WSD linear decay
    from 60% to 0, same batch, 9156 steps = **300,023,808 tokens**, and the same per-seed data order. Only `--arm` and `peak_lr`
    differ.
  - The run list is `scripts/runs_static_sweep.txt` (12 lines).
- **Sbatch.** `scripts/run_static_sweep.sbatch` is a copy of `run_seeds345.sbatch` without the claude-CLI check, since static
  arms do not call Claude. A40/L40S and j004-ds are excluded, the time limit is 1h45, and CPATH points to `.pyhdr`.
- **Array 2344517.** All 12 tasks COMPLETED with exit 0:0 on the first try, so no resubmit was needed. Placement:
  - 8 tasks on A100 (j005-ds, g002, h001, h002), 36–39 min each;
  - 4 tasks on H200 (o001), 14–16 min each.

  Logs and `job.json` (with per-task state) are in `dsi-slurm-artifacts/2344517/`.
- **The static code path is unchanged since the first 300M state (472afdb).** Every harness change since then is agent-only
  and flag-gated (EMA extras, final review, probe gating, uw_fix). The old 1.5e-3 runs and the new runs therefore use the
  same training code.

**Integrity checks** (all passed):
- **Existing checkpoints.** The md5s of all 21 pre-existing checkpoints are identical before and after the array
  (`results/md5/static_sweep_{before,after}.md5`).
- **Claude checkpoints.** The 7 Claude checkpoints still match `opus_s012_new.md5` (s0–2 and c05) and
  `opus_live_after.md5` (s3–5). `src/opus_live_report.py` passes.
- **Other files.** No existing run JSON or decision log changed.
- **New checkpoints.** Their md5s are in `results/md5/static_sweep_new.md5`.
- **Manifest.** Every new run processed 300,023,808 tokens. `results/final_runs.json` now has 33 runs, including all three
  static arms (`arm_type: "static"`, `decision_log: null`).

**Pre-declared rule (kept).** Every new run entered the manifest regardless of its loss. Nothing was rerun because of its
loss, and no seed was dropped.

**Validation loss per seed** (`results/analysis.json`; lower is better):

| seed | static 1.0e-3 | static 1.5e-3 | static 2.0e-3 | claude_agent | best static (val) |
|---|---|---|---|---|---|
| 0 | 3.86850 | 3.87933 | **3.85085** | 3.87049 | 2.0e-3 |
| 1 | **3.86867** | 3.88317 | 3.88464 | 3.87037 | 1.0e-3 |
| 2 | 3.86700 | 3.88943 | **3.84477** | 3.89104 | 2.0e-3 |
| 3 | 3.87386 | 3.88707 | **3.85348** | 3.87862 | 2.0e-3 |
| 4 | 3.87374 | 3.88698 | **3.87174** | 3.88164 | 2.0e-3 |
| 5 | 3.87013 | 3.87664 | **3.84258** | 3.86591 | 2.0e-3 |
| mean (sd) | 3.8703 (0.0029) | 3.8838 (0.0050) | **3.8580** (0.0166) | 3.8763 | |

**Best static on validation: `adamw_wsd_lr2.0e-3`** (`analysis.json → static_sweep.best_static_on_val`). The scorer picks the
best static arm on held-out test on its own, and its choice is authoritative.

**Paired agent comparisons on validation** (other − agent, so > 0 means the agent is lower):

| comparison | s0, s1, s2, s3, s4, s5 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs static 1.0e-3 | −0.0020, −0.0017, −0.0240, −0.0048, −0.0079, +0.0042 | −0.0060 | [−0.016, +0.004] | 0.19 |
| vs static 1.5e-3 (old baseline) | +0.0088, +0.0128, −0.0016, +0.0085, +0.0053, +0.0107 | +0.0074 | [+0.002, +0.013] | 0.016 |
| **vs static 2.0e-3 (best on val)** | −0.0196, +0.0143, −0.0463, −0.0251, −0.0099, −0.0233 | **−0.0183** | [−0.039, +0.003] | 0.074 |
| vs frozen (unchanged) | +0.0379, +0.0325, +0.0180, +0.0327, +0.0347, +0.0460 | +0.0336 | [+0.024, +0.043] | 3e-4 |

**What this means (validation only).**
- **The headline claim does not survive a tuned static baseline.** Against the best static LR (2.0e-3) the agent is worse on
  5 of 6 seeds, by 0.018 on average. It is also slightly worse than 1.0e-3, on 5 of 6 seeds.
  - Its earlier "+0.0074 over best static" was a gain over the *worst* of the three swept LRs.
  - If the held-out test agrees, the scorer's `gain_over_best_static` will turn negative (≈ −0.018). It was +0.0086 against
    1.5e-3 alone. This is reported as observed; nothing was rerun or re-tuned in response.
- **The gain over frozen is unaffected** (+0.034, 6/6). The agent reliably repairs a badly transferred recipe: frozen starts
  at peak 6e-4 and decays from 90% to a 10% floor. It does not beat a properly tuned static WSD recipe.
- **The LR response is non-monotone: 1.0e-3 < 1.5e-3 > 2.0e-3.** The middle LR is worst on every seed, by 0.013 against
  1.0e-3 (6/6 seeds) and by 0.026 against 2.0e-3 (5/6 seeds).
  - These gaps are well above the 0.002–0.005 run-to-run noise (T16), and the ranking does not follow GPU type (2.0e-3 on
    H200 for s2/s3 is as good as on A100).
  - No cause was found in the code. The training path is identical, and no loss spikes are visible in the train curves.
  - We report the ordering as observed and do not explain it.
  - 2.0e-3 also has the largest seed spread (sd 0.017; s1 = 3.885).
- **The sweep is not bracketed on the high side.** The best static LR is the largest one swept, so the full-budget static
  optimum may lie at or above 2e-3, and the true "best static" may be stronger still.
- **Why the agent loses.** The agent chose peak LR 1.0–1.5e-3 at 3%, exactly the range that is worst or middling here. Its
  LR-prior block (`--lr_prior`) drew on the 6.5M-token sweep, which favoured lower LRs. Its decay and EMA edits do not
  make up for the lower peak LR.

The iteration-11 section below is still accurate for the agent arms. Only its "vs static" comparison is superseded by the
3-arm sweep above.

## Iteration 11: provenance repair (agent arms superseded by iteration 17; static comparison superseded by iteration 12; preflight 2344455, array 2344465)

**Why the rerun was needed.** The manifest of iteration 10 paired Opus decision logs with checkpoints from a different run.
- When iteration 10 was rejected, the harness state was restored, and `results/ckpt/claude_agent_gpt2_small_s{0,1,2}.pt` came
  back as the **iteration-8 Sonnet-replay weights**. Their md5s were `4b7a2c3d…`, `0fc4c4cb…` and `7db2489f…`, byte-identical
  to `results/archive_iter8_replay_sonnet/ckpt/`, and their mtimes were 2026-11-28 21:55–22:26.
- They did not match the Opus checkpoints in `results/md5/opus_live_after.md5`. The decision logs and run JSONs for s0–2
  were the iteration-10 Opus ones. This violated T18/T19 and was flagged in T24.
- **The same defect was found for `claude_c05` s0.** Its checkpoint on disk (`187069ab…`) equalled the archived Sonnet c05
  checkpoint, not the Opus one (`c6088a88…`), while its decision log held 19 Opus lines.
- The proposal had listed c05 as "keep fixed". However, it is a scored agent arm in the manifest, and its checkpoint did not
  match its log. It was therefore rerun live in the same array, with its unchanged iteration-10 flags (4th task). This is the
  **one deviation** from the proposal.
- The iteration-10 Opus s0–2 and c05 weights were no longer on disk, so they could not be restored, only regenerated.

**What ran.**
- **Archive.** Before the run, the iteration-10 Opus s0–2 and c05 logs (`decisions/`, `runs/`, `agent_raw/`) were copied to
  `results/archive_iter10_opus_s012_logs/`, with `MD5SUMS`.
  - The stale checkpoints were verified md5-identical to `results/archive_iter8_replay_sonnet/ckpt/`; their md5s are in
    `results/md5/opus_s012_before_stale.md5`.
  - The md5s of the 17 checkpoints that were not to be retrained (14 non-agent + agent s3–5) are in
    `results/md5/opus_s012_before.md5`.
- **Preflight.** Job 2344455 made a one-token `claude -p --model claude-opus-5-5` call on j005-ds and returned "OK".
- **Run list.** `scripts/runs_opus_s012.txt` holds lines 1–3 and 7 of `scripts/runs_opus_live.txt`, unchanged.
  - `claude_agent` s0–2 use `--cadence 0.1 --extra_decision_fracs 0.03,1.0 --final_review --final_at_end --ema_extra_betas
    0.99,0.995 --lr_prior --probe_min_frac 0.08 --uw_fix --model claude-opus-5-5`.
  - `claude_c05` s0 uses `--cadence 0.05 --model claude-opus-5-5`.
  - No `--replay_decisions` was used.
- **Sbatch.** `scripts/run_opus_live.sbatch` with `--array=0-3` and `RUNS_FILE=scripts/runs_opus_s012.txt`. Time 1h45,
  A40/L40S excluded, no node pinning.
- **Infrastructure failure, resubmitted once.** The first submission (array 2344459) placed all 4 tasks on j004-ds.
  - Each task failed Slurm's "user env retrieval" within 2 s and was requeued and held. No training ran and Claude was not
    called.
  - The array was cancelled and resubmitted once as **array 2344465**, with j004-ds added to `--exclude`. The failure is
    logged in `dsi-slurm-artifacts/2344459/job.json`.
- **Array 2344465.** All 4 tasks COMPLETED with exit 0:0 on the first try:
  - s0 on g002 (A100, 39:40);
  - s1 on o001 (H200, 18:29);
  - s2 on h002 (A100, 41:25);
  - c05 on o001 (H200, 19:07).

**Post-run checks** (all passed; `results/opus_live_report.json`, which now asserts every check):
- Every run processed `tokens_processed_total` = 300,023,808.
- Every s0–2 decision line (33) and c05 decision line (19) has `agent_backend: "claude_cli"` and `model: "claude-opus-5-5"`.
  None has `replayed: true`, and there are no CLI errors in `agent_raw/`.
- **New checkpoints.** The mtimes are 2026-11-29 02:27–02:50 UTC, after the 02:01:10 UTC submission. The md5s are
  `f7b2cee9…`, `579e7b98…`, `6679b730…` and c05 `054ebc64…` (`results/md5/opus_s012_new.md5`). They differ from every archived
  Sonnet checkpoint.
- **New check in `src/opus_live_report.py`.** `no_ckpt_equals_archived_sonnet` compares all 7 scored Claude checkpoints
  against the 7 Sonnet checkpoints in `archive_iter8_replay_sonnet/` and `archive_seeds345_sonnet_live/`. It returns True.
- **Untouched checkpoints.** The 14 non-agent checkpoints and agent s3–5 are md5-identical before and after the array
  (`results/md5/opus_s012_{before,after}.md5`).
- **Manifest.** `results/final_runs.json` notes record `agent_model=claude-opus-5-5; replayed_decisions=0; job=<id>` for
  every agent run: 2344465 for s0–2 and c05, 2344426 for s3–5.
- **All scored Claude agent checkpoints are now live Opus.** For s0–5 and c05 s0, the checkpoint, decision log and run JSON
  come from the same live run.

**Pre-declared rule (kept).** The three new seeds entered the manifest as `primary: true` regardless of their loss. They
were not rerun on loss, no seed was dropped, and the new seeds were not compared with the old ones to decide what to keep.

**New per-seed decisions.** Every decision not listed was `continue`. No probe, rollback or wd/clip change was made.

| seed | GPU | 3% | decay moves | end (p = 1.0) | val |
|---|---|---|---|---|---|
| 0 | A100 | `set_lr` 1.2e-3 | 10%: decay at 60%, linear, floor 0 | EMA β 0.99 | 3.87049 |
| 1 | H200 | `set_lr` 1.2e-3 + decay at 75% (compound) | 30%: moved to 65%, linear, floor 0 | EMA β 0.99 | 3.87037 |
| 2 | A100 | `set_lr` **1.5e-3** | 10%: decay at 70%; 50%: moved to 60%, linear, floor 0 | EMA β 0.99 | 3.89104 |
| c05 | H200 | (5%) decay at 75%, floor 0.02 | 40%: moved to 65%; 50%: decay "now" (floor 0.02) | EMA | 3.88782 |

- The behaviour matches iteration 10: an LR raise at 3%, a linear decay to floor 0 from 60–75%, and EMA β 0.99 at the end.
- Seed 2 is the first Opus seed to choose peak LR 1.5e-3, the same peak LR as the static recipe. It is also the only seed
  that is worse than static.
- **Non-default fraction.** 18 of 66 primary decisions (0.273) were non-default; iteration 10 had 17/66. c05 made 4 of 19.

**Validation-split statistics, n = 6, all live Opus** (`results/analysis.json`; other − agent, so > 0 means the agent is
lower):

| comparison | s0, s1, s2, s3, s4, s5 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0379, +0.0325, +0.0180, +0.0327, +0.0347, +0.0460 | **+0.0336** | [+0.024, +0.043] | 3e-4 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0088, +0.0128, −0.0016, +0.0085, +0.0053, +0.0107 | **+0.0074** | [+0.002, +0.013] | 0.016 |

- **Against iteration 10.** The gain over static fell from +0.0091 to +0.0074, and the gain over frozen from +0.0353 to
  +0.0336.
- **Seeds.** The agent beats static on 5 of 6 seeds (s2 by −0.0016) and frozen on 6 of 6.
- **Size of the change.** The iteration-10 Opus draws of s0–2 had val 3.87588 / 3.86946 / 3.87675, archived. The new draws
  differ by −0.005, +0.001 and +0.014. This is the run-to-run plus agent-sampling variance described in T16/T21.
- **Not rerun away.** The drop is reported as observed. Held-out test numbers come only from the external scorer.
- The iteration-10 section below keeps its original per-seed table for s0–2, but those three trajectories and their
  numbers are **superseded** by this section. Its s3–5 rows are still current.

## Main result: live Claude Opus 5.5, 6 paired seeds (iteration 10, s0–2 superseded by iteration 11 above; preflight job 2344425, array 2344426)

This section is the agent's **main result**. Everything further down (iteration 8 and earlier) used `claude-sonnet-5-5`.
Those sections are kept as **variants**:
- **Iteration 8** is a **replay variant (Sonnet)**: decisions 0–9 were re-issued from an iteration-6 log.
- **Sonnet live seeds 3–5** (rejected attempt, commit 46349cd) and **iterations 1–6** form a **model-comparison variant**.

Two user methodology rules apply:
- **T18:** the primary arm calls Claude live at every decision. There is no replay and no choosing among sampled runs.
- **T19:** every Claude agent arm uses `claude-opus-5-5`.

**Held-out test numbers come only from the external scorer and are authoritative.** The numbers below are on the
agent-visible validation split.

**What ran.**
- **Preflight.** Job 2344425 (`scripts/check_opus.sbatch`) made a one-token `claude -p --model claude-opus-5-5` call on
  compute node j005-ds. It succeeded, and the CLI reported `canonicalModel: claude-opus-5-5`.
- **Main array.** Array 2344426 (`scripts/run_opus_live.sbatch`, run list `scripts/runs_opus_live.txt`) ran 7 tasks, and all
  7 COMPLETED on the first submission. There were no resubmissions, no CLI errors in `results/agent_raw/`, and no seeds were
  dropped.
  - `claude_agent` seeds 0–5. Each seed made 11 live decisions, at 3%, every 10% from 10% to 90%, and at the end of budget
    (p = 1.0).
  - `claude_c05` seed 0, with 19 decisions.
- **Flags.** The flags are exactly those of the attempt-1 live runs (`--cadence 0.1 --extra_decision_fracs 0.03,1.0
  --final_review --final_at_end --ema_extra_betas 0.99,0.995 --lr_prior --probe_min_frac 0.08 --uw_fix`), plus
  `--model claude-opus-5-5`. The transferred start recipe was used, and no `--replay_decisions`.
- **Code change.** The only change is the default of `--model` in `src/harness.py`, which is now `claude-opus-5-5`.
- **GPUs.** A100 80GB PCIe for s0, s1, s3, s5 and c05; H200 for s2 and s4. Wall time was 20–46 min per task.
- **Agent latency.** Opus took 88–98 s of agent wall time per seed, across 11 decisions. All Opus calls together
  (`agent_raw`) cost $8.79 of API usage.
- **Provenance check** (`src/opus_live_report.py` → `results/opus_live_report.json`). All 66 primary decision lines have
  `agent_backend: "claude_cli"` and `model: "claude-opus-5-5"`, and none has `replayed: true`. Every run processed exactly
  300,023,808 tokens. The manifest notes record `agent_model` and `replayed_decisions=0` for every agent run.
- **Other arms reused, not retrained.** Frozen, static, rule and random do not call Claude, so they were not rerun.
  - Frozen and static seeds 3–5 come from attempt 1 (array 2344317, restored from commit 46349cd). Their checkpoint md5s
    equal `results/md5/seeds345_new.md5`, their mtimes predate that commit, and each processed 300,023,808 tokens.
  - All 14 non-agent checkpoints are md5-identical before and after this array (`results/md5/opus_live_{before,after}.md5`).
- **Pre-declared rule.** All 6 Opus seeds count as primary regardless of loss. Opus and Sonnet seeds were not compared to
  decide what to keep.

**Per-seed decisions.** Every decision not listed was `continue`. No `branch_probe`, rollback, or wd/clip/batch/β2 change
was made. At the end decision, every seed ran the free `ema_eval`/`avg_eval` tools.

| seed | GPU | 3% | decay move | end (p = 1.0) | final recipe |
|---|---|---|---|---|---|
| 0 | A100 | `set_lr` 1.2e-3 | 10%: decay at 75%, linear, floor 0 | EMA β 0.99 | 1.2e-3, decay 75%→0 |
| 1 | A100 | `set_lr` 1.2e-3 | 10%: decay at 72%, linear, floor 0 | EMA β 0.99 | 1.2e-3, decay 72%→0 |
| 2 | H200 | `set_lr` 1.2e-3 + decay at 70% (compound) | 30%: moved to 60%, linear, floor 0 | EMA β 0.99 | 1.2e-3, decay 60%→0 |
| 3 | A100 | `set_lr` 1.0e-3 | 10%: decay at 60%, linear, floor 0 | EMA β 0.99 | 1.0e-3, decay 60%→0 |
| 4 | H200 | `set_lr` 1.0e-3 | 10%: decay at 60%, linear, floor 0.02 | EMA β 0.99 | 1.0e-3, decay 60%→0.02 |
| 5 | A100 | `set_lr` 1.2e-3 + decay at 60% (compound) | (none later) | EMA β 0.99 | 1.2e-3, decay 60%→0 |

- **Consistency.** Opus behaved more consistently than live Sonnet:
  - every seed chose a linear decay;
  - the decay floor was 0 on five seeds and 0.02 on s4;
  - the decay started between 60% and 75%;
  - every seed fixed its decay by the 30% decision at the latest.

  Live Sonnet seed 5 instead chose a cosine decay with floor 0.05 at 20%.
- **LR.** No Opus seed revisited the LR after 3%.
- **End decision.** Every seed picked EMA β 0.99, which was the best candidate on the final validation split for all six
  seeds. It beat the last weights by 0.0015–0.0041 and EMA β 0.98 by 0.0001–0.0026.
- **Non-default fraction.** 17 of 66 decisions (0.258) were non-default. Seed 5 issued its LR and decay ops as one compound
  decision, so it has 2 non-default decisions instead of 3.
- **`claude_c05` (Opus, 5% cadence, 1 seed).**
  - At 5% it moved the decay to 65% (floor 0.02). It never raised the LR, so it stayed at 6e-4.
  - At 55% it restarted the decay "now" (floor 0.02).
  - It kept the last weights.
  - It made 2 of 19 decisions non-default, and its val was 3.88471.

**Validation-split paired comparison** (`results/analysis.json`, n = 6 paired seeds; other − agent, so > 0 means the agent is lower):

*(Iteration-10 numbers, superseded for s0–2; current n = 6 statistics are in the Iteration 11 section above.)*

| comparison | s0, s1, s2, s3, s4, s5 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0325, +0.0334, +0.0323, +0.0327, +0.0347, +0.0460 | **+0.0353** | [+0.030, +0.041] | 2e-5 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0034, +0.0137, +0.0127, +0.0085, +0.0053, +0.0107 | **+0.0091** | [+0.005, +0.013] | 0.003 |

- **Static and frozen.** The Opus agent is below the static recipe on **6 of 6** seeds, and below frozen on 6 of 6.
- **Agent val per seed.** 3.87588 / 3.86946 / 3.87675 / 3.87862 / 3.88164 / 3.86591.
- **Compared with the parent.** The gain over static is smaller than the replayed-Sonnet iteration-8 figure of +0.0166 on
  s0–2. It is similar to the live Sonnet seeds 3–5, which gave +0.0078 on validation. This fits whiteboard note T21: the
  replayed and tuned seeds overstated the gain.
- **Spread.** The spread across seeds is smaller than for live Sonnet, and the CI excludes 0.
- **Sources of the gain.** The gain over frozen comes from the LR increase at 3% and the earlier, longer decay. The gain
  over static is about 0.009 on validation. The scorer's held-out test numbers decide both.

**Model-comparison variant (Sonnet, validation only, from archives).** These numbers are for comparison and were not used
to choose anything.
- **Iteration 8 replay variant** (`results/archive_iter8_replay_sonnet/`, s0–2): +0.0166 vs static and +0.0394 vs frozen.
- **Live Sonnet seeds 3–5** (`results/archive_seeds345_sonnet_live/`): +0.0140, +0.0107 and −0.0012 vs static (mean
  +0.0078), and +0.0375 vs frozen.

> **Iteration 8 — replay variant (Sonnet), not the agent's main result** (T18). Replay of iteration 6 with a live end-of-budget finalization. The three primary
> `claude_agent` seeds were rerun (Slurm jobs 2344251 = s0, 2344252 = s1/s2) with `--replay_decisions results/archive_iter6_agent`.
> - **Replayed, not live: decisions 0–9 (3%, 10%, …, 90%).** These were **not** new LLM calls. Each re-issues the response that
>   `claude-sonnet-5-5` returned through the Claude CLI for the same decision index in iteration-6 job 2343684 (ops, hypothesis,
>   rationale). The decision lines keep that run's `agent_backend: "claude_cli"`, `model`, `agent_tokens`, `wall_clock_s` and
>   `rationale`, and are marked `replayed: true`, `replay_source`, `replay_job: 2343684`.
> - **Live: only decision 10.** It is a real `claude -p` call at p = 1.0, after the last training step (`--final_at_end`), and
>   only `set_final_weights` takes effect there. The agent can pick among EMA β = 0.98 / 0.99 / 0.995 (`--ema_extra_betas
>   0.99,0.995`), the last weights, and averages with earlier snapshots.
> - Iteration 6's 97% decision was dropped. Iteration-6 artifacts are in `results/archive_iter6_agent/` and iteration-8 logs in
>   `results/archive_iter8_agent/`. Non-agent artifacts are md5-identical before and after the run.
> - The pre-declared rule was met (validation vs static +0.0166 > +0.0140; 2/3 seeds lower than iteration 6; 9/33 non-default),
>   so these became the iteration-8 primary checkpoints. Under the user rules T18/T19 they are now only a replay variant; the
>   checkpoints are archived in `results/archive_iter8_replay_sonnet/`. Section 5.000 has the fidelity caveat: training is not bit-reproducible,
>   so most of the per-seed change against iteration 6 is trajectory noise, not the finalization.
>
> **Iteration 6.** The three primary `claude_agent` seeds were rerun once more (Slurm array 2343684) with
> one agent-only fix on top of iteration 5. The `update_to_weight_ratio_since_last_decision` field in the agent's state
> report had been **always 0.0** in every earlier iteration. The harness took the decision snapshot before building the
> report, then compared the current weights with that same snapshot. The new flag `--uw_fix` (default off, which keeps the
> old behaviour) measures the change against the weights at the previous decision (step 0 at the first decision). It
> reports the segment's step count, mean LR and per-step normalisations, and adds one neutral field note to the prompt.
> Everything else is identical to iteration 5. The iteration-5 agent artifacts are in `results/archive_iter5_agent/`, and the
> non-agent checkpoints have identical md5 sums before and after the run. The pre-declared acceptance rule (keep only if the
> validation mean vs static is ≥ +0.0116) was met: +0.0140. See Sections 5.00 and 8.
>
> **Iteration 5.** The three primary `claude_agent` seeds were rerun once more (Slurm array 2343620) with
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
> **Current state (iteration 19; supersedes the historical summary below).** Live `claude-opus-5-5` at all 66 decisions,
> with paired cooldown-optimizer evidence from tuning seeds (`--cooldown_opt_prior`). 6/6 seeds raised AdamW β2 to 0.99 at
> 60%, and 4/6 also doubled the batch.
> - Validation, agent vs the best static arm (2e-3): +0.0448 [0.029, 0.060], 6/6 seeds. vs frozen: +0.097.
> - The lever (β2 in the cooldown) is a recipe property that a static recipe could also adopt; that static arm was not run.
> - The held-out test result from the scorer is authoritative.
> - Details are in the Iteration 19 section at the top of this file.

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
- (Updated in iteration 12.) The static arm is now a 3-point full-budget peak-LR sweep of AdamW-WSD (1.0e-3, 1.5e-3,
  2.0e-3; 6 seeds each). The best on validation is 2.0e-3. It was ahead of the iteration-12 agent by 0.018 on 5/6 seeds.
  In iteration 17 (step-0 decision) the agent picks exactly the static-2e-3 schedule plus EMA, and the val gap is −0.0014
  [−0.022, +0.019], which is within run-to-run noise. The decay fraction
  and floor were not swept, the LR sweep does not bracket the optimum on the high side, and Muon/Lion statics were not run.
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
| Model | `claude-opus-5-5` via `claude -p --output-format json` (iteration 10, main result); iterations 1–8 used `claude-sonnet-5-5` (variants) | same |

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

Iterations 1–8 used Sonnet for latency (training stalls while the agent thinks). Under the user rule T19 every reported
Claude arm now uses Opus 5.5; Opus took about 8–9 s per decision, about 90 s per run. Every raw CLI response, with usage and cost,
is saved in `results/agent_raw/`.

### Arms
| Arm | Type | Seeds | Start recipe |
|---|---|---|---|
| claude_agent (primary, live Opus 5.5) | agent | 0–5 | transferred: peak LR 6e-4, wd 0.1, clip 1, decay last 10% to 0.1× |
| frozen (paired_with claude_agent) | frozen | 0–5 | transferred; every decision = continue |
| adamw_wsd_lr1.5e-3 | static | 0–5 | peak LR 1.5e-3, wd 0.1, clip 1, linear decay over last 40% to 0 |
| rule | rule | 0 | transferred; plateau → LR×0.7, spike → rollback + LR×0.5, decay at 60%, EMA finish if better |
| random | random | 0 | transferred; random action with p=0.5 at each decision |
| claude_c05 (live Opus 5.5) | agent (non-primary) | 0 | transferred; 5% cadence |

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

### 5.000 Iteration 8 — replay variant (Sonnet; superseded as primary by the live Opus run above): iteration-6 decisions replayed, live end-of-budget finalization (jobs 2344251, 2344252)
**Design.** This iteration holds the trajectory decisions fixed and changes only the finalization. Attempt 7b had shown
that a full live rerun resamples the trajectory, and that the noise (about 0.01) hides a finalization gain of about 0.001–0.002.
- **Finalization code.** Ported verbatim from the rejected attempt 7b (commit 01290898): `--final_at_end`, `--ema_extra_betas`,
  `beta` in `set_final_weights`/`final_state`, the end-snapshot exclusion for `avg_last_k`, and the post-loop guard.
- **Replay mechanism (`--replay_decisions`, new).**
  - For decision indices 0–9, the Claude controller makes no CLI call. It returns the parsed iteration-6 response for that
    index and appends the same memory entry the live agent would have had. The val in that entry is this run's own value.
  - `load_replay` cross-checks the decision log against `agent_raw`: same count, same ops and hypothesis, every entry a
    tool-free `claude_cli` decision. It reads the job id from `job.json`.
  - The harness checks `tokens_seen` exactly against the iteration-6 log.
  - Any mismatch stops the run; there is no fallback.
- **Hardware.** Matched to iteration 6: s0 on j005-ds (A100 80GB PCIe; the job was restricted to j004-ds/j005-ds), s1/s2 on o001
  (H200). Compile, TF32 and dtype settings are unchanged.
- **Smoke test.** Job 2344250 (400 steps, code path only) passed. Its outputs were deleted.

**Provenance (stated openly).**
- The ops at 3% (`set_lr` 1.2e-3) and 40% (`start_decay` at 60%/65%/60%, linear, floor 0.02) were chosen by Claude in
  iteration 6. Here they were re-issued from the log.
- 30 of the 33 decision lines are replays of iteration-6 CLI decisions. The 3 end-of-budget lines are new live CLI decisions
  (`replayed: false`).
- The scorer's non-default count (9/33) therefore includes 6 replayed decisions (`set_lr`, `start_decay`) and 3 live ones.

**Fidelity** (val on the decision split at each replayed decision, iteration 8 vs iteration 6; `results/replay_report.json`):

| seed | GPU (both runs) | abs diff at 3% / 10% / 50% / 90% | max abs diff (decisions 0–9) | diff at 90% | train-loss abs diff mean / max |
|---|---|---|---|---|---|
| 0 | A100 80GB PCIe | 0.0025 / 0.0121 / 0.0025 / 0.0054 | 0.0121 | **0.0054 (drift)** | 0.0063 / 0.068 |
| 1 | H200 | 0.0053 / 0.0113 / 0.0032 / 0.0022 | 0.0113 | 0.0022 | 0.0052 / 0.071 |
| 2 | H200 | 0.0054 / 0.0184 / 0.0072 / 0.0031 | 0.0184 | **0.0031 (drift)** | 0.0060 / 0.062 |

- **Drift.** By the pre-declared 0.003 threshold at 90%, seeds 0 and 2 drifted. Seed 1 did not.
- **Not reproducible even before any op.** The trajectories already differ at the 3% decision, before any agent op is applied.
  Iteration 5, iteration 6 and attempt 7b also differ there by 0.002–0.005 for the same seed, recipe and GPU type.
- **Cause.** GPU/`torch.compile` training is not bit-reproducible here. Replaying the decisions on matched hardware keeps the
  same *recipe trajectory* (identical ops at identical token counts), but not the same weights.

**End-of-budget decision** (live; p = 1.000 at exactly 300,023,808 tokens). The evidence is on the decision split `tr.vb`, as
shown to the agent. Candidates on `vb_final` were evaluated after the run and never shown to the agent.

| seed | last | EMA 0.98 | EMA 0.99 | EMA 0.995 | avg_prev_1 | avg_prev_2 | chosen |
|---|---|---|---|---|---|---|---|
| 0, decision split | 3.8518 | 3.8512 | **3.8497** | 3.8553 | 3.8649 | 3.8720 | `ema`, β 0.99 |
| 0, `vb_final` | 3.87293 | 3.87197 | **3.87057** | 3.87627 | 3.88577 | 3.89313 | |
| 1, decision split | 3.8491 | 3.8478 | **3.8464** | 3.8530 | 3.8636 | 3.8721 | `ema`, β 0.99 |
| 1, `vb_final` | 3.87022 | 3.86897 | **3.86754** | 3.87413 | 3.88435 | 3.89354 | |
| 2, decision split | 3.8457 | 3.8451 | **3.8439** | 3.8495 | 3.8585 | 3.8662 | `ema`, β 0.99 |
| 2, `vb_final` | 3.86639 | 3.86545 | **3.86405** | 3.86932 | 3.87880 | 3.88648 | |

- **Choice.** Every seed chose EMA β = 0.99, the best candidate on both splits. No other ops were issued, so none had to be
  ignored.
- **Effect within each run.** On `vb_final`, the choice was −0.0014 against iteration 6's choice (EMA 0.98) on every seed, and
  −0.0023 to −0.0027 against the last weights. This is the effect attributable to the change, and it reproduces attempt 7b.

**Validation-split paired comparison** (`results/analysis.json`; n = 3; other − agent, > 0 means the agent is lower; not the held-out test):

| comparison | s0, s1, s2 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0378, +0.0354, +0.0450 | +0.0394 | [+0.027, +0.052] | 0.005 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0088, +0.0156, +0.0254 | +0.0166 | [−0.004, +0.037] | 0.075 |

- **Agent val per seed:** 3.87057 / 3.86754 / 3.86405. Iteration 6 had 3.8684 / 3.87076 / 3.87081, so the changes are
  +0.0022 / −0.0032 / −0.0068.
- **Acceptance (pre-declared rule): KEEP.** Validation mean vs static is +0.0166 > +0.0140. Seeds 1 and 2 have a lower
  `vb_final` val than iteration 6 (2/3). The non-default fraction is 9/33. Both runs (s0 on j005-ds, s1/s2 on o001) used the
  iteration-6 hardware. No seeds were mixed or selected.
- **Honest attribution.**
  - Only about 0.0014 per seed comes from the finalization change; that much is measured within each run.
  - The rest of the per-seed change (+0.004, −0.002, −0.005 beyond it) is drift in the replayed trajectory, the same kind of
    noise seen between earlier reruns.
  - s0's trajectory came out about 0.004 worse than iteration 6, and s2's about 0.005 better.
  - So the +0.0026 rise of the mean over iteration 6 is mostly a favourable draw. The CI vs static now includes 0 because the
    seed spread grew.
- The held-out test scores from the external scorer are authoritative.

### 5.00 Iteration 6 (archived in `results/archive_iter6_agent/`, 3 seeds × 11 decisions, job 2343684)
**Bug.** In the decision loop, `tr.snapshot(di)` runs before `tr.report(...)`. `report()` computed the update/weight
ratios against `self.snapshots[-1]`, which is the snapshot just taken, so every reported ratio was 0.0. Seed 2 of
iteration 5 noticed this ("look like rounding or a logging artefact"). The one in-run signal that bears directly on the
effective step size had therefore carried no information in any iteration.

**Fix (`--uw_fix`, agent only, default off).**
- The harness stores the 5 reported tensors (`wte`, `blocks.0.attn.qkv`, `blocks.5.mlp.fc`, `blocks.11.attn.proj`,
  `lm_head`) at step 0 and again after each decision's ops are applied. A rollback would therefore be reflected; with no
  rollback this equals the previous decision's snapshot.
- The report gives `reference`, `segment_main_steps` and `segment_mean_lr`. For each tensor it gives `total_rel_change` =
  ‖W_now − W_prev‖/‖W_now‖, plus `total_over_sqrt_steps` and `total_over_steps`, at 3 significant figures.
- The prompt gets one neutral FIELD NOTE. It describes the field and says it can be compared across tensors and decisions as
  a gauge of effective step size. It also says per-step ratios around 1e-3 are commonly cited for AdamW pretraining, as a
  heuristic and not a target.
- The `--lr_prior` block, `--probe_min_frac 0.08`, `--extra_decision_fracs 0.03,0.97`, `--final_review`, the action
  space, the model (`claude-sonnet-5-5`) and the budget are unchanged.

**What ran.** All 3 tasks COMPLETED: s0 on an A100-80GB PCIe (40.6 min), s1 and s2 on an H200 (18.9 min). Every run
processed exactly 300,023,808 tokens in 9156 main steps, and there were no CLI errors.

| seed | non-default decisions (progress → action) |
|---|---|
| 0 | 3% `set_lr` 1.2e-3; 40% `start_decay` at 60% (linear, floor 0.02); 97% `set_final_weights` ema |
| 1 | 3% `set_lr` 1.2e-3; 40% `start_decay` at 65% (linear, floor 0.02); 97% `set_final_weights` ema |
| 2 | 3% `set_lr` 1.2e-3; 40% `start_decay` at 60% (linear, floor 0.02); 97% `set_final_weights` ema |

- **What the agent saw.** The exact report values were not written to the decision logs of this run. A flag-gated
  `uw_report` field has now been added for future runs. The figures below come from the agent's own rationales. At 10%, all
  three seeds cite "per-step update/weight ratios about 1e-3". At 20%, s1 and s2 cite about 6e-4 to 9e-4. At 30–50%,
  s1 and s2 cite about 4e-4 to 7e-4. s0 calls them "moderate" and "steady" at 40% and 50%.
- **LR decisions.** The agent read the signal as "nothing suggests the LR is too high or the step size is badly wrong".
  It did **not** revisit the peak LR at 10%, 20% or later, and all of those decisions were "continue".
  - At 3%, every seed chose 1.2e-3 instead of iteration 5's 1.1e-3. At that decision the field measured the change since
    step 0, so it was non-zero. However, no decision-0 rationale mentions it, so this 0.1e-3 shift cannot be attributed to
    the fix. It may simply be sampling variation of the LLM.
- **Decay and finalization.** As in iteration 5, the decay moved to 60–65% at the 40% decision and EMA was chosen at 97%.
  EMA beat the current weights by 0.011–0.012 on the decision validation split. On the final validation set, EMA minus the
  last weights was −0.0008 to −0.0011. No probes, rollbacks, or wd/clip/batch/beta2 changes. **Non-default decisions: 9/33
  (0.27)**, unchanged.

Validation-split paired comparison (`results/analysis.json`; n = 3; other − agent, > 0 means the agent is lower; not the held-out test):

| comparison | s0, s1, s2 | mean | 95% t-CI | p |
|---|---|---|---|---|
| vs frozen | +0.0400, +0.0321, +0.0382 | +0.0368 | [+0.027, +0.047] | 0.004 |
| vs static `adamw_wsd_lr1.5e-3` | +0.0109, +0.0124, +0.0186 | +0.0140 | [+0.004, +0.024] | 0.027 |

- **Compared with iteration 5** (vs static +0.0115/+0.0085/+0.0147, mean +0.0116): s0 moved by −0.0006, and s1 and s2 by
  +0.0039 each. Per seed, the agent's validation loss went from 3.8678/3.8747/3.8747 to 3.8684/3.8708/3.8708.
- **Acceptance.** The rule was pre-declared: keep only if the mean is ≥ +0.0116. It is met, so the iteration-6 artifacts
  are the primary state.
- **Caveat on the cause.** The change in the agent's behaviour is a single step from 1.1e-3 to 1.2e-3 at 3%. The difference
  between iterations (+0.0024 on average) is within the seed-to-seed spread. So the gain should not be credited to the
  ratio signal itself. What the fix shows is that the agent's caution about the LR after 3% does not come from missing
  evidence: once it sees real ratios, it judges the step size adequate and keeps it.
- The held-out test scores from the external scorer are authoritative.

### 5.0 Iteration 5 (archived in `results/archive_iter5_agent/`, 3 seeds × 11 decisions, job 2343620)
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
- **Static baseline only partly tuned (iteration 12).** Peak LR was swept at the full budget (1.0e-3 / 1.5e-3 / 2.0e-3 ×
  6 seeds). The decay fraction (fixed at 60%) and the floor (fixed at 0) were not swept, and Muon/Lion statics were not run.
  The best LR is the edge of the sweep (2.0e-3), so the optimum may be higher and the static arm may be stronger still.
  The LR response is non-monotone (1.5e-3 is worst on every seed), and no cause was found.
- **Few seeds for the controls.** n = 6 for agent, frozen and static (iteration 10), and n = 1 for rule, random and the 5% variant. Effects
  smaller than the seed-to-seed spread cannot be resolved.
- **Not run at 300M:**
  - the Llama-style transfer arm;
  - Muon and Lion statics;
  - the no-tools and stateless design variants.

  Attempt-1 versions of these exist only at 6.5M tokens (`results/archive_6M/`), which the idea says do not count.
- **Agent model.** The main result uses Opus 5.5 (one live sample per seed). Sonnet results are a model-comparison variant
  only; they were run on different (partly replayed) trajectories, so the Opus–Sonnet difference is not a controlled comparison.
- **Mixed hardware and reused controls.** Opus seeds ran on A100 or H200 as scheduled; frozen/static s3–5 ran on H200 in an
  earlier array. Training is not bit-reproducible (about 0.002–0.005 val noise at matched settings), which applies to every
  paired difference.
- **Opus `claude_c05`** never raised the LR (no `--lr_prior`, no 3% decision, as in its original design), so it is not
  comparable with the primary arm on LR behaviour.
- **Session time.** The 300M-token runs (about 46 min each) pushed the session past its 60-min limit.

## 8. Conclusions and next steps
**Iteration 12 (current scored state).** The static baseline is now a full-budget peak-LR sweep (1.0e-3, 1.5e-3, 2.0e-3
× 6 paired seeds, array 2344517). On validation the best static LR, 2.0e-3, beats the live Opus agent by 0.018 (CI
[−0.039, +0.003], agent worse on 5/6 seeds). The 1.0e-3 arm also edges out the agent (−0.006). The agent's earlier
+0.0074 "gain over best static" was a gain over the worst swept LR. The gain over frozen (+0.034, 6/6) is unchanged. So
the evidence supports "Claude repairs a mis-transferred recipe online", but not "Claude beats a tuned static recipe". The
scorer's held-out selection of the best static arm is authoritative. Next steps:
(1) Extend the static LR sweep upward (3e-3, 4e-3) to bracket the optimum, and sweep the decay fraction and floor.
(2) Correct the agent's LR prior. The 6.5M-token evidence it is given points in the wrong direction at 300M; full-budget
evidence would be needed instead, and it must come from tuning seeds that are disjoint from the scored ones.
(3) Investigate the non-monotone 1.0/1.5/2.0e-3 response.

**Iteration 11.** This is a provenance repair. The stale Sonnet-replay checkpoints of agent s0–2,
and the stale Sonnet c05 s0 checkpoint, were regenerated with fresh live Opus runs (array 2344465). Every scored Claude
checkpoint now matches its live Opus decision log and run JSON, and the md5s are verified. On validation, the n = 6
all-live-Opus arm is ahead of static by +0.0074 (CI [+0.002, +0.013], 5/6 seeds) and ahead of frozen by +0.0336 (6/6 seeds).
This is a little below iteration 10 (+0.0091 / +0.0353), which is consistent with draw-to-draw noise. It was reported, not
rerun.

**Iteration 10.** Run fully live with Claude Opus 5.5 on 6 paired seeds, the agent consistently raised the
peak LR at 3% (1.0–1.2e-3), set a linear decay from 60–75% to 0 (0.02 on one seed) by the 30% decision at the latest,
and chose EMA β 0.99 at the end of budget. On validation it is ahead of frozen on 6/6 seeds (+0.0353) and of the static
WSD recipe on 6/6 seeds (+0.0091, CI [+0.005, +0.013]). The gain over static is about half the replayed-Sonnet figure,
which confirms that the replay/tuned seeds overstated it. The held-out test scores from the scorer are authoritative.

**Iteration 8.** Re-issuing iteration 6's logged decisions and making only the end-of-budget finalization live works
mechanically, with hard provenance checks. Every seed chose EMA β = 0.99 at the true end of budget, the best candidate on both
validation splits, for −0.0014 per seed against EMA-0.98. However, the trajectory itself is not bit-reproducible on matched
hardware: val differs by 0.002–0.005 already at 3%, and by up to 0.005 at 90%. So comparisons with an earlier draw stay noisy
at about the 0.005 level. The pre-declared rule was met (+0.0166 vs static), but most of that rise is a favourable draw.
Next: to measure small finalization effects, compare within a run (as `final_candidates_val_final_split` does), or make
training deterministic for all arms.

**Iteration 6.** The update/weight-ratio field of the state report was always zero, and is now fixed (`--uw_fix`). The
agent did use the real signal. It cited per-step ratios of about 1e-3 at 10%, falling to 4e-4–7e-4 by 30–50%, and read
them as "no sign the LR is too high or wrong". It still did not revisit the LR after 3%. The 3% choice moved from 1.1e-3
to 1.2e-3 on every seed, but that cannot be attributed to the fix. On validation, the agent is ahead of static on 3/3
seeds (mean +0.0140, up from +0.0116, which is within noise) and ahead of frozen on 3/3 (+0.0368). Next: the ratios
describe the step size as adequate rather than too small, so the remaining headroom more likely lies in the decay
length and the floor than in a larger LR. Future runs also log the exact ratios shown (`uw_report`).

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
