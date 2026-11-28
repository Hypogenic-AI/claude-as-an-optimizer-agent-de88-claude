# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/lm_eval_api.py` | Module that rebuilds a trained model from a final checkpoint and returns next-token logits | yes |
| `results/final_runs.json` | Manifest of every final run (arm, type, architecture, seed, checkpoint, token accounting, decision log) | yes |
| `results/ckpt/` | Directory holding the final checkpoint of every run listed in the manifest (git-ignored, keep these files until scoring is done) | yes |
| `results/decisions/` | Directory holding one JSONL decision log per controller run (agent, frozen, rule-based, random) | yes |

## Entry points

### `src/lm_eval_api.py`

Must define two top-level functions:

```python
def load_model(checkpoint_path: str, device: str) -> "torch.nn.Module":
    """Rebuild the model saved at checkpoint_path, move it to device, put it in eval mode, return it."""

def compute_logits(model: "torch.nn.Module", idx: "torch.LongTensor") -> "torch.Tensor":
    """Return next-token logits for every position of idx."""
```

- `checkpoint_path`: absolute path of the file named in the `checkpoint` field
  of `results/final_runs.json` (that field is workspace-relative).
- `device`: `"cpu"` or `"cuda"`. Both must work. The model must run with
  standard PyTorch ops on CPU (no hard dependency on CUDA-only kernels,
  `torch.compile`, FlexAttention, or distributed initialisation at load time).
  Any dtype is allowed; the returned logits are cast to float32 by the caller.
- `idx`: `torch.long` tensor of shape `(B, T)` with GPT-2 token IDs in
  `[0, 50257)`, `1 <= B <= 8`, `T = 1024`, on `device`.
- Returns: float tensor of shape `(B, T, V)` with `V >= 50257`. `logits[b, t]`
  is the unnormalised next-token distribution after reading `idx[b, :t+1]`.
  All `V` entries take part in the softmax (include padded-vocab entries and
  any logit soft-capping exactly as used in training).
- The model must be strictly causal: `logits[:, t]` may depend only on
  `idx[:, :t+1]`.
- No side effects. No file or network I/O inside `compute_logits`.
  Deterministic given inputs. Called under `torch.no_grad()`.
- The module must be importable via `importlib.util` without command-line
  args and without starting training. It may import other files under `src/`
  (the `src/` directory is put on `sys.path` before import).
- One `src/lm_eval_api.py` must load the checkpoints of every architecture you
  list (dispatch on metadata stored inside the checkpoint, e.g. an `arch` or
  config dict).

### `results/final_runs.json`

```json
{
  "runs": [
    {
      "arm": "claude_agent",
      "arm_type": "agent",
      "primary": true,
      "arch": "gpt2_small",
      "seed": 0,
      "checkpoint": "results/ckpt/claude_agent_gpt2_small_s0.pt",
      "token_budget": 1000000000,
      "tokens_processed_total": 999817216,
      "decision_log": "results/decisions/claude_agent_gpt2_small_s0.jsonl",
      "paired_with": null,
      "val_loss": 3.40,
      "notes": "free text"
    }
  ]
}
```

Field rules (one object per final run, i.e. per arm x architecture x seed):

- `arm` (str): arm name. Every seed of the same arm uses the same name.
- `arm_type` (str): one of `"agent"` (Claude controller), `"frozen"` (same
  harness and start as the agent, every decision replaced by "continue the
  planned recipe"), `"static"` (a static recipe tuned at the full budget, e.g.
  AdamW-cosine, AdamW-WSD, Muon, Lion), `"rule"` (rule-based controller),
  `"random"` (random controller), `"other"`.
- `primary` (bool): `true` on the runs of exactly ONE agent arm per
  architecture. This is the main, pre-declared agent configuration; agent
  design-space variants are additional `"agent"` arms with `primary: false`.
- `arch` (str): `"gpt2_small"` for the GPT-2 small (124M-class) study, which
  is required. Use another label (e.g. `"llama_small"`, `"llama_medium"`)
  for the Llama-style transfer runs.
- `seed` (int): the paired seed. Arms that are compared must share seeds
  (same seed = same init and same data order), and at least 3 seeds are
  expected for the primary agent, the frozen arm and every static arm.
- `checkpoint` (str): path to the final weights that represent this run at the
  end of its budget (for the agent this is whatever it chose to finish with,
  e.g. a rolled-back, branched or averaged checkpoint).
- `token_budget` (int): the run's total token budget. It must be the same for
  every run of one architecture.
- `tokens_processed_total` (int): every training token processed by this run,
  including probes, branches, rolled-back and discarded work. Forward-only
  validation evaluations are not counted.
- `decision_log` (str or null): path to the decision log. Required for
  `agent`, `frozen`, `rule` and `random` arms; `null` for `static` arms.
- `paired_with` (str or null): for a `frozen` arm, the name of the agent arm
  it ablates. If there is more than one frozen arm for an architecture, the
  one paired with the primary agent arm must name it here.
- `val_loss` (float): final loss on the agent-visible validation split.
- Extra keys are allowed and ignored.

### `results/decisions/<run>.jsonl`

One JSON object per line, one line per decision point, in order:

```json
{"decision_index": 0, "tokens_seen": 100000000, "action": "continue", "action_args": {}, "tools_used": ["branch_probe"], "agent_backend": "claude_cli", "model": "claude-opus-5-5", "agent_tokens": 12345, "wall_clock_s": 41.2, "rationale": "free text"}
```

- `action` (str): exactly `"continue"` when the planned recipe is kept
  unchanged; any other string names the action taken (e.g. `"set_lr"`,
  `"start_decay"`, `"rollback"`, `"switch_optimizer"`, `"average_ckpts"`,
  `"compound"`, `"stop"`).
- `action_args` (object): the arguments of the action.
- `tools_used` (list of str): evidence-gathering tools invoked before this
  decision (e.g. `"branch_probe"`, `"ckpt_average_eval"`, `"ema_eval"`);
  empty list if none.
- `agent_backend` (str): `"claude_cli"` for decisions actually returned by
  the Claude Code CLI (`claude -p --output-format json ...`); `"frozen"`,
  `"rule"` or `"random"` for the other controllers.
- `model`, `agent_tokens`, `wall_clock_s`, `rationale`: provenance and cost;
  extra keys are allowed.

## Invocation

The scorer puts `src/` on `sys.path`, imports `src/lm_eval_api.py` with
`importlib.util`, and for each relevant run in `results/final_runs.json`
calls `load_model(run["checkpoint"], device)` once, then calls
`compute_logits(model, idx)` repeatedly on `(B, 1024)` batches of GPT-2 token
IDs, computing the cross-entropy itself from the returned logits. It also
reads the manifest fields and the decision logs listed above.

## What is measured (context only — do not tune)

- **gain_over_best_static** (direction: max, mean paired per-seed held-out
  test loss of the best tuned static recipe minus that of the primary Claude
  agent, GPT-2 small, nats/token).
- **gain_over_frozen** (direction: max, mean paired per-seed held-out test
  loss of the frozen-agent arm minus that of the primary Claude agent, GPT-2
  small, nats/token).
- **agent_nondefault_action_fraction** (direction: max, fraction of the
  primary agent's Claude-CLI decisions that are not `"continue"`).
- **compute_budget_ratio** (direction: min, largest `tokens_processed_total`
  among the compared runs divided by the shared token budget).
- **min_token_budget** (direction: max, smallest training-token budget among
  the compared GPT-2-small runs; a static or frozen run that processed fewer
  tokens than its declared budget counts at the number actually processed).
- Compared GPT-2-small runs must be GPT-2-small-sized models (124M-class)
  with matching parameter counts.

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
