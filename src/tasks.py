"""Generalization study (post-AutoResearch): task registry.

A task fixes the FACTS of a training problem (architecture, data shards, validation/test splits, token budget, warmup, optional
pretrained initialisation) and the factual strings the frozen agent prompt needs to describe them. The agent design itself
(prompt template, information blocks, memory, tools, actions, cadence, compute accounting) is the one frozen at the AutoResearch
best commit 89febca and is NOT task-specific: only these factual fields are substituted.

`gpt2_fineweb` is the original study. With --task gpt2_fineweb (the default) every path, constant and prompt string is exactly the
one used before this file existed (checked byte-for-byte by src/gen_prompt_identity.py).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW = "datasets/fineweb10B_gpt2"

# factual strings of the original study (copied verbatim from src/controllers.py at 89febca)
GPT2_SETUP_TAIL = (", FineWeb, context 1024, 32 seqs x 1024 tokens per step, AdamW(beta1=0.9), bf16. Budget = 9156 steps worth of tokens (300M). "
                   "Warmup is 200 steps. The schedule is warmup -> constant peak LR -> decay (from decay_start, as a fraction of total budget) to "
                   "min_lr_ratio*peak at the end of the budget.")

TRANSFERRED_RECIPE = {"peak_lr": 0.0006, "wd": 0.1, "clip": 1.0, "decay_start": 0.9, "decay_shape": "linear", "min_lr_ratio": 0.1}

TASKS = {
    # ---- original AutoResearch task (unchanged) ----
    "gpt2_fineweb": dict(
        arch="gpt2_small", data_dir=FW, train=[f"{FW}/fineweb_train_{i:06d}.bin" for i in range(1, 11)],
        val=f"{FW}/splits/agent_val_000000.bin", test=f"{FW}/splits/heldout_test_000000.bin",
        budget_steps=9156, warmup=200, init=None, label="GPT-2 small (124M) on FineWeb, 300M tokens",
        model_text=None,  # None = legacy model string chosen from the arch (byte-identical)
        data_text="FineWeb", budget_text="300M", horizon_ratio_text="~33x shorter horizon",
        lr_practice_text=None),  # None = legacy paragraph (a) sentence
    # ---- 3a: modern architecture ----
    "llama_fineweb": dict(
        arch="llama_small", data_dir=FW, train=[f"{FW}/fineweb_train_{i:06d}.bin" for i in range(1, 11)],
        val=f"{FW}/splits/agent_val_000000.bin", test=f"{FW}/splits/heldout_test_000000.bin",
        budget_steps=9156, warmup=200, init=None,
        label="Llama-style decoder (~162M: 12L/768d, RoPE, RMSNorm, SwiGLU, QK-norm, no biases, untied embeddings) on FineWeb, 300M tokens",
        model_text="Llama-style decoder (~162M parameters incl. untied input/output embeddings; 12 layers, d=768, RoPE, RMSNorm, SwiGLU, "
                   "QK-norm, no biases)",
        data_text="FineWeb", budget_text="300M", horizon_ratio_text="~33x shorter horizon", lr_practice_text=None),
    # ---- 3b: different data ----
    "gpt2_edu": dict(
        arch="gpt2_small", data_dir="datasets/fineweb_edu_gpt2",
        train=[f"datasets/fineweb_edu_gpt2/edu_train_{i:06d}.bin" for i in range(3)],
        val="datasets/fineweb_edu_gpt2/edu_val.bin", test="datasets/fineweb_edu_gpt2/edu_test.bin",
        budget_steps=9156, warmup=200, init=None, label="GPT-2 small (124M) on FineWeb-Edu, 300M tokens",
        model_text=None, data_text="FineWeb-Edu (educational-quality filtered web text)", budget_text="300M",
        horizon_ratio_text="~33x shorter horizon", lr_practice_text=None),
    # ---- 3c: larger scale (GPT-2 medium) ----
    "gpt2m_fineweb": dict(
        arch="gpt2_medium", data_dir=FW, train=[f"{FW}/fineweb_train_{i:06d}.bin" for i in range(1, 11)],
        val=f"{FW}/splits/agent_val_000000.bin", test=f"{FW}/splits/heldout_test_000000.bin",
        budget_steps=6104, warmup=200, init=None, label="GPT-2 medium (355M) on FineWeb, 200M tokens",
        model_text="GPT-2 medium (355M, 24 layers, d=1024, LayerNorm/GELU)", data_text="FineWeb", budget_text="200M",
        horizon_ratio_text="~50x shorter horizon",
        lr_practice_text=("Common small-batch practice for 350M-parameter AdamW models trained for a few hundred million tokens uses "
                          "peak LRs of roughly 5e-4 to 2e-3; the right value for this run is not known.")),
    # ---- 3d: post-training (continued pretraining of a pretrained base LM on a code domain) ----
    "gpt2_code_cpt": dict(
        arch="gpt2_small_v50257", data_dir="datasets/codeparrot_gpt2",
        train=[f"datasets/codeparrot_gpt2/code_train_{i:06d}.bin" for i in range(2)],
        val="datasets/codeparrot_gpt2/code_val.bin", test="datasets/codeparrot_gpt2/code_test.bin",
        budget_steps=3052, warmup=200, init="datasets/models/gpt2_hf/model.safetensors",
        label="continued pretraining of pretrained GPT-2 small (124M, OpenAI base weights) on Python code (codeparrot-clean), 100M tokens",
        model_text="GPT-2 small (124M, LayerNorm/GELU) INITIALISED FROM THE PRETRAINED OPENAI GPT-2 BASE WEIGHTS (continued pretraining, "
                   "not from scratch)",
        data_text="Python source code (codeparrot-clean; the objective is held-out loss on Python code)", budget_text="100M",
        horizon_ratio_text="~100x shorter horizon, and this run starts from an already pretrained model",
        lr_practice_text=("For continued pretraining of an already pretrained model on a new domain, peak LRs at or below the "
                          "original pretraining LR are common practice, but there is no standard value; the right value for this run "
                          "is not known.")),
}


def get(name):
    t = dict(TASKS[name])
    t["name"] = name
    t["budget_tokens"] = t["budget_steps"] * 32 * 1024
    return t


def path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
