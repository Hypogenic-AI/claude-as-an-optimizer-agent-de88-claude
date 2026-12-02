"""Pure-PyTorch decoder LMs: GPT-2 small (learned pos-emb, LayerNorm, GELU, biases)
and a Llama-style decoder (RoPE, RMSNorm, SwiGLU, no biases, QK-norm).
Uses only standard ops (scaled_dot_product_attention), so it runs on CPU or CUDA."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = {
    "gpt2_small": dict(kind="gpt2", n_layer=12, n_head=12, n_embd=768, vocab_size=50304, block_size=1024),
    "llama_small": dict(kind="llama", n_layer=12, n_head=12, n_embd=768, vocab_size=50304, block_size=1024,
                        mlp_hidden=2048, qk_norm=True),
    # generalization study (src/tasks.py): GPT-2 medium (3c) and GPT-2 small with the unpadded 50257 vocab of the OpenAI
    # checkpoint (3d, continued pretraining from the pretrained base weights)
    "gpt2_medium": dict(kind="gpt2", n_layer=24, n_head=16, n_embd=1024, vocab_size=50304, block_size=1024),
    "gpt2_small_v50257": dict(kind="gpt2", n_layer=12, n_head=12, n_embd=768, vocab_size=50257, block_size=1024),
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(T, hd, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: B,H,T,hd
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2).type_as(x)


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.nh = cfg["n_embd"], cfg["n_head"]
        self.llama = cfg["kind"] == "llama"
        bias = not self.llama
        self.qkv = nn.Linear(d, 3 * d, bias=bias)
        self.proj = nn.Linear(d, d, bias=bias)
        self.proj.SCALE_INIT = True
        self.qk_norm = self.llama and cfg.get("qk_norm", False)
        if self.qk_norm:
            hd = d // self.nh
            self.qn, self.kn = RMSNorm(hd), RMSNorm(hd)

    def forward(self, x, rope=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.nh, C // self.nh).transpose(1, 2) for t in (q, k, v)]
        if self.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["n_embd"]
        self.llama = cfg["kind"] == "llama"
        if self.llama:
            h = cfg["mlp_hidden"]
            self.gate = nn.Linear(d, h, bias=False)
            self.up = nn.Linear(d, h, bias=False)
            self.down = nn.Linear(h, d, bias=False)
            self.down.SCALE_INIT = True
        else:
            self.fc = nn.Linear(d, 4 * d)
            self.proj = nn.Linear(4 * d, d)
            self.proj.SCALE_INIT = True

    def forward(self, x):
        if self.llama:
            return self.down(F.silu(self.gate(x)) * self.up(x))
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        Norm = (lambda d: RMSNorm(d)) if cfg["kind"] == "llama" else (lambda d: nn.LayerNorm(d))
        self.ln1, self.ln2 = Norm(cfg["n_embd"]), Norm(cfg["n_embd"])
        self.attn, self.mlp = Attn(cfg), MLP(cfg)

    def forward(self, x, rope=None):
        x = x + self.attn(self.ln1(x), rope)
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["n_embd"]
        self.llama = cfg["kind"] == "llama"
        self.wte = nn.Embedding(cfg["vocab_size"], d)
        if not self.llama:
            self.wpe = nn.Embedding(cfg["block_size"], d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = RMSNorm(d) if self.llama else nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, cfg["vocab_size"], bias=False)
        if not self.llama:
            self.lm_head.weight = self.wte.weight  # GPT-2 weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02 * ((2 * self.cfg["n_layer"]) ** -0.5 if getattr(m, "SCALE_INIT", False) else 1.0)
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx)
        rope = None
        if self.llama:
            rope = rope_cache(T, self.cfg["n_embd"] // self.cfg["n_head"], idx.device)
        else:
            x = x + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, rope)
        return self.lm_head(self.ln_f(x))  # (B, T, V) logits, all V entries used in softmax


def build(arch):
    return LM(ARCHS[arch])


def load_hf_gpt2(model, path):
    """Copy OpenAI GPT-2 weights (HF `model.safetensors`, Conv1D layout) into an LM of kind gpt2 with vocab 50257.
    The safetensors file is parsed directly (8-byte header length, JSON header, raw little-endian tensors)."""
    import json, struct
    import numpy as np
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        raw = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            assert v["dtype"] == "F32", (k, v["dtype"])
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw[k.removeprefix("transformer.")] = torch.from_numpy(np.frombuffer(f.read(b - a), dtype="<f4").copy().reshape(v["shape"]))
    sd = {"wte.weight": raw["wte.weight"], "wpe.weight": raw["wpe.weight"], "ln_f.weight": raw["ln_f.weight"], "ln_f.bias": raw["ln_f.bias"]}
    for i in range(model.cfg["n_layer"]):
        h = f"h.{i}."
        m = {"ln1": "ln_1", "ln2": "ln_2"}
        for ours, theirs in m.items():
            sd[f"blocks.{i}.{ours}.weight"] = raw[h + theirs + ".weight"]; sd[f"blocks.{i}.{ours}.bias"] = raw[h + theirs + ".bias"]
        for ours, theirs in {"attn.qkv": "attn.c_attn", "attn.proj": "attn.c_proj", "mlp.fc": "mlp.c_fc", "mlp.proj": "mlp.c_proj"}.items():
            sd[f"blocks.{i}.{ours}.weight"] = raw[h + theirs + ".weight"].t().contiguous()  # Conv1D (in, out) -> Linear (out, in)
            sd[f"blocks.{i}.{ours}.bias"] = raw[h + theirs + ".bias"]
    sd["lm_head.weight"] = sd["wte.weight"]  # tied
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    return model
