"""Builds results/queue.json: the ordered list of all runs (pilots, controllers, static sweeps, follow-ups)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRANSFER = dict(peak_lr=6e-4, wd=0.1, clip=1.0, decay_start=0.9, decay_shape="linear", min_lr_ratio=0.0)
def wsd(lr): return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=0.6, decay_shape="linear", min_lr_ratio=0.0)
def cos(lr): return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=0.05, decay_shape="cosine", min_lr_ratio=0.1)
LRS = [1.5e-3, 3e-3, 6e-3]
def item(name, args): return dict(name=name, args=args)
def A(arm, typ, seed, rec, arch="gpt2_small", extra=""):
    return item(f"{arm}_{arch}_s{seed}", f"--arm {arm} --arm_type {typ} --arch {arch} --seed {seed} --recipe '{json.dumps(rec)}' {extra}")
Q = []
for lr in [6e-4, 1.5e-3, 3e-3, 6e-3]:
    Q.append(item(f"pilot_lr{lr:g}", f"--arm pilot_lr{lr:g} --arm_type other --seed 100 --budget_steps 100 --out_dir results/pilot --recipe '{json.dumps(wsd(lr))}'"))
for s in range(3):
    Q.append(A("claude_agent", "agent", s, TRANSFER, extra="--controller claude --cadence 0.1 --variant full"))
for s in range(3):
    Q.append(A("frozen", "frozen", s, TRANSFER, extra="--controller frozen --cadence 0.1"))
for lr in LRS:
    Q.append(A(f"adamw_wsd_lr{lr:g}", "static", 0, wsd(lr)))
    Q.append(A(f"adamw_cosine_lr{lr:g}", "static", 0, cos(lr)))
for s in range(3):
    Q.append(A("claude_c05", "agent", s, TRANSFER, extra="--controller claude --cadence 0.05 --variant full"))
for s in range(3):
    Q.append(A("claude_notools", "agent", s, TRANSFER, extra="--controller claude --cadence 0.1 --variant notools"))
for shape in ["wsd", "cosine"]:
    for s in [1, 2]:
        Q.append(dict(name=f"followup_{shape}_s{s}", followup=shape, seed=s, arch="gpt2_small", lrs=LRS))
for s in range(3):
    Q.append(A("rule", "rule", s, TRANSFER, extra="--controller rule --cadence 0.1"))
    Q.append(A("random", "random", s, TRANSFER, extra="--controller random --cadence 0.1"))
for s in range(3):
    Q.append(A("claude_stateless", "agent", s, TRANSFER, extra="--controller claude --cadence 0.1 --variant stateless"))
# Llama-style transfer
for s in range(3):
    Q.append(A("claude_agent", "agent", s, TRANSFER, arch="llama_small", extra="--controller claude --cadence 0.1 --variant full"))
    Q.append(A("frozen", "frozen", s, TRANSFER, arch="llama_small", extra="--controller frozen --cadence 0.1"))
for lr in [3e-3, 6e-3]:
    Q.append(A(f"adamw_wsd_lr{lr:g}", "static", 0, wsd(lr), arch="llama_small"))
for s in [1, 2]:
    Q.append(dict(name=f"followup_wsd_llama_s{s}", followup="wsd", seed=s, arch="llama_small", lrs=[3e-3, 6e-3]))
json.dump(Q, open(os.path.join(ROOT, "results/queue.json"), "w"), indent=1)
print(len(Q), "items")
