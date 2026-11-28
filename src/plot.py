"""Plot training loss (smoothed) and LR schedules per arm (seed 0) from results/runs/*.json -> figures/."""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for f in sorted(glob.glob(os.path.join(ROOT, "results/runs/*_s0.json"))):
    d = json.load(open(f)); h = d["hist"]
    t = np.array([x["t"] for x in h]) / 1e6; l = np.array([x["l"] for x in h]); lr = [x["lr"] for x in h]
    k = 40; ls = np.convolve(l, np.ones(k) / k, mode="valid")
    ax[0].plot(t[k - 1:], ls, label=d["arm"], lw=1.2); ax[1].plot(t, lr, label=d["arm"], lw=1.2)
ax[0].set_ylim(3.0, 4.2); ax[0].set_xlabel("tokens processed (M, incl. probes)"); ax[0].set_ylabel("train loss (smoothed)")
ax[1].set_xlabel("tokens processed (M)"); ax[1].set_ylabel("learning rate"); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
ax[0].set_title("GPT-2 small, 300M tokens, seed 0"); ax[1].set_title("LR actually applied")
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures/curves_seed0.png"), dpi=120)
print("saved figures/curves_seed0.png")
