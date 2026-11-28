"""Builds results/queue.json: the ordered list of all runs (pilots, controllers, static sweeps, follow-ups)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRANSFER = dict(peak_lr=6e-4, wd=0.1, clip=1.0, decay_start=0.9, decay_shape="linear", min_lr_ratio=0.0)
def wsd(lr): return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=0.6, decay_shape="linear", min_lr_ratio=0.0)
def cos(lr): return dict(peak_lr=lr, wd=0.1, clip=1.0, decay_start=0.05, decay_shape="cosine", min_lr_ratio=0.1)
LRS = [1.5e-3, 3e-3, 6e-3]
def item(name, args): return dict(name=name, args=args)
