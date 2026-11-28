"""Scoring entry points: rebuild a trained model from a final checkpoint and return logits.
Checkpoint format: {"arch": str, "cfg": dict, "state_dict": {...}} saved by src/harness.py."""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import LM  # noqa: E402


def load_model(checkpoint_path: str, device: str) -> "torch.nn.Module":
    """Rebuild the model saved at checkpoint_path, move it to device, put it in eval mode, return it."""
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = LM(ck["cfg"])
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).float().eval()


def compute_logits(model: "torch.nn.Module", idx: "torch.LongTensor") -> "torch.Tensor":
    """Return next-token logits (B, T, V=50304) for every position of idx (strictly causal)."""
    with torch.no_grad():
        return model(idx).float()
