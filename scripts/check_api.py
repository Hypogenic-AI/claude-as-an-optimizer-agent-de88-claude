"""Checks src/lm_eval_api.py on CPU: loads one checkpoint per arch, verifies shape and strict causality."""
import importlib.util, json, sys, torch
sys.path.insert(0, "src")
s = importlib.util.spec_from_file_location("api", "src/lm_eval_api.py"); api = importlib.util.module_from_spec(s); s.loader.exec_module(api)
runs = json.load(open("results/final_runs.json"))["runs"]
for arch in sorted({r["arch"] for r in runs}):
    r = [x for x in runs if x["arch"] == arch][0]
    m = api.load_model(r["checkpoint"], "cpu")
    idx = torch.randint(0, 50257, (1, 1024)); idx2 = idx.clone(); idx2[0, 600:] = 7
    with torch.no_grad():
        a, b = api.compute_logits(m, idx), api.compute_logits(m, idx2)
    print(arch, tuple(a.shape), "causal_maxdiff_prefix", (a[0, :600] - b[0, :600]).abs().max().item(),
          "nll", torch.nn.functional.cross_entropy(a[0, :-1], idx[0, 1:]).item())
