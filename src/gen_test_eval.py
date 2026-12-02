"""Generalization study: held-out TEST loss of every evaluation-seed checkpoint of a task (run in a GPU Slurm job).

Test split = the task's REPORT-ONLY file (src/tasks.py `test`), never read by any controller or by the tuning selection; the first
N_TEST tokens are used (same tokens for every arm). Models are rebuilt with src/lm_eval_api.py exactly as the scorer does and the
loss is the mean next-token cross-entropy (nats/token) over all positions, fp32 logits.

For gpt2_fineweb the main-study checkpoints of results/final_runs.json are evaluated READ-ONLY on the same split (they are the
scorer's inputs; nothing is written next to them), together with the new static_agent_recipe runs. For gpt2_code_cpt the
pretrained starting model is also evaluated (key `init_pretrained_gpt2`) to show that training improves on it.
Results are cached in results/generalization/<task>/test_losses.json keyed by checkpoint path + md5.
"""
import hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import lm_eval_api  # noqa: E402
import tasks  # noqa: E402
from model import build, load_hf_gpt2  # noqa: E402

N_TEST = 4 * 1024 * 1024
BATCH = 8


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def test_tokens(task):
    a = np.memmap(tasks.path(tasks.get(task)["test"]), dtype=np.uint16, mode="r", offset=1024)
    assert len(a) >= N_TEST + 1, len(a)
    t = torch.from_numpy(np.asarray(a[:N_TEST + 1], dtype=np.int64))
    return t[:-1].view(-1, 1024), t[1:].view(-1, 1024)


@torch.no_grad()
def loss_of(model, X, Y):
    tot, n = 0.0, 0
    for i in range(0, X.shape[0], BATCH):
        x, y = X[i:i + BATCH].cuda(), Y[i:i + BATCH].cuda()
        lg = lm_eval_api.compute_logits(model, x).float()
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    return tot / n


def main(task):
    out_p = os.path.join(ROOT, f"results/generalization/{task}/test_losses.json")
    cache = json.load(open(out_p)) if os.path.exists(out_p) else {}
    X, Y = test_tokens(task)
    items = []  # (key, ckpt path, meta)
    rd = os.path.join(ROOT, f"results/generalization/{task}/runs")
    for f in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
        d = json.load(open(os.path.join(rd, f)))
        items.append((f[:-5], d["checkpoint"], dict(arm=d["arm"], arm_type=d["arm_type"], seed=d["seed"], val_loss=d["val_loss"], source="generalization")))
    if task == "gpt2_fineweb":
        for r in json.load(open(os.path.join(ROOT, "results/final_runs.json")))["runs"]:
            items.append((f"main_{r['arm']}_s{r['seed']}", r["checkpoint"],
                          dict(arm=r["arm"], arm_type=r["arm_type"], seed=r["seed"], val_loss=r.get("val_loss"), source="main_study_read_only")))
    for key, ck, meta in items:
        p = ck if os.path.isabs(ck) else os.path.join(ROOT, ck)
        if not os.path.exists(p):
            if key in cache:
                continue  # checkpoint deleted after scoring; keep the cached value
            print("MISSING", key, ck, flush=True)
            continue
        h = md5(p)
        if key in cache and cache[key].get("ckpt_md5") == h:
            continue
        t0 = time.time()
        m = lm_eval_api.load_model(p, "cuda")
        v = loss_of(m, X, Y)
        del m
        torch.cuda.empty_cache()
        cache[key] = dict(meta, checkpoint=ck, ckpt_md5=h, test_loss=v, test_tokens=N_TEST, eval_s=round(time.time() - t0, 1))
        print(f"{key}: test {v:.5f} (val {meta['val_loss']})", flush=True)
        json.dump(cache, open(out_p + ".tmp", "w"), indent=1); os.replace(out_p + ".tmp", out_p)
    if tasks.get(task)["init"] and "init_pretrained_gpt2" not in cache:
        m = load_hf_gpt2(build(tasks.get(task)["arch"]), tasks.path(tasks.get(task)["init"])).cuda().float().eval()
        cache["init_pretrained_gpt2"] = dict(arm="init_pretrained_gpt2", arm_type="init", seed=None, test_loss=loss_of(m, X, Y), test_tokens=N_TEST)
        print("init_pretrained_gpt2:", cache["init_pretrained_gpt2"]["test_loss"], flush=True)
    json.dump(cache, open(out_p + ".tmp", "w"), indent=1); os.replace(out_p + ".tmp", out_p)
    print(f"{task}: {len(cache)} entries -> {os.path.relpath(out_p, ROOT)}")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
