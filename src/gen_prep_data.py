"""Generalization study data preparation (run inside a CPU Slurm job, never on the login node).

  edu   : FineWeb-Edu sample-10BT parquet 000_00000 + 001_00000 -> GPT-2 tokens. Document-level split: the first documents of
          file 001 form edu_val.bin (agent-visible validation, >= 5M tokens) and then edu_test.bin (held-out test, >= 8M tokens,
          REPORT ONLY); every other document goes to 3 equal train shards edu_train_00000{0,1,2}.bin.
  code  : codeparrot/codeparrot-clean files 1-2 (train, 2 shards) and codeparrot/codeparrot-clean-valid (val then test, document
          level); GPT-2 tokens.
  gpt2  : OpenAI GPT-2 base weights (openai-community/gpt2 model.safetensors) -> datasets/models/gpt2_hf/model.safetensors.

Shard format = the FineWeb shards of the main study (256 int32 header: magic 20240520, version 1, n_tokens; then uint16 tokens), so
harness.load_bin / scoring._load_tokens read them unchanged. Each document is preceded by the GPT-2 <|endoftext|> token (50256).
Downloads go to a temporary directory that is deleted afterwards (inode quota); only the few large .bin files are kept."""
import gzip, json, os, shutil, sys
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EOT = 50256
_enc = None


def _tok(texts):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    out = []
    for t in texts:
        ids = [EOT] + _enc.encode_ordinary(t)
        out.append(np.asarray(ids, dtype=np.uint16))
    return out


def tokenize_docs(texts, procs):
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    with Pool(procs) as p:
        res = p.map(_tok, chunks, chunksize=1)
    return [d for c in res for d in c]


def write_bin(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0], hdr[1], hdr[2] = 20240520, 1, len(arr)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr.tobytes()); f.write(np.ascontiguousarray(arr, dtype=np.uint16).tobytes())
    os.replace(tmp, path)
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(arr):,} tokens", flush=True)


def split_write(docs_heldout, docs_train, outdir, prefix, n_train_shards, val_min, test_min):
    """docs_heldout: list of token arrays (document order) -> val (first >= val_min tokens) then test (next >= test_min)."""
    i, val, test = 0, [], []
    while sum(map(len, val)) < val_min:
        val.append(docs_heldout[i]); i += 1
    while sum(map(len, test)) < test_min:
        test.append(docs_heldout[i]); i += 1
    rest = docs_heldout[i:]
    write_bin(os.path.join(outdir, f"{prefix}_val.bin"), np.concatenate(val))
    write_bin(os.path.join(outdir, f"{prefix}_test.bin"), np.concatenate(test))
    train = np.concatenate(docs_train + rest)
    per = len(train) // n_train_shards
    for k in range(n_train_shards):
        write_bin(os.path.join(outdir, f"{prefix}_train_{k:06d}.bin"), train[k * per:(k + 1) * per])
    meta = dict(val_docs=len(val), test_docs=len(test), train_docs=len(docs_train) + len(rest), val_tokens=int(sum(map(len, val))),
                test_tokens=int(sum(map(len, test))), train_tokens=int(per * n_train_shards))
    json.dump(meta, open(os.path.join(outdir, f"{prefix}_meta.json"), "w"), indent=1)
    print(meta, flush=True)


def dl(repo, fn, tmp, repo_type="dataset"):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=repo, filename=fn, repo_type=repo_type, local_dir=tmp)
    print("downloaded", repo, fn, os.path.getsize(p), flush=True)
    return p


def prep_edu(procs):
    import pyarrow.parquet as pq
    out = os.path.join(ROOT, "datasets/fineweb_edu_gpt2")
    tmp = os.path.join(ROOT, "datasets/_dl_edu")
    f0 = dl("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", tmp)
    f1 = dl("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet", tmp)
    held = tokenize_docs(pq.read_table(f1, columns=["text"]).column("text").to_pylist(), procs)
    train = tokenize_docs(pq.read_table(f0, columns=["text"]).column("text").to_pylist(), procs)
    split_write(held, train, out, "edu", 3, 5_000_000, 8_000_000)
    shutil.rmtree(tmp)


def _read_jsonl_gz(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l)["content"] for l in f if l.strip()]


def prep_code(procs):
    out = os.path.join(ROOT, "datasets/codeparrot_gpt2")
    tmp = os.path.join(ROOT, "datasets/_dl_code")
    tr = [dl("codeparrot/codeparrot-clean", f"file-00000000000{i}.json.gz", tmp) for i in (1, 2)]
    va = dl("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", tmp)
    held = tokenize_docs(_read_jsonl_gz(va), procs)
    train = []
    for p in tr:
        train += tokenize_docs(_read_jsonl_gz(p), procs)
    # held-out comes from a different source file (codeparrot-clean-valid); its remainder is NOT added to train
    i, val, test = 0, [], []
    while sum(map(len, val)) < 5_000_000:
        val.append(held[i]); i += 1
    while sum(map(len, test)) < 8_000_000:
        test.append(held[i]); i += 1
    write_bin(os.path.join(out, "code_val.bin"), np.concatenate(val))
    write_bin(os.path.join(out, "code_test.bin"), np.concatenate(test))
    t = np.concatenate(train)
    per = len(t) // 2
    for k in range(2):
        write_bin(os.path.join(out, f"code_train_{k:06d}.bin"), t[k * per:(k + 1) * per])
    meta = dict(val_docs=len(val), test_docs=len(test), train_docs=len(train), val_tokens=int(sum(map(len, val))),
                test_tokens=int(sum(map(len, test))), train_tokens=int(2 * per), heldout_source="codeparrot-clean-valid file 54",
                train_source="codeparrot-clean files 1-2")
    json.dump(meta, open(os.path.join(out, "code_meta.json"), "w"), indent=1)
    print(meta, flush=True)
    shutil.rmtree(tmp)


def prep_gpt2():
    out = os.path.join(ROOT, "datasets/models/gpt2_hf")
    tmp = os.path.join(ROOT, "datasets/_dl_gpt2")
    p = dl("openai-community/gpt2", "model.safetensors", tmp, repo_type="model")
    os.makedirs(out, exist_ok=True)
    shutil.move(p, os.path.join(out, "model.safetensors"))
    shutil.rmtree(tmp)
    print("gpt2 weights ok", flush=True)


if __name__ == "__main__":
    procs = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    for what in sys.argv[1:]:
        {"edu": lambda: prep_edu(procs), "code": lambda: prep_code(procs), "gpt2": prep_gpt2}[what]()
