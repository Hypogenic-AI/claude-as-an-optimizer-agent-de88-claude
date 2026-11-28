# Datasets

Data files are NOT committed to git (see `datasets/.gitignore`). Everything below is already downloaded locally and validated. To reproduce, follow the download instructions.

## 1. FineWeb-10B, GPT-2-tokenized shards (primary pretraining + eval data)

### Overview
- **Source**: HuggingFace dataset `kjj0/fineweb10B-gpt2`. These are the same shards used by modded-nanogpt / the NanoGPT speedrun and its Track-3 Optimization benchmark. The underlying data is FineWeb (HuggingFaceFW/fineweb, sample-10BT).
- **Location**: `datasets/fineweb10B_gpt2/`
- **Downloaded**: `fineweb_val_000000.bin` (100M tokens) and `fineweb_train_000001.bin` … `fineweb_train_000030.bin` (30 × 100M = **3.0B train tokens**), about 6.2 GB on disk.
- **Format**: binary shards with a 256×int32 header (`magic=20240520, version=1, n_tokens`), followed by `n_tokens` uint16 GPT-2 token IDs (vocab 50257; models pad to 50304). Documents are separated by `<|endoftext|>` (50256).
- **Validated**: all headers OK, all token IDs < 50257, and the total token count matches (`scripts/validate_shards.py`).
- **Budget fit**: the Track-3 tuned baseline uses 3250 steps × 524,288 tokens = 1.70B tokens, so 3.0B tokens covers it without repeating data. To scale to about 350M params at Chinchilla ratio (~7B tokens), download more shards (up to 103 exist).
- **License**: ODC-By 1.0 (FineWeb).

### Held-out evaluation splits (created by `scripts/make_splits.py`)
The original val shard is split into two disjoint halves so the agent never sees the reporting data:
| File | Tokens | Use |
|---|---|---|
| `splits/agent_val_000000.bin` | 50M (val tokens [0, 50M)) | Agent-visible validation: the agent may evaluate on (subsets of) this during runs |
| `splits/heldout_test_000000.bin` | 50M (val tokens [50M, 100M)) | **Held-out test, final reporting only.** Never expose it to the agent or to any per-run decision |

Notes:
- modded-nanogpt scripts evaluate on the *first* 20×524,288 = 10.5M tokens of `fineweb_val_*.bin`. Those tokens are inside `agent_val`. For the hypothesis, report held-out loss on `heldout_test` (e.g., a fixed 10.5M-token slice, or all 50M).
- The scripts expect `data/fineweb10B/fineweb_{train,val}_*.bin` relative to the CWD. Symlink: `ln -s $PWD/datasets/fineweb10B_gpt2 code/modded-nanogpt/data/fineweb10B`.

### Download instructions
```bash
source .venv/bin/activate
python scripts/download_fineweb.py 30      # val shard + first 30 train shards (uses huggingface_hub)
python -I scripts/validate_shards.py datasets/fineweb10B_gpt2
python -I scripts/make_splits.py           # agent_val / heldout_test splits + WikiText-103 test
```
Alternative: `python code/modded-nanogpt/data/cached_fineweb10B.py 30` (writes to `code/modded-nanogpt/data/fineweb10B/`).

### Loading
```python
import numpy as np, torch
def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520
    return torch.from_numpy(np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),)).astype(np.int64))
```

### Sample data
`datasets/samples.json` holds 5 decoded document snippets from `fineweb_train_000001.bin`, e.g.:
```
"Microsoft and financial services groups---along with U.S. Marshals---have announced raids on servers that were used to deliver botnets ..."
```

## 2. WikiText-103 test (secondary, out-of-distribution held-out eval)
- **Source**: HuggingFace `Salesforce/wikitext`, config `wikitext-103-raw-v1`, split `test` (4,358 lines).
- **Location**: `datasets/wikitext103_test/` (HF `save_to_disk` format) plus `wikitext103_test_gpt2.bin` (283K GPT-2 tokens, same shard format as above).
- **Use**: checks whether an agent-steered run's FineWeb gain carries over to a different distribution (guards against agent-specific overfitting). Report token-level CE/perplexity.
- **Download**: `python -I scripts/make_splits.py` (or `load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="test")`).
- **License**: CC BY-SA 3.0.

## Notes and caveats
- Train for less than one epoch (no repeated data). The "Forking" paper (2610.00394) shows that data replay can create misleading autoresearch gains.
- Run-to-run noise on the Track-3 setup is σ ≈ 0.0013 nats in final val loss. Differences below ~0.003 need several seeds.
