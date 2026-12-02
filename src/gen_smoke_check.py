"""Generalization smoke checks (run inside scripts/gen/smoke.sbatch on a GPU node)."""
import glob, json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
O = os.path.join(ROOT, "results/generalization/_smoke")
if sys.argv[1] == "init_loss":
    from model import build, load_hf_gpt2
    import torch.nn.functional as F
    m = load_hf_gpt2(build("gpt2_small_v50257"), os.path.join(ROOT, "datasets/models/gpt2_hf/model.safetensors")).cuda().eval()
    for name, f in (("code_val", "datasets/codeparrot_gpt2/code_val.bin"), ("fineweb_val", "datasets/fineweb10B_gpt2/splits/agent_val_000000.bin")):
        a = np.memmap(os.path.join(ROOT, f), dtype=np.uint16, mode="r", offset=1024)
        x = torch.from_numpy(np.asarray(a[:8 * 1024 + 1], dtype=np.int64)).cuda()
        with torch.no_grad():
            lg = m(x[:-1].view(8, 1024)).float()
            print(name, "pretrained GPT-2 loss on 8K tokens:", F.cross_entropy(lg.view(-1, lg.size(-1)), x[1:]).item(), flush=True)
else:
    r = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(O, "runs/*.json"))}
    for k, d in sorted(r.items()):
        print(k, "val", d["val_loss"], "steps", d["main_steps"], "tokens", d["tokens_processed_total"], "final_mode", d["final_mode"],
              "saved", d.get("saved_state"), "sched", d.get("scheduled_applied"), "resume", d.get("resume_ops", {}).get("rec_after"),
              "prior_sources", d.get("prior_sources"))
    dec = open(glob.glob(os.path.join(O, "decisions/sm_agent*.jsonl"))[0]).read()
    print("agent decision:", dec[:1500])
    print("agent_raw files:", glob.glob(os.path.join(O, "agent_raw/*")))
