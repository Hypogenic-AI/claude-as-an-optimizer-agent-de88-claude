"""GPU worker: claims queue items atomically (mkdir) and runs up to K harness processes concurrently."""
import json, os, subprocess, sys, time, shlex
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import importlib.util
_spec = importlib.util.spec_from_file_location("mq", os.path.join(ROOT, "src/mq_lib.py")); mq = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mq)
wsd, cos = mq.wsd, mq.cos
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
Q = json.load(open(os.path.join(ROOT, "results/queue.json")))
CL = os.path.join(ROOT, "results/claims"); os.makedirs(CL, exist_ok=True)
PY = os.path.join(ROOT, ".venv/bin/python")
logd = os.path.join(ROOT, "logs/runs"); os.makedirs(logd, exist_ok=True)

def resolve(it):
    if "followup" not in it:
        return it["args"]
    shape, arch = it["followup"], it["arch"]
    for _ in range(1):
        vals = {}
        for lr in it["lrs"]:
            f = os.path.join(ROOT, f"results/runs/adamw_{shape}_lr{lr:g}_{arch}_s0.json")
            if os.path.exists(f):
                vals[lr] = json.load(open(f))["val_loss"]
        if len(vals) == len(it["lrs"]):
            best = min(vals, key=vals.get)
            rec = wsd(best) if shape == "wsd" else cos(best)
            return f"--arm adamw_{shape}_lr{best:g} --arm_type static --arch {arch} --seed {it['seed']} --recipe '{json.dumps(rec)}'"
    return None

procs = []
def claim():
    """Returns (item, args) for the first unclaimed runnable item; ('wait', None) if only not-yet-runnable follow-ups remain."""
    waiting = False
    for it in Q:
        c = os.path.join(CL, it["name"])
        if os.path.exists(c):
            continue
        args = it.get("args")
        if "followup" in it:
            args = resolve(it)
            if args is None:
                waiting = True
                continue
        try:
            os.mkdir(c)
        except FileExistsError:
            continue
        return it, args
    return ("wait", None) if waiting else (None, None)

done = False
while True:
    procs = [p for p in procs if p.poll() is None]
    if not done and len(procs) < K:
        it, args = claim()
        if it is None:
            done = True
        elif it == "wait":
            time.sleep(10)
        else:
            if args:
                lf = open(os.path.join(logd, it["name"] + ".log"), "w")
                print("START", it["name"], args, flush=True)
                procs.append(subprocess.Popen(f"{PY} {ROOT}/src/harness.py {args}", shell=True, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT))
            continue
    if done and not procs:
        break
    time.sleep(3)
print("WORKER DONE", flush=True)
