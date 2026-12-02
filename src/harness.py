"""Segmented LM pretraining harness with pluggable in-training controllers.

Every run (static, frozen, rule, random, Claude agent) uses this same loop.
Budget accounting: `tokens_total` counts every training token processed, including
branch probes and work later discarded by rollbacks. Schedule progress p = tokens_total/budget,
so probes consume schedule horizon. Decisions use the agent-visible validation split only.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, copy, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build, ARCHS, load_hf_gpt2  # noqa: E402
import tasks as TASKS_MOD  # noqa: E402  (generalization study; --task gpt2_fineweb = legacy paths/constants)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets/fineweb10B_gpt2")
B, T = 32, 1024          # 32 sequences x 1024 tokens = 32,768 tokens per optimizer step
MICRO = 16               # micro-batch size (2 micro-batches per step)
TOK_PER_STEP = B * T
BUDGET_STEPS = 9156
BUDGET = BUDGET_STEPS * TOK_PER_STEP  # 300,023,808 tokens per run (all arms)
WARMUP = 200
N_TRAIN_SHARDS = 10
# generalization study (--task): data files and optional pretrained init. Defaults = the legacy GPT-2 small / FineWeb files.
TRAIN_FILES = [os.path.join(DATA, f"fineweb_train_{i:06d}.bin") for i in range(1, N_TRAIN_SHARDS + 1)]
VAL_FILE = os.path.join(DATA, "splits/agent_val_000000.bin")
INIT_WEIGHTS = None


def load_bin(path):
    return np.memmap(path, dtype=np.uint16, mode="r", offset=256 * 4)


class Data:
    def __init__(self, seed):
        self.shards = [load_bin(f) for f in TRAIN_FILES]
        self.seed = seed
        self.val = load_bin(VAL_FILE)

    def batch(self, stream, k, device):
        """Deterministic batch k of a stream (0=main trajectory, 1+=probe streams). Same seed = same data order."""
        rng = np.random.default_rng([self.seed, stream, k])
        xs = []
        for _ in range(B):
            s = self.shards[rng.integers(len(self.shards))]
            o = int(rng.integers(0, len(s) - T - 1))
            xs.append(np.asarray(s[o:o + T + 1], dtype=np.int64))
        a = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        return a[:, :-1], a[:, 1:]

    def val_batches(self, n, device):
        out = []
        for i in range(n):
            a = np.asarray(self.val[i * B * T:(i + 1) * B * T + 1], dtype=np.int64)
            x = torch.from_numpy(a[:-1].reshape(B, T)).to(device)
            y = torch.from_numpy(a[1:].reshape(B, T)).to(device)
            out.append((x, y))
        return out


def _lr_sched(rec, step, p):
    """WSD / cosine schedule as a function of budget progress p (all tokens counted)."""
    peak = rec["peak_lr"]
    if step < WARMUP:
        return peak * (step + 1) / WARMUP
    ds = rec["decay_start"]
    if p < ds:
        return peak
    q = min(1.0, (p - ds) / max(1e-9, 1.0 - ds))
    shape = rec.get("decay_shape", "linear")
    f = {"linear": 1 - q, "cosine": 0.5 * (1 + math.cos(math.pi * q)), "sqrt": 1 - math.sqrt(q)}[shape]
    mr = rec.get("min_lr_ratio", 0.0)
    return peak * (mr + (1 - mr) * f)


def lr_at(rec, step, p):
    """Scheduled LR, plus the optional --lr_ramp_steps re-warmup: if rec has an `lr_ramp` (only ever set when the flag is > 0 and
    an op raised the LR), the LR moves linearly from the LR applied at the op (`from_lr`) to the normal schedule value over
    `steps` main-trajectory steps. Without `lr_ramp` this is exactly the legacy schedule."""
    sched = _lr_sched(rec, step, p)
    r = rec.get("lr_ramp")
    if r and r["start_step"] <= step < r["start_step"] + r["steps"]:
        return r["from_lr"] + (sched - r["from_lr"]) * (step - r["start_step"]) / r["steps"]
    return sched


def make_opt(model, rec):
    decay, no_decay = [], []
    for n, p_ in model.named_parameters():
        (decay if p_.dim() >= 2 else no_decay).append(p_)
    return torch.optim.AdamW([{"params": decay, "weight_decay": rec["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=rec["peak_lr"], betas=(0.9, rec.get("beta2", 0.95)), eps=1e-8, fused=torch.cuda.is_available())


@torch.no_grad()
def evaluate(model, vb):
    model.eval()
    tot = 0.0
    for x, y in vb:
        for xm, ym in ((x[:MICRO], y[:MICRO]), (x[MICRO:], y[MICRO:])):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(xm)
            tot += 0.5 * F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), ym.reshape(-1)).item()
            del lg
    model.train()
    return tot / len(vb)


class Trainer:
    def __init__(self, arch, seed, rec, device="cuda"):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        self.device, self.arch, self.seed = device, arch, seed
        self.model = build(arch)
        if INIT_WEIGHTS:  # --task with a pretrained start (3d): OpenAI GPT-2 base weights, loaded before compile/optimizer state exists
            load_hf_gpt2(self.model, INIT_WEIGHTS)
        self.model = self.model.to(device)
        self.rec = dict(rec)
        self.opt = make_opt(self.model, self.rec)
        # torch.compile only the main-trajectory forward (probe branches use eager deep copies)
        self.cmodel = torch.compile(self.model) if os.environ.get("NO_COMPILE") != "1" else None
        self.data = Data(seed)
        self.vb = self.data.val_batches(12, device)       # decision-time val (197K tokens)
        self.vb_final = self.data.val_batches(32, device)  # final val (524K tokens)
        self.step = 0          # optimizer steps on the main trajectory (data index)
        self.tokens_total = 0  # ALL training tokens processed (main + probes + discarded)
        self.hist = []         # per-step logs
        self.evals = []        # (tokens_total, step, val)
        self.ema = None
        self.ema_beta = 0.98   # applied every 5 steps (~250-step horizon)
        self.ema_extra_betas = []  # --ema_extra_betas: additional EMAs (same every-5-steps update); default none
        self.ema_extra = {}        # beta -> list of fp32 parameter copies (None until the first update)
        self.final_at_end = False  # --final_at_end: the finalization decision runs after the last training step
        self.final_mode = {"mode": "last"}
        self.snapshots = []    # list of dicts: decision index, step, model (cpu), opt (cpu), rec
        self.probe_streams = 0
        self.probe_min_frac = 0.0  # --probe_min_frac: branch_probe unavailable at decisions with progress below this (0 = always)
        self.uw_fix = False    # --uw_fix: measure update/weight ratios against the PREVIOUS decision (see set_uw_ref / report)
        self.lr_ramp_steps = 0  # --lr_ramp_steps: LR increases ramp linearly over this many main steps (0 = legacy instant)
        self.lr_ramps = []      # every ramp created on the main trajectory (logged in the run JSON)
        self.uw_ref = None     # dict(step, hist_len, w={name: cpu tensor}) = main-trajectory weights at the previous decision (after its ops)

    def probe_available(self):
        return not (self.probe_min_frac > 0 and self.p < self.probe_min_frac)

    @property
    def p(self):
        return self.tokens_total / BUDGET

    def accum(self):
        return int(self.rec.get("batch_mult", 1))

    def train_step(self, model=None, opt=None, rec=None, stream=0, k=None, step_for_sched=None, log=True):
        model = model or self.model; opt = opt or self.opt; rec = rec or self.rec
        acc = int(rec.get("batch_mult", 1))
        step_s = self.step if step_for_sched is None else step_for_sched
        lr = lr_at(rec, step_s, self.p)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.param_groups[0]["weight_decay"] = rec["wd"]
        tl = 0.0
        fwd = self.cmodel if (model is self.model and self.cmodel is not None) else model
        for a in range(acc):
            kk = (self.step if k is None else k) * 4 + a
            x, y = self.data.batch(stream, kk, self.device)
            for xm, ym in ((x[:MICRO], y[:MICRO]), (x[MICRO:], y[MICRO:])):  # 2 micro-batches (memory)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = fwd(xm)
                loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), ym.reshape(-1)) / (acc * 2)
                loss.backward()
                tl += loss.item()
                del lg, loss
        clip = rec.get("clip", 1.0)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip and clip > 0 else 1e9).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        self.tokens_total += TOK_PER_STEP * acc
        if log:
            self.hist.append(dict(step=self.step, tokens_total=self.tokens_total, loss=tl, lr=lr, gnorm=gn,
                                  clipped=bool(clip and gn > clip)))
        return tl, gn

    def update_ema(self):
        if self.step % 5:
            return
        with torch.no_grad():
            if self.ema is None:
                self.ema = [p_.detach().clone() for p_ in self.model.parameters()]
            else:
                for e, p_ in zip(self.ema, self.model.parameters()):
                    e.lerp_(p_.detach(), 1 - self.ema_beta)
            for b in self.ema_extra_betas:  # flag-gated extra EMAs; the beta=0.98 EMA above is unchanged
                if self.ema_extra.get(b) is None:
                    self.ema_extra[b] = [p_.detach().clone() for p_ in self.model.parameters()]
                else:
                    for e, p_ in zip(self.ema_extra[b], self.model.parameters()):
                        e.lerp_(p_.detach(), 1 - b)

    def ema_params(self, beta=None):
        """EMA parameter list for `beta` (None / 0.98 = the default EMA; otherwise one of --ema_extra_betas)."""
        if beta is None or abs(float(beta) - self.ema_beta) < 1e-9:
            return self.ema
        for b in self.ema_extra_betas:
            if abs(float(beta) - b) < 1e-9:
                return self.ema_extra.get(b)
        return None

    def available_betas(self):
        return [self.ema_beta] + list(self.ema_extra_betas)

    def can_step(self):
        return self.tokens_total + TOK_PER_STEP * self.accum() <= BUDGET

    # ---------- snapshots / tools ----------
    def snapshot(self, di):
        self.snapshots.append(dict(decision=di, step=self.step, tokens_total=self.tokens_total,
                                   model={k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()},
                                   opt=None,
                                   rec=dict(self.rec), val=self.evals[-1][2] if self.evals else None))
        # optimizer state only for the last 3 snapshots (rollback targets); weights kept for last 5 (averaging)
        self.snapshots[-1]["opt"] = _cpu(self.opt.state_dict())
        for s in self.snapshots[:-3]:
            s["opt"] = None
        if len(self.snapshots) > 5:
            self.snapshots.pop(0)

    def eval_weights(self, sd=None, params=None):
        m = copy.deepcopy(self.model)
        if sd is not None:
            m.load_state_dict(sd)
        if params is not None:
            with torch.no_grad():
                for q, e in zip(m.parameters(), params):
                    q.copy_(e)
        v = evaluate(m, self.vb)
        del m
        return v

    def avg_state(self, k, exclude_current_snapshot=False):
        pool = self.snapshots
        if exclude_current_snapshot and pool and pool[-1]["step"] == self.step and pool[-1]["tokens_total"] == self.tokens_total:
            pool = pool[:-1]  # --final_at_end: the snapshot taken at the end-of-budget decision equals the current weights
        snaps = pool[-k:] if k > 0 else []
        cur = self.model.state_dict()
        out = {}
        for name, v in cur.items():
            acc = v.detach().float().clone()
            for s in snaps:
                acc += s["model"][name].to(v.device).float()
            out[name] = (acc / (len(snaps) + 1)).to(v.dtype)
        return out

    def tool_ema_eval(self):
        return None if self.ema is None else round(self.eval_weights(params=self.ema), 4)

    def tool_avg_eval(self, k):
        k = max(1, min(int(k), len(self.snapshots)))
        if not self.snapshots:
            return None
        return round(self.eval_weights(sd=self.avg_state(k)), 4)

    def eval_avg_prev(self, k):
        """Val loss of the average of the current weights and the k snapshots BEFORE the one just taken at this
        decision. This mirrors what set_final_weights avg_last_k=k would score at the end of budget (end weights
        averaged with the k most recent decision snapshots). Forward-only; no training tokens."""
        prev = self.snapshots[:-1]
        if len(prev) < k:
            return None
        cur = self.model.state_dict()
        out = {}
        for name, v in cur.items():
            acc = v.detach().float().clone()
            for s in prev[-k:]:
                acc += s["model"][name].to(v.device).float()
            out[name] = (acc / (k + 1)).to(v.dtype)
        return round(self.eval_weights(sd=out), 4)

    def final_review_evidence(self, v_cur):
        """Pre-computed, forward-only end-of-run evidence for the last (finalization) decision."""
        tools = []
        ema = self.tool_ema_eval()
        if ema is not None:
            tools.append("ema_eval")
        by_beta = None
        if self.ema_extra_betas:  # flag-gated: one entry per available EMA (same decision split tr.vb)
            by_beta = {}
            for b in self.available_betas():
                e = self.ema_params(b)
                by_beta[f"{b:g}"] = None if e is None else round(self.eval_weights(params=e), 4)
        avg = {}
        for k in (1, 2):
            r = self.eval_avg_prev(k)
            if r is not None:
                avg[f"avg_current_with_prev_{k}_snapshots"] = r
        if avg:
            tools.append("avg_eval")
        rec = self.rec
        planned_floor = rec["peak_lr"] * rec.get("min_lr_ratio", 0.0)
        ev = dict(progress=round(self.p, 4), remaining_tokens=BUDGET - self.tokens_total,
                  remaining_main_steps=(BUDGET - self.tokens_total) // (TOK_PER_STEP * self.accum()),
                  current_lr=float(f"{self.hist[-1]['lr']:.4g}"), planned_lr_at_end_of_budget=float(f"{planned_floor:.4g}"),
                  current_recipe=dict(rec), final_weights_mode_now=dict(self.final_mode),
                  val_current_weights=round(v_cur, 4), val_ema_weights=ema,
                  snapshot_decisions=[dict(decision=s["decision"], progress=round(s["tokens_total"] / BUDGET, 4), val=s["val"]) for s in self.snapshots[:-1][-2:]],
                  **avg)
        if by_beta is not None:
            ev["val_ema_weights_by_beta"] = by_beta
            ev["ema_horizon_steps_by_beta"] = {f"{b:g}": int(round(5 / (1 - b))) for b in self.available_betas()}
        return ev, tools

    def tool_branch_probe(self, configs, steps):
        """Branch from the current state, train `steps` steps per config on the upcoming main-trajectory
        data, report val loss. Probe tokens count against the run budget."""
        steps = int(max(20, min(300, steps)))  # up to ~10M tokens per config
        res = []
        for c in configs[:2]:
            if self.tokens_total + steps * TOK_PER_STEP * int(c.get("batch_mult", self.accum())) > BUDGET * 0.97:
                res.append(dict(config=c, error="insufficient budget")); continue
            m = copy.deepcopy(self.model); o = make_opt(m, self.rec); o.load_state_dict(self.opt.state_dict())
            r = dict(self.rec)
            r = apply_ops(r, [dict(c, op=c.get("op", "set_params"))], self, dry=True)
            losses = []
            for i in range(steps):
                tl, _ = self.train_step(model=m, opt=o, rec=r, stream=0, k=self.step + i,
                                        step_for_sched=self.step + i, log=False)
                losses.append(tl)
            v = evaluate(m, self.vb)
            res.append(dict(config=c, steps=steps, val_loss=round(v, 4), train_loss_last10=round(float(np.mean(losses[-10:])), 4),
                            tokens_cost=steps * TOK_PER_STEP * int(r.get("batch_mult", 1))))
            del m, o
        torch.cuda.empty_cache()
        return res

    def rollback(self, di):
        cands = [s for s in self.snapshots if s["decision"] == di and s["opt"] is not None]
        if not cands:
            return False
        s = cands[-1]
        self.model.load_state_dict({k: v.to(self.device) for k, v in s["model"].items()})
        self.opt.load_state_dict(s["opt"])
        self.step = s["step"]  # data index rewinds; tokens_total does NOT (discarded work still counts)
        self.ema = None
        for b in self.ema_extra_betas:
            self.ema_extra[b] = None
        return True

    UW_NAMES = ["wte.weight", "blocks.0.attn.qkv.weight", "blocks.5.mlp.{}.weight", "blocks.11.attn.proj.weight", "lm_head.weight"]

    def _uw_names(self):
        return [n.format("up" if self.model.llama else "fc") for n in self.UW_NAMES]

    def set_uw_ref(self):
        """--uw_fix only: store the 5 reported tensors of the CURRENT main-trajectory weights (called at step 0 and after each
        decision's ops are applied, so a rollback is reflected) as the reference for the next decision's ratios."""
        cur = self.model.state_dict()
        self.uw_ref = dict(step=self.step, hist_len=len(self.hist),
                           w={n: cur[n].detach().to("cpu", torch.float32, copy=True) for n in self._uw_names() if n in cur})

    def _uw_fixed(self):
        r = self.uw_ref
        if r is None:
            return {}
        cur = self.model.state_dict()
        steps = len(self.hist) - r["hist_len"]  # main-trajectory optimizer steps applied since the reference (probes are not logged)
        seg = self.hist[r["hist_len"]:]
        g = lambda x: float(f"{x:.3g}")
        out = dict(reference=("initial weights (step 0)" if r["step"] == 0 and r["hist_len"] == 0 else "previous decision"),
                   segment_main_steps=steps,
                   segment_mean_lr=g(float(np.mean([x["lr"] for x in seg]))) if seg else None, per_tensor={})
        for n, w0 in r["w"].items():
            w = cur[n].float(); d = w - w0.to(w.device)
            tot = (d.norm() / (w.norm() + 1e-12)).item()
            out["per_tensor"][n] = dict(total_rel_change=g(tot),
                                        total_over_sqrt_steps=g(tot / np.sqrt(max(steps, 1))),
                                        total_over_steps=g(tot / max(steps, 1)))
        return out

    # ---------- state report for controllers ----------
    def report(self, last_di_step):
        h = self.hist
        seg = [x for x in h if x["step"] >= last_di_step] or h[-1:]
        curve = [dict(step=x["step"], tok_M=round(x["tokens_total"] / 1e6, 2), loss=round(float(np.mean([y["loss"] for y in h[max(0, i - 49):i + 1]])), 4),
                      lr=float(f"{x['lr']:.3g}")) for i, x in enumerate(h) if i % 200 == 199]
        uw = {}
        if self.uw_fix:
            uw = self._uw_fixed()
        elif self.snapshots:  # legacy (default): compares against the snapshot just taken, so always 0.0 (kept for reproducibility)
            ref = self.snapshots[-1]["model"]
            cur = self.model.state_dict()
            for name in ["wte.weight", "blocks.0.attn.qkv.weight", "blocks.5.mlp." + ("up" if self.model.llama else "fc") + ".weight",
                         "blocks.11.attn.proj.weight", "lm_head.weight"]:
                if name in cur:
                    w = cur[name].float(); d = w - ref[name].to(w.device).float()
                    uw[name] = float(f"{(d.norm() / (w.norm() + 1e-12)).item():.3g}")
        gns = [x["gnorm"] for x in seg]
        losses = [x["loss"] for x in seg]
        spikes = int(sum(1 for i in range(5, len(losses)) if losses[i] > np.mean(losses[i - 5:i]) + 0.3))
        return dict(
            budget_tokens=BUDGET, tokens_total=self.tokens_total, progress=round(self.p, 4),
            main_step=self.step, remaining_tokens=BUDGET - self.tokens_total,
            current_recipe=self.rec, current_lr=float(f"{h[-1]['lr']:.4g}") if h else None,
            val_history=[dict(tok_M=round(a / 1e6, 2), step=b, val=round(c, 4)) for a, b, c in self.evals],
            train_curve_smoothed50_every200steps=curve[-46:],
            segment_stats=dict(train_loss_first=round(float(np.mean(losses[:5])), 4), train_loss_last=round(float(np.mean(losses[-5:])), 4),
                               grad_norm_mean=round(float(np.mean(gns)), 3), grad_norm_max=round(float(np.max(gns)), 3),
                               clip_rate=round(float(np.mean([x["clipped"] for x in seg])), 3), loss_spikes=spikes),
            update_to_weight_ratio_since_last_decision=uw,
            snapshots_available=[dict(decision=s["decision"], step=s["step"], val=s["val"], rollback_ok=s["opt"] is not None) for s in self.snapshots],
            final_weights_mode=self.final_mode,
        )

    def report_step0(self):
        """--step0_decision: state before the first optimizer step. Same keys as report(); fields that need training steps are
        empty and labelled. The planned recipe is current_recipe (the transferred start recipe)."""
        empty = "empty: no training steps yet (decision at step 0, before training starts)"
        return dict(
            budget_tokens=BUDGET, tokens_total=self.tokens_total, progress=round(self.p, 4),
            main_step=self.step, remaining_tokens=BUDGET - self.tokens_total,
            current_recipe=self.rec, current_lr=None,
            current_lr_note="no optimizer step has been taken yet; warmup step 1 will use peak_lr/200 and step 200 reaches peak_lr",
            val_history=[dict(tok_M=round(a / 1e6, 2), step=b, val=round(c, 4)) for a, b, c in self.evals],
            val_history_note="the single entry is the validation loss of the initial (untrained) weights",
            train_curve_smoothed50_every200steps=[], train_curve_note=empty,
            segment_stats=empty,
            update_to_weight_ratio_since_last_decision=empty,
            snapshots_available=[dict(decision=s["decision"], step=s["step"], val=s["val"], rollback_ok=s["opt"] is not None) for s in self.snapshots],
            final_weights_mode=self.final_mode,
        )

    def final_state(self):
        m = self.final_mode.get("mode", "last")
        ema = self.ema_params(self.final_mode.get("beta")) if m == "ema" else None
        if m == "ema" and ema is not None:
            mm = copy.deepcopy(self.model)
            with torch.no_grad():
                for q, e in zip(mm.parameters(), ema):
                    q.copy_(e)
            return mm.state_dict()
        if m == "avg_last_k" and self.snapshots:
            # --final_at_end: exclude the snapshot taken at the end-of-budget decision so the scored weights equal the
            # avg_current_with_prev_k_snapshots evidence shown at that decision
            return self.avg_state(int(self.final_mode.get("k", 2)), exclude_current_snapshot=self.final_at_end)
        return self.model.state_dict()

    def final_candidates(self, vb):
        """--final_at_end attribution only (after the run): val loss of each finalization candidate on split `vb`."""
        out = dict(last=round(self.eval_weights_on(vb), 5))
        for b in self.available_betas():
            e = self.ema_params(b)
            out[f"ema_{b:g}"] = None if e is None else round(self.eval_weights_on(vb, params=e), 5)
        for k in (1, 2):
            out[f"avg_prev_{k}"] = round(self.eval_weights_on(vb, sd=self.avg_state(k, exclude_current_snapshot=True)), 5)
        return out

    def eval_weights_on(self, vb, sd=None, params=None):
        m = copy.deepcopy(self.model)
        if sd is not None:
            m.load_state_dict(sd)
        if params is not None:
            with torch.no_grad():
                for q, e in zip(m.parameters(), params):
                    q.copy_(e)
        v = evaluate(m, vb)
        del m
        return v


def _cpu(sd):
    if isinstance(sd, dict):
        return {k: _cpu(v) for k, v in sd.items()}
    if isinstance(sd, list):
        return [_cpu(v) for v in sd]
    if torch.is_tensor(sd):
        return sd.detach().to("cpu", copy=True)
    return copy.deepcopy(sd)


def apply_ops(rec, ops, tr, dry=False):
    """Apply a list of action ops to a recipe (and, unless dry, to trainer state). Returns new recipe."""
    rec = dict(rec)
    for o in ops:
        op = o.get("op")
        lr_before = lr_at(rec, tr.step, tr.p) if (getattr(tr, "lr_ramp_steps", 0) > 0 and op in ("set_lr", "set_params")
                                                  and ("peak_lr" in o or "lr_mult" in o)) else None
        if op in ("set_lr", "set_params") and "peak_lr" in o:
            rec["peak_lr"] = float(np.clip(float(o["peak_lr"]), 1e-5, 2e-2))
        if op in ("set_lr", "set_params") and "lr_mult" in o:
            rec["peak_lr"] = float(np.clip(rec["peak_lr"] * float(o["lr_mult"]), 1e-5, 2e-2))
        if lr_before is not None:
            # --lr_ramp_steps N > 0 (iteration 15): an LR INCREASE (new scheduled LR above the LR applied right now) ramps linearly
            # from the current LR over the next N main steps; a decrease is immediate (any running ramp is dropped). No token cost.
            rec.pop("lr_ramp", None)
            # iteration 16: an op issued at step 0 (--step0_decision, before the first optimizer step) never ramps: the 200-step
            # warmup itself rises straight to the chosen peak (step-0 ops did not exist before, so legacy behaviour is unchanged)
            if int(tr.step) > 0 and _lr_sched(rec, tr.step, tr.p) > lr_before:
                rec["lr_ramp"] = dict(start_step=int(tr.step), from_lr=float(lr_before), steps=int(tr.lr_ramp_steps))
                if not dry:
                    tr.lr_ramps.append(dict(rec["lr_ramp"], to_peak_lr=rec["peak_lr"], progress=round(tr.p, 4)))
        if op in ("start_decay", "set_params") and ("at_fraction" in o or o.get("now")):
            af = o.get("at_fraction", "now")
            af = tr.p if (af == "now" or o.get("now")) else float(af)
            if af <= tr.p:  # starting decay now: rescale so lr continues from the current value smoothly
                cur = lr_at(rec, tr.step, tr.p)  # includes a running --lr_ramp_steps ramp (continues from the mid-ramp LR)
                rec["peak_lr"] = cur if cur > 0 else rec["peak_lr"]
                rec.pop("lr_ramp", None)  # the decay now starts from `cur`; a ramp would otherwise pull the LR back down
                af = tr.p
            rec["decay_start"] = float(np.clip(af, 0.0, 0.99))
        if op in ("start_decay", "set_params"):
            if "shape" in o and o["shape"] in ("linear", "cosine", "sqrt"):
                rec["decay_shape"] = o["shape"]
            if "min_lr_ratio" in o:
                rec["min_lr_ratio"] = float(np.clip(float(o["min_lr_ratio"]), 0, 1))
        if op in ("set_wd", "set_params") and ("wd" in o or "value" in o and op == "set_wd"):
            rec["wd"] = float(np.clip(float(o.get("wd", o.get("value"))), 0, 1))
        if op in ("set_clip", "set_params") and ("clip" in o or "value" in o and op == "set_clip"):
            rec["clip"] = float(o.get("clip", o.get("value")))
        if op in ("set_batch", "set_params") and "batch_mult" in o:
            rec["batch_mult"] = int(np.clip(int(o["batch_mult"]), 1, 4))
        if op in ("set_beta2", "set_params") and "beta2" in o:
            rec["beta2"] = float(np.clip(float(o["beta2"]), 0.9, 0.999))
        if not dry:
            if op == "rollback":
                tr.rollback(int(o.get("to_decision", -1)))
            if op == "set_final_weights":
                tr.final_mode = {"mode": o.get("mode", "last"), "k": int(o.get("k", 2))}
                if tr.ema_extra_betas and o.get("mode") == "ema" and "beta" in o:  # flag-gated optional EMA choice
                    try:
                        b = float(o["beta"])
                    except (TypeError, ValueError):
                        b = None
                    if b is not None and tr.ema_params(b) is not None:
                        tr.final_mode["beta"] = b
                    else:
                        tr.final_mode["beta_rejected"] = o["beta"]  # unknown beta -> default 0.98 EMA
    if not dry:
        for g in tr.opt.param_groups:
            g["betas"] = (0.9, rec.get("beta2", 0.95))
    return rec


def save_train_state(tr, args):
    """--save_state_at_frac (tuning only): everything needed to continue the main trajectory bit-for-bit in data order."""
    os.makedirs(os.path.dirname(args.state_path), exist_ok=True)
    st = dict(arch=tr.arch, seed=tr.seed, step=tr.step, tokens_total=tr.tokens_total, rec=dict(tr.rec), budget=BUDGET,
              model={k: v.detach().to("cpu", copy=True) for k, v in tr.model.state_dict().items()}, opt=_cpu(tr.opt.state_dict()),
              ema=None if tr.ema is None else [e.detach().to("cpu", copy=True) for e in tr.ema], ema_beta=tr.ema_beta,
              ema_extra={b: (None if v is None else [e.detach().to("cpu", copy=True) for e in v]) for b, v in tr.ema_extra.items()},
              ema_extra_betas=list(tr.ema_extra_betas), hist=list(tr.hist), evals=list(tr.evals), lr_ramps=list(tr.lr_ramps),
              rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                       numpy=np.random.get_state(), python=random.getstate()))
    tmp = args.state_path + ".tmp"
    torch.save(st, tmp)
    os.replace(tmp, args.state_path)


def load_train_state(tr, path, rec, args):
    """--init_state (tuning only): resume a saved state. The new --recipe may differ ONLY in the decay part (shape / floor), and its
    decay must not have started before the saved step, so every step up to the save point is the one the state was trained with."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    assert st["arch"] == tr.arch and st["seed"] == tr.seed and st["budget"] == BUDGET, (st["arch"], st["seed"], st["budget"])
    for k in ("peak_lr", "wd", "clip", "decay_start"):
        assert abs(float(st["rec"][k]) - float(rec[k])) < 1e-12, f"--init_state: recipe {k} {rec[k]} != saved {st['rec'][k]}"
    # the last trained step (index step-1) ran at progress (tokens_total - TOK_PER_STEP)/BUDGET; the decay must not have started there
    last_p = (st["tokens_total"] - TOK_PER_STEP) / BUDGET
    assert float(rec["decay_start"]) > last_p, f"decay_start {rec['decay_start']} <= progress {last_p} of the last saved step"
    assert sorted(st["ema_extra_betas"]) == sorted(tr.ema_extra_betas), "--ema_extra_betas must match the saved state"
    tr.model.load_state_dict({k: v.to(tr.device) for k, v in st["model"].items()})
    tr.opt.load_state_dict(st["opt"])
    dev = lambda L: None if L is None else [e.to(tr.device) for e in L]
    tr.ema = dev(st["ema"]); tr.ema_extra = {b: dev(v) for b, v in st["ema_extra"].items()}
    tr.step, tr.tokens_total = int(st["step"]), int(st["tokens_total"])
    tr.hist, tr.evals, tr.lr_ramps = list(st["hist"]), list(st["evals"]), list(st["lr_ramps"])
    torch.set_rng_state(st["rng"]["torch"]); np.random.set_state(st["rng"]["numpy"]); random.setstate(st["rng"]["python"])
    if st["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["rng"]["cuda"])
    tr.resumed_from = dict(step=tr.step, tokens_total=tr.tokens_total, rec=st["rec"])
    print(f"[init_state] resumed {path} at step {tr.step} p={tr.p:.5f}; recipe {rec}", flush=True)


STEP0_ALLOWED_OPS = ("set_lr",)


def step0_filter(ops):
    """--step0_decision: at the step-0 decision only set_lr (peak_lr / lr_mult = the warmup target) is applied. Every other op
    (start_decay, set_wd, set_clip, set_params, set_final_weights, rollback, ...) is refused: not applied, returned separately
    so the harness logs it and the controller can note it in its memory. Returns (applied_ops, refused_ops)."""
    ok, refused = [], []
    for o in ops:
        if o.get("op") in STEP0_ALLOWED_OPS and ("peak_lr" in o or "lr_mult" in o):
            ok.append(o)
        else:
            refused.append(o)
    return ok, refused


def decision_points(args, controller):
    """Decision fractions (shared by run() and src/schedule_diff.py). Regular cadence points, plus agent-only
    --extra_decision_fracs, plus (--step0_decision) one decision at progress 0.0 before the first optimizer step."""
    if controller is None:
        return []
    n_dec = int(round(1 / args.cadence)) - 1
    dec_points = [(i + 1) * args.cadence for i in range(n_dec)]
    if args.extra_decision_fracs:
        # agent-only extra decision points (e.g. 0.03 = right after warmup); sorted, de-duplicated, contiguous indices
        extra = [float(x) for x in args.extra_decision_fracs.split(",") if x.strip()]
        dec_points = sorted(set(round(x, 6) for x in dec_points + extra))
    if getattr(args, "step0_decision", False):
        dec_points = [0.0] + [x for x in dec_points if x > 1e-9]
    return dec_points


def run(args, controller):
    rec = json.loads(args.recipe)
    tr = Trainer(args.arch, args.seed, rec)
    tr.probe_min_frac = float(getattr(args, "probe_min_frac", 0.0) or 0.0)
    tr.uw_fix = bool(getattr(args, "uw_fix", False)) and controller is not None
    tr.ema_extra_betas = [float(x) for x in (getattr(args, "ema_extra_betas", "") or "").split(",") if x.strip()]
    tr.final_at_end = bool(getattr(args, "final_at_end", False)) and controller is not None
    tr.lr_ramp_steps = int(getattr(args, "lr_ramp_steps", 0) or 0)
    hook = None  # --test_set_lr "FRAC:LR" (smoke tests only, no controller): issue set_lr LR once at budget fraction FRAC
    if getattr(args, "test_set_lr", None):
        assert controller is None and args.out_dir != "results", "--test_set_lr is a smoke hook: no controller, out_dir != results"
        hook = [float(x) for x in args.test_set_lr.split(":")]
    # Iteration 18 (tuning only, default off): --save_state_at_frac F stops the run at the first step boundary with progress >= F and
    # saves the full training state (weights, AdamW state, all EMAs, step = data index, tokens, hist, RNG); --init_state PATH resumes
    # such a state under a (possibly different) --recipe, so cooldown branches share the identical pre-decay weights.
    save_frac = getattr(args, "save_state_at_frac", None)
    init_state = getattr(args, "init_state", None)
    if save_frac is not None or init_state:
        assert controller is None and args.out_dir != "results", "--save_state_at_frac/--init_state are tuning-only: no controller, out_dir != results"
    if init_state:
        load_train_state(tr, init_state, rec, args)
    # Iteration 19 (tuning only, default off): --resume_ops JSON list = the ops an agent would issue at the decision that coincides
    # with the saved state (the 60% decision); applied right after resume through the SAME apply_ops() used for agent decisions.
    resume_ops = json.loads(args.resume_ops) if getattr(args, "resume_ops", None) else None
    if resume_ops is not None:
        assert init_state and controller is None and args.out_dir != "results", "--resume_ops is tuning-only: needs --init_state, out_dir != results"
        rec_before = dict(tr.rec)
        tr.rec = apply_ops(tr.rec, resume_ops, tr)
        tr.resume_ops_applied = dict(ops=resume_ops, rec_before=rec_before, rec_after=dict(tr.rec), step=tr.step, progress=round(tr.p, 5),
                                     opt_betas=[list(g["betas"]) for g in tr.opt.param_groups])
        print(f"[resume_ops] step {tr.step} p={tr.p:.5f} ops={resume_ops} rec_after={tr.rec} betas={tr.opt.param_groups[0]['betas']}", flush=True)
    if tr.uw_fix:
        tr.set_uw_ref()
    t0 = time.time()
    dec_points = decision_points(args, controller)
    step0 = bool(getattr(args, "step0_decision", False)) and controller is not None
    if getattr(args, "scripted_ops", None):
        assert args.controller == "scripted" and args.out_dir != "results", "--scripted_ops is a smoke/gate hook: out_dir != results"
    if controller is not None and hasattr(controller, "set_decision_points"):
        controller.set_decision_points(dec_points)
    st = dict(di=0, last_dec_step=0)
    log = []
    sched_ops = None
    tr.scheduled_applied = []
    if getattr(args, "scheduled_ops", None):
        assert controller is None, "--scheduled_ops is for scripted static arms (no controller)"
        sched_ops = sorted((float(k), v) for k, v in json.loads(args.scheduled_ops).items())

    def decision():
        di = st["di"]
        v = evaluate(tr.model, tr.vb)
        tr.evals.append((tr.tokens_total, tr.step, v))
        tr.snapshot(di)
        at_step0 = step0 and tr.step == 0 and not tr.hist
        rep = tr.report_step0() if at_step0 else tr.report(st["last_dec_step"])
        td = time.time()
        pre_tools = []
        is_final = args.final_review and di == len(dec_points) - 1
        if is_final:
            # flag-gated finalization decision: free forward-only evidence, computed before the agent is called
            rep["final_review"], pre_tools = tr.final_review_evidence(v)
            if tr.final_at_end:
                rep["final_review"]["budget_exhausted"] = True
        out = controller.decide(di, rep, tr)
        out["tools_used"] = pre_tools + [t for t in out.get("tools_used", []) if t not in pre_tools]
        ops = out["ops"]
        ignored = None
        if tr.final_at_end and is_final:
            # budget exhausted: only set_final_weights can change the outcome (no rollback / recipe change after training)
            ignored = [o for o in ops if o.get("op") != "set_final_weights"]
            ops = [o for o in ops if o.get("op") == "set_final_weights"]
            from controllers import action_name
            out["action"] = action_name(ops)
        refused = None
        if at_step0:
            ops, refused = step0_filter(ops)
            from controllers import action_name
            out["action"] = action_name(ops)
            if refused and hasattr(controller, "note_refused"):
                controller.note_refused(di, refused)
        n_ramps = len(tr.lr_ramps)
        tr.rec = apply_ops(tr.rec, ops, tr)
        if tr.uw_fix:
            tr.set_uw_ref()
        entry = dict(decision_index=di, tokens_seen=tr.tokens_total, progress=round(tr.p, 4), val_loss=round(v, 4),
                     action=out["action"], action_args={"ops": ops} if ops else {}, tools_used=out.get("tools_used", []),
                     tool_results=out.get("tool_results"), final_review=rep.get("final_review"), agent_backend=controller.backend, model=getattr(controller, "model", None),
                     agent_tokens=out.get("agent_tokens", 0), wall_clock_s=round(time.time() - td, 1),
                     rationale=out.get("rationale", ""), hypothesis=out.get("hypothesis", ""), recipe_after=dict(tr.rec))
        if tr.lr_ramp_steps > 0:  # flag-gated: ramp created by this decision's ops (None = none)
            entry["lr_ramp"] = tr.lr_ramps[-1] if len(tr.lr_ramps) > n_ramps else None
        if tr.uw_fix:  # flag-gated: keep the ratios the agent saw (iteration-6 runs, job 2343684, predate this line)
            entry["uw_report"] = rep.get("update_to_weight_ratio_since_last_decision")
        rp = out.get("replay")
        if rp is not None:  # --replay_decisions: the source run's logged CLI decision, re-issued verbatim (no CLI call now)
            if not getattr(args, "budget_steps", None) and rp["logged_tokens_seen"] != tr.tokens_total:
                raise RuntimeError(f"replay: decision {di} at tokens_total={tr.tokens_total}, logged {rp['logged_tokens_seen']}")
            entry.update(agent_backend=rp["agent_backend"], model=rp["model"], wall_clock_s=rp["wall_clock_s"], replayed=True,
                         replay_source=rp["replay_source"], replay_job=rp["replay_job"],
                         replay_fidelity=dict(val_loss_source=rp["logged_val_loss"], abs_diff=round(abs(round(v, 4) - rp["logged_val_loss"]), 4)))
        elif getattr(controller, "replay", None) is not None:
            entry["replayed"] = False
        if at_step0:  # flag-gated (--step0_decision)
            entry["step0_decision"] = True
            entry["op_refused"] = refused or []
        if ignored is not None:
            entry["ignored_ops_after_budget"] = ignored
            entry["final_mode_after"] = dict(tr.final_mode)
        log.append(entry)
        with open(args.decision_log, "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"[decision {di}] p={tr.p:.3f} val={v:.4f} action={out['action']} ops={ops} tools={entry['tools_used']}", flush=True)
        st["di"] = di + 1; st["last_dec_step"] = tr.step

    if step0 and dec_points and dec_points[0] == 0.0:
        decision()  # step-0 decision: before the first optimizer step (initial weights, no training tokens)
    while tr.can_step():
        if getattr(args, "test_max_steps", None) and tr.step >= args.test_max_steps:
            break
        tr.train_step()
        tr.step += 1
        tr.update_ema()
        if save_frac is not None and tr.p >= save_frac - 1e-9:
            save_train_state(tr, args)
            tr.saved_at = dict(step=tr.step, tokens_total=tr.tokens_total)
            if getattr(args, "save_state_continue", False):  # generalization tuning: keep training to the full budget
                print(f"[save_state] step {tr.step} p={tr.p:.5f} -> {args.state_path}; continuing to the full budget", flush=True)
                save_frac = None
            else:
                print(f"[save_state] step {tr.step} p={tr.p:.5f} -> {args.state_path}; stopping (tuning stable phase)", flush=True)
                break
        if sched_ops and tr.p >= sched_ops[0][0] - 1e-9:
            # --scheduled_ops (static_agent_recipe arm, no controller): ops applied at the first step boundary with progress >= frac,
            # i.e. exactly where an agent decision at that fraction fires, through the same apply_ops()
            frac, ops = sched_ops.pop(0)
            rec_before = dict(tr.rec)
            tr.rec = apply_ops(tr.rec, ops, tr)
            tr.scheduled_applied.append(dict(frac=frac, step=tr.step, progress=round(tr.p, 5), ops=ops, rec_before=rec_before,
                                             rec_after=dict(tr.rec), opt_betas=list(tr.opt.param_groups[0]["betas"])))
            print(f"[scheduled_ops] step {tr.step} p={tr.p:.5f} ops={ops} rec={tr.rec}", flush=True)
        if hook is not None and tr.p >= hook[0] - 1e-9:
            tr.rec = apply_ops(tr.rec, [dict(op="set_lr", peak_lr=hook[1])], tr)
            print(f"[test_set_lr] step {tr.step} p={tr.p:.4f} set_lr {hook[1]} ramps={tr.lr_ramps}", flush=True)
            hook = None
        if controller is not None and st["di"] < len(dec_points) and tr.p >= dec_points[st["di"]] - 1e-9:
            decision()
        elif tr.step % 500 == 0:
            print(f"step {tr.step} tok={tr.tokens_total/1e6:.1f}M loss={tr.hist[-1]['loss']:.4f} lr={tr.hist[-1]['lr']:.2e} gn={tr.hist[-1]['gnorm']:.2f} t={time.time()-t0:.0f}s", flush=True)
    if controller is not None and tr.final_at_end and st["di"] == len(dec_points) - 1:
        # budget could not be hit exactly (e.g. batch_mult > 1 leaves < one step of tokens): run the end decision now
        print(f"[final_at_end] post-loop end-of-budget decision at tokens_total={tr.tokens_total}", flush=True)
        decision()
    if sched_ops and all(f >= 1.0 - 1e-9 for f, _ in sched_ops):
        # --scheduled_ops at 100% (e.g. set_final_weights) when the budget cannot be hit exactly (batch_mult > 1): apply at the end,
        # mirroring the agent's post-loop end-of-budget decision
        for frac, ops in sched_ops:
            rec_before = dict(tr.rec)
            tr.rec = apply_ops(tr.rec, ops, tr)
            tr.scheduled_applied.append(dict(frac=frac, step=tr.step, progress=round(tr.p, 5), ops=ops, rec_before=rec_before,
                                             rec_after=dict(tr.rec), post_loop=True))
        sched_ops = []
    sd = tr.final_state()
    m = copy.deepcopy(tr.model); m.load_state_dict(sd)
    vfinal = evaluate(m, tr.vb_final)
    vlast = evaluate(tr.model, tr.vb_final)
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    torch.save(dict(arch=args.arch, cfg=ARCHS[args.arch], state_dict={k: v.detach().to("cpu", torch.bfloat16) for k, v in sd.items()},
                    final_mode=tr.final_mode), args.ckpt)
    summ = dict(arm=args.arm, arm_type=args.arm_type, arch=args.arch, seed=args.seed, checkpoint=os.path.relpath(args.ckpt, ROOT),
                token_budget=BUDGET, tokens_processed_total=tr.tokens_total, main_steps=tr.step,
                decision_log=os.path.relpath(args.decision_log, ROOT) if controller is not None else None,
                val_loss=round(vfinal, 5), val_loss_last_weights=round(vlast, 5), final_mode=tr.final_mode,
                start_recipe=rec, final_recipe=tr.rec, wall_s=round(time.time() - t0, 1), n_decisions=len(log),
                agent_tokens_total=sum(e["agent_tokens"] for e in log), gpu=torch.cuda.get_device_name(0),
                hist=[dict(s=x["step"], t=x["tokens_total"], l=round(x["loss"], 4), lr=x["lr"]) for x in tr.hist[::5]],
                evals=tr.evals)
    if controller is not None and getattr(controller, "prior_v3_logged", None):  # iteration 14: exact prior block shown to the agent
        summ["lr_prior_v3"] = dict(path=args.lr_prior_v3, text=controller._lr_prior_text())
    if controller is not None and getattr(controller, "cooldown_opt_text", None):  # iteration 19: exact paragraph shown to the agent
        summ["cooldown_opt_prior"] = dict(path=args.cooldown_opt_prior, text=controller.cooldown_opt_text)
    if step0:
        summ["step0_decision"] = True
    if getattr(args, "scripted_ops", None):
        summ["scripted_ops"] = args.scripted_ops
    if getattr(args, "scheduled_ops", None):  # generalization study: static_agent_recipe arm
        summ["scheduled_ops"] = json.loads(args.scheduled_ops)
        summ["scheduled_applied"] = tr.scheduled_applied
        assert len(tr.scheduled_applied) == len(summ["scheduled_ops"]), "not every scheduled op fired"
    if getattr(args, "task", "gpt2_fineweb") != "gpt2_fineweb":
        summ["task"] = args.task
        if controller is not None and hasattr(controller, "task"):  # which task each evidence block came from (6: information confound)
            summ["prior_sources"] = dict(lr_prior_v3=getattr(controller, "prior_v3_source", None),
                                         cooldown_opt_prior=getattr(controller, "cooldown_source", None))
        summ["warmup"] = WARMUP
        summ["init_weights"] = INIT_WEIGHTS and os.path.relpath(INIT_WEIGHTS, ROOT)
    if tr.lr_ramp_steps > 0:
        summ["lr_ramp_steps"] = tr.lr_ramp_steps
        summ["lr_ramps"] = tr.lr_ramps
    if getattr(args, "save_state_at_frac", None) is not None and getattr(args, "save_state_continue", False):  # generalization tuning
        summ["saved_state"] = dict(path=os.path.relpath(args.state_path, ROOT), at_frac=args.save_state_at_frac, continued=True,
                                   **getattr(tr, "saved_at", {}))
    elif save_frac is not None:  # flag-gated (tuning only)
        summ["saved_state"] = dict(path=os.path.relpath(args.state_path, ROOT), at_frac=save_frac, step=tr.step, tokens_total=tr.tokens_total)
    if init_state:  # flag-gated (tuning only): branch provenance + end-of-budget val of last weights and every EMA on vb_final
        summ["init_state"] = dict(path=os.path.relpath(os.path.abspath(init_state), ROOT), resumed_step=tr.resumed_from["step"],
                                  resumed_tokens_total=tr.resumed_from["tokens_total"], saved_recipe=tr.resumed_from["rec"])
        be = dict(last=round(vlast, 5))
        for b in tr.available_betas():
            e = tr.ema_params(b)
            be[f"ema_{b:g}"] = None if e is None else round(tr.eval_weights_on(tr.vb_final, params=e), 5)
        summ["branch_eval_val_final_split"] = be
    if getattr(tr, "resume_ops_applied", None) is not None:  # flag-gated (iteration 19, tuning only)
        summ["resume_ops"] = tr.resume_ops_applied
        summ["applied_wd_last_step"] = tr.opt.param_groups[0]["weight_decay"]
        summ["applied_betas_last_step"] = list(tr.opt.param_groups[0]["betas"])
    if getattr(args, "test_set_lr", None) or getattr(args, "test_max_steps", None):
        summ["test_hook"] = dict(test_set_lr=args.test_set_lr, test_max_steps=args.test_max_steps)
    if getattr(args, "replay_decisions", None) and controller is not None:
        summ["replay_decisions"] = args.replay_decisions
        summ["replayed_decisions"] = [e["decision_index"] for e in log if e.get("replayed")]
    if tr.final_at_end and controller is not None:  # attribution only; computed after the decision, never shown to the agent
        summ["final_candidates_val_final_split"] = tr.final_candidates(tr.vb_final)
        summ["final_decision_progress"] = log[-1]["progress"] if log else None
    with open(args.summary, "w") as f:
        json.dump(summ, f)
    print("FINAL", json.dumps({k: summ[k] for k in ["arm", "seed", "val_loss", "tokens_processed_total", "wall_s"]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--arm_type", required=True)
    ap.add_argument("--arch", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recipe", required=True, help="JSON recipe")
    ap.add_argument("--controller", default="none", choices=["none", "frozen", "rule", "random", "claude", "scripted"])
    ap.add_argument("--cadence", type=float, default=0.1)
    ap.add_argument("--extra_decision_fracs", default="", help="comma-separated extra decision fractions (agent arms only; default none)")
    ap.add_argument("--variant", default="full", help="agent design variant")
    ap.add_argument("--lr_prior", action="store_true", help="add the LR prior-evidence block to the Claude agent prompt (agent only)")
    ap.add_argument("--lr_prior_v3", default=None,
                    help="with --lr_prior: path to the tuning-seed prior table (results/tuning/prior_table.json); replaces the 6.5M-sweep "
                         "paragraph with the full-budget tuning table + OBJECTIVE sentence + FIELD NOTE (agent only; default off)")
    ap.add_argument("--final_review", action="store_true",
                    help="at the LAST decision point, pre-compute EMA/averaging evals and show a finalization block (agent only)")
    ap.add_argument("--probe_min_frac", type=float, default=0.0,
                    help="branch_probe is refused (no tokens charged) at decisions with progress below this fraction (agent only; 0 = off)")
    ap.add_argument("--uw_fix", action="store_true",
                    help="report update/weight ratios vs the PREVIOUS decision's weights plus segment steps/LR (agent only; default off = legacy all-zero field)")
    ap.add_argument("--ema_extra_betas", default="",
                    help="comma-separated extra EMA betas (updated every 5 steps like the 0.98 EMA); selectable via set_final_weights beta (default none)")
    ap.add_argument("--final_at_end", action="store_true",
                    help="with --final_review and a 1.0 entry in --extra_decision_fracs: the finalization decision runs after the last training step (agent only)")
    ap.add_argument("--replay_decisions", default=None,
                    help="agent only: directory with decisions/ and agent_raw/ logs of an earlier run (plus job.json); every decision "
                         "except the last re-issues the logged response for the same index instead of calling the CLI (hard failure on mismatch)")
    ap.add_argument("--replay_arm", default="claude_agent", help="arm name of the replay source logs")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--lr_ramp_steps", type=int, default=0,
                    help="LR increases from set_lr/lr_mult ramp linearly from the current LR to the new schedule over N main steps "
                         "(no token cost); decreases stay immediate (default 0 = legacy instant change)")
    ap.add_argument("--test_set_lr", default=None, help="SMOKE ONLY (no controller, out_dir != results): 'FRAC:LR' issues set_lr LR once at FRAC")
    ap.add_argument("--test_max_steps", type=int, default=None, help="SMOKE ONLY: stop after this many main steps (budget/p unchanged)")
    ap.add_argument("--step0_decision", action="store_true",
                    help="agent only: add one decision at progress 0.0 before the first optimizer step, where only set_lr (the warmup "
                         "target) is applied and every other op is refused (default off = byte-identical behaviour)")
    ap.add_argument("--scripted_ops", default=None,
                    help="SMOKE/GATE ONLY (--controller scripted, out_dir != results): JSON {decision_index: [ops]}; other decisions continue")
    ap.add_argument("--save_state_at_frac", type=float, default=None,
                    help="TUNING ONLY (no controller, out_dir != results): save the full training state at the first step with progress "
                         ">= F to <out_dir>/state/<name>_f<F>.pt and stop (default off)")
    ap.add_argument("--init_state", default=None,
                    help="TUNING ONLY (no controller, out_dir != results): resume a --save_state_at_frac state; --recipe may change only "
                         "the decay shape / floor (default off)")
    ap.add_argument("--cooldown_opt_prior", default=None,
                    help="path to results/tuning/prior_table_v5.json: adds the COOLDOWN OPTIMIZER EVIDENCE paragraph (paired cooldown "
                         "optimizer-op branches on tuning seeds) to every prompt (agent only; default off = prompt byte-identical)")
    ap.add_argument("--resume_ops", default=None,
                    help="TUNING ONLY (with --init_state, no controller, out_dir != results): JSON list of agent ops (e.g. "
                         "'[{\"op\":\"set_wd\",\"wd\":0.2}]') applied via apply_ops right after resume (default off)")
    ap.add_argument("--budget_steps", type=int, default=None)
    ap.add_argument("--out_dir", default="results")
    # ---- generalization study (all default off / legacy) ----
    ap.add_argument("--task", default="gpt2_fineweb", choices=sorted(TASKS_MOD.TASKS),
                    help="src/tasks.py: architecture, data files, budget, warmup and pretrained init of the task (default = original study)")
    ap.add_argument("--save_state_continue", action="store_true",
                    help="TUNING ONLY: with --save_state_at_frac, save the state and keep training to the full budget")
    ap.add_argument("--scheduled_ops", default=None,
                    help="static scripted arm (no controller): JSON {frac: [ops]} applied through apply_ops at the first step with progress >= frac")
    a = ap.parse_args()
    global BUDGET_STEPS, BUDGET, WARMUP, TRAIN_FILES, VAL_FILE, INIT_WEIGHTS
    if a.task != "gpt2_fineweb":
        assert a.out_dir != "results", "generalization tasks write under their own out_dir (never results/ckpt or the manifest)"
        tk = TASKS_MOD.get(a.task)
        if a.arch is None:
            a.arch = tk["arch"]
        assert a.arch == tk["arch"], (a.arch, tk["arch"])
        BUDGET_STEPS = tk["budget_steps"]; BUDGET = BUDGET_STEPS * TOK_PER_STEP; WARMUP = tk["warmup"]
        TRAIN_FILES = [TASKS_MOD.path(f) for f in tk["train"]]; VAL_FILE = TASKS_MOD.path(tk["val"])
        INIT_WEIGHTS = TASKS_MOD.path(tk["init"]) if tk["init"] else None
    elif a.arch is None:
        a.arch = "gpt2_small"
    if a.budget_steps:
        BUDGET_STEPS = a.budget_steps; BUDGET = BUDGET_STEPS * TOK_PER_STEP
    name = f"{a.arm}_{a.arch}_s{a.seed}"
    # default out_dir=results keeps the legacy paths; any other out_dir (e.g. results/tuning) gets its own ckpt/ and decisions/
    a.ckpt = os.path.join(ROOT, "results/ckpt" if a.out_dir == "results" else os.path.join(a.out_dir, "ckpt"), name + ".pt")
    a.decision_log = os.path.join(ROOT, "results/decisions" if a.out_dir == "results" else os.path.join(a.out_dir, "decisions"), name + ".jsonl")
    a.summary = os.path.join(ROOT, a.out_dir, "runs", name + ".json")
    if a.save_state_at_frac is not None:
        a.state_path = os.path.join(ROOT, a.out_dir, "state", f"{name}_f{a.save_state_at_frac:g}.pt")
    os.makedirs(os.path.dirname(a.decision_log), exist_ok=True); os.makedirs(os.path.dirname(a.summary), exist_ok=True)
    if os.path.exists(a.decision_log):
        os.remove(a.decision_log)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    ctrl = None
    if a.controller != "none":
        from controllers import make_controller
        ctrl = make_controller(a)
    try:
        run(a, ctrl)
    except Exception:
        import traceback; traceback.print_exc()
        sys.exit(1)


def chain_next():
    """After a run, continue with the next unclaimed item of results/queue2.json (added mid-session) in this process slot."""
    import shlex
    qf = os.path.join(ROOT, "results/queue2.json")
    if not os.path.exists(qf):
        return
    for it in json.load(open(qf)):
        c = os.path.join(ROOT, "results/claims", it["name"])
        if os.path.exists(c):
            continue
        args = it.get("args")
        if "followup" in it:
            vals = {}
            for lr in it["lrs"]:
                f = os.path.join(ROOT, f"results/runs/adamw_{it['followup']}_lr{lr:g}_{it['arch']}_s0.json")
                if os.path.exists(f):
                    vals[lr] = json.load(open(f))["val_loss"]
            if len(vals) < len(it["lrs"]):
                continue
            best = min(vals, key=vals.get)
            rec = (dict(peak_lr=best, wd=0.1, clip=1.0, decay_start=0.6, decay_shape="linear", min_lr_ratio=0.0) if it["followup"] == "wsd"
                   else dict(peak_lr=best, wd=0.1, clip=1.0, decay_start=0.05, decay_shape="cosine", min_lr_ratio=0.1))
            args = f"--arm adamw_{it['followup']}_lr{best:g} --arm_type static --arch {it['arch']} --seed {it['seed']} --recipe '{json.dumps(rec)}'"
        try:
            os.mkdir(c)
        except FileExistsError:
            continue
        print("CHAIN ->", it["name"], args, flush=True)
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)] + shlex.split(args))


def acquire_gpu_slot(max_slots=3):
    """Limit concurrent runs per physical GPU (memory). Blocks until one of max_slots flock slots is free."""
    import fcntl, socket
    gpu = os.environ.get("SLURM_JOB_ID", "x") + "_" + os.environ.get("CUDA_VISIBLE_DEVICES", "x").split(",")[0]
    d = os.path.join(ROOT, "results/locks"); os.makedirs(d, exist_ok=True)
    while True:
        for i in range(max_slots):
            f = open(os.path.join(d, f"{socket.gethostname()}_gpu{gpu}_{i}"), "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except OSError:
                f.close()
        time.sleep(5)


if __name__ == "__main__":
    main()
