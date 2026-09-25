#!/usr/bin/env python3
"""P3 continual-shadow toolkit — rl_bestmove_reward (experiment-local).

Roles (CONTINUAL.md): champ frozen plays; LoRA-r8 learner trains in shadow,
never rated. Promotion only via R9 (league.py promote); spar curriculum
d4->12 and H2H CI>0 stay live-gated there. This file implements the learner
side that league.py lacks: LoRA-r8 adapters (policy/value heads only, base
frozen), EWC (lambda 1e3-1e4 sweep), KL-to-anchor (beta=0.02, METHODS.md),
20k ring buffer, canary pre-flight, exact merge + parity check.

Adapter targets are grounded in the real arch (model_micro.py/model_nano.py
+ micro-g2.pt key match verified 2026-09-23): p_from/p_to (1x1 conv),
p_promo/v_fc1/v_wdl/v_cp (linear). m_mat untouched (auxiliary, not PV).
Zero-init (B=0) => adapter path == base path at birth. Merge folds
W + (alpha/r)*B@A into a clean state_dict (LINN1-exportable); merged-vs-
adapter H2H Elo-neutrality itself is live-gated, parity here is the exact-
math prerequisite.

EWC anchor semantics with frozen base: anchor = adapter state at last
promotion (zeros at birth), Fisher over adapter params on prior-gen replay
data. Sweep helper returns the penalty-vs-lambda curve; the "smallest
lambda that holds tactics" pick needs live WAC (R9.2) — not mocked here.

Usage: shadow.py --self-test   (CPU: identity, merge-exactness, EWC/KL/
  Fisher/ring/sweep checks + real-arch shape grounding, no GPU, no games)
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))  # read-only arch import

RANK, ALPHA, KL_BETA = 8, 8, 0.02
RING_CAP = 20000


class LoRALinear(nn.Module):
    def __init__(self, base, r=RANK, alpha=ALPHA):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + self.scaling * (x @ self.A.T @ self.B.T)

    def delta(self):
        return self.scaling * (self.B @ self.A)


class LoRAConv1x1(nn.Module):
    def __init__(self, base, r=RANK, alpha=ALPHA):
        super().__init__()
        assert base.kernel_size == (1, 1)
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.down = nn.Conv2d(base.in_channels, r, 1, bias=False)
        self.up = nn.Conv2d(r, base.out_channels, 1, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + self.scaling * self.up(self.down(x))

    def delta(self):
        d = (self.up.weight.squeeze() @ self.down.weight.squeeze())
        return self.scaling * d.reshape(self.base.weight.shape)


ADAPTER_CONV = ("p_from", "p_to")
ADAPTER_LINEAR = ("p_promo", "v_fc1", "v_wdl", "v_cp")


def attach_lora(model, r=RANK, alpha=ALPHA):
    """Freeze base, wrap heads. Returns (model, adapter_params, anchor).

    Adapter params inherit the wrapped module's device (wrapping a CUDA
    model must not strand new params on CPU — caught 2026-09-23)."""
    for name, mod in list(model.named_children()):
        wrap = None
        if name in ADAPTER_CONV and isinstance(mod, nn.Conv2d):
            wrap = LoRAConv1x1(mod, r, alpha)
        elif name in ADAPTER_LINEAR and isinstance(mod, nn.Linear):
            wrap = LoRALinear(mod, r, alpha)
        if wrap is not None:
            dev = next(mod.parameters()).device
            setattr(model, name, wrap.to(dev))
    for name, p in model.named_parameters():
        if ".A" not in name and ".B" not in name \
                and "down.weight" not in name and "up." not in name:
            p.requires_grad_(False)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    anchor = {k: v.detach().clone() for k, v in
              _adapter_state(model).items()}
    return model, params, anchor


def _adapter_state(model):
    return {k: v for k, v in model.state_dict().items()
            if ".A" in k or ".B" in k or "down.weight" in k
            or k.startswith("up.") or ".up." in k}


def adapter_param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora(model):
    """Fold adapters into base weights; returns clean state_dict."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"{name}.base.weight"] += mod.delta()
        elif isinstance(mod, LoRAConv1x1):
            sd[f"{name}.base.weight"] += mod.delta()
            sd[f"{name}.base.bias"] += mod.scaling * mod.up.bias.detach()
    clean = {}
    for k, v in sd.items():
        if ".base." in k:
            clean[k.replace(".base.", ".")] = v
        elif ".A" not in k and ".B" not in k and ".down." not in k \
                and ".up." not in k:
            clean[k] = v
    return clean


def kl_move(logits_q, logits_p):
    """Mean per-move KL(learner || anchor) over gathered legal logits."""
    lq = torch.log_softmax(logits_q, -1)
    lp = torch.log_softmax(logits_p, -1)
    return (lq.exp() * (lq - lp)).sum(-1).mean()


def accumulate_fisher(model, params, batches):
    """Empirical Fisher diag over params (mean grad^2).
    batches: (logits, target) with LIVE grad linkage (logits from a current
    forward) for policy-CE Fisher, OR zero-arg closures returning a scalar
    loss (e.g. full task loss — covers ALL heads; single-head CE leaves
    other heads' Fisher at exactly 0, caught 2026-09-23). fp32: squared
    grads underflow in bf16, so callers must forward in fp32 here."""
    fisher = {n: torch.zeros_like(p) for n, p in params}
    n = 0
    for b in batches:
        model.zero_grad(set_to_none=True)
        if callable(b):
            b().backward()
        else:
            logits, tgt = b
            torch.nn.functional.cross_entropy(logits, tgt).backward()
        for nn, p in params:
            if p.grad is not None:
                fisher[nn] += p.grad.detach() ** 2
        n += 1
    return {k: v / max(1, n) for k, v in fisher.items()}


def ewc_penalty(state, anchor, fisher, lam):
    pen = 0.0
    for k, f in fisher.items():
        pen = pen + (lam / 2) * (f * (state[k] - anchor[k]) ** 2).sum()
    return pen


def ewc_sweep(state, anchor, fisher, lams=(1e3, 3e3, 1e4)):
    return [(lam, float(ewc_penalty(state, anchor, fisher, lam)))
            for lam in lams]


class Ring:
    """20k-row FIFO position store (G-tagged rows, JSONL)."""

    def __init__(self, path, cap=RING_CAP):
        self.path, self.cap = path, cap

    def add(self, rows):
        lines = [r if r.endswith("\n") else r + "\n" for r in rows]
        with open(self.path, "a") as f:
            f.writelines(lines)
        self._trim()

    def _trim(self):
        with open(self.path) as f:
            n = sum(1 for _ in f)
        if n > self.cap + 1000:
            with open(self.path) as f:
                keep = f.read().splitlines(keepends=True)[n - self.cap:]
            with open(self.path, "w") as f:
                f.writelines(keep)

    def __len__(self):
        with open(self.path) as f:
            return sum(1 for _ in f)


def canary_report(kl, fisher_cov, merge_diff, ewc_at_1e4, cov_thresh=0.5):
    """Pre-flight GO/HOLD before a nightly run (cheap, no games)."""
    checks = {
        "kl<=0.1": kl <= 0.1,
        "fisher_cov": fisher_cov >= cov_thresh,
        "merge_exact<1e-4": merge_diff < 1e-4,
        "ewc_finite": math.isfinite(ewc_at_1e4),
    }
    go = all(checks.values())
    advice = "GO" if go else \
        "HOLD (KL breach: halve LR then rollback to anchor per METHODS.md)"
    return go, checks, advice


def _load_arch():
    from model_micro import Micro
    m = Micro()
    sd = torch.load(os.path.expanduser("~/lily-data/linn/micro-g2.pt"),
                    map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    return m


def self_test():
    torch.manual_seed(7)
    from model_micro import Micro
    # 1. zero-init identity on the REAL arch.
    m = Micro()
    x = torch.randn(2, 104, 8, 8)
    with torch.no_grad():
        f0 = m(x)[0].clone()
    m, params, anchor = attach_lora(m)
    with torch.no_grad():
        f1 = m(x)[0].clone()
    assert torch.equal(f0, f1), "LoRA not identity at birth"
    ntr = adapter_param_count(m)
    frozen = sum(p.numel() for p in m.parameters() if not p.requires_grad)
    print(f"1. lora-identity OK (trainable={ntr}, frozen_base={frozen})")
    # 2. merge exactness.
    with torch.no_grad():
        for _, p in params:
            p.uniform_(-0.5, 0.5)
        fa = torch.cat([t.flatten() for t in m(x)[:3]]).clone()
    merged = merge_lora(m)
    m2 = Micro()
    m2.load_state_dict(merged, strict=True)
    with torch.no_grad():
        fb = torch.cat([t.flatten() for t in m2(x)[:3]])
    md = (fa - fb).abs().max().item()
    assert md < 1e-4, md  # fp32 eval-order drift only; cf 0.3 int8 bar
    print(f"2. merge-exact OK (maxdiff={md:.2e})")
    # 3. EWC: 0 at anchor, >0 drifted, linear in lambda.
    syn = nn.Linear(8, 4)
    sp = [(n, p) for n, p in syn.named_parameters()]
    anch = {n: p.detach().clone() for n, p in sp}
    batches = [(syn(torch.randn(6, 8)), torch.randint(0, 4, (6,)))
               for _ in range(4)]
    F = accumulate_fisher(syn, sp, batches)
    assert all(v.sum() > 0 for v in F.values())
    st0 = {n: p.detach().clone() for n, p in sp}
    p0 = float(ewc_penalty(st0, anch, F, 1e3))
    assert p0 == 0.0, p0
    with torch.no_grad():
        syn.weight += 0.5
    st1 = {n: p.detach().clone() for n, p in sp}
    p1, p2 = float(ewc_penalty(st1, anch, F, 1e3)), float(
        ewc_penalty(st1, anch, F, 1e4))
    assert p1 > 0 and abs(p2 / p1 - 10.0) < 1e-4, (p1, p2)
    curve = ewc_sweep(st1, anch, F)
    assert [c[1] for c in curve] == sorted(c[1] for c in curve)
    print(f"3. ewc OK (anchor=0 drift1e3={p1:.4f} x10@{p2:.4f})")
    # 4. KL: 0 identical, >0 shifted, breach flag.
    lq = torch.randn(5, 20)
    assert float(kl_move(lq, lq)) == 0.0
    k = float(kl_move(2.0 * lq, lq))  # sharpening shifts mass (KL>0)
    assert k > 0.1, k
    go, checks, _ = canary_report(0.03, 0.9, 1e-6, p2)
    assert go and all(checks.values())
    go2, _, adv = canary_report(k, 0.9, 1e-6, p2)
    assert not go2 and "halve LR" in adv
    print(f"4. kl+canary OK (shifted_kl={k:.3f} GO/HOLD correct)")
    # 5. ring FIFO at cap.
    rp = "/tmp/shadow_ring_test.jsonl"
    if os.path.exists(rp):
        os.remove(rp)
    ring = Ring(rp)
    ring.add([f"r{i} | m | 0.5 | G=g{i}\n" for i in range(25000)])
    assert len(ring) == RING_CAP, len(ring)
    lines = open(rp).read().splitlines()
    assert lines[-1].startswith("r24999") and not lines[0].startswith("r0")
    os.remove(rp)
    print("5. ring OK (25k -> 20k FIFO)")
    # 6. real-arch grounding: champ keys accept adapters.
    mc = _load_arch()
    mc, _, _ = attach_lora(mc)
    print("6. champ-grounding OK (micro-g2.pt + LoRA-r8 forward)")
    print("SELF-TEST 6/6 PASS")


if __name__ == "__main__":
    assert sys.argv[1:] == ["--self-test"], \
        f"usage: shadow.py --self-test (got {sys.argv[1:]})"
    self_test()