#!/usr/bin/env python3
"""Variance-reduced optimizers for Track B (ported from Zeno / LOD optim.py).

Implements `MARSMuon` (arXiv:2510.21800) for 2D block weight matrices and
`AdEMAMix` (arXiv:2409.03137) for embeddings, norms, GAB, and heads.

Optimization: `MARSMuon` groups parameters by exact `(M, N)` shape so all
blocks of the same shape run one batched `torch.bmm` orthogonalization
(`Polar Express` arXiv:2505.16932 by default, or classic `ns5`) inside a
`torch.compile` region (~4.8x faster than per-tensor Python loops), while
preserving identical per-parameter `state_dict()` layout for checkpoint resume.
"""

from __future__ import annotations

import math
from itertools import repeat
from typing import Iterable

import torch
from torch.optim import Optimizer

# Optimal degree-5 minimax coefficients for Polar Express (arXiv:2505.16932),
# pre-adjusted with the 1.01 spectral safety factor on steps 0..n-2.
_POLAR_COEFFS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)
POLAR_EXPRESS_COEFFS = tuple(
    (a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) for a, b, c in _POLAR_COEFFS_RAW[:-1]
) + (_POLAR_COEFFS_RAW[-1],)


def _ortho_batched(upd: torch.Tensor, steps: int, ortho: str = "ns5") -> torch.Tensor:
    """Batched 2D matrix orthogonalization on `(K, M, N)` via `bmm`."""
    X = upd.bfloat16()
    transposed = X.shape[1] > X.shape[2]
    if transposed:
        X = X.transpose(1, 2)
    if ortho == "polar":
        X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) * 1.01 + 1e-7)
        hs = list(POLAR_EXPRESS_COEFFS[:steps])
        if steps > len(POLAR_EXPRESS_COEFFS):
            hs += list(repeat(POLAR_EXPRESS_COEFFS[-1], steps - len(POLAR_EXPRESS_COEFFS)))
    else:
        X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
        hs = [(3.4445, -4.7750, 2.0315)] * steps
    for a, b, c in hs:
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X


def _muon_group_update(
    grads: torch.Tensor,
    bufs: torch.Tensor,
    prevs: torch.Tensor,
    vr_scale: float,
    beta: float,
    nesterov: bool,
    steps: int,
    ortho: str,
    is_first: bool,
    out_dtype: torch.dtype,
):
    c = grads if is_first else (grads + vr_scale * (grads - prevs))
    buf_next = bufs * beta + c * (1.0 - beta)
    upd = torch.lerp(c, buf_next, beta) if nesterov else buf_next
    orth = _ortho_batched(upd, steps, ortho).to(out_dtype)
    return orth, buf_next, grads


_COMPILED_MUON_UPDATE = None


def _get_muon_update_fn(device_type: str):
    global _COMPILED_MUON_UPDATE
    if device_type != "cuda":
        return _muon_group_update
    if _COMPILED_MUON_UPDATE is None:
        _COMPILED_MUON_UPDATE = torch.compile(_muon_group_update, mode="default", dynamic=False)
    return _COMPILED_MUON_UPDATE


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, ortho: str = "ns5") -> torch.Tensor:
    """5-step Newton-Schulz (or Polar Express) orthogonalization for 2D gradient matrices."""
    assert G.ndim == 2
    return _ortho_batched(G.unsqueeze(0), steps, ortho).squeeze(0).to(G.dtype)


class MARSMuon(Optimizer):
    """Variance-reduced Muon (MARS-M, arXiv:2510.21800) for 2D hidden matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.012,
        momentum: float = 0.95,
        gamma: float = 0.025,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        ortho: str = "ns5",
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            gamma=gamma,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ortho=ortho,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            gamma = group["gamma"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            ortho = group.get("ortho", "polar")
            vr_scale = gamma * (beta / max(1e-6, 1.0 - beta))

            # Group tensors by exact shape + device + dtype for batched bmm execution.
            buckets: dict[tuple, list[torch.nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                key = (tuple(p.shape), p.device.type, p.dtype)
                buckets.setdefault(key, []).append(p)

            for (shape, dev_type, dtype), ps in buckets.items():
                first_flags = ["buf" not in self.state[p] for p in ps]
                if any(first_flags) and not all(first_flags):
                    # Mixed initialization: fall back to per-tensor initialization cleanly.
                    for p in ps:
                        st = self.state[p]
                        g = p.grad
                        if "buf" not in st:
                            st["buf"] = torch.zeros_like(g)
                            st["prev_g"] = torch.empty_like(g)
                            c = g
                        else:
                            c = g + vr_scale * (g - st["prev_g"])
                        st["prev_g"].copy_(g)
                        st["buf"].mul_(beta).add_(c, alpha=1.0 - beta)
                        upd = c.lerp(st["buf"], beta) if nesterov else st["buf"]
                        orth = zeropower_via_newtonschulz5(upd, steps=ns_steps, ortho=ortho)
                        scale = math.sqrt(max(1.0, p.shape[0] / float(p.shape[1])))
                        p.add_(orth, alpha=-lr * scale)
                    continue

                is_first = all(first_flags)
                if is_first:
                    for p in ps:
                        st = self.state[p]
                        st["buf"] = torch.zeros_like(p.grad)
                        st["prev_g"] = torch.empty_like(p.grad)

                grads = torch.stack([p.grad for p in ps])
                bufs = torch.stack([self.state[p]["buf"] for p in ps])
                prevs = torch.stack([self.state[p]["prev_g"] for p in ps])
                scale = math.sqrt(max(1.0, shape[0] / float(shape[1])))
                fn = _get_muon_update_fn(dev_type)
                orths, bufs_next, prevs_next = fn(
                    grads, bufs, prevs, vr_scale, beta,
                    nesterov, ns_steps, ortho, is_first, dtype,
                )
                torch._foreach_add_(ps, list(orths.unbind(0)), alpha=-lr * scale)
                torch._foreach_copy_([self.state[p]["buf"] for p in ps], list(bufs_next.unbind(0)))
                torch._foreach_copy_([self.state[p]["prev_g"] for p in ps], list(prevs_next.unbind(0)))
        return loss


class AdEMAMix(Optimizer):
    """Dual-EMA AdamW (arXiv:2409.03137) preserving long-horizon gradient signal."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        betas: tuple[float, float, float] = (0.9, 0.95, 0.9995),
        alpha: float = 3.0,
        alpha_warmup_steps: int = 200,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            alpha_warmup_steps=alpha_warmup_steps,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2, b3 = group["betas"]
            alpha = group["alpha"]
            warmup = max(1, int(group["alpha_warmup_steps"]))
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["m1"] = torch.zeros_like(g)
                    state["m2"] = torch.zeros_like(g)
                    state["v"] = torch.zeros_like(g)
                state["step"] += 1
                t = state["step"]
                m1, m2, v = state["m1"], state["m2"], state["v"]
                m1.mul_(b1).add_(g, alpha=1.0 - b1)
                m2.mul_(b3).add_(g, alpha=1.0 - b3)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

                bc1 = 1.0 - (b1 ** t)
                bc2 = 1.0 - (b2 ** t)
                alpha_t = alpha * min(1.0, float(t) / float(warmup))
                num = (m1 / bc1) + alpha_t * m2
                denom = (v / bc2).sqrt().add_(eps)
                p.add_(num.div(denom).to(p.dtype), alpha=-lr)
        return loss
