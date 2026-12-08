#!/usr/bin/env python3
"""Variance-reduced optimizers for Track B (ported from Zeno / LOD optim.py).

Implements `MARSMuon` (arXiv:2510.21800) for 2D block weight matrices and
`AdEMAMix` (arXiv:2409.03137) for embeddings, norms, GAB, and heads.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization for 2D gradient matrices."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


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
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            gamma=gamma,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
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
            vr_scale = gamma * (beta / max(1e-6, 1.0 - beta))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                    c = g
                    state["prev_g"] = g.detach().clone()
                else:
                    prev_g = state["prev_g"]
                    c = g + vr_scale * (g - prev_g)
                    prev_g.copy_(g)
                buf = state["buf"]
                buf.mul_(beta).add_(c, alpha=1.0 - beta)
                upd = c.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                scale = math.sqrt(max(1.0, p.shape[0] / float(p.shape[1])))
                p.add_(orth, alpha=-lr * scale)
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
