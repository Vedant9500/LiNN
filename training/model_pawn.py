#!/usr/bin/env python3
"""Track B chess transformer (PyTorch port of d3xvn/pawn, scaled per docs/09 §8).

Architecture (docs/09_PAWN_AND_LOD_ARCHITECTURE.md §4/§8.1):
64 square tokens (+ M `<think>` registers) -> 8 pre-norm blocks with
QK-RMSNorm attention + Geometric Attention Bias (GAB), SwiGLU MLP,
ValueResidual (LOD-style: layers 1..N-1 mix their V with layer-0's V via a
learnable sigmoid gate), zero-init residual output projections ->
fp32 bilinear from/to policy head (4096 logits) + value head.
Optional training-only AuxThinkHeads (per-square check/pin bitboards +
global flags) are stripped at inference at zero cost.

Precision mapping vs upstream MLX pawn: the trainer runs the backbone under
bf16 autocast (matmuls bf16, residual stream promoted fp32) while embeddings,
final norm, pq/pk and both heads run in fp32 (enforced in forward) — the
policy logits exceed 100, where bf16 silently breaks training.

Presets:
  pawn()    exact upstream pawn config (dim96, 8 layers, 4 heads, no think,
            no ValueResidual, pawn flatten value head) — 942,057 params.
  trackb()  docs/09 §8.1 "Zeno-Chess-3M": dim192, 8 layers, 6 heads,
            policy_dim32, 4 think tokens, ValueResidual, aux heads.
"""
import json
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn_board import N_CASTLE, N_EP, N_PIECE
from triton_pawn import HAS_TRITON, triton_attn_bthd


@dataclass
class PawnConfig:
    dim: int = 192
    layers: int = 8
    heads: int = 6
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4        # channels per square after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8       # pawn flatten value head bottleneck (n_think=0 only)
    n_think: int = 4
    value_residual: bool = True
    use_aux: bool = True
    backbone_bf16: bool = True  # blocks run bf16 (upstream pawn); heads fp32


def pawn_config() -> PawnConfig:
    return PawnConfig(dim=96, layers=8, heads=4, policy_dim=32,
                      n_think=0, value_residual=False, use_aux=False,
                      value_dim=8)


def trackb_config() -> PawnConfig:
    return PawnConfig()  # defaults are the §8.1 Track B config


class RMSNorm(nn.Module):
    """Weight-only RMSNorm, eps=1e-5 (matches MLX nn.RMSNorm default)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class GAB(nn.Module):
    """Board-conditioned attention bias (upstream-identical): per-layer mixing
    weights over a shared bank of learned 64x64 templates."""

    def __init__(self, cfg: PawnConfig):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x_sq, templates):
        B = x_sq.shape[0]
        c = self.cfg
        z = x_sq.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64)


class Block(nn.Module):
    def __init__(self, cfg: PawnConfig, layer_idx: int, use_triton_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.use_triton_attn = use_triton_attn and HAS_TRITON
        self.n1 = RMSNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.qn = RMSNorm(self.head_dim)
        self.kn = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = RMSNorm(cfg.dim)
        hid = int(cfg.mlp_mult * cfg.dim)
        self.up = nn.Linear(cfg.dim, 2 * hid, bias=False)
        self.down = nn.Linear(hid, cfg.dim, bias=False)
        # LOD ValueResidual: layer 0 exposes its V; layers 1.. mix
        # v = (1-lam) * v + lam * v0 with lam = sigmoid(logit), init 0.5.
        self.vr_logit = nn.Parameter(torch.zeros(())) \
            if (cfg.value_residual and layer_idx > 0) else None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, templates, v0):
        B, T, D = x.shape
        y = self.n1(x)
        # Apply QK-RMSNorm on contiguous (B, T, H, hd) before any head transpose.
        qkv = self.qkv(y).reshape(B, T, 3, self.h, self.head_dim)
        q, k, v = self.qn(qkv[:, :, 0]), self.kn(qkv[:, :, 1]), qkv[:, :, 2]
        v0_out = v0
        if self.cfg.value_residual:
            if v0 is None:
                v0_out = v
            else:
                lam = torch.sigmoid(self.vr_logit)
                v = (1.0 - lam) * v + lam * v0
        bias = self.gab(y[:, :64], templates).to(q.dtype) if self.gab is not None else None
        if (self.use_triton_attn and q.is_cuda and self.head_dim == 32 and T <= 128
                and q.dtype in (torch.bfloat16, torch.float16)):
            a_flat = triton_attn_bthd(q, k, v, bias).reshape(B, T, D)
        else:
            b_mask = F.pad(bias, (0, T - 64, 0, T - 64)) if (bias is not None and T != 64) else bias
            a = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=b_mask, scale=self.head_dim ** -0.5,
            )
            a_flat = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a_flat)
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u), v0_out


class PawnTransformer(nn.Module):
    def __init__(self, cfg: PawnConfig, use_triton_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        assert d % cfg.heads == 0 and d % cfg.gab_pool == 0
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        self.think = nn.Parameter(torch.randn(cfg.n_think, d) * 0.02) \
            if cfg.n_think > 0 else None
        for emb in (self.piece, self.castle, self.ep):
            nn.init.normal_(emb.weight, std=0.02)
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        self.blocks = nn.ModuleList(
            Block(cfg, i, use_triton_attn=use_triton_attn) for i in range(cfg.layers)
        )
        self.norm = RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        if cfg.n_think > 0:
            # Value head on mean-pooled <think> registers (§4.3).
            self.v1 = nn.Linear(d, 64)
            self.v2 = nn.Linear(64, 1)
        else:
            # Upstream pawn flatten value head.
            self.v1 = nn.Linear(d, cfg.value_dim)
            self.v2 = nn.Linear(64 * cfg.value_dim, 64)
            self.v3 = nn.Linear(64, 1)
        if cfg.use_aux:
            self.aux_sq = nn.Linear(d, 4)
            self.aux_flag = nn.Linear(d, 3)
        else:
            self.aux_sq = None
            self.aux_flag = None

    def strip_aux_heads(self):
        """Remove training-only aux heads (zero inference cost, docs/09 §5)."""
        self.aux_sq = None
        self.aux_flag = None
        self.cfg.use_aux = False

    def forward(self, boards, aux, return_aux: bool = False):
        """boards (B,64) long, aux (B,2) long -> (policy (B,4096) fp32,
        value logit (B,) fp32 [, aux_sq (B,64,4), aux_flag (B,3)] fp32)."""
        B = boards.shape[0]
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        if self.think is not None:
            x = torch.cat([x, self.think.unsqueeze(0).expand(B, -1, -1)], dim=1)
        # Upstream pawn precision split, self-contained in forward: blocks run
        # bf16 on CUDA (residual stream included — avoids an autocast cast at
        # every norm/linear), embeddings/heads stay fp32. CPU runs pure fp32.
        use_bf16 = self.cfg.backbone_bf16 and x.device.type == "cuda"
        if use_bf16:
            x = x.bfloat16()
        v0 = None
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=use_bf16):
            for blk in self.blocks:
                x, v0 = blk(x, self.templates, v0)
        # Heads in fp32 even under bf16 autocast (logits exceed 100).
        with torch.autocast(device_type=x.device.type, enabled=False):
            xn = self.norm(x.float())
            pol = self.pq(xn[:, :64]) @ self.pk(xn[:, :64]).transpose(-1, -2) \
                * self.cfg.policy_dim ** -0.5
            if self.cfg.n_think > 0:
                val = self.v2(F.gelu(self.v1(xn[:, 64:].mean(1)))).squeeze(-1)
            else:
                v = F.gelu(self.v2(F.gelu(self.v1(xn)).reshape(B, -1)))
                val = self.v3(v).squeeze(-1)
            if return_aux and self.aux_sq is not None:
                aux_sq = self.aux_sq(xn[:, :64])
                pooled = xn[:, 64:].mean(1) if self.cfg.n_think > 0 else xn.mean(1)
                return pol.reshape(B, -1), val, aux_sq, self.aux_flag(pooled)
        return pol.reshape(B, -1), val


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_checkpoint(m: PawnTransformer, path: str, extra: dict | None = None):
    payload = {"cfg": asdict(m.cfg), "sd": {k: v.cpu() for k, v in m.state_dict().items()}}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, device="cpu") -> PawnTransformer:
    payload = torch.load(path, map_location=device, weights_only=True)
    m = PawnTransformer(PawnConfig(**payload["cfg"]))
    m.load_state_dict(payload["sd"], strict=False)  # aux heads may be stripped
    return m.to(device).eval()
