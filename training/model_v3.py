#!/usr/bin/env python3
"""LiNN v3 Transformer (`PawnV3Transformer`): PAWN backbone + Dual V_sf/V_wdl,
Dueling non-positive Q(s,a), 4288 underpromotion policy, and strippable
opponent-reply / error / aux heads.

Stage 0 keeps `v1` -> `v2` (and `pq`/`pk`) identical in tensor naming to
`PawnTransformer`, so `strip_aux_heads()` exports a drop-in `PAWN1`/`PAWN2`
binary compatible with `src/pawn_net.rs` for apples-to-apples SPRTs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn_board import N_CASTLE, N_EP, N_PIECE
from triton_pawn import HAS_TRITON, triton_attn_bthd


@dataclass
class PawnV3Config:
    dim: int = 192
    layers: int = 8
    heads: int = 6
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8
    n_think: int = 4
    value_residual: bool = True
    use_aux: bool = True
    backbone_bf16: bool = True
    # v3 additions
    q_dim: int = 32
    n_hl_bins: int = 64
    hl_sigma_bins: float = 0.75
    eps_adv: float = 0.05
    use_v3_heads: bool = True
    # Stage A / v4 bottleneck & anchoring options (default off for v3 parity)
    split_vh: bool = False
    q_anchor_grad_scale: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class GAB(nn.Module):
    def __init__(self, cfg: PawnV3Config):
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
    def __init__(self, cfg: PawnV3Config, layer_idx: int, use_triton_attn: bool = True):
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
        self.vr_logit = nn.Parameter(torch.zeros(())) \
            if (cfg.value_residual and layer_idx > 0) else None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, templates, v0):
        B, T, D = x.shape
        y = self.n1(x)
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


class PawnV3Transformer(nn.Module):
    def __init__(self, cfg: PawnV3Config, use_triton_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        assert d % cfg.heads == 0 and d % cfg.gab_pool == 0
        assert cfg.n_think > 0, "v3 requires think register tokens"

        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        self.think = nn.Parameter(torch.randn(cfg.n_think, d) * 0.02)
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

        # Policy head (4096 base + 192 underpromotion slots when use_v3_heads=True)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)

        # Shared think value bottleneck (v1 -> v2 stays PAWN1/PAWN2 compatible)
        self.v1 = nn.Linear(d, 64)
        self.v2 = nn.Linear(64, 1)

        if cfg.use_v3_heads:
            self.pk_under = nn.Linear(d, 3 * cfg.policy_dim)
            if cfg.split_vh:
                self.v_wdl_in = nn.Linear(d, 64)
                self.v_err_in = nn.Linear(d, 64)
                self.v_mlh_in = nn.Linear(d, 64)
            else:
                self.v_wdl_in = None
                self.v_err_in = None
                self.v_mlh_in = None
            self.v_sf_bins = nn.Linear(64, cfg.n_hl_bins)
            self.v_wdl = nn.Linear(64, 3)
            self.err_head = nn.Linear(64, 1)
            self.mlh_head = nn.Linear(64, 1)
            self.aq = nn.Linear(d, cfg.q_dim)
            self.ak = nn.Linear(d, cfg.q_dim)
            self.promo_q = nn.Parameter(torch.zeros(4, cfg.q_dim))
            self.register_buffer(
                "hl_centers",
                torch.linspace(0.5 / cfg.n_hl_bins, 1.0 - 0.5 / cfg.n_hl_bins, cfg.n_hl_bins),
                persistent=False,
            )
        else:
            self.pk_under = None
            self.v_wdl_in = None
            self.v_err_in = None
            self.v_mlh_in = None
            self.v_sf_bins = None
            self.v_wdl = None
            self.err_head = None
            self.mlh_head = None
            self.aq = None
            self.ak = None
            self.promo_q = None

        if cfg.use_aux:
            self.aux_sq = nn.Linear(d, 4)
            self.aux_flag = nn.Linear(d, 3)
            self.rep_q = nn.Linear(d, cfg.policy_dim)
            self.rep_k = nn.Linear(d, cfg.policy_dim)
        else:
            self.aux_sq = None
            self.aux_flag = None
            self.rep_q = None
            self.rep_k = None

    def strip_aux_heads(self):
        """Strip training-only v3 & aux heads for Stage-0 PAWN1/PAWN2 export."""
        self.aux_sq = None
        self.aux_flag = None
        self.rep_q = None
        self.rep_k = None
        self.pk_under = None
        self.v_wdl_in = None
        self.v_err_in = None
        self.v_mlh_in = None
        self.v_sf_bins = None
        self.v_wdl = None
        self.err_head = None
        self.mlh_head = None
        self.aq = None
        self.ak = None
        self.promo_q = None
        self.cfg.use_aux = False
        self.cfg.use_v3_heads = False
        self.cfg.split_vh = False

    def forward_backbone(self, boards, aux):
        B = boards.shape[0]
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = torch.cat([x, self.think.unsqueeze(0).expand(B, -1, -1)], dim=1)
        use_bf16 = self.cfg.backbone_bf16 and x.device.type == "cuda"
        if use_bf16:
            x = x.bfloat16()
        v0 = None
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for blk in self.blocks:
                x, v0 = blk(x, self.templates, v0)
        return x

    def forward_q_slots(self, xn_sq: torch.Tensor, v_sf_logits: torch.Tensor, q_idx: torch.Tensor):
        """Evaluate Dueling non-positive Q(s,a) strictly on `q_idx` slots `(B, M)`."""
        B, M = q_idx.shape
        qd = self.cfg.q_dim
        v_sf_probs = F.softmax(v_sf_logits.float(), dim=-1)
        wp_sf_hat = (v_sf_probs * self.hl_centers.to(v_sf_probs.dtype)).sum(-1)
        v_anchor_raw = torch.logit(wp_sf_hat.clamp(1e-4, 1.0 - 1e-4)).unsqueeze(-1)
        gs = getattr(self.cfg, "q_anchor_grad_scale", 0.0)
        if gs <= 0.0:
            v_anchor = v_anchor_raw.detach()
        elif gs >= 1.0:
            v_anchor = v_anchor_raw
        else:
            v_anchor = gs * v_anchor_raw + (1.0 - gs) * v_anchor_raw.detach()

        safe_idx = q_idx.masked_fill(q_idx == 65535, 0)
        sq_pair = safe_idx & 0x0FFF
        f = sq_pair // 64
        t = sq_pair % 64
        pr = (safe_idx >> 12) & 0x3

        aq_all = self.aq(xn_sq)  # (B, 64, q_dim)
        ak_all = self.ak(xn_sq)  # (B, 64, q_dim)
        aq_s = aq_all.gather(1, f.unsqueeze(-1).expand(B, M, qd))
        ak_s = ak_all.gather(1, t.unsqueeze(-1).expand(B, M, qd)) + self.promo_q[pr]
        r = (aq_s * ak_s).sum(-1) * (qd ** -0.5)
        adv = self.cfg.eps_adv - F.softplus(-r)
        return v_anchor + adv, wp_sf_hat

    def forward(self, boards, aux, return_aux: bool = False, q_idx: torch.Tensor | None = None):
        """When stripped (`use_v3_heads=False, return_aux=False`), returns `(pol_4096, val)`
        matching `PawnTransformer`. Otherwise returns a dict of v3 tensors."""
        B = boards.shape[0]
        x = self.forward_backbone(boards, aux)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xn = self.norm(x.float())
            xn_sq = xn[:, :64]
            xn_th = xn[:, 64:].mean(1)

            pd = self.cfg.policy_dim
            scale = pd ** -0.5
            pq_all = self.pq(xn_sq)
            pk_all = self.pk(xn_sq)
            pol_4096 = (pq_all @ pk_all.transpose(-1, -2)) * scale

            vh = F.gelu(self.v1(xn_th))
            val = self.v2(vh).squeeze(-1)

            if not self.cfg.use_v3_heads and not return_aux:
                return pol_4096.reshape(B, -1), val

            if self.pk_under is not None:
                # Promotions move rank 7 (48..55) -> rank 8 (56..63).
                # Reshape (B, 3, 8, 8) -> (B, 192) gives exact slot:
                # 4096 + (pr-1)*64 + (f-48)*8 + (t-56).
                pk_u = self.pk_under(xn_sq[:, 56:64]).reshape(B, 8, 3, pd).permute(0, 2, 1, 3)
                pq_r7 = pq_all[:, 48:56].unsqueeze(1)  # (B, 1, 8, pd)
                pol_under = (pq_r7 @ pk_u.transpose(-1, -2)) * scale  # (B, 3, 8, 8)
                pol = torch.cat([pol_4096.reshape(B, 4096), pol_under.reshape(B, 192)], dim=-1)
            else:
                pol = pol_4096.reshape(B, 4096)

            out = {"pol": pol, "val": val}
            if self.v_sf_bins is not None:
                vh_wdl = F.gelu(self.v_wdl_in(xn_th)) if getattr(self, "v_wdl_in", None) is not None else vh
                vh_err = F.gelu(self.v_err_in(xn_th)) if getattr(self, "v_err_in", None) is not None else vh
                vh_mlh = F.gelu(self.v_mlh_in(xn_th)) if getattr(self, "v_mlh_in", None) is not None else vh
                v_sf_logits = self.v_sf_bins(vh)
                out["v_sf_bins"] = v_sf_logits
                out["v_wdl"] = self.v_wdl(vh_wdl)
                out["err"] = self.err_head(vh_err).squeeze(-1)
                if self.mlh_head is not None:
                    out["mlh"] = F.softplus(self.mlh_head(vh_mlh).squeeze(-1))
                if q_idx is not None and self.aq is not None:
                    q_logits, wp_sf_hat = self.forward_q_slots(xn_sq, v_sf_logits, q_idx)
                    out["q_logits"] = q_logits
                    out["wp_sf_hat"] = wp_sf_hat
                else:
                    v_sf_probs = F.softmax(v_sf_logits, dim=-1)
                    out["wp_sf_hat"] = (v_sf_probs * self.hl_centers.to(v_sf_probs.dtype)).sum(-1)

            if return_aux and self.aux_sq is not None:
                out["aux_sq"] = self.aux_sq(xn_sq)
                out["aux_flag"] = self.aux_flag(xn_th)
                if self.rep_q is not None:
                    rep_logits = (self.rep_q(xn_sq) @ self.rep_k(xn_sq).transpose(-1, -2)) * scale
                    out["rep_logits"] = rep_logits.reshape(B, 4096)
            return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_v3_checkpoint(m: PawnV3Transformer, path: str, extra: dict | None = None):
    payload = {"cfg": asdict(m.cfg), "sd": {k: v.cpu() for k, v in m.state_dict().items()}}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_v3_checkpoint(path: str, device="cpu", stripped: bool = False) -> PawnV3Transformer:
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg_d = dict(payload["cfg"])
    # Older ema_final.pt saves persisted use_v3_heads=False (toggled for puzzle
    # eval, never restored). The state dict is ground truth for head presence.
    if "v_sf_bins.weight" in payload["sd"]:
        cfg_d["use_v3_heads"] = True
    if "aux_sq.weight" in payload["sd"]:
        cfg_d["use_aux"] = True
    m = PawnV3Transformer(PawnV3Config(**cfg_d))
    m.load_state_dict(payload["sd"], strict=False)
    if stripped:
        m.strip_aux_heads()
    return m.to(device).eval()
