#!/usr/bin/env python3
"""LiNN v3/v5 Transformer (`PawnV3Transformer`): PAWN backbone + Dual V_sf/V_wdl,
Dueling non-positive Q(s,a), 4288 underpromotion policy, strippable aux heads,
and v5 tactical-geometry / instinct / skip / rel-GAB options.

Stage 0 keeps `v1` -> `v2` (and `pq`/`pk`) identical in tensor naming to
`PawnTransformer`, so `strip_aux_heads()` exports a drop-in `PAWN1`/`PAWN2`
binary compatible with `src/pawn_net.rs` for apples-to-apples SPRTs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import (
    GEO_PACKS,
    INPUT_MASK_INDICES,
    INPUT_MASK_NAMES,
    GeometryTables,
    build_rel_gab_index,
    compute_attack_counts,
    compute_geo_maps,
    compute_isolated_pawns,
    compute_king_rel_indices,
    compute_passed_pawns,
    unpack_masks_to_sq,
)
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
    # v5 tactical-geometry & architecture options (default off for v3/v4 parity)
    mlp_hid: int = 0
    rel_gab: bool = False
    geo_pack: str = "none"
    geo_mode: str = "decoupled"
    attn_skip_layers: tuple[int, ...] = ()
    input_masks: str = "none"
    use_square: bool = True
    use_king_rel: bool = False
    think_concat: bool = False
    loop_block: int = -1
    # Sequential/history pilot: K trailing-move tokens appended after think
    # tokens (slot j = move played j+1 plies ago). 0 = legacy behavior.
    history_moves: int = 0
    # In-forward ply-0 bitboard embeddings (I5 pawn structure + attack counts).
    use_pawn_struct: bool = False
    use_attack_counts: bool = False

    def __post_init__(self):
        self.attn_skip_layers = tuple(sorted({int(i) for i in self.attn_skip_layers}))
        if self.geo_pack not in GEO_PACKS:
            raise ValueError(f"unknown geo_pack {self.geo_pack!r}; expected one of {tuple(GEO_PACKS)}")
        if self.geo_mode not in ("decoupled", "coupled", "static"):
            raise ValueError(f"unknown geo_mode {self.geo_mode!r}")
        if self.input_masks not in INPUT_MASK_INDICES:
            raise ValueError(f"unknown input_masks {self.input_masks!r}")
        if not (self.use_square or self.use_king_rel):
            raise ValueError("at least one of use_square or use_king_rel must be True")
        for li in self.attn_skip_layers:
            if not (0 <= li < self.layers):
                raise ValueError(f"attn_skip layer {li} out of range [0, {self.layers})")
        if self.loop_block >= self.layers or self.loop_block < -1:
            raise ValueError(f"loop_block {self.loop_block} out of range [-1, {self.layers})")
        if self.history_moves < 0:
            raise ValueError("history_moves must be >= 0")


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
        self.n_geo = len(GEO_PACKS[cfg.geo_pack])
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        if self.n_geo > 0 and cfg.geo_mode == "coupled":
            self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * (cfg.gab_templates + self.n_geo))
            self.norm2 = nn.LayerNorm(cfg.gab_templates + self.n_geo)
            self.geo_mix = None
            self.geo_scalars = None
        else:
            self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
            self.norm2 = nn.LayerNorm(cfg.gab_templates)
            if self.n_geo > 0 and cfg.geo_mode == "decoupled":
                self.geo_mix = nn.Linear(cfg.gab_hidden, cfg.heads * self.n_geo)
                nn.init.zeros_(self.geo_mix.weight)
                nn.init.zeros_(self.geo_mix.bias)
                self.geo_scalars = None
            elif self.n_geo > 0 and cfg.geo_mode == "static":
                self.geo_mix = None
                self.geo_scalars = nn.Parameter(torch.zeros(cfg.heads, self.n_geo))
            else:
                self.geo_mix = None
                self.geo_scalars = None

    def forward(self, x_sq, templates, rel_idx=None, geo_maps=None, tpl_wb=None):
        B = x_sq.shape[0]
        c = self.cfg
        z = x_sq.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z_h = self.norm1(F.gelu(self.compress(z)))
        if self.n_geo > 0 and c.geo_mode == "coupled":
            m = self.norm2(F.gelu(self.mix(z_h)).reshape(B, c.heads, c.gab_templates + self.n_geo))
            z_tpl = m[:, :, :c.gab_templates]
            z_geo = m[:, :, c.gab_templates:]
        else:
            z_tpl = self.norm2(F.gelu(self.mix(z_h)).reshape(B, c.heads, c.gab_templates))
            z_geo = None
        if tpl_wb is not None:
            t_out = F.linear(z_tpl, tpl_wb[0].to(z_tpl.dtype), tpl_wb[1].to(z_tpl.dtype))
        else:
            t_out = templates(z_tpl)
            if rel_idx is not None:
                t_out = t_out[:, :, rel_idx]
        bias = t_out.reshape(B, c.heads, 64, 64)
        if self.n_geo > 0:
            gm_flat = geo_maps.to(bias.dtype).reshape(B, self.n_geo, 64 * 64)
            if c.geo_mode == "coupled":
                geo_w = z_geo
            elif c.geo_mode == "decoupled":
                geo_w = self.geo_mix(z_h).reshape(B, c.heads, self.n_geo)
            else:
                geo_w = self.geo_scalars.to(bias.dtype).unsqueeze(0).expand(B, -1, -1)
            bias = bias + torch.bmm(geo_w, gm_flat).reshape(B, c.heads, 64, 64)
        return bias


class Block(nn.Module):
    def __init__(self, cfg: PawnV3Config, layer_idx: int, use_triton_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.use_triton_attn = use_triton_attn and HAS_TRITON
        self.has_attn_skip = layer_idx in cfg.attn_skip_layers
        self.n1 = RMSNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.qn = RMSNorm(self.head_dim)
        self.kn = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = RMSNorm(cfg.dim)
        hid = cfg.mlp_hid if cfg.mlp_hid > 0 else round(cfg.mlp_mult * cfg.dim)
        self.up = nn.Linear(cfg.dim, 2 * hid, bias=False)
        self.down = nn.Linear(hid, cfg.dim, bias=False)
        self.vr_logit = nn.Parameter(torch.zeros(())) \
            if (cfg.value_residual and layer_idx > 0) else None
        if self.has_attn_skip:
            self.skip_pol_fwd = nn.Parameter(torch.zeros(self.h))
            self.skip_pol_rev = nn.Parameter(torch.zeros(self.h))
            if cfg.use_v3_heads:
                self.skip_q_fwd = nn.Parameter(torch.zeros(self.h))
                self.skip_q_rev = nn.Parameter(torch.zeros(self.h))
            else:
                self.skip_q_fwd = None
                self.skip_q_rev = None
        else:
            self.skip_pol_fwd = None
            self.skip_pol_rev = None
            self.skip_q_fwd = None
            self.skip_q_rev = None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, templates, v0, rel_idx=None, geo_maps=None, tpl_wb=None, collect_skip: bool = False):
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
        bias = self.gab(y[:, :64], templates, rel_idx=rel_idx, geo_maps=geo_maps, tpl_wb=tpl_wb).to(q.dtype) \
            if self.gab is not None else None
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

        pol_skip_b = q_skip_b = None
        if collect_skip and self.has_attn_skip:
            q_sq = q[:, :64].transpose(1, 2)
            k_sq = k[:, :64].transpose(1, 2)
            a_sq = ((q_sq @ k_sq.transpose(-1, -2)) * (self.head_dim ** -0.5)).float()
            if bias is not None:
                a_sq = a_sq + bias.float()
            # Center over square keys BEFORE transposing (v5 spec §16.1).
            a_c = a_sq - a_sq.mean(dim=-1, keepdim=True)
            a_c_t = a_c.transpose(-1, -2)
            pol_skip_b = (
                torch.einsum("h,bhij->bij", self.skip_pol_fwd.float(), a_c)
                + torch.einsum("h,bhij->bij", self.skip_pol_rev.float(), a_c_t)
            )
            if self.skip_q_fwd is not None:
                q_skip_b = (
                    torch.einsum("h,bhij->bij", self.skip_q_fwd.float(), a_c)
                    + torch.einsum("h,bhij->bij", self.skip_q_rev.float(), a_c_t)
                )

        x = x + self.proj(a_flat)
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        x_out = x + self.down(F.silu(g) * u)
        if collect_skip:
            return x_out, v0_out, pol_skip_b, q_skip_b
        return x_out, v0_out


class PawnV3Transformer(nn.Module):
    def __init__(self, cfg: PawnV3Config, use_triton_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        assert d % cfg.heads == 0 and d % cfg.gab_pool == 0
        assert cfg.n_think > 0, "v3 requires think register tokens"

        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02) if cfg.use_square else None
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        self.think = nn.Parameter(torch.randn(cfg.n_think, d) * 0.02)
        for emb in (self.piece, self.castle, self.ep):
            nn.init.normal_(emb.weight, std=0.02)

        # History-move tokens (only when history_moves > 0; legacy checkpoints
        # never create these modules). Token = proj(cat[from, to]) + promo + age,
        # proj zero-init so the history arm starts functionally identical to
        # the no-history twin; age embeddings break slot symmetry.
        if cfg.history_moves > 0:
            hd = d // 2
            # Save/restore RNG state (CPU + CUDA) around hist construction so
            # it cannot shift the shared-module init stream: twin arms must
            # share bit-identical init for common weights.
            _cpu_state = torch.get_rng_state()
            _cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(12345)
            self.hist_from = nn.Embedding(65, hd)  # 64 = pad
            self.hist_to = nn.Embedding(65, hd)
            self.hist_proj = nn.Linear(d, d)
            self.hist_promo = nn.Embedding(5, d)  # 0 none, 1 N, 2 B, 3 R, 4 Q
            self.hist_age = nn.Embedding(cfg.history_moves, d)
            for emb in (self.hist_from, self.hist_to, self.hist_promo, self.hist_age):
                nn.init.normal_(emb.weight, std=0.02)
            torch.set_rng_state(_cpu_state)
            if _cuda_state is not None:
                torch.cuda.set_rng_state_all(_cuda_state)
            nn.init.zeros_(self.hist_proj.weight)
            nn.init.zeros_(self.hist_proj.bias)
        else:
            self.hist_from = None
            self.hist_to = None
            self.hist_proj = None
            self.hist_promo = None
            self.hist_age = None

        # I1: Aux masks as input embeddings
        self.input_mask_idx = INPUT_MASK_INDICES[cfg.input_masks]
        for idx in self.input_mask_idx:
            emb = nn.Embedding(2, d)
            nn.init.zeros_(emb.weight)
            setattr(self, f"mask_{INPUT_MASK_NAMES[idx]}", emb)

        # I4: King-relative (dr, df) offset embeddings
        if cfg.use_king_rel:
            self.kr_own_r = nn.Embedding(15, d)
            self.kr_own_f = nn.Embedding(15, d)
            self.kr_opp_r = nn.Embedding(15, d)
            self.kr_opp_f = nn.Embedding(15, d)
            for emb in (self.kr_own_r, self.kr_own_f, self.kr_opp_r, self.kr_opp_f):
                if cfg.use_square:
                    nn.init.zeros_(emb.weight)
                else:
                    nn.init.normal_(emb.weight, std=0.02)
        else:
            self.kr_own_r = None
            self.kr_own_f = None
            self.kr_opp_r = None
            self.kr_opp_f = None

        # I5: In-forward pawn structure (passed + isolated) embeddings
        if cfg.use_pawn_struct:
            self.ps_own_passed = nn.Embedding(2, d)
            self.ps_opp_passed = nn.Embedding(2, d)
            self.ps_own_iso = nn.Embedding(2, d)
            self.ps_opp_iso = nn.Embedding(2, d)
            for emb in (self.ps_own_passed, self.ps_opp_passed, self.ps_own_iso, self.ps_opp_iso):
                nn.init.zeros_(emb.weight)
        else:
            self.ps_own_passed = None
            self.ps_opp_passed = None
            self.ps_own_iso = None
            self.ps_opp_iso = None

        # Attack/defense counts per square (own/opp geometric attackers, clamped 0..7)
        if cfg.use_attack_counts:
            self.ac_own = nn.Embedding(8, d)
            self.ac_opp = nn.Embedding(8, d)
            nn.init.zeros_(self.ac_own.weight)
            nn.init.zeros_(self.ac_opp.weight)
        else:
            self.ac_own = None
            self.ac_opp = None

        # Geometry lookup tables (non-persistent buffers when needed)
        self.geo_channels = GEO_PACKS[cfg.geo_pack]
        if self.geo_channels or cfg.use_king_rel or cfg.use_attack_counts:
            self.geo_tables = GeometryTables()
        else:
            self.geo_tables = None

        if cfg.gab:
            tpl_out = 225 if cfg.rel_gab else 64 * 64
            self.templates = nn.Linear(cfg.gab_templates, tpl_out)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
            if cfg.rel_gab:
                self.register_buffer("rel_idx", build_rel_gab_index(), persistent=False)
            else:
                self.rel_idx = None
        else:
            self.templates = None
            self.rel_idx = None

        self.blocks = nn.ModuleList(
            Block(cfg, i, use_triton_attn=use_triton_attn) for i in range(cfg.layers)
        )
        self.loop_step = nn.Parameter(torch.zeros(2, d)) if cfg.loop_block >= 0 else None
        self.norm = RMSNorm(d)

        # Policy head (4096 base + 192 underpromotion slots when use_v3_heads=True)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)

        # Think value bottleneck (v1 -> v2 stays PAWN1/PAWN2 compatible)
        v_in_dim = (cfg.n_think * d) if cfg.think_concat else d
        self.v1 = nn.Linear(v_in_dim, 64)
        self.v2 = nn.Linear(64, 1)

        if cfg.use_v3_heads:
            self.pk_under = nn.Linear(d, 3 * cfg.policy_dim)
            if cfg.split_vh:
                self.v_wdl_in = nn.Linear(v_in_dim, 64)
                self.v_err_in = nn.Linear(v_in_dim, 64)
                self.v_mlh_in = nn.Linear(v_in_dim, 64)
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
        for blk in self.blocks:
            blk.skip_q_fwd = None
            blk.skip_q_rev = None
        self.cfg.use_aux = False
        self.cfg.use_v3_heads = False
        self.cfg.split_vh = False

    def _embed_inputs(
        self,
        boards: torch.Tensor,
        aux: torch.Tensor,
        masks: torch.Tensor | None = None,
        att_map: torch.Tensor | None = None,
    ):
        x = self.piece(boards)
        if self.square is not None:
            x = x + self.square
        if self.kr_own_r is not None:
            dr_own, df_own, dr_opp, df_opp = compute_king_rel_indices(boards, self.geo_tables)
            x = (
                x
                + self.kr_own_r(dr_own)
                + self.kr_own_f(df_own)
                + self.kr_opp_r(dr_opp)
                + self.kr_opp_f(df_opp)
            )
        if self.ps_own_passed is not None:
            own_p, opp_p = compute_passed_pawns(boards)
            own_i, opp_i = compute_isolated_pawns(boards)
            x = (
                x
                + self.ps_own_passed(own_p)
                + self.ps_opp_passed(opp_p)
                + self.ps_own_iso(own_i)
                + self.ps_opp_iso(opp_i)
            )
        if self.ac_own is not None:
            if att_map is None:
                att_map = compute_geo_maps(boards, ("att",), self.geo_tables, dtype=torch.bool)[:, 0]
            n_own, n_opp = compute_attack_counts(boards, att_map)
            x = x + self.ac_own(n_own) + self.ac_opp(n_opp)
        if self.input_mask_idx:
            if masks is None:
                raise ValueError(f"masks required when input_masks={self.cfg.input_masks!r}")
            m_bits = unpack_masks_to_sq(masks)
            for idx in self.input_mask_idx:
                x = x + getattr(self, f"mask_{INPUT_MASK_NAMES[idx]}")(m_bits[:, :, idx])
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        return x

    def _embed_history(self, history):
        """history: LongTensor (B, K, 3) = [from, to, promo] in STM frame,
        slot j = move played j+1 plies ago, from=to=64 marks padding."""
        ages = torch.arange(history.shape[1], device=history.device)
        tok = self.hist_proj(torch.cat(
            [self.hist_from(history[:, :, 0]), self.hist_to(history[:, :, 1])], dim=-1))
        return tok + self.hist_promo(history[:, :, 2]) + self.hist_age(ages).unsqueeze(0)

    def forward_backbone(self, boards, aux, masks=None, return_skips: bool = False, history=None):
        B = boards.shape[0]
        use_bf16 = self.cfg.backbone_bf16 and boards.device.type == "cuda"
        geo_maps_4d = compute_geo_maps(
            boards, self.geo_channels, self.geo_tables,
            dtype=torch.bfloat16 if use_bf16 else torch.float32,
        ) if self.geo_channels else None
        att_map = None
        if self.ac_own is not None and geo_maps_4d is not None and "att" in self.geo_channels:
            att_map = geo_maps_4d[:, self.geo_channels.index("att")]
        x = self._embed_inputs(boards, aux, masks=masks, att_map=att_map)
        x = torch.cat([x, self.think.unsqueeze(0).expand(B, -1, -1)], dim=1)
        if self.cfg.history_moves > 0:
            if history is None:
                raise ValueError("history required when history_moves > 0")
            x = torch.cat([x, self._embed_history(history)], dim=1)
        geo_maps = geo_maps_4d.reshape(B, len(self.geo_channels), 64 * 64) if geo_maps_4d is not None else None
        tpl_wb = (self.templates.weight[self.rel_idx], self.templates.bias[self.rel_idx]) \
            if (self.templates is not None and self.rel_idx is not None) else None

        if use_bf16:
            x = x.bfloat16()
        v0 = None
        pol_skip = q_skip = None
        collect = return_skips and bool(self.cfg.attn_skip_layers)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for li, blk in enumerate(self.blocks):
                n_passes = 2 if li == self.cfg.loop_block else 1
                for p_idx in range(n_passes):
                    if self.loop_step is not None and li == self.cfg.loop_block:
                        x = x + self.loop_step[p_idx].to(x.dtype)
                    do_collect = collect and (p_idx == n_passes - 1)
                    if do_collect:
                        x, v0, ps, qs = blk(
                            x, self.templates, v0,
                            rel_idx=self.rel_idx, geo_maps=geo_maps, tpl_wb=tpl_wb, collect_skip=True,
                        )
                        if ps is not None:
                            pol_skip = ps if pol_skip is None else (pol_skip + ps)
                        if qs is not None:
                            q_skip = qs if q_skip is None else (q_skip + qs)
                    else:
                        x, v0 = blk(
                            x, self.templates, v0,
                            rel_idx=self.rel_idx, geo_maps=geo_maps, tpl_wb=tpl_wb, collect_skip=False,
                        )
        if return_skips:
            return x, pol_skip, q_skip
        return x

    def forward_q_slots(
        self,
        xn_sq: torch.Tensor,
        v_sf_logits: torch.Tensor,
        q_idx: torch.Tensor,
        q_skip: torch.Tensor | None = None,
    ):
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
        if q_skip is not None:
            r = r + q_skip.reshape(B, 4096).gather(1, sq_pair.long())
        adv = self.cfg.eps_adv - F.softplus(-r)
        return v_anchor + adv, wp_sf_hat

    def forward(
        self,
        boards,
        aux,
        return_aux: bool = False,
        q_idx: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
    ):
        """When stripped (`use_v3_heads=False, return_aux=False`), returns `(pol_4096, val)`
        matching `PawnTransformer`. Otherwise returns a dict of v3 tensors."""
        B = boards.shape[0]
        if self.cfg.attn_skip_layers:
            x, pol_skip, q_skip = self.forward_backbone(
                boards, aux, masks=masks, return_skips=True, history=history)
        else:
            x = self.forward_backbone(boards, aux, masks=masks, return_skips=False, history=history)
            pol_skip = q_skip = None

        with torch.autocast(device_type=x.device.type, enabled=False):
            xn = self.norm(x.float())
            xn_sq = xn[:, :64]
            think_end = 64 + self.cfg.n_think
            xn_th_mean = xn[:, 64:think_end].mean(1)
            xn_th = xn[:, 64:think_end].reshape(B, -1) if self.cfg.think_concat else xn_th_mean

            pd = self.cfg.policy_dim
            scale = pd ** -0.5
            pq_all = self.pq(xn_sq)
            pk_all = self.pk(xn_sq)
            pol_4096 = (pq_all @ pk_all.transpose(-1, -2)) * scale
            if pol_skip is not None:
                pol_4096 = pol_4096 + pol_skip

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
                if pol_skip is not None:
                    pol_under = pol_under + pol_skip[:, 48:56, 56:64].unsqueeze(1)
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
                    q_logits, wp_sf_hat = self.forward_q_slots(xn_sq, v_sf_logits, q_idx, q_skip=q_skip)
                    out["q_logits"] = q_logits
                    out["wp_sf_hat"] = wp_sf_hat
                else:
                    v_sf_probs = F.softmax(v_sf_logits, dim=-1)
                    out["wp_sf_hat"] = (v_sf_probs * self.hl_centers.to(v_sf_probs.dtype)).sum(-1)

            if return_aux and self.aux_sq is not None:
                out["aux_sq"] = self.aux_sq(xn_sq)
                out["aux_flag"] = self.aux_flag(xn_th_mean)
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
