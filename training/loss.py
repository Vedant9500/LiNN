#!/usr/bin/env python3
"""LiNN v3.0 (v2.2 Frozen Spec) losses, REC_DT_V2 unpacking, material-aware WDL,
HL-Gauss targets, and horizontal (a<->h) mirror augmentation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

REC_DT_V2 = np.dtype([
    ("boards",     "u1", (64,)),   # 0..64
    ("masks",      "<u8", (4,)),   # 64..96
    ("q_idx",      "<u2", (12,)),  # 96..120
    ("q_cp",       "<i2", (12,)),  # 120..144
    ("v_cp",       "<i2"),         # 144..146
    ("q_mask",     "<u2"),         # 146..148
    ("reply_idx",  "<u2"),         # 148..150
    ("aux",        "u1", (4,)),    # 150..154
    ("wdl_game",   "u1"),          # 154..155
    ("flags",      "u1"),          # 155..156
    ("num_pvs",    "u1"),          # 156..157
    ("num_scored", "u1"),          # 157..158
    ("source_id",  "u1"),          # 158..159
    ("plies_left", "u1"),          # 159..160
])
assert REC_DT_V2.itemsize == 160

UNSCORED_NON_PV = -32767
CP_PAD = -32768
IDX_PAD = 65535

# Precomputed 256-entry byte bit-reversal LUT for horizontal mask mirroring (sq ^ 7).
_BITREV_U8_NP = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)

# Piece value weights for board tokens 0..12: 0=empty, 1/7=P, 2/8=N, 3/9=B, 4/10=R, 5/11=Q, 6/12=K.
_MAT_WEIGHTS_NP = np.array([0, 1, 3, 3, 5, 9, 0, 1, 3, 3, 5, 9, 0], dtype=np.float32)


@dataclass
class LossV3Config:
    tau_pol: float = 0.25          # logit-space policy temperature (matches ~0.02 wp slope near 0.5)
    lambda_sf_blend: float = 0.80  # wdl_target = lam * wdl_sf + (1-lam) * wdl_game (when available)
    w_v_scalar: float = 0.50       # Stage-0 PAWN2 v2 scalar BCE weight
    w_v_sf: float = 0.50           # 64-bin HL-Gauss CE weight
    w_v_wdl: float = 0.50          # 3-way [W, D, L] KL weight
    w_q: float = 0.50              # masked Dueling Q BCE weight
    w_hinge: float = 0.25          # MultiPV-K upper-bound hinge weight
    hinge_eps: float = 0.02        # tolerance in wp for SF search noise
    w_err: float = 0.15            # detached value-error head Huber weight
    w_reply: float = 0.15          # 4096-way opponent-reply aux CE weight
    w_mlh: float = 0.0             # Moves-Left Head weight (0 in Stage 0/1; >0 in Stage 2+)
    sharp_alpha: float = 1.0       # continuous regret weighting: 1 + alpha * clamp(wp1-wp2, 0, 0.5)
    hl_bins: int = 64
    hl_sigma_bins: float = 0.75
    mirror_aug: bool = True
    # Stage A negative-policy supervision options (default off for v3 parity)
    pol_include_negs: bool = False
    w_neg_pol: float = 0.0
    neg_pol_min_gap: float = 0.12
    neg_pol_max_margin: float = 2.8
    neg_pol_beta: float = 0.5
    aux_sq_loss: bool = True
    # Optional v5 policy experiment. Leave the original target bit-identical at zero.
    policy_cp_mix: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.policy_cp_mix <= 1.0:
            raise ValueError("policy_cp_mix must be in [0, 1]")


def unpack_raw_records_v2_gpu(raw: torch.Tensor):
    """Unpack `(B, 160)` uint8 GPU tensor into typed tensors matching `REC_DT_V2`."""
    assert raw.dtype == torch.uint8 and raw.ndim == 2 and raw.shape[1] == 160
    boards = raw[:, 0:64]
    masks_u8 = raw[:, 64:96].reshape(-1, 4, 8)
    q_idx = raw[:, 96:120].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    q_cp = raw[:, 120:144].contiguous().view(torch.int16).to(torch.int32)
    v_cp = raw[:, 144:146].contiguous().view(torch.int16).squeeze(1).to(torch.int32)
    q_mask = (raw[:, 146:148].contiguous().view(torch.int16).squeeze(1).to(torch.int32)) & 0xFFFF
    reply_idx = (raw[:, 148:150].contiguous().view(torch.int16).squeeze(1).to(torch.int32)) & 0xFFFF
    aux = raw[:, 150:154]
    wdl_game = raw[:, 154]
    flags_u8 = raw[:, 155]
    num_pvs = raw[:, 156]
    num_scored = raw[:, 157]
    source_id = raw[:, 158]
    plies_left = raw[:, 159]
    return (
        boards, masks_u8, q_idx, q_cp, v_cp, q_mask, reply_idx,
        aux, wdl_game, flags_u8, num_pvs, num_scored, source_id, plies_left,
    )


def apply_horizontal_mirror(
    boards: torch.Tensor,
    masks_u8: torch.Tensor,
    q_idx: torch.Tensor,
    reply_idx: torch.Tensor,
    aux: torch.Tensor,
    bitrev_lut: torch.Tensor,
    flip_mask: torch.Tensor | None = None,
):
    """Mirror files a<->h (`sq ^ 7`) on rows with `castle == 0 && ep == 0`."""
    can_flip = (aux[:, 0] == 0) & (aux[:, 1] == 0)
    if flip_mask is None:
        do_flip = can_flip & (torch.rand(boards.shape[0], device=boards.device) < 0.5)
    else:
        do_flip = can_flip & flip_mask

    b_flip = boards.reshape(-1, 8, 8).flip(-1).reshape(-1, 64)
    boards = torch.where(do_flip[:, None], b_flip, boards)

    m_flip = bitrev_lut[masks_u8.long()]
    masks_u8 = torch.where(do_flip[:, None, None], m_flip, masks_u8)

    # 0x01C7 == (7 << 6) | 7: flips both from-file and to-file, preserves promo bits.
    q_valid = q_idx != IDX_PAD
    q_flip = torch.where(q_valid, q_idx ^ 0x01C7, q_idx)
    q_idx = torch.where(do_flip[:, None], q_flip, q_idx)

    r_valid = reply_idx != IDX_PAD
    r_flip = torch.where(r_valid, reply_idx ^ 0x01C7, reply_idx)
    reply_idx = torch.where(do_flip, r_flip, reply_idx)
    return boards, masks_u8, q_idx, reply_idx


def material_from_boards(boards: torch.Tensor, mat_weights: torch.Tensor) -> torch.Tensor:
    """Compute Stockfish material sum `1*P + 3*N + 3*B + 5*R + 9*Q` per board."""
    return mat_weights[boards.long()].sum(dim=1)


def sf_wdl_from_cp(cp: torch.Tensor, material: torch.Tensor):
    """Stockfish material-aware WDL model (`cp` clamped to `[-4000, +4000]` to prevent
    float32 `exp()` overflow; `v_internal = cp * a / 100.0` per SF NormalizeToPawnValue).
    Supports `cp` of shape `(B,)` or `(B, M)`.
    """
    m = material.clamp(17.0, 78.0) / 58.0
    a = (((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212)
    b = (((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711)
    if cp.ndim == 2:
        a = a.unsqueeze(-1)
        b = b.unsqueeze(-1)
    cp_c = cp.float().clamp(-4000.0, 4000.0)
    v = cp_c * (a / 100.0)
    w = torch.sigmoid((v - a) / b)
    l = torch.sigmoid((-v - a) / b)
    d = (1.0 - w - l).clamp_min(0.0)
    # Re-normalize tiny clamping drift.
    tot = (w + d + l).clamp_min(1e-7)
    return w / tot, d / tot, l / tot


def scores_to_s_and_wdl(cp_i32: torch.Tensor, material: torch.Tensor):
    """Map `REC_DT_V2` `cp/mate` i16 scores -> `(s_logit, W, D, L, wp)`.

    Strictly monotonic non-overlapping hierarchy in `s`-space:
      - Normal `|cp| <= 4000`: `clamp(logit(W + 0.5*D), -11.5, 11.5)`
      - Syzygy DTZ `4001 <= |cp| <= 29000`: `sign * (11.5 + (|cp| - 4000) / 50000.0)` in `(11.5, 12.0]`
      - Generic mate `±29001`: `±12.05`
      - Exact mate `29002 <= |cp| <= 30000` (`ply = 30000 - |cp|`): `sign * (12.1 + 2.0 / ply)` in `[12.102, 14.1]`
    """
    cp_f = cp_i32.float()
    abs_cp = cp_f.abs()
    sign = torch.where(cp_f >= 0, 1.0, -1.0)

    w_n, d_n, l_n = sf_wdl_from_cp(cp_f, material)
    wp_n = (w_n + 0.5 * d_n).clamp(1e-5, 1.0 - 1e-5)
    s_norm = torch.logit(wp_n).clamp(-11.5, 11.5)

    is_dtz = (abs_cp > 4000.0) & (abs_cp <= 29000.0)
    is_gen_mate = abs_cp == 29001.0
    is_exact_mate = (abs_cp >= 29002.0) & (abs_cp <= 30000.0)
    is_decided = abs_cp > 4000.0

    s_dtz = sign * (11.5 + (abs_cp - 4000.0).clamp_min(0.0) / 50000.0)
    s_gen = sign * 12.05
    ply = (30000.0 - abs_cp).clamp_min(1.0)
    s_mate = sign * (12.1 + 2.0 / ply)

    s = torch.where(is_dtz, s_dtz, s_norm)
    s = torch.where(is_gen_mate, s_gen, s)
    s = torch.where(is_exact_mate, s_mate, s)

    w_dec = torch.where(cp_f > 0, 1.0, 0.0)
    l_dec = torch.where(cp_f < 0, 1.0, 0.0)
    w = torch.where(is_decided, w_dec, w_n)
    d = torch.where(is_decided, torch.zeros_like(d_n), d_n)
    l = torch.where(is_decided, l_dec, l_n)
    wp = (w + 0.5 * d).clamp(0.0, 1.0)
    return s, w, d, l, wp


def hl_gauss_targets(wp: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """Exact Gaussian CDF bin integrals on `[0, 1]` for HL-Gauss cross-entropy."""
    # wp: (B,), edges: (B_bins + 1,)
    cdf = torch.special.erf((edges[None, :] - wp[:, None]) / (math.sqrt(2.0) * sigma))
    probs = 0.5 * (cdf[:, 1:] - cdf[:, :-1])
    return probs.clamp_min(1e-7) / probs.sum(dim=-1, keepdim=True).clamp_min(1e-7)


def q_idx_to_policy_slot(q_idx: torch.Tensor) -> torch.Tensor:
    """Map packed `q_idx` (`(f*64 + t) | (promo_code << 12)`) -> `[0..4287]` policy slot."""
    sq_pair = q_idx & 0x0FFF
    pr = (q_idx >> 12) & 0x3
    f = sq_pair // 64
    t = sq_pair % 64
    under_slot = 4096 + (pr - 1).clamp_min(0) * 64 + (f - 48).clamp(0, 7) * 8 + (t - 56).clamp(0, 7)
    is_under = (pr > 0) & (f >= 48) & (f <= 55) & (t >= 56) & (t <= 63) & (q_idx != IDX_PAD)
    return torch.where(is_under, under_slot, sq_pair)


class LossHelperTables:
    """Preallocated device-side LUTs/constants for zero-allocation batch loss calls."""

    def __init__(self, device: torch.device | str, n_hl_bins: int = 64, hl_sigma_bins: float = 0.75):
        self.device = torch.device(device)
        self.bit_shifts = torch.arange(64, device=self.device, dtype=torch.int32).reshape(8, 8)
        self.flag_shifts = torch.arange(3, device=self.device, dtype=torch.int32)
        self.bitrev_lut = torch.from_numpy(_BITREV_U8_NP).to(self.device)
        self.mat_weights = torch.from_numpy(_MAT_WEIGHTS_NP).to(self.device)
        self.edges = torch.linspace(0.0, 1.0, n_hl_bins + 1, device=self.device, dtype=torch.float32)
        self.sigma = hl_sigma_bins / float(n_hl_bins)
        self.slot_range = torch.arange(12, device=self.device, dtype=torch.int32).unsqueeze(0)


def blend_wdl_targets(wdl_sf: torch.Tensor, wdl_game: torch.Tensor, sf_weight: float):
    """REC_DT_V2 stores loss/draw/win as 0/1/2. Both model heads use win first."""
    # Clamp unavailable results before one_hot. Those rows use pure SF below.
    game_class = 2 - wdl_game.long().clamp(max=2)
    game = F.one_hot(game_class, num_classes=3).float()
    return torch.where(
        (wdl_game <= 2).unsqueeze(-1),
        sf_weight * wdl_sf + (1.0 - sf_weight) * game,
        wdl_sf,
    )


def aux_mask_targets(masks_u8: torch.Tensor) -> torch.Tensor:
    """(B, 4, 8) raw mask bytes -> (B, 64, 4) float bit targets.

    View as u64 (LE) then shift by square index. Shifting the raw BYTES by
    8*byte+j instead zeroes squares 8-63 (byte >> >=8 == 0) — that was a
    shipped bug: aux targets were identically 0 above rank 1.
    """
    masks_i64 = masks_u8.contiguous().view(torch.int64).squeeze(-1)  # (B, 4)
    shifts = torch.arange(64, device=masks_u8.device)
    return ((masks_i64.unsqueeze(-1) >> shifts) & 1).transpose(1, 2).float()  # (B, 64, 4)


def close_policy_rows(q_cp, material, num_pvs, pv_mask, scored_mask, q_mask):
    """Only ordinary, near-equal MultiPV positions with substantial material."""
    gap = q_cp[:, 0] - q_cp[:, 1]
    return (
        (material >= 48) & (num_pvs >= 2) & (q_cp[:, 0].abs() <= 30)
        & (gap >= 0) & (gap < 100) & ((q_mask & 3) == 0)
        & (~pv_mask | scored_mask).all(1)
        & (~scored_mask | (q_cp.abs() <= 4000)).all(1)
    )


def mix_policy_targets(base, q_cp, material, num_pvs, pv_mask, scored_mask, q_mask, slots, mix):
    """Redistribute only PV mass, keeping hard negatives and non-PV slots fixed."""
    eligible = close_policy_rows(q_cp, material, num_pvs, pv_mask, scored_mask, q_mask)
    pv = pv_mask & scored_mask & (((q_mask[:, None] >> slots) & 1) == 0)
    cp_logits = torch.sigmoid(0.00368208 * q_cp.float()) / 0.02
    # Finite sentinel keeps even empty (value-only) rows safe.
    cp_probs = F.softmax(cp_logits.masked_fill(~pv, -1e9), dim=1)
    mass = (base * pv).sum(1, keepdim=True)
    return torch.where(eligible[:, None] & pv, torch.lerp(base, cp_probs * mass, mix), base)


def compute_losses_v3(
    model,
    raw_batch: torch.Tensor,
    cfg: LossV3Config,
    tables: LossHelperTables,
    aux_w: float,
    want_aux: bool = True,
    compute_acc: bool = True,
):
    """Compute total v3 loss + component metrics from a `(B, 160)` uint8 batch."""
    (
        boards, masks_u8, q_idx, q_cp, v_cp, q_mask, reply_idx,
        aux, wdl_game, flags_u8, num_pvs, num_scored, _source_id, plies_left,
    ) = unpack_raw_records_v2_gpu(raw_batch)

    if cfg.mirror_aug:
        boards, masks_u8, q_idx, reply_idx = apply_horizontal_mirror(
            boards, masks_u8, q_idx, reply_idx, aux, tables.bitrev_lut,
        )

    boards_l = boards.long()
    aux_l = aux[:, :2].long()  # Stage 0/1/2 use castle + ep; Stage 3 adds hm/rep inputs

    masks_in = masks_u8 if getattr(getattr(model, "cfg", None), "input_masks", "none") != "none" else None
    out = model(boards_l, aux_l, return_aux=want_aux, q_idx=q_idx, masks=masks_in)
    pol = out["pol"]               # (B, 4288)
    val = out["val"]               # (B,)
    v_sf_bins = out["v_sf_bins"]   # (B, 64)
    v_wdl = out["v_wdl"]           # (B, 3)
    err_logit = out["err"]         # (B,)
    q_logits = out["q_logits"]     # (B, 12)
    wp_sf_hat = out["wp_sf_hat"]   # (B,)

    material = material_from_boards(boards, tables.mat_weights)
    s_v, w_v, d_v, l_v, wp_v = scores_to_s_and_wdl(v_cp, material)
    s_q, _, _, _, wp_q = scores_to_s_and_wdl(q_cp, material)

    B = boards.shape[0]
    slots = tables.slot_range
    pv_mask = slots < num_pvs.to(torch.int32).unsqueeze(1)
    # q_cp > UNSCORED_NON_PV excludes both PAD (-32768) and unscored hinge slots (-32767);
    # builders place unscored at >= num_scored today, but never trust the invariant.
    scored_mask = (slots < num_scored.to(torch.int32).unsqueeze(1)) & (q_idx != IDX_PAD) & (q_cp > UNSCORED_NON_PV)
    hinge_mask = (q_cp == UNSCORED_NON_PV) & (q_idx != IDX_PAD) & (num_pvs.to(torch.int32).unsqueeze(1) >= 2)

    # Continuous regret weighting (strictly num_pvs >= 2; neutral 1.0 otherwise)
    has_two_pvs = num_pvs >= 2
    gap = (wp_q[:, 0] - wp_q[:, 1]).clamp(0.0, 0.5)
    w_sharp = torch.where(has_two_pvs, 1.0 + cfg.sharp_alpha * gap, torch.ones_like(gap))

    # 1. Policy loss over 0..num_pvs (or 0..num_scored when pol_include_negs=True)
    pol_mask = scored_mask if cfg.pol_include_negs else pv_mask
    s_pv = s_q.masked_fill(~pol_mask, -1e9)
    pol_p = F.softmax(s_pv / cfg.tau_pol, dim=1) * pol_mask.float()
    if cfg.policy_cp_mix:
        pol_p = mix_policy_targets(
            pol_p, q_cp, material, num_pvs, pv_mask, scored_mask, q_mask, slots, cfg.policy_cp_mix,
        )
    pol_slots = q_idx_to_policy_slot(q_idx.masked_fill(q_idx == IDX_PAD, 0)).long()
    logp = F.log_softmax(pol.float(), dim=-1)
    per_pol = -(logp.gather(1, pol_slots) * pol_p).sum(1)
    has_pol = (num_pvs >= 1).float()
    pol_w = w_sharp * has_pol
    l_pol = (per_pol * pol_w).sum() / pol_w.sum().clamp_min(1.0)

    # 1b. Smooth-L1 negative-policy margin loss on verified hard negatives (wp_gap >= min_gap)
    # Normalize over the full batch (not sparse neg_w.sum()) and keep both sides
    # un-detached so pq/pk dot-product norms stay balanced instead of exploding.
    l_neg_pol = torch.zeros((), device=pol.device, dtype=torch.float32)
    if cfg.w_neg_pol > 0.0:
        is_neg_slot = (slots >= num_pvs.to(torch.int32).unsqueeze(1)) | (((q_mask.unsqueeze(1) >> slots) & 1) != 0)
        wp_best = wp_q[:, :1]
        wp_gap = (wp_best - wp_q).clamp_min(0.0)
        neg_active = is_neg_slot & scored_mask & (num_pvs.unsqueeze(1) >= 1) & (wp_gap >= cfg.neg_pol_min_gap)
        pol_f = pol.float()
        pol_best_l = pol_f.gather(1, pol_slots[:, :1])
        pol_neg_l = pol_f.gather(1, pol_slots)
        margin = (4.0 * wp_gap).clamp(1.0, cfg.neg_pol_max_margin)
        viol = F.relu(pol_neg_l - pol_best_l + margin)
        per_neg = F.smooth_l1_loss(viol, torch.zeros_like(viol), beta=cfg.neg_pol_beta, reduction="none")
        neg_w = neg_active.float()
        l_neg_pol = (per_neg * neg_w).sum() / float(B)

    # 2. Value losses: HL-Gauss V_sf + 3-way V_wdl + PAWN2 scalar v2 (masked to v_cp > CP_PAD)
    has_v = (v_cp > CP_PAD).float()
    v_denom = has_v.sum().clamp_min(1.0)
    hl_t = hl_gauss_targets(wp_v, tables.edges, tables.sigma)
    l_v_sf = (-(F.log_softmax(v_sf_bins.float(), dim=-1) * hl_t).sum(dim=-1) * has_v).sum() / v_denom

    wdl_sf = torch.stack([w_v, d_v, l_v], dim=-1)
    wdl_t = blend_wdl_targets(wdl_sf, wdl_game, cfg.lambda_sf_blend)
    l_v_wdl = (-(F.log_softmax(v_wdl.float(), dim=-1) * wdl_t).sum(dim=-1) * has_v).sum() / v_denom

    l_v_scalar = torch.zeros((), device=pol.device, dtype=torch.float32)
    if cfg.w_v_scalar > 0.0:
        wp_wdl_target = (wdl_t[:, 0] + 0.5 * wdl_t[:, 1]).clamp(0.0, 1.0)
        l_v_scalar = (F.binary_cross_entropy_with_logits(val.float(), wp_wdl_target, reduction="none") * has_v).sum() / v_denom

    # 3. Masked Dueling Q loss over all scored slots (0..num_scored)
    q_bce = F.binary_cross_entropy_with_logits(q_logits.float(), wp_q, reduction="none")
    q_cnt = scored_mask.float().sum(dim=1).clamp_min(1.0)
    per_q = (q_bce * scored_mask.float()).sum(dim=1) / q_cnt
    has_q = (scored_mask.any(dim=1)).float() * w_sharp
    l_q = (per_q * has_q).sum() / has_q.sum().clamp_min(1.0)

    # 4. Free MultiPV-K upper-bound hinge loss on UNSCORED_NON_PV slots (bound = slot num_pvs - 1)
    k_last_idx = (num_pvs.to(torch.int64) - 1).clamp(0, 11).unsqueeze(1)
    wp_bound = wp_q.gather(1, k_last_idx)  # (B, 1)
    q_prob = torch.sigmoid(q_logits.float())
    hinge_viol = F.relu(q_prob - wp_bound - cfg.hinge_eps) ** 2
    l_hinge = (hinge_viol * hinge_mask.float()).sum() / hinge_mask.float().sum().clamp_min(1.0)

    # 5. Detached Value-Error head against pure wp_v (masked to v_cp > CP_PAD)
    err_target = (2.0 * (wp_v - wp_sf_hat.detach()).abs()).clamp(0.0, 1.0)
    l_err = (F.smooth_l1_loss(torch.sigmoid(err_logit.float()), err_target, beta=0.05, reduction="none") * has_v).sum() / v_denom

    # 5b. Moves-Left Head (masked strictly to plies_left < 255)
    l_mlh = torch.zeros((), device=pol.device, dtype=torch.float32)
    if "mlh" in out and cfg.w_mlh > 0.0:
        has_mlh = (plies_left < 255).float()
        mlh_t = plies_left.float().clamp_max(254.0) / 100.0
        l_mlh = (F.smooth_l1_loss(out["mlh"].float(), mlh_t, beta=0.1, reduction="none") * has_mlh).sum() / has_mlh.sum().clamp_min(1.0)

    # 6. Auxiliary heads (bitboards, flags, 4096-way opponent reply)
    l_aux = torch.zeros((), device=pol.device, dtype=torch.float32)
    l_rep = torch.zeros((), device=pol.device, dtype=torch.float32)
    if want_aux and "aux_sq" in out:
        flag_t = ((flags_u8.to(torch.int32).unsqueeze(-1) >> tables.flag_shifts) & 1).float()
        l_aux = 0.25 * F.binary_cross_entropy_with_logits(out["aux_flag"].float(), flag_t)
        if cfg.aux_sq_loss:
            sq_t = aux_mask_targets(masks_u8)
            l_aux = l_aux + F.binary_cross_entropy_with_logits(out["aux_sq"].float(), sq_t)

        if "rep_logits" in out:
            rep_valid = reply_idx < 4096
            rep_safe = reply_idx.masked_fill(~rep_valid, 0).long()
            rep_ce = F.cross_entropy(out["rep_logits"].float(), rep_safe, reduction="none")
            l_rep = (rep_ce * rep_valid.float()).sum() / rep_valid.float().sum().clamp_min(1.0)

    total = (
        l_pol
        + cfg.w_neg_pol * l_neg_pol
        + cfg.w_v_scalar * l_v_scalar
        + cfg.w_v_sf * l_v_sf
        + cfg.w_v_wdl * l_v_wdl
        + cfg.w_q * l_q
        + cfg.w_hinge * l_hinge
        + cfg.w_err * l_err
        + cfg.w_mlh * l_mlh
        + aux_w * (l_aux + cfg.w_reply * l_rep)
    )

    if compute_acc:
        # Top-1 move accuracy among valid Policy rows (note pol_slots[:, 0] can be >4095 for underpromos).
        acc_m = num_pvs >= 1
        acc = ((pol.argmax(1) == pol_slots[:, 0]) & acc_m).float().sum() / acc_m.float().sum().clamp_min(1.0)
    else:
        acc = torch.zeros((), device=pol.device, dtype=torch.float32)

    metrics = {
        "total": total.detach(),
        "pol": l_pol.detach(),
        "neg_pol": l_neg_pol.detach(),
        "v_sc": l_v_scalar.detach(),
        "v_sf": l_v_sf.detach(),
        "v_wdl": l_v_wdl.detach(),
        "q": l_q.detach(),
        "hinge": l_hinge.detach(),
        "err": l_err.detach(),
        "mlh": l_mlh.detach(),
        "aux": l_aux.detach(),
        "rep": l_rep.detach(),
        "acc": acc.detach(),
    }
    return total, metrics
