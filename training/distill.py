#!/usr/bin/env python3
"""Distillation shard schema (`DISTILL_REC_V1`, 640 bytes), GPU unpacking,
horizontal mirror augmentation, and teacher/Mode-C loss functions (v5 §8, §15.4, §16.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from loss import (
    CP_PAD,
    IDX_PAD,
    LossHelperTables,
    aux_mask_targets,
    hl_gauss_targets,
    material_from_boards,
    q_idx_to_policy_slot,
    scores_to_s_and_wdl,
)

K_DISTILL = 64

DISTILL_FLAG_HAS_SF_HARD = 1 << 0
DISTILL_FLAG_HAS_SEARCH_Q = 1 << 1
DISTILL_FLAG_HAS_SEARCH_VISITS = 1 << 2

DISTILL_REC_DT = np.dtype([
    ("boards",        "u1",  (64,)),          # 0..64    STM-canonical tokens 0..12
    ("masks",         "<u8", (4,)),           # 64..96   aux bitboards [gives_check, pinned, escape, unsafe_check]
    ("aux",           "u1",  (4,)),           # 96..100  [castle, ep, hm_bucket, rep_state]
    ("n_legal",       "u1"),                  # 100..101 total legal moves (clamped 255)
    ("n_stored",      "u1"),                  # 101..102 stored moves in slots 0..n_stored (<= 64)
    ("n_visited",     "u1"),                  # 102..103 visited moves count (Mode C) or n_stored
    ("flags",         "u1"),                  # 103..104 bitmask of DISTILL_FLAG_*
    ("move_idx",      "<u2", (K_DISTILL,)),   # 104..232 packed q_idx ((f*64+t)|(promo<<12)), IDX_PAD=65535
    ("teacher_prob",  "<f2", (K_DISTILL,)),   # 232..360 forward teacher softmax prob over all legal moves
    ("teacher_q_wp",  "<f2", (K_DISTILL,)),   # 360..488 teacher/search action-Q wp in [0, 1] (NaN if unvisited)
    ("visit_count",   "<u2", (K_DISTILL,)),   # 488..616 Mode C visit count per move (0 = unvisited)
    ("teacher_wdl",   "<f4", (3,)),           # 616..628 STM teacher [W, D, L]
    ("teacher_wp_sf", "<f4"),                 # 628..632 STM teacher wp_sf_hat in [0, 1]
    ("retained_mass", "<f4"),                 # 632..636 sum of teacher_prob over stored slots (<= 1.0)
    ("sf_v_cp",       "<i2"),                 # 636..638 optional hard SF v_cp (CP_PAD if unlabeled)
    ("sf_best_idx",   "<u2"),                 # 638..640 optional hard SF best q_idx (IDX_PAD if unlabeled)
])
assert DISTILL_REC_DT.itemsize == 640


@dataclass
class DistillLossConfig:
    target_mode: str = "forward"      # "forward", "visit_prop", "search_q"
    trunc_mode: str = "residual"      # "renorm", "residual" (residual suppresses illegal logits)
    search_q_temp: float = 0.05       # temperature in wp units for search_q mode
    search_prior_mix: float = 0.15    # blend of teacher_prob in visit_prop/search_q to calibrate 0-visit moves
    fallback_forward: bool = False    # per-row fallback to forward renorm when search flag is absent (mixed shards)
    sf_hl_mix: float = 0.50           # blend of hard SF HL-Gauss target into v_sf_bins when sf_v_cp is present
    err_use_sf: bool = True           # train err_head against sf_v_cp when present (avoids teacher-error blindspot)
    w_v_scalar: float = 0.50
    w_v_sf: float = 0.50
    w_v_wdl: float = 0.50
    w_q: float = 0.50
    w_err: float = 0.15
    w_hard_pol: float = 0.0           # masked hard SF policy CE (0 when unlabeled)
    w_hard_v: float = 0.0             # masked hard SF WDL/HL-Gauss weight
    mirror_aug: bool = True
    aux_sq_loss: bool = True

    def __post_init__(self):
        if not 0.0 <= self.search_prior_mix <= 1.0:
            raise ValueError("search_prior_mix must be in [0, 1]")
        if not 0.0 <= self.sf_hl_mix <= 1.0:
            raise ValueError("sf_hl_mix must be in [0, 1]")


def unpack_distill_records_gpu(raw: torch.Tensor):
    """Unpack `(B, 640)` uint8 GPU tensor into typed tensors matching `DISTILL_REC_DT`."""
    assert raw.dtype == torch.uint8 and raw.ndim == 2 and raw.shape[1] == 640
    boards = raw[:, 0:64]
    masks_u8 = raw[:, 64:96].reshape(-1, 4, 8)
    aux = raw[:, 96:100]
    n_legal = raw[:, 100]
    n_stored = raw[:, 101]
    n_visited = raw[:, 102]
    flags = raw[:, 103]
    move_idx = raw[:, 104:232].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    teacher_prob = raw[:, 232:360].contiguous().view(torch.float16)
    teacher_q_wp = raw[:, 360:488].contiguous().view(torch.float16)
    visit_count = raw[:, 488:616].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    teacher_wdl = raw[:, 616:628].contiguous().view(torch.float32)
    teacher_wp_sf = raw[:, 628:632].contiguous().view(torch.float32).squeeze(1)
    retained_mass = raw[:, 632:636].contiguous().view(torch.float32).squeeze(1)
    sf_v_cp = raw[:, 636:638].contiguous().view(torch.int16).squeeze(1).to(torch.int32)
    sf_best_idx = raw[:, 638:640].contiguous().view(torch.int16).squeeze(1).to(torch.int32) & 0xFFFF
    return (
        boards, masks_u8, aux, n_legal, n_stored, n_visited, flags,
        move_idx, teacher_prob, teacher_q_wp, visit_count,
        teacher_wdl, teacher_wp_sf, retained_mass, sf_v_cp, sf_best_idx,
    )


def apply_horizontal_mirror_distill(
    boards: torch.Tensor,
    masks_u8: torch.Tensor,
    move_idx: torch.Tensor,
    sf_best_idx: torch.Tensor,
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

    m_valid = move_idx != IDX_PAD
    m_mir = torch.where(m_valid, move_idx ^ 0x01C7, move_idx)
    move_idx = torch.where(do_flip[:, None], m_mir, move_idx)

    b_valid = sf_best_idx != IDX_PAD
    b_mir = torch.where(b_valid, sf_best_idx ^ 0x01C7, sf_best_idx)
    sf_best_idx = torch.where(do_flip, b_mir, sf_best_idx)
    return boards, masks_u8, move_idx, sf_best_idx


def compute_losses_distill(
    model,
    raw_batch: torch.Tensor,
    cfg: DistillLossConfig,
    tables: LossHelperTables,
    aux_w: float,
    want_aux: bool = True,
    compute_acc: bool = True,
):
    """Compute student distillation + optional masked hard-label losses from `(B, 640)` records."""
    (
        boards, masks_u8, aux, n_legal, n_stored, _n_visited, flags,
        move_idx, teacher_prob, teacher_q_wp, visit_count,
        teacher_wdl, teacher_wp_sf, retained_mass, sf_v_cp, sf_best_idx,
    ) = unpack_distill_records_gpu(raw_batch)

    if cfg.mirror_aug:
        boards, masks_u8, move_idx, sf_best_idx = apply_horizontal_mirror_distill(
            boards, masks_u8, move_idx, sf_best_idx, aux, tables.bitrev_lut,
        )

    boards_l = boards.long()
    aux_l = aux[:, :2].long()
    masks_in = masks_u8 if getattr(getattr(model, "cfg", None), "input_masks", "none") != "none" else None
    out = model(boards_l, aux_l, return_aux=want_aux, q_idx=move_idx, masks=masks_in)

    pol = out["pol"]
    val = out["val"]
    v_sf_bins = out["v_sf_bins"]
    v_wdl = out["v_wdl"]
    err_logit = out["err"]
    q_logits = out["q_logits"]
    wp_sf_hat = out["wp_sf_hat"]

    B = boards.shape[0]
    slots = torch.arange(K_DISTILL, device=boards.device, dtype=torch.int32).unsqueeze(0)
    stored_m = (slots < n_stored.to(torch.int32).unsqueeze(1)) & (move_idx != IDX_PAD)
    pol_slots = q_idx_to_policy_slot(move_idx.masked_fill(move_idx == IDX_PAD, 0)).long()

    # 1. Policy distillation target
    if cfg.target_mode == "forward":
        t_raw = teacher_prob.float().clamp_min(0.0) * stored_m.float()
        has_pol = (n_stored >= 1).float() * (t_raw.sum(dim=1) > 1e-6).float()
        if cfg.trunc_mode == "renorm":
            t_dist = t_raw / t_raw.sum(dim=1, keepdim=True).clamp_min(1e-7)
            s_logits = pol.float().gather(1, pol_slots).masked_fill(~stored_m, -1e9)
            s_logp = F.log_softmax(s_logits, dim=-1)
            per_pol = -((t_dist * s_logp) * stored_m.float()).sum(dim=1)
        elif cfg.trunc_mode == "residual":
            all_logp = F.log_softmax(pol.float(), dim=-1)
            stored_logp = all_logp.gather(1, pol_slots)
            stored_p = (stored_logp.exp() * stored_m.float()).sum(dim=1)
            full_legal = n_stored >= n_legal
            res_t = torch.where(
                full_legal,
                torch.zeros_like(retained_mass, dtype=torch.float32),
                (1.0 - retained_mass.float().clamp(0.0, 1.0)).clamp_min(0.0),
            )
            res_s = (1.0 - stored_p).clamp_min(1e-7)
            t_f = torch.where(full_legal.unsqueeze(1), t_raw / t_raw.sum(dim=1, keepdim=True).clamp_min(1e-7), t_raw)
            per_pol = -((t_f * stored_logp) * stored_m.float()).sum(dim=1) - res_t * torch.log(res_s)
        else:
            raise ValueError(f"unknown trunc_mode {cfg.trunc_mode!r}")
        q_mask = stored_m & torch.isfinite(teacher_q_wp)
        target_best_slot = pol_slots.gather(1, t_raw.argmax(dim=1, keepdim=True)).squeeze(1)
    elif cfg.target_mode in ("visit_prop", "search_q"):
        visited_m = stored_m & (visit_count > 0)
        # Mode C §16.2: exclude rows with fewer than two visited moves from policy KL.
        has_search_pol = (visited_m.sum(dim=1) >= 2).float()
        if cfg.target_mode == "visit_prop":
            vc = visit_count.float() * visited_m.float()
            search_dist = vc / vc.sum(dim=1, keepdim=True).clamp_min(1.0)
            search_flag_bit = DISTILL_FLAG_HAS_SEARCH_VISITS
        else:
            q_valid = visited_m & torch.isfinite(teacher_q_wp)
            q_safe = torch.where(q_valid, teacher_q_wp.float().clamp(0.0, 1.0), torch.full_like(teacher_q_wp, -1e9, dtype=torch.float32))
            search_dist = F.softmax(q_safe / cfg.search_q_temp, dim=-1) * q_valid.float()
            has_search_pol = (q_valid.sum(dim=1) >= 2).float()
            search_flag_bit = DISTILL_FLAG_HAS_SEARCH_Q
        fwd_raw = teacher_prob.float().clamp_min(0.0) * stored_m.float()
        fwd_sum = fwd_raw.sum(dim=1, keepdim=True)
        fwd_dist = fwd_raw / fwd_sum.clamp_min(1e-7)
        if cfg.search_prior_mix > 0.0:
            alpha = torch.where(
                fwd_sum > 1e-6,
                torch.full_like(fwd_sum, cfg.search_prior_mix),
                torch.zeros_like(fwd_sum),
            )
            t_search = (1.0 - alpha) * search_dist + alpha * fwd_dist
        else:
            t_search = search_dist
        q_search_mask = visited_m & torch.isfinite(teacher_q_wp)
        if cfg.fallback_forward:
            is_search_row = (flags.to(torch.int32) & search_flag_bit) != 0
            t_dist = torch.where(is_search_row.unsqueeze(1), t_search, fwd_dist)
            has_fwd_pol = (n_stored >= 1).float() * (fwd_sum.squeeze(1) > 1e-6).float()
            has_pol = torch.where(is_search_row, has_search_pol, has_fwd_pol)
            q_mask = torch.where(is_search_row.unsqueeze(1), q_search_mask, stored_m & torch.isfinite(teacher_q_wp))
        else:
            t_dist = t_search
            has_pol = has_search_pol
            q_mask = q_search_mask
        if cfg.trunc_mode == "renorm":
            s_logits = pol.float().gather(1, pol_slots).masked_fill(~stored_m, -1e9)
            s_logp = F.log_softmax(s_logits, dim=-1)
            per_pol = -((t_dist * s_logp) * stored_m.float()).sum(dim=1)
        elif cfg.trunc_mode == "residual":
            all_logp = F.log_softmax(pol.float(), dim=-1)
            stored_logp = all_logp.gather(1, pol_slots)
            stored_p = (stored_logp.exp() * stored_m.float()).sum(dim=1)
            full_legal = n_stored >= n_legal
            res_t = torch.where(
                full_legal,
                torch.zeros_like(retained_mass, dtype=torch.float32),
                (1.0 - retained_mass.float().clamp(0.0, 1.0)).clamp_min(0.0),
            )
            res_s = (1.0 - stored_p).clamp_min(1e-7)
            if cfg.fallback_forward:
                fwd_t = torch.where(full_legal.unsqueeze(1), fwd_dist, fwd_raw)
                fwd_ce = -((fwd_t * stored_logp) * stored_m.float()).sum(dim=1) - res_t * torch.log(res_s)
                search_ce = -((t_search * stored_logp) * stored_m.float()).sum(dim=1) - res_t * torch.log(res_s)
                per_pol = torch.where(is_search_row, search_ce, fwd_ce)
            else:
                per_pol = -((t_dist * stored_logp) * stored_m.float()).sum(dim=1) - res_t * torch.log(res_s)
        else:
            raise ValueError(f"unknown trunc_mode {cfg.trunc_mode!r}")
        target_best_slot = pol_slots.gather(1, t_dist.argmax(dim=1, keepdim=True)).squeeze(1)
    else:
        raise ValueError(f"unknown target_mode {cfg.target_mode!r}")

    l_pol = (per_pol * has_pol).sum() / has_pol.sum().clamp_min(1.0)

    # 2. Value distillation (WDL + HL-Gauss + scalar + error head)
    wdl_t = teacher_wdl.float().clamp(0.0, 1.0)
    wdl_t = wdl_t / wdl_t.sum(dim=-1, keepdim=True).clamp_min(1e-7)
    wp_t = teacher_wp_sf.float().clamp(0.0, 1.0)
    has_hv_bool = sf_v_cp > CP_PAD
    need_sf_v = (cfg.w_hard_v > 0.0) or (cfg.sf_hl_mix > 0.0) or cfg.err_use_sf
    if need_sf_v:
        mat = material_from_boards(boards, tables.mat_weights)
        _, w_sf, d_sf, l_sf, wp_sf = scores_to_s_and_wdl(sf_v_cp, mat)
        hl_sf = hl_gauss_targets(wp_sf, tables.edges, tables.sigma)
        wdl_sf = torch.stack([w_sf, d_sf, l_sf], dim=-1)
    else:
        wp_sf = wdl_sf = hl_sf = None

    # dump_distill --mode modec writes placeholder binary WDL [root_wp, 0, 1-root_wp]
    # (no 3-way WDL head in Stage-1 bins); mask those from 3-way KL so they don't
    # force D -> 0 against real 3-way forward-distilled shards.
    has_search_flag = (flags.to(torch.int32) & (DISTILL_FLAG_HAS_SEARCH_VISITS | DISTILL_FLAG_HAS_SEARCH_Q)) != 0
    has_real_wdl = (~(has_search_flag & (wdl_t[:, 1] <= 1e-6))).float()
    per_v_wdl = -(F.log_softmax(v_wdl.float(), dim=-1) * wdl_t).sum(dim=-1)
    l_v_wdl = (per_v_wdl * has_real_wdl).sum() / has_real_wdl.sum().clamp_min(1.0)

    hl_teacher = hl_gauss_targets(wp_t, tables.edges, tables.sigma)
    if hl_sf is not None and cfg.sf_hl_mix > 0.0:
        hl_mix = (1.0 - cfg.sf_hl_mix) * hl_teacher + cfg.sf_hl_mix * hl_sf
        hl_t = torch.where(has_hv_bool.unsqueeze(1), hl_mix, hl_teacher)
    else:
        hl_t = hl_teacher
    l_v_sf = -(F.log_softmax(v_sf_bins.float(), dim=-1) * hl_t).sum(dim=-1).mean()

    l_v_scalar = torch.zeros((), device=pol.device, dtype=torch.float32)
    if cfg.w_v_scalar > 0.0:
        wp_wdl_target = (wdl_t[:, 0] + 0.5 * wdl_t[:, 1]).clamp(0.0, 1.0)
        l_v_scalar = F.binary_cross_entropy_with_logits(val.float(), wp_wdl_target)

    if wp_sf is not None and cfg.err_use_sf:
        err_ref_wp = torch.where(has_hv_bool, wp_sf, wp_t)
    else:
        err_ref_wp = wp_t
    err_target = (2.0 * (err_ref_wp - wp_sf_hat.detach()).abs()).clamp(0.0, 1.0)
    l_err = F.smooth_l1_loss(torch.sigmoid(err_logit.float()), err_target, beta=0.05)

    # 3. Masked Action-Q distillation (strictly over q_mask, avoiding unvisited NaNs)
    q_target = torch.where(q_mask, teacher_q_wp.float().clamp(0.0, 1.0), torch.zeros_like(q_logits, dtype=torch.float32))
    q_bce = F.binary_cross_entropy_with_logits(q_logits.float(), q_target, reduction="none")
    q_cnt = q_mask.float().sum(dim=1).clamp_min(1.0)
    per_q = (q_bce * q_mask.float()).sum(dim=1) / q_cnt
    has_q = q_mask.any(dim=1).float()
    l_q = (per_q * has_q).sum() / has_q.sum().clamp_min(1.0)

    # 4. Optional masked hard-label SF terms (zeroed cleanly on unlabeled boards)
    l_hard_pol = torch.zeros((), device=pol.device, dtype=torch.float32)
    if cfg.w_hard_pol > 0.0:
        has_hp = (sf_best_idx != IDX_PAD).float()
        hp_slot = q_idx_to_policy_slot(sf_best_idx.masked_fill(sf_best_idx == IDX_PAD, 0)).long()
        hp_ce = F.cross_entropy(pol.float(), hp_slot, reduction="none")
        l_hard_pol = (hp_ce * has_hp).sum() / has_hp.sum().clamp_min(1.0)

    l_hard_v = torch.zeros((), device=pol.device, dtype=torch.float32)
    if cfg.w_hard_v > 0.0:
        has_hv = has_hv_bool.float()
        hv_denom = has_hv.sum().clamp_min(1.0)
        lv_s = (-(F.log_softmax(v_sf_bins.float(), dim=-1) * hl_sf).sum(dim=-1) * has_hv).sum() / hv_denom
        lv_w = (-(F.log_softmax(v_wdl.float(), dim=-1) * wdl_sf).sum(dim=-1) * has_hv).sum() / hv_denom
        l_hard_v = 0.5 * (lv_s + lv_w)

    # 5. Optional square aux BCE
    l_aux = torch.zeros((), device=pol.device, dtype=torch.float32)
    if want_aux and cfg.aux_sq_loss and "aux_sq" in out:
        sq_t = aux_mask_targets(masks_u8)
        l_aux = F.binary_cross_entropy_with_logits(out["aux_sq"].float(), sq_t)

    total = (
        l_pol
        + cfg.w_v_scalar * l_v_scalar
        + cfg.w_v_sf * l_v_sf
        + cfg.w_v_wdl * l_v_wdl
        + cfg.w_q * l_q
        + cfg.w_err * l_err
        + cfg.w_hard_pol * l_hard_pol
        + cfg.w_hard_v * l_hard_v
        + aux_w * l_aux
    )

    if compute_acc:
        acc_m = has_pol > 0.5
        s_acc_logits = pol.float().gather(1, pol_slots).masked_fill(~stored_m, -1e9)
        pred_slot = pol_slots.gather(1, s_acc_logits.argmax(1, keepdim=True)).squeeze(1)
        acc = ((pred_slot == target_best_slot) & acc_m).float().sum() / acc_m.float().sum().clamp_min(1.0)
    else:
        acc = torch.zeros((), device=pol.device, dtype=torch.float32)

    metrics = {
        "total": total.detach(),
        "pol": l_pol.detach(),
        "v_sc": l_v_scalar.detach(),
        "v_sf": l_v_sf.detach(),
        "v_wdl": l_v_wdl.detach(),
        "q": l_q.detach(),
        "hinge": torch.zeros((), device=pol.device, dtype=torch.float32),
        "err": l_err.detach(),
        "rep": l_hard_pol.detach(),
        "aux": l_aux.detach(),
        "acc": acc.detach(),
    }
    return total, metrics
