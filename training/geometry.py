#!/usr/bin/env python3
"""Tactical-geometry attention channels and Layer-0 board feature helpers for LiNN v5.

All functions operate on STM-canonical board tokens `(B, 64)` (0=empty, 1..6 own PNBRQK,
7..12 opp PNBRQK), post-augmentation, so horizontal mirroring commutes cleanly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Ordered channel definitions and named presets for P1/P2/Tier-3.
GEO_CHANNELS = (
    "los_orth0",     # orthogonal, 0 blockers strictly between i and j (first blocker included)
    "los_diag0",     # diagonal, 0 blockers strictly between i and j
    "los_orth1",     # orthogonal, 1 blocker strictly between i and j (x-ray)
    "los_diag1",     # diagonal, 1 blocker strictly between i and j
    "los_orth2",     # orthogonal, >=2 blockers strictly between i and j
    "los_diag2",     # diagonal, >=2 blockers strictly between i and j
    "att",           # att[i, j] = 1 iff piece on square i geometrically attacks j
    "att_t",         # att^T[i, j] = att[j, i] (attacked-by)
    "king_ray_own",  # xray-1 line with one endpoint == own king (tok 6)
    "king_ray_opp",  # xray-1 line with one endpoint == opp king (tok 12)
)

GEO_PACKS: dict[str, tuple[str, ...]] = {
    "none": (),
    "los4": ("los_orth0", "los_diag0", "los_orth1", "los_diag1"),
    "los6": ("los_orth0", "los_diag0", "los_orth1", "los_diag1", "los_orth2", "los_diag2"),
    "los4_att2": ("los_orth0", "los_diag0", "los_orth1", "los_diag1", "att", "att_t"),
    "los6_att2": (
        "los_orth0", "los_diag0", "los_orth1", "los_diag1",
        "los_orth2", "los_diag2", "att", "att_t",
    ),
    "los4_att2_kray2": (
        "los_orth0", "los_diag0", "los_orth1", "los_diag1",
        "att", "att_t", "king_ray_own", "king_ray_opp",
    ),
}

# Canonical mask order in REC_DT_V2 (bytes 64..96): [gives_check, pinned, escape, unsafe_check].
INPUT_MASK_INDICES: dict[str, tuple[int, ...]] = {
    "none": (),
    "pe2": (1, 2),          # pinned, escape
    "full": (0, 1, 2, 3),   # gives_check, pinned, escape, unsafe_check
}
INPUT_MASK_NAMES: dict[int, str] = {
    0: "gives_check",
    1: "pinned",
    2: "escape",
    3: "unsafe_check",
}


def build_rays_table() -> torch.Tensor:
    """Return `(64, 8, 7)` long ray destination table (64 = off-board sentinel).
    Directions 0..3 are orthogonal, 4..7 are diagonal.
    """
    rays = torch.full((64, 8, 7), 64, dtype=torch.long)
    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for s in range(64):
        r, c = divmod(s, 8)
        for d, (dr, dc) in enumerate(dirs):
            for k in range(7):
                rr, cc = r + dr * (k + 1), c + dc * (k + 1)
                if 0 <= rr < 8 and 0 <= cc < 8:
                    rays[s, d, k] = rr * 8 + cc
    return rays


def build_leaper_mask(offsets: list[tuple[int, int]]) -> torch.Tensor:
    """Return `(64, 64)` float32 static move mask for a leaper offset list."""
    m = torch.zeros(64, 64, dtype=torch.float32)
    for s in range(64):
        r, c = divmod(s, 8)
        for dr, dc in offsets:
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 8:
                m[s, rr * 8 + cc] = 1.0
    return m


def build_rel_gab_index() -> torch.Tensor:
    """Return `(4096,)` long gather index into `225` relative-offset bias entries.
    For `(from=i, to=j)`, `idx = (rj - ri + 7) * 15 + (cj - ci + 7)`.
    """
    idx = torch.empty((64, 64), dtype=torch.long)
    for i in range(64):
        ri, ci = divmod(i, 8)
        for j in range(64):
            rj, cj = divmod(j, 8)
            idx[i, j] = (rj - ri + 7) * 15 + (cj - ci + 7)
    return idx.reshape(-1)


class GeometryTables(nn.Module):
    """Non-persistent static lookup tables placed on the model device."""

    def __init__(self):
        super().__init__()
        rays = build_rays_table()
        self.register_buffer("rays", rays, persistent=False)
        self.register_buffer("valid_rays", rays < 64, persistent=False)
        flat_rays = torch.arange(64, dtype=torch.long)[:, None, None] * 65 + rays
        self.register_buffer("flat_orth", flat_rays[:, 0:4].reshape(-1), persistent=False)
        self.register_buffer("flat_diag", flat_rays[:, 4:8].reshape(-1), persistent=False)
        self.register_buffer(
            "knight_m",
            build_leaper_mask([(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]),
            persistent=False,
        )
        self.register_buffer(
            "king_m",
            build_leaper_mask([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]),
            persistent=False,
        )
        self.register_buffer("owncap_m", build_leaper_mask([(1, -1), (1, 1)]), persistent=False)
        self.register_buffer("oppcap_m", build_leaper_mask([(-1, -1), (-1, 1)]), persistent=False)
        self.register_buffer("sq_r", torch.arange(64, dtype=torch.long) // 8, persistent=False)
        self.register_buffer("sq_f", torch.arange(64, dtype=torch.long) % 8, persistent=False)
        # Bitboard popcount LOS tables (int64 bit patterns; bit 63 sign is fine
        # for AND/popcount): between_mask[i, j] has bits of squares strictly
        # between i and j when i, j share a ray, else 0.
        import numpy as _np

        between = _np.zeros((64, 64), dtype=_np.uint64)
        orth_m = _np.zeros((64, 64), dtype=bool)
        diag_m = _np.zeros((64, 64), dtype=bool)
        for i in range(64):
            ri, ci = divmod(i, 8)
            for j in range(64):
                if i == j:
                    continue
                rj, cj = divmod(j, 8)
                dr, dc = rj - ri, cj - ci
                if dr == 0 or dc == 0:
                    orth_m[i, j] = True
                elif abs(dr) == abs(dc):
                    diag_m[i, j] = True
                else:
                    continue
                step_r = (dr > 0) - (dr < 0)
                step_c = (dc > 0) - (dc < 0)
                dist = max(abs(dr), abs(dc))
                bits = _np.uint64(0)
                for k in range(1, dist):
                    bits |= _np.uint64(1) << _np.uint64((ri + step_r * k) * 8 + (ci + step_c * k))
                between[i, j] = bits
        self.register_buffer("between_mask", torch.from_numpy(between.astype(_np.int64)), persistent=False)
        self.register_buffer("orth_mask_buf", torch.from_numpy(orth_m), persistent=False)
        self.register_buffer("diag_mask_buf", torch.from_numpy(diag_m), persistent=False)
        self.register_buffer("sq_pow2", torch.tensor(1, dtype=torch.int64) << torch.arange(64), persistent=False)
        self.register_buffer(
            "popcount_lut", torch.tensor([bin(x).count("1") for x in range(256)], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("knight_b", self.knight_m > 0, persistent=False)
        self.register_buffer("king_b", self.king_m > 0, persistent=False)
        self.register_buffer("owncap_b", self.owncap_m > 0, persistent=False)
        self.register_buffer("oppcap_b", self.oppcap_m > 0, persistent=False)


def _popcount64(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Popcount of int64 bit patterns via byte LUT: `(...,)` int64 -> `(...,)` int64 in [0, 64]."""
    b = x.contiguous().view(torch.uint8).reshape(*x.shape, 8)
    return lut[b.long()].sum(-1)


def compute_los_channels(
    boards: torch.Tensor,
    tables: GeometryTables,
    need_n2: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute LOS/x-ray `(B, 64, 64)` bool maps from STM-canonical `boards` `(B, 64)`.

    Blocker count between i and j is `popcount(occ_bitboard & between_mask[i, j])`
    (exact integer math, identical categories to the ray-walk definition); no
    gather/scatter, so the whole computation fuses under torch.compile."""
    occ_bb = ((boards != 0).to(torch.int64) * tables.sq_pow2).sum(1)  # (B,) disjoint bits
    cnt = _popcount64(occ_bb[:, None, None] & tables.between_mask[None], tables.popcount_lut)
    orth = tables.orth_mask_buf
    diag = tables.diag_mask_buf
    res = {
        "los_orth0": orth & (cnt == 0),
        "los_diag0": diag & (cnt == 0),
        "los_orth1": orth & (cnt == 1),
        "los_diag1": diag & (cnt == 1),
    }
    if need_n2:
        res["los_orth2"] = orth & (cnt >= 2)
        res["los_diag2"] = diag & (cnt >= 2)
    return res


def compute_attack_matrix(
    boards: torch.Tensor,
    los_orth0: torch.Tensor,
    los_diag0: torch.Tensor,
    tables: GeometryTables,
) -> torch.Tensor:
    """Compute `(B, 64, 64)` bool `att[i, j]` iff piece on `i` geometrically attacks `j`.

    `los_orth0`/`los_diag0` are bool maps from `compute_los_channels`."""
    has = boards > 0
    typ = (boards - 1) % 6  # 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K (when has)
    rq = (((typ == 3) | (typ == 4)) & has).unsqueeze(-1)
    bq = (((typ == 2) | (typ == 4)) & has).unsqueeze(-1)
    kn = ((typ == 1) & has).unsqueeze(-1)
    kg = ((typ == 5) & has).unsqueeze(-1)
    op = (boards == 1).unsqueeze(-1)
    ep = (boards == 7).unsqueeze(-1)
    return (
        (los_orth0 & rq)
        | (los_diag0 & bq)
        | (tables.knight_b & kn)
        | (tables.king_b & kg)
        | (tables.owncap_b & op)
        | (tables.oppcap_b & ep)
    )


def compute_geo_maps(
    boards: torch.Tensor,
    channels: tuple[str, ...],
    tables: GeometryTables,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute `(B, len(channels), 64, 64)` geometry bias maps in `dtype`.

    Maps are built as bool (exact 0/1) and cast once at the end, so requesting
    bf16 avoids materializing fp32 intermediates entirely."""
    ch_set = set(channels)
    need_n2 = ("los_orth2" in ch_set) or ("los_diag2" in ch_set)
    maps = compute_los_channels(boards, tables, need_n2=need_n2)

    if ("att" in ch_set) or ("att_t" in ch_set):
        att = compute_attack_matrix(boards, maps["los_orth0"], maps["los_diag0"], tables)
        maps["att"] = att
        if "att_t" in ch_set:
            maps["att_t"] = att.transpose(-1, -2)

    if ("king_ray_own" in ch_set) or ("king_ray_opp" in ch_set):
        xray1 = maps["los_orth1"] | maps["los_diag1"]
        if "king_ray_own" in ch_set:
            is_ok = boards == 6
            maps["king_ray_own"] = xray1 & (is_ok[:, :, None] | is_ok[:, None, :])
        if "king_ray_opp" in ch_set:
            is_ek = boards == 12
            maps["king_ray_opp"] = xray1 & (is_ek[:, :, None] | is_ek[:, None, :])

    return torch.stack([maps[c] for c in channels], dim=1).to(dtype)


def compute_king_rel_indices(
    boards: torch.Tensor,
    tables: GeometryTables,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(dr_own, df_own, dr_opp, df_opp)` each `(B, 64)` long in `[0..14]`."""
    own_ksq = (boards == 6).int().argmax(dim=1)
    opp_ksq = (boards == 12).int().argmax(dim=1)
    dr_own = tables.sq_r.unsqueeze(0) - (own_ksq // 8).unsqueeze(1) + 7
    df_own = tables.sq_f.unsqueeze(0) - (own_ksq % 8).unsqueeze(1) + 7
    dr_opp = tables.sq_r.unsqueeze(0) - (opp_ksq // 8).unsqueeze(1) + 7
    df_opp = tables.sq_f.unsqueeze(0) - (opp_ksq % 8).unsqueeze(1) + 7
    return dr_own, df_own, dr_opp, df_opp


def compute_passed_pawns(boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(own_passed, opp_passed)` `(B, 64)` long (`0` or `1`)."""
    grid = boards.reshape(-1, 8, 8)
    opp = (grid == 7).int()
    ahead_opp = opp.flip(1).cumsum(1).flip(1) - opp
    pad_opp = torch.nn.functional.pad(ahead_opp, (1, 1))
    blk_own = pad_opp[:, :, :-2] + pad_opp[:, :, 1:-1] + pad_opp[:, :, 2:]
    own_passed = ((grid == 1) & (blk_own == 0)).reshape(-1, 64).long()

    own = (grid == 1).int()
    below_own = own.cumsum(1) - own
    pad_own = torch.nn.functional.pad(below_own, (1, 1))
    blk_opp = pad_own[:, :, :-2] + pad_own[:, :, 1:-1] + pad_own[:, :, 2:]
    opp_passed = ((grid == 7) & (blk_opp == 0)).reshape(-1, 64).long()
    return own_passed, opp_passed


def compute_isolated_pawns(boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(own_iso, opp_iso)` `(B, 64)` long (`0` or `1`)."""
    grid = boards.reshape(-1, 8, 8)
    own_f = (grid == 1).any(dim=1).int()  # (B, 8)
    pad_own = torch.nn.functional.pad(own_f, (1, 1))
    has_adj_own = (pad_own[:, :-2] + pad_own[:, 2:]) > 0
    own_iso = ((grid == 1) & ~has_adj_own.unsqueeze(1)).reshape(-1, 64).long()

    opp_f = (grid == 7).any(dim=1).int()  # (B, 8)
    pad_opp = torch.nn.functional.pad(opp_f, (1, 1))
    has_adj_opp = (pad_opp[:, :-2] + pad_opp[:, 2:]) > 0
    opp_iso = ((grid == 7) & ~has_adj_opp.unsqueeze(1)).reshape(-1, 64).long()
    return own_iso, opp_iso


def compute_attack_counts(boards: torch.Tensor, att: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(n_own, n_opp)` `(B, 64)` long clamped to `[0..7]`."""
    att_b = att if att.dtype == torch.bool else (att > 0)
    own = ((boards >= 1) & (boards <= 6)).unsqueeze(-1)
    opp = (boards >= 7).unsqueeze(-1)
    n_own = (att_b & own).sum(dim=1).clamp(0, 7)
    n_opp = (att_b & opp).sum(dim=1).clamp(0, 7)
    return n_own, n_opp


def unpack_masks_to_sq(masks: torch.Tensor) -> torch.Tensor:
    """Convert `(B, 4, 8)` uint8 or `(B, 64, 4)` tensor -> `(B, 64, 4)` long bits."""
    if masks.ndim == 3 and masks.shape[1] == 64 and masks.shape[2] == 4:
        return masks.long()
    assert masks.ndim == 3 and masks.shape[1] == 4 and masks.shape[2] == 8, masks.shape
    masks_i64 = masks.contiguous().view(torch.int64).squeeze(-1)  # (B, 4)
    shifts = torch.arange(64, device=masks.device)
    return ((masks_i64.unsqueeze(-1) >> shifts) & 1).transpose(1, 2).long()
