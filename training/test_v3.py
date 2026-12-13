#!/usr/bin/env python3
"""Unit tests & overfit smoke gate for LiNN v3 (REC_DT_V2, model_v3, loss_v3)."""
from __future__ import annotations

import os
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loss_v3 import (
    CP_PAD,
    IDX_PAD,
    LossHelperTables,
    LossV3Config,
    REC_DT_V2,
    UNSCORED_NON_PV,
    _BITREV_U8_NP,
    _MAT_WEIGHTS_NP,
    apply_horizontal_mirror,
    blend_wdl_targets,
    compute_losses_v3,
    hl_gauss_targets,
    material_from_boards,
    q_idx_to_policy_slot,
    scores_to_s_and_wdl,
    sf_wdl_from_cp,
    unpack_raw_records_v2_gpu,
)
from model_v3 import PawnV3Config, PawnV3Transformer


def test_rec_dt_v2_layout():
    assert REC_DT_V2.itemsize == 160
    for name, (dt, off) in REC_DT_V2.fields.items():
        assert off % dt.alignment == 0, f"unaligned {name} at {off}"


def test_game_result_order_and_missing_label():
    records = np.zeros(4, dtype=REC_DT_V2)
    records["wdl_game"] = [0, 1, 2, 255]
    raw = torch.from_numpy(records.view(np.uint8).reshape(4, 160))
    game = unpack_raw_records_v2_gpu(raw)[8]
    sf = torch.tensor([[0.25, 0.5, 0.25]]).expand(4, -1)
    target = blend_wdl_targets(sf, game, 0.8)
    torch.testing.assert_close(target, torch.tensor([
        [0.2, 0.4, 0.4], [0.2, 0.6, 0.2], [0.4, 0.4, 0.2], [0.25, 0.5, 0.25],
    ]))
    torch.testing.assert_close(target[:, 0] + 0.5 * target[:, 1],
                               torch.tensor([0.4, 0.5, 0.6, 0.5]))


def test_wdl_and_monotonic_s_space():
    # +100 cp at standard middlegame material (58) should give W ≈ 0.500.
    mat = torch.tensor([58.0, 58.0, 24.0, 58.0, 58.0, 58.0, 58.0])
    cps = torch.tensor([100, 4000, 24500, 29001, 29997, 29999, -29998], dtype=torch.int32)
    s, w, d, l, wp = scores_to_s_and_wdl(cps, mat)
    assert torch.isfinite(s).all() and torch.isfinite(w).all()
    assert abs(float(w[0]) - 0.5) < 0.01, f"W(+100cp)={float(w[0])}"
    # Strictly monotonic hierarchy: 100cp < 4000cp < DTZ(24500) < gen_mate(29001) < M2(29997) < M1(29999)
    for i in range(5):
        assert s[i] < s[i + 1], f"non-monotonic s[{i}]={s[i]} vs s[{i+1}]={s[i+1]}"
    assert s[6] < -12.0


def test_horizontal_mirror_parity():
    lut = torch.from_numpy(_BITREV_U8_NP)
    # Build a synthetic row with castle=0, ep=0, piece on a2 (8) -> h2 (15),
    # move a2a4 (8->24), reply h7h5 (55->39), and mask bit on a2 (1<<8).
    boards = torch.zeros((2, 64), dtype=torch.uint8)
    boards[0, 8] = 1
    boards[1, 8] = 1
    masks = torch.zeros((2, 4), dtype=torch.int64)
    masks[0, 0] = 1 << 8
    masks[1, 0] = 1 << 8
    masks_u8 = masks.view(torch.uint8).reshape(2, 4, 8)
    q_idx = torch.full((2, 12), IDX_PAD, dtype=torch.int32)
    q_idx[:, 0] = (8 * 64 + 24) | (1 << 12)  # preserve promo bits!
    reply_idx = torch.tensor([55 * 64 + 39, 55 * 64 + 39], dtype=torch.int32)
    aux = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.uint8)  # row 1 has castling -> no flip!

    b2, m2, q2, r2 = apply_horizontal_mirror(
        boards, masks_u8, q_idx, reply_idx, aux, lut, flip_mask=torch.tensor([True, True]),
    )
    # Row 0 flipped: a2(8)->h2(15), a4(24)->h4(31), reply h7(55)->a7(48), h5(39)->a5(32)
    assert b2[0, 15] == 1 and b2[0, 8] == 0
    assert int(m2[0].view(torch.int64)[0]) == (1 << 15)
    assert int(q2[0, 0]) == ((15 * 64 + 31) | (1 << 12))
    assert int(r2[0]) == (48 * 64 + 32)
    # Row 1 unflipped due to castle != 0
    assert b2[1, 8] == 1
    assert int(q2[1, 0]) == ((8 * 64 + 24) | (1 << 12))


def test_underpromotion_and_dueling_bound():
    cfg = PawnV3Config(dim=64, layers=2, heads=2, gab=False, policy_dim=16, q_dim=16)
    m = PawnV3Transformer(cfg, use_triton_attn=False)
    # Check policy slot mapping for a7a8n (f=48, t=56, pr=1) -> slot 4096
    qi = torch.tensor([[((48 * 64 + 56) | (1 << 12)), ((55 * 64 + 63) | (3 << 12)), IDX_PAD]])
    slots = q_idx_to_policy_slot(qi)
    assert int(slots[0, 0]) == 4096
    assert int(slots[0, 1]) == 4096 + 2 * 64 + 7 * 8 + 7  # 4287

    boards = torch.randint(0, 13, (4, 64))
    aux = torch.zeros((4, 2), dtype=torch.long)
    q_in = torch.full((4, 12), 100, dtype=torch.long)
    out = m(boards, aux, return_aux=True, q_idx=q_in)
    assert out["pol"].shape == (4, 4288)
    assert out["q_logits"].shape == (4, 12)
    # Non-positive advantage invariant: Q <= sigmoid(logit(wp_sf_hat) + eps_adv)
    v_anchor = torch.logit(out["wp_sf_hat"].clamp(1e-4, 1.0 - 1e-4)).unsqueeze(-1)
    assert (out["q_logits"] <= v_anchor + cfg.eps_adv + 1e-5).all()

    # Check stripped Stage-0 export shape compatibility
    m.strip_aux_heads()
    pol_s, val_s = m(boards, aux)
    assert pol_s.shape == (4, 4096) and val_s.shape == (4,)


def test_loss_hinge_and_overfit_smoke():
    # Seeded: unseeded init occasionally stalls above the 0.4x threshold.
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PawnV3Config(dim=64, layers=2, heads=2, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False)
    model = PawnV3Transformer(cfg, use_triton_attn=False).to(dev)
    loss_cfg = LossV3Config(mirror_aug=False)
    tables = LossHelperTables(dev, cfg.n_hl_bins, cfg.hl_sigma_bins)

    # Create 16 deterministic REC_DT_V2 records
    arr = np.zeros(16, dtype=REC_DT_V2)
    arr["boards"][:, 12] = 1  # own pawn
    arr["boards"][:, 4] = 6   # own king
    arr["boards"][:, 60] = 12 # opp king
    arr["q_idx"][:] = IDX_PAD
    arr["q_cp"][:] = CP_PAD
    arr["q_idx"][:, 0] = 12 * 64 + 28
    arr["q_cp"][:, 0] = 120
    arr["q_idx"][:, 1] = 12 * 64 + 20
    arr["q_cp"][:, 1] = 20
    arr["q_idx"][:, 2] = 4 * 64 + 5
    arr["q_cp"][:, 2] = UNSCORED_NON_PV
    arr["v_cp"][:] = 120
    arr["reply_idx"][:] = 52 * 64 + 36
    arr["wdl_game"][:] = 255
    arr["num_pvs"][:] = 2
    arr["num_scored"][:] = 2
    arr["plies_left"][:] = 255

    raw = torch.from_numpy(arr.view(np.uint8).reshape(16, 160)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        tot, m = compute_losses_v3(model, raw, loss_cfg, tables, aux_w=0.08, want_aux=True)
        tot.backward()
        opt.step()
        losses.append(float(tot))
    assert losses[-1] < losses[0] * 0.4, f"did not overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"overfit smoke: {losses[0]:.3f} -> {losses[-1]:.3f}, acc={float(m['acc']):.2f}")


def test_chessbench_cp_pad_and_mlh_masking():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PawnV3Config(dim=64, layers=2, heads=2, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False)
    model = PawnV3Transformer(cfg, use_triton_attn=False).to(dev)
    loss_cfg = LossV3Config(w_mlh=0.05, mirror_aug=False)
    tables = LossHelperTables(dev, cfg.n_hl_bins, cfg.hl_sigma_bins)

    # Pure ChessBench single-pair batch: v_cp = CP_PAD, num_pvs = 0, num_scored = 1, plies_left = 255
    arr = np.zeros(8, dtype=REC_DT_V2)
    arr["boards"][:, 12] = 1; arr["boards"][:, 4] = 6; arr["boards"][:, 60] = 12
    arr["q_idx"][:] = IDX_PAD; arr["q_cp"][:] = CP_PAD
    arr["q_idx"][:, 0] = 12 * 64 + 28; arr["q_cp"][:, 0] = -400
    arr["v_cp"][:] = CP_PAD
    arr["reply_idx"][:] = IDX_PAD
    arr["wdl_game"][:] = 255
    arr["num_pvs"][:] = 0; arr["num_scored"][:] = 1; arr["plies_left"][:] = 255
    # Put MLH target on row 0 only
    arr["plies_left"][0] = 30

    raw = torch.from_numpy(arr.view(np.uint8).reshape(8, 160)).to(dev)
    tot, m = compute_losses_v3(model, raw, loss_cfg, tables, aux_w=0.0, want_aux=False)
    assert torch.isfinite(tot)
    assert float(m["pol"]) == 0.0 and float(m["v_sf"]) == 0.0 and float(m["v_wdl"]) == 0.0
    assert float(m["q"]) > 0.0 and float(m["mlh"]) > 0.0


def test_stage_a_split_vh_grad_scale_and_neg_pol():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PawnV3Config(
        dim=64, layers=2, heads=2, gab=False, policy_dim=16, q_dim=16,
        backbone_bf16=False, split_vh=True, q_anchor_grad_scale=0.2,
    )
    model = PawnV3Transformer(cfg, use_triton_attn=False).to(dev)
    loss_cfg = LossV3Config(
        w_v_scalar=0.0, pol_include_negs=True, w_neg_pol=0.35, mirror_aug=False,
    )
    tables = LossHelperTables(dev, cfg.n_hl_bins, cfg.hl_sigma_bins)

    arr = np.zeros(8, dtype=REC_DT_V2)
    arr["boards"][:, 12] = 1; arr["boards"][:, 4] = 6; arr["boards"][:, 60] = 12
    arr["q_idx"][:] = IDX_PAD; arr["q_cp"][:] = CP_PAD
    arr["q_idx"][:, 0] = 12 * 64 + 28; arr["q_cp"][:, 0] = 100
    arr["q_idx"][:, 1] = 12 * 64 + 20; arr["q_cp"][:, 1] = -450  # hard_neg outside num_pvs
    arr["v_cp"][:] = 100
    arr["q_mask"][:] = 1 << 1
    arr["reply_idx"][:] = IDX_PAD
    arr["wdl_game"][:] = 255
    arr["num_pvs"][:] = 1
    arr["num_scored"][:] = 2
    arr["plies_left"][:] = 255

    raw = torch.from_numpy(arr.view(np.uint8).reshape(8, 160)).to(dev)
    tot, m = compute_losses_v3(model, raw, loss_cfg, tables, aux_w=0.0, want_aux=False)
    tot.backward()
    assert float(m["v_sc"]) == 0.0
    assert float(m["neg_pol"]) > 0.0
    assert model.v_wdl_in.weight.grad is not None
    assert model.v_err_in.weight.grad is not None
    assert model.v2.weight.grad is None
    # Verify q_anchor_grad_scale=0.2 sends gradient from Q loss into v_sf_bins
    model.zero_grad()
    boards = torch.zeros((4, 64), dtype=torch.long, device=dev)
    boards[:, 12] = 1; boards[:, 4] = 6; boards[:, 60] = 12
    aux = torch.zeros((4, 2), dtype=torch.long, device=dev)
    q_in = torch.full((4, 12), 100, dtype=torch.long, device=dev)
    out = model(boards, aux, return_aux=False, q_idx=q_in)
    out["q_logits"].sum().backward()
    assert model.v_sf_bins.weight.grad is not None and model.v_sf_bins.weight.grad.abs().sum() > 0


def test_aux_mask_targets_all_ranks():
    # Regression: byte-shift extraction zeroed squares 8..63.
    from loss_v3 import aux_mask_targets
    m = torch.zeros((1, 4, 8), dtype=torch.uint8)
    # mask0 bit40 (byte5 bit0), mask2 bit9 (byte1 bit1), mask3 bit63 (byte7 bit7), mask1 bit0
    m[0, 0, 5] = 0b00000001
    m[0, 2, 1] = 0b00000010
    m[0, 3, 7] = 0b10000000
    m[0, 1, 0] = 0b00000001
    t = aux_mask_targets(m)
    assert t.shape == (1, 64, 4)
    assert float(t[0, 40, 0]) == 1.0 and float(t[0, 9, 2]) == 1.0
    assert float(t[0, 63, 3]) == 1.0 and float(t[0, 0, 1]) == 1.0
    assert float(t.sum()) == 4.0


def test_unscored_slot_inside_num_scored_excluded():
    # Regression: scored_mask used q_cp > CP_PAD (-32768), admitting UNSCORED (-32767)
    # slots that sit inside num_scored (corrupt/legacy shards). They must be excluded.
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PawnV3Config(dim=64, layers=2, heads=2, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False)
    model = PawnV3Transformer(cfg, use_triton_attn=False).to(dev)
    loss_cfg = LossV3Config(mirror_aug=False, pol_include_negs=True, w_neg_pol=0.35)
    tables = LossHelperTables(dev, cfg.n_hl_bins, cfg.hl_sigma_bins)

    def make(num_scored, slot2_cp):
        arr = np.zeros(8, dtype=REC_DT_V2)
        arr["boards"][:, 12] = 1; arr["boards"][:, 4] = 6; arr["boards"][:, 60] = 12
        arr["q_idx"][:] = IDX_PAD; arr["q_cp"][:] = CP_PAD
        arr["q_idx"][:, 0] = 12 * 64 + 28; arr["q_cp"][:, 0] = 100
        arr["q_idx"][:, 1] = 12 * 64 + 20; arr["q_cp"][:, 1] = 20
        arr["q_idx"][:, 2] = 12 * 64 + 36; arr["q_cp"][:, 2] = slot2_cp
        arr["v_cp"][:] = 100
        arr["reply_idx"][:] = IDX_PAD
        arr["wdl_game"][:] = 255
        arr["num_pvs"][:] = 2
        arr["num_scored"][:] = num_scored
        arr["plies_left"][:] = 255
        return torch.from_numpy(arr.view(np.uint8).reshape(8, 160)).to(dev)

    with torch.no_grad():
        _, m_bad = compute_losses_v3(model, make(3, -32767), loss_cfg, tables, aux_w=0.0, want_aux=False)
        _, m_ok = compute_losses_v3(model, make(2, -32767), loss_cfg, tables, aux_w=0.0, want_aux=False)
    # UNSCORED slot inside num_scored must not change q/pol losses vs excluding it by range.
    assert abs(float(m_bad["q"]) - float(m_ok["q"])) < 1e-6
    assert abs(float(m_bad["pol"]) - float(m_ok["pol"])) < 1e-6


if __name__ == "__main__":
    test_rec_dt_v2_layout()
    test_game_result_order_and_missing_label()
    test_wdl_and_monotonic_s_space()
    test_horizontal_mirror_parity()
    test_underpromotion_and_dueling_bound()
    test_loss_hinge_and_overfit_smoke()
    test_chessbench_cp_pad_and_mlh_masking()
    test_stage_a_split_vh_grad_scale_and_neg_pol()
    test_aux_mask_targets_all_ranks()
    test_unscored_slot_inside_num_scored_excluded()
    print("ALL v3 TESTS PASSED")
