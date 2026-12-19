#!/usr/bin/env python3
"""Calibration diagnostics for LiNN v3/v4/v5 checkpoints on REC_DT_V2 shards.

Separates ranking (top-1 / AUROC) from probability calibration (NLL, KL, Brier,
ECE, bias, and optimal post-hoc temperature scaling T) across:
  - Policy (full 4288 softmax, plus optional legal-move masked softmax)
  - Value WDL (3-way KL, expected wp Brier/ECE/bias, game-outcome slice if present)
  - Value SF (64-bin HL-Gauss KL, expected wp Brier/ECE/bias)
  - Scalar value (`val`)
  - Dueling Q (`q_logits` on scored MultiPV moves)
  - `err_head` & policy-confidence cascade (correlation, ECE, miss AUROCs)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loss import (
    CP_PAD,
    IDX_PAD,
    LossHelperTables,
    REC_DT_V2,
    hl_gauss_targets,
    material_from_boards,
    q_idx_to_policy_slot,
    scores_to_s_and_wdl,
)
from model import load_v3_checkpoint


def resolve_shard_path(path: str) -> str:
    if os.path.isdir(path):
        val_p = os.path.join(path, "val.bin")
        if os.path.exists(val_p):
            return val_p
        t0_p = os.path.join(path, "train_00000.bin")
        if os.path.exists(t0_p):
            return t0_p
        raise FileNotFoundError(f"no val.bin or train_00000.bin in {path}")
    return path


def ece_from_bins(conf: np.ndarray, outcome: np.ndarray, n_bins: int = 15):
    """Equal-width ECE on [0, 1]. Returns (ece, bins_list)."""
    if len(conf) == 0:
        return float("nan"), []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges, right=False) - 1, 0, n_bins - 1)
    n = float(len(conf))
    ece = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        mc = float(conf[m].mean())
        mo = float(outcome[m].mean())
        ece += (cnt / n) * abs(mo - mc)
        bins.append((float(edges[b]), float(edges[b + 1]), cnt, mc, mo))
    return float(ece), bins


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties via average ranks)."""
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def fit_temperature_1d(loss_fn, lo: float = -2.0, hi: float = 2.0, steps: int = 40) -> float:
    """Golden-section search on log(T) in [lo, hi] for strictly unimodal NLL/KL."""
    gr = (5.0 ** 0.5 - 1.0) * 0.5
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = loss_fn(float(np.exp(c)))
    fd = loss_fn(float(np.exp(d)))
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = loss_fn(float(np.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = loss_fn(float(np.exp(d)))
    return float(np.exp(0.5 * (a + b)))


def build_legal_mask_row(board_u8: np.ndarray, castle: int, ep_file: int) -> list[int]:
    """Reconstruct STM-canonical chess.Board and return legal policy slots [0..4287]."""
    import chess

    # Tokens: 0 empty, 1..6 own PNBRQK (white up the board), 7..12 opp PNBRQK.
    p_map = {
        1: chess.Piece(chess.PAWN, chess.WHITE),
        2: chess.Piece(chess.KNIGHT, chess.WHITE),
        3: chess.Piece(chess.BISHOP, chess.WHITE),
        4: chess.Piece(chess.ROOK, chess.WHITE),
        5: chess.Piece(chess.QUEEN, chess.WHITE),
        6: chess.Piece(chess.KING, chess.WHITE),
        7: chess.Piece(chess.PAWN, chess.BLACK),
        8: chess.Piece(chess.KNIGHT, chess.BLACK),
        9: chess.Piece(chess.BISHOP, chess.BLACK),
        10: chess.Piece(chess.ROOK, chess.BLACK),
        11: chess.Piece(chess.QUEEN, chess.BLACK),
        12: chess.Piece(chess.KING, chess.BLACK),
    }
    b = chess.Board.empty()
    b.turn = chess.WHITE
    for sq in range(64):
        tok = int(board_u8[sq])
        if tok != 0:
            b.set_piece_at(sq, p_map[tok])
    cr = 0
    if castle & 1:
        cr |= chess.BB_H1
    if castle & 2:
        cr |= chess.BB_A1
    if castle & 4:
        cr |= chess.BB_H8
    if castle & 8:
        cr |= chess.BB_A8
    b.castling_rights = cr
    b.ep_square = (5 * 8 + (ep_file - 1)) if (1 <= ep_file <= 8) else None

    promo_code = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}
    slots: list[int] = []
    for mv in b.legal_moves:
        f, t = mv.from_square, mv.to_square
        pr = promo_code.get(mv.promotion, 0) if mv.promotion else 0
        if pr > 0 and 48 <= f <= 55 and 56 <= t <= 63:
            slots.append(4096 + (pr - 1) * 64 + (f - 48) * 8 + (t - 56))
        else:
            slots.append(f * 64 + t)
    return slots


def _fit_pol_temp(logits_t: torch.Tensor, target_t: torch.Tensor) -> tuple[float, float, float]:
    """Fit scalar T on (N, C) logits vs class indices target_t (N,)."""
    def loss_fn(T: float) -> float:
        return float(F.cross_entropy(logits_t / T, target_t).item())
    nll0 = loss_fn(1.0)
    T = fit_temperature_1d(loss_fn)
    nllT = loss_fn(T)
    return T, nll0, nllT


def _pol_stats_from_logits(logits_t: torch.Tensor, target_t: torch.Tensor, n_bins: int):
    probs = F.softmax(logits_t, dim=-1)
    conf_t, pred_t = probs.max(dim=-1)
    corr_t = (pred_t == target_t).float()
    # Multi-class Brier: sum(p^2) - 2*p[y] + 1
    p_y = probs.gather(1, target_t.unsqueeze(1)).squeeze(1)
    brier = float(((probs * probs).sum(dim=-1) - 2.0 * p_y + 1.0).mean().item())
    nll = float(F.cross_entropy(logits_t, target_t).item())
    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item())
    conf = conf_t.cpu().numpy()
    corr = corr_t.cpu().numpy()
    ece, bins = ece_from_bins(conf, corr, n_bins)
    return {
        "top1": float(corr.mean()),
        "nll": nll,
        "brier": brier,
        "ece": ece,
        "conf": float(conf.mean()),
        "gap": float(conf.mean() - corr.mean()),
        "ent": ent,
        "bins": bins,
        "conf_arr": conf,
        "corr_arr": corr,
    }


def _collect_outputs(model, all_rows: np.ndarray, dev: str, batch: int, tables: LossHelperTables):
    has_masks = getattr(model.cfg, "input_masks", "none") != "none"
    pol_best_list = []
    pol_max_list = []
    pol_sumsq_list = []
    pol_pbest_list = []
    pol_ent_list = []
    pol_corr_list = []
    pol_lse_list = []
    # For temperature scaling of full 4288 policy, store top-64 or subsample (see below)
    pol_logits_sub = []
    pol_tgt_sub = []
    pol_sub_cap = 20000

    v_wdl_logits_l, wdl_sf_l, wp_sf_l, wdl_game_l = [], [], [], []
    v_sf_logits_l, wp_sf_hat_l = [], []
    val_logit_l = []
    err_prob_l = []
    q_logit_l, q_wp_l, q_corr_l, q_n_l = [], [], [], 0

    with torch.no_grad():
        for s in range(0, len(all_rows), batch):
            chunk = all_rows[s: s + batch]
            raw = torch.from_numpy(np.ascontiguousarray(chunk).copy().view(np.uint8).reshape(-1, 160)).to(dev)
            boards = raw[:, 0:64].long()
            masks_u8 = raw[:, 64:96].reshape(-1, 4, 8) if has_masks else None
            q_idx = raw[:, 96:120].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            q_cp = raw[:, 120:144].contiguous().view(torch.int16).to(torch.int32)
            v_cp = raw[:, 144:146].contiguous().view(torch.int16).squeeze(1).to(torch.int32)
            aux = raw[:, 150:152].long()
            wdl_game = raw[:, 154]
            num_pvs = raw[:, 156]
            num_scored = raw[:, 157]

            out = model(boards, aux, return_aux=False, q_idx=q_idx, masks=masks_u8)
            mat = material_from_boards(boards, tables.mat_weights)
            _, w_v, d_v, l_v, wp_v = scores_to_s_and_wdl(v_cp, mat)
            _, _, _, _, wp_q = scores_to_s_and_wdl(q_cp, mat)

            pol = out["pol"].float()
            pol_slots = q_idx_to_policy_slot(q_idx.masked_fill(q_idx == IDX_PAD, 0)).long()
            has_p = num_pvs >= 1
            best_sl = pol_slots[:, 0]

            if has_p.any():
                pp = pol[has_p]
                bs = best_sl[has_p]
                probs = F.softmax(pp, dim=-1)
                p_best = probs.gather(1, bs.unsqueeze(1)).squeeze(1)
                c_max, c_arg = probs.max(dim=-1)
                pol_corr_list.append((c_arg == bs).float().cpu())
                pol_max_list.append(c_max.cpu())
                pol_pbest_list.append(p_best.cpu())
                pol_sumsq_list.append((probs * probs).sum(dim=-1).cpu())
                pol_ent_list.append(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).cpu())
                pol_lse_list.append(F.cross_entropy(pp, bs, reduction="none").cpu())
                pol_best_list.append(bs.cpu())
                if sum(x.shape[0] for x in pol_logits_sub) < pol_sub_cap:
                    take = min(pp.shape[0], pol_sub_cap - sum(x.shape[0] for x in pol_logits_sub))
                    # Store in fp16 on CPU to keep memory tiny (~170MB for 20k x 4288)
                    pol_logits_sub.append(pp[:take].half().cpu())
                    pol_tgt_sub.append(bs[:take].cpu())

            has_v = v_cp > CP_PAD
            if has_v.any():
                v_wdl_logits_l.append(out["v_wdl"][has_v].float().cpu())
                wdl_sf_l.append(torch.stack([w_v[has_v], d_v[has_v], l_v[has_v]], dim=-1).float().cpu())
                wp_sf_l.append(wp_v[has_v].float().cpu())
                wdl_game_l.append(wdl_game[has_v].cpu())
                v_sf_logits_l.append(out["v_sf_bins"][has_v].float().cpu())
                wp_sf_hat_l.append(out["wp_sf_hat"][has_v].float().cpu())
                val_logit_l.append(out["val"][has_v].float().cpu())
                err_prob_l.append(torch.sigmoid(out["err"][has_v].float()).cpu())

            slots = torch.arange(12, device=dev).unsqueeze(0)
            scored = (slots < num_scored.to(torch.int32).unsqueeze(1)) & (q_idx != IDX_PAD)
            if scored.any():
                q_logit_l.append(out["q_logits"][scored].float().cpu())
                q_wp_l.append(wp_q[scored].float().cpu())
                has_q_row = scored.any(dim=1)
                if has_q_row.any():
                    q_pred_r = out["q_logits"][has_q_row].masked_fill(~scored[has_q_row], -1e9)
                    q_lab_r = wp_q[has_q_row].masked_fill(~scored[has_q_row], -1e9)
                    q_corr_l.append((q_pred_r.argmax(1) == q_lab_r.argmax(1)).float().cpu())
                    q_n_l += int(has_q_row.sum().item())

    return {
        "pol_corr": torch.cat(pol_corr_list).numpy(),
        "pol_max": torch.cat(pol_max_list).numpy(),
        "pol_pbest": torch.cat(pol_pbest_list).numpy(),
        "pol_sumsq": torch.cat(pol_sumsq_list).numpy(),
        "pol_ent": torch.cat(pol_ent_list).numpy(),
        "pol_nll": torch.cat(pol_lse_list).numpy(),
        "pol_logits_sub": torch.cat(pol_logits_sub),
        "pol_tgt_sub": torch.cat(pol_tgt_sub),
        "v_wdl_logits": torch.cat(v_wdl_logits_l),
        "wdl_sf": torch.cat(wdl_sf_l),
        "wp_sf": torch.cat(wp_sf_l),
        "wdl_game": torch.cat(wdl_game_l),
        "v_sf_logits": torch.cat(v_sf_logits_l),
        "wp_sf_hat": torch.cat(wp_sf_hat_l),
        "val_logit": torch.cat(val_logit_l),
        "err_prob": torch.cat(err_prob_l),
        "q_logit": torch.cat(q_logit_l),
        "q_wp": torch.cat(q_wp_l),
        "q_top1": float(torch.cat(q_corr_l).mean().item()) if q_corr_l else float("nan"),
        "q_rows": q_n_l,
    }


def _eval_legal_policy(model, all_rows: np.ndarray, dev: str, batch: int, legal_limit: int, n_bins: int):
    has_masks = getattr(model.cfg, "input_masks", "none") != "none"
    rows = all_rows[:legal_limit]
    logits_list = []
    targets_list = []
    legal_mass_list = []
    n_bad_label = 0
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            chunk = rows[s: s + batch]
            raw = torch.from_numpy(np.ascontiguousarray(chunk).copy().view(np.uint8).reshape(-1, 160)).to(dev)
            boards = raw[:, 0:64].long()
            masks_u8 = raw[:, 64:96].reshape(-1, 4, 8) if has_masks else None
            q_idx = raw[:, 96:120].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            aux = raw[:, 150:152].long()
            num_pvs = raw[:, 156]
            out = model(boards, aux, return_aux=False, masks=masks_u8)
            pol = out["pol"].float()
            probs_all = F.softmax(pol, dim=-1)
            best_slots = q_idx_to_policy_slot(q_idx[:, 0].masked_fill(q_idx[:, 0] == IDX_PAD, 0)).long().cpu().numpy()
            boards_np = chunk["boards"]
            aux_np = chunk["aux"]
            npvs_np = num_pvs.cpu().numpy()
            mask = torch.full((len(chunk), 4288), False, dtype=torch.bool, device=dev)
            keep = []
            for i in range(len(chunk)):
                if npvs_np[i] < 1:
                    continue
                slots = build_legal_mask_row(boards_np[i], int(aux_np[i, 0]), int(aux_np[i, 1]))
                if int(best_slots[i]) not in slots:
                    n_bad_label += 1
                    continue
                mask[i, slots] = True
                keep.append(i)
            if not keep:
                continue
            k_t = torch.tensor(keep, device=dev, dtype=torch.long)
            pm = probs_all[k_t].masked_fill(~mask[k_t], 0.0).sum(dim=-1)
            legal_mass_list.append(pm.cpu())
            lm = pol[k_t].masked_fill(~mask[k_t], -1e9)
            logits_list.append(lm.half().cpu())
            targets_list.append(torch.tensor(best_slots[keep], dtype=torch.long))
    if not logits_list:
        return None
    L = torch.cat(logits_list).to(device=dev, dtype=torch.float32)
    Y = torch.cat(targets_list).to(device=dev, dtype=torch.long)
    st = _pol_stats_from_logits(L, Y, n_bins)
    T, nll0, nllT = _fit_pol_temp(L, Y)
    stT = _pol_stats_from_logits(L / T, Y, n_bins)
    return {
        "n": int(len(Y)),
        "skipped_illegal_label": n_bad_label,
        "legal_mass": float(torch.cat(legal_mass_list).mean().item()),
        "top1": st["top1"],
        "nll": nll0,
        "brier": st["brier"],
        "ece": st["ece"],
        "conf": st["conf"],
        "gap": st["gap"],
        "ent": st["ent"],
        "T": T,
        "nll_T": nllT,
        "ece_T": stT["ece"],
        "bins": st["bins"],
    }


def evaluate_checkpoint(ckpt: str, all_rows: np.ndarray, dev: str, batch: int, n_bins: int, legal_limit: int):
    model = load_v3_checkpoint(ckpt, device=dev)
    tables = LossHelperTables(dev, model.cfg.n_hl_bins, model.cfg.hl_sigma_bins)
    d = _collect_outputs(model, all_rows, dev, batch, tables)

    # 1. Policy (full 4288)
    p_corr = d["pol_corr"]
    p_max = d["pol_max"]
    p_brier = float((d["pol_sumsq"] - 2.0 * d["pol_pbest"] + 1.0).mean())
    p_ece, p_bins = ece_from_bins(p_max, p_corr, n_bins)
    p_miss = (1.0 - p_corr).astype(np.float64)
    pconf_auroc_miss = auroc_binary(1.0 - p_max, p_miss)
    pent_auroc_miss = auroc_binary(d["pol_ent"], p_miss)
    L_sub = d["pol_logits_sub"].to(device=dev, dtype=torch.float32)
    Y_sub = d["pol_tgt_sub"].to(device=dev, dtype=torch.long)
    p_T, p_sub_nll0, p_sub_nllT = _fit_pol_temp(L_sub, Y_sub)
    p_sub_stT = _pol_stats_from_logits(L_sub / p_T, Y_sub, n_bins)
    p_sub_st0 = _pol_stats_from_logits(L_sub, Y_sub, n_bins)

    pol_res = {
        "n": int(len(p_corr)),
        "top1": float(p_corr.mean()),
        "nll": float(d["pol_nll"].mean()),
        "brier": p_brier,
        "ece": p_ece,
        "conf": float(p_max.mean()),
        "gap": float(p_max.mean() - p_corr.mean()),
        "ent": float(d["pol_ent"].mean()),
        "T": p_T,
        "sub_n": int(len(Y_sub)),
        "sub_nll": p_sub_nll0,
        "sub_nll_T": p_sub_nllT,
        "sub_ece": p_sub_st0["ece"],
        "sub_ece_T": p_sub_stT["ece"],
        "conf_auroc_miss": pconf_auroc_miss,
        "ent_auroc_miss": pent_auroc_miss,
        "bins": p_bins,
    }

    # 2. Value WDL
    wdl_log = d["v_wdl_logits"].to(dev)
    wdl_t = d["wdl_sf"].to(dev)
    wp_t = d["wp_sf"].numpy()
    h_wdl = float(-(wdl_t * torch.log(wdl_t.clamp_min(1e-7))).sum(dim=-1).mean().item())
    def wdl_kl_fn(T: float) -> float:
        return float(-(F.log_softmax(wdl_log / T, dim=-1) * wdl_t).sum(dim=-1).mean().item()) - h_wdl
    wdl_kl0 = wdl_kl_fn(1.0)
    wdl_T = fit_temperature_1d(wdl_kl_fn)
    wdl_klT = wdl_kl_fn(wdl_T)
    wdl_p = F.softmax(wdl_log, dim=-1).cpu().numpy()
    wp_wdl = wdl_p[:, 0] + 0.5 * wdl_p[:, 1]
    wp_wdl_ece, wdl_bins = ece_from_bins(wp_wdl, wp_t, n_bins)
    wdl_pT = F.softmax(wdl_log / wdl_T, dim=-1).cpu().numpy()
    wp_wdl_T = wdl_pT[:, 0] + 0.5 * wdl_pT[:, 1]
    wp_wdl_eceT, _ = ece_from_bins(wp_wdl_T, wp_t, n_bins)

    wdl_res = {
        "n": int(len(wp_t)),
        "kl": wdl_kl0,
        "T": wdl_T,
        "kl_T": wdl_klT,
        "brier": float(((wp_wdl - wp_t) ** 2).mean()),
        "mae": float(np.abs(wp_wdl - wp_t).mean()),
        "ece": wp_wdl_ece,
        "ece_T": wp_wdl_eceT,
        "bias": float((wp_wdl - wp_t).mean()),
        "bins": wdl_bins,
    }
    wg = d["wdl_game"].numpy()
    gm = wg <= 2
    if gm.any():
        # REC_DT_V2 wdl_game: 0=loss, 1=draw, 2=win
        g_wp = wg[gm].astype(np.float32) * 0.5
        wdl_res["game_n"] = int(gm.sum())
        wdl_res["game_brier"] = float(((wp_wdl[gm] - g_wp) ** 2).mean())
        wdl_res["game_ece"], _ = ece_from_bins(wp_wdl[gm], g_wp, n_bins)
        wdl_res["game_bias"] = float((wp_wdl[gm] - g_wp).mean())

    # 3. Value SF (64-bin HL-Gauss)
    vsf_log = d["v_sf_logits"].to(dev)
    hl_t = hl_gauss_targets(d["wp_sf"].to(dev), tables.edges, tables.sigma)
    h_hl = float(-(hl_t * torch.log(hl_t.clamp_min(1e-7))).sum(dim=-1).mean().item())
    def vsf_kl_fn(T: float) -> float:
        return float(-(F.log_softmax(vsf_log / T, dim=-1) * hl_t).sum(dim=-1).mean().item()) - h_hl
    vsf_kl0 = vsf_kl_fn(1.0)
    vsf_T = fit_temperature_1d(vsf_kl_fn)
    vsf_klT = vsf_kl_fn(vsf_T)
    wp_sf_hat = d["wp_sf_hat"].numpy()
    wp_sf_ece, vsf_bins = ece_from_bins(wp_sf_hat, wp_t, n_bins)
    vsf_pT = F.softmax(vsf_log / vsf_T, dim=-1)
    wp_sf_hat_T = (vsf_pT * model.hl_centers).sum(dim=-1).cpu().numpy()
    wp_sf_eceT, _ = ece_from_bins(wp_sf_hat_T, wp_t, n_bins)
    vsf_res = {
        "n": int(len(wp_t)),
        "kl": vsf_kl0,
        "T": vsf_T,
        "kl_T": vsf_klT,
        "brier": float(((wp_sf_hat - wp_t) ** 2).mean()),
        "mae": float(np.abs(wp_sf_hat - wp_t).mean()),
        "ece": wp_sf_ece,
        "ece_T": wp_sf_eceT,
        "bias": float((wp_sf_hat - wp_t).mean()),
        "bins": vsf_bins,
    }

    # 4. Scalar value head (`val`)
    val_l = d["val_logit"].to(dev)
    wp_t_dev = d["wp_sf"].to(dev)
    def val_bce_fn(T: float) -> float:
        return float(F.binary_cross_entropy_with_logits(val_l / T, wp_t_dev).item())
    val_bce0 = val_bce_fn(1.0)
    val_T = fit_temperature_1d(val_bce_fn)
    val_bceT = val_bce_fn(val_T)
    val_p = torch.sigmoid(val_l).cpu().numpy()
    val_ece, _ = ece_from_bins(val_p, wp_t, n_bins)
    val_pT = torch.sigmoid(val_l / val_T).cpu().numpy()
    val_eceT, _ = ece_from_bins(val_pT, wp_t, n_bins)
    val_res = {
        "bce": val_bce0,
        "T": val_T,
        "bce_T": val_bceT,
        "brier": float(((val_p - wp_t) ** 2).mean()),
        "mae": float(np.abs(val_p - wp_t).mean()),
        "ece": val_ece,
        "ece_T": val_eceT,
        "bias": float((val_p - wp_t).mean()),
    }

    # 5. Dueling Q
    ql = d["q_logit"].to(dev)
    qw = d["q_wp"].to(dev)
    def q_bce_fn(T: float) -> float:
        return float(F.binary_cross_entropy_with_logits(ql / T, qw).item())
    q_bce0 = q_bce_fn(1.0)
    q_T = fit_temperature_1d(q_bce_fn)
    q_bceT = q_bce_fn(q_T)
    qp = torch.sigmoid(ql).cpu().numpy()
    qwn = qw.cpu().numpy()
    q_ece, _ = ece_from_bins(qp, qwn, n_bins)
    qpT = torch.sigmoid(ql / q_T).cpu().numpy()
    q_eceT, _ = ece_from_bins(qpT, qwn, n_bins)
    q_res = {
        "rows": d["q_rows"],
        "n_slots": int(len(qwn)),
        "top1": d["q_top1"],
        "bce": q_bce0,
        "T": q_T,
        "bce_T": q_bceT,
        "brier": float(((qp - qwn) ** 2).mean()),
        "mae": float(np.abs(qp - qwn).mean()),
        "ece": q_ece,
        "ece_T": q_eceT,
        "bias": float((qp - qwn).mean()),
    }

    # 6. Error head (`err_head`) calibration & cascade utility
    err_hat = d["err_prob"].numpy()
    err_true = np.clip(2.0 * np.abs(wp_t - wp_sf_hat), 0.0, 1.0)
    err_ece, _ = ece_from_bins(err_hat, err_true, n_bins)
    pearson = float(np.corrcoef(err_hat, err_true)[0, 1]) if err_hat.std() > 0 and err_true.std() > 0 else float("nan")
    big_err = (np.abs(wp_t - wp_sf_hat) >= 0.15).astype(np.float64)
    err_auroc_val = auroc_binary(err_hat, big_err)
    err_auroc_miss = auroc_binary(err_hat, p_miss) if len(err_hat) == len(p_miss) else float("nan")
    err_res = {
        "mean_pred": float(err_hat.mean()),
        "mean_true": float(err_true.mean()),
        "bias": float((err_hat - err_true).mean()),
        "mae": float(np.abs(err_hat - err_true).mean()),
        "ece": err_ece,
        "pearson": pearson,
        "big_err_rate": float(big_err.mean()),
        "auroc_big_val_err": err_auroc_val,
        "auroc_pol_miss": err_auroc_miss,
    }

    # 7. Legal-masked policy (optional)
    leg_res = _eval_legal_policy(model, all_rows, dev, batch, legal_limit, n_bins) if legal_limit > 0 else None

    return {
        "ckpt": ckpt,
        "input_masks": model.cfg.input_masks,
        "pol": pol_res,
        "pol_legal": leg_res,
        "wdl": wdl_res,
        "vsf": vsf_res,
        "val": val_res,
        "q": q_res,
        "err": err_res,
    }


def print_report(r: dict, show_bins: bool = False):
    print(f"\n=== {r['ckpt']} (masks={r['input_masks']}) ===")
    p = r["pol"]
    print(
        f"  POL(4288)  n={p['n']:,} top1={p['top1']*100:.2f}% nll={p['nll']:.4f} "
        f"brier={p['brier']:.4f} conf={p['conf']:.4f} gap={p['gap']:+.4f} "
        f"ece={p['ece']:.4f} ent={p['ent']:.3f} | "
        f"T*={p['T']:.3f} (sub nll {p['sub_nll']:.4f}->{p['sub_nll_T']:.4f}, ece {p['sub_ece']:.4f}->{p['sub_ece_T']:.4f})"
    )
    print(
        f"    cascade  AUROC(miss): (1-pmax)={p['conf_auroc_miss']:.4f} "
        f"ent={p['ent_auroc_miss']:.4f} err_hat={r['err']['auroc_pol_miss']:.4f}"
    )
    pl = r["pol_legal"]
    if pl is not None:
        print(
            f"  POL(legal) n={pl['n']:,} (skip={pl['skipped_illegal_label']}) leg_mass={pl['legal_mass']*100:.2f}% "
            f"top1={pl['top1']*100:.2f}% nll={pl['nll']:.4f} brier={pl['brier']:.4f} "
            f"conf={pl['conf']:.4f} gap={pl['gap']:+.4f} ece={pl['ece']:.4f} ent={pl['ent']:.3f} | "
            f"T*={pl['T']:.3f} (nll->{pl['nll_T']:.4f}, ece->{pl['ece_T']:.4f})"
        )
    w = r["wdl"]
    print(
        f"  V_WDL      n={w['n']:,} kl={w['kl']:.4f} T*={w['T']:.3f} kl_T={w['kl_T']:.4f} | "
        f"wp brier={w['brier']:.4f} mae={w['mae']:.4f} bias={w['bias']:+.4f} "
        f"ece={w['ece']:.4f} ece_T={w['ece_T']:.4f}"
    )
    if "game_n" in w:
        print(
            f"    vs game  n={w['game_n']:,} brier={w['game_brier']:.4f} "
            f"bias={w['game_bias']:+.4f} ece={w['game_ece']:.4f}"
        )
    s = r["vsf"]
    print(
        f"  V_SF(HL)   n={s['n']:,} kl={s['kl']:.4f} T*={s['T']:.3f} kl_T={s['kl_T']:.4f} | "
        f"wp brier={s['brier']:.4f} mae={s['mae']:.4f} bias={s['bias']:+.4f} "
        f"ece={s['ece']:.4f} ece_T={s['ece_T']:.4f}"
    )
    v = r["val"]
    print(
        f"  V_SCALAR   bce={v['bce']:.4f} T*={v['T']:.3f} bce_T={v['bce_T']:.4f} | "
        f"wp brier={v['brier']:.4f} mae={v['mae']:.4f} bias={v['bias']:+.4f} "
        f"ece={v['ece']:.4f} ece_T={v['ece_T']:.4f}"
    )
    q = r["q"]
    print(
        f"  DUEL_Q     rows={q['rows']:,} slots={q['n_slots']:,} top1={q['top1']*100:.2f}% | "
        f"bce={q['bce']:.4f} T*={q['T']:.3f} bce_T={q['bce_T']:.4f} | "
        f"brier={q['brier']:.4f} mae={q['mae']:.4f} bias={q['bias']:+.4f} "
        f"ece={q['ece']:.4f} ece_T={q['ece_T']:.4f}"
    )
    e = r["err"]
    print(
        f"  ERR_HEAD   pred={e['mean_pred']:.4f} true={e['mean_true']:.4f} bias={e['bias']:+.4f} "
        f"mae={e['mae']:.4f} ece={e['ece']:.4f} r={e['pearson']:.3f} | "
        f"AUROC(|dv|>=0.15, rate={e['big_err_rate']*100:.1f}%)={e['auroc_big_val_err']:.4f}"
    )
    if show_bins:
        for label, bins in (("POL_legal" if pl else "POL_4288", (pl or p)["bins"]), ("V_WDL_wp", w["bins"]), ("V_SF_wp", s["bins"])):
            print(f"    [{label} bins]")
            for lo, hi, cnt, mc, mo in bins:
                print(f"      [{lo:.2f},{hi:.2f}) n={cnt:6d}  pred={mc:.3f}  emp={mo:.3f}  diff={mo-mc:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="/mnt/games/lily_v4flash/shards-hf-mpv3-110m/val.bin")
    ap.add_argument("--limit", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--legal-limit", type=int, default=5000)
    ap.add_argument("--show-bins", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    shard = resolve_shard_path(args.data)
    mm = np.memmap(shard, dtype=REC_DT_V2, mode="r")
    all_rows = np.asarray(mm[: args.limit] if args.limit > 0 else mm)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"eval_calibration: {len(all_rows):,} rows from {shard} (dev={dev}, bins={args.bins}, legal_limit={args.legal_limit})")

    results = []
    for ckpt in args.ckpts:
        r = evaluate_checkpoint(ckpt, all_rows, dev, args.batch, args.bins, args.legal_limit)
        print_report(r, show_bins=args.show_bins)
        results.append(r)

    if args.json:
        # Strip bulky bin lists if desired? Keep them, they are tiny.
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
