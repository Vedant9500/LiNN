#!/usr/bin/env python3
"""GPU forward teacher labeler & §16.2 Mode-C entropy calibration tool.

Labels shared decontaminated `DISTILL_REC_V1` base boards (from `dump_distill --mode boards`)
with a PyTorch v3/v4 teacher checkpoint (pre-tail or tail), preserving exact teacher SHA-256
and legal-move support (including castling and underpromotions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from distill import DISTILL_REC_DT, K_DISTILL
from loss import IDX_PAD, q_idx_to_policy_slot
from model import load_v3_checkpoint
from pawn_board import uci_to_idx


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def board_from_canonical_row(boards_row: np.ndarray, aux_row: np.ndarray) -> chess.Board:
    tok_chars = ".PNBRQKpnbrqk"
    ranks = []
    for r in range(7, -1, -1):
        empty = 0
        s = []
        for f in range(8):
            tk = int(boards_row[r * 8 + f])
            if tk == 0:
                empty += 1
            else:
                if empty:
                    s.append(str(empty))
                    empty = 0
                s.append(tok_chars[tk])
        if empty:
            s.append(str(empty))
        ranks.append("".join(s))
    c = int(aux_row[0])
    cs = "".join(ch for bit, ch in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if c & bit) or "-"
    ep = int(aux_row[1])
    ep_s = f"{chr(ord('a') + ep - 1)}6" if 1 <= ep <= 8 else "-"
    return chess.Board(f"{'/'.join(ranks)} w {cs} {ep_s} 0 1")


def all_legal_q_indices(board: chess.Board) -> list[int]:
    out = []
    for mv in board.legal_moves:
        if board.is_castling(mv):
            df = 6 if chess.square_file(mv.to_square) > chess.square_file(mv.from_square) else 2
            to_sq = chess.square(df, chess.square_rank(mv.from_square))
            sq_pair = mv.from_square * 64 + to_sq
        else:
            sq_pair = uci_to_idx(mv.uci(), False)
        pr = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}.get(mv.promotion, 0)
        out.append(sq_pair | (pr << 12))
    return out


def label_from_base(args):
    dev = args.device
    teacher = load_v3_checkpoint(args.ckpt, device=dev, stripped=False)
    assert teacher.cfg.use_v3_heads, "teacher checkpoint must have v3 heads (v_wdl, v_sf_bins, aq/ak)"
    ckpt_sha = sha256_file(args.ckpt)

    src = np.memmap(args.inp, dtype=DISTILL_REC_DT, mode="r")
    n = len(src) if args.max_rows is None else min(len(src), args.max_rows)
    dst = np.memmap(args.out, dtype=DISTILL_REC_DT, mode="w+", shape=(n,))

    t0 = time.time()
    sum_ent = 0.0
    trunc_rows = 0
    for s in range(0, n, args.batch):
        e = min(n, s + args.batch)
        chunk = np.array(src[s:e], copy=True)
        bs = e - s

        boards_t = torch.from_numpy(chunk["boards"]).long().to(dev)
        aux_t = torch.from_numpy(chunk["aux"][:, :2]).long().to(dev)
        masks_t = torch.from_numpy(chunk["masks"].view(np.uint8).reshape(bs, 4, 8)).to(dev) \
            if teacher.cfg.input_masks != "none" else None
        move_idx_np = chunk["move_idx"].astype(np.int32)
        n_stored_np = chunk["n_stored"].astype(np.int32)
        n_legal_np = chunk["n_legal"].astype(np.int32)

        with torch.no_grad():
            q_in = torch.from_numpy(move_idx_np).long().to(dev)
            out = teacher(boards_t, aux_t, return_aux=False, q_idx=q_in, masks=masks_t)
            pol = out["pol"].float()
            wdl = F.softmax(out["v_wdl"].float(), dim=-1).cpu().numpy()
            wp_sf = out["wp_sf_hat"].float().cpu().numpy()
            q_wps = torch.sigmoid(out["q_logits"].float()).cpu().numpy()

            slots = torch.arange(K_DISTILL, device=dev).unsqueeze(0)
            n_st_t = torch.from_numpy(n_stored_np).to(dev).unsqueeze(1)
            valid = (slots < n_st_t) & (q_in != IDX_PAD)
            pol_slots = q_idx_to_policy_slot(q_in.masked_fill(q_in == IDX_PAD, 0)).long()
            leg_logits = pol.gather(1, pol_slots).masked_fill(~valid, -1e9)
            leg_probs = (F.softmax(leg_logits / args.temp, dim=-1) * valid.float()).cpu().numpy()

        # Handle rare >64 legal move positions densely (v5 §8)
        for bi in range(bs):
            if n_legal_np[bi] > K_DISTILL:
                trunc_rows += 1
                b = board_from_canonical_row(chunk["boards"][bi], chunk["aux"][bi])
                all_idx = all_legal_q_indices(b)
                q_all = torch.tensor([all_idx], dtype=torch.long, device=dev)
                with torch.no_grad():
                    m_i = masks_t[bi:bi + 1] if masks_t is not None else None
                    o1 = teacher(boards_t[bi:bi + 1], aux_t[bi:bi + 1], return_aux=False, q_idx=q_all, masks=m_i)
                    sl1 = q_idx_to_policy_slot(q_all)[0]
                    lg1 = o1["pol"][0, sl1].float()
                    pr1 = F.softmax(lg1 / args.temp, dim=-1).cpu().numpy()
                    qw1 = torch.sigmoid(o1["q_logits"][0].float()).cpu().numpy()
                top_k = min(args.top_k, len(all_idx))
                order = np.argsort(-pr1)[:top_k]
                move_idx_np[bi] = IDX_PAD
                move_idx_np[bi, :top_k] = np.array([all_idx[j] for j in order], dtype=np.int32)
                leg_probs[bi] = 0.0
                leg_probs[bi, :top_k] = pr1[order]
                q_wps[bi] = np.nan
                q_wps[bi, :top_k] = qw1[order]
                n_stored_np[bi] = top_k
                chunk["n_stored"][bi] = top_k
                chunk["retained_mass"][bi] = float(pr1[order].sum())
            else:
                k_cur = int(n_stored_np[bi])
                if args.top_k < k_cur:
                    order = np.argsort(-leg_probs[bi, :k_cur])[:args.top_k]
                    kept_p = leg_probs[bi, order]
                    kept_q = q_wps[bi, order]
                    kept_idx = move_idx_np[bi, order]
                    move_idx_np[bi] = IDX_PAD
                    move_idx_np[bi, :args.top_k] = kept_idx
                    leg_probs[bi] = 0.0
                    leg_probs[bi, :args.top_k] = kept_p
                    q_wps[bi] = np.nan
                    q_wps[bi, :args.top_k] = kept_q
                    chunk["n_stored"][bi] = args.top_k
                    chunk["retained_mass"][bi] = float(kept_p.sum())
                else:
                    chunk["retained_mass"][bi] = 1.0
                    q_wps[bi, k_cur:] = np.nan

            p_pos = leg_probs[bi, :int(chunk["n_stored"][bi])]
            p_pos = p_pos[p_pos > 1e-12]
            sum_ent += float(-(p_pos * np.log(p_pos)).sum())

        chunk["move_idx"] = move_idx_np.astype(np.uint16)
        chunk["n_visited"] = chunk["n_stored"]
        chunk["teacher_prob"] = leg_probs.astype(np.float16)
        chunk["teacher_q_wp"] = q_wps.astype(np.float16)
        chunk["teacher_wdl"] = wdl.astype(np.float32)
        chunk["teacher_wp_sf"] = wp_sf.astype(np.float32)
        dst[s:e] = chunk

    dst.flush()
    dt = time.time() - t0
    meta = {
        "mode": "forward_teacher",
        "ckpt": os.path.realpath(args.ckpt),
        "ckpt_sha256": ckpt_sha,
        "input": os.path.realpath(args.inp),
        "rows": n,
        "top_k": args.top_k,
        "temp": args.temp,
        "truncated_rows": trunc_rows,
        "mean_entropy": sum_ent / max(1, n),
        "elapsed_s": dt,
        "pos_per_s": n / max(dt, 1e-6),
    }
    with open(f"{args.out}.meta.json", "w") as mf:
        json.dump(meta, mf, indent=1)
    print(
        f"labeled {n:,} rows in {dt:.1f}s ({n / max(dt, 1e-6):,.0f} pos/s), "
        f"trunc={trunc_rows}, mean_H={meta['mean_entropy']:.3f}, ckpt_sha={ckpt_sha[:12]}"
    )


def entropy_report(args):
    """§16.2 entropy calibration report on Mode-C distillation shards."""
    mm = np.memmap(args.entropy_report, dtype=DISTILL_REC_DT, mode="r")
    n = len(mm) if args.max_rows is None else min(len(mm), args.max_rows)
    temps = [float(x) for x in args.temps.split(",")]
    vis = mm["visit_count"][:n].astype(np.float64)
    q_wp = mm["teacher_q_wp"][:n].astype(np.float64)
    fwd_p = mm["teacher_prob"][:n].astype(np.float64)

    mask = vis > 0
    ge2 = mask.sum(axis=1) >= 2
    print(f"rows={n:,} ge2_visited={int(ge2.sum()):,} ({100.0 * ge2.mean():.1f}%) mean_vis={mask.sum(axis=1).mean():.2f}")
    if not ge2.any():
        return

    vis_g = vis[ge2]
    m_g = mask[ge2]
    q_g = q_wp[ge2]
    f_g = fwd_p[ge2] * m_g

    # Verify visited Q range in [0, 1] (§16.2)
    q_vals = q_g[m_g]
    assert np.isfinite(q_vals).all() and (q_vals >= 0.0).all() and (q_vals <= 1.0).all(), "visited Q outside [0, 1]!"

    def stats(dist: np.ndarray, label: str):
        p = np.where(m_g & (dist > 1e-12), dist, 1.0)
        h = -(np.where(m_g & (dist > 1e-12), dist, 0.0) * np.log(p)).sum(axis=1)
        pmax = dist.max(axis=1)
        print(
            f"  {label:<16} mean_H={h.mean():.4f} p10_H={np.percentile(h, 10):.4f} "
            f"min_H={h.min():.4f} collapsed(max>0.99)={(pmax > 0.99).mean()*100:.2f}%"
        )

    vp = vis_g / vis_g.sum(axis=1, keepdims=True)
    fp = f_g / np.maximum(f_g.sum(axis=1, keepdims=True), 1e-12)
    stats(vp, "visit_prop")
    stats(fp, "forward_same_sup")
    for t in temps:
        logits = np.where(m_g, q_g / t, -1e9)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.where(m_g, np.exp(logits), 0.0)
        sq = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        stats(sq, f"search_q(T={t:g})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="Teacher .pt checkpoint")
    ap.add_argument("--in", dest="inp", help="Shared base DISTILL_REC_V1 file")
    ap.add_argument("--out", help="Output labeled DISTILL_REC_V1 file")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--top-k", type=int, default=K_DISTILL)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--entropy-report", help="Run §16.2 entropy calibration report on a Mode-C shard")
    ap.add_argument("--temps", default="0.02,0.05,0.10,0.20")
    args = ap.parse_args()

    if args.entropy_report:
        entropy_report(args)
    else:
        assert args.ckpt and args.inp and args.out, "need --ckpt, --in, --out (or --entropy-report)"
        label_from_base(args)


if __name__ == "__main__":
    main()
