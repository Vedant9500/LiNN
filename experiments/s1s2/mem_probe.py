#!/usr/bin/env python3
"""Memory probe 1: exact-hit rate + similarity-value MAE (no training).

Store = lich1m train FENs (seed-7 split, same as S1 probes). Queries = val.
- L0: normalized-FEN (+mirror twin) hit rate, retrieved-move top1/top3 agreement.
- L1: (stm, material, pawn-mask) neighbor top1-cp mean -> MAE vs true cp,
  baselines: global mean, per-bucket ship-net cpmAE from s1full logs.
- Latency: build + per-query lookup wall time.

Usage: python3 mem_probe.py [--chains ../sf-chain-distill/out/lich1m.jsonl]
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))

CAP = 2000.0  # mate-mapped cps distort means; cap like cpmAE does not (honest note)


def cap(cp):
    return max(-CAP, min(CAP, float(cp)))


def norm_key(fen):
    try:
        b = chess.Board(fen)
    except Exception:
        return None
    parts = [b.board_fen(), "w" if b.turn else "b",
             b.castling_xfen() or "-", chess.square_name(b.ep_square) if b.ep_square else "-"]
    return "|".join(parts)


def mirror_norm(fen):
    try:
        return norm_key(chess.Board(fen).mirror().fen())
    except Exception:
        return None


def l1_key(fen):
    try:
        b = chess.Board(fen)
    except Exception:
        return None
    mat = []
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        mat.append(len(b.pieces(pt, chess.WHITE)) - len(b.pieces(pt, chess.BLACK)))
    pawns = []
    for c in (chess.WHITE, chess.BLACK):
        for f in range(8):
            pawns.append(sum(1 for s in chess.SquareSet(chess.BB_FILES[f])
                             if b.piece_at(s) == chess.Piece(chess.PAWN, c)))
    return ("w" if b.turn else "b", tuple(mat), tuple(pawns))


def mirror_uci(uci):
    mv = chess.Move.from_uci(uci)
    s = chess.square_name(chess.square_mirror(mv.from_square)) + \
        chess.square_name(chess.square_mirror(mv.to_square))
    if mv.promotion:
        s += chess.piece_symbol(mv.promotion)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-neighbors", type=int, default=32)
    ap.add_argument("--l1-min-depth", type=int, default=0,
                    help="neighbor raw-depth floor (teacher-strength consistency)")
    a = ap.parse_args()

    t0 = time.time()
    recs = []  # (fen, top1move, top1cp, top3moves, rawdepth)
    for line in open(os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains):
        r = json.loads(line)
        ms = r["moves"][:3]
        if len(ms) < 2:
            continue
        recs.append((r["fen"], ms[0]["move"], ms[0]["stm_cp"], [m["move"] for m in ms], r["depth"]))
    print(f"rows: {len(recs)} ({time.time()-t0:.1f}s load)", flush=True)

    fens = sorted({f for f, _, _, _, _ in recs})
    rng = random.Random(a.seed)
    rng.shuffle(fens)
    n_val = max(1, int(len(fens) * 0.1))
    val_fens = set(fens[:n_val])
    train = [r for r in recs if r[0] not in val_fens]
    val = [r for r in recs if r[0] in val_fens]
    print(f"train {len(train)} / val {len(val)} FENs", flush=True)

    t0 = time.time()
    l0 = {}
    l1 = collections.defaultdict(list)
    for fen, mv, cp, _, d in train:
        k = norm_key(fen)
        if k and k not in l0:
            l0[k] = (mv, cap(cp))
        k1 = l1_key(fen)
        if k1:
            l1[k1].append((cap(cp), d))
    print(f"index: L0 {len(l0)} keys, L1 {len(l1)} keys ({time.time()-t0:.1f}s build)", flush=True)

    glob = sum(cap(cp) for _, _, cp, _, _ in train) / max(1, len(train))
    t0 = time.time()
    hits = mhits = top1 = top3 = nq = 0
    ae_l1, ae_glob, cov = [], [], collections.Counter()
    ae_deep, ae_deep_glob, n_deep = [], [], 0
    for fen, mv, cp, top3m, vd in val:
        true = cap(cp)
        k = norm_key(fen)
        if k and k in l0:
            hits += 1
            rmv, _ = l0[k]
            top1 += (rmv == mv)
            top3 += (rmv in top3m)
        else:
            mk = mirror_norm(fen)
            if mk and mk in l0:
                mhits += 1
                rmv, _ = l0[mk]
                top1 += (mirror_uci(rmv) == mv)
                top3 += (mirror_uci(rmv) in top3m)
        k1 = l1_key(fen)
        nb = [c for c, d in l1.get(k1, []) if d >= a.l1_min_depth]
        if nb:
            cov[len(nb)] += 1
            pred = sum(nb[:a.max_neighbors]) / min(len(nb), a.max_neighbors)
            ae_l1.append(abs(pred - true))
            if vd >= 50:
                ae_deep.append(abs(pred - true))
        ae_glob.append(abs(glob - true))
        if vd >= 50:
            ae_deep_glob.append(abs(glob - true))
            n_deep += 1
        nq += 1
    dt = time.time() - t0
    import numpy as np
    print(f"L0 exact hit: {hits}/{nq} ({hits/nq*100:.2f}%), mirror-extra {mhits} "
          f"({mhits/max(1,nq)*100:.2f}%)", flush=True)
    hd = hits + mhits
    if hd:
        print(f"  retrieved-move quality: top1={top1/hd*100:.1f}% top3={top3/hd*100:.1f}% (of hits)", flush=True)
    if ae_l1:
        print(f"L1 neighbor-cp MAE={np.mean(ae_l1):.0f} (n={len(ae_l1)}, "
              f"min-depth={a.l1_min_depth}) vs global-mean MAE={np.mean(ae_glob):.0f}", flush=True)
        if ae_deep:
            print(f"  deep-val (raw>=50, n={n_deep}): L1 MAE={np.mean(ae_deep):.0f} "
              f"(n={len(ae_deep)}) vs global {np.mean(ae_deep_glob):.0f}; "
              f"net cpmAE d50~162 d60~273", flush=True)
        print(f"  ship-net cpmAE ref: d20~129 d30~95 d40~119 d50~162 d60~273 (s1full, not same rows)", flush=True)
        big = sorted(cov.items())
        print(f"  neighbor-count dist (deepest 5): {big[-5:]}", flush=True)
    print(f"lookup: {dt/nq*1000:.3f}ms/query ({nq} queries)", flush=True)


if __name__ == "__main__":
    main()
