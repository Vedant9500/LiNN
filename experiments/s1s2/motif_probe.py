#!/usr/bin/env python3
"""Motif probe: does pattern-level matching transfer move logic? (no training)

Thesis: positions sharing STRATEGIC motifs share what KIND of move works,
even when FENs never repeat. Key = motif bitmask. Values: eval stats +
move-class distribution over {pawn,N,B,R,Q,K}x{capture,quiet}.

Tests (seed-7 FEN split, same corpus):
1. Move-class prediction: motif-conditioned distribution vs global base rate
   (log-loss + top-1-class accuracy). A real gap = retrievable logic.
2. Eval MAE with motif key vs L1 material key (131) vs net (~130 pooled).
3. Coverage: fraction of val masks seen in train (sparsity check).

Usage: python3 motif_probe.py [--chains ../sf-chain-distill/out/lich1m.jsonl]
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = 2000.0

ROLES = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
         chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}
PIECE = "PNBRQK"


def cap(cp):
    return max(-CAP, min(CAP, float(cp)))


def motifs(fen):
    """16 binary motifs. Cheap, deterministic, no search."""
    try:
        b = chess.Board(fen)
    except Exception:
        return None
    stm, opp = b.turn, not b.turn
    caps = checks = 0
    for mv in b.legal_moves:
        if b.is_capture(mv):
            caps += 1
        if b.gives_check(mv):
            checks += 1
    hang = 0
    for sq in chess.SquareSet(b.occupied_co[stm]):
        pc = b.piece_at(sq)
        if pc and pc.piece_type not in (chess.KING, chess.PAWN):
            if b.is_attacked_by(opp, sq) and not b.is_attacked_by(stm, sq):
                hang += 1
    openf = sum(1 for f in range(8)
                if not (chess.SquareSet(chess.BB_FILES[f]) & b.pawns))
    semiw = sum(1 for f in range(8)
                if not (chess.SquareSet(chess.BB_FILES[f]) & b.pieces(chess.PAWN, stm)))
    passed = 0
    for sq, col, dr in ((s, chess.WHITE, 1) for s in b.pieces(chess.PAWN, chess.WHITE)):
        r, f = divmod(sq, 8)
        ok = all(b.piece_at(rr * 8 + ff) != chess.Piece(chess.PAWN, chess.BLACK)
                 for rr in range(r + 1, 8) for ff in (f - 1, f, f + 1) if 0 <= ff < 8)
        passed += ok and (stm == col)
    for sq in b.pieces(chess.PAWN, chess.BLACK):
        r, f = divmod(sq, 8)
        ok = all(b.piece_at(rr * 8 + ff) != chess.Piece(chess.PAWN, chess.WHITE)
                 for rr in range(r - 1, -1, -1) for ff in (f - 1, f, f + 1) if 0 <= ff < 8)
        passed += ok and (stm == chess.BLACK)
    bpair_stm = len(b.pieces(chess.BISHOP, stm)) == 2
    bpair_opp = len(b.pieces(chess.BISHOP, opp)) == 2
    ksq = b.king(stm)
    shield = 0
    if ksq:
        kr, kf = divmod(ksq, 8)
        dr = 1 if stm == chess.WHITE else -1
        for df in (-1, 0, 1):
            if 0 <= kf + df < 8 and 0 <= kr + dr < 8:
                if b.piece_at((kr + dr) * 8 + (kf + df)) == chess.Piece(chess.PAWN, stm):
                    shield += 1
    queens = len(b.pieces(chess.QUEEN, chess.WHITE)) + len(b.pieces(chess.QUEEN, chess.BLACK))
    total = len(b.piece_map())
    return (stm == chess.WHITE,
            caps >= 3, caps >= 8, checks >= 1, checks >= 3,
            hang >= 1, hang >= 2,
            openf >= 1, openf >= 2, semiw >= 3,
            passed >= 1,
            bpair_stm, bpair_opp,
            shield <= 1,
            queens == 0, total <= 10)


def move_class(fen, uci):
    try:
        b = chess.Board(fen)
        mv = chess.Move.from_uci(uci)
        pc = b.piece_at(mv.from_square)
        role = ROLES.get(pc.piece_type, 0) if pc else 0
        return role * 2 + (1 if b.is_capture(mv) else 0)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    t0 = time.time()
    recs = []
    for line in open(os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains):
        r = json.loads(line)
        ms = r["moves"][:3]
        if len(ms) < 2:
            continue
        recs.append((r["fen"], ms[0]["move"], ms[0]["stm_cp"]))
    print(f"rows: {len(recs)} ({time.time()-t0:.1f}s load)", flush=True)

    t0 = time.time()
    rows = []  # (fen, mask, class, cp)
    for fen, uci, cp in recs:
        m = motifs(fen)
        cl = move_class(fen, uci)
        if m is not None and cl is not None:
            rows.append((fen, m, cl, cap(cp)))
    print(f"featurized: {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    fens = sorted({f for f, _, _, _ in rows})
    rng = random.Random(a.seed)
    rng.shuffle(fens)
    val_fens = set(fens[:max(1, int(len(fens) * 0.1))])
    train = [r[1:] for r in rows if r[0] not in val_fens]
    val = [r[1:] for r in rows if r[0] in val_fens]
    print(f"train {len(train)} / val {len(val)}", flush=True)

    t0 = time.time()
    store = collections.defaultdict(lambda: [collections.Counter(), []])
    glob_c = collections.Counter()
    glob_cp = []
    for m, cl, cp in train:
        store[m][0][cl] += 1
        store[m][1].append(cp)
        glob_c[cl] += 1
        glob_cp.append(cp)
    n_masks = len(store)
    gtot = sum(glob_c.values())
    gdist = [glob_c[c] / gtot for c in range(12)]
    gcp = sum(glob_cp) / len(glob_cp)
    print(f"masks: {n_masks} ({time.time()-t0:.1f}s build)", flush=True)
    print("global class dist: " + " ".join(
        f"{PIECE[c//2]}{'x' if c % 2 else 'q'}={gdist[c]*100:.1f}%" for c in range(12)), flush=True)

    t0 = time.time()
    nll_m = nll_g = acc_m = acc_g = mae_m = mae_g = cov = n = hits = 0
    multi = {a: 0.0 for a in (1, 5, 20)}
    for m, cl, cp in val:
        n += 1
        nll_g += -math.log(max(1e-9, gdist[cl]))
        acc_g += (max(range(12), key=lambda c: gdist[c]) == cl)
        mae_g += abs(gcp - cp)
        if m in store:
            cov += 1
            cnt, cps = store[m]
            tot = sum(cnt.values())
            dist = [cnt[c] / tot for c in range(12)]
            nll_m += -math.log(max(1e-9, dist[cl]))
            pred = max(range(12), key=lambda c: dist[c])
            acc_m += (pred == cl)
            hits += (pred == cl)
            mae_m += abs(sum(cps) / len(cps) - cp)
            for a_ in multi:
                sm = [(cnt[c] + a_ * gdist[c]) / (tot + a_) for c in range(12)]
                multi[a_] += -math.log(max(1e-9, sm[cl]))
    dt = time.time() - t0
    print(f"coverage: {cov}/{n} ({cov/n*100:.1f}% val masks seen in train)", flush=True)
    print(f"move-class log-loss: motif={nll_m/max(1,cov):.3f} global={nll_g/n:.3f}", flush=True)
    print("  smoothed: " + " ".join(f"a={a_} {v/max(1,cov):.3f}" for a_, v in sorted(multi.items())), flush=True)
    print(f"move-class top1: motif={acc_m/max(1,cov)*100:.1f}% (of covered) global={acc_g/n*100:.1f}%", flush=True)
    print(f"eval MAE: motif={mae_m/max(1,cov):.0f} (covered) global={mae_g/n:.0f}", flush=True)
    print(f"lookup: {dt/n*1000:.3f}ms/query", flush=True)


if __name__ == "__main__":
    main()
