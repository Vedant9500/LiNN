#!/usr/bin/env python3
"""Random legal positions (isolated probe).

Walk N random plies from startpos using python-chess legal movegen
(en passant, castling, promotion, draws all handled by the library —
the net never learns these, same guarded contract as cozy-chess
HistoryBoard in src/board.rs). Skip terminal/drawn positions.
"""
import argparse
import random
import chess

def gen(n, min_ply, max_ply, seed):
    rng = random.Random(seed)
    fens, seen = [], set()
    while len(fens) < n:
        b = chess.Board()
        plies = rng.randint(min_ply, max_ply)
        for _ in range(plies):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if b.is_game_over():
            continue
        # skip already-drawn (threefold/fivefold/50-move/material) and
        # positions with no legal moves; these teach nothing as "next move"
        if (b.is_insufficient_material() or b.is_seventyfive_moves()
                or b.is_fivefold_repetition() or b.can_claim_draw()):
            continue
        if b.is_checkmate() or b.is_stalemate():
            continue
        fen = b.fen()
        if fen in seen:
            continue
        seen.add(fen)
        fens.append(fen)
    return fens

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--max-ply", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="out/positions.fen")
    a = ap.parse_args()
    fens = gen(a.n, a.min_ply, a.max_ply, a.seed)
    with open(a.out, "w") as f:
        f.write("\n".join(fens) + "\n")
    print(f"wrote {len(fens)} positions -> {a.out}")

if __name__ == "__main__":
    main()
