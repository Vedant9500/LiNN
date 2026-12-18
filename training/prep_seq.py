#!/usr/bin/env python3
"""Prepare sequential (game-ordered) pilot data from lc0-rescorer .plain files.

Each plain block: fen / move (rescorer NNUE best move) / score (cp, stm) /
ply / result (stm outcome -1/0/1) / e. Games are back-to-back (ply resets).

Output (per split): boards_u8 (N,64) STM-canonical piece codes, aux_u8 (N,2)
[castle, ep], best_idx int32 (N,) STM-frame from*64+to, best_promo uint8 (N,),
score_wp float32 (N,), outcome_wp float32 (N,), ply uint8 (N,),
hist int16 (N,12,3) [from,to,promo] STM-frame, slot0 = 1 ply ago, pad=64.

Played moves are derived by diffing consecutive FENs within a game (legal-move
search). Positions whose pos_key3 appears in the DM puzzle solutions are
excluded. Games are split train/heldout by hash(game_id) % 50 == 0.
"""
import argparse
import csv
import hashlib
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawn_board import encode_fen, pos_key3, sq_uci_to_idx  # noqa: E402

K_HIST = 12
PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def puzzle_keys(path):
    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            b = chess.Board(row["FEN"])
            keys.add(pos_key3(b.fen()))
            for mv in row["Moves"].split():
                b.push_uci(mv)
                keys.add(pos_key3(b.fen()))
    return keys


def parse_plain(path):
    """Yield games: list of dicts {fen, best, score, ply, result}."""
    games, cur = [], []
    fen = best = None
    score = ply = result = None
    last_ply = None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("fen "):
                fen = line[4:]
            elif line.startswith("move "):
                best = line[5:]
            elif line.startswith("score "):
                try:
                    score = float(line[6:].split()[0])
                except Exception:
                    score = 0.0
            elif line.startswith("ply "):
                ply = int(line[4:])
            elif line.startswith("result "):
                result = int(line[7:])
            elif line == "e":
                if fen is None or ply is None:
                    continue
                if last_ply is not None and ply <= last_ply and cur:
                    games.append(cur)
                    cur = []
                cur.append({"fen": fen, "best": best, "score": score or 0.0,
                            "ply": ply, "result": result if result is not None else 0})
                last_ply = ply
                fen = best = score = ply = result = None
    if cur:
        games.append(cur)
    return games


def connecting_move(b: chess.Board, target_fen: str):
    """Legal move from b whose resulting placement+stm+castling == target."""
    tf = target_fen.split()
    want = (tf[0], tf[1], tf[2])
    for mv in b.legal_moves:
        b.push(mv)
        got = (b.board_fen(), "w" if b.turn == chess.WHITE else "b", b.castling_xfen())
        b.pop()
        if got == want:
            return mv
    return None


def process_game(args):
    gid, rows, excl = args
    boards, auxs, best_idx, best_promo, score_wp, outcome_wp, plys, hists = [], [], [], [], [], [], [], []
    # absolute played moves between consecutive rows
    played = []  # played[i] = move leading from rows[i] to rows[i+1]
    try:
        b0 = chess.Board(rows[0]["fen"])
    except Exception:
        return None
    for i in range(len(rows) - 1):
        b = chess.Board(rows[i]["fen"])
        mv = connecting_move(b, rows[i + 1]["fen"])
        if mv is None:
            return None  # broken chain: drop whole game
        played.append(mv)
    for i, r in enumerate(rows):
        if pos_key3(r["fen"]) in excl:
            continue
        castling = r["fen"].split()[2]
        if not set(castling) <= set("KQkq-"):
            return None  # Chess960 game: drop
        pieces, castle, ep, flip = encode_fen(r["fen"])
        boards.append(pieces)
        auxs.append((castle, ep))
        # best move (rescorer NNUE best, absolute UCI) -> STM frame idx
        bm = r["best"]
        if bm and len(bm) >= 4:
            f = sq_uci_to_idx(bm[:2], flip)
            t = sq_uci_to_idx(bm[2:4], flip)
            best_idx.append(f * 64 + t)
            promo = bm[4] if len(bm) > 4 else ""
            best_promo.append({"n": 1, "b": 2, "r": 3, "q": 4}.get(promo, 0))
        else:
            best_idx.append(0)
            best_promo.append(0)
        cp = max(-1500.0, min(1500.0, float(r["score"])))
        score_wp.append(1.0 / (1.0 + np.exp(-0.00368208 * cp)))
        outcome_wp.append((int(r["result"]) + 1) / 2.0)
        plys.append(min(255, int(r["ply"])))
        # history: previous played moves, most recent first, STM frame of row i
        hist = np.full((K_HIST, 3), 0, dtype=np.int16)
        hist[:, 0] = 64
        hist[:, 1] = 64
        for slot in range(K_HIST):
            j = i - 1 - slot
            if j < 0:
                break
            mv = played[j]
            f, t = mv.from_square, mv.to_square
            if flip:
                f ^= 56
                t ^= 56
            hist[slot] = (f, t, PROMO_CODE[mv.promotion])
        hists.append(hist)
    if not boards:
        return None
    return (gid, np.array(boards, np.uint8), np.array(auxs, np.uint8),
            np.array(best_idx, np.int32), np.array(best_promo, np.uint8),
            np.array(score_wp, np.float32), np.array(outcome_wp, np.float32),
            np.array(plys, np.uint8), np.array(hists, np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plain_files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--puzzles", default="/mnt/games/linn-trackb/data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-games", type=int, default=0)
    args = ap.parse_args()

    excl = puzzle_keys(args.puzzles)
    print(f"puzzle exclusion keys: {len(excl):,}", flush=True)
    games = []
    for pf in args.plain_files:
        gs = parse_plain(pf)
        print(f"{pf}: {len(gs):,} games, {sum(len(g) for g in gs):,} positions", flush=True)
        games.extend(gs)
    if args.max_games:
        games = games[:args.max_games]
    print(f"total games: {len(games):,}", flush=True)

    jobs = [(i, g, excl) for i, g in enumerate(games)]
    splits = {"train": [], "heldout": []}
    n_drop = 0
    with Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap(process_game, jobs, chunksize=64)):
            if res is None:
                n_drop += 1
                continue
            gid = res[0]
            h = int.from_bytes(hashlib.blake2b(str(gid).encode(), digest_size=4).digest(), "little")
            splits["heldout" if h % 50 == 0 else "train"].append(res[1:])
            if k % 20000 == 0:
                print(f"  processed {k}/{len(jobs)} games (dropped {n_drop})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    for name, parts in splits.items():
        if not parts:
            continue
        cols = list(zip(*parts))
        np.savez(os.path.join(args.out, f"{name}.npz"),
                 boards=cols[0][0] if False else np.concatenate(cols[0]),
                 aux=np.concatenate(cols[1]), best_idx=np.concatenate(cols[2]),
                 best_promo=np.concatenate(cols[3]), score_wp=np.concatenate(cols[4]),
                 outcome_wp=np.concatenate(cols[5]), ply=np.concatenate(cols[6]),
                 hist=np.concatenate(cols[7]))
        print(f"{name}: {sum(len(c) for c in cols[0]):,} rows -> {name}.npz", flush=True)
    print(f"done. dropped games: {n_drop:,}/{len(jobs):,}")


if __name__ == "__main__":
    main()
