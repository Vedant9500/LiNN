#!/usr/bin/env python3
"""Prepare sequential (game-ordered) pilot data from lc0-rescorer .plain files.

The rescorer serializes Lc0's best_idx/best_q into Stockfish plain format
(it does NOT run Stockfish inference): per position `move` = Lc0 MCTS best
move (king-takes-rook castling encoding, unsuffixed = knight promotion),
`score` = cp-transform of Lc0 best_q, `result` = stm game outcome.

Games are back-to-back blocks (ply resets). Played moves are derived by
FEN-diffing consecutive rows (legal-move search on a carried board).

Per-row validation (rows failing any check are dropped and counted):
- best move castling-normalized via pawn_board.normalize_castle_uci, then
  checked against the canonical legal slots (legal_move_indices, STM frame)
- missing best move or unparseable score -> drop row
- unsuffixed pawn promotion -> knight (Lc0 encoder convention)

Game identity is a content hash (first fen + row count + last fen), stable
across input ordering; the same hash drives the train/heldout split and is
stored per row (`gid`) for game-level bootstrap. Split disjointness by gid
is asserted in main.

Output (per split): boards_u8 (N,64), aux_u8 (N,2), flip_u8 (N,),
best_idx i32 (N,), best_promo u8 (N,), score_wp f32 (N,), outcome_wp f32 (N,),
ply u8 (N,), hist i16 (N,12,3), gid i64 (N,). History slot 0 = 1 ply ago.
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
from pawn_board import (  # noqa: E402
    encode_fen, legal_move_indices, normalize_castle_uci, pos_key3, sq_uci_to_idx,
)

K_HIST = 12
PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
_EXCL = None


def _init_worker(excl):
    global _EXCL
    _EXCL = excl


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
    """Yield games: list of dicts {fen, best, score, ply, result}.
    Unparseable score -> None (row dropped downstream, never a silent draw)."""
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
                    score = None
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
                cur.append({"fen": fen, "best": best, "score": score,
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


def game_content_gid(rows) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(rows[0]["fen"].encode())
    h.update(str(len(rows)).encode())
    h.update(rows[-1]["fen"].encode())
    return int.from_bytes(h.digest(), "little", signed=True)


def process_game(args):
    gid, rows, excl_arg = args
    excl = _EXCL if _EXCL is not None else excl_arg
    try:
        board = chess.Board(rows[0]["fen"])
    except Exception:
        return None
    played = []
    for i in range(len(rows) - 1):
        mv = connecting_move(board, rows[i + 1]["fen"])
        if mv is None:
            return None  # broken chain: drop whole game
        played.append(mv)
        board.push(mv)

    boards, auxs, flips, best_idx, best_promo = [], [], [], [], []
    score_wp, outcome_wp, plys, hists = [], [], [], []
    board = chess.Board(rows[0]["fen"])
    for i, r in enumerate(rows):
        if i > 0:
            board.push(played[i - 1])
        if pos_key3(r["fen"]) in excl:
            continue
        castling = r["fen"].split()[2]
        if not set(castling) <= set("KQkq-"):
            return None  # Chess960 game: drop
        bm_raw = r["best"]
        if not bm_raw or len(bm_raw) < 4 or r["score"] is None:
            continue  # invalid/missing label: drop row (never slot 0 / draw)
        pieces, castle, ep, flip = encode_fen(r["fen"])
        bm = normalize_castle_uci(bm_raw, pieces, flip)
        f = sq_uci_to_idx(bm[:2], flip)
        t = sq_uci_to_idx(bm[2:4], flip)
        idx = f * 64 + t
        legal_set = {li for li, _ in legal_move_indices(board, flip)}
        if idx not in legal_set:
            continue  # illegal target (e.g. unnormalized castling): drop row
        # promotion code: suffix if present; unsuffixed pawn-to-last-rank = knight
        promo = {"n": 1, "b": 2, "r": 3, "q": 4}.get(bm[4] if len(bm) > 4 else "", 0)
        if promo == 0:
            frm = chess.parse_square(bm[:2])
            to = chess.parse_square(bm[2:4])
            if (board.piece_type_at(frm) == chess.PAWN
                    and chess.square_rank(to) in (0, 7)):
                promo = 1  # Lc0 unsuffixed promotion slot = knight
        boards.append(pieces)
        auxs.append((castle, ep))
        flips.append(1 if flip else 0)
        best_idx.append(idx)
        best_promo.append(promo)
        cp = max(-1500.0, min(1500.0, float(r["score"])))
        score_wp.append(1.0 / (1.0 + np.exp(-0.00368208 * cp)))
        outcome_wp.append((int(r["result"]) + 1) / 2.0)
        plys.append(min(255, int(r["ply"])))
        hist = np.full((K_HIST, 3), 0, dtype=np.int16)
        hist[:, 0] = 64
        hist[:, 1] = 64
        for slot in range(K_HIST):
            j = i - 1 - slot
            if j < 0:
                break
            mv = played[j]
            mf, mt = mv.from_square, mv.to_square
            if flip:
                mf ^= 56
                mt ^= 56
            hist[slot] = (mf, mt, PROMO_CODE[mv.promotion])
        hists.append(hist)
    if not boards:
        return None
    return (gid, np.array(boards, np.uint8), np.array(auxs, np.uint8),
            np.array(flips, np.uint8), np.array(best_idx, np.int32),
            np.array(best_promo, np.uint8), np.array(score_wp, np.float32),
            np.array(outcome_wp, np.float32), np.array(plys, np.uint8),
            np.array(hists, np.int16))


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
    os.makedirs(args.out, exist_ok=True)
    splits = {"train": [], "heldout": []}
    splits_gidcols = {"train": [], "heldout": []}
    split_gids = {"train": set(), "heldout": set()}
    n_games_total = 0
    with Pool(args.workers, initializer=_init_worker, initargs=(excl,)) as pool:
        for pf in args.plain_files:
            games = parse_plain(pf)
            if args.max_games:
                games = games[:max(0, args.max_games - n_games_total)]
            n_games_total += len(games)
            print(f"{pf}: {len(games):,} games", flush=True)
            jobs = [(game_content_gid(g), g, None) for g in games if g]
            dropped = 0
            for res in pool.imap(process_game, jobs, chunksize=64):
                if res is None:
                    dropped += 1
                    continue
                gid = int(res[0])
                name = "heldout" if (gid % 50 == 0) else "train"
                splits[name].append(res[1:])
                splits_gidcols[name].append(np.full(len(res[1]), gid, dtype=np.int64))
                split_gids[name].add(gid)
            print(f"  dropped {dropped:,}/{len(jobs):,} games", flush=True)
            del games, jobs
    inter = split_gids["train"] & split_gids["heldout"]
    assert not inter, f"game-id leakage across splits: {len(inter)} gids"
    keys = ["boards", "aux", "flip", "best_idx", "best_promo",
            "score_wp", "outcome_wp", "ply", "hist"]
    for name, parts in splits.items():
        if not parts:
            continue
        cols = list(zip(*parts))
        arrays = {k: np.concatenate(cols[i]) for i, k in enumerate(keys)}
        arrays["gid"] = np.concatenate(splits_gidcols[name])
        np.savez(os.path.join(args.out, f"{name}.npz"), **arrays)
        print(f"{name}: {len(arrays['boards']):,} rows, {len(split_gids[name]):,} games -> {name}.npz", flush=True)
    print(f"done. games processed: {n_games_total:,}")


if __name__ == "__main__":
    main()
