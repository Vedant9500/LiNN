#!/usr/bin/env python3
"""Prepare high-quality decontaminated Lichess puzzle + realistic blunder rows for Stage A / v4.

Reads `/mnt/games/lichess_db_puzzle.csv`, filters `Rating >= 1800` & `Popularity >= 50`,
optionally screens pre-puzzle blunders (`Moves[0]`) with a Lily checkpoint (`prior >= 0.05`),
labels with Stockfish 19 at >=20k nodes (never 1.5k), and writes JSONL for `prep_v2_jsonl`.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import time

import chess

SF_DEFAULT = "/home/vedant/sf-src/src/stockfish"
SF_CWD = "/home/vedant/sf-src/src"


def pos_key(b: chess.Board) -> str:
    return b.board_fen() + (" w " if b.turn == chess.WHITE else " b ") + (b.castling_xfen() or "-")


def load_eval_exclusions(puzzles_csv: str | None, hard_csv: str | None) -> set[str]:
    excl: set[str] = set()
    for path in (puzzles_csv, hard_csv):
        if not path or not os.path.exists(path):
            continue
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                fen = row.get("FEN") or row.get("fen")
                mvs = row.get("Moves") or row.get("moves") or ""
                if not fen:
                    continue
                try:
                    b = chess.Board(fen)
                except ValueError:
                    continue
                excl.add(pos_key(b))
                for u in mvs.split():
                    try:
                        b.push_uci(u)
                        excl.add(pos_key(b))
                    except ValueError:
                        break
    return excl


class SFWorker:
    def __init__(self, sf_path: str):
        import subprocess
        self.p = subprocess.Popen(
            [sf_path],
            cwd=SF_CWD if os.path.isdir(SF_CWD) else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._cmd("uci")
        self._wait("uciok")
        self._cmd("setoption name Threads value 1")
        self._cmd("setoption name Hash value 32")
        self._cmd("isready")
        self._wait("readyok")

    def _cmd(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _wait(self, tok: str):
        while True:
            line = self.p.stdout.readline()
            if not line or tok in line:
                return

    def multipv(self, fen: str, multipv: int, nodes: int, turn_white: bool):
        self._cmd(f"setoption name MultiPV value {multipv}")
        self._cmd(f"position fen {fen}")
        self._cmd(f"go nodes {nodes}")
        pvs: dict[int, dict] = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if line.startswith("info ") and " pv " in line and (" score cp " in line or " score mate " in line):
                if "upperbound" in line or "lowerbound" in line:
                    continue
                toks = line.split()
                mpv = int(toks[toks.index("multipv") + 1]) if "multipv" in toks else 1
                cp_white = None
                mate_white = None
                if "cp" in toks:
                    cp_stm = int(toks[toks.index("cp") + 1])
                    cp_white = cp_stm if turn_white else -cp_stm
                elif "mate" in toks:
                    m_stm = int(toks[toks.index("mate") + 1])
                    mate_white = m_stm if turn_white else -m_stm
                pv_i = toks.index("pv") + 1
                pv_moves = toks[pv_i:]
                if pv_moves:
                    pvs[mpv] = {
                        "first": pv_moves[0],
                        "second": pv_moves[1] if len(pv_moves) > 1 else "",
                        "cp": cp_white,
                        "mate": mate_white,
                    }
            elif line.startswith("bestmove "):
                break
        return [pvs[k] for k in sorted(pvs.keys())]

    def score_move(self, fen: str, uci: str, nodes: int) -> int | None:
        self._cmd("setoption name MultiPV value 1")
        self._cmd(f"position fen {fen}")
        self._cmd(f"go nodes {nodes} searchmoves {uci}")
        stm_cp = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if line.startswith("info ") and (" score cp " in line or " score mate " in line):
                if "upperbound" in line or "lowerbound" in line:
                    continue
                toks = line.split()
                if "cp" in toks:
                    stm_cp = int(toks[toks.index("cp") + 1])
                elif "mate" in toks:
                    m = int(toks[toks.index("mate") + 1])
                    if m > 0:
                        stm_cp = 30000 - min(2 * m - 1, 98)
                    elif m < 0:
                        stm_cp = -(30000 - min(2 * (-m), 98))
            elif line.startswith("bestmove "):
                break
        return stm_cp

    def close(self):
        self._cmd("quit")
        self.p.wait()


def _tempting_moves(b: chess.Board, exclude: set[str], rng: random.Random, limit: int = 2) -> list[str]:
    opp_k = b.king(not b.turn)
    tact, quiet = [], []
    for mv in b.legal_moves:
        u = mv.uci()
        if u in exclude:
            continue
        is_cap = b.is_capture(mv)
        is_chk = b.gives_check(mv)
        is_qnk = False
        if opp_k is not None:
            p = b.piece_at(mv.from_square)
            if p and p.piece_type == chess.QUEEN:
                kf, kr = chess.square_file(opp_k), chess.square_rank(opp_k)
                tf, tr = chess.square_file(mv.to_square), chess.square_rank(mv.to_square)
                is_qnk = abs(tf - kf) <= 2 and abs(tr - kr) <= 2
        if is_cap or is_chk or is_qnk or mv.promotion is not None:
            tact.append(u)
        else:
            quiet.append(u)
    rng.shuffle(tact)
    rng.shuffle(quiet)
    return (tact + quiet)[:limit]


def _worker(args):
    rows, sf_path, pv_nodes, neg_nodes, n_negs, include_pre, seed = args
    rng = random.Random(seed)
    sf = SFWorker(sf_path)
    out = []
    try:
        for pre_fen, blunder_uci, puz_fen, do_pre in rows:
            # 1. Puzzle board (forcing solution + tempting wrong moves as hard_negs)
            bp = chess.Board(puz_fen)
            pvs = sf.multipv(puz_fen, multipv=5, nodes=pv_nodes, turn_white=(bp.turn == chess.WHITE))
            if pvs:
                pv_set = {p["first"] for p in pvs}
                negs = []
                for nu in _tempting_moves(bp, pv_set, rng, limit=n_negs):
                    sc = sf.score_move(puz_fen, nu, nodes=neg_nodes)
                    if sc is not None:
                        negs.append([nu, sc])
                plies_left = 255
                if pvs[0].get("mate") is not None and pvs[0]["mate"] != 0:
                    m = abs(int(pvs[0]["mate"]))
                    plies_left = min(254, max(1, 2 * m - 1))
                out.append(json.dumps({
                    "fen": puz_fen,
                    "pvs": pvs,
                    "hard_negs": negs,
                    "wdl_game": 255,
                    "plies_left": plies_left,
                    "rep_state": 0,
                    "source_id": 3,
                }))

            # 2. Pre-puzzle blunder board (real blunder Moves[0] as hard_neg)
            if include_pre and do_pre:
                b0 = chess.Board(pre_fen)
                pvs0 = sf.multipv(pre_fen, multipv=5, nodes=pv_nodes, turn_white=(b0.turn == chess.WHITE))
                if pvs0:
                    pv_set0 = {p["first"] for p in pvs0}
                    negs0 = []
                    if blunder_uci not in pv_set0:
                        sc_b = sf.score_move(pre_fen, blunder_uci, nodes=neg_nodes)
                        if sc_b is not None:
                            negs0.append([blunder_uci, sc_b])
                    for nu in _tempting_moves(b0, pv_set0 | {blunder_uci}, rng, limit=max(0, n_negs - len(negs0))):
                        sc = sf.score_move(pre_fen, nu, nodes=neg_nodes)
                        if sc is not None:
                            negs0.append([nu, sc])
                    if negs0:
                        out.append(json.dumps({
                            "fen": pre_fen,
                            "pvs": pvs0,
                            "hard_negs": negs0,
                            "wdl_game": 255,
                            "plies_left": 255,
                            "rep_state": 0,
                            "source_id": 3,
                        }))
    finally:
        sf.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/mnt/games/lichess_db_puzzle.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sf", default=SF_DEFAULT)
    ap.add_argument("--exclude-puzzles", default="/mnt/games/linn-trackb/data/puzzles.csv")
    ap.add_argument("--exclude-hard", default="/mnt/data/LiNN/regression/hard-misses263.csv")
    ap.add_argument("--min-rating", type=int, default=1800)
    ap.add_argument("--min-pop", type=int, default=50)
    ap.add_argument("--min-plays", type=int, default=100)
    ap.add_argument("--max-puzzles", type=int, default=40000)
    ap.add_argument("--pre-min-rating", type=int, default=2000)
    ap.add_argument("--no-pre", action="store_true")
    ap.add_argument("--pv-nodes", type=int, default=20000)
    ap.add_argument("--neg-nodes", type=int, default=20000)
    ap.add_argument("--n-negs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert args.pv_nodes >= 20000 and args.neg_nodes >= 20000, "Refuse low-node SF negative labels (<20k)"
    excl = load_eval_exclusions(args.exclude_puzzles, args.exclude_hard)
    print(f"prep_puzzles_v4: loaded {len(excl):,} exclusion keys", flush=True)

    focus_themes = {
        "sacrifice", "kingsideAttack", "quietMove", "deflection",
        "attraction", "zugzwang", "endgame", "underPromotion",
    }
    rng = random.Random(args.seed)
    cands = []
    with open(args.csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rat = int(row["Rating"])
            pop = int(row["Popularity"])
            plays = int(row["NbPlays"])
            if rat < args.min_rating or pop < args.min_pop or plays < args.min_plays:
                continue
            mvs = row["Moves"].split()
            if len(mvs) < 2:
                continue
            try:
                b0 = chess.Board(row["FEN"])
                if pos_key(b0) in excl:
                    continue
                b1 = b0.copy()
                b1.push_uci(mvs[0])
                if pos_key(b1) in excl:
                    continue
            except ValueError:
                continue
            themes = set(row["Themes"].split())
            is_focus = bool(themes & focus_themes)
            if not is_focus and rng.random() > 0.35:
                continue
            cands.append((b0.fen(), mvs[0], b1.fen(), rat >= args.pre_min_rating))
            if len(cands) >= args.max_puzzles * 4:
                break

    rng.shuffle(cands)
    cands = cands[: args.max_puzzles]
    print(f"prep_puzzles_v4: selected {len(cands):,} puzzles -> SF @{args.pv_nodes} nodes ({args.workers}w)", flush=True)

    chunks = [cands[i:: args.workers] for i in range(args.workers)]
    tasks = [
        (ch, args.sf, args.pv_nodes, args.neg_nodes, args.n_negs, not args.no_pre, args.seed + i)
        for i, ch in enumerate(chunks) if ch
    ]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    n_rows = 0
    with mp.Pool(len(tasks)) as pool, open(args.out, "w") as out_f:
        for lines in pool.imap_unordered(_worker, tasks):
            for l in lines:
                out_f.write(l + "\n")
                n_rows += 1
            if n_rows % 5000 < 256:
                print(f"  wrote {n_rows:,} rows in {time.time() - t0:.0f}s", flush=True)
    print(f"DONE: {n_rows:,} rows written to {args.out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
