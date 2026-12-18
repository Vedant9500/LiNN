#!/usr/bin/env python3
"""History-aware Stockfish MultiPV + blunder hard-negative labeler for match_fast JSONL games.

Reads engine game logs (moves, res, model_white), tracks exact repetition state and
plies_left, queries Stockfish with full move history (`position startpos moves ...`),
scores MultiPV-5 + played/sampled non-PV moves, and emits JSONL ready for `prep_v2_jsonl`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import chess

SF_DEFAULT = "/home/vedant/sf-src/src/stockfish"


class SFWorker:
    def __init__(self, sf_path: str, hash_mb: int = 32):
        engine = Path(shutil.which(sf_path) or sf_path).resolve()
        self.p = subprocess.Popen(
            [str(engine)],
            cwd=engine.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._cmd("uci")
        self._wait("uciok")
        self._cmd("setoption name Threads value 1")
        self._cmd(f"setoption name Hash value {hash_mb}")
        self._cmd("isready")
        self._wait("readyok")

    def _cmd(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _wait(self, tok: str):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"Stockfish exited waiting for {tok}")
            if tok in line:
                return

    def multipv(self, moves_uci: list[str], multipv: int, nodes: int, turn_white: bool,
                *, only_move=None, complete=False):
        self._cmd(f"setoption name MultiPV value {multipv}")
        pos = "position startpos" + (" moves " + " ".join(moves_uci) if moves_uci else "")
        self._cmd(pos)
        self._cmd(f"go nodes {nodes}" + (f" searchmoves {only_move}" if only_move else ""))
        pvs: dict[int, dict] = {}
        depths = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited during MultiPV search")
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
                    m_white = m_stm if turn_white else -m_stm
                    mate_white = m_white
                pv_i = toks.index("pv") + 1
                pv_moves = toks[pv_i:]
                if pv_moves:
                    entry = {
                        "first": pv_moves[0],
                        "second": pv_moves[1] if len(pv_moves) > 1 else "",
                        "cp": cp_white,
                        "mate": mate_white,
                    }
                    if complete:
                        depth = int(toks[toks.index("depth") + 1])
                        entry["depth"] = depth
                        depths.setdefault(depth, {})[mpv] = entry
                    else:
                        pvs[mpv] = entry
            elif line.startswith("bestmove "):
                break
        if complete:
            # A stopped iteration can report PV 1 at depth D and PV 2 at D-1.
            # Don't join these into a ranking, even if all scores are exact.
            for depth in sorted(depths, reverse=True):
                group = depths[depth]
                if len(group) == multipv and len({v["first"] for v in group.values()}) == multipv:
                    return [group[k] for k in sorted(group)]
            return []
        return [pvs[k] for k in sorted(pvs.keys())]

    def score_move(self, moves_uci: list[str], uci: str, nodes: int, turn_white: bool) -> int | None:
        self._cmd("setoption name MultiPV value 1")
        pos = "position startpos" + (" moves " + " ".join(moves_uci) if moves_uci else "")
        self._cmd(pos)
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


def _res_to_wdl_white(res: str) -> int:
    if res == "1-0":
        return 2
    if res == "0-1":
        return 0
    if res == "1/2-1/2":
        return 1
    return 255


def _process_chunk(args):
    games, sf_path, pv_nodes, neg_nodes, sample_step, n_negs, seed = args
    rng = random.Random(seed)
    sf = SFWorker(sf_path)
    out_lines = []
    try:
        for g in games:
            moves = g["moves"]
            res = g.get("res", "")
            wdl_w = _res_to_wdl_white(res)
            if wdl_w == 255 or len(moves) < 12:
                continue
            b = chess.Board()
            rep_counts = defaultdict(int)
            rep_counts[b._transposition_key()] += 1
            total_plies = len(moves)

            # First pass: walk game to collect legal positions & detect blunders via fast 1-PV sweep
            states = []
            for ply, uci in enumerate(moves):
                key = b._transposition_key()
                cnt = rep_counts[key]
                rep_state = min(2, max(0, cnt - 1))
                wdl_stm = wdl_w if b.turn == chess.WHITE else (2 - wdl_w)
                plies_left = min(254, total_plies - ply)
                states.append((b.fen(), b.turn == chess.WHITE, moves[:ply], uci, wdl_stm, plies_left, rep_state, list(b.legal_moves)))
                b.push_uci(uci)
                rep_counts[b._transposition_key()] += 1

            # Sample every `sample_step` plies from ply >= 8 (plus check played move quality!)
            for ply in range(8, len(states), sample_step):
                fen, turn_w, hist, played_uci, wdl_stm, plies_left, rep_state, legals = states[ply]
                pvs = sf.multipv(hist, multipv=5, nodes=pv_nodes, turn_white=turn_w)
                if not pvs:
                    continue
                pv_ucis = {p["first"] for p in pvs}
                hard_negs = []
                # Always score played move if outside MultiPV-5 (catches exact game blunders!)
                cand_negs = []
                if played_uci not in pv_ucis:
                    cand_negs.append(played_uci)
                other = [m.uci() for m in legals if m.uci() not in pv_ucis and m.uci() != played_uci]
                rng.shuffle(other)
                cand_negs.extend(other[: max(0, n_negs - len(cand_negs))])
                for nuci in cand_negs:
                    sc = sf.score_move(hist, nuci, nodes=neg_nodes, turn_white=turn_w)
                    if sc is not None:
                        hard_negs.append([nuci, sc])

                source_id = 3 if (played_uci not in pv_ucis) else 2
                out_lines.append(json.dumps({
                    "fen": fen,
                    "pvs": pvs,
                    "hard_negs": hard_negs,
                    "wdl_game": wdl_stm,
                    "plies_left": plies_left,
                    "rep_state": rep_state,
                    "source_id": source_id,
                }))
    finally:
        sf.close()
    return out_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sf", default=SF_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pv-nodes", type=int, default=5000)
    ap.add_argument("--neg-nodes", type=int, default=1500)
    ap.add_argument("--sample-step", type=int, default=3)
    ap.add_argument("--n-negs", type=int, default=3)
    ap.add_argument("--max-games", type=int, default=0)
    args = ap.parse_args()

    games = []
    for p in args.inputs:
        with open(p) as f:
            for l in f:
                if l.strip():
                    games.append(json.loads(l))
    if args.max_games > 0:
        games = games[: args.max_games]
    print(f"gen_blunder_selfplay: games={len(games)} workers={args.workers}")

    chunks = [games[i:: args.workers] for i in range(args.workers)]
    tasks = [
        (ch, args.sf, args.pv_nodes, args.neg_nodes, args.sample_step, args.n_negs, 100 + i)
        for i, ch in enumerate(chunks) if ch
    ]
    t0 = time.time()
    n_rows = 0
    with mp.Pool(len(tasks)) as pool, open(args.out, "w") as out_f:
        for res_lines in pool.imap_unordered(_process_chunk, tasks):
            for line in res_lines:
                out_f.write(line + "\n")
                n_rows += 1
    print(f"DONE: wrote {n_rows} positions from {len(games)} games in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
