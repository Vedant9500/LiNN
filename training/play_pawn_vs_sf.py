#!/usr/bin/env python3
"""Play a Track B checkpoint (searchless) vs Stockfish at fixed UCI_Elo levels.

Port of upstream pawn `play.py` protocol (docs/09 §9.4): paired colors from
startpos, temperature-sampled opening plies for variety, greedy play after,
SF at UCI_LimitStrength with 50 ms/move, draws claimed (threefold/50-move),
optional --avoid-repetition (skip repeating moves while value head > 0.6).
Reports per-level score, performance Elo, MLE Elo on the SF scale, draw
terminations, and dumps final positions for the repetition audit.

Usage:
  python3 play_pawn_vs_sf.py nets/trackb1.pt --levels 1600 1900 2200 2500 \
      --games 100 --stockfish /path/to/stockfish \
      --out /mnt/games/linn-trackb/matches-trackb1.jsonl
"""
import argparse
import json
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np
import torch

from eval_pawn import Engine
from model_pawn import load_checkpoint

_ENGINES = []
_ENG_LOCK = threading.Lock()


def play_level(engine, sf_path, level, games, movetime, open_plies, temp,
               seed, avoid_repetition):
    rng = np.random.default_rng(seed)
    tls = threading.local()

    def sf_move(board):
        if not hasattr(tls, "eng"):
            tls.eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            tls.eng.configure({"UCI_LimitStrength": True, "UCI_Elo": level,
                               "Threads": 1, "Hash": 16})
            with _ENG_LOCK:
                _ENGINES.append(tls.eng)
        return tls.eng.play(board, chess.engine.Limit(time=movetime)).move

    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    moves_hist = [[] for _ in range(games)]
    with ThreadPoolExecutor(8) as pool:
        while True:
            live = [i for i, b in enumerate(boards)
                    if not b.is_game_over(claim_draw=True) and b.ply() < 400]
            if not live:
                break
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if i not in set(mine)]
            opening = [i for i in mine if boards[i].ply() < open_plies]
            rest = [i for i in mine if boards[i].ply() >= open_plies]
            for group, t in ((opening, temp), (rest, 0.0)):
                if not group:
                    continue
                picks = engine.best_moves([boards[i] for i in group], t, rng,
                                          avoid_repetition)
                for i, mv in zip(group, picks):
                    boards[i].push(mv)
                    moves_hist[i].append(mv.uci())
            for i, mv in zip(theirs, pool.map(lambda i: sf_move(boards[i]), theirs)):
                boards[i].push(mv)
                moves_hist[i].append(mv.uci())
    # Thread-local engines are quit centrally in main().
    w = d = l = 0
    draws = Counter()
    records = []
    for b, white, hist in zip(boards, model_white, moves_hist):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            term = out.termination.name.lower() if out else "move_cap"
            draws[term] += 1
            res = "1/2-1/2"
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
            term = out.termination.name.lower()
            res = "1-0" if white else "0-1"
        else:
            l += 1
            term = out.termination.name.lower()
            res = "0-1" if white else "1-0"
        records.append({"level": level, "model_white": bool(white), "res": res,
                        "termination": term, "final_fen": b.fen(),
                        "plies": len(hist), "moves": hist})
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws, records


def mle_elo(results):
    best, best_ll = None, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--stockfish", default="/tmp/opencode/sf19/stockfish/stockfish-linux-x86-64-universal")
    ap.add_argument("--levels", type=int, nargs="+", default=[1600, 1900, 2200, 2500])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert os.access(args.stockfish, os.X_OK), f"stockfish not executable: {args.stockfish}"

    model = load_checkpoint(args.checkpoint, device=args.device)
    model.strip_aux_heads()
    engine = Engine(model, device=args.device, batch=512)
    results = []
    all_records = []
    for k, level in enumerate(args.levels):
        w, d, l, s, draws, records = play_level(
            engine, args.stockfish, level, args.games, args.movetime,
            args.open_plies, args.temp, k, args.avoid_repetition)
        perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
        results.append((level, s, args.games))
        all_records.extend(records)
        if args.out:
            with open(args.out, "a") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
    print(f"estimated Elo (Stockfish UCI_Elo scale): {mle_elo(results)}", flush=True)
    for eng in _ENGINES:
        try:
            eng.quit()
        except Exception:
            pass


if __name__ == "__main__":
    main()
