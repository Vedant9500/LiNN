#!/usr/bin/env python3
"""Repetition audit (docs/09 §9.4): full-strength SF depth-16 evals of
threefold-draw final positions from a play_pawn_vs_sf match dump.
Reports per level how many repetition draws were actually lost for the model.

Usage: python3 audit_repetitions.py MATCHES.jsonl --stockfish PATH [--depth 16]
"""
import argparse
import json

import chess
import chess.engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--stockfish", default="/tmp/opencode/sf19/stockfish/stockfish-linux-x86-64-universal")
    ap.add_argument("--depth", type=int, default=16)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.matches)]
    rep = [r for r in recs if r["termination"] == "threefold_repetition"]
    print(f"threefold draws: {len(rep)} of {len(recs)} games")
    eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    eng.configure({"Threads": 4, "Hash": 64})

    def model_eval_cp(r):
        b = chess.Board(r["final_fen"])
        info = eng.analyze(b, chess.engine.Limit(depth=args.depth)) \
            if hasattr(eng, "analyze") else eng.analyse(b, chess.engine.Limit(depth=args.depth))
        cp = info["score"].pov(chess.WHITE).score(mate_score=100000)
        return cp if r["model_white"] else -cp

    for level in sorted({r["level"] for r in rep}):
        sub = [r for r in rep if r["level"] == level]
        evs = [model_eval_cp(r) for r in sub]
        lost = sum(1 for e in evs if e < -300)
        worse = sum(1 for e in evs if -300 <= e < -100)
        eq = sum(1 for e in evs if -100 <= e <= 100)
        better = sum(1 for e in evs if e > 100)
        print(f"vs {level}: n={len(sub)} lost(<-300cp)={lost} worse={worse} "
              f"equal={eq} better={better} mean_cp={sum(evs)/len(evs):.0f}")
    eng.quit()


if __name__ == "__main__":
    main()
