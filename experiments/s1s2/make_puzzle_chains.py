#!/usr/bin/env python3
"""WAC EPD -> chains-format JSONL for S1 puzzle finetuning (isolated).

Solution becomes the single-positive PI row (policy-only, vw=0: value head
never sees the fake cp). Multi-solution rows use the first listed move;
illegal solutions dropped. Overlap with lichess val FENs is filtered at
mix time in s1_probe (reported), not here.
Usage: python3 make_puzzle_chains.py [--epd /mnt/data/lily/tactics/wac.epd]
"""
import argparse
import json
import os

import chess

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epd", default="/mnt/data/lily/tactics/wac.epd")
    ap.add_argument("--out", default="out/wac-puzzle.jsonl")
    a = ap.parse_args()

    rows, dropped = [], 0
    for line in open(a.epd):
        line = line.strip()
        if not line or line.startswith("#") or " bm " not in line:
            continue
        fen, rest = line.split(" bm ", 1)
        toks = rest.split(";")[0].strip().replace(",", " ").split()
        if not toks:
            continue
        try:
            b = chess.Board(fen.strip())
        except Exception:
            dropped += 1
            continue
        sol = None
        for tok in toks:
            try:
                mv = chess.Move.from_uci(tok.strip())
                if mv in b.legal_moves:
                    sol = mv.uci()
                    break
            except ValueError:
                pass
            for mv in b.legal_moves:
                if b.san(mv).strip("+#") == tok.strip().strip("+#"):
                    sol = mv.uci()
                    break
            if sol:
                break
        if not sol:
            dropped += 1
            continue
        rows.append({"fen": b.fen(), "depth": 60,
                     "moves": [{"rank": 1, "move": sol, "stm_cp": 300,
                                "mate_stm": None, "pv": [sol], "nodes": 1}]})
    outp = os.path.join(HERE, a.out)
    with open(outp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"puzzle chains: {len(rows)} rows -> {a.out} (dropped {dropped})", flush=True)


if __name__ == "__main__":
    main()
