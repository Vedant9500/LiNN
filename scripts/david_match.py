#!/usr/bin/env python3
"""Candidate (LiNN net) vs TinyPawn David, searchless games.

Generalized from the one-off /tmp driver used for the v5-vs-David 500g match.
Protocol mirrors match_h2h: alternating colors, temp-sampled opening plies
(temp 0.5, first 8 plies), argmax policy afterwards, python-chess
claim_draw adjudication, 400-ply cap. David moves are batched through
TinyPawn's own Engine (float weights as shipped, queen-promotion only);
LiNN moves come from the persistent Rust searchless_server binary.

External dependencies (not in this repo):
  --tinypawn-train  TinyPawn clone's train/ dir (engine.py, load_bin.py, model.py)
  --david           David float model dir (config.json, manifest.json, weights.bin)
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--open-plies", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--net", required=True, help="LiNN PAWN bin (candidate)")
    ap.add_argument("--server", default=str(Path(__file__).resolve().parent.parent
                                             / "target/release/searchless_server"))
    ap.add_argument("--history", action="store_true",
                    help="send full move history (HA/HS protocol) so the server's repetition guard engages")
    ap.add_argument("--david", default="/tmp/opencode/tinypawn-david")
    ap.add_argument("--tinypawn-train", default="/tmp/opencode/tinypawn/train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.tinypawn_train)
    import chess
    import numpy as np
    import torch
    from engine import Engine
    from load_bin import load

    torch.set_num_threads(4)
    david = Engine(load(args.david), device="cpu")
    server = subprocess.Popen(
        [args.server, args.net, str(args.seed)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    )

    def linn_move(board, temp, moves=()):
        fen = board.fen()
        if args.history:
            hist = " ".join(moves)
            req = f"HS {temp} {fen} | {hist}\n" if temp and temp > 0 else f"HA {fen} | {hist}\n"
        else:
            req = f"S {temp} {fen}\n" if temp and temp > 0 else f"A {fen}\n"
        server.stdin.write(req)
        server.stdin.flush()
        uci = server.stdout.readline().strip()
        if uci.startswith("ERR"):
            raise RuntimeError(f"server error: {uci} for {fen}")
        return chess.Move.from_uci(uci)

    rng = np.random.default_rng(args.seed)
    boards = [chess.Board() for _ in range(args.games)]
    linn_white = [i % 2 == 0 for i in range(args.games)]
    moves_hist = [[] for _ in range(args.games)]

    def finished(b) -> bool:
        return b.is_game_over(claim_draw=True) or b.ply() >= 400

    t0 = time.time()
    while True:
        live = [i for i, b in enumerate(boards) if not finished(b)]
        if not live:
            break
        for is_david_turn in (True, False):
            group = [
                i for i in live
                if ((boards[i].turn == chess.WHITE) != linn_white[i]) == is_david_turn
            ]
            if not group:
                continue
            opening = [i for i in group if boards[i].ply() < args.open_plies]
            rest = [i for i in group if i not in set(opening)]
            if is_david_turn:
                for grp, t in ((opening, args.temp), (rest, 0.0)):
                    grp = [i for i in grp if not finished(boards[i])]
                    if not grp:
                        continue
                    picks = david.best_moves([boards[i] for i in grp], t, rng)
                    for i, mv in zip(grp, picks):
                        moves_hist[i].append(mv.uci())
                        boards[i].push(mv)
            else:
                for grp, t in ((opening, args.temp), (rest, 0.0)):
                    for i in grp:
                        if finished(boards[i]):
                            continue
                        mv = linn_move(boards[i], t, moves_hist[i])
                        moves_hist[i].append(mv.uci())
                        boards[i].push(mv)
        done = sum(1 for b in boards if finished(b))
        print(f"plies={boards[live[0]].ply()} finished={done}/{args.games} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    server.stdin.close()
    server.wait(timeout=30)

    w = d = l = 0
    ww = dw = nw = wb = db = nb = 0
    rows = []
    for i, b in enumerate(boards):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            res, s = "1/2-1/2", 0.5
            d += 1
        elif out.winner == (chess.WHITE if linn_white[i] else chess.BLACK):
            res, s = "1-0" if linn_white[i] else "0-1", 1.0
            w += 1
        else:
            res, s = "0-1" if linn_white[i] else "1-0", 0.0
            l += 1
        if linn_white[i]:
            nw += 1
            ww += s == 1.0
            dw += s == 0.5
        else:
            nb += 1
            wb += s == 1.0
            db += s == 0.5
        rows.append({"idx": i, "linn_white": linn_white[i], "res": res,
                     "plies": b.ply(), "moves": moves_hist[i]})

    n = args.games
    p = (w + 0.5 * d) / n
    elo = 400 * math.log10(p / (1 - p)) if 0 < p < 1 else float("inf")
    elo_se = (400 / math.log(10)) * math.sqrt(p * (1 - p) / n) / (p * (1 - p)) if 0 < p < 1 else float("nan")
    print(f"\ncandidate vs TinyPawn-David searchless: +{w} ={d} -{l} score={p:.3f} "
          f"Elo(candidate-david)={elo:+.0f} +- {elo_se:.0f} (1SE)")
    print(f"candidate White: +{ww} ={dw} -{nw-ww-dw} ({(ww+0.5*dw)/nw:.3f}) | "
          f"candidate Black: +{wb} ={db} -{nb-wb-db} ({(wb+0.5*db)/nb:.3f})")
    print(f"avg plies {sum(r['plies'] for r in rows)/n:.0f}, elapsed {time.time()-t0:.0f}s")
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
