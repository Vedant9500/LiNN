#!/usr/bin/env python3
"""Self-play PGNs -> policy rows with game IDs (league datagen -> retrain).

Input:  PGNs from `selfplay` (headers Result/Seed/BookLine/Gen; movetext
includes verbatim book moves). Every game replays through python-chess, so
emission is legality-checked by construction.
Output: `FEN | MOVE_UCI | RESULT | G=<gen>-<seed>` per sampled ply, RESULT
white-relative (1.0/0.5/0.0, same convention as ltc_policy.py). With
`--jsonl A.jsonl ...`, each row also gains `|PI=u1:n1 u2:n2 ...` — the root
visit distribution for that exact position (R5b AZ π target). Join key is
(G, ply, uci): JSONL `ply` counts halfmoves BEFORE the move (sans.len at
log time) while row ply counts the move itself, so the JSONL side is
shifted +1; uci must equal the row move (this +1/uci join also fixed the
R5 rescore off-by-one — it was flagging the parent of each uncertain
position, see rescore.py).

Sampling mirrors the supervised chain (every-2nd ply from ply>=8): opening
book exits stay in, single-ply correlations stay out. R4 lock: the label is
the TERMINAL game result, never shallow MCTS Q (Q only ever appears in the
JSONL sidecar for R5 flagging, never here).

Usage: python3 pgn_to_rows.py IN.pgn[.gz] OUT.txt [--every 2] [--min-ply 8]
       [--jsonl A.jsonl [--jsonl B.jsonl ...]]
"""
import gzip
import json
import sys

import chess
import chess.pgn


def load_pi(jsonls):
    """(G, ply+1, uci) -> visits string. ply+1 corrects the JSONL-vs-row
    numbering (see module docstring); uci disambiguates repeated plies."""
    pi = {}
    nflag = 0
    for jf in jsonls:
        with open(jf) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                v = r.get("visits")
                if not v:
                    continue
                nflag += 1
                pi[(f"{r.get('gen')}-{r.get('seed')}",
                    r.get("ply", -1) + 1, r.get("uci"))] = v
    return pi, nflag


def result_to_wdl(res):
    if res == "1-0":
        return "1.0"
    if res == "0-1":
        return "0.0"
    return "0.5"


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    every, min_ply, jsonls = 2, 8, []
    for t in sys.argv[3:]:
        if t.startswith("--every="):
            every = int(t.split("=", 1)[1])
        elif t.startswith("--min-ply="):
            min_ply = int(t.split("=", 1)[1])
        elif t.startswith("--jsonl="):
            jsonls.append(t.split("=", 1)[1])
    pi, nvis = load_pi(jsonls) if jsonls else ({}, 0)
    opener = gzip.open if inp.endswith(".gz") else open
    games = kept = drops = nopi = npi = 0
    with opener(inp, "rt", errors="ignore") as fh, open(outp, "w") as out:
        while True:
            try:
                game = chess.pgn.read_game(fh)
            except Exception:
                drops += 1
                break
            if game is None:
                break
            games += 1
            res = result_to_wdl(game.headers.get("Result", "1/2-1/2"))
            gen = game.headers.get("Gen", "G0").replace(" ", "")
            seed = game.headers.get("Seed", str(games)).replace(" ", "")
            gid = f"{gen}-{seed}"
            board = game.board()
            ply = 0
            for node in game.mainline():
                fen_before = board.fen()
                mv_uci = node.move.uci()
                try:
                    board.push(node.move)
                except Exception:
                    drops += 1
                    break
                ply += 1
                if ply < min_ply or (ply % every != 0):
                    continue
                # Replay check: move legal in the emitted FEN (push above
                # already proved it; re-verify against a fresh parse).
                if chess.Move.from_uci(mv_uci) not in chess.Board(fen_before).legal_moves:
                    drops += 1
                    continue
                line = f"{fen_before} | {mv_uci} | {res} | G={gid}"
                v = pi.get((gid, ply, mv_uci))
                if v:
                    line += f" | PI={v}"
                    npi += 1
                elif jsonls:
                    nopi += 1
                out.write(line + "\n")
                kept += 1
    print(f"pgn_to_rows {inp} -> {outp}: games={games} rows={kept} drops={drops} "
          f"pi={npi}/{kept} (jsonl visits={nvis})")


if __name__ == "__main__":
    main()
