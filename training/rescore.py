#!/usr/bin/env python3
"""R5 selective deep distillation: rescore uncertain rows with Stockfish.

Input:  RAW game rows from pgn_to_rows.py (`FEN|MOVE|RESULT|G=id`, BEFORE
filtering so row order per game is exact) + selfplay JSONL sidecar
(per-move sims/uncertain flags) + optional puzzle-miss FENs (tactics runner).
League order: datagen -> RESCORE -> filter -> balance -> aug -> split.
Flag: JSONL `uncertain=true` rows joined on (G, ply, uci) — ply is
reconstructed as min_ply + every*k over each game's rows in file order,
JSONL ply shifted +1 (it counts halfmoves before the move), uci must match
the row move — plus rows whose canonical FEN matches a miss. Teacher: Stockfish at --depth (default 12).
Teacher move + cp OVERWRITE the shallow target for that row; RESULT (the
terminal game result) NEVER changes (R4 terminal truth).
Provenance: rescored rows carry TAG=sf12 (`teacher={none,sf12,...}` per R5);
unflagged rows keep their tag. Game ids survive -> disjointness intact.
Quota: at most --quota-frac (default 8%) of rows rescored, uncertain first
(R1: deep insight has opportunity cost). SF nodes are reported against
datagen sims as the forwards cross-check.

Usage: python3 rescore.py ROWS.txt JSONL... OUT.txt --sf PATH [--depth 12] [--quota-frac 0.08] [--misses MISS.fen] [--threads 2] [--every 2] [--min-ply 8]
"""
import os
import re
import subprocess
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import split_row
from split_games import canonical

DEF_SF = os.path.expanduser("~/lily-data/stockfish/stockfish-linux-x86-64-universal")


class SF:
    def __init__(self, path, threads):
        self.p = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._cmd("uci")
        self._wait("uciok")
        self._cmd(f"setoption name Threads value {threads}")
        self._cmd("setoption name Hash value 128")
        self._cmd("ucinewgame")
        self._cmd("isready")
        self._wait("readyok")

    def _cmd(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _wait(self, token):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish died")
            if token in line:
                return

    def query(self, fen, depth):
        self._cmd(f"position fen {fen}")
        self._cmd(f"go depth {depth}")
        best, cp, qnodes = None, None, 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish died")
            if line.startswith("bestmove"):
                best = line.split()[1]
                break
            m = re.search(r"score (cp|mate) (-?\d+)", line)
            if m:
                cp = (m.group(1), int(m.group(2)))
            m = re.search(r"nodes (\d+)", line)
            if m:
                qnodes = max(qnodes, int(m.group(1)))
        return best, cp, qnodes

    def close(self):
        try:
            self._cmd("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    inp, jsonls, outp = args[0], args[1:-1], args[-1]
    depth, quota, threads, sfp, missf, every, min_ply = 12, 0.08, 2, DEF_SF, "", 2, 8
    for t in sys.argv[1:]:
        if t.startswith("--depth="):
            depth = int(t.split("=", 1)[1])
        elif t.startswith("--quota-frac="):
            quota = float(t.split("=", 1)[1])
        elif t.startswith("--threads="):
            threads = int(t.split("=", 1)[1])
        elif t.startswith("--sf="):
            sfp = t.split("=", 1)[1]
        elif t.startswith("--misses="):
            missf = t.split("=", 1)[1]
        elif t.startswith("--every="):
            every = int(t.split("=", 1)[1])
        elif t.startswith("--min-ply="):
            min_ply = int(t.split("=", 1)[1])
    import json
    # (G, ply, uci): JSONL `ply` counts halfmoves BEFORE the move while row
    # ply counts the move itself, hence +1 (2026-09-15: the old (G,ply) join
    # never matched the flagged row — even-ply keys collided with the
    # odd-halfmove flag's neighbours, rescoring parents instead of the
    # uncertain positions themselves). uci pins the exact row.
    unc = set()
    sims_total = 0
    for jf in jsonls:
        with open(jf) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                sims_total += r.get("sims_used", 0)
                if r.get("uncertain"):
                    unc.add((f"{r.get('gen')}-{r.get('seed')}",
                             r.get("ply", -1) + 1, r.get("uci")))
    miss_canon = set()
    if missf:
        with open(missf) as fh:
            for line in fh:
                if line.strip() and not line.startswith("#"):
                    miss_canon.add(canonical(line.split(" bm ")[0].split(" am ")[0].strip()))
    rows = []
    with open(inp) as fh:
        for line in fh:
            if line.strip():
                rows.append(line if line.endswith("\n") else line + "\n")
    # Reconstruct (G, ply, uci): raw pgn_to_rows output lists each game's
    # sampled plies (min_ply, min_ply+every, ...) contiguously in file order.
    game_count = {}
    keys = []
    for ln in rows:
        r = split_row(ln)
        if r is None:
            keys.append(None)
            continue
        game = r[5]
        k = game_count.get(game, 0)
        game_count[game] = k + 1
        keys.append((game, min_ply + every * k, r[1], canonical(r[0])))
    def priority(i):
        if keys[i] is None:
            return 2
        g, ply, mv, canon = keys[i]
        if (g, ply, mv) in unc:
            return 0
        if canon in miss_canon:
            return 1
        return 2
    ordered = sorted([i for i in range(len(rows)) if priority(i) < 2],
                     key=lambda i: (priority(i), i))
    max_rows = int(len(rows) * quota)
    out_lines = list(rows)
    sf = SF(sfp, threads)
    flagged = rescored = bad_teacher = sf_nodes = 0
    try:
        for i in ordered[:max_rows]:
            r = split_row(rows[i])
            fen_s, _mv, _cp, res_s, _tag, game = r
            flagged += 1
            try:
                b = chess.Board(fen_s)
            except Exception:
                continue
            best, cp, qn = sf.query(fen_s, depth)
            sf_nodes += qn
            try:
                assert chess.Move.from_uci(best) in b.legal_moves
            except Exception:
                bad_teacher += 1
                continue
            kind, val = cp if cp else ("cp", 0)
            if kind == "mate":
                cp_stm = 1500 if val > 0 else -1500
            else:
                cp_stm = val
            cp_white = cp_stm if b.turn == chess.WHITE else -cp_stm
            fields = [fen_s, best, str(cp_white), res_s, "sf12"]
            if game:
                fields.append(f"G={game}")
            # R5b: teacher overwrites the shallow target — PI becomes one-hot
            # on the teacher move (the old shallow distribution it replaces
            # is gone by definition). Unflagged rows keep their input PI.
            fields.append(f"PI={best}:1")
            out_lines[i] = " | ".join(fields) + "\n"
            rescored += 1
    finally:
        sf.close()
    with open(outp, "w") as f:
        f.writelines(out_lines)
    print(f"rescore {inp} -> {outp}: rows={len(rows)} flagged={flagged} "
          f"rescored={rescored}/{max_rows} bad_teacher={bad_teacher} "
          f"sf_nodes={sf_nodes} datagen_sims={sims_total} sf_depth={depth}")


if __name__ == "__main__":
    main()
