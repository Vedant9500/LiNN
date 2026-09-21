#!/usr/bin/env python3
"""P3a pilot annotator: SF fixed depth 10, 1 thread x N workers (<=4).

Reads candidate TSV (game_id, fen, phase, q0) on stdin (or argv[1]),
writes FEN,SF_cp,phase TSV to stdout. SF score is stm-relative `score cp`
at depth 10; mates are skipped; |cp| clipped to +-1000.
Deterministic: fixed depth, single PV, positions processed in input order
(output reassembled in order).
Usage: annotate.py <stockfish_path> <candidates> <out> [--workers 4 --depth 10]
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def worker(args):
    sf_path, depth, jobs = args
    out = []
    p = subprocess.Popen(
        [sf_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def cmd(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()
    cmd("uci")
    while True:
        line = p.stdout.readline()
        if "uciok" in line:
            break
    cmd("setoption name Threads value 1")
    cmd("setoption name Hash value 16")
    for game_id, fen, phase, q0 in jobs:
        cmd(f"position fen {fen}")
        cmd(f"go depth {depth}")
        cp = None
        while True:
            line = p.stdout.readline()
            if line.startswith("bestmove"):
                break
            if " score " in line and f" depth {depth} " in line:
                toks = line.split()
                try:
                    si = toks.index("score")
                    kind = toks[si + 1]
                    val = int(toks[si + 2])
                    if kind == "cp":
                        cp = val
                    else:  # mate
                        cp = None
                except (ValueError, IndexError):
                    pass
        if cp is None:
            continue  # skip mates
        cp = max(-1000, min(1000, cp))
        out.append((game_id, fen, cp, phase))
    cmd("quit")
    p.wait()
    return out


def main():
    sf = sys.argv[1]
    cand_path = sys.argv[2]
    out_path = sys.argv[3]
    workers = int(sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--workers" else 4)
    depth = 10
    rows = []
    with open(cand_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            g, fen, phase, q0 = line.split("\t")
            rows.append((g, fen, phase, q0))
    chunks = [rows[i::workers] for i in range(workers)]
    got = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(worker, [(sf, depth, c) for c in chunks]):
            for g, fen, cp, phase in res:
                got[fen] = (g, cp, phase)
    n_skip = 0
    with open(out_path, "w") as f:
        for g, fen, phase, q0 in rows:
            if fen in got:
                _, cp, _ = got[fen]
                f.write(f"{fen}\t{cp}\t{phase}\n")
            else:
                n_skip += 1
    print(f"annotate: in={len(rows)} out={len(rows)-n_skip} skipped(mate)={n_skip}",
          flush=True)


main()
