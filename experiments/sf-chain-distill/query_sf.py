#!/usr/bin/env python3
"""Query SF19 MultiPV + PV chains at multiple depths (isolated probe).

One JSONL row per (fen, depth): top-k moves with stm-centipawn score
(mate converted to large cp with sign) and the principal-variation chain
(the "chain of moves" from the user's screenshot).

Mate scoring: mate-in-N (stm) -> sign * (100000 - 100*N), keeps ordering
and survives tanh(cp/800) saturation on the value side.
"""
import argparse
import json
import os
import re
import subprocess

DEF_SF = os.path.expanduser("~/lily-data/stockfish/stockfish-linux-x86-64-universal")

class SF:
    def __init__(self, path=DEF_SF, threads=4, hash_mb=128, multipv=3):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self._cmd("uci")
        self._wait("uciok")
        self._cmd(f"setoption name Threads value {threads}")
        self._cmd(f"setoption name Hash value {hash_mb}")
        self._cmd(f"setoption name MultiPV value {multipv}")
        self._cmd("ucinewgame")
        self._cmd("isready")
        self._wait("readyok")
        self.multipv = multipv

    def _cmd(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _wait(self, token):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish died")
            if token in line:
                return line

    def query(self, fen, depth):
        """-> list of {rank, move, stm_cp, mate_stm, pv, nodes} (up to multipv)."""
        self._cmd(f"position fen {fen}")
        self._cmd(f"go depth {depth}")
        infos, nodes = {}, 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish died")
            if line.startswith("bestmove"):
                break
            m = re.search(r"nodes (\d+)", line)
            if m:
                nodes = max(nodes, int(m.group(1)))
            m = re.search(r"multipv (\d+).*score (cp|mate) (-?\d+).* pv (.+)", line)
            if m:
                idx, kind, val, pv = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4).split()
                infos[idx] = (kind, val, pv)
        # stm sign: SF reports White-relative; flip for Black to move
        stm = 1 if fen.split()[1] == "w" else -1
        out = []
        for rank in sorted(infos):
            kind, val, pv = infos[rank]
            if kind == "mate":
                mate_stm = val * stm
                cp = stm * (100000 - 100 * abs(val)) if val > 0 else stm * -(100000 - 100 * abs(val))
                # careful: mate val sign is white-relative; recompute cleanly:
                cp = (100000 - 100 * abs(val)) * (1 if mate_stm > 0 else -1)
            else:
                mate_stm, cp = None, val * stm
            out.append({"rank": rank, "move": pv[0], "stm_cp": cp,
                        "mate_stm": mate_stm, "pv": pv, "nodes": nodes})
        return out

    def close(self):
        try:
            self._cmd("quit")
        except Exception:
            pass
        self.p.wait(timeout=5)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fens", default="out/positions.fen")
    ap.add_argument("--depths", default="4,6,8,10")
    ap.add_argument("--multipv", type=int, default=3)
    ap.add_argument("--sf", default=DEF_SF)
    ap.add_argument("--out", default="out/chains.jsonl")
    a = ap.parse_args()
    depths = [int(d) for d in a.depths.split(",")]
    fens = [l.strip() for l in open(a.fens) if l.strip()]
    sf = SF(a.sf, multipv=a.multipv)
    n = 0
    with open(a.out, "w") as f:
        for i, fen in enumerate(fens):
            for d in depths:
                moves = sf.query(fen, d)
                f.write(json.dumps({"fen": fen, "depth": d, "moves": moves}) + "\n")
                n += 1
            if (i + 1) % 20 == 0:
                print(f"[{i+1}/{len(fens)}]", flush=True)
    sf.close()
    print(f"wrote {n} rows ({len(fens)} fens x {len(depths)} depths) -> {a.out}")

if __name__ == "__main__":
    main()
