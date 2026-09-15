#!/usr/bin/env python3
"""Join cp labels onto elite policy triples by exact FEN match.

Elite policy FENs are anchored identically to elite_parse.py, so every FEN
should exist in the scored TSV (`elite2_scored.tsv`: FEN<TAB>CP<TAB>RESULT).
Output: `FEN | MOVE | CP | RESULT` for matches (feed to filter.py), with the
join rate printed. Anything far below ~99% means the policy parse sampled a
different game prefix than the scored file (wrong SKIP_GAMES / dataset drift)
— do NOT silently train on the unmatched remainder.

Memory: builds a dict of the SCORED file (4M rows ≈ ~1G RAM). If that OOMs
on your box, score the policy FENs directly with NNUE elite_score.py instead
(it takes any FEN TSV; ~6-8h for 25M, or minutes for proof slices).

Usage: python3 join_cp.py POLICY.txt SCORED.tsv OUT.txt
"""
import sys


def main():
    pol_path, scored_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    print(f"loading {scored_path} ...", flush=True)
    cp_of = {}
    with open(scored_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                parts = line.split("|")
            if len(parts) != 3:
                continue
            fen, cp_s, _res = (p.strip() for p in parts)
            try:
                cp_of[fen] = int(cp_s)
            except Exception:
                continue
    print(f"scored entries: {len(cp_of)}", flush=True)
    n = matched = 0
    with open(pol_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split("|")]
            game = ""
            if parts and parts[-1].startswith("G=") and len(parts) > 3:
                game = parts.pop()[2:].strip()
            if len(parts) != 3:
                continue
            fen_s, move_s, res = parts
            cp = cp_of.get(fen_s)
            n += 1
            if cp is None:
                continue
            tail = f" | G={game}" if game else ""
            fout.write(f"{fen_s} | {move_s} | {cp} | {res}{tail}\n")
            matched += 1
    print(f"join_cp {pol_path} x {scored_path} -> {out_path}: "
          f"matched {matched}/{n} ({100.0*matched/max(1,n):.2f}%)")


if __name__ == "__main__":
    main()
