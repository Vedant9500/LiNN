#!/usr/bin/env python3
"""Lichess evals -> our chains.jsonl row format (isolated probe).

Verified preprocessing (see README lichess section):
1. cp white-relative -> stm flip (SF-proven: same material reads +915 wtm /
   -845 btm). Mate scores same treatment.
2. Short FEN + " 0 1" suffix (all 2000 sample FENs parse, 0 illegal).
3. Chess960 castle tokens (e1h1->e1g1 etc when from-square holds our king;
   513/528 castle tokens affected; drop row if still illegal).
4. Mate cp mapping: mate-in-N (stm) -> sign*(100000-100*N) (same as query_sf).

Stream N rows from HF parquet, group sibling PVs by (fen,depth,knodes),
keep groups with >=2 PVs and depth>=MIN_DEPTH, emit one chains row per group:
{"fen","depth","moves":[{"rank","move","stm_cp","mate_stm","pv","nodes"}]}.

Usage: python3 lichess_to_chains.py --skip 5000000 --take 15000000 --out out/lichA.jsonl
  Range-based (disjoint workers, no re-download waste), chunked convert
  (200k rows -> append chains -> free; a kill loses one chunk, not the run),
  single-row groups carried across chunk boundaries (siblings are adjacent
  rows of one eval; without carry a boundary split would drop them).
  30M parquet rows ~= 5.7M chains rows (19% conversion rate).
"""
import argparse
import collections
import json
import os
import chess

HERE = os.path.dirname(os.path.abspath(__file__))

HERE = os.path.dirname(os.path.abspath(__file__))

CASTLE_FIX = {"h1": "g1", "a1": "c1", "h8": "g8", "a8": "c8"}


def fix_castle(tok, board):
    """Rewrite king-takes-rook castle token to standard UCI if applicable."""
    a, b = tok[:2], tok[2:4]
    if b in CASTLE_FIX and a in ("e1", "e8"):
        try:
            sq = chess.parse_square(a)
            pc = board.piece_at(sq)
            if pc is not None and pc.piece_type == chess.KING and pc.color == board.turn:
                return a + CASTLE_FIX[b] + tok[4:]
        except Exception:
            pass
    return tok


def mate_to_cp(mate_stm):
    return (100000 - 100 * abs(mate_stm)) * (1 if mate_stm > 0 else -1)


def convert(rows, min_depth):
    groups = collections.defaultdict(list)
    for r in rows:
        if r["depth"] < min_depth:
            continue
        groups[(r["fen"], r["depth"], r["knodes"])].append(r)
    out, dropped = [], collections.Counter()
    for (fen, depth, kn), rs in groups.items():
        if len(rs) < 2:
            dropped["single_pv"] += 1
            continue
        stm = 1 if fen.split()[1] == "w" else -1
        try:
            b = chess.Board(fen + " 0 1")
        except Exception:
            dropped["bad_fen"] += 1
            continue
        moves = []
        for r in rs:
            toks = [fix_castle(t, b) for t in r["line"].split()]
            if not toks:
                continue
            # full-PV legality walk (audit rule: 0 illegal tolerated)
            bb = chess.Board(fen + " 0 1")
            try:
                for t in toks:
                    bb.push_uci(t)
            except Exception:
                dropped["illegal_pv"] += 1
                break
            if r["mate"] is not None:
                mate_stm = r["mate"] * stm
                cp = mate_to_cp(mate_stm)
            else:
                mate_stm, cp = None, r["cp"] * stm
            moves.append({"move": toks[0], "stm_cp": cp, "mate_stm": mate_stm,
                          "pv": toks, "knodes": r["knodes"]})
        else:
            moves.sort(key=lambda m: -m["stm_cp"])
            for i, m in enumerate(moves[:5]):
                m.update(rank=i + 1, nodes=kn)
            out.append({"fen": fen, "depth": depth,
                        "moves": [{k: m[k] for k in ("rank", "move", "stm_cp", "mate_stm", "pv", "nodes")} for m in moves[:5]]})
            continue
        dropped["group_illegal"] += 1
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", type=int, default=0,
                    help="parquet rows to skip (range start; disjoint workers)")
    ap.add_argument("--take", type=int, default=1000000,
                    help="parquet rows to consume after skip")
    ap.add_argument("--chunk-rows", type=int, default=200000,
                    help="rows per convert+append step (crash loses one chunk)")
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--out", default="out/lichA.jsonl")
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("Lichess/chess-position-evaluations", split="train", streaming=True)
    it = ds.skip(a.skip).take(a.take)
    buf, carry = [], []
    n_in = n_chains = 0
    drop_tot = collections.Counter()
    # carry holds single-row groups from the previous chunk (possible split
    # siblings); capped so a pathological shard can't grow it unbounded.
    CARRY_CAP = 50000
    mode = "w"
    for r in it:
        buf.append({"fen": r["fen"], "line": r["line"], "depth": r["depth"],
                    "knodes": r["knodes"], "cp": r["cp"], "mate": r["mate"]})
        n_in += 1
        if len(buf) >= a.chunk_rows:
            out, dropped, carry = convert_chunk(carry + buf, a.min_depth, CARRY_CAP)
            buf = []
            for k, v in dropped.items():
                drop_tot[k] += v
            with open(a.out, mode) as f:
                for row in out:
                    f.write(json.dumps(row) + "\n")
            mode = "a"
            n_chains += len(out)
            print(f"in={n_in}/{a.take} chains={n_chains} carry={len(carry)} dropped={dict(drop_tot)}", flush=True)
    if buf or carry:
        out, dropped, _ = convert_chunk(carry + buf, a.min_depth, 0)
        for k, v in dropped.items():
            drop_tot[k] += v
        with open(a.out, mode) as f:
            for row in out:
                f.write(json.dumps(row) + "\n")
        n_chains += len(out)
    print(f"DONE in={n_in} chains={n_chains} -> {a.out} dropped={dict(drop_tot)}", flush=True)


def convert_chunk(rows, min_depth, carry_cap):
    """Convert one chunk; returns (chains_rows, dropped, next_carry).

    next_carry = single-row groups (probable boundary splits), capped."""
    out, dropped = convert(rows, min_depth)
    # convert() drops singles into dropped["single_pv"] without returning them,
    # so rebuild the carry by regrouping: cheap second pass over the chunk's
    # raw rows keyed the same way convert() does.
    carry = []
    if carry_cap > 0:
        groups = collections.defaultdict(list)
        for r in rows:
            if r["depth"] >= min_depth:
                groups[(r["fen"], r["depth"], r["knodes"])].append(r)
        for rs in groups.values():
            if len(rs) == 1:
                carry.extend(rs)
        carry = carry[-carry_cap:]
    return out, dropped, carry


if __name__ == "__main__":
    main()
