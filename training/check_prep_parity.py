#!/usr/bin/env python3
"""Parity check: Rust prep_pawn records vs independent python-chess recompute.

Generates a fixture lichess_db_eval-style jsonl (seeded random playouts from
real puzzle FENs + startpos, fake Stockfish PVs incl. king-takes-rook
castling lines), runs the prep binary, and verifies every field of every
121-byte record: board tokens, aux, pol_idx, pol_p/value (f16 tolerance),
the 4 aux bitboards (independent python-chess definitions), and aux flags.

Usage: python3 check_prep_parity.py [PREP_BIN]   (builds release bin if absent)
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawn_board import (CASTLE_KING_TAKES_ROOK, cp_to_wp, encode_fen,
                        mirror_u64, normalize_castle_uci, pv_wp_white,
                        uci_to_idx)

REC_DT = np.dtype([
    ("boards", "u1", (64,)), ("aux", "u1", (2,)), ("pol_idx", "<u2", (5,)),
    ("pol_p", "<f2", (5,)), ("value", "<f2"), ("masks", "<u8", (4,)),
    ("flags", "u1"),
])
assert REC_DT.itemsize == 121


def fixture_lines(n_pos=400, seed=7):
    rng = np.random.default_rng(seed)
    fens = []
    import csv
    with open("/mnt/games/linn-trackb/data/puzzles.csv") as f:
        rows = list(csv.DictReader(f))[:150]
    starts = [chess.Board(r["FEN"]) for r in rows] + [chess.Board()] * 30
    seen = set()
    for s in starts:
        b = s.copy()
        for _ in range(int(rng.integers(0, 14))):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[int(rng.integers(len(ms)))])
            if b.fen() not in seen:
                seen.add(b.fen())
                fens.append(b.fen())
        if len(fens) >= n_pos:
            break
    lines = []
    for fen in fens[:n_pos]:
        b = chess.Board(fen)
        legal = list(b.legal_moves)
        if not legal:
            continue
        k = int(rng.integers(1, 6))
        chosen = [legal[i] for i in rng.choice(len(legal), size=min(k, len(legal)),
                                                replace=False)]
        pvs = []
        for mv in chosen:
            uci = mv.uci()
            # Occasionally emit castling in king-takes-rook form (lichess style).
            if b.is_castling(mv) and rng.random() < 0.5:
                inv = {v: kk for kk, v in CASTLE_KING_TAKES_ROOK.items()}
                uci = inv.get(uci, uci)
            b.push(mv)
            reply = ""
            rms = list(b.legal_moves)
            if rms:
                reply = rms[int(rng.integers(len(rms)))].uci()
            b.pop()
            pv = {"line": (uci + " " + reply).strip()}
            if rng.random() < 0.15:
                pv["mate"] = int(rng.integers(-5, 6)) or 3
            else:
                pv["cp"] = int(rng.integers(-900, 900))
            pvs.append(pv)
        lines.append({"fen": fen, "evals": [{"depth": int(rng.integers(16, 35)),
                                              "pvs": pvs}]})
    return lines


def expected_masks(board: chess.Board, best_uci_norm: str):
    """Independent definitions (mirror of prep_pawn doc semantics)."""
    stm = board.turn
    opp = not stm
    gives = unsafe = 0
    checking = []
    for mv in board.legal_moves:
        board.push(mv)
        if board.is_check():
            gives |= 1 << mv.from_square
            checking.append(mv.uci())
            if len(board.attackers(opp, mv.to_square)):
                unsafe |= 1 << mv.from_square
        board.pop()
    pinned = 0
    for color in (chess.WHITE, chess.BLACK):
        for sq in chess.SquareSet(board.occupied_co[chess.Color(color)]):
            if board.is_pinned(color, sq):
                pinned |= 1 << sq
    escape = 0
    for color in (chess.WHITE, chess.BLACK):
        ksq = board.king(color)
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == 0 and dr == 0:
                    continue
                f, r = chess.square_file(ksq) + df, chess.square_rank(ksq) + dr
                if not (0 <= f < 8 and 0 <= r < 8):
                    continue
                t = chess.square(f, r)
                if board.piece_at(t) is not None and board.color_at(t) == color:
                    continue
                if not len(board.attackers(not color, t)):
                    escape |= 1 << t
    flags = int(board.is_check())
    if best_uci_norm in checking:
        flags |= 4
    mv = chess.Move.from_uci(best_uci_norm)
    if mv in board.legal_moves:
        board.push(mv)
        reply = any(board.gives_check(m2) for m2 in board.legal_moves)
        board.pop()
        if reply:
            flags |= 2
    return gives, pinned, escape, unsafe, flags


def main():
    prep_bin = sys.argv[1] if len(sys.argv) > 1 else \
        "/mnt/data/LiNN/target/release/prep_pawn"
    if not os.path.exists(prep_bin):
        subprocess.run(["cargo", "build", "--release", "--bin", "prep_pawn",
                        "--manifest-path", "/mnt/data/LiNN/Cargo.toml"], check=True)
    lines = fixture_lines()
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "fixture.jsonl")
        outd = os.path.join(td, "shards")
        with open(inp, "w") as f:
            for l in lines:
                f.write(json.dumps(l) + "\n")
        subprocess.run([prep_bin, inp, outd, "--val-pos", "50", "--val-stride", "1",
                        "--min-depth", "0", "--max-pos", "100000"],
                       check=True, capture_output=True, text=True)
        recs = []
        for name in ["val.bin"] + sorted(
                x for x in os.listdir(outd) if x.startswith("train_")):
            recs.append(np.memmap(os.path.join(outd, name), dtype=REC_DT, mode="r"))
        recs = np.concatenate([np.array(r) for r in recs]) if recs else \
            np.zeros(0, REC_DT)
        print(f"fixture lines={len(lines)} records={len(recs)}")
        assert len(recs) == len(lines), (len(recs), len(lines))

        # Recompute expectations row-by-row (records keep kept-row order;
        # our fixture has no exclusions/filters, so order == input order).
        for i, l in enumerate(lines):
            fen = l["fen"]
            board = chess.Board(fen)
            toks, c, e, flip = encode_fen(fen)
            r = recs[i]
            assert (r["boards"] == toks).all(), (i, fen)
            assert r["aux"][0] == c and r["aux"][1] == e, (i, fen, r["aux"], c, e)
            cands = []
            for pv in l["evals"][0]["pvs"]:
                wpw = pv_wp_white(pv)
                wp = 1.0 - wpw if flip else wpw
                mv0 = pv["line"].split()[0]
                mv0n = normalize_castle_uci(mv0, toks, flip)
                cands.append((wp, uci_to_idx(mv0n, flip), mv0n))
            cands.sort(key=lambda x: x[0], reverse=True)
            cands = cands[:5]
            wps = [c[0] for c in cands]
            idxs = [c[1] for c in cands]
            best_norm = cands[0][2]
            best = max(wps)
            w = np.exp([(x - best) / 0.02 for x in wps])
            w = w / w.sum()
            for k in range(5):
                if k < len(idxs):
                    assert r["pol_idx"][k] == idxs[k], (i, k, r["pol_idx"], idxs)
                    assert abs(float(r["pol_p"][k]) - w[k]) < 2e-3, (i, k)
                else:
                    assert r["pol_idx"][k] == 65535 and float(r["pol_p"][k]) == 0.0
            assert abs(float(r["value"]) - wps[0]) < 2e-3, (i, r["value"], wps[0])
            # masks: python-chess is_pinned/bb semantics must match, mirrored if flip
            g, p, esc, uns, fl = expected_masks(board, best_norm)
            exp = [g, p, esc, uns]
            if flip:
                exp = [mirror_u64(x) for x in exp]
            for m in range(4):
                assert int(r["masks"][m]) == exp[m], \
                    (i, fen, m, hex(int(r["masks"][m])), hex(exp[m]))
            assert int(r["flags"]) == fl, (i, fen, int(r["flags"]), fl)
    print("PREP PARITY OK")


if __name__ == "__main__":
    main()
