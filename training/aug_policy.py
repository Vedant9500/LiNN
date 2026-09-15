#!/usr/bin/env python3
"""Mirror-augment POLICY files (not value files — see NNUE aug.py for those).

Input:  policy rows of any width (`FEN|MOVE|[CP|]RESULT[|TAG][|G=id]`).
Mirror = board.mirror() (flip ranks + swap colours + swap stm); the mirrored
move = rank-flipped from/to squares (file `chess.square_mirror`), same
promotion; result 1-x; cp negated. Output original + mirrored (doubles data,
fixes stm-color skew — same role as value aug: elite 100% w / LTC 100% b).

TAG and G survive on BOTH rows; the mirror keeps the SOURCE game id, so
mirror pairs can never split across train/val (R10 2c-leakage lesson).

Every mirrored move is legality-checked against the mirrored board; failures
are counted (must be 0) and the pair is dropped, never written unchecked.

Usage: python3 aug_policy.py IN.txt OUT_AUG.txt
"""
import os
import sys
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import parse_pi, split_pi, split_row


def mirror_result(res):
    r = res.strip()
    if r == "1.0":
        return "0.0"
    if r == "0.0":
        return "1.0"
    return "0.5"


def mirror_uci(uci):
    mv = chess.Move.from_uci(uci)
    f = chess.square_mirror(mv.from_square)
    t = chess.square_mirror(mv.to_square)
    s = chess.square_name(f) + chess.square_name(t)
    if mv.promotion:
        s += chess.piece_symbol(mv.promotion)
    return s


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    n = 0
    mirror_bad = 0
    bad = 0
    with open(inp) as fin, open(outp, "w") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            row = split_row(line)
            if row is None:
                bad += 1
                continue
            fen_s, move_s, cp, res, tag, game = row
            try:
                b = chess.Board(fen_s)
                mv = chess.Move.from_uci(move_s)
                assert mv in b.legal_moves, f"input move illegal: {line[:120]}"
            except Exception:
                bad += 1
                continue
            fout.write(line + "\n")
            n += 1
            try:
                mb = b.mirror()
                mm = mirror_uci(move_s)
                mparsed = chess.Move.from_uci(mm)
                assert mparsed in mb.legal_moves, f"mirrored move illegal: {mm}"
                mres = mirror_result(res)
                mfields = [mb.fen(), mm]
                if cp is not None:
                    mfields.append(str(-int(cp)))  # trunc-toward-zero, legacy format
                mfields.append(mres)
                if tag:
                    mfields.append(tag)
                if game:
                    mfields.append(f"G={game}")
                # R5b: mirror every PI candidate (counts unchanged); the
                # original row above keeps its PI verbatim (line passthrough).
                mpi = " ".join(f"{mirror_uci(u)}:{n}" for u, n in parse_pi(split_pi(line)))
                if mpi:
                    mfields.append(f"PI={mpi}")
                fout.write(" | ".join(mfields) + "\n")
                n += 1
            except Exception:
                mirror_bad += 1
                continue
    print(f"aug_policy {inp} -> {outp}: {n} lines, bad_in={bad} mirror_bad={mirror_bad}")


if __name__ == "__main__":
    main()
