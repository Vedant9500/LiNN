#!/usr/bin/env python3
"""Skill probes: mine/generate diagnostic sets for the four basics (isolated).

Sets (JSONL, chains-row format so train_depth can encode them directly):
  mate1  — mate-in-1, only-rank1-mates (mined from lichS0: mate_stm==1,
           exactly one mating move). Tests finishing.
  evade  — stm king in check (mined: python-chess is_check). Tests king safety
           / legal-evasion ranking.
  hang   — own piece hanging (threat plane-16 nonempty) with SF top-1 played
           from mined rows that keep material. Tests exchange pricing.
  kqk    — synthetic random KQK, SF-verified mate + distance (depth 30, few
           pieces = ms each). Tests the simplest won endgame.

Mining is free (no engine); only kqk needs SF (~100 queries).
Usage: python3 gen_probes.py /mnt/windows_d/lichess_data/lichS0.jsonl out/probes --n 200
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from threat import threat_planes_stm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chains")
    ap.add_argument("out_prefix")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--kqk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    import chess
    rng = random.Random(a.seed)
    mate1, evade, hang = [], [], []
    with open(a.chains) as f:
        for line in f:
            r = json.loads(line)
            ms = r["moves"]
            if len(mate1) < a.n and len(ms) >= 2 and ms[0].get("mate_stm") == 1 \
                    and all(m.get("mate_stm") != 1 for m in ms[1:3]):
                mate1.append(line)
                continue
            if len(evade) < a.n or len(hang) < a.n:
                try:
                    b = chess.Board(r["fen"])
                except Exception:
                    continue
                if len(evade) < a.n and b.is_check():
                    evade.append(line)
                    continue
                if len(hang) < a.n and threat_planes_stm(r["fen"])[4].sum() > 0:
                    hang.append(line)
            if len(mate1) >= a.n and len(evade) >= a.n and len(hang) >= a.n:
                break
    print(f"mined: mate1={len(mate1)} evade={len(evade)} hang={len(hang)}", flush=True)
    kqk = gen_kqk(a.kqk, rng) if a.kqk > 0 else []
    for name, rows in (("mate1", mate1), ("evade", evade), ("hang", hang), ("kqk", kqk)):
        with open(f"{a.out_prefix}-{name}.jsonl", "w") as f:
            f.writelines(rows)
        print(f"wrote {a.out_prefix}-{name}.jsonl ({len(rows)})", flush=True)


def gen_kqk(n, rng):
    """Random legal KQK (+stm), SF mate verify at depth 30. Returns chains rows
    with single-PV top1 (mate) — eval harness ranks top-1 only."""
    import chess
    sys.path.insert(0, os.path.join(HERE))
    from query_sf import SF
    sf = SF(multipv=1)
    rows, seen, guard = [], set(), 0
    while len(rows) < n and guard < n * 60:
        guard += 1
        wk = rng.randrange(64)
        bk = rng.randrange(64)
        q = rng.randrange(64)
        if len({wk, bk, q}) < 3:
            continue
        # kings not adjacent; not stalemate-ish trivially
        if max(abs(wk // 8 - bk // 8), abs(wk % 8 - bk % 8)) < 2:
            continue
        stm = "w" if rng.random() < 0.5 else "b"
        # force: white always owns the queen (our KQK); black to move allowed
        fen = f"{board_str(wk, bk, q, stm)}"
        if fen in seen:
            continue
        try:
            b = chess.Board(fen)
            if b.is_game_over():
                continue
            # Illegal if EITHER king is in check (SF crashes on these:
            # wrong-side-in-check is UB). Detect both sides directly.
            wk_sq = b.king(chess.WHITE)
            bk_sq = b.king(chess.BLACK)
            if b.is_attacked_by(chess.BLACK, wk_sq) or b.is_attacked_by(chess.WHITE, bk_sq):
                continue
        except Exception:
            continue
        try:
            ms = sf.query(fen, 30)
        except Exception:
            continue
        if not ms or ms[0]["mate_stm"] is None or ms[0]["mate_stm"] <= 0:
            continue  # white must be mating
        seen.add(fen)
        m = ms[0]
        rows.append(json.dumps({"fen": fen, "depth": 30, "moves": [{
            "rank": 1, "move": m["move"], "stm_cp": m["stm_cp"],
            "mate_stm": m["mate_stm"], "pv": m["pv"], "nodes": m["nodes"]}]}) + "\n")
    sf.close()
    print(f"kqk: {len(rows)} mating positions (guard {guard})", flush=True)
    return rows


def board_str(wk, bk, q, stm):
    import chess
    b = chess.Board.empty()
    b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    b.set_piece_at(q, chess.Piece(chess.QUEEN, chess.WHITE))
    b.turn = chess.WHITE if stm == "w" else chess.BLACK
    return b.fen()


if __name__ == "__main__":
    main()
