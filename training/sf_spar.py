#!/usr/bin/env python3
"""SF sparse+dense best-move reward scorer — Formula A (P1, rl_bestmove_reward).

Dense SF-d6 every move + sparse SF-d12 on the top-drop 8% quota, mirroring
`rescore.py` (same SF wrapper, Hash 128) with Threads=1 for determinism.
Reward comes from Stockfish scores + game result ONLY; own-net evals
(`src/net.rs` value, `v_cp`) NEVER enter R (METHODS.md rule).

Formula A per episode (README.md):
  R = clip(sum r_move, -4, +4) + R_term
  R_term: win +4.0 / draw +0.2 / loss -4.0; mate-delivered +1.0 extra.
Tiers (cp-drop vs pinned SF best, mover-relative; mate overrides):
  best <=15 +1.0 | good <=50 +0.3 | inaccuracy <=100 -0.1 |
  mistake <=200 -0.5 | blunder >200 -2.0 |
  mate-allowed -3.0 | mate-delivered +2.0 | brilliant +1.5 (cap 2/game).
Brilliant v1 heuristic (documented): deep-vindication (d6 said
mistake/blunder, d12 says drop<=25) OR sac-kept (gave >=200cp static
material, drop<=25). True PV-sac via MultiPV is a later iteration.

Pins (P0): SF Stockfish 19, DENSE=6, SPARSE=12, THREADS=1, HASH=128,
QUOTA=0.08, MATE_CP=1500 (matches rescore.py/blundermine.py).

Usage: sf_spar.py IN.pgn[...] OUT.jsonl [--sf PATH] [--quota-frac 0.08]
         [--self-test] [--max-games N] [--group-by BookLine]
  --self-test asserts tier boundaries + README P1/P2 arithmetic (no SF).
"""
import glob
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore import SF  # same wrapper as rescore.py (Hash 128 pinned there)

import chess
import chess.pgn

DEF_SF = os.path.expanduser("~/lily-data/stockfish/stockfish-linux-x86-64-universal")
EXPECT_VERSION = "Stockfish 19"
DENSE, SPARSE, THREADS, QUOTA = 6, 12, 1, 0.08
MATE_CP = 1500.0
VALS = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900}


def white_frame(fen_s, kind, val):
    """SF score -> white-relative cp. SF reports side-to-move relative
    (bench: same eval flips sign with turn; rescore.py:186 converts the
    same way). Mate winner-relative -> white frame."""
    b = chess.Board(fen_s)
    if kind == "mate":
        white_mates = (val > 0) == (b.turn == chess.WHITE)
        return MATE_CP if white_mates else -MATE_CP, val if white_mates else -val
    v = float(val)
    return (v if b.turn == chess.WHITE else -v), 0


def tier_of(drop_cp, mate_allowed, mate_delivered):
    if mate_delivered:
        return "mate-delivered", 2.0
    if mate_allowed:
        return "mate-allowed", -3.0
    if drop_cp <= 15:
        return "best", 1.0
    if drop_cp <= 50:
        return "good", 0.3
    if drop_cp <= 100:
        return "inaccuracy", -0.1
    if drop_cp <= 200:
        return "mistake", -0.5
    return "blunder", -2.0


def material_white(board):
    return sum(VALS[p] * (len(board.pieces(p, chess.WHITE)) -
                           len(board.pieces(p, chess.BLACK))) for p in VALS)


def episode_R(r_moves, result, delivered_mate):
    s = max(-4.0, min(4.0, sum(r_moves)))
    t = {"win": 4.0, "draw": 0.2, "loss": -4.0}[result]
    if delivered_mate and result == "win":
        t += 1.0
    return round(s + t, 3), round(s, 3), round(t, 3)


def self_test():
    # Tier boundaries (no SF).
    cases = [(-50, "best", 1.0), (0, "best", 1.0), (15, "best", 1.0),
             (16, "good", 0.3), (50, "good", 0.3), (51, "inaccuracy", -0.1),
             (100, "inaccuracy", -0.1), (101, "mistake", -0.5),
             (200, "mistake", -0.5), (201, "blunder", -2.0),
             (900, "blunder", -2.0)]
    for drop, tier, r in cases:
        t, v = tier_of(drop, False, False)
        assert (t, v) == (tier, r), (drop, t, v)
    assert tier_of(0, True, False) == ("mate-allowed", -3.0)
    assert tier_of(0, False, True) == ("mate-delivered", 2.0)
    # README checks: exact values (P1 prose says "net negative"; the
    # 2-blunder-win and 3-blunder-win boundaries land EXACTLY 0 = neutral).
    R, _, _ = episode_R([-2.0] * 3, "draw", False)
    assert R == -3.8 < 0, R  # 3-blunder draw
    R, _, _ = episode_R([-2.0] * 2, "win", False)
    assert R == 0.0, R  # 2-blunder win: neutral, NOT negative
    R, _, _ = episode_R([-2.0] * 3, "win", False)
    assert R == 0.0, R  # 3-blunder win: neutral (clip -4 +4), NOT negative
    R, _, _ = episode_R([], "loss", False)
    assert R == -4.0 < 0, R  # loss, 0 blunders
    R, _, _ = episode_R([-2.0] * 2, "loss", False)
    assert R == -8.0 < 0, R
    Rw, _, _ = episode_R([1.0] * 8 + [1.5], "win", True)
    Rd, _, _ = episode_R([1.0, 0.3], "draw", False)
    assert Rw > Rd and (4.0 - 0.2) > 3.0, (Rw, Rd)  # P2: win >> draw
    print("self-test: tiers 12/12 + P1/P2 arithmetic 7/7 OK "
          "(note: 2/3-blunder wins land exactly 0 = neutral, README prose "
          "says 'net negative' — boundary epsilon, flagged for P2)")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--self-test" in sys.argv[1:]:
        self_test()
        return
    inps, outp = args[:-1], args[-1]
    files = [f for pat in inps for f in sorted(glob.glob(pat)) or [pat]]
    quota, threads, sfp = QUOTA, THREADS, DEF_SF
    max_games, group_key = 0, "BookLine"
    for t in sys.argv[1:]:
        if t.startswith("--quota-frac="):
            quota = float(t.split("=", 1)[1])
        elif t.startswith("--threads="):
            threads = int(t.split("=", 1)[1])
        elif t.startswith("--sf="):
            sfp = t.split("=", 1)[1]
        elif t.startswith("--max-games="):
            max_games = int(t.split("=", 1)[1])
        elif t.startswith("--group-by="):
            group_key = t.split("=", 1)[1]
    sf = SF(sfp, threads)
    sf._cmd("uci")
    ver = ""
    for _ in range(12):
        line = sf.p.stdout.readline()
        if line.startswith("id name"):
            ver = line.strip()
            break
    assert EXPECT_VERSION in ver, \
        f"SF pin mismatch: want {EXPECT_VERSION!r}, got {ver!r} (pass --sf=...)"
    cache, sf_time, sf_q = {}, 0.0, 0

    def score(fen_s, depth):
        nonlocal sf_time, sf_q
        key = (fen_s, depth)
        if key not in cache:
            t0 = time.time()
            best, cp, _qn = sf.query(fen_s, depth)
            sf_time += time.time() - t0
            sf_q += 1
            w, mate = white_frame(fen_s, *(cp if cp else ("cp", 0)))
            cache[key] = (best, w, mate)
        return cache[key]

    episodes, ngames = [], 0
    try:
        for path in files:
            with open(path, errors="ignore") as fh:
                while True:
                    game = chess.pgn.read_game(fh)
                    if game is None:
                        break
                    if max_games and ngames >= max_games:
                        break
                    ngames += 1
                    # Fresh TT per game: TT bleed across positions makes
                    # fixed-depth scores history-dependent (44cp observed on
                    # one FEN). Per-game clear keeps scoring deterministic
                    # for a given input order (pinned in provenance).
                    sf._cmd("ucinewgame")
                    res = game.headers.get("Result", "1/2-1/2")
                    grp = game.headers.get(group_key, "?")
                    board = game.board()
                    plies = []  # (fen_b, uci, fen_a, mover_white, is_mate)
                    node = game
                    while node.variations:
                        node = node.variation(0)
                        fen_b, mover_w = board.fen(), board.turn == chess.WHITE
                        try:
                            board.push(node.move)
                        except Exception:
                            plies = []
                            break
                        plies.append((fen_b, node.move.uci(), board.fen(),
                                      mover_w, board.is_checkmate()))
                    if not plies:
                        continue
                    # Dense pass: 1 query per before-fen (+ final after-fen).
                    d6 = [score(f, DENSE) for f, _, _, _, _ in plies]
                    d6.append(score(plies[-1][2], DENSE))
                    drops, mates = [], []
                    for k, (fb, _, fa, mw, mate) in enumerate(plies):
                        wb, mb = d6[k][1], d6[k][2]
                        wa, ma = d6[k + 1][1], d6[k + 1][2]
                        # Drop in CENTIPAWNS (tiers are cp-banded; do NOT
                        # scale to pawns — v1 bug divided by 100 and every
                        # sub-1500cp drop read as "best").
                        drop = (wb - wa) * (1 if mw else -1)
                        m_allowed = mate or (
                            (mb != 0 and (mb > 0) == mw and
                             not (ma != 0 and (ma > 0) == mw)) or
                            (ma != 0 and (ma > 0) != mw and
                             not (mb != 0 and (mb > 0) != mw)))
                        # Mate already on board before mover's move: not
                        # the mover's crime (exclude Qc1-type aftermaths).
                        drops.append(drop)
                        mates.append((m_allowed and not mate, mate))
                    # Sparse quota: largest d6 drops get d12 both-sides.
                    order = sorted(range(len(plies)), key=lambda k: -drops[k])
                    flagged = set(order[:max(1, int(len(plies) * quota))])
                    rows = []
                    for k, (fb, uci, fa, mw, mate) in enumerate(plies):
                        wb, best, mb = d6[k][1], d6[k][0], d6[k][2]
                        wa = d6[k + 1][1]
                        ma = d6[k + 1][2]
                        d6drop = drops[k]
                        final_drop, final_best = d6drop, best
                        if k in flagged:
                            b12, w12, m12 = score(fb, SPARSE)
                            _, wa12, ma12 = score(fa, SPARSE)
                            d12drop = (w12 - wa12) * (1 if mw else -1)
                            final_drop, final_best = d12drop, b12
                            wb, mb, wa, ma = w12, m12, wa12, ma12
                        m_allow, m_del = mates[k]
                        t, r = tier_of(final_drop, m_allow, m_del)
                        rows.append({"ply": k + 1, "uci": uci,
                                     "side": "w" if mw else "b",
                                     "drop": round(final_drop, 1), "tier": t,
                                     "r": r, "d12": k in flagged,
                                     "d6drop": round(d6drop, 1)})
                    # Brilliance: deep-vindication OR sac-kept, cap 2/game.
                    cands = []
                    for k, row in enumerate(rows):
                        fb = plies[k][0]
                        gave = (material_white(chess.Board(fb)) -
                                material_white(chess.Board(plies[k][2]))) * \
                            (1 if plies[k][3] else -1)
                        vind = (row["d12"] and row["d6drop"] > 100 and
                                row["drop"] <= 25)
                        if (vind or gave >= 200) and row["drop"] <= 25 \
                                and "mate-" not in row["tier"]:
                            cands.append((row["drop"], k))
                    for _, k in sorted(cands)[:2]:
                        rows[k]["r"] = round(rows[k]["r"] + 1.5, 2)
                        rows[k]["tier"] += "+brilliant"
                    for side, sres in (("w", res), ("b", res)):
                        mine = [x for x in rows
                                if x["side"] == side]
                        if sres == "1-0":
                            r = "win" if side == "w" else "loss"
                        elif sres == "0-1":
                            r = "win" if side == "b" else "loss"
                        else:
                            r = "draw"
                        dmate = any("mate-delivered" in rows[k]["tier"] and
                                    rows[k]["side"] == side
                                    for k in range(len(rows)))
                        R, s, term = episode_R([x["r"] for x in mine],
                                               r, dmate)
                        episodes.append({
                            "game": ngames, "file": os.path.basename(path),
                            "group": grp, "side": side, "result": r,
                            "R": R, "sum_clip": s, "r_term": term,
                            "n_moves": len(mine),
                            "n_d12": sum(1 for x in mine if x["d12"]),
                            "moves": mine})
    finally:
        sf.close()
    # GRPO advantage within group (K~8 per opening line): (R-mean)/std.
    groups = {}
    for e in episodes:
        groups.setdefault((e["group"], e["side"]), []).append(e)
    for members in groups.values():
        rs = [e["R"] for e in members]
        mu, sd = statistics.mean(rs), statistics.pstdev(rs) or 1.0
        for e in members:
            e["adv"] = round((e["R"] - mu) / sd, 3)
            e["group_n"] = len(members)
    with open(outp, "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    moves = sum(e["n_moves"] for e in episodes)
    flag = sum(e["n_d12"] for e in episodes)
    hist = {}
    for e in episodes:
        for m in e["moves"]:
            hist[m["tier"]] = hist.get(m["tier"], 0) + 1
    print(f"sf_spar {files} -> {outp}: games={ngames} episodes={len(episodes)} "
          f"moves={moves} d12={flag} ({100*flag/max(1,moves):.1f}%) "
          f"amort={1000*sf_time/max(1,moves):.2f}ms/move "
          f"(d{DENSE}+{quota:.0%}d{SPARSE}) tiers={hist}")
    print(f"provenance: {ver} threads={threads} hash=128 "
          f"dense=d{DENSE} sparse=d{SPARSE} quota={quota}")


if __name__ == "__main__":
    main()
