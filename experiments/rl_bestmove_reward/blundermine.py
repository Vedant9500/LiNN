#!/usr/bin/env python3
"""Blundermine tournament PGNs for delta-ranked miss rows (R5c).

EXPERIMENT-LOCAL PATCHED COPY of training/blundermine.py for the
rl_bestmove_reward experiment (all experiment work stays in this dir;
training/ is only imported read-only, never edited). Diff vs upstream:
 1. stm_cp cp-branch converted to the white frame (the fix — see below).
 2. sys.path also gains <repo>/training so `from rescore import SF` resolves.
Everything else (sampling, quotas, mate leaderboard, row format) identical,
so output remains a drop-in for `league.py retrain --blunders`.

For every game: SF-score each sampled position BEFORE and AFTER the played
move; blunder delta = cp_before - cp_after (WHITE-relative), in pawns. Rank all rows by
delta; the top-N worst blunders become teacher rows with the SF best move +
cp (identical row shape to rescore.py sf12 output: RESULT untouched (R4),
TAG=sf12, PI one-hot on teacher move).

Sampling mirrors pgn_to_rows.py (every-2nd ply from ply>=8) so emitted rows
join the retrain stream naturally. MATE POSITIONS ARE NEVER SKIPPED: sampling
is by fullmove (both halfmoves of a sampled fullmove are scored), because the
G2 lesson showed a mate-in-2 evaporating — the losing move sat on an odd ply
and the every-2nd-ply sampler walked past both the crime and the punishment.
Quotas (TWO leaderboards — cp-decay shuffles drown mate-threats on one):
--top-n (default 2000) worst cp-decay rows above --min-delta (default 2.0
pawns) PLUS --mate-quota (default 500) rows where the mover allowed a forced
mate not already on the board, ranked by mate distance (mate-in-1 first).
A row qualifying on both counts is emitted once (mate-quota priority).

Usage: python3 blundermine.py IN.pgn[...] OUT.txt [--sf PATH] [--depth 12]
        [--top-n 2000] [--min-delta 2.0] [--mate-quota 500]
        [--every 2] [--min-ply 8] [--threads 2]
"""
import glob
import os
import re
import sys

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))  # read-only: rescore.SF
from rescore import SF

DEF_SF = os.path.expanduser("~/lily-data/stockfish/stockfish-linux-x86-64-universal")
MATE_CP = 1500.0


def stm_cp(fen_s, kind, val, turn_white):
    """SF score -> numeric cp, WHITE-relative (positive = white edge).

    SF prints cp SIDE-TO-MOVE-relative (bench 2026-09-23: identical eval
    flips sign with turn — startpos +31 wtm vs -32 after 1.e4 btm; same
    for mate winner-relative "mate +2" = the mating side wins in 2).
    cp therefore needs the stm->white negation when black is to move
    (same conversion as rescore.py:186). The old code returned the raw
    value as if white-relative, which made `raw = c_before - c_next` a
    SUM (mover_adv + mover_adv_after) instead of a drop: real swing
    blunders (queen-hang: -8.7) scored below min-delta and were missed,
    while consolidations and even good moves (1.e4: +0.63) ranked as
    "blunders". Mate branch was and is correct (white-frame already).
    """
    if kind == "mate":
        import chess as _ch
        white_mates = (val > 0) == (" w " in fen_s)
        return MATE_CP if white_mates else -MATE_CP
    return float(val) if turn_white else -float(val)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    inps, outp = args[:-1], args[-1]
    files = [f for pat in inps for f in sorted(glob.glob(pat)) or [pat]]
    depth, top_n, min_delta, every, min_ply = 12, 2000, 2.0, 2, 8
    mate_quota, threads, sfp = 500, 2, DEF_SF
    for t in sys.argv[1:]:
        if t.startswith("--depth="):
            depth = int(t.split("=", 1)[1])
        elif t.startswith("--top-n="):
            top_n = int(t.split("=", 1)[1])
        elif t.startswith("--mate-quota="):
            mate_quota = int(t.split("=", 1)[1])
        elif t.startswith("--min-delta="):
            min_delta = float(t.split("=", 1)[1])
        elif t.startswith("--every="):
            every = int(t.split("=", 1)[1])
        elif t.startswith("--min-ply="):
            min_ply = int(t.split("=", 1)[1])
        elif t.startswith("--threads="):
            threads = int(t.split("=", 1)[1])
        elif t.startswith("--sf="):
            sfp = t.split("=", 1)[1]
    sf = SF(sfp, threads)
    scored_all = []  # (delta, fen, teacher, cp_white, game_result, gid)
    games = drops = qn = 0
    # Position cache: the after-position of one row is the before-position
    # of the next (same game, consecutive sampled plies). SF-scoring it once
    # halves queries. CACHE KEY INCLUDES THE SEARCHER: SF at fixed depth is
    # deterministic per FEN, but the before-query and after-query of the SAME
    # row can consume different cache entries across rows (after51 cached via
    # row51's after-query vs row52's before-query must agree) — keying on FEN
    # alone is exactly what guarantees that agreement.
    cache = {}
    def score(fen_s):
        if fen_s not in cache:
            best, cp, n = sf.query(fen_s, depth)
            cache[fen_s] = (best, cp, n)
        return cache[fen_s]
    try:
        for path in files:
            with open(path, errors="ignore") as fh:
                while True:
                    try:
                        import chess.pgn
                        game = chess.pgn.read_game(fh)
                    except Exception:
                        drops += 1
                        break
                    if game is None:
                        break
                    games += 1
                    res = game.headers.get("Result", "1/2-1/2")
                    gid = (game.headers.get("Gen", "G?").replace(" ", "") + "-"
                           + game.headers.get("Seed", str(games)).replace(" ", ""))
                    board = game.board()
                    # Two-pass per game. Pass 1 collects sampled plies;
                    # pass 2 scores them with the game-continuation delta:
                    # after-score of row k = negated before-score of row k+1
                    # (same continuum — after51 IS before52, one SF call, no
                    # best-defense/best-attack disagreement). Last sampled row
                    # has no continuation: SF best-defense. G2 lesson: scoring
                    # before/after independently collapsed mate deltas (both
                    # sides of 26.Bxh8?? read "mating for stm", negating to 0).
                    sampled = []
                    ply = 0
                    for node in game.mainline():
                        fen_before = board.fen()
                        mv = node.move
                        try:
                            board.push(mv)
                        except Exception:
                            drops += 1
                            break
                        ply += 1
                        # Fullmove sampling: BOTH halfmoves of a sampled
                        # fullmove are scored. Halfmove sampling walks past
                        # mates (G2: 26.Bxh8?? odd ply skipped, 26...Bc4 even
                        # ply scored AFTER the reply — crime and punishment
                        # both invisible). Cost ~2x SF queries, still ~5min.
                        fullmove = (ply + 1) // 2
                        if fullmove < (min_ply + 1) // 2 or (fullmove % every != 0):
                            continue
                        sampled.append((fen_before, mv.uci(), board.fen()))
                    if not sampled:
                        continue
                    before = []
                    try:
                        for fen_b, _, _ in sampled:
                            bq = chess.Board(fen_b)
                            best, cp, n = score(fen_b)
                            qn += n
                            assert chess.Move.from_uci(best) in bq.legal_moves
                            before.append((best, cp))
                        last_after = score(sampled[-1][2])
                        qn += last_after[2]
                        after = [before[k + 1] for k in range(len(sampled) - 1)] + [last_after[:2]]
                    except Exception:
                        drops += len(sampled)
                        continue
                    for k, (fen_b, mv_uci, fen_a) in enumerate(sampled):
                        b0 = chess.Board(fen_b)
                        best, cp = before[k]
                        c_before = stm_cp(fen_b, *cp, b0.turn == chess.WHITE)
                        (nbest, ncp) = after[k]
                        b1 = chess.Board(fen_a)
                        # Continuation delta, all WHITE-relative (positive =
                        # white edge): delta = white_before - white_after, no
                        # per-side negation anywhere.
                        # SIGNED by mover: white's blunders read positive,
                        # black's negative — flip so the RANKING is
                        # mover-agnostic (2026-09-16: e6c4 allowing mate-in-2
                        # ranked -7.2 and missed top-200; the lesson "don't
                        # allow mate" is color-blind).
                        c_next = stm_cp(fen_a, *(ncp if ncp else ("cp", 0)),
                                        b1.turn == chess.WHITE)
                        raw = (c_before - c_next) / 100.0
                        delta = raw if b0.turn == chess.WHITE else -raw
                        # Mate-threat flag: the mover's move allows a forced
                        # mate not already on the board. SF mate announces are
                        # winner-relative ("mate +2" = mating side wins in 2):
                        # the AFTER query is opponent-stm, so mate+ there =
                        # the opponent mates. Ranked on a SEPARATE leaderboard
                        # (mate distance, closest first) — cp-decay shuffles
                        # drown mate-threats 150-to-7 on one list (G2: Bd2/Qc1
                        # mate-in-2 missed top-2000 at delta 6.8).
                        om, ov = ncp if ncp else ("cp", 0)
                        sm, sv = cp if cp else ("cp", 0)
                        mate_threat = (om == "mate" and ov > 0 and
                                       not (sm == "mate" and sv < 0))
                        mate_dist = abs(ov) if mate_threat else None
                        if delta >= min_delta:
                            r = {"1-0": "1.0", "0-1": "0.0"}.get(res, "0.5")
                            scored_all.append((delta, fen_b, best,
                                               round(c_before), r, gid,
                                               mate_threat, mate_dist))
    finally:
        sf.close()
    # TWO leaderboards: worst cp-decay (top_n) + closest mate-threats
    # (mate_quota). A row on both is emitted once (mate priority — the
    # teacher move + cp are identical either way).
    scored_all.sort(key=lambda t: -t[0])
    keep_decay = [t for t in scored_all if t[0] >= min_delta][:top_n]
    mates = sorted([t for t in scored_all if t[6]],
                   key=lambda t: (t[7], -t[0]))[:mate_quota]
    mate_fens = {t[1] for t in mates}
    keep = mates + [t for t in keep_decay if t[1] not in mate_fens]
    with open(outp, "w") as f:
        for delta, fen, best, cpw, r, gid, _mt, _md in keep:
            f.write(f"{fen} | {best} | {cpw} | {r} | sf12blunder | "
                    f"G={gid} | PI={best}:1\n")
    if keep:
        import statistics
        print(f"blundermine {[os.path.basename(p) for p in files]} -> {outp}: "
              f"games={games} scored={len(scored_all)} "
              f"decay={len([t for t in keep if t[1] not in mate_fens])} "
              f"mates={len(mates)} kept={len(keep)} "
              f"delta_max={keep[0][0]:.1f} delta_med="
              f"{statistics.median(d[0] for d in keep):.1f} "
              f"sf_nodes={qn} drops={drops}")
    else:
        print(f"blundermine: games={games} scored=0 above {min_delta} — "
              f"nothing to teach (drops={drops})")


if __name__ == "__main__":
    main()
