#!/usr/bin/env python3
"""Two-stage Stockfish DAgger miner for LiNN Mode-C game JSONLs.

Stage 1 (fast screen): 1-PV SF @ `screen_nodes` on model plies >= `min_ply`;
scores played move @ `screen_played_nodes` if != best, computing material-aware
win-probability regret `wp_gap` (matching `loss_v3.sf_wdl_from_cp`).

Stage 2 (deep label): only on mistakes (`wp_gap >= screen_wp_gap`) + sparse
good-play anchors:
  - `s` (the mistake position): MultiPV-5 @ `pv_nodes` + played move + tempting
    non-PV traps (captures/checks/queen-near-king) scored @ `neg_nodes`.
  - `s_after_bad` (board right after Flash's mistake): MultiPV-5 @ `pv_nodes`,
    preserving actual game outcome (`wdl_game`) to fix leaf value blindness.
  - `s_after_best` (board after SF best + SF reply): MultiPV-5 @ `pv_nodes`.

Splits deterministically by game ID hash (`holdout_pct`) so unseen-game holdout
evaluation has zero leakage. Output is `prep_v2_jsonl`-ready JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import random
import time
from collections import defaultdict

import chess

from gen_blunder_selfplay_v3 import SF_DEFAULT, SFWorker

MAT_WEIGHTS = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def board_material(board: chess.Board) -> int:
    total = 0
    for pt, w in MAT_WEIGHTS.items():
        if w:
            total += w * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
    return total


def cp_to_wp(stm_cp: int, material: int) -> float:
    """Exact Stockfish material-aware `W + 0.5*D` matching `loss_v3.sf_wdl_from_cp`."""
    if stm_cp > 4000:
        return 1.0
    if stm_cp < -4000:
        return 0.0
    m = min(78.0, max(17.0, float(material))) / 58.0
    a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212
    b = ((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711
    v = float(stm_cp) * (a / 100.0)
    w = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (v - a) / b))))
    l = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (-v - a) / b))))
    d = max(0.0, 1.0 - w - l)
    tot = max(1e-7, w + d + l)
    return (w + 0.5 * d) / tot


def enc_stm(cp_white: int | None, mate_white: int | None, turn_white: bool) -> int:
    if mate_white is not None:
        m = mate_white if turn_white else -mate_white
        mag = 29000 + (60 - min(abs(m), 60))
        return mag if m > 0 else -mag
    cp = cp_white if cp_white is not None else 0
    return cp if turn_white else -cp


def res_wdl_white(res: str) -> int:
    return {"1-0": 2, "0-1": 0, "1/2-1/2": 1}.get(res, 255)


def pick_tempting_negs(
    board: chess.Board,
    legals: list[chess.Move],
    pv_ucis: set[str],
    played_uci: str | None,
    n_extra: int,
    rng: random.Random,
) -> list[str]:
    """Sample non-PV negative moves, prioritizing captures, checks, and king-zone Q moves."""
    opp_king = board.king(not board.turn)
    tempting: list[str] = []
    other: list[str] = []
    for mv in legals:
        u = mv.uci()
        if u in pv_ucis or u == played_uci:
            continue
        is_q_near_k = False
        if opp_king is not None:
            pc = board.piece_at(mv.from_square)
            if pc is not None and pc.piece_type == chess.QUEEN:
                if chess.square_distance(mv.to_square, opp_king) <= 2:
                    is_q_near_k = True
        if board.is_capture(mv) or board.gives_check(mv) or mv.promotion is not None or is_q_near_k:
            tempting.append(u)
        else:
            other.append(u)
    rng.shuffle(tempting)
    rng.shuffle(other)
    picked = tempting[:n_extra]
    if len(picked) < n_extra:
        picked.extend(other[: n_extra - len(picked)])
    return picked


def _process_chunk(args):
    (
        games, sf_path, min_ply, screen_nodes, screen_played_nodes,
        pv_nodes, played_nodes, neg_nodes, screen_wp_gap, min_wp_gap,
        anchor_every, n_extra_negs, include_after_bad, include_after_best,
        holdout_pct, seed,
    ) = args
    rng = random.Random(seed)
    sf = SFWorker(sf_path)
    out_lines: list[str] = []
    stats = defaultdict(int)

    try:
        for g in games:
            gid = g["gid"]
            moves = g["moves"]
            res = g.get("res", "")
            model_white = bool(g["model_white"])
            wdl_w = res_wdl_white(res)
            if wdl_w == 255 or len(moves) <= min_ply + 2:
                continue

            is_holdout = (int(hashlib.md5(gid.encode()).hexdigest(), 16) % 100) < holdout_pct
            split = "holdout" if is_holdout else "train"

            b = chess.Board()
            rep = defaultdict(int)
            rep[b._transposition_key()] += 1
            total_plies = len(moves)
            states = []
            valid_game = True
            for ply, uci in enumerate(moves):
                tw = b.turn == chess.WHITE
                wdl_stm = wdl_w if tw else (2 - wdl_w)
                plies_left = min(254, total_plies - ply)
                rs = min(2, max(0, rep[b._transposition_key()] - 1))
                states.append((
                    b.fen(), tw, moves[:ply], uci, wdl_stm, plies_left, rs,
                    list(b.legal_moves), b.copy(), board_material(b),
                ))
                try:
                    b.push_uci(uci)
                except ValueError:
                    valid_game = False
                    break
                rep[b._transposition_key()] += 1
            if not valid_game:
                continue

            good_plies = []
            mistakes = []  # (ply, wp_gap, regret_cp)

            for ply, st in enumerate(states):
                if ply < min_ply:
                    continue
                fen, tw, hist, played, wdl_stm, pl, rs, legals, bd, mat = st
                if tw != model_white or len(legals) < 2:
                    continue

                pvs1 = sf.multipv(hist, multipv=1, nodes=screen_nodes, turn_white=tw)
                if not pvs1:
                    continue
                best_uci = pvs1[0]["first"]
                if played == best_uci:
                    good_plies.append(ply)
                    continue

                best_cp = enc_stm(pvs1[0]["cp"], pvs1[0]["mate"], tw)
                played_cp = sf.score_move(hist, played, nodes=screen_played_nodes, turn_white=tw)
                if played_cp is None:
                    continue
                wp_best = cp_to_wp(best_cp, mat)
                wp_played = cp_to_wp(played_cp, mat)
                wp_gap = wp_best - wp_played
                regret_cp = best_cp - played_cp
                missed_mate = (pvs1[0]["mate"] is not None and best_cp > 0 and played_cp < 29000)

                if wp_gap >= screen_wp_gap or (missed_mate and regret_cp >= 150):
                    mistakes.append((ply, wp_gap, regret_cp))
                elif wp_gap < 0.03:
                    good_plies.append(ply)

            def emit_row(
                fen: str, pvs: list[dict], negs: list[list], wdl: int, pl: int, rs: int,
                source_id: int, kind: str, ply: int, wp_gap: float | None, regret_cp: int | None,
                played_uci: str | None = None,
            ):
                # Deduplicate any stale MultiPV lines sharing the same first move.
                seen_first: set[str] = set()
                clean_pvs = []
                for p in pvs:
                    u = p.get("first", "")
                    if u and u not in seen_first:
                        seen_first.add(u)
                        clean_pvs.append(p)
                stats[f"{split}:{kind}"] += 1
                out_lines.append(json.dumps({
                    "fen": fen,
                    "pvs": clean_pvs,
                    "hard_negs": negs,
                    "wdl_game": wdl,
                    "plies_left": pl,
                    "rep_state": rs,
                    "source_id": source_id,
                    "_gid": gid,
                    "_ply": ply,
                    "_kind": kind,
                    "_split": split,
                    "_played": played_uci,
                    "_wp_gap": round(wp_gap, 4) if wp_gap is not None else None,
                    "_regret": regret_cp,
                }))

            # Deep-label confirmed mistakes + their before/after successors
            for ply, _s_gap, _s_reg in mistakes:
                fen, tw, hist, played, wdl_stm, pl, rs, legals, bd, mat = states[ply]
                pvs = sf.multipv(hist, multipv=5, nodes=pv_nodes, turn_white=tw)
                if not pvs:
                    continue
                pv_map = {p["first"]: enc_stm(p["cp"], p["mate"], tw) for p in pvs}
                best_cp = enc_stm(pvs[0]["cp"], pvs[0]["mate"], tw)
                played_cp = pv_map.get(played)
                if played_cp is None:
                    played_cp = sf.score_move(hist, played, nodes=played_nodes, turn_white=tw)
                if played_cp is None:
                    continue

                wp_best = cp_to_wp(best_cp, mat)
                wp_played = cp_to_wp(played_cp, mat)
                wp_gap = wp_best - wp_played
                regret_cp = best_cp - played_cp
                missed_mate = (pvs[0]["mate"] is not None and best_cp > 0 and played_cp < 29000)

                if wp_gap < min_wp_gap and not (missed_mate and regret_cp >= 150):
                    continue

                pv_ucis = {p["first"] for p in pvs}
                negs: list[list] = []
                if played not in pv_ucis:
                    negs.append([played, int(max(-30000, min(30000, played_cp)))])
                for nuci in pick_tempting_negs(bd, legals, pv_ucis, played, n_extra_negs, rng):
                    sc = sf.score_move(hist, nuci, nodes=neg_nodes, turn_white=tw)
                    if sc is not None:
                        negs.append([nuci, int(max(-30000, min(30000, sc)))])

                emit_row(fen, pvs, negs, wdl_stm, pl, rs, 3, "mistake", ply, wp_gap, regret_cp, played_uci=played)

                # Child 1: exact board Flash walked into (`s_after_bad`)
                if include_after_bad and ply + 1 < len(states):
                    fen_ab, tw_ab, hist_ab, _pl_ab, wdl_ab, pl_ab, rs_ab, legals_ab, bd_ab, _mat_ab = states[ply + 1]
                    if len(legals_ab) >= 1 and not bd_ab.is_game_over():
                        pvs_ab = sf.multipv(hist_ab, multipv=5, nodes=pv_nodes, turn_white=tw_ab)
                        if pvs_ab:
                            pv_u_ab = {p["first"] for p in pvs_ab}
                            negs_ab = []
                            for nuci in pick_tempting_negs(bd_ab, legals_ab, pv_u_ab, None, 2, rng):
                                sc = sf.score_move(hist_ab, nuci, nodes=neg_nodes, turn_white=tw_ab)
                                if sc is not None:
                                    negs_ab.append([nuci, int(max(-30000, min(30000, sc)))])
                            emit_row(fen_ab, pvs_ab, negs_ab, wdl_ab, pl_ab, rs_ab, 5, "after_bad", ply + 1, wp_gap, regret_cp)

                # Child 2: counterfactual board after SF best + SF reply (`s_after_best`)
                if include_after_best:
                    b2 = bd.copy()
                    hist2 = list(hist)
                    try:
                        b2.push_uci(pvs[0]["first"])
                        hist2.append(pvs[0]["first"])
                        if pvs[0].get("second"):
                            b2.push_uci(pvs[0]["second"])
                            hist2.append(pvs[0]["second"])
                    except ValueError:
                        b2 = None
                    if b2 is not None and not b2.is_game_over() and len(list(b2.legal_moves)) >= 1:
                        tw2 = b2.turn == chess.WHITE
                        pvs2 = sf.multipv(hist2, multipv=5, nodes=pv_nodes, turn_white=tw2)
                        if pvs2:
                            emit_row(b2.fen(), pvs2, [], 255, 255, 0, 4, "after_best", ply, wp_gap, regret_cp)

            # Sparse good-play anchors from the same games
            if anchor_every > 0:
                for idx, ply in enumerate(good_plies):
                    if idx % anchor_every != 0:
                        continue
                    fen, tw, hist, played, wdl_stm, pl, rs, legals, bd, _mat = states[ply]
                    pvs = sf.multipv(hist, multipv=5, nodes=pv_nodes, turn_white=tw)
                    if not pvs:
                        continue
                    pv_ucis = {p["first"] for p in pvs}
                    negs = []
                    for nuci in pick_tempting_negs(bd, legals, pv_ucis, played, 2, rng):
                        sc = sf.score_move(hist, nuci, nodes=neg_nodes, turn_white=tw)
                        if sc is not None:
                            negs.append([nuci, int(max(-30000, min(30000, sc)))])
                    emit_row(fen, pvs, negs, wdl_stm, pl, rs, 2, "anchor", ply, 0.0, 0)
    finally:
        sf.close()
    return out_lines, dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sf", default=SF_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--screen-nodes", type=int, default=8000)
    ap.add_argument("--screen-played-nodes", type=int, default=4000)
    ap.add_argument("--pv-nodes", type=int, default=40000)
    ap.add_argument("--played-nodes", type=int, default=25000)
    ap.add_argument("--neg-nodes", type=int, default=20000)
    ap.add_argument("--screen-wp-gap", type=float, default=0.06)
    ap.add_argument("--min-wp-gap", type=float, default=0.10)
    ap.add_argument("--anchor-every", type=int, default=12)
    ap.add_argument("--n-extra-negs", type=int, default=3)
    ap.add_argument("--no-after-bad", action="store_true")
    ap.add_argument("--no-after-best", action="store_true")
    ap.add_argument("--holdout-pct", type=int, default=20)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)

    games = []
    for p in args.inputs:
        tag = os.path.basename(p).replace(".jsonl", "")
        with open(p) as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                g = json.loads(line)
                games.append({
                    "gid": f"{tag}:{i}",
                    "moves": g["moves"],
                    "res": g.get("res", ""),
                    "model_white": bool(g["model_white"]),
                })
    if args.max_games > 0:
        games = games[: args.max_games]

    print(
        f"mine_dagger_v4: games={len(games)} workers={args.workers} "
        f"screen={args.screen_nodes}/{args.screen_played_nodes} "
        f"deep={args.pv_nodes}/{args.played_nodes}/{args.neg_nodes} "
        f"wp_gap>={args.min_wp_gap} holdout={args.holdout_pct}%",
        flush=True,
    )

    # Small batches give smooth progress updates across workers.
    batch_sz = max(1, min(32, (len(games) + args.workers * 4 - 1) // (args.workers * 4)))
    chunks = [games[i:i + batch_sz] for i in range(0, len(games), batch_sz)]
    tasks = [
        (
            ch, args.sf, args.min_ply, args.screen_nodes, args.screen_played_nodes,
            args.pv_nodes, args.played_nodes, args.neg_nodes, args.screen_wp_gap,
            args.min_wp_gap, args.anchor_every, args.n_extra_negs,
            not args.no_after_bad, not args.no_after_best, args.holdout_pct,
            args.seed + i,
        )
        for i, ch in enumerate(chunks)
    ]

    train_path = os.path.join(args.out_dir, "train.jsonl")
    holdout_path = os.path.join(args.out_dir, "holdout.jsonl")
    tot_stats: dict[str, int] = defaultdict(int)
    t0 = time.time()
    done_games = 0

    with mp.Pool(args.workers) as pool, open(train_path, "w") as f_tr, open(holdout_path, "w") as f_ho:
        for idx, (lines, st) in enumerate(pool.imap_unordered(_process_chunk, tasks)):
            for l in lines:
                if '"_split": "holdout"' in l:
                    f_ho.write(l + "\n")
                else:
                    f_tr.write(l + "\n")
            for k, v in st.items():
                tot_stats[k] += v
            done_games += len(chunks[idx]) if idx < len(chunks) else 0
            if (idx + 1) % max(1, len(tasks) // 10) == 0 or (idx + 1) == len(tasks):
                el = time.time() - t0
                n_tr = sum(v for k, v in tot_stats.items() if k.startswith("train:"))
                n_ho = sum(v for k, v in tot_stats.items() if k.startswith("holdout:"))
                print(
                    f"progress chunk {idx+1}/{len(tasks)} elapsed={el:.0f}s "
                    f"train={n_tr} holdout={n_ho} | {dict(sorted(tot_stats.items()))}",
                    flush=True,
                )

    print(f"DONE in {time.time() - t0:.1f}s -> {train_path}, {holdout_path}", flush=True)


if __name__ == "__main__":
    main()
