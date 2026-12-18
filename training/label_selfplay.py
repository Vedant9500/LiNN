"""Label a searchless self-play corpus for prep_v2_jsonl, keeping game and ply IDs."""

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import shutil
import time
from collections import Counter
from multiprocessing.util import Finalize
from pathlib import Path

import chess
from gen_blunder_selfplay import SF_DEFAULT, SFWorker
from mine_dagger import board_material, cp_to_wp, res_wdl_white
from pawn_board import encode_fen


def canonical_key(fen):
    pieces, castle, ep, _ = encode_fen(fen)
    key = pieces.tobytes()
    if not castle and not ep:
        key = min(key, pieces.reshape(8, 8)[:, ::-1].tobytes())
    return key + bytes((castle, ep))


def stm_score(pv, white):
    """Same mate distance and point of view as prep_v2::encode_stm_score."""
    sign = 1 if white else -1
    if pv["mate"] is None:
        return max(-29000, min(29000, sign * pv["cp"]))
    mate = sign * pv["mate"]
    if not mate:
        raise ValueError("mate 0 on a live board")
    plies = min(98, 2 * abs(mate) - int(mate > 0))
    return (30000 - plies) * (1 if mate > 0 else -1)


def init_worker(path):
    global sf
    sf = SFWorker(path, hash_mb=4)
    Finalize(sf, sf.close, exitpriority=1)


def analyze(history, played, white, count, material, nodes):
    sf._cmd("ucinewgame")
    pvs = sf.multipv(history, count, nodes, white, complete=True)
    if not pvs:
        raise RuntimeError(f"no complete Stockfish iteration at {history}")
    scores = {pv["first"]: stm_score(pv, white) for pv in pvs}
    negs = []
    if played not in scores:
        forced = sf.multipv(
            history, 1, nodes // 2, white, only_move=played, complete=True
        )
        if not forced or forced[0]["first"] != played:
            raise RuntimeError(f"unscored played move {played} at {history}")
        score = stm_score(forced[0], white)
        # A deeper forced line may refute the original ordering. Never mark
        # it as a negative when it competes with a scored PV.
        if score >= min(scores.values()):
            pvs.extend(forced)
        else:
            negs.append([played, score])
        scores[played] = score
    pvs.sort(key=lambda pv: -scores[pv["first"]])
    best, actual = max(scores.values()), scores[played]
    gap = cp_to_wp(best, material) - cp_to_wp(actual, material)
    return pvs, negs, gap, best, actual


def label(task):
    row, history, count, material, nodes, deep_nodes = task
    played = row["_played"]
    white = len(history) % 2 == 0
    params = history, played, white, count, material
    pvs, negs, gap, best, actual = analyze(*params, nodes)
    deep = gap >= 0.12 or (best > 29000 and actual <= 29000)
    if deep:
        pvs, negs, gap, best, actual = analyze(*params, deep_nodes)
    row.update(
        pvs=pvs,
        hard_negs=negs,
        source_id=3 if negs else 2,
        _wp_gap=round(gap, 6),
        _best_stm=best,
        _played_stm=actual,
        _nodes=deep_nodes if deep else nodes,
    )
    return row


def tasks(args, stats):
    seen = set()
    for path in args.inputs:
        with path.open() as f:
            for line in f:
                game = json.loads(line)
                moves = game["moves"]
                gid = f"{path.stem}/{game['idx']}"
                stats["games"] += 1
                rng = random.Random(gid)
                board = chess.Board()
                # One decision per time window, on either side. All are
                # deterministic decisions after 12 sampled opening plies.
                picks = set()
                for lo, hi in (
                    (12, 16),
                    (16, 20),
                    (20, 24),
                    (24, 28),
                    (28, 34),
                    (34, 40),
                    (40, 56),
                    (56, 80),
                ):
                    if lo < len(moves):
                        picks.add(rng.randrange(lo, min(hi, len(moves))))
                for ply, played in enumerate(moves):
                    if ply == 80:
                        break
                    if ply == 12:
                        opening = canonical_key(board.fen())
                        held = (
                            int.from_bytes(hashlib.sha256(opening).digest()[:4], "big")
                            % 20
                            == 0
                        )
                    if ply in picks and not board.is_repetition(2):
                        fen = board.fen()
                        key = canonical_key(fen)
                        count = board.legal_moves.count()
                        if count >= 2 and key not in seen:
                            seen.add(key)
                            wdl = res_wdl_white(game["res"])
                            if game.get("termination") == "move_cap":
                                wdl = 255
                            if not board.turn and wdl != 255:
                                wdl = 2 - wdl
                            row = {
                                "fen": fen,
                                "wdl_game": wdl,
                                "rep_state": 0,
                                "plies_left": min(254, len(moves) - ply)
                                if wdl != 255
                                else 255,
                                "_gid": gid,
                                "_ply": ply,
                                "_played": played,
                                "_split": "val" if held else "train",
                            }
                            yield (
                                row,
                                moves[:ply],
                                min(3, count),
                                board_material(board),
                                args.nodes,
                                args.deep_nodes,
                            )
                    board.push_uci(played)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sf", default=SF_DEFAULT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=20000)
    parser.add_argument("--deep-nodes", type=int, default=100000)
    args = parser.parse_args()
    if args.nodes < 2 or args.deep_nodes < args.nodes or args.workers < 1:
        parser.error("require workers >= 1 and deep-nodes >= nodes >= 2")
    if not shutil.which(args.sf):
        parser.error(f"Stockfish executable unavailable: {args.sf}")
    if len({p.stem for p in args.inputs}) != len(args.inputs):
        parser.error("game filenames need unique stems for game IDs")
    if args.out.exists():
        parser.error("choose a new output path")
    tmp = args.out.with_suffix(".partial")
    start = time.monotonic()
    stats = Counter()
    with tmp.open("x") as f, mp.Pool(args.workers, init_worker, (args.sf,)) as pool:
        for i, row in enumerate(pool.imap(label, tasks(args, stats), chunksize=4), 1):
            print(json.dumps(row, separators=(",", ":")), file=f)
            stats[row["_split"]] += 1
            stats["deep"] += row["_nodes"] == args.deep_nodes
            stats["costly"] += row["_wp_gap"] >= 0.12
            if i % 1000 == 0:
                f.flush()
                print(i, round(time.monotonic() - start), dict(stats), flush=True)
        pool.close()
        pool.join()
    tmp.rename(args.out)
    print("complete", dict(stats))


if __name__ == "__main__":
    main()
