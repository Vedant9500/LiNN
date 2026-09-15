#!/usr/bin/env python3
"""LTC policy parse: fishtest PGNs -> FEN|MOVE|CP|RESULT quads.

Same loop + filters as NNUE fishtest_parse.py (eval forms, mover->white
conversion, depth>=16, |cp|<=1500, no-check, every-2nd ply from ply>=8),
plus the played MOVE: output `FEN | MOVE_UCI | CP_WHITE | RESULT`.

Note the anchor differs from elite_policy.py by design: fishtest emits the
position BEFORE the move (stm=mover, either color), so the policy target is
the move itself (node.move), not the next one. FENs join 1:1 with
ltc1_raw.txt / ltc2_raw.txt for cross-checks. Mirror-augment later
(aug_policy.py) fixes the stm-color skew exactly like the value chain.

Usage:
  python3 ltc_policy.py IN.pgn.gz OUT.txt [EVERY=2] [MAX_GAMES=0(all)] [HOLDOUT_OUT] [HOLDOUT_MOD=1000] [--tag-game]
  --tag-game appends `|G=ltc<game-index>` so downstream splits stay
  game-disjoint (R10). Default off (legacy chain byte-identical).
"""
import sys
import re
import gzip
import chess
import chess.pgn

EVAL_RE = re.compile(r"\{([^}]*)\}")


def game_is_holdout(game_index, mod):
    return mod > 0 and game_index % mod == 0


def parse_eval(comment):
    if not comment:
        return None
    if "#" in comment or "M" in comment:
        return None
    m = re.search(r"([+-]?\d+\.\d+)/(\d+)", comment)
    if not m:
        m = re.search(r"(\d+\.\d+)/(\d+)", comment)
        if not m:
            return None
    try:
        pawns = float(m.group(1))
        depth = int(m.group(2))
    except Exception:
        return None
    return pawns, depth


def result_to_wdl(res):
    if res == "1-0":
        return "1.0"
    if res == "0-1":
        return "0.0"
    return "0.5"


def process_stream(fh, out, hout, every, max_games, hmod, tag_game, stats):
    while True:
        if max_games > 0 and stats["games"] >= max_games:
            break
        try:
            game = chess.pgn.read_game(fh)
        except Exception:
            break
        if game is None:
            break
        stats["games"] += 1
        dest = out
        if hout is not None and game_is_holdout(stats["games"], hmod):
            dest = hout
            stats["holdout_games"] += 1
        res = result_to_wdl(game.headers.get("Result", "1/2-1/2"))
        board = game.board()
        ply = 0
        for node in game.mainline():
            comment = node.comment
            mover = board.turn
            ev = parse_eval(comment)
            fen_before = board.fen()
            mv_uci = node.move.uci()
            try:
                board.push(node.move)
            except Exception:
                stats["drop_push"] += 1
                break
            ply += 1
            if ev is None:
                stats["drop_noeval"] += 1
                continue
            pawns, depth = ev
            if depth < 16:
                stats["drop_depth"] += 1
                continue
            if ply < 8 or (ply % every != 0):
                continue
            cp_mover = int(round(pawns * 100))
            cp_white = cp_mover if mover == chess.WHITE else -cp_mover
            if abs(cp_white) > 1500:
                stats["drop_cp"] += 1
                continue
            try:
                b = chess.Board(fen_before)
            except Exception:
                continue
            if b.is_check():
                stats["drop_check"] += 1
                continue
            # Guard: move MUST be legal in the emitted FEN (replay check).
            if node.move not in b.legal_moves:
                stats["drop_illegal"] += 1
                continue
            gtag = f" | G=ltc{stats['games']}" if tag_game else ""
            dest.write(f"{fen_before} | {mv_uci} | {cp_white} | {res}{gtag}\n")
            stats["kept"] += 1
            if dest is not out:
                stats["holdout_kept"] += 1
        if stats["games"] % 5000 == 0:
            print(f"games={stats['games']} kept={stats['kept']}", flush=True)


def main():
    inp = sys.argv[1]
    outp = sys.argv[2]
    tag_game = "--tag-game" in sys.argv
    pos = [a for a in sys.argv[3:] if not a.startswith("--")]
    every = int(pos[0]) if len(pos) > 0 else 2
    max_games = int(pos[1]) if len(pos) > 1 else 0
    holdout_path = pos[2] if len(pos) > 2 else ""
    hmod = int(pos[3]) if len(pos) > 3 else 1000
    stats = {"games": 0, "kept": 0, "drop_cp": 0, "drop_check": 0,
              "drop_noeval": 0, "drop_depth": 0, "drop_push": 0,
              "drop_illegal": 0, "holdout_games": 0, "holdout_kept": 0}
    print(f"ltc_policy: {inp} every={every} max_games={max_games} tag_game={tag_game}", flush=True)
    hout = open(holdout_path, "w") if holdout_path else None
    try:
        with open(outp, "w") as out:
            if inp.endswith(".gz"):
                with gzip.open(inp, "rt", errors="ignore") as fh:
                    process_stream(fh, out, hout, every, max_games, hmod, tag_game, stats)
            else:
                with open(inp, errors="ignore") as fh:
                    process_stream(fh, out, hout, every, max_games, hmod, tag_game, stats)
    finally:
        if hout is not None:
            hout.close()
    print(f"DONE {stats}", flush=True)


if __name__ == "__main__":
    main()
