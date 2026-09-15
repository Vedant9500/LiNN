#!/usr/bin/env python3
"""Elite policy parse: lichess-elite games -> FEN|MOVE|RESULT triples.

Output line: `FEN | MOVE_UCI | RESULT` where FEN is the position and MOVE_UCI
is the move the human PLAYED from it (policy pair), RESULT white-rel
(1.0/0.5/0.0).

Sampling anchor is DELIBERATELY identical to elite_parse.py (post-move FEN at
every 2nd ply from ply>=8, white-to-move): the emitted FENs are the same
strings elite2_scored.tsv carries, so cp labels join 1:1 on FEN later
(see join_cp.py) for the quiet filter + value-distill term. The only
difference: we additionally peek the NEXT move (the policy target) and skip
anchors with no legal next move (~1/game, the game's final anchor).

Chain after this (mirrors champ recipe):
  elite_policy.py -> join_cp.py (cp from elite2_scored.tsv) -> filter.py
  (|cp|<=1500, drop mates/checks) -> balance.py -> aug_policy.py (mirror)

Usage:
  python3 elite_policy.py OUT TARGET_LINES [MAX_GAMES] [SKIP_GAMES] [HOLDOUT_OUT] [HOLDOUT_MOD=1000] [--tag-game]
  --tag-game appends `|G=e<game-index>` (R10 disjoint splits). Default off.
"""
import sys
import chess


def result_to_wdl(r):
    r = r.strip()
    if r == "1-0":
        return "1.0"
    if r == "0-1":
        return "0.0"
    return "0.5"


def game_is_holdout(stream_index, mod):
    return mod > 0 and stream_index % mod == 0


def tokenize(moves_str):
    toks = []
    for tok in moves_str.split():
        if tok[0].isdigit() and "." in tok:
            continue
        if tok in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        toks.append(tok)
    return toks


def main():
    tag_game = "--tag-game" in sys.argv
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_path = pos[0] if len(pos) > 0 else "policy_raw.txt"
    target = int(pos[1]) if len(pos) > 1 else 5_000_000
    max_games = int(pos[2]) if len(pos) > 2 else 10**9
    skip_games = int(pos[3]) if len(pos) > 3 else 0
    holdout_path = pos[4] if len(pos) > 4 else ""
    holdout_mod = int(pos[5]) if len(pos) > 5 else 1000
    from datasets import load_dataset
    ds = load_dataset("nuriyev/lichess-elite", split="train", streaming=True)
    n_lines = 0
    n_games = 0
    n_holdout_games = 0
    n_holdout_lines = 0
    drop_bad = 0
    drop_nonext = 0
    f = open(out_path, "w")
    hf = open(holdout_path, "w") if holdout_path else None
    try:
        for row in ds:
            if n_games >= max_games or n_lines >= target:
                break
            n_games += 1
            if n_games <= skip_games:
                continue
            moves_str = row.get("moves", "")
            if not moves_str:
                continue
            dest = f
            is_hold = hf is not None and game_is_holdout(n_games, holdout_mod)
            if is_hold:
                dest = hf
                n_holdout_games += 1
            wdl = result_to_wdl(row.get("result", "1/2-1/2"))
            toks = tokenize(moves_str)
            board = chess.Board()
            ply = 0
            try:
                for i, san in enumerate(toks):
                    try:
                        board.push_san(san)
                    except Exception:
                        drop_bad += 1
                        break
                    ply += 1
                    if ply >= 8 and ply % 2 == 0:
                        if i + 1 >= len(toks):
                            drop_nonext += 1
                            continue
                        try:
                            nxt = board.parse_san(toks[i + 1]).uci()
                        except Exception:
                            drop_nonext += 1
                            continue
                        # Guard: emitted move MUST be legal in emitted FEN.
                        # parse_san already guarantees this; re-verify cheaply
                        # in debug via is_legal on demand (not per-line: slow).
                        gtag = f" | G=e{n_games}" if tag_game else ""
                        dest.write(f"{board.fen()} | {nxt} | {wdl}{gtag}\n")
                        if is_hold:
                            n_holdout_lines += 1
                        else:
                            n_lines += 1
                        if n_lines >= target:
                            break
            except Exception:
                continue
            if n_games % 20000 == 0:
                print(f"games={n_games} lines={n_lines} holdout={n_holdout_lines} "
                      f"drop_bad={drop_bad} drop_nonext={drop_nonext}", flush=True)
    finally:
        f.close()
        if hf is not None:
            hf.close()
    print(f"DONE games={n_games} lines={n_lines} -> {out_path} | "
          f"holdout_games={n_holdout_games} holdout_lines={n_holdout_lines} "
          f"drop_bad={drop_bad} drop_nonext={drop_nonext}"
          + (f" -> {holdout_path}" if holdout_path else ""))


if __name__ == "__main__":
    main()
