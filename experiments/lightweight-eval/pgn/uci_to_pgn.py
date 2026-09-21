#!/usr/bin/env python3
"""Convert a play_pgn .uci file to a Lichess-pastable PGN.

Usage: python3 uci_to_pgn.py GAME_<seed>.uci [GAME_<seed>.pgn]

.uci format: `#` comment lines (`# book:`, `# RESULT 1-0|1/2-1/2|0-1`, ...)
plus one UCI move per line (book + played moves, from startpos).
Writes GAME_<seed>.pgn next to the input (stdlib + python-chess; if
python-chess is missing, falls back to a PGN with UCI movetext).
"""

import datetime
import sys


def parse_uci(path):
    moves, result, seed = [], "*", None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                low = line[1:].strip().lower()
                if low.startswith("result"):
                    result = line[1:].strip().split(None, 1)[1].strip()
                if low.startswith("seed"):
                    seed = line[1:].strip().split(None, 1)[1].split()[0]
                continue
            moves.append(line.split()[0])
    return moves, result, seed


def to_pgn_chess(moves, result, seed):
    import chess

    board = chess.Board()
    sans = []
    for m in moves:
        sans.append(board.san(board.parse_uci(m)))
        board.push(board.parse_uci(m))
    if board.is_checkmate():
        result = "1-0" if board.turn == chess.BLACK else "0-1"
    tags = [
        ("Event", "LiNN self-play"),
        ("Site", "local"),
        ("Date", datetime.date.today().strftime("%Y.%m.%d")),
        ("Round", str(seed) if seed else "?"),
        ("White", "LiNN-AB-P2"),
        ("Black", "LiNN-AB-P2"),
        ("Result", result),
    ]
    out = "".join(f'[{k} "{v}"]\n' for k, v in tags) + "\n"
    for i in range(0, len(sans), 2):
        out += f"{i // 2 + 1}. {sans[i]}"
        if i + 1 < len(sans):
            out += f" {sans[i + 1]}"
        out += " "
    return out + result + "\n"


def to_pgn_fallback(moves, result, seed):
    tags = [
        ("Event", "LiNN self-play"),
        ("Site", "local"),
        ("Date", datetime.date.today().strftime("%Y.%m.%d")),
        ("Round", str(seed) if seed else "?"),
        ("White", "LiNN-AB-P2"),
        ("Black", "LiNN-AB-P2"),
        ("Result", result),
    ]
    out = "".join(f'[{k} "{v}"]\n' for k, v in tags) + "\n"
    for i in range(0, len(moves), 2):
        out += f"{i // 2 + 1}. {moves[i]}"
        if i + 1 < len(moves):
            out += f" {moves[i + 1]}"
        out += " "
    return out + result + "\n"


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + ".pgn"
    moves, result, seed = parse_uci(src)
    try:
        import chess  # noqa: F401

        pgn = to_pgn_chess(moves, result, seed)
    except ImportError:
        print("uci_to_pgn: python-chess missing, emitting UCI movetext", file=sys.stderr)
        pgn = to_pgn_fallback(moves, result, seed)
    with open(dst, "w") as f:
        f.write(pgn)
    print(f"uci_to_pgn: {len(moves)} moves {result} -> {dst}")


if __name__ == "__main__":
    main()
