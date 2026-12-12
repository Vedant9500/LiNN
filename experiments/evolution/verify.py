"""Replay the complete run with python-chess and reconstruct the winning lineage."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from evolve import siblings


def replay(record, opening, names, tag, number):
    game = chess.pgn.Game()
    game.headers.update(Event=f"Lily {tag}", Round=str(number),
                        White=names[record["white"]], Black=names[record["black"]])
    board = chess.Board()
    node = game
    for token in opening + record["moves"]:
        move = board.parse_uci(token)
        assert move in board.legal_moves
        node = node.add_variation(move)
        board.push(move)
    reason = record["reason"]
    assert {
        "mate": board.is_checkmate,
        "material": board.is_insufficient_material,
        "threefold": board.is_repetition,
        "fifty-move": board.is_fifty_moves,
        "stalemate": board.is_stalemate,
        "cap": lambda: board.ply() == 400,
    }[reason](), (tag, number, reason, board.fen())
    score = float(not board.turn) if board.is_checkmate() else .5
    assert record["score"] == score
    game.headers["Result"] = {1: "1-0", .5: "1/2-1/2", 0: "0-1"}[score]
    game.headers["Termination"] = reason
    return game


def verify(path):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    cfg = json.loads((path / "config.json").read_text())
    parent = Path(cfg["base"]).read_bytes()
    assert hashlib.sha256(parent).hexdigest() == cfg["base_sha256"]
    book = {r["hash"]: r["moves"] for r in json.loads((path / "book.json").read_text())}
    gens = cfg["generations"]
    count = cfg["openings"]
    assert len(book) == gens * count + cfg["holdout"]
    rng = np.random.default_rng(cfg["seed"])
    tags = [f"g{i+1:03}" for i in range(gens)]
    tags += [f"test-{n}" for n in dict.fromkeys([cfg["budget"], cfg["transfer"]])]
    results = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    assert tags == [r["tag"] for r in results]
    reasons = Counter()
    previous = "ancestor"
    with (path / "games.pgn").open("w") as pgn:
        for index, r in enumerate(results):
            tag, names = r["tag"], r["names"]
            train = index < gens
            n = 1 + 2 * cfg["pairs"] if train else 2
            assert len(names) == n
            expected = (list(book)[index*count:(index+1)*count] if train
                        else list(book)[gens*count:])
            assert r["openings"] == expected
            schedule = {(a, b, line) for a, b in permutations(range(n), 2) for line in expected}
            assert len(schedule) == r["games"]
            points = [0.] * n
            with (path / f"{tag}.jsonl").open() as f:
                for number, line in enumerate(f, 1):
                    g = json.loads(line)
                    w, b, key = g["white"], g["black"], g["opening"]
                    schedule.remove((w, b, key))
                    game = replay(g, book[key], names, tag, number)
                    print(game, end="\n\n", file=pgn)
                    reasons[g["reason"]] += 1
                    points[w] += g["score"]
                    points[b] += 1 - g["score"]
            assert not schedule and points == [row["points"] for row in r["standings"]]
            assert r["winner"] == points.index(max(points))
            if train:
                assert names[0] == previous
                previous = names[r["winner"]]
                selected = parent
                for j in range(cfg["pairs"]):
                    pair = siblings(parent, rng, cfg["sigma"])
                    if r["winner"] in (2*j+1, 2*j+2):
                        selected = pair[(r["winner"]-1) % 2]
                parent = selected
                assert parent == (path / f"{tag}.bin").read_bytes()
    if gens:
        assert parent == (path / "champion.bin").read_bytes()
    else:
        source = Path(cfg["run"])
        assert hashlib.sha256((source / "champion.bin").read_bytes()).hexdigest() == cfg["final_sha256"]
        assert not set(book).intersection(r["hash"] for r in json.loads((source / "book.json").read_text()))
    print(f"{path}: verified {sum(reasons.values())} games, {gens} generations, {dict(reasons)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
