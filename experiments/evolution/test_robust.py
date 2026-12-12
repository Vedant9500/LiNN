import contextlib
import functools
import io
import json
import operator
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import robust
from evolve import BASE, siblings


def duel(key, white, black):
    return [
        {"opening": key, "white": 1, "black": 0, "score": white},
        {"opening": key, "white": 0, "black": 1, "score": 1 - black},
    ]


class Rules(unittest.TestCase):
    def test_balanced_book(self):
        import chess.engine

        import balanced

        cfg = SimpleNamespace(
            seed=721, base=BASE, workers=2, stockfish="stockfish", sf_nodes=20000, max_cp=30
        )
        lengths = set()

        def sample(paths, workers, draws):
            lengths.update(map(len, draws))
            return [None] + [
                {"hash": key, "moves": ["e2e4", "e7e5"]} for key in ["a", "b", "a", "c", "d", "e"]
            ]

        def score(cp):
            return {"score": chess.engine.PovScore(cp, chess.WHITE)}

        with (
            patch.object(balanced, "arena", side_effect=sample),
            patch.object(chess.engine.SimpleEngine, "popen_uci") as start,
        ):
            workers = [MagicMock(), MagicMock()]
            start.side_effect = workers
            first, second = [worker.__enter__.return_value.analyse for worker in workers]
            first.side_effect = [
                score(chess.engine.Cp(-30)),
                score(chess.engine.Mate(2)),
                score(chess.engine.Cp(30)),
            ]
            second.side_effect = [score(chess.engine.Cp(-31)), score(chess.engine.Cp(31))]
            lines = balanced.balanced_book(cfg, 2)
            self.assertEqual([(l["hash"], l["white_cp"]) for l in lines], [("a", -30), ("e", 30)])
            self.assertEqual(lengths, {20, 22, 24})
            self.assertEqual(first.call_args.args[0].ply(), 2)
            self.assertEqual(first.call_args.args[1].nodes, cfg.sf_nodes)
            self.assertIsNot(first.call_args_list[0].kwargs["game"], first.call_args.kwargs["game"])

    def test_original_book_default(self):
        cfg = SimpleNamespace()
        with patch.object(robust, "short_book", return_value=[]) as original:
            self.assertEqual(robust.book(cfg, 10), [])
            original.assert_called_once_with(cfg, 10)

    def test_paired_colors(self):
        # A White sweep is neutral and must add no evidence.
        self.assertEqual(robust.paired_test(duel("a", 1, 0)), {"score": 0.5, "p": 1.0, "nonzero": 0})
        games = duel("b", 1, 1) + duel("c", 1, 0.5)
        self.assertEqual(robust.paired_test(games), {"score": 0.875, "p": 0.25, "nonzero": 2})
        with self.assertRaises(ValueError):
            robust.paired_test(games[:-1])
        with self.assertRaises(ValueError):
            robust.paired_test(games + games)

    def test_repeated_attempts(self):
        result = robust.paired_test(
            functools.reduce(operator.iadd, [duel(i, 1, 1) for i in range(6)], [])
        )
        cfg = SimpleNamespace(alpha=0.05, margin=0.02, generations=3)
        self.assertTrue(robust.passes(result, cfg))
        cfg.generations = 50
        self.assertFalse(robust.passes(result, cfg))

    def test_panel(self):
        history = [(str(k), bytes([k])) for k in range(5)]
        self.assertEqual(robust.panel(history, bytes([0]), 1), [history[4], history[0], history[3]])

    def test_direction_and_step(self):
        parent = BASE.read_bytes()
        kids = siblings(parent, np.random.default_rng(5), 0.02)
        self.assertEqual(robust.propose(parent, kids, [2, 2], "es"), parent)
        candidate = robust.propose(parent, kids, [2, 3], "es", 0.25)
        self.assertLess(robust.drift(kids[1], candidate), 0.016)
        self.assertAlmostEqual(robust.drift(parent, candidate), 0.005, places=6)

    def test_decision_paths(self):
        # Synthetic scores exercise rare promotions without selecting a lucky live seed.
        for veto in ["history", "transfer", None]:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.subTest(veto=veto),
                tempfile.TemporaryDirectory() as out,
            ):
                cfg = SimpleNamespace(
                    out=out,
                    base=BASE,
                    anchor=BASE.with_name("lily_v2.bin"),
                    generations=1,
                    pairs=1,
                    openings=2,
                    promotion=10,
                    guard=2,
                    holdout=2,
                    strategy="es",
                    budget=0,
                    transfer=4,
                    history=1,
                    margin=0.02,
                    alpha=0.05,
                    max_drift=0.05,
                    seed=42,
                    sigma=0.005,
                    workers=1,
                )
                cfg.base_sha256 = robust.digest(BASE.read_bytes())
                cfg.anchor_sha256 = robust.digest(cfg.anchor.read_bytes())

                def fake_book(c, count):
                    return [{"hash": str(i), "moves": []} for i in range(count)]

                def fake_arena(paths, workers, fixtures, openings, budget, veto=veto):
                    for_white = []
                    for a, b in fixtures:
                        if len(paths) == 4:  # first mutant sweeps, second loses
                            winner = a if a == 0 else b
                        elif len(paths) == 3:  # compare both against anchor
                            winner = b if veto == "history" and a == 1 else a
                        else:
                            winner = a if budget and veto == "transfer" else b
                        for line in openings:
                            for w, k in [(a, b), (b, a)]:
                                for_white.append(
                                    {
                                        "white": w,
                                        "black": k,
                                        "opening": line["hash"],
                                        "score": float(w == winner),
                                        "reason": "mate",
                                        "moves": [],
                                    }
                                )
                    return for_white

                with patch.object(robust, "book", fake_book), patch.object(robust, "arena", fake_arena):
                    robust.Run(cfg).execute()
                with patch.object(
                    robust, "arena", side_effect=AssertionError("replayed finished stage")
                ):
                    robust.Run(cfg).execute()
                summary = json.loads((Path(out) / "summary.json").read_text())
                self.assertEqual(summary["promotions"], int(veto is None))
                self.assertEqual(len(summary["tests"]), 2 if veto is None else 0)


if __name__ == "__main__":
    unittest.main()
