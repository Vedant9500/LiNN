import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess
import numpy as np

import v4
from evolve import BASE, heads
from robust import digest, passes


class Behavior(unittest.TestCase):
    def test_styles_and_score_floor(self):
        rows = [
            {"name": "best", "score": 0.60, "forcing": 5},
            {"name": "more", "score": 0.55, "forcing": 7},
            {"name": "less", "score": 0.56, "forcing": 3},
            {"name": "losing", "score": 0.45, "forcing": 10},
        ]
        self.assertEqual(
            [v4.select(rows, s, 0.05)["name"] for s in v4.STYLES], ["best", "more", "less"]
        )
        self.assertEqual(v4.select(rows, "quiet", 0)["name"], "best")

    def test_checks_captures_and_quiet_moves(self):
        board = v4.board_at({"moves": ["e2e4", "d7d5"]})
        self.assertEqual(v4.forcing_count([board] * 3, ["e4d5", "f1b5", "b1c3"]), 2)

    def test_resize_same_direction_both_ways_and_reject(self):
        cfg = SimpleNamespace(
            out=".",
            sigma=0.02,
            max_sigma=0.04,
            max_drift=0.1,
            min_change=0.25,
            max_change=0.5,
            probes=4,
            retries=3,
        )
        run = v4.Evolution(cfg)
        run.boards = [chess.Board()] * 4
        base = BASE.read_bytes()
        original = ["e2e4"] * 4
        changed = ["d2d4"] * 4
        target = ["d2d4"] + original[1:]
        with patch.object(
            run, "decisions", side_effect=[[original, changed], [original, original], [target]]
        ) as decisions:
            log, admitted = run.calibrate("x", base, base, original, [42])
        self.assertEqual(list(admitted), ["x.1-"])
        self.assertEqual([a["sigma"] for a in log["x.1+"]], [0.02, 0.04])
        self.assertEqual([a["sigma"] for a in log["x.1-"]], [0.02, 0.01, 0.015])
        for key, w in heads(base).items():
            first = heads(decisions.call_args_list[0].args[1][1])[key]
            final = heads(admitted["x.1-"][0])[key]
            np.testing.assert_allclose(final - w, 0.75 * (first - w), atol=2 * np.finfo(w.dtype).eps)

    def test_no_admission_keeps_parent_without_games(self):
        run = v4.Evolution(
            SimpleNamespace(
                out=".", seed=1, pairs=1, max_drift=0.001, sigma=0.04, retries=1, max_sigma=0.08
            )
        )
        base = BASE.read_bytes()
        leader = ("ancestor", base, [])
        with patch.object(run, "decisions") as decisions, patch.object(run, "match") as match:
            retained, report = run.breed("g001", base, b"", leader, [], "quiet", 1)
        self.assertIs(retained, leader)
        self.assertEqual(report["selected"], "ancestor")
        decisions.assert_not_called()
        match.assert_not_called()

    def test_delayed_challenges_and_failed_nominee_keeps_breeding(self):
        # Force local losses to the anchor. Populations must still advance.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg = SimpleNamespace(
                out=tmp,
                seed=71,
                pairs=1,
                style_slack=0.05,
                generations=4,
                interval=2,
                openings=1,
                promotion=10,
                guard=2,
                holdout=3,
                budget=0,
                transfer=8,
                history=1,
                margin=0.02,
                alpha=0.05,
            )
            run = v4.Evolution(cfg)
            used = {}

            def inputs(count):
                return b"original", b"anchor", [{"hash": str(i)} for i in range(count)]

            def calibrate(tag, base, parent, original, seeds):
                name = tag + ".1+"
                attempt = {"forcing": 1, "changed": 1, "sigma": 0.01}
                return {name: [attempt]}, {name: (parent + tag.encode(), [])}

            def match(tag, players, fixtures, lines, budget):
                used[tag] = {line["hash"] for line in lines}
                games = []
                for a, b in fixtures:
                    for line in lines:
                        for w, k in [(a, b), (b, a)]:
                            games.append(
                                {
                                    "white": w,
                                    "black": k,
                                    "opening": line["hash"],
                                    "score": float(w == b) if tag.endswith("-screen") else 0.5,
                                }
                            )
                return games

            cfg.probes = 4
            with (
                patch.object(run, "inputs", inputs),
                patch.object(run, "probes"),
                patch.object(run, "decisions", return_value=[[]]),
                patch.object(run, "calibrate", calibrate),
                patch.object(run, "match", match),
            ):
                run.execute()
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["sha256"], digest(b"original"))
            self.assertEqual(
                [r["decision"] for r in summary["decisions"]], ["local only", "promotion failed"] * 2
            )
            for style in v4.STYLES:
                expected = b"original" + b"".join(f"g{n:03}-{style}".encode() for n in range(1, 5))
                self.assertEqual((Path(tmp) / (style + ".bin")).read_bytes(), expected)
            for tag, keys in used.items():
                if tag.endswith("-promotion"):
                    self.assertEqual(len(keys), cfg.promotion)
                    self.assertTrue(all(keys.isdisjoint(s) for t, s in used.items() if t != tag))
            result = {"score": 0.6, "p": 0.02}
            self.assertTrue(passes(result, cfg, 2))
            self.assertFalse(passes(result, cfg, 4))


if __name__ == "__main__":
    unittest.main()
