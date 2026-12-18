"""Stockfish protocol and score conventions for v5 self-play."""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_selfplay as labels
from gen_blunder_selfplay import SFWorker


class LabelTests(unittest.TestCase):
    def test_incomplete_iteration_and_black_perspective(self):
        worker = SFWorker.__new__(SFWorker)
        worker.p = Mock()
        worker.p.stdin = io.StringIO()
        worker.p.stdout = io.StringIO(
            "info depth 7 multipv 1 score cp -12 pv c7c5 g1f3\n"
            "info depth 7 multipv 2 score cp -24 pv e7e5 g1f3\n"
            "info depth 8 multipv 1 score cp -10 pv e7e5 g1f3\n"
            "info depth 8 multipv 2 score cp -14 upperbound pv c7c5\n"
            "bestmove e7e5\n"
        )
        pvs = worker.multipv(["e2e4"], 2, 20000, False, complete=True)
        self.assertIn("position startpos moves e2e4", worker.p.stdin.getvalue())
        self.assertEqual([p["depth"] for p in pvs], [7, 7])
        self.assertEqual([p["cp"] for p in pvs], [12, 24])
        self.assertEqual(labels.stm_score(pvs[0], False), -12)
        self.assertEqual(labels.stm_score({"mate": -2}, False), 29997)
        self.assertEqual(labels.stm_score({"mate": 2}, False), -29996)

    def test_forced_line_can_correct_ranking(self):
        engine = Mock()
        engine.multipv.side_effect = [
            [{"first": "d2d4", "cp": 1, "mate": None}],
            [{"first": "e2e4", "cp": 20, "mate": None}],
        ]
        with patch.object(labels, "sf", engine, create=True):
            pvs, negs, gap, best, played = labels.analyze(
                [], "e2e4", True, 1, 78, 20000
            )
        self.assertEqual(pvs[0]["first"], "e2e4")
        self.assertEqual(negs, [])
        self.assertEqual((gap, best, played), (0, 20, 20))

    def test_deep_check_can_clear_suspected_mistake(self):
        row = {"_played": "a2a3"}
        with patch.object(
            labels,
            "analyze",
            side_effect=[
                ([], [["a2a3", -150]], 0.4, 0, -150),
                ([{"first": "a2a3"}], [], 0.0, 0, 0),
            ],
        ) as analyze:
            result = labels.label((row, [], 3, 78, 20000, 100000))
        self.assertEqual(analyze.call_args.args[-1], 100000)
        self.assertEqual(result["_wp_gap"], 0)
        self.assertEqual(result["hard_negs"], [])
