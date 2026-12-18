"""Regression tests for the v5 policy-only pilot."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loss import (
    CP_PAD,
    IDX_PAD,
    REC_DT_V2,
    LossHelperTables,
    LossV3Config,
    compute_losses_v3,
    mix_policy_targets,
)
from model import PawnV3Config, PawnV3Transformer
from tune_policy import apply_policy_delta, close_mask, policy_parameters, sample_rows
from tune_selfplay import board_keys, separate


class PolicyTuningTests(unittest.TestCase):
    def test_sampling_respects_holdout_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "train_00000.bin"
            val = Path(tmp) / "val.bin"
            index = Path(tmp) / "holdout.json"
            rows = np.zeros(64, dtype=REC_DT_V2)
            rows["boards"][:, :8] = 5
            rows["num_pvs"] = rows["num_scored"] = 2
            rows["source_id"] = np.arange(len(rows))
            rows.tofile(shard)
            rows[:8].tofile(val)

            def signature(path):
                return [path.stat().st_size, path.stat().st_mtime_ns]

            index.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "holdouts": {str(val): signature(val)},
                        "shards": {
                            str(shard): {
                                "exclude": list(range(8)),
                                "signature": signature(shard),
                            }
                        },
                    }
                )
            )
            parent = {
                "train_args": {
                    "data": tmp,
                    "holdout_index": str(index),
                    "puzzles": None,
                },
                "holdout_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            }
            raw = sample_rows(parent, 56, 17)
            self.assertTrue(torch.equal(raw, sample_rows(parent, 56, 17)))
            self.assertEqual(sorted(raw[:, 158].tolist()), list(range(8, 64)))
            replay = sample_rows(parent, 56, 17, replay_only=True)
            self.assertEqual(sorted(replay[:, 158].tolist()), list(range(8, 64)))
            parent["holdout_sha256"] = "different"
            with self.assertRaises(ValueError):
                sample_rows(parent, 56, 17)

    def test_selfplay_keys_and_sampling(self):
        rows = np.zeros((3, 160), dtype=np.uint8)
        rows[0, 0], rows[1, 7], rows[2, 8] = 1, 1, 1
        self.assertEqual(board_keys(rows[:1]), board_keys(rows[1:2]))
        rows[1, 150] = 1
        self.assertFalse(board_keys(rows[:1]) & board_keys(rows[1:2]))
        np.testing.assert_array_equal(separate(rows, rows[1:2]), rows[[0, 2]])
        with self.assertRaises(ValueError):
            separate(rows[:2], rows[2:])

    def test_only_redistributes_ordinary_pv_mass(self):
        cp = torch.tensor(
            [
                [0, -30, -60],
                [0, -30, -60],
                [31, 0, -60],
                [0, -100, -110],
                [0, -30, -29001],
                [0, -30, -4001],
                [0, -30, -60],
                [0, -30, -60],
                [0, -30, CP_PAD],
                [CP_PAD, CP_PAD, CP_PAD],
                [0, -30, -60],
            ]
        )
        mat = torch.full((len(cp),), 58)
        mat[1] = 47
        n = torch.full_like(mat, 2)
        n[6], n[8], n[9], n[10] = 1, 3, 0, 3
        slots = torch.arange(3)[None, :]
        neg = torch.zeros_like(n)
        neg[7], neg[10] = 2, 4
        base = torch.tensor([0.5, 0.4, 0.1]).repeat(len(cp), 1)
        base[9] = 0

        def mix(amount):
            return mix_policy_targets(
                base, cp, mat, n, slots < n[:, None], cp != CP_PAD, neg, slots, amount
            )

        self.assertTrue(torch.equal(mix(0.0), base))
        result = mix(0.5)
        self.assertTrue(torch.equal(result[1:10], base[1:10]))
        self.assertTrue(torch.equal(result[:, 2], base[:, 2]))
        torch.testing.assert_close(result.sum(1), base.sum(1))
        self.assertAlmostEqual(
            result[0, 0].item(), 0.5 * (0.5 + 0.9 * 0.798891), places=5
        )
        torch.testing.assert_close(result[10], result[0])
        for invalid in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                LossV3Config(policy_cp_mix=invalid)

    def test_model_update_changes_only_policy_projections(self):
        torch.manual_seed(4)
        model = PawnV3Transformer(PawnV3Config(dim=16, heads=2, layers=1, gab=False))
        rows = np.zeros(2, dtype=REC_DT_V2)
        rows["boards"][:, :8] = 5
        rows["q_idx"] = IDX_PAD
        rows["q_idx"][:, :2] = [1, 2]
        rows["q_cp"] = CP_PAD
        rows["q_cp"][:, :2] = [[0, -30], [0, -120]]
        rows["num_pvs"] = rows["num_scored"] = 2
        raw = torch.from_numpy(rows.view(np.uint8).reshape(2, 160))
        tables = LossHelperTables("cpu")
        self.assertEqual(close_mask(raw, tables).tolist(), [True, False])
        before = {k: v.clone() for k, v in model.state_dict().items()}
        params = policy_parameters(model)
        opt = torch.optim.AdamW(params, lr=1e-4)

        def step(mix):
            opt.zero_grad(set_to_none=True)
            cfg = LossV3Config(
                policy_cp_mix=mix, mirror_aug=False, pol_include_negs=True
            )
            loss, metrics = compute_losses_v3(
                model, raw, cfg, tables, 0, want_aux=False
            )
            loss.backward()
            return metrics, model.pq.weight.grad.clone()

        orig, grad = step(0.0)
        mixed, mixed_grad = step(0.5)
        self.assertFalse(torch.equal(grad, mixed_grad))
        for key in orig.keys() - {"pol", "total"}:
            self.assertTrue(torch.equal(orig[key], mixed[key]), key)
        opt.step()
        changed = {
            k for k, v in model.state_dict().items() if not torch.equal(before[k], v)
        }
        self.assertEqual(changed, {"pq.weight", "pq.bias", "pk.weight", "pk.bias"})
        # Identical updates in both arms must recover the exact parent.
        control = {k: v.clone() for k, v in model.state_dict().items()}
        apply_policy_delta(model, before, control)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)
