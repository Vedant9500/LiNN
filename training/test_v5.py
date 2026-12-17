"""Regression checks for the Flash pilot data split, probes and ablations."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill import (
    DISTILL_REC_DT,
    DistillLossConfig,
    K_DISTILL,
    apply_horizontal_mirror_distill,
    compute_losses_distill,
)
from eval_pawn import Engine
from export import export_model_to_pawn
from geometry import GEO_CHANNELS, GeometryTables, compute_geo_maps
from loss import (
    CP_PAD,
    IDX_PAD,
    REC_DT_V2,
    LossHelperTables,
    LossV3Config,
    compute_losses_v3,
    q_idx_to_policy_slot,
)
from model import PawnV3Config, PawnV3Transformer
from pawn_board import compute_aux_masks, encode_board, uci_to_idx
from probe_tactical import auc_ap, passed_own_pawns, probe_features
from train import (
    AsyncGPURingLoaderV2,
    chunk_repairs,
    export_counts,
    iter_raw_batches,
    load_holdout_index,
)


class FlashTests(unittest.TestCase):
    def test_stage_counts(self):
        for split in (False, True):
            cfg = PawnV3Config(dim=96, heads=6, layers=7, mlp_mult=1.5, split_vh=split)
            model = PawnV3Transformer(cfg)
            stage0, stage1 = export_counts(model)
            self.assertEqual(stage1, 742795 + (2 * 97 * 64 if split else 0))
            model.strip_aux_heads()
            self.assertEqual(stage0, sum(t.numel() for t in model.state_dict().values()))
            self.assertEqual(stage0, 722727)

    def test_passed_pawns_match_direct_scan(self):
        # Include opposite-file edges and enemy pawns on the same rank.
        rng = np.random.default_rng(4)
        grid = rng.choice([0, 1, 7], size=(64, 8, 8), p=[0.7, 0.15, 0.15])
        expected = np.zeros_like(grid, dtype=bool)
        for i, r, c in zip(*np.where(grid == 1)):
            expected[i, r, c] = not (grid[i, r + 1 :, max(0, c - 1) : c + 2] == 7).any()
        result = passed_own_pawns(torch.tensor(grid.reshape(-1, 64)))
        np.testing.assert_array_equal(result.numpy().reshape(grid.shape), expected)

    def test_hook_reads_first_block(self):
        model = PawnV3Transformer(
            PawnV3Config(dim=16, heads=2, layers=2, gab=False)
        ).eval()
        # Fresh blocks default to identity, which would hide a wrong hook.
        with torch.no_grad():
            for block in model.blocks:
                block.down.weight.normal_(std=0.1)
        boards = torch.zeros((2, 64), dtype=torch.long)
        aux = torch.zeros((2, 2), dtype=torch.long)
        feat = probe_features(model, boards, aux)
        x = (
            model.piece(boards)
            + model.square
            + (model.castle(aux[:, 0]) + model.ep(aux[:, 1]))[:, None]
        )
        tokens = torch.cat([x, model.think.expand(2, -1, -1)], 1)
        first, _ = model.blocks[0](tokens, None, None)
        torch.testing.assert_close(feat["L0in"], x)
        torch.testing.assert_close(feat["block1"], first[:, :64])

    def test_auc_and_ap_group_ties(self):
        self.assertEqual(auc_ap(np.array([1, 0, 0, 0]), np.ones(4)), (0.5, 0.25))

    def test_disable_only_square_bce(self):
        cfg = PawnV3Config(dim=16, heads=2, layers=1, gab=False)
        model = PawnV3Transformer(cfg)
        records = np.zeros(2, dtype=REC_DT_V2)
        records["q_idx"][:] = IDX_PAD
        records["q_cp"][:] = CP_PAD
        records["q_idx"][:, 0] = 12 * 64 + 20
        records["q_cp"][:, 0] = 0
        records["num_pvs"] = records["num_scored"] = 1
        records["reply_idx"] = 52 * 64 + 36
        raw = torch.from_numpy(records.view("u1").reshape(2, -1))
        tables = LossHelperTables("cpu", cfg.n_hl_bins, cfg.hl_sigma_bins)
        for enabled in (True, False):
            model.zero_grad(set_to_none=True)
            loss_cfg = LossV3Config(mirror_aug=False, aux_sq_loss=enabled)
            loss, _ = compute_losses_v3(model, raw, loss_cfg, tables, aux_w=0.08)
            loss.backward()
            self.assertEqual(model.aux_sq.weight.grad is not None, enabled)
            for head in (model.aux_flag, model.rep_q, model.rep_k):
                self.assertGreater(head.weight.grad.abs().sum().item(), 0)


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.shard = str(root / "train_00000.bin")
        self.val = str(root / "val.bin")
        self.index = root / "holdout.json"
        raw = np.zeros((12, REC_DT_V2.itemsize), dtype="u1")
        raw[:, 0] = np.arange(12)
        raw.tofile(self.shard)
        raw[:1].tofile(self.val)
        self.skip = [0, 3, 6, 10]  # includes a banned donor in the tail
        self.expected = [1, 2, 4, 5, 7, 8, 9, 11]

        def stamp(p):
            st = os.stat(p)
            return [st.st_size, st.st_mtime_ns]

        self.index.write_text(
            json.dumps(
                {
                    "version": 1,
                    "holdouts": {self.val: stamp(self.val)},
                    "shards": {
                        self.shard: {
                            "signature": stamp(self.shard),
                            "exclude": self.skip,
                        }
                    },
                }
            )
        )

    def test_stale_or_unscanned_data_rejected(self):
        for files in ([], [self.shard, "extra.bin"]):
            with self.assertRaises(ValueError):
                load_holdout_index(self.index, files)
        with self.assertRaises(ValueError):
            load_holdout_index(self.index, [self.shard], "other-puzzles.csv")
        Path(self.val).write_bytes(b"")
        with self.assertRaises(ValueError):
            load_holdout_index(self.index, [self.shard])

    def test_cpu_and_ring_retain_each_clean_row_once(self):
        excluded, _ = load_holdout_index(self.index, [self.shard])
        batch = next(iter_raw_batches([self.shard], 8, 0, "cpu", excluded))[-1]
        self.assertEqual(sorted(batch[:, 0].tolist()), self.expected)
        # Exercise the production prefetch function on CPU, including shard weights.
        loader = AsyncGPURingLoaderV2.__new__(AsyncGPURingLoaderV2)
        loader.rec_size = REC_DT_V2.itemsize
        loader.chunk_bytes = 2 * REC_DT_V2.itemsize
        loader.chunks_per_ring = 4
        loader.repairs = [chunk_repairs(self.shard, self.skip, 2)]
        loader.pass_idx = loader.chunk_cursor = loader.ring_idx = loader.seed = 0
        loader._buf_meta = [None]
        loader.mvs = [memoryview(bytearray(4 * loader.chunk_bytes))]
        loader.base_chunks = np.array(
            [(0, i * loader.chunk_bytes) for i in range(4)] * 2
        )
        loader._build_pass_order(0)
        rows = []
        with open(self.shard, "rb") as f:
            loader.fds = [f.fileno()]
            for _ in range(2):
                loader._fill_buf(0)
                rows.extend(
                    np.frombuffer(loader.mvs[0], dtype=REC_DT_V2)["boards"][
                        :, 0
                    ].tolist()
                )
        self.assertEqual(sorted(rows), sorted(self.expected * 2))


def _randomize_v5_weights(model: PawnV3Transformer, seed: int = 42):
    """Give zero-init v5 tensors realistic non-zero weights for parity testing."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in (
                "proj.weight", "down.weight", "geo_mix", "geo_scalars",
                "skip_", "mask_", "kr_", "loop_step", "promo_q", "templates.bias",
            )):
                p.normal_(mean=0.0, std=0.15, generator=g)


class V5ArchitectureAndParityTests(unittest.TestCase):
    def test_v5_stage1_parameter_counts(self):
        cases = [
            (PawnV3Config(dim=96, heads=6, layers=7, mlp_mult=1.5), 742795),
            (PawnV3Config(dim=96, heads=6, layers=7, mlp_mult=1.5, geo_pack="los4_att2", geo_mode="coupled"), 751195),
            (PawnV3Config(dim=96, heads=6, layers=7, mlp_mult=1.5, geo_pack="los4_att2", geo_mode="decoupled"), 751111),
            (PawnV3Config(dim=96, heads=6, layers=7, mlp_mult=1.5, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled"), 685388),
            (PawnV3Config(dim=96, heads=6, layers=8, mlp_mult=1.25, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled"), 721341),
            (PawnV3Config(dim=96, heads=6, layers=8, mlp_mult=1.25, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled", think_concat=True, attn_skip_layers=(7,)), 739797),
            (PawnV3Config(dim=96, heads=6, layers=8, mlp_mult=1.25, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled", think_concat=True, attn_skip_layers=(7,), input_masks="full"), 740565),
            (PawnV3Config(dim=96, heads=6, layers=8, mlp_mult=4 / 3, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled"), 739773),
        ]
        for cfg, expected_stage1 in cases:
            m = PawnV3Transformer(cfg, use_triton_attn=False)
            _, s1 = export_counts(m)
            self.assertEqual(s1, expected_stage1, f"failed param count for {cfg}")

    def test_geo_mirror_commutation(self):
        rng = np.random.default_rng(7)
        # Random legal-ish tokens (0..12)
        b_np = rng.integers(0, 13, size=(16, 64), dtype=np.int64)
        b = torch.from_numpy(b_np)
        b_mir = b.reshape(-1, 8, 8).flip(-1).reshape(-1, 64)
        tables = GeometryTables()
        m1 = compute_geo_maps(b, GEO_CHANNELS, tables)
        m2 = compute_geo_maps(b_mir, GEO_CHANNELS, tables)
        # Mirroring a pair map (B, C, 64, 64) mirrors both from and to files.
        m1_mir = m1.reshape(16, len(GEO_CHANNELS), 8, 8, 8, 8).flip(3).flip(5).reshape(16, len(GEO_CHANNELS), 64, 64)
        torch.testing.assert_close(m2, m1_mir)

    def test_t2_zero_init_and_dueling_bound(self):
        torch.manual_seed(0)
        cfg_base = PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False)
        cfg_skip = PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False, attn_skip_layers=(1,))
        m0 = PawnV3Transformer(cfg_base, use_triton_attn=False).eval()
        m1 = PawnV3Transformer(cfg_skip, use_triton_attn=False).eval()
        m1.load_state_dict(m0.state_dict(), strict=False)
        boards = torch.randint(0, 13, (4, 64))
        aux = torch.zeros((4, 2), dtype=torch.long)
        q_in = torch.full((4, 12), IDX_PAD, dtype=torch.long)
        q_in[:, 0] = 48 * 64 + 56
        q_in[:, 1] = (48 * 64 + 56) | (1 << 12)
        o0 = m0(boards, aux, q_idx=q_in)
        o1 = m1(boards, aux, q_idx=q_in)
        torch.testing.assert_close(o0["pol"], o1["pol"])
        torch.testing.assert_close(o0["q_logits"], o1["q_logits"])

        # Non-zero skip weights must still preserve dueling non-positive advantage bound
        with torch.no_grad():
            m1.blocks[1].skip_q_fwd.fill_(1.5)
            m1.blocks[1].skip_q_rev.fill_(-1.2)
            m1.blocks[1].skip_pol_fwd.fill_(0.8)
            m1.blocks[1].skip_pol_rev.fill_(0.4)
        o2 = m1(boards, aux, q_idx=q_in)
        v_anchor = torch.logit(o2["wp_sf_hat"].clamp(1e-4, 1.0 - 1e-4)).unsqueeze(-1)
        self.assertTrue((o2["q_logits"] <= v_anchor + cfg_skip.eps_adv + 1e-5).all())
        # Underpromotion slots 4096..4287 share square-pair skip from (48, 56)
        delta_base = (o2["pol"][:, 48 * 64 + 56] - o0["pol"][:, 48 * 64 + 56])
        delta_under = (o2["pol"][:, 4096] - o0["pol"][:, 4096])
        torch.testing.assert_close(delta_under, delta_base)

    def test_t1_init_splitting_parity(self):
        torch.manual_seed(1)
        cfg_mean = PawnV3Config(dim=32, heads=2, layers=2, n_think=4, gab=False, split_vh=True, backbone_bf16=False)
        cfg_cat = PawnV3Config(dim=32, heads=2, layers=2, n_think=4, gab=False, split_vh=True, think_concat=True, backbone_bf16=False)
        m0 = PawnV3Transformer(cfg_mean, use_triton_attn=False).eval()
        m1 = PawnV3Transformer(cfg_cat, use_triton_attn=False).eval()
        sd = dict(m0.state_dict())
        for k in ("v1.weight", "v_wdl_in.weight", "v_err_in.weight", "v_mlh_in.weight"):
            sd[k] = sd[k].repeat(1, 4) / 4.0
        m1.load_state_dict(sd, strict=True)
        boards = torch.randint(0, 13, (4, 64))
        aux = torch.zeros((4, 2), dtype=torch.long)
        q_in = torch.full((4, 12), 100, dtype=torch.long)
        o0 = m0(boards, aux, return_aux=True, q_idx=q_in)
        o1 = m1(boards, aux, return_aux=True, q_idx=q_in)
        for key in ("val", "v_sf_bins", "v_wdl", "err", "mlh", "q_logits", "aux_flag"):
            torch.testing.assert_close(o0[key], o1[key], rtol=1e-4, atol=1e-5)

    def test_i1_eval_engine_and_loss_backward(self):
        cfg = PawnV3Config(
            dim=32, heads=2, layers=2, gab=True, rel_gab=True, geo_pack="los4_att2",
            input_masks="full", use_king_rel=True, attn_skip_layers=(1,), think_concat=True,
            backbone_bf16=False,
        )
        m = PawnV3Transformer(cfg, use_triton_attn=False)
        records = np.zeros(2, dtype=REC_DT_V2)
        records["boards"][:, 4] = 6
        records["boards"][:, 60] = 12
        records["boards"][:, 12] = 1
        records["q_idx"][:] = IDX_PAD
        records["q_cp"][:] = CP_PAD
        records["q_idx"][:, 0] = 12 * 64 + 28
        records["q_cp"][:, 0] = 50
        records["num_pvs"] = records["num_scored"] = 1
        records["reply_idx"] = 52 * 64 + 36
        raw = torch.from_numpy(records.view("u1").reshape(2, -1))
        tables = LossHelperTables("cpu", cfg.n_hl_bins, cfg.hl_sigma_bins)
        tot, _ = compute_losses_v3(m, raw, LossV3Config(mirror_aug=True), tables, aux_w=0.08)
        tot.backward()
        self.assertIsNotNone(m.mask_pinned.weight.grad)
        self.assertIsNotNone(m.kr_own_r.weight.grad)
        self.assertIsNotNone(m.blocks[1].skip_pol_fwd.grad)
        self.assertIsNotNone(m.blocks[0].gab.geo_mix.weight.grad)

        # Stripped Engine inference on live chess.Board
        m.strip_aux_heads()
        m.eval()
        eng = Engine(m, device="cpu")
        moves = eng.best_moves([chess.Board(), chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1")])
        self.assertEqual(len(moves), 2)

    def test_python_rust_v5_parity(self):
        infer_bin = Path(__file__).resolve().parent.parent / "target" / "release" / "infer"
        if not infer_bin.exists():
            self.skipTest(f"missing {infer_bin}; build with cargo build --release --bin infer")

        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",  # promotions + underpromotions
            "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",  # en passant
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 b - - 0 1",  # black stm, tactical checks/pins
        ]
        configs = [
            ("t2_skip", PawnV3Config(dim=32, heads=2, layers=2, gab=True, policy_dim=16, q_dim=16, attn_skip_layers=(1,), backbone_bf16=False)),
            ("i1_pe2", PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, input_masks="pe2", backbone_bf16=False)),
            ("i1_full", PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, input_masks="full", backbone_bf16=False)),
            ("i4_krel_only", PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, use_square=False, use_king_rel=True, backbone_bf16=False)),
            ("t1_concat", PawnV3Config(dim=32, heads=2, layers=2, gab=False, policy_dim=16, q_dim=16, split_vh=True, think_concat=True, backbone_bf16=False)),
            ("p2_decoupled", PawnV3Config(dim=32, heads=2, layers=2, gab=True, geo_pack="los4_att2", geo_mode="decoupled", policy_dim=16, q_dim=16, backbone_bf16=False)),
            ("p2_coupled", PawnV3Config(dim=32, heads=2, layers=2, gab=True, geo_pack="los4_att2", geo_mode="coupled", policy_dim=16, q_dim=16, backbone_bf16=False)),
            ("p2_static", PawnV3Config(dim=32, heads=2, layers=2, gab=True, geo_pack="los6_att2", geo_mode="static", policy_dim=16, q_dim=16, backbone_bf16=False)),
            ("p4_relgab", PawnV3Config(dim=32, heads=2, layers=2, gab=True, rel_gab=True, geo_pack="los4_att2_kray2", geo_mode="coupled", policy_dim=16, q_dim=16, backbone_bf16=False)),
            ("s4_loop", PawnV3Config(dim=32, heads=2, layers=3, gab=True, rel_gab=True, loop_block=1, attn_skip_layers=(2,), policy_dim=16, q_dim=16, backbone_bf16=False)),
            ("s5_h4_hd24", PawnV3Config(dim=96, heads=4, layers=2, mlp_mult=1.25, gab=True, rel_gab=True, geo_pack="los4_att2", policy_dim=32, q_dim=32, backbone_bf16=False)),
            ("v5_combined", PawnV3Config(dim=64, heads=4, layers=3, mlp_hid=80, gab=True, rel_gab=True, geo_pack="los4_att2", geo_mode="coupled", attn_skip_layers=(2,), input_masks="full", use_king_rel=True, think_concat=True, split_vh=True, policy_dim=16, q_dim=16, backbone_bf16=False)),
        ]

        with tempfile.TemporaryDirectory() as td:
            for tag, cfg in configs:
                torch.manual_seed(17)
                m = PawnV3Transformer(cfg, use_triton_attn=False).eval()
                _randomize_v5_weights(m, seed=17)
                # Strip training-only aux heads matching --stage1 export
                m.aux_sq = m.aux_flag = m.rep_q = m.rep_k = m.mlh_head = m.v_mlh_in = None
                m.cfg.use_aux = False
                fp_bin = os.path.join(td, f"{tag}_fp.bin")
                int8_bin = os.path.join(td, f"{tag}_int8.bin")
                export_model_to_pawn(m, fp_bin, int8=False, stage1=True)
                export_model_to_pawn(m, int8_bin, int8=True, stage1=True)

                for fen in fens:
                    board = chess.Board(fen)
                    p_arr, a_arr, flip = encode_board(board)
                    masks_np = compute_aux_masks(board, flip, need_checks=True)
                    p_t = torch.from_numpy(p_arr).long().unsqueeze(0)
                    a_t = torch.from_numpy(a_arr).long().unsqueeze(0)
                    m_t = torch.from_numpy(masks_np).unsqueeze(0) if cfg.input_masks != "none" else None

                    legal_mvs = list(board.legal_moves)
                    q_list = []
                    for mv in legal_mvs:
                        if board.is_castling(mv):
                            df = 6 if chess.square_file(mv.to_square) > chess.square_file(mv.from_square) else 2
                            to_sq = chess.square(df, chess.square_rank(mv.from_square))
                            f_i = (mv.from_square ^ 56) if flip else mv.from_square
                            t_i = (to_sq ^ 56) if flip else to_sq
                            sq_pair = f_i * 64 + t_i
                        else:
                            sq_pair = uci_to_idx(mv.uci(), flip)
                        pr = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}.get(mv.promotion, 0)
                        q_list.append(sq_pair | (pr << 12))
                    q_idx_t = torch.tensor([q_list], dtype=torch.long)

                    with torch.no_grad():
                        out = m(p_t, a_t, return_aux=False, q_idx=q_idx_t, masks=m_t)
                    py_pol = out["pol"][0].numpy()
                    py_slots = q_idx_to_policy_slot(q_idx_t)[0].numpy()
                    py_legal = py_pol[py_slots]
                    py_qwps = torch.sigmoid(out["q_logits"][0]).numpy()
                    wdl_p = torch.softmax(out["v_wdl"][0], dim=-1).numpy()
                    py_wp = float(wdl_p[0] + 0.5 * wdl_p[1])
                    py_err = float(torch.sigmoid(out["err"][0]))

                    # FP32 exact parity (INT8 and BF16 disabled)
                    env_fp = {**os.environ, "LINN_NO_INT8": "1", "LINN_NO_BF16": "1"}
                    proc = subprocess.run(
                        [str(infer_bin), fp_bin, fen, "--dump-v3"],
                        check=True, capture_output=True, text=True, env=env_fp,
                    )
                    lines = proc.stdout.strip().splitlines()
                    rust_masks = [int(x) for x in lines[0].split()[1:]]
                    py_masks = masks_np.view("<u8").reshape(4).tolist()
                    self.assertEqual(rust_masks, py_masks, f"{tag} mask mismatch on {fen}")
                    rs_wp, _, _, rs_err = [float(x) for x in lines[1].split()[1:]]
                    rs_pol4096 = np.array([float(x) for x in lines[2].split()[1:]], dtype=np.float32)
                    rs_map = {}
                    for ln in lines[3:]:
                        _, uci, l_s, q_s = ln.split()
                        rs_map[uci] = (float(l_s), float(q_s))
                    py_ucis = [mv.uci() for mv in legal_mvs]
                    self.assertEqual(set(rs_map), set(py_ucis), f"{tag} legal move set mismatch {fen}")
                    rs_legal = np.array([rs_map[u][0] for u in py_ucis], dtype=np.float32)
                    rs_qwps = np.array([rs_map[u][1] for u in py_ucis], dtype=np.float32)

                    self.assertLess(abs(py_wp - rs_wp), 1e-4, f"{tag} fp32 wp {fen}")
                    self.assertLess(abs(py_err - rs_err), 1e-4, f"{tag} fp32 err {fen}")
                    self.assertLess(float(np.max(np.abs(py_pol[:4096] - rs_pol4096))), 1e-3, f"{tag} fp32 pol4096 {fen}")
                    self.assertLess(float(np.max(np.abs(py_legal - rs_legal))), 1e-3, f"{tag} fp32 legal {fen}")
                    self.assertLess(float(np.max(np.abs(py_qwps - rs_qwps))), 1e-3, f"{tag} fp32 q {fen}")

                    # INT8+BF16 smoke/parity check (loose quantization tolerance)
                    proc_q = subprocess.run(
                        [str(infer_bin), int8_bin, fen, "--dump-v3"],
                        check=True, capture_output=True, text=True,
                    )
                    qlines = proc_q.stdout.strip().splitlines()
                    q_wp = float(qlines[1].split()[1])
                    q_map = {ln.split()[1]: float(ln.split()[2]) for ln in qlines[3:]}
                    q_legal = np.array([q_map[u] for u in py_ucis], dtype=np.float32)
                    self.assertLess(abs(py_wp - q_wp), 0.05, f"{tag} int8 wp {fen}")
                    self.assertLess(float(np.sqrt(np.mean((py_legal - q_legal) ** 2))), 0.15, f"{tag} int8 rmse {fen}")


class DistillationTests(unittest.TestCase):
    def test_distill_schema_alignment_and_mirror(self):
        self.assertEqual(DISTILL_REC_DT.itemsize, 640)
        for name, (dt, off) in DISTILL_REC_DT.fields.items():
            self.assertEqual(off % dt.alignment, 0, f"unaligned {name} at {off}")

        lut = torch.from_numpy(np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8))
        boards = torch.zeros((2, 64), dtype=torch.uint8)
        boards[:, 8] = 1
        masks = torch.zeros((2, 4, 8), dtype=torch.uint8)
        masks[:, 0, 1] = 1  # bit 8
        move_idx = torch.full((2, K_DISTILL), IDX_PAD, dtype=torch.int32)
        move_idx[:, 0] = (8 * 64 + 24) | (1 << 12)
        sf_best = torch.tensor([8 * 64 + 24, 8 * 64 + 24], dtype=torch.int32)
        aux = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.uint8)
        b2, m2, mv2, sb2 = apply_horizontal_mirror_distill(
            boards, masks, move_idx, sf_best, aux, lut, flip_mask=torch.tensor([True, True]),
        )
        self.assertEqual(int(b2[0, 15]), 1)
        self.assertEqual(int(mv2[0, 0]), (15 * 64 + 31) | (1 << 12))
        self.assertEqual(int(sb2[0]), 15 * 64 + 31)
        self.assertEqual(int(m2[0, 0, 1]), 0b10000000)  # bit 15
        self.assertEqual(int(b2[1, 8]), 1)  # castling blocks flip

    def test_distill_losses_renorm_residual_modec_and_unlabeled_mask(self):
        torch.manual_seed(0)
        cfg = PawnV3Config(dim=32, heads=2, layers=1, gab=False, policy_dim=16, q_dim=16, backbone_bf16=False)
        m = PawnV3Transformer(cfg, use_triton_attn=False)
        tables = LossHelperTables("cpu", cfg.n_hl_bins, cfg.hl_sigma_bins)

        arr = np.zeros(4, dtype=DISTILL_REC_DT)
        arr["boards"][:, 4] = 6; arr["boards"][:, 60] = 12; arr["boards"][:, 12] = 1
        arr["move_idx"][:] = IDX_PAD
        arr["move_idx"][:, 0] = 12 * 64 + 28
        arr["move_idx"][:, 1] = 12 * 64 + 20
        arr["move_idx"][:, 2] = 4 * 64 + 5
        arr["n_legal"][:] = 20
        arr["n_stored"][:] = 3
        arr["teacher_prob"][:, :3] = [0.6, 0.25, 0.05]
        arr["retained_mass"][:] = 0.90
        arr["teacher_q_wp"][:] = np.nan
        arr["teacher_q_wp"][:, 0] = 0.70
        arr["teacher_q_wp"][:, 1] = 0.50
        # Row 0 & 1 have >=2 visited moves; row 2 has 1 visited move (excluded from Mode-C KL!);
        # row 3 has unvisited slot 2 with NaN Q (must be masked out, never NaN loss!).
        arr["visit_count"][0, :3] = [30, 10, 0]
        arr["visit_count"][1, :3] = [20, 15, 5]
        arr["visit_count"][1, 2] = 5
        arr["teacher_q_wp"][1, 2] = 0.40
        arr["visit_count"][2, :3] = [10, 0, 0]
        arr["visit_count"][3, :3] = [10, 5, 0]
        arr["teacher_wdl"][:] = [0.6, 0.3, 0.1]
        arr["teacher_wp_sf"][:] = 0.75
        arr["sf_v_cp"][:] = CP_PAD
        arr["sf_best_idx"][:] = IDX_PAD

        raw = torch.from_numpy(arr.view("u1").reshape(4, 640))
        for mode, trunc in (("forward", "renorm"), ("forward", "residual"), ("visit_prop", "renorm"), ("search_q", "renorm")):
            m.zero_grad(set_to_none=True)
            dcfg = DistillLossConfig(
                target_mode=mode, trunc_mode=trunc, mirror_aug=False,
                w_hard_pol=0.5, w_hard_v=0.5,
            )
            tot, met = compute_losses_distill(m, raw, dcfg, tables, aux_w=0.05)
            self.assertTrue(torch.isfinite(tot), f"non-finite loss for {mode}/{trunc}")
            self.assertEqual(float(met["rep"]), 0.0)  # unlabeled SF terms must stay 0
            tot.backward()

    def test_end_to_end_dump_distill_and_label(self):
        dump_bin = Path(__file__).resolve().parent.parent / "target" / "release" / "dump_distill"
        if not dump_bin.exists():
            self.skipTest(f"missing {dump_bin}; build with cargo build --release --bin dump_distill")
        with tempfile.TemporaryDirectory() as td:
            shard_dir = Path(td) / "shards"
            shard_dir.mkdir()
            arr = np.zeros(4, dtype=REC_DT_V2)
            # Valid startpos-like canonical boards with different pawns
            for i in range(4):
                arr["boards"][i, 4] = 6; arr["boards"][i, 60] = 12
                arr["boards"][i, 8 + i] = 1; arr["boards"][i, 55 - i] = 7
                arr["q_idx"][i, :] = IDX_PAD; arr["q_cp"][i, :] = CP_PAD
                arr["q_idx"][i, 0] = (8 + i) * 64 + (24 + i); arr["q_cp"][i, 0] = 30
                arr["v_cp"][i] = 30; arr["num_pvs"][i] = 1; arr["num_scored"][i] = 1
                arr["reply_idx"][i] = IDX_PAD; arr["wdl_game"][i] = 255; arr["plies_left"][i] = 255
            arr.tofile(shard_dir / "train_00000.bin")

            # Build teacher .pt and .bin
            t_cfg = PawnV3Config(dim=32, heads=2, layers=2, gab=True, rel_gab=True, geo_pack="los4_att2", policy_dim=16, q_dim=16, backbone_bf16=False)
            teacher = PawnV3Transformer(t_cfg, use_triton_attn=False).eval()
            t_pt = Path(td) / "teacher.pt"
            from model import save_v3_checkpoint
            save_v3_checkpoint(teacher, str(t_pt))
            teacher.aux_sq = teacher.aux_flag = teacher.rep_q = teacher.rep_k = teacher.mlh_head = teacher.v_mlh_in = None
            teacher.cfg.use_aux = False
            t_bin = Path(td) / "teacher.bin"
            export_model_to_pawn(teacher, str(t_bin), int8=False, stage1=True)

            base_bin = Path(td) / "base.bin"
            modec_bin = Path(td) / "modec.bin"
            fwd_bin = Path(td) / "fwd.bin"
            subprocess.run([str(dump_bin), "--mode", "boards", "--data", str(shard_dir), "--out", str(base_bin)], check=True)
            subprocess.run([str(dump_bin), "--mode", "modec", "--net", str(t_bin), "--data", str(shard_dir), "--out", str(modec_bin), "--nodes", "16", "--workers", "2"], check=True)
            subprocess.run([sys.executable, "training/label_distill.py", "--ckpt", str(t_pt), "--in", str(base_bin), "--out", str(fwd_bin), "--device", "cpu"], check=True)
            subprocess.run([sys.executable, "training/label_distill.py", "--entropy-report", str(modec_bin)], check=True)

            fwd_mm = np.memmap(fwd_bin, dtype=DISTILL_REC_DT, mode="r")
            mc_mm = np.memmap(modec_bin, dtype=DISTILL_REC_DT, mode="r")
            self.assertEqual(len(fwd_mm), 4)
            self.assertEqual(len(mc_mm), 4)
            # Visited Mode-C Q must lie in [0, 1]
            vis = mc_mm["visit_count"] > 0
            q_v = mc_mm["teacher_q_wp"][vis].astype(np.float32)
            self.assertTrue(np.isfinite(q_v).all() and (q_v >= 0.0).all() and (q_v <= 1.0).all())
            self.assertTrue((fwd_mm["retained_mass"] > 0.99).all())


class LrCycleTests(unittest.TestCase):
    """Cyclic WSD layout: cycles=1 must reproduce legacy WSD; cycles>1 reheats."""

    def test_single_cycle_matches_legacy_wsd(self):
        from train import cycle_layout

        for total in (9765, 39062, 1000):
            decay_start = int(0.75 * total)
            for s in range(0, total, 37):
                f, c, in_decay, frac = cycle_layout(s, total, 1, 0.05, 500, 0.05)
                legacy = 1.0 if s < decay_start else max(0.05, 1.0 - (s - decay_start) / max(1, total - decay_start))
                self.assertAlmostEqual(f, legacy, places=12)
                self.assertEqual(c, 0)
                self.assertEqual(in_decay, s >= decay_start)

    def test_two_cycles_decay_hold_and_reheat(self):
        from train import cycle_boundaries, cycle_layout

        total, cycles = 39062, 2
        bounds = cycle_boundaries(total, cycles, 0.05)
        self.assertEqual(len(bounds), 2)
        (s0, l0, d0, dl0, h0), (s1, l1, d1, dl1, h1) = bounds
        self.assertEqual((s1, h1), (l0, 0))
        self.assertGreater(h0, 0)
        # Cycle 0 decays to lr_min and holds there until the boundary.
        f_end0, c0, in0, _ = cycle_layout(s0 + l0 - 1, total, cycles, 0.05, 500, 0.05)
        self.assertEqual((c0, f_end0), (0, 0.05))
        self.assertTrue(in0)
        # Reheat: cycle 1 starts at lr_min and ramps back toward 1.0.
        f_start1, c1, _, _ = cycle_layout(s1, total, cycles, 0.05, 500, 0.05)
        f_ramp, _, _, _ = cycle_layout(s1 + 250, total, cycles, 0.05, 500, 0.05)
        f_plateau, _, in_p, _ = cycle_layout(s1 + d1 - 1, total, cycles, 0.05, 500, 0.05)
        self.assertEqual((c1, f_start1), (1, 0.05))
        self.assertTrue(0.05 < f_ramp < 1.0)
        self.assertEqual((f_plateau, in_p), (1.0, False))
        # Final step decays to lr_min inside cycle 1 decay.
        f_last, c_last, in_last, frac_last = cycle_layout(total - 1, total, cycles, 0.05, 500, 0.05)
        self.assertEqual((c_last, f_last), (1, 0.05))
        self.assertTrue(in_last)
        # Last loop step is total-1, one step before frac reaches 1.0.
        self.assertAlmostEqual(frac_last, (dl1 - 1) / dl1, places=12)
        # Disabling cycles (the pre-change behavior) never reheats: this is the
        # regression guard — forcing cycles=1 must fail the reheat assertions above.
        f_no_reheat, c_no, _, _ = cycle_layout(s1, total, 1, 0.05, 500, 0.05)
        self.assertEqual(c_no, 0)
        self.assertEqual(f_no_reheat, 1.0)  # legacy still plateauing at max LR
        self.assertNotEqual(f_no_reheat, f_start1)  # cycles=2 reheated to lr_min


class GeoPopcountTests(unittest.TestCase):
    """Popcount LOS/attack maps must match an independent ray-walk reference exactly."""

    @staticmethod
    def _reference(boards_np, tables):
        B = boards_np.shape[0]
        out = {name: np.zeros((B, 64, 64), dtype=bool) for name in GEO_CHANNELS}
        knight = tables.knight_m.cpu().numpy() > 0
        king = tables.king_m.cpu().numpy() > 0
        owncap = tables.owncap_m.cpu().numpy() > 0
        oppcap = tables.oppcap_m.cpu().numpy() > 0
        for b in range(B):
            tok = boards_np[b]
            occ = tok != 0
            for i in range(64):
                ri, ci = divmod(i, 8)
                for j in range(64):
                    if i == j:
                        continue
                    rj, cj = divmod(j, 8)
                    dr, dc = rj - ri, cj - ci
                    orth = dr == 0 or dc == 0
                    diag = abs(dr) == abs(dc)
                    if not (orth or diag):
                        continue
                    sr = (dr > 0) - (dr < 0)
                    sc = (dc > 0) - (dc < 0)
                    cnt = 0
                    for k in range(1, max(abs(dr), abs(dc))):
                        if occ[(ri + sr * k) * 8 + (ci + sc * k)]:
                            cnt += 1
                    pre = "los_orth" if orth else "los_diag"
                    out[f"{pre}0" if cnt == 0 else f"{pre}1" if cnt == 1 else f"{pre}2"][b, i, j] = True
                    t = int(tok[i])
                    typ = (t - 1) % 6 if t > 0 else -1
                    is_att = (
                        (orth and cnt == 0 and typ in (3, 4))
                        or (diag and cnt == 0 and typ in (2, 4))
                    )
                    out["att"][b, i, j] = bool(is_att)
                # leapers (static tables define the offsets)
                t = int(tok[i])
                if t > 0:
                    typ = (t - 1) % 6
                    if typ == 1:
                        out["att"][b, i] |= knight[i]
                    elif typ == 5:
                        out["att"][b, i] |= king[i]
                    if t == 1:
                        out["att"][b, i] |= owncap[i]
                    elif t == 7:
                        out["att"][b, i] |= oppcap[i]
            out["att_t"][b] = out["att"][b].T
            xray1 = out["los_orth1"][b] | out["los_diag1"][b]
            for name, ktok in (("king_ray_own", 6), ("king_ray_opp", 12)):
                is_k = tok == ktok
                out[name][b] = xray1 & (is_k[:, None] | is_k[None, :])
        return out

    def test_popcount_maps_match_reference(self):
        from geometry import compute_geo_maps

        rng = np.random.default_rng(7)
        boards_np = rng.integers(0, 13, size=(5, 64))
        # Guarantee kings present so king_ray channels are exercised.
        boards_np[:, 0] = 6
        boards_np[:, 63] = 12
        tables = GeometryTables()
        ref = self._reference(boards_np, tables)
        got = compute_geo_maps(torch.from_numpy(boards_np), GEO_CHANNELS, tables)
        self.assertEqual(got.dtype, torch.float32)
        for ci, name in enumerate(GEO_CHANNELS):
            self.assertTrue(
                np.array_equal(got[:, ci].numpy() > 0, ref[name]),
                f"channel {name} mismatch",
            )
        got_bf16 = compute_geo_maps(
            torch.from_numpy(boards_np), GEO_CHANNELS, tables, dtype=torch.bfloat16
        )
        self.assertEqual(got_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(got_bf16.float(), got))


if __name__ == "__main__":
    unittest.main()
