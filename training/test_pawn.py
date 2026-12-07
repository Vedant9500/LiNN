#!/usr/bin/env python3
"""Smoke tests for Track B model + encoding (run: python3 test_pawn.py).

Gates: pawn preset param count == upstream 942,057; Track B within
2.5M-4M params and <15MB bf16; forward/aux shapes; encode_fen parity vs an
independent python-chess computation; tiny synthetic overfit (loss drops).
"""
import chess
import numpy as np
import torch
import torch.nn.functional as F

from model_pawn import (PawnTransformer, count_params, pawn_config,
                        trackb_config)
from pawn_board import (OWN, OPP, encode_board, encode_fen, idx_to_squares,
                        legal_move_indices, uci_to_idx)


def independent_encode(board: chess.Board):
    """Recompute STM-canonical tokens straight from piece_map (no encode_fen)."""
    flip = board.turn == chess.BLACK
    out = np.zeros(64, np.uint8)
    for sq, pc in board.piece_map().items():
        i = sq ^ 56 if flip else sq
        letter = "PNBRQK"[pc.piece_type - 1]
        mine = (pc.color == board.turn)
        out[i] = (OWN if mine else OPP)[letter]
    return out, flip


def test_param_counts():
    p = count_params(PawnTransformer(pawn_config()))
    assert p == 942057, f"pawn preset {p} != 942057 (upstream 942K)"
    t = count_params(PawnTransformer(trackb_config()))
    assert 2_500_000 <= t <= 4_000_000, t
    assert t * 2 / 1e6 < 15.0, f"bf16 MB {t*2/1e6:.2f} >= 15"
    print(f"params pawn={p:,} trackb={t:,} trackb_bf16={t*2/1e6:.2f}MB")


def test_forward_shapes():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for cfg in (pawn_config(), trackb_config()):
        m = PawnTransformer(cfg).to(dev)
        boards = torch.randint(0, 13, (4, 64), device=dev)
        aux = torch.randint(0, 16, (4, 2), device=dev)
        aux[:, 1] = torch.randint(0, 9, (4,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            pol, val, aux_sq, aux_flag = m(boards, aux, return_aux=True) \
                if cfg.use_aux else (*m(boards, aux), None, None)
        assert pol.shape == (4, 4096) and val.shape == (4,)
        assert pol.dtype == torch.float32 and val.dtype == torch.float32
        if cfg.use_aux:
            assert aux_sq.shape == (4, 64, 4) and aux_flag.shape == (4, 3)
            m.strip_aux_heads()
            pol2, val2 = m(boards, aux)
            assert pol2.shape == (4, 4096)
        loss = pol.mean() + val.mean()
        loss.backward()
        # Bilinear head must actually train (not a dead additive path).
        assert m.pq.weight.grad is not None and m.pq.weight.grad.abs().sum() > 0
    print("forward shapes ok")


def test_encode_parity():
    rng = np.random.default_rng(3)
    boards = [chess.Board()]
    for _ in range(60):
        b = chess.Board()
        for _ in range(int(rng.integers(0, 40))):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[int(rng.integers(len(ms)))])
        boards.append(b)
    import csv
    with open("/mnt/games/linn-trackb/data/puzzles.csv") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= 40:
                break
            boards.append(chess.Board(row["FEN"]))
    for b in boards:
        enc, c, e, flip = encode_fen(b.fen())
        exp, eflip = independent_encode(b)
        assert flip == eflip
        assert (enc == exp).all(), b.fen()
        # castling bits vs python-chess rights
        stm, opp = b.turn, not b.turn
        bits = (b.has_kingside_castling_rights(stm), b.has_queenside_castling_rights(stm),
                b.has_kingside_castling_rights(opp), b.has_queenside_castling_rights(opp))
        assert c == sum(int(x) << i for i, x in enumerate(bits)), (b.fen(), c, bits)
        for idx, mv in legal_move_indices(b, flip):
            f, t = idx_to_squares(idx, flip)
            assert (f, t) == (mv.from_square, mv.to_square)
            assert idx == uci_to_idx(mv.uci(), flip)
    print(f"encode parity ok over {len(boards)} boards")


def test_overfit_smoke():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = PawnTransformer(pawn_config()).to(dev)
    g = torch.Generator().manual_seed(0)
    boards = torch.randint(0, 13, (128, 64), generator=g).to(dev)
    aux = torch.zeros(128, 2, dtype=torch.long, device=dev)
    target = torch.randint(0, 4096, (128,), generator=g).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(120):
        pol, val = m(boards, aux)
        loss = F.cross_entropy(pol, target) + 0.5 * F.binary_cross_entropy_with_logits(
            val, torch.rand(128, device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"overfit loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.6 * losses[0], losses


if __name__ == "__main__":
    test_param_counts()
    test_forward_shapes()
    test_encode_parity()
    test_overfit_smoke()
    print("ALL OK")
