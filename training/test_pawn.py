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


def test_sdpa_bf16_and_cpu_fp32():
    if torch.cuda.is_available():
        m = PawnTransformer(trackb_config(), use_triton_attn=False).to("cuda")
        boards = torch.randint(0, 13, (4, 64), device="cuda")
        aux = torch.zeros(4, 2, dtype=torch.long, device="cuda")
        orig_sdpa = F.scaled_dot_product_attention
        seen = []
        def wrap(q, k, v, **kw):
            seen.append((q.dtype, k.dtype, v.dtype, kw["attn_mask"].dtype))
            return orig_sdpa(q, k, v, **kw)
        F.scaled_dot_product_attention = wrap
        try:
            with torch.no_grad():
                m(boards, aux, return_aux=True)
        finally:
            F.scaled_dot_product_attention = orig_sdpa
        assert seen and all(dt == torch.bfloat16 for tup in seen for dt in tup), seen
    # CPU inference must stay fp32 even when backbone_bf16=True.
    mc = PawnTransformer(trackb_config()).cpu().eval()
    pol, val = mc(torch.randint(0, 13, (2, 64)), torch.zeros(2, 2, dtype=torch.long))
    assert pol.dtype == torch.float32 and val.dtype == torch.float32
    print("sdpa bf16 + cpu fp32 ok")


def test_triton_attn_and_unpack_parity():
    if not torch.cuda.is_available():
        return
    import copy
    from train_pawn import REC_DT, pack_host_batch, to_device_batch, unpack_raw_records_gpu
    torch.manual_seed(123)
    m_sdpa = PawnTransformer(trackb_config(), use_triton_attn=False).to("cuda")
    m_triton = copy.deepcopy(m_sdpa)
    for b in m_triton.blocks:
        b.use_triton_attn = True
    boards = torch.randint(0, 13, (8, 64), device="cuda")
    aux = torch.zeros(8, 2, dtype=torch.long, device="cuda")
    p1, v1, a1, f1 = m_sdpa(boards, aux, return_aux=True)
    p2, v2, a2, f2 = m_triton(boards, aux, return_aux=True)
    assert (p1 - p2).abs().max().item() < 0.15, (p1 - p2).abs().max().item()
    assert (v1 - v2).abs().max().item() < 1e-2, (v1 - v2).abs().max().item()
    (p1.mean() + v1.mean() + a1.mean() + f1.mean()).backward()
    (p2.mean() + v2.mean() + a2.mean() + f2.mean()).backward()
    assert (m_sdpa.blocks[0].qkv.weight.grad - m_triton.blocks[0].qkv.weight.grad).abs().max().item() < 1e-2

    # Bit-exact parity of GPU uint8 struct unpack vs pack_host_batch
    rng = np.random.default_rng(9)
    arr = np.zeros(16, dtype=REC_DT)
    arr["boards"] = rng.integers(0, 13, size=(16, 64), dtype=np.uint8)
    arr["aux"][:, 0] = rng.integers(0, 16, size=16, dtype=np.uint8)
    arr["aux"][:, 1] = rng.integers(0, 9, size=16, dtype=np.uint8)
    arr["pol_idx"][:, :3] = rng.integers(0, 4096, size=(16, 3), dtype=np.uint16)
    arr["pol_idx"][:, 3:] = 65535
    arr["pol_p"][:, :3] = np.float16(0.33)
    arr["value"] = np.float16(0.625)
    arr["masks"] = rng.integers(0, 2**63, size=(16, 4), dtype=np.uint64)
    arr["flags"] = rng.integers(0, 8, size=16, dtype=np.uint8)
    hb = to_device_batch(pack_host_batch(arr, pin=False), "cuda")
    gb = unpack_raw_records_gpu(torch.from_numpy(arr.view(np.uint8).reshape(16, 121)).to("cuda"))
    assert torch.equal(hb[0].long(), gb[0])
    assert torch.equal(hb[1].long(), gb[1])
    assert torch.equal(hb[2].long().masked_fill(hb[2].long() == 65535, 0), gb[2])
    assert torch.equal(hb[3].float(), gb[3])
    assert torch.equal(hb[4].float(), gb[4])
    assert torch.equal(hb[5], gb[5])
    assert torch.equal(hb[6], gb[6])
    print("triton attn + gpu unpack parity ok")


def test_multishard_and_resume():
    import itertools, os, subprocess, sys, tempfile
    from train_pawn import REC_DT, iter_mixed_batches
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(7)
        for name in ["val.bin", "train_00000.bin", "train_00001.bin", "train_00002.bin"]:
            arr = np.zeros(64, dtype=REC_DT)
            arr["boards"] = rng.integers(0, 13, size=(64, 64), dtype=np.uint8)
            arr["pol_idx"][:, 0] = rng.integers(0, 4096, size=64, dtype=np.uint16)
            arr["pol_idx"][:, 1:] = 65535
            arr["pol_p"][:, 0] = np.float16(1.0)
            arr["value"] = np.float16(0.5)
            arr["masks"] = rng.integers(0, 2**63, size=(64, 4), dtype=np.uint64)
            arr["flags"] = rng.integers(0, 8, size=64, dtype=np.uint8)
            arr.tofile(os.path.join(td, name))
        files = sorted(os.path.join(td, f"train_{i:05d}.bin") for i in range(3))
        # Verify deterministic resume of iter_mixed_batches.
        full = list(itertools.islice(iter_mixed_batches(files, batch_size=32, mix_shards=2, seed=11), 6))
        p, g, gs, _ = full[2]
        resumed = list(itertools.islice(iter_mixed_batches(
            files, batch_size=32, mix_shards=2, seed=11,
            start_pass=p, start_group=g, start_group_step=gs), 3))
        assert len(resumed) == 3
        for a, b in zip(full[3:6], resumed):
            assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
            for ta, tb in zip(a[3], b[3]):
                assert torch.equal(ta, tb)
        # End-to-end train + resume via CLI (4 steps -> resume -> 6 steps).
        out = os.path.join(td, "run")
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "train_pawn.py"),
               "--data", td, "--preset", "pawn", "--batch", "32", "--mix-shards", "2",
               "--eval-every", "2", "--log-every", "2", "--out", out]
        subprocess.run(cmd + ["--positions", "128"], check=True, capture_output=True)
        ck1 = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=True)
        assert ck1["step"] == 4 and "best_val" in ck1
        subprocess.run(cmd + ["--positions", "192", "--resume", os.path.join(out, "last.pt")],
                       check=True, capture_output=True)
        ck2 = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=True)
        assert ck2["step"] == 6
    print("multishard + resume ok")


def test_mars_optimizer_smoke():
    from optim_pawn import AdEMAMix, MARSMuon
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = PawnTransformer(pawn_config()).to(dev)
    mu_p = [p for n, p in m.named_parameters()
            if n.startswith("blocks.") and p.ndim == 2 and any(k in n for k in (".qkv.", ".proj.", ".up.", ".down."))]
    ad_p = [p for n, p in m.named_parameters()
            if not (n.startswith("blocks.") and p.ndim == 2 and any(k in n for k in (".qkv.", ".proj.", ".up.", ".down.")))]
    opt_m = MARSMuon(mu_p, lr=0.02)
    opt_a = AdEMAMix(ad_p, lr=3e-3)
    boards = torch.randint(0, 13, (64, 64), device=dev)
    aux = torch.zeros(64, 2, dtype=torch.long, device=dev)
    target = torch.randint(0, 4096, (64,), device=dev)
    losses = []
    for _ in range(30):
        pol, val = m(boards, aux)
        loss = F.cross_entropy(pol, target) + 0.5 * F.binary_cross_entropy_with_logits(
            val, torch.full((64,), 0.5, device=dev))
        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_m.step(); opt_a.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0], losses
    print(f"mars_hybrid smoke {losses[0]:.3f} -> {losses[-1]:.3f}")


if __name__ == "__main__":
    test_param_counts()
    test_forward_shapes()
    test_sdpa_bf16_and_cpu_fp32()
    test_triton_attn_and_unpack_parity()
    test_encode_parity()
    test_overfit_smoke()
    test_mars_optimizer_smoke()
    test_multishard_and_resume()
    print("ALL OK")
