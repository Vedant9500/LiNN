#!/usr/bin/env python3
"""Export LiNN v3 checkpoint (.pt) -> Rust PAWN1 (fp32) or PAWN2 (int8) binary.

Modes:
  default (Stage 0): strips all v3 & aux heads (`151` tensors, exact `lily_v2` layout).
  --stage1: keeps live v3 heads (`pk_under`, `v_sf_bins`, `v_wdl`, `err_head`, `aq`,
            `ak`, `promo_q`) while stripping training-only aux heads (`aux_sq`,
            `aux_flag`, `rep_q`, `rep_k`).
"""
import argparse
import os
import struct

import torch

from model_v3 import PawnV3Config, PawnV3Transformer


def quantize_per_row(v: torch.Tensor):
    with torch.no_grad():
        w = v.float()
        max_abs = w.reshape(w.shape[0], -1).abs().max(dim=1).values
        scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp((w / scales.view(-1, 1)).round(), -127, 127).to(torch.int8)
        return q, scales.float()


def should_quantize(name: str, v: torch.Tensor) -> bool:
    if v.ndim != 2:
        return False
    return name.startswith("blocks.") or name == "templates.weight"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--stage1", action="store_true")
    args = ap.parse_args()

    payload = torch.load(args.inp, map_location="cpu", weights_only=True)
    cfg_d = dict(payload["cfg"])
    if args.stage1:
        assert "v_sf_bins.weight" in payload["sd"] and "aq.weight" in payload["sd"], (
            "checkpoint does not contain Stage-1 v3 heads"
        )
        cfg_d["use_v3_heads"] = True
        # Rust hard-codes EPS_ADV_V3 = 0.05 (pawn_net.rs); the binary carries no
        # cfg, so a different training eps_adv would silently shift all Q wps.
        assert abs(float(cfg_d.get("eps_adv", 0.05)) - 0.05) < 1e-9, (
            f"eps_adv={cfg_d.get('eps_adv')} != 0.05 hard-coded in Rust loader"
        )
    model = PawnV3Transformer(PawnV3Config(**cfg_d))
    # strict: a missing tensor must fail loudly here, not export random weights
    # that Rust then loads silently (truncated stack / dead underpromo head).
    model.load_state_dict(payload["sd"], strict=True)
    if args.stage1:
        model.aux_sq = None
        model.aux_flag = None
        model.rep_q = None
        model.rep_k = None
        model.mlh_head = None
        model.v_mlh_in = None
        model.cfg.use_aux = False
    else:
        model.strip_aux_heads()
    model.eval()

    sd = model.state_dict()
    magic = b"PAWN2" if args.int8 else b"PAWN1"
    total = sum(v.numel() for v in sd.values())
    n_q = n_f32 = 0
    with open(args.out, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<I", len(sd)))
        for k, v in sd.items():
            v = v.contiguous()
            nb = k.encode()
            assert len(nb) < 256, k
            f.write(struct.pack("B", len(nb)))
            f.write(nb)
            assert v.ndim < 256
            f.write(struct.pack("B", v.ndim))
            for d in v.shape:
                f.write(struct.pack("<I", d))
            if args.int8 and should_quantize(k, v):
                q, scales = quantize_per_row(v)
                f.write(struct.pack("B", 1))
                f.write(q.numpy().tobytes())
                f.write(struct.pack("<I", scales.numel()))
                f.write(scales.numpy().tobytes())
                n_q += 1
            else:
                if args.int8:
                    f.write(struct.pack("B", 0))
                f.write(v.float().numpy().tobytes())
                n_f32 += 1
    mb = os.path.getsize(args.out) / 1e6
    print(
        f"export {args.inp} -> {args.out} ({magic.decode()}, stage={'1' if args.stage1 else '0'}): "
        f"{len(sd)} tensors ({n_q} int8, {n_f32} fp32), {total:,} params, {mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
