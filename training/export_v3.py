#!/usr/bin/env python3
"""Export LiNN v3 Stage-0 checkpoint (.pt) -> Rust PAWN1 (fp32) or PAWN2 (int8) binary.

Strips all training-only v3 & auxiliary heads (`strip_aux_heads()`), leaving the
exact `PAWN1`/`PAWN2` tensor set expected by `src/pawn_net.rs`.
"""
import argparse
import os
import struct

import torch

from model_v3 import load_v3_checkpoint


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
    args = ap.parse_args()

    model = load_v3_checkpoint(args.inp, device="cpu", stripped=True)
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
        f"export {args.inp} -> {args.out} ({magic.decode()}): "
        f"{len(sd)} tensors ({n_q} int8, {n_f32} fp32), {total:,} params, {mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
