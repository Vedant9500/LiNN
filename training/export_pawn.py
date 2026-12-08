#!/usr/bin/env python3
"""Export Track B / Pawn checkpoint (.pt) -> Rust PAWN1 (fp32) or PAWN2 (int8) binary.

Format (see src/pawn_net.rs, must stay in sync):
  magic 5B ("PAWN1" or "PAWN2") | u32LE n_tensors, then per tensor:
  u8 namelen | name | u8 ndim | ndim x u32LE dim
  - PAWN1: raw numel x f32LE
  - PAWN2: u8 tag (0 = raw f32LE; 1 = per-row i8 + u32LE n_scales + f32LE scales)

Strips training-only AuxThinkHeads (`strip_aux_heads()`) before export.
With `--int8`, quantizes 2D block/template weights per output row while keeping
embeddings, norms, biases, pq/pk, and value heads in fp32.

Usage:
  python3 export_pawn.py nets/trackb1.pt nets/trackb1.bin [--int8]
"""
import argparse
import os
import struct

import torch

from model_pawn import load_checkpoint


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

    model = load_checkpoint(args.inp, device="cpu")
    model.strip_aux_heads()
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
