#!/usr/bin/env python3
"""Export Nano state_dict (.pt pickle) -> LiNN binary (.bin) for the Rust loader.

Format (see src/net.rs, must stay in sync):
  magic 5B "LINN1" | u32LE n_tensors, then per tensor:
  u8 namelen | name | u8 ndim | ndim x u32LE dim | numel x f32LE (raw)

Key remap: depth/cond subclasses store blocks as `self.blocks` (ModuleList),
so their state_dicts carry `blocks.N.*`; the file format canonicalizes to
`torso.N.*` (what Nano uses and Rust expects). film/cond_* keys pass through.

No pickle/BLAS in Rust: plain f32 NCHW/Linear, convs biasless, no norm layers,
so the port is bit-close (only float assoc-order differs, ~1e-6).

Usage: python3 export_nano.py IN.pt OUT.bin
"""
import struct
import sys

import torch

MAGIC = b"LINN1"


def canonical(k):
    if k == "blocks" or k.startswith("blocks."):
        return "torso" + k[len("blocks"):]
    return k


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    sd = torch.load(inp, map_location="cpu", weights_only=True)
    sd = {canonical(k): v for k, v in sd.items()}
    names = list(sd.keys())
    total = sum(v.numel() for v in sd.values())
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(names)))
        for k in names:
            v = sd[k].contiguous().float()
            nb = k.encode()
            assert len(nb) < 256, k
            f.write(struct.pack("B", len(nb)))
            f.write(nb)
            assert v.ndim < 256
            f.write(struct.pack("B", v.ndim))
            for d in v.shape:
                f.write(struct.pack("<I", d))
            f.write(v.numpy().tobytes())
    print(f"export {inp} -> {outp}: {len(names)} tensors, {total} params")
    for k in names:
        print(f"  {k}: {tuple(sd[k].shape)}")


if __name__ == "__main__":
    main()
