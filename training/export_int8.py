#!/usr/bin/env python3
"""Export state_dict -> LINN2 (int8 weights, NNUE-style) for the Rust loader.

Format (see src/net.rs load(), must stay in sync):
  magic 5B "LINN2" | u32LE n_tensors, then per tensor:
  u8 namelen | name | u8 ndim | ndim x u32LE dim | u8 dtype |
  dtype 0 = f32 raw (numel x f32LE, same as LINN1)
  dtype 1 = int8 quantized: numel x i8, then u32LE n_scales + n_scales x f32LE.
    Per-output-channel symmetric: scale[o] = max|w[o]|/127 (axis 0), so conv
    [o,c,k,k] and linear [o,in] both work; zero-max channels get scale 1.0
    (all-zero weights stay exact). film/cond weights quantize the same way.

Recipe notes (NNUE QA/QB adapted):
- Biases (ndim<=1) stay fp32: added after the int32/accumulate step in Rust.
  (True NNUE folds them into int32; fp32-bias costs ~nothing here and keeps
  the loader simple.)
- Policy heads quantize like everything else: argmax is robust to 0.4%
  per-weight noise (verified by top-1 agreement in the Rust parity test).
- Activations stay fp32 in v1 (weight-only quantization): 4x smaller files,
  faster load/mmap, identical compute path. int8 GEMM + AVX2 is the follow-up
  (see src/net.rs); wire it before claiming inference speedups.

Usage: python3 export_int8.py IN.pt OUT.bin [-- Merr]
"""
import struct
import sys

import torch

MAGIC = b"LINN2"


def quantize_per_channel(v):
    """v float Tensor ndim>=2 -> (int8 tensor, scales float tensor [d0])."""
    with torch.no_grad():
        w = v.float()
        rest = w.reshape(w.shape[0], -1).abs().max(dim=1).values
        scales = torch.where(rest > 0, rest / 127.0, torch.ones_like(rest))
        q = torch.clamp((w / scales.view([-1] + [1] * (w.ndim - 1))).round(),
                        -127, 127).to(torch.int8)
        return q, scales.float()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    inp, outp = args[0], args[1]
    sd = torch.load(inp, map_location="cpu", weights_only=True)
    # canonicalize cond/depth block names (same rule as export_nano.py)
    out = {}
    for k, v in sd.items():
        if k == "blocks" or k.startswith("blocks."):
            k = "torso" + k[len("blocks"):]
        out[k] = v
    n_q = n_raw = 0
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(out)))
        for k, v in out.items():
            v = v.contiguous()
            nb = k.encode()
            assert len(nb) < 256, k
            f.write(struct.pack("B", len(nb)))
            f.write(nb)
            assert v.ndim < 256
            f.write(struct.pack("B", v.ndim))
            for d in v.shape:
                f.write(struct.pack("<I", d))
            if v.ndim >= 2:
                q, scales = quantize_per_channel(v)
                f.write(struct.pack("B", 1))
                f.write(q.numpy().tobytes())
                f.write(struct.pack("<I", scales.numel()))
                f.write(scales.numpy().tobytes())
                n_q += 1
            else:
                f.write(struct.pack("B", 0))
                f.write(v.float().numpy().tobytes())
                n_raw += 1
    import os
    print(f"export {inp} -> {outp}: {len(out)} tensors ({n_q} int8, {n_raw} fp32), "
          f"{os.path.getsize(outp)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
