#!/usr/bin/env python3
"""Export LiNN v3/v5 checkpoint (.pt) -> Rust PAWN1 (fp32) or PAWN2 (int8) binary.

Modes:
  default (Stage 0): strips all v3 & aux heads (`151` tensors, exact `lily_v2` layout).
  --stage1: keeps live v3 heads (`pk_under`, `v_sf_bins`, `v_wdl`, `err_head`, `aq`,
            `ak`, `promo_q`, `skip_q_*`) while stripping training-only aux heads
            (`aux_sq`, `aux_flag`, `rep_q`, `rep_k`, `mlh_head`, `v_mlh_in`).
"""
import argparse
import os
import struct

import torch

from model import PawnV3Config, PawnV3Transformer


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
    if ".geo_static_" in name:
        return False
    return name.startswith("blocks.") or name == "templates.weight"


def export_state_dict(model: PawnV3Transformer) -> dict[str, torch.Tensor]:
    """Return export tensor dict with explicit v5 geometry/loop metadata in tensor names."""
    cfg = model.cfg
    out = {}
    for k, v in model.state_dict().items():
        name = k
        if cfg.geo_pack != "none":
            if ".gab.geo_mix." in k:
                name = k.replace(".gab.geo_mix.", f".gab.geo_{cfg.geo_pack}.")
            elif ".gab.mix." in k and cfg.geo_mode == "coupled":
                name = k.replace(".gab.mix.", f".gab.mix_geo_{cfg.geo_pack}.")
            elif k.endswith(".gab.geo_scalars"):
                name = k.replace(".gab.geo_scalars", f".gab.geo_static_{cfg.geo_pack}")
        if k == "loop_step" and cfg.loop_block >= 0:
            name = f"loop_step.{cfg.loop_block}"
        out[name] = v
    return out


def export_model_to_pawn(model: PawnV3Transformer, out_path: str, int8: bool = False, stage1: bool = False,
                         bf16_rest: bool = False):
    """Export PAWN1 (fp32) or PAWN2 (int8 block weights). With `bf16_rest`,
    non-INT8 tensors in PAWN2 are stored as bf16 (tag 2) instead of fp32
    (tag 0); the Rust loader converts them back to fp32 at load."""
    sd = export_state_dict(model)
    magic = b"PAWN2" if int8 else b"PAWN1"
    total = sum(v.numel() for v in sd.values())
    n_q = n_f32 = n_bf16 = 0
    with open(out_path, "wb") as f:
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
            if int8 and should_quantize(k, v):
                q, scales = quantize_per_row(v)
                f.write(struct.pack("B", 1))
                f.write(q.numpy().tobytes())
                f.write(struct.pack("<I", scales.numel()))
                f.write(scales.numpy().tobytes())
                n_q += 1
            elif int8 and bf16_rest:
                f.write(struct.pack("B", 2))
                f.write(v.to(torch.bfloat16).view(torch.uint16).contiguous().numpy().tobytes())
                n_bf16 += 1
            else:
                if int8:
                    f.write(struct.pack("B", 0))
                f.write(v.float().numpy().tobytes())
                n_f32 += 1
    mb = os.path.getsize(out_path) / 1e6
    return len(sd), n_q, n_f32, total, mb, n_bf16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--bf16-rest", action="store_true", help="With --int8: store non-INT8 tensors as bf16 (tag 2) instead of fp32")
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

    n_t, n_q, n_f32, total, mb, n_bf16 = export_model_to_pawn(
        model, args.out, int8=args.int8, stage1=args.stage1, bf16_rest=args.bf16_rest,
    )
    magic = "PAWN2" if args.int8 else "PAWN1"
    print(
        f"export {args.inp} -> {args.out} ({magic}, stage={'1' if args.stage1 else '0'}): "
        f"{n_t} tensors ({n_q} int8, {n_f32} fp32, {n_bf16} bf16), {total:,} params, {mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
