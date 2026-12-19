#!/usr/bin/env python3
"""Merge compatible PawnV3 checkpoints via SWA / weighted averaging / SLERP.

Usage:
  python3 training/swa_merge.py out.pt ckpt1.pt ckpt2.pt --weights 0.5,0.5
  python3 training/swa_merge.py out.pt ckpt1.pt:ema_sd ckpt2.pt:sd --weights 0.3,0.7 --export-int8 out.bin
"""
import argparse
import os
import sys

import torch

from export import export_model_to_pawn
from model import PawnV3Config, PawnV3Transformer


ARCH_IGNORE = {"use_aux", "backbone_bf16", "q_anchor_grad_scale", "history_moves"}


def parse_spec(spec: str):
    if ":" in spec and not os.path.exists(spec):
        path, key = spec.rsplit(":", 1)
    else:
        path, key = spec, "sd"
    return path, key


def arch_sig(cfg: dict) -> dict:
    out = {}
    for k, v in cfg.items():
        if k in ARCH_IGNORE:
            continue
        out[k] = tuple(v) if isinstance(v, list) else v
    return out


def slerp_tensor(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    af = a.float()
    bf = b.float()
    na = af.norm()
    nb = bf.norm()
    if na < 1e-12 or nb < 1e-12:
        return (1.0 - t) * af + t * bf
    ua = af / na
    ub = bf / nb
    dot = torch.clamp((ua * ub).sum(), -1.0, 1.0)
    if dot > 0.9995:
        out = (1.0 - t) * af + t * bf
        return out
    theta = torch.acos(dot)
    sin_t = torch.sin(theta)
    w_a = torch.sin((1.0 - t) * theta) / sin_t
    w_b = torch.sin(t * theta) / sin_t
    u = w_a * ua + w_b * ub
    n = (1.0 - t) * na + t * nb
    return u * n


def merge_state_dicts(sds, weights, slerp=False, norm_match=False):
    keys = sorted(sds[0].keys())
    for i, sd in enumerate(sds[1:], 1):
        if set(sd.keys()) != set(keys):
            missing = sorted(set(keys) - set(sd.keys()))
            extra = sorted(set(sd.keys()) - set(keys))
            raise ValueError(f"key mismatch at ckpt {i}: missing={missing} extra={extra}")
    out = {}
    for k in keys:
        if slerp:
            assert len(sds) == 2
            merged = slerp_tensor(sds[0][k], sds[1][k], weights[1])
        else:
            acc = torch.zeros_like(sds[0][k], dtype=torch.float64)
            for sd, w in zip(sds, weights):
                acc.add_(sd[k].to(torch.float64), alpha=float(w))
            if norm_match:
                t_norm = sum(w * float(sd[k].float().norm().item()) for sd, w in zip(sds, weights))
                m_norm = float(acc.norm().item())
                if m_norm > 1e-12 and t_norm > 0.0:
                    acc.mul_(t_norm / m_norm)
            merged = acc.float()
        out[k] = merged.to(sds[0][k].dtype if sds[0][k].is_floating_point() else torch.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description="SWA / linear / SLERP checkpoint merger for PawnV3")
    ap.add_argument("out", help="output .pt path")
    ap.add_argument("inputs", nargs="+", help="input checkpoints as path or path:sd_key")
    ap.add_argument("--weights", default="", help="comma-separated weights (default: uniform)")
    ap.add_argument("--slerp", action="store_true", help="spherical linear interpolation (exactly 2 inputs)")
    ap.add_argument("--norm-match", action="store_true", help="rescale each merged tensor to weighted-average norm")
    ap.add_argument("--export-int8", default="", help="also export Stage-1 INT8 PAWN2 binary to this path")
    args = ap.parse_args()

    if len(args.inputs) < 2:
        sys.exit("need at least 2 checkpoints")
    if args.slerp and len(args.inputs) != 2:
        sys.exit("--slerp requires exactly 2 checkpoints")

    if args.weights:
        weights = [float(x) for x in args.weights.split(",")]
        if len(weights) != len(args.inputs):
            sys.exit(f"got {len(weights)} weights for {len(args.inputs)} inputs")
    else:
        weights = [1.0 / len(args.inputs)] * len(args.inputs)
    w_sum = sum(weights)
    if w_sum <= 0:
        sys.exit("weights sum must be > 0")
    weights = [w / w_sum for w in weights]

    sds, cfgs, meta_inputs = [], [], []
    for spec in args.inputs:
        path, key = parse_spec(spec)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if key not in ck:
            sys.exit(f"{path} missing key '{key}' (available: {sorted(ck.keys())})")
        sds.append(ck[key])
        cfgs.append(dict(ck["cfg"]))
        meta_inputs.append({"path": path, "key": key, "step": ck.get("step")})

    sig0 = arch_sig(cfgs[0])
    for i, c in enumerate(cfgs[1:], 1):
        sig = arch_sig(c)
        if sig != sig0:
            diff = {k: (sig0.get(k), sig.get(k)) for k in set(sig0) | set(sig) if sig0.get(k) != sig.get(k)}
            sys.exit(f"arch mismatch at input {i}: {diff}")

    merged_sd = merge_state_dicts(sds, weights, slerp=args.slerp, norm_match=args.norm_match)
    cfg_out = dict(cfgs[0])
    cfg_out.setdefault("history_moves", 0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "cfg": cfg_out,
        "sd": merged_sd,
        "step": meta_inputs[-1]["step"],
        "swa_meta": {
            "mode": "slerp" if args.slerp else ("linear_norm_match" if args.norm_match else "linear"),
            "weights": weights,
            "inputs": meta_inputs,
        },
    }
    torch.save(payload, args.out)
    mode = payload["swa_meta"]["mode"]
    print(f"merged ({mode}, weights={[round(w, 4) for w in weights]}) -> {args.out}")

    if args.export_int8:
        cfg_exp = dict(cfg_out)
        assert "v_sf_bins.weight" in merged_sd and "aq.weight" in merged_sd
        cfg_exp["use_v3_heads"] = True
        assert abs(float(cfg_exp.get("eps_adv", 0.05)) - 0.05) < 1e-9
        model = PawnV3Transformer(PawnV3Config(**cfg_exp))
        model.load_state_dict(merged_sd, strict=True)
        model.aux_sq = model.aux_flag = model.rep_q = model.rep_k = None
        model.mlh_head = model.v_mlh_in = None
        model.cfg.use_aux = False
        model.eval()
        os.makedirs(os.path.dirname(os.path.abspath(args.export_int8)), exist_ok=True)
        n_t, n_q, n_f32, total, mb, n_bf16 = export_model_to_pawn(
            model, args.export_int8, int8=True, stage1=True
        )
        print(f"export -> {args.export_int8} (PAWN2, stage=1): {n_t} tensors ({n_q} int8, {n_f32} fp32, {n_bf16} bf16), {total:,} params, {mb:.2f} MB")


if __name__ == "__main__":
    main()
