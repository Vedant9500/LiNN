#!/usr/bin/env python3
"""Single-tile SRAM Triton Attention + GAB bias for PawnTransformer.

Chess has T = 64 (or 68 with 4 <think> registers) and head_dim = 32, so the
entire Q, K, V tiles and (T x T) score matrix fit inside SRAM/registers in a
single tl.dot pass without two-level FlashAttention tiling, F.pad(bias), or
transposing (B, T, H, D) <-> (B, H, T, D).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    HAS_TRITON = False


if HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["T", "HAS_BIAS"],
    )
    @triton.jit
    def _attn_bthd_fwd_k(
        Q_ptr, K_ptr, V_ptr, Bias_ptr, Out_ptr, LSE_ptr,
        stride_q_b, stride_q_t, stride_q_h,
        stride_k_b, stride_k_t, stride_k_h,
        stride_v_b, stride_v_t, stride_v_h,
        stride_o_b, stride_o_t, stride_o_h,
        stride_b_b, stride_b_h, stride_b_r,
        H: tl.constexpr, T: tl.constexpr, BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr, SCALE: tl.constexpr, HAS_BIAS: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b = bh // H
        h = bh % H
        offs_t = tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_t = offs_t < T

        q = tl.load(Q_ptr + b * stride_q_b + h * stride_q_h + offs_t[:, None] * stride_q_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        k = tl.load(K_ptr + b * stride_k_b + h * stride_k_h + offs_t[:, None] * stride_k_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        v = tl.load(V_ptr + b * stride_v_b + h * stride_v_h + offs_t[:, None] * stride_v_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * SCALE
        if HAS_BIAS:
            mask_64 = (offs_t[:, None] < 64) & (offs_t[None, :] < 64)
            bias = tl.load(
                Bias_ptr + b * stride_b_b + h * stride_b_h + offs_t[:, None] * stride_b_r + offs_t[None, :],
                mask=mask_64, other=0.0,
            ).to(tl.float32)
            s = s + bias

        s = tl.where(mask_t[None, :], s, -1e9)
        m = tl.max(s, axis=1)
        p = tl.exp(s - m[:, None])
        p = tl.where(mask_t[:, None] & mask_t[None, :], p, 0.0)
        l = tl.sum(p, axis=1)
        o = tl.dot((p / l[:, None]).to(q.dtype), v).to(q.dtype)

        tl.store(LSE_ptr + bh * T + offs_t, m + tl.log(l), mask=mask_t)
        tl.store(Out_ptr + b * stride_o_b + h * stride_o_h + offs_t[:, None] * stride_o_t + offs_d[None, :],
                 o, mask=mask_t[:, None])

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["T", "HAS_BIAS"],
    )
    @triton.jit
    def _attn_bthd_bwd_k(
        Q_ptr, K_ptr, V_ptr, Bias_ptr, Out_ptr, dOut_ptr, LSE_ptr,
        dQ_ptr, dK_ptr, dV_ptr, dBias_ptr,
        stride_q_b, stride_q_t, stride_q_h,
        stride_k_b, stride_k_t, stride_k_h,
        stride_v_b, stride_v_t, stride_v_h,
        stride_o_b, stride_o_t, stride_o_h,
        stride_b_b, stride_b_h, stride_b_r,
        H: tl.constexpr, T: tl.constexpr, BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr, SCALE: tl.constexpr, HAS_BIAS: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b = bh // H
        h = bh % H
        offs_t = tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_t = offs_t < T

        q = tl.load(Q_ptr + b * stride_q_b + h * stride_q_h + offs_t[:, None] * stride_q_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        k = tl.load(K_ptr + b * stride_k_b + h * stride_k_h + offs_t[:, None] * stride_k_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        v = tl.load(V_ptr + b * stride_v_b + h * stride_v_h + offs_t[:, None] * stride_v_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        o = tl.load(Out_ptr + b * stride_o_b + h * stride_o_h + offs_t[:, None] * stride_o_t + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0)
        do = tl.load(dOut_ptr + b * stride_o_b + h * stride_o_h + offs_t[:, None] * stride_o_t + offs_d[None, :],
                     mask=mask_t[:, None], other=0.0)
        lse = tl.load(LSE_ptr + bh * T + offs_t, mask=mask_t, other=0.0)

        s = tl.dot(q, tl.trans(k)) * SCALE
        if HAS_BIAS:
            mask_64 = (offs_t[:, None] < 64) & (offs_t[None, :] < 64)
            bias = tl.load(
                Bias_ptr + b * stride_b_b + h * stride_b_h + offs_t[:, None] * stride_b_r + offs_t[None, :],
                mask=mask_64, other=0.0,
            ).to(tl.float32)
            s = s + bias

        s = tl.where(mask_t[None, :], s, -1e9)
        p = tl.exp(s - lse[:, None])
        p = tl.where(mask_t[:, None] & mask_t[None, :], p, 0.0)

        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])

        dv = tl.dot(tl.trans(p.to(q.dtype)), do).to(q.dtype)
        ds_bf = (ds * SCALE).to(q.dtype)
        dq = tl.dot(ds_bf, k).to(q.dtype)
        dk = tl.dot(tl.trans(ds_bf), q).to(q.dtype)

        stride_ot = H * HEAD_DIM
        stride_ob = T * stride_ot
        base_out = b * stride_ob + h * HEAD_DIM + offs_t[:, None] * stride_ot + offs_d[None, :]
        tl.store(dQ_ptr + base_out, dq, mask=mask_t[:, None])
        tl.store(dK_ptr + base_out, dk, mask=mask_t[:, None])
        tl.store(dV_ptr + base_out, dv, mask=mask_t[:, None])
        if HAS_BIAS:
            mask_64 = (offs_t[:, None] < 64) & (offs_t[None, :] < 64)
            tl.store(
                dBias_ptr + b * stride_b_b + h * stride_b_h + offs_t[:, None] * stride_b_r + offs_t[None, :],
                ds.to(q.dtype), mask=mask_64,
            )

    @torch.library.custom_op("pawn::attn_bthd_fwd", mutates_args=())
    def _attn_bthd_fwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = q.shape
        BH = B * H
        BLOCK_T = 64 if T <= 64 else 128
        out = torch.empty((B, T, H, D), device=q.device, dtype=q.dtype)
        lse = torch.empty((BH, T), device=q.device, dtype=torch.float32)
        has_bias = bias is not None
        b_c = bias.contiguous() if has_bias else q
        _attn_bthd_fwd_k[(BH,)](
            q, k, v, b_c, out, lse,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            b_c.stride(0) if has_bias else 0,
            b_c.stride(1) if has_bias else 0,
            b_c.stride(2) if has_bias else 0,
            H=H, T=T, BLOCK_T=BLOCK_T, HEAD_DIM=D, SCALE=(D ** -0.5), HAS_BIAS=has_bias,
        )
        return out, lse

    @_attn_bthd_fwd.register_fake
    def _(q, k, v, bias):
        B, T, H, D = q.shape
        return (
            torch.empty((B, T, H, D), device=q.device, dtype=q.dtype),
            torch.empty((B * H, T), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("pawn::attn_bthd_bwd", mutates_args=())
    def _attn_bthd_bwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None,
        out: torch.Tensor, do: torch.Tensor, lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, D = q.shape
        BH = B * H
        BLOCK_T = 64 if T <= 64 else 128
        dq = torch.empty((B, T, H, D), device=q.device, dtype=q.dtype)
        dk = torch.empty((B, T, H, D), device=q.device, dtype=q.dtype)
        dv = torch.empty((B, T, H, D), device=q.device, dtype=q.dtype)
        has_bias = bias is not None
        b_c = bias.contiguous() if has_bias else q
        db = torch.empty((B, H, 64, 64), device=q.device, dtype=q.dtype) if has_bias \
            else torch.empty((0,), device=q.device, dtype=q.dtype)
        _attn_bthd_bwd_k[(BH,)](
            q, k, v, b_c, out, do, lse,
            dq, dk, dv, db if has_bias else q,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            b_c.stride(0) if has_bias else 0,
            b_c.stride(1) if has_bias else 0,
            b_c.stride(2) if has_bias else 0,
            H=H, T=T, BLOCK_T=BLOCK_T, HEAD_DIM=D, SCALE=(D ** -0.5), HAS_BIAS=has_bias,
        )
        return dq, dk, dv, db

    @_attn_bthd_bwd.register_fake
    def _(q, k, v, bias, out, do, lse):
        B, T, H, D = q.shape
        db = torch.empty((B, H, 64, 64), device=q.device, dtype=q.dtype) if bias is not None \
            else torch.empty((0,), device=q.device, dtype=q.dtype)
        return (
            torch.empty((B, T, H, D), device=q.device, dtype=q.dtype),
            torch.empty((B, T, H, D), device=q.device, dtype=q.dtype),
            torch.empty((B, T, H, D), device=q.device, dtype=q.dtype),
            db,
        )

    def _bthd_setup(ctx, inputs, output):
        q, k, v, bias = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, bias, out, lse)
        ctx.has_bias = bias is not None

    def _bthd_bwd(ctx, do, dlse):
        q, k, v, bias, out, lse = ctx.saved_tensors
        dq, dk, dv, db = _attn_bthd_bwd(q, k, v, bias, out, do.contiguous(), lse)
        return dq, dk, dv, (db if ctx.has_bias else None)

    _attn_bthd_fwd.register_autograd(_bthd_bwd, setup_context=_bthd_setup)


def triton_attn_bthd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     bias: torch.Tensor | None) -> torch.Tensor:
    """Zero-copy (B, T, H, D) single-tile attention + unpadded (B, H, 64, 64) GAB bias."""
    return _attn_bthd_fwd(q, k, v, bias)[0]
