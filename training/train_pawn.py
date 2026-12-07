#!/usr/bin/env python3
"""Train Track B (docs/09 §8) on prep_pawn 121-byte records.

Loss = full-4096-way CE vs MultiPV-5 win-probability targets (tau=0.02)
     + 0.5 * BCE(value, wp_best)
     + lambda_aux(t) * (BCE(per-square aux bitboards) + 0.25 * BCE(flags)),
lambda_aux 0.08 stable -> 0.01 over the final 25% (docs/09 §8.2).
Optimizers: Muon (2D block matrices qkv/proj/up/down) + AdamW (everything
else, betas 0.9/0.95); WSD schedule — 500-step warmup, constant, linear
decay over the final 25%. Backbone bf16 autocast, heads fp32 (in-model).
Data streams shard-by-shard (within-shard permutation, sorted batch indices
for sequential memmap IO); 1 pass intended.

Usage:
  python3 train_pawn.py --data /mnt/games/linn-trackb/shards-100m \
      --positions 100000000 --out runs/trackb1 [--preset trackb|pawn]
      [--puzzles puzzles.csv] [--resume runs/trackb1/last.pt]
"""
import argparse
import glob
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from eval_pawn import puzzle_accuracy
from model_pawn import (PawnConfig, PawnTransformer, count_params,
                        pawn_config, save_checkpoint, trackb_config)

REC_DT = np.dtype([
    ("boards", "u1", (64,)), ("aux", "u1", (2,)), ("pol_idx", "<u2", (5,)),
    ("pol_p", "<f2", (5,)), ("value", "<f2"), ("masks", "<u8", (4,)),
    ("flags", "u1"),
])
assert REC_DT.itemsize == 121, REC_DT.itemsize


def load_records(path):
    mm = np.memmap(path, dtype=REC_DT, mode="r")
    assert len(mm) * REC_DT.itemsize == os.path.getsize(path), path
    return mm


def batch_tensors(rows, dev):
    idx = rows["pol_idx"].astype(np.int64)
    idx[idx == 65535] = 0  # pads carry p=0
    masks_u64 = rows["masks"].astype(np.uint64)                       # (B,4)
    sq_targets = ((masks_u64[:, :, None] >> np.arange(64, dtype=np.uint64)) & 1)
    sq_targets = np.ascontiguousarray(sq_targets.transpose(0, 2, 1), dtype=np.float32)
    flags = ((rows["flags"][:, None] >> np.arange(3, dtype=np.uint8)) & 1).astype(np.float32)
    def t(a, dt):
        return torch.as_tensor(np.ascontiguousarray(a)).to(
            device=dev, dtype=dt, non_blocking=True)
    return (t(rows["boards"], torch.long), t(rows["aux"], torch.long),
            t(idx, torch.long), t(rows["pol_p"], torch.float32),
            t(rows["value"], torch.float32), t(sq_targets, torch.float32),
            t(flags, torch.float32))


def losses(fwd, batch, aux_w, want_aux):
    boards, aux, pol_idx, pol_p, value, sq_t, flag_t = batch
    out = fwd(boards, aux, return_aux=want_aux)
    pol, val = out[0], out[1]
    logp = F.log_softmax(pol.float(), dim=-1)
    pl = -(logp.gather(1, pol_idx) * pol_p).sum(1).mean()
    vl = F.binary_cross_entropy_with_logits(val.float(), value.float())
    aux_loss = torch.zeros((), device=pol.device)
    if want_aux:
        aux_sq, aux_flag = out[2], out[3]
        al_sq = F.binary_cross_entropy_with_logits(aux_sq.float(), sq_t)
        al_fl = F.binary_cross_entropy_with_logits(aux_flag.float(), flag_t)
        aux_loss = al_sq + 0.25 * al_fl
    acc = (pol.argmax(1) == pol_idx[:, 0]).float().mean()
    return pl + 0.5 * vl + aux_w * aux_loss, pl, vl, aux_loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with val.bin + train_*.bin")
    ap.add_argument("--out", default="runs/trackb1")
    ap.add_argument("--preset", choices=["trackb", "pawn"], default="trackb")
    ap.add_argument("--positions", type=int, default=0, help="total seen (0 = all data)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)  # baked in losses(); informational
    ap.add_argument("--aux-weight", type=float, default=0.08)
    ap.add_argument("--aux-final-weight", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles", default="")
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--puzzle-limit", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="max-autotune")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = trackb_config() if args.preset == "trackb" else pawn_config()
    muon_lr = args.muon_lr if args.muon_lr is not None else \
        (0.012 if args.preset == "trackb" else 0.02)

    train_files = sorted(glob.glob(os.path.join(args.data, "train_*.bin")))
    val_path = os.path.join(args.data, "val.bin")
    assert train_files and os.path.exists(val_path), f"no records in {args.data}"
    val_mm = load_records(val_path)
    total_avail = sum(os.path.getsize(p) // 121 for p in train_files)
    positions = args.positions or total_avail
    total_steps = positions // args.batch
    decay_start = int(total_steps * (1 - args.decay_frac))
    print(f"{args.preset}: data={args.data} train={total_avail:,} val={len(val_mm):,} "
          f"positions={positions:,} steps={total_steps:,}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = PawnTransformer(cfg).to(dev)
    print(f"params={count_params(model):,} cfg={cfg}", flush=True)

    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_block_mat = (name.startswith("blocks.") and p.ndim == 2 and
                        any(k in name for k in (".qkv.", ".proj.", ".up.", ".down.")))
        (muon_params if is_block_mat else adam_params).append(p)
    opt_muon = torch.optim.Muon(muon_params, lr=muon_lr, momentum=0.95,
                                nesterov=True, ns_steps=5, weight_decay=0.0,
                                adjust_lr_fn="original")
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, betas=(0.9, 0.95),
                                 weight_decay=0.0)
    print(f"muon tensors={len(muon_params)} adam tensors={len(adam_params)} "
          f"muon_lr={muon_lr} adam_lr={args.adam_lr}", flush=True)

    step = 0
    if args.resume:
        payload = torch.load(args.resume, map_location=dev, weights_only=True)
        model.load_state_dict(payload["sd"], strict=False)
        opt_muon.load_state_dict(payload["opt_muon"])
        opt_adam.load_state_dict(payload["opt_adam"])
        step = int(payload.get("step", 0))
        print(f"resumed {args.resume} at step {step}", flush=True)

    def lr_factor(s):
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        if s < decay_start:
            return 1.0
        return max(0.0, 1.0 - (s - decay_start) / max(1, total_steps - decay_start))

    def aux_weight(s):
        if s < decay_start:
            return args.aux_weight
        f = (s - decay_start) / max(1, total_steps - decay_start)
        return args.aux_weight + f * (args.aux_final_weight - args.aux_weight)

    def set_lrs(s):
        f = lr_factor(s)
        for g in opt_muon.param_groups:
            g["lr"] = muon_lr * f
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * f

    train_model = torch.compile(model, mode=args.compile_mode) if args.compile else model
    want_aux = model.aux_sq is not None

    def amp_ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = np.zeros(4)
        n = 0
        for i in range(0, len(val_mm), 2048):
            rows = val_mm[i:i + 2048]
            batch = batch_tensors(rows, dev)
            with amp_ctx():
                loss, pl, vl, al, acc = losses(model, batch, 0.0, want_aux)
            k = len(rows)
            tot += np.array([pl.item(), vl.item(), al.item(), acc.item()]) * k
            n += k
        model.train()
        return (tot / max(1, n)).tolist()  # pol, val, aux, acc

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")
    best_val = float("inf")
    run = np.zeros(4)
    run_n = 0
    nan_skips = 0
    t0 = time.time()
    print(f"start step={step} dev={dev} compile={args.compile}", flush=True)

    final_evaluated = False

    def maybe_eval(final=False, train_stats=None):
        nonlocal best_val, final_evaluated
        if final:
            final_evaluated = True
        pl, vl, al, acc = evaluate()
        ts = train_stats if train_stats is not None else (run / max(1, run_n))
        rec = {"step": step, "seen": step * args.batch, "val_pol": pl,
               "val_value": vl, "val_aux": al, "val_acc": acc,
               "train": np.asarray(ts).tolist(), "pos_s": step * args.batch / max(1e-9, time.time() - t0)}
        do_puzzles = bool(args.puzzles) and (final or step % args.puzzles_every == 0)
        if do_puzzles:
            lim = None if final else args.puzzle_limit
            pr = puzzle_accuracy(model, device=dev, path=args.puzzles, limit=lim)
            rec["puzzles"] = pr["acc"]
            rec["puzzle_bands"] = pr["bands"]
            if "themes" in pr:
                rec["puzzle_themes"] = pr["themes"]
        print("EVAL", json.dumps(rec, default=str), flush=True)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        if pl < best_val:
            best_val = pl
            save_checkpoint(model, os.path.join(args.out, "best.pt"))
        save_checkpoint(model, os.path.join(args.out, "last.pt"),
                        {"opt_muon": opt_muon.state_dict(),
                         "opt_adam": opt_adam.state_dict(), "step": step})

    done = step >= total_steps
    while not done:
        for shard_path in train_files:
            if done:
                break
            mm = load_records(shard_path)
            perm = rng.permutation(len(mm))
            for s0 in range(0, len(mm) - args.batch + 1, args.batch):
                if step >= total_steps:
                    done = True
                    break
                set_lrs(step)
                idx = np.sort(perm[s0:s0 + args.batch])
                batch = batch_tensors(mm[idx], dev)
                with amp_ctx():
                    loss, pl, vl, al, acc = losses(train_model, batch, aux_weight(step),
                                                   want_aux)
                if not torch.isfinite(loss):
                    nan_skips += 1
                    opt_muon.zero_grad(set_to_none=True)
                    opt_adam.zero_grad(set_to_none=True)
                    print(f"WARN non-finite loss at step {step}; skipped ({nan_skips})", flush=True)
                    step += 1
                    if step >= total_steps:
                        done = True
                    continue
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                loss.backward()
                opt_muon.step()
                opt_adam.step()
                step += 1
                if step >= total_steps:
                    done = True
                run += np.array([pl.item(), vl.item(), al.item(), acc.item()]) * args.batch
                run_n += args.batch
                do_log = step % args.log_every == 0
                do_eval = step % args.eval_every == 0 or step == total_steps
                if do_log or do_eval:
                    r = run / max(1, run_n)  # shared snapshot for log + eval
                    if do_eval:
                        maybe_eval(final=(step == total_steps), train_stats=r)
                    if do_log:
                        el = time.time() - t0
                        print(f"step {step}/{total_steps} pol {r[0]:.3f} val {r[1]:.4f} "
                              f"aux {r[2]:.3f} acc {r[3]:.3f} "
                              f"{step * args.batch / el:.0f} pos/s "
                              f"eta {(total_steps - step) * el / max(1, step) / 60:.0f}m",
                              flush=True)
                    run[:] = 0
                    run_n = 0
            del mm
        if not done:
            print("WARNING: positions target exceeds data; starting second pass", flush=True)
    if step > 0 and not final_evaluated:
        maybe_eval(final=True)
    save_checkpoint(model, os.path.join(args.out, "final.pt"))
    print(f"done steps={step} nan_skips={nan_skips} -> {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
