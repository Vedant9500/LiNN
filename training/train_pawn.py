#!/usr/bin/env python3
"""Train Track B (docs/09 §8) on prep_pawn 121-byte records.

Loss = full-4096-way CE vs MultiPV-5 win-probability targets (tau=0.02)
     + 0.5 * BCE(value, wp_best)
     + lambda_aux(t) * (BCE(per-square aux bitboards) + 0.25 * BCE(flags)),
lambda_aux 0.08 stable -> 0.01 over the final 25% (docs/09 §8.2).
Optimizers: default `mars_muon` (`MARSMuon` on 2D block matrices + `AdamW` on
everything else, betas 0.9/0.95); `--optimizer muon` (`Muon+AdamW`) and
`--optimizer mars` (`MARSMuon+AdEMAMix`, lower `adam-lr` only) also supported.
WSD schedule — 500-step warmup, constant, linear decay over the final 25%.
Backbone bf16 autocast, heads fp32 (in-model).

Data streams across a rotating window of shuffled shards (`--mix-shards`,
sorted indices within each shard for sequential memmap IO) with pinned-memory
background prefetch and GPU-side bitboard unpacking.

Usage:
  python3 train_pawn.py --data /mnt/games/linn-trackb/shards-hf60m \
      --positions 60000000 --out runs/trackb1 [--preset trackb|pawn]
      [--puzzles puzzles.csv] [--resume runs/trackb1/last.pt]
"""
import argparse
import glob
import json
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from eval_pawn import puzzle_accuracy
from model_pawn import (PawnTransformer, count_params, pawn_config,
                        save_checkpoint, trackb_config)
from optim_pawn import AdEMAMix, MARSMuon

REC_DT = np.dtype([
    ("boards", "u1", (64,)), ("aux", "u1", (2,)), ("pol_idx", "<u2", (5,)),
    ("pol_p", "<f2", (5,)), ("value", "<f2"), ("masks", "<u8", (4,)),
    ("flags", "u1"),
])
assert REC_DT.itemsize == 121, REC_DT.itemsize


def load_records(path: str) -> np.memmap:
    mm = np.memmap(path, dtype=REC_DT, mode="r")
    assert len(mm) * REC_DT.itemsize == os.path.getsize(path), path
    return mm


def pack_host_batch(rows: np.ndarray, pin: bool = False):
    """Pack compact numpy fields (~131 B/row) for fast H2D copy; bitboard
    unpacking happens on GPU."""
    pol_idx = rows["pol_idx"].astype(np.int32)
    masks_u8 = np.ascontiguousarray(rows["masks"].view(np.uint8).reshape(len(rows), 4, 8))
    arrays = (
        np.ascontiguousarray(rows["boards"]),
        np.ascontiguousarray(rows["aux"]),
        pol_idx,
        np.ascontiguousarray(rows["pol_p"]),
        np.ascontiguousarray(rows["value"]),
        masks_u8,
        np.ascontiguousarray(rows["flags"]),
    )
    tensors = []
    for a in arrays:
        t = torch.from_numpy(a)
        if pin:
            t = t.pin_memory()
        tensors.append(t)
    return tuple(tensors)


def to_device_batch(host_batch, dev: str):
    non_block = dev.startswith("cuda")
    return tuple(t.to(device=dev, non_blocking=non_block) for t in host_batch)


def compute_losses(model, raw_batch, aux_w, value_w: float, want_aux: bool,
                   bit_shifts: torch.Tensor, flag_shifts: torch.Tensor):
    boards, aux, pol_idx, pol_p, value, masks_u8, flags_u8 = raw_batch
    boards = boards.long()
    aux = aux.long()
    pol_idx = pol_idx.long()
    pol_idx = pol_idx.masked_fill(pol_idx == 65535, 0)  # pads carry pol_p=0
    out = model(boards, aux, return_aux=want_aux)
    pol, val = out[0], out[1]
    logp = F.log_softmax(pol.float(), dim=-1)
    pl = -(logp.gather(1, pol_idx) * pol_p.float()).sum(1).mean()
    vl = F.binary_cross_entropy_with_logits(val.float(), value.float())
    aux_loss = torch.zeros((), device=pol.device, dtype=torch.float32)
    if want_aux:
        bsz = boards.shape[0]
        sq_t = ((masks_u8.to(torch.int32).unsqueeze(-1) >> bit_shifts) & 1) \
            .reshape(bsz, 4, 64).transpose(1, 2).float()
        flag_t = ((flags_u8.to(torch.int32).unsqueeze(-1) >> flag_shifts) & 1).float()
        aux_sq, aux_flag = out[2], out[3]
        al_sq = F.binary_cross_entropy_with_logits(aux_sq.float(), sq_t)
        al_fl = F.binary_cross_entropy_with_logits(aux_flag.float(), flag_t)
        aux_loss = al_sq + 0.25 * al_fl
    acc = (pol.argmax(1) == pol_idx[:, 0]).float().mean()
    total = pl + value_w * vl + aux_w * aux_loss
    return total, pl, vl, aux_loss, acc


def _group_step_counts(rem: np.ndarray, batch: int) -> np.ndarray:
    """Allocate `batch` samples across shards proportional to remaining rows."""
    tot = int(rem.sum())
    exact = rem * (batch / tot)
    take = np.floor(exact).astype(np.int64)
    take = np.minimum(take, rem)
    need = batch - int(take.sum())
    if need > 0:
        frac = exact - take
        for j in np.argsort(-frac):
            if need == 0:
                break
            if take[j] < rem[j]:
                add = min(need, int(rem[j] - take[j]))
                take[j] += add
                need -= add
    return take


def iter_mixed_batches(train_files: list[str], batch_size: int, mix_shards: int,
                       seed: int, start_pass: int = 0, start_group: int = 0,
                       start_group_step: int = 0, pin: bool = False,
                       stop_event: threading.Event | None = None):
    """Yield `(pass_idx, group_idx, group_step, host_batch)` across shuffled
    multi-shard windows, with deterministic fast-forward resume."""
    w = max(1, min(mix_shards, len(train_files)))
    buf = np.empty(batch_size, dtype=REC_DT)
    pass_idx = start_pass
    while True:
        if stop_event is not None and stop_event.is_set():
            return
        pass_rng = np.random.default_rng(seed + pass_idx * 100003)
        order = pass_rng.permutation(len(train_files))
        groups = [order[i:i + w] for i in range(0, len(order), w)]
        g_start = start_group if pass_idx == start_pass else 0
        for group_idx in range(g_start, len(groups)):
            if stop_event is not None and stop_event.is_set():
                return
            grp = groups[group_idx]
            mms = [load_records(train_files[i]) for i in grp]
            # Per-group deterministic rng seeded from (pass_idx, group_idx) so
            # fast-forwarding skipped groups needs zero permutation work.
            grp_rng = np.random.default_rng(seed + pass_idx * 100003 + group_idx + 1)
            perms = [grp_rng.permutation(len(mm)) for mm in mms]
            rem = np.array([len(mm) for mm in mms], dtype=np.int64)
            cur = np.zeros(len(mms), dtype=np.int64)
            n_steps = int(rem.sum()) // batch_size
            gs_start = start_group_step if (pass_idx == start_pass and group_idx == start_group) else 0
            for gs in range(n_steps):
                if stop_event is not None and stop_event.is_set():
                    return
                take = _group_step_counts(rem, batch_size)
                if gs < gs_start:
                    cur += take
                    rem -= take
                    continue
                pos = 0
                for j, k in enumerate(take):
                    if k == 0:
                        continue
                    idx = np.sort(perms[j][cur[j]:cur[j] + k])
                    buf[pos:pos + k] = mms[j][idx]
                    pos += k
                    cur[j] += k
                    rem[j] -= k
                yield pass_idx, group_idx, gs + 1, pack_host_batch(buf, pin=pin)
            del mms, perms
        pass_idx += 1


def prefetched_batches(train_files, batch_size, mix_shards, seed,
                       start_pass, start_group, start_group_step, pin):
    """Background 2-slot prefetcher overlapping shard IO with GPU compute."""
    q: queue.Queue = queue.Queue(maxsize=2)
    stop = threading.Event()
    sentinel = object()

    def worker():
        try:
            for item in iter_mixed_batches(
                train_files, batch_size, mix_shards, seed,
                start_pass=start_pass, start_group=start_group,
                start_group_step=start_group_step, pin=pin, stop_event=stop,
            ):
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    break
        except Exception as exc:
            q.put(exc)
        finally:
            try:
                q.put(sentinel, timeout=0.5)
            except queue.Full:
                pass

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        th.join(timeout=2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with val.bin + train_*.bin")
    ap.add_argument("--out", default="runs/trackb1")
    ap.add_argument("--preset", choices=["trackb", "pawn"], default="trackb")
    ap.add_argument("--positions", type=int, default=0, help="total seen (0 = all data)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mix-shards", type=int, default=8,
                    help="number of shuffled shards interleaved per window")
    ap.add_argument("--optimizer", choices=["muon", "mars_muon", "mars"], default="mars_muon",
                    help="mars_muon = MARSMuon+AdamW (default); muon = Muon+AdamW; mars = MARSMuon+AdEMAMix")
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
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
    ap.add_argument("--compile-mode", default="default")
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
    total_avail = sum(os.path.getsize(p) // REC_DT.itemsize for p in train_files)
    positions = args.positions or total_avail
    total_steps = positions // args.batch
    decay_start = int(total_steps * (1 - args.decay_frac))
    print(f"{args.preset}: data={args.data} train={total_avail:,} val={len(val_mm):,} "
          f"positions={positions:,} steps={total_steps:,} mix_shards={args.mix_shards}",
          flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = PawnTransformer(cfg).to(dev)
    print(f"params={count_params(model):,} cfg={cfg}", flush=True)

    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_block_mat = (name.startswith("blocks.") and p.ndim == 2 and
                        any(k in name for k in (".qkv.", ".proj.", ".up.", ".down.")))
        (muon_params if is_block_mat else adam_params).append(p)
    if args.optimizer == "mars":
        opt_muon = MARSMuon(muon_params, lr=muon_lr, momentum=0.95, gamma=0.025,
                            nesterov=True, ns_steps=5, weight_decay=0.0)
        opt_adam = AdEMAMix(adam_params, lr=args.adam_lr,
                            betas=(0.9, 0.95, 0.9995), alpha=3.0,
                            alpha_warmup_steps=200, weight_decay=0.0)
    elif args.optimizer == "mars_muon":
        opt_muon = MARSMuon(muon_params, lr=muon_lr, momentum=0.95, gamma=0.025,
                            nesterov=True, ns_steps=5, weight_decay=0.0)
        opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr,
                                     betas=(0.9, 0.95), weight_decay=0.0)
    else:
        opt_muon = torch.optim.Muon(muon_params, lr=muon_lr, momentum=0.95,
                                    nesterov=True, ns_steps=5, weight_decay=0.0,
                                    adjust_lr_fn="original")
        opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr,
                                     betas=(0.9, 0.95), weight_decay=0.0)
    print(f"optimizer={args.optimizer} muon tensors={len(muon_params)} "
          f"adam tensors={len(adam_params)} muon_lr={muon_lr} adam_lr={args.adam_lr}",
          flush=True)

    step = 0
    best_val = float("inf")
    start_pass, start_group, start_group_step = 0, 0, 0
    if args.resume:
        payload = torch.load(args.resume, map_location=dev, weights_only=True)
        prev_opt = payload.get("optimizer", "muon")
        assert prev_opt == args.optimizer, \
            f"resume optimizer mismatch: ckpt={prev_opt} vs --optimizer={args.optimizer}"
        model.load_state_dict(payload["sd"], strict=False)
        opt_muon.load_state_dict(payload["opt_muon"])
        opt_adam.load_state_dict(payload["opt_adam"])
        step = int(payload.get("step", 0))
        best_val = float(payload.get("best_val", float("inf")))
        start_pass = int(payload.get("pass_idx", 0))
        start_group = int(payload.get("group_idx", 0))
        start_group_step = int(payload.get("group_step", 0))
        print(f"resumed {args.resume} at step {step} best_val={best_val:.4f} "
              f"(pass={start_pass} group={start_group} gs={start_group_step})",
              flush=True)
    resumed_step = step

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

    want_aux = model.aux_sq is not None
    bit_shifts = torch.arange(8, device=dev, dtype=torch.int32)
    flag_shifts = torch.arange(3, device=dev, dtype=torch.int32)
    aux_w_t = torch.tensor(args.aux_weight, device=dev, dtype=torch.float32)

    def forward_and_loss(raw_batch, aw_t):
        return compute_losses(model, raw_batch, aw_t, args.value_weight,
                              want_aux, bit_shifts, flag_shifts)

    train_step_fn = torch.compile(forward_and_loss, mode=args.compile_mode) \
        if args.compile else forward_and_loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = torch.zeros(4, device=dev, dtype=torch.float32)
        n = 0
        for i in range(0, len(val_mm), 2048):
            rows = val_mm[i:i + 2048]
            batch = to_device_batch(pack_host_batch(rows, pin=False), dev)
            _, pl, vl, al, acc = compute_losses(
                model, batch, 0.0, args.value_weight, want_aux,
                bit_shifts, flag_shifts)
            k = len(rows)
            tot.add_(torch.stack([pl, vl, al, acc]) * k)
            n += k
        model.train()
        return (tot / max(1, n)).cpu().tolist()  # pol, val, aux, acc

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")
    run_gpu = torch.zeros(4, device=dev, dtype=torch.float32)
    run_batches = 0
    t0 = time.time()
    print(f"start step={step} dev={dev} compile={args.compile}", flush=True)

    final_evaluated = False
    cur_pass, cur_group, cur_gs = start_pass, start_group, start_group_step

    def maybe_eval(final=False, train_stats=None):
        nonlocal best_val, final_evaluated
        if final:
            final_evaluated = True
        pl, vl, al, acc = evaluate()
        ts = train_stats if train_stats is not None else \
            (run_gpu / max(1, run_batches)).cpu().tolist()
        el = max(1e-9, time.time() - t0)
        rec = {"step": step, "seen": step * args.batch, "val_pol": pl,
               "val_value": vl, "val_aux": al, "val_acc": acc,
               "train": [float(x) for x in ts],
               "pos_s": (step - resumed_step) * args.batch / el}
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
        save_checkpoint(model, os.path.join(args.out, "last.pt"), {
            "optimizer": args.optimizer,
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "step": step,
            "best_val": best_val,
            "pass_idx": cur_pass,
            "group_idx": cur_group,
            "group_step": cur_gs,
        })

    if step < total_steps:
        pin = dev.startswith("cuda")
        prev_pass = start_pass
        for p_idx, g_idx, gs, host_batch in prefetched_batches(
            train_files, args.batch, args.mix_shards, args.seed,
            start_pass, start_group, start_group_step, pin=pin,
        ):
            if p_idx != prev_pass:
                print(f"WARNING: positions target exceeds 1 pass; starting pass {p_idx + 1}",
                      flush=True)
                prev_pass = p_idx
            cur_pass, cur_group, cur_gs = p_idx, g_idx, gs
            set_lrs(step)
            aux_w_t.fill_(aux_weight(step))
            batch = to_device_batch(host_batch, dev)
            loss, pl, vl, al, acc = train_step_fn(batch, aux_w_t)
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            opt_muon.step()
            opt_adam.step()
            step += 1
            with torch.no_grad():
                run_gpu.add_(torch.stack([pl.detach(), vl.detach(), al.detach(), acc.detach()]))
            run_batches += 1

            do_log = step % args.log_every == 0
            do_eval = step % args.eval_every == 0 or step == total_steps
            if do_log or do_eval:
                assert torch.isfinite(run_gpu).all(), f"non-finite loss near step {step}"
                r = (run_gpu / max(1, run_batches)).cpu().tolist()
                if do_eval:
                    maybe_eval(final=(step == total_steps), train_stats=r)
                if do_log:
                    el = max(1e-9, time.time() - t0)
                    done_steps = step - resumed_step
                    pos_s = done_steps * args.batch / el
                    eta_m = (total_steps - step) * el / max(1, done_steps) / 60
                    print(f"step {step}/{total_steps} pol {r[0]:.3f} val {r[1]:.4f} "
                          f"aux {r[2]:.3f} acc {r[3]:.3f} {pos_s:.0f} pos/s eta {eta_m:.0f}m",
                          flush=True)
                run_gpu.zero_()
                run_batches = 0
            if step >= total_steps:
                break

    if step > 0 and not final_evaluated:
        maybe_eval(final=True)
    save_checkpoint(model, os.path.join(args.out, "final.pt"))
    print(f"done steps={step} -> {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
