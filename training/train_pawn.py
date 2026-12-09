#!/usr/bin/env python3
"""Train Track B (docs/09 §8) on prep_pawn 121-byte records.

Loss = full-4096-way CE vs MultiPV-5 win-probability targets (tau=0.02)
     + 0.5 * BCE(value, wp_best)
     + lambda_aux(t) * (BCE(per-square aux bitboards) + 0.25 * BCE(flags)),
lambda_aux 0.08 stable -> 0.01 over the final 25% (docs/09 §8.2).
Optimizers: default `mars_muon` (`MARSMuon` with batched Polar Express on 2D
block matrices + fused `AdamW` on everything else, betas 0.9/0.95);
`--optimizer muon` (`Muon+AdamW`) and `--optimizer mars` (`MARSMuon+AdEMAMix`,
lower `adam-lr` only) also supported.
WSD schedule — 500-step warmup, constant, linear decay over the final 25%.
Backbone bf16 autocast, heads fp32 (in-model).

Data streams via `AsyncGPURingLoader` (contiguous 128-row pread blocks across
all shards into static pinned double-buffers + GPU `randperm`/unpack) when on
CUDA with >=131k rows, falling back cleanly to `iter_mixed_batches` on CPU or
tiny test fixtures.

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
                   bit_shifts: torch.Tensor, flag_shifts: torch.Tensor,
                   sharp_alpha: float = 0.0, compute_acc: bool = True):
    boards, aux, pol_idx, pol_p, value, masks_u8, flags_u8 = raw_batch
    boards = boards.long()
    aux = aux.long()
    pol_idx = pol_idx.long()
    pol_idx = pol_idx.masked_fill(pol_idx == 65535, 0)  # pads carry pol_p=0
    out = model(boards, aux, return_aux=want_aux)
    pol, val = out[0], out[1]
    logp = F.log_softmax(pol.float(), dim=-1)
    per = -(logp.gather(1, pol_idx) * pol_p.float()).sum(1)
    if sharp_alpha > 0:
        # Up-weight sharp tactical forks: wp gap between best and 2nd PV
        # derived from target weights (gap = tau * log(p1/p2)); single-PV
        # rows count as fully sharp. Loss-weight only, no duplication.
        top2, _ = torch.topk(pol_p.float(), 2, dim=1)
        p1, p2 = top2[:, 0], top2[:, 1]
        gap = torch.where(p2 > 0, 0.02 * torch.log(p1.clamp_min(1e-9) / p2.clamp_min(1e-12)),
                          torch.full_like(p1, 1.0))
        w = torch.where(gap > 0.15, 1.0 + sharp_alpha, 1.0)
        pl = (per * w).sum() / w.sum().clamp_min(1.0)
    else:
        pl = per.mean()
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
    acc = (pol.argmax(1) == pol_idx[:, 0]).float().mean() if compute_acc \
        else torch.zeros((), device=pol.device, dtype=torch.float32)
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


def unpack_raw_records_gpu(raw: torch.Tensor):
    """Unpack `(B, 121)` uint8 GPU tensor into model inputs matching `compute_losses`."""
    boards = raw[:, 0:64].long()
    aux = raw[:, 64:66].long()
    pol_idx = raw[:, 66:76].contiguous().view(torch.uint16).to(torch.int64)
    pol_idx = pol_idx.masked_fill(pol_idx == 65535, 0)
    pol_p = raw[:, 76:86].contiguous().view(torch.float16).float()
    value = raw[:, 86:88].contiguous().view(torch.float16).squeeze(1).float()
    masks_u8 = raw[:, 88:120].reshape(-1, 4, 8)
    flags_u8 = raw[:, 120]
    return boards, aux, pol_idx, pol_p, value, masks_u8, flags_u8


class AsyncGPURingLoader:
    """High-throughput shard loader: reads contiguous 128-row shuffled chunks via
    `os.pread` into dual pre-pinned host buffers, streams to a GPU ring buffer,
    and shuffles/unpacks on-GPU (~200k+ pos/s, zero per-step pin_memory allocs)."""

    def __init__(self, train_files: list[str], batch_size: int, seed: int = 0,
                 chunk_rows: int = 128, ring_rows: int = 131072,
                 start_pass: int = 0, start_chunk_cursor: int = 0,
                 start_batch_idx: int = 0, start_ring_idx: int = 0,
                 dev: str = "cuda"):
        self.files = train_files
        self.batch_size = batch_size
        self.seed = seed
        self.chunk_rows = chunk_rows
        self.ring_rows = ring_rows
        self.dev = dev
        self.chunk_bytes = chunk_rows * REC_DT.itemsize
        self.chunks_per_ring = ring_rows // chunk_rows
        assert self.chunks_per_ring * chunk_rows == ring_rows

        self.fds = [os.open(p, os.O_RDONLY) for p in train_files]
        self.base_chunks = []
        for fi, fd in enumerate(self.fds):
            n_rows = os.fstat(fd).st_size // REC_DT.itemsize
            for ci in range(n_rows // chunk_rows):
                self.base_chunks.append((fi, ci * self.chunk_bytes))
        self.base_chunks = np.array(self.base_chunks, dtype=np.int64)
        assert len(self.base_chunks) >= self.chunks_per_ring, \
            f"need >= {self.chunks_per_ring} chunks, got {len(self.base_chunks)}"

        self.gpu_ring = torch.empty((ring_rows, REC_DT.itemsize), device=dev, dtype=torch.uint8)
        self.pinned = [
            torch.empty((ring_rows, REC_DT.itemsize), dtype=torch.uint8).pin_memory(),
            torch.empty((ring_rows, REC_DT.itemsize), dtype=torch.uint8).pin_memory(),
        ]
        self.mvs = [memoryview(p.numpy()).cast("B") for p in self.pinned]
        self.copy_stream = torch.cuda.Stream(device=dev)

        self.pass_idx = start_pass
        self._build_pass_order(start_pass)
        self.chunk_cursor = start_chunk_cursor
        self.ring_idx = start_ring_idx
        self.cur_buf = 0
        self._buf_meta = [(0, 0, 0), (0, 0, 0)]
        self._prefetch_th: threading.Thread | None = None

        self.active_pass = self.pass_idx
        self.active_cursor = self.chunk_cursor
        self.active_ring_idx = self.ring_idx
        self._fill_buf(0)
        self._swap_in()
        if start_batch_idx > 0:
            self.batch_idx = min(start_batch_idx, self.n_batches)

    def _build_pass_order(self, p_idx: int):
        rng = np.random.default_rng(self.seed + p_idx * 100003)
        perm = rng.permutation(len(self.base_chunks))
        self.pass_chunks = self.base_chunks[perm]

    def _fill_buf(self, buf_slot: int):
        # Record exact ring start coordinates for deterministic resume.
        self._buf_meta[buf_slot] = (self.pass_idx, self.chunk_cursor, self.ring_idx)
        self.ring_idx += 1
        mv = self.mvs[buf_slot]
        cb = self.chunk_bytes
        for j in range(self.chunks_per_ring):
            if self.chunk_cursor >= len(self.pass_chunks):
                self.pass_idx += 1
                self._build_pass_order(self.pass_idx)
                self.chunk_cursor = 0
            fi, off = int(self.pass_chunks[self.chunk_cursor, 0]), int(self.pass_chunks[self.chunk_cursor, 1])
            self.chunk_cursor += 1
            data = os.pread(self.fds[fi], cb, off)
            mv[j * cb:(j + 1) * cb] = data

    def _swap_in(self):
        if self._prefetch_th is not None:
            self._prefetch_th.join()
        slot = self.cur_buf
        self.active_pass, self.active_cursor, self.active_ring_idx = self._buf_meta[slot]
        with torch.cuda.stream(self.copy_stream):
            self.gpu_ring.copy_(self.pinned[slot], non_blocking=True)
        torch.cuda.current_stream(self.dev).wait_stream(self.copy_stream)
        g = torch.Generator(device=self.dev)
        g.manual_seed(self.seed + self.active_ring_idx * 1009 + 17)
        self.perm = torch.randperm(self.ring_rows, device=self.dev, generator=g)
        self.batch_idx = 0
        self.n_batches = self.ring_rows // self.batch_size

        next_slot = 1 - slot
        self.cur_buf = next_slot
        th = threading.Thread(target=self._fill_buf, args=(next_slot,), daemon=True)
        th.start()
        self._prefetch_th = th

    def next_batch(self):
        if self.batch_idx >= self.n_batches:
            self._swap_in()
        s = self.batch_idx * self.batch_size
        idx = self.perm[s:s + self.batch_size]
        self.batch_idx += 1
        raw = self.gpu_ring[idx]
        return (self.active_pass, self.active_cursor, self.batch_idx,
                unpack_raw_records_gpu(raw))

    def close(self):
        if self._prefetch_th is not None:
            self._prefetch_th.join(timeout=2.0)
            self._prefetch_th = None
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()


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
    ap.add_argument("--sharp-alpha", type=float, default=0.0,
                    help="extra policy-loss weight for sharp forks (wp gap>0.15); train only")
    ap.add_argument("--aux-weight", type=float, default=0.08)
    ap.add_argument("--aux-final-weight", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--cycles", type=int, default=1,
                    help="LR decay/rewarm cycles (SGDR); 1 = plain WSD (default)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles", default="")
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--puzzle-limit", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--ortho", choices=["ns5", "polar"], default="ns5",
                    help="MARSMuon matrix orthogonalization: ns5 (default) or polar (arXiv:2505.16932)")
    ap.add_argument("--loader", choices=["auto", "gpu_ring", "legacy"], default="auto",
                    help="auto uses AsyncGPURingLoader on CUDA when >=131k rows exist")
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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_gpu_ring = (args.loader == "gpu_ring") or (
        args.loader == "auto" and dev == "cuda" and total_avail >= 131072 and args.batch <= 131072
    )
    print(f"{args.preset}: data={args.data} train={total_avail:,} val={len(val_mm):,} "
          f"positions={positions:,} steps={total_steps:,} loader={'gpu_ring' if use_gpu_ring else f'legacy(mix={args.mix_shards})'}",
          flush=True)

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
    use_fused_adam = (dev == "cuda")
    if args.optimizer == "mars":
        opt_muon = MARSMuon(muon_params, lr=muon_lr, momentum=0.95, gamma=0.025,
                            nesterov=True, ns_steps=5, weight_decay=0.0, ortho=args.ortho)
        opt_adam = AdEMAMix(adam_params, lr=args.adam_lr,
                            betas=(0.9, 0.95, 0.9995), alpha=3.0,
                            alpha_warmup_steps=200, weight_decay=0.0)
    elif args.optimizer == "mars_muon":
        opt_muon = MARSMuon(muon_params, lr=muon_lr, momentum=0.95, gamma=0.025,
                            nesterov=True, ns_steps=5, weight_decay=0.0, ortho=args.ortho)
        opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr,
                                     betas=(0.9, 0.95), weight_decay=0.0,
                                     fused=use_fused_adam)
    else:
        opt_muon = torch.optim.Muon(muon_params, lr=muon_lr, momentum=0.95,
                                    nesterov=True, ns_steps=5, weight_decay=0.0,
                                    adjust_lr_fn="original")
        opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr,
                                     betas=(0.9, 0.95), weight_decay=0.0,
                                     fused=use_fused_adam)
    print(f"optimizer={args.optimizer}(ortho={args.ortho}) muon tensors={len(muon_params)} "
          f"adam tensors={len(adam_params)}(fused={use_fused_adam}) muon_lr={muon_lr} adam_lr={args.adam_lr}",
          flush=True)

    step = 0
    best_val = float("inf")
    start_pass, start_group, start_group_step, start_ring_idx = 0, 0, 0, 0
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
        start_ring_idx = int(payload.get("ring_idx", 0))
        print(f"resumed {args.resume} at step {step} best_val={best_val:.4f} "
              f"(pass={start_pass} group={start_group} gs={start_group_step})",
              flush=True)
    resumed_step = step

    def lr_factor(s):
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        if args.cycles > 1:
            # SGDR-style: linear decay per cycle (to 12% except final cycle
            # to 0), rewarm to peak at cycle boundaries. Each decay harvests
            # the plateau bump; rewarm escapes to a wider basin. Default
            # cycles=1 keeps the exact WSD behavior below.
            cycle_len = max(1, (total_steps - args.warmup) // args.cycles)
            pos = s - args.warmup
            cyc = min(pos // cycle_len, args.cycles - 1)
            frac = min(1.0, (pos - cyc * cycle_len) / max(1, cycle_len))
            floor = 0.0 if cyc == args.cycles - 1 else 0.12
            return 1.0 - (1.0 - floor) * frac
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

    def forward_and_loss(raw_batch, aw_t, calc_acc: bool):
        return compute_losses(model, raw_batch, aw_t, args.value_weight,
                              want_aux, bit_shifts, flag_shifts,
                              sharp_alpha=args.sharp_alpha, compute_acc=calc_acc)

    train_step_fn = torch.compile(forward_and_loss, mode=args.compile_mode) \
        if args.compile else forward_and_loss

    @torch.no_grad()
    def eval_batch_fn(raw_batch):
        return compute_losses(model, raw_batch, 0.0, args.value_weight,
                              want_aux, bit_shifts, flag_shifts, compute_acc=True)

    eval_fn = torch.compile(eval_batch_fn, mode=args.compile_mode, dynamic=True) \
        if (args.compile and dev == "cuda") else eval_batch_fn

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = torch.zeros(4, device=dev, dtype=torch.float32)
        n = 0
        for i in range(0, len(val_mm), 2048):
            rows = val_mm[i:i + 2048]
            batch = to_device_batch(pack_host_batch(rows, pin=(dev == "cuda")), dev)
            _, pl, vl, al, acc = eval_fn(batch)
            k = len(rows)
            tot.add_(torch.stack([pl, vl, al, acc]) * k)
            n += k
        model.train()
        return (tot / max(1, n)).cpu().tolist()  # pol, val, aux, acc

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")
    run_gpu = torch.zeros(4, device=dev, dtype=torch.float32)
    run_batches = 0
    acc_batches = 0
    t0 = time.time()
    print(f"start step={step} dev={dev} compile={args.compile}", flush=True)

    final_evaluated = False
    cur_pass, cur_group, cur_gs, cur_ring_idx = start_pass, start_group, start_group_step, start_ring_idx

    def maybe_eval(final=False, train_stats=None):
        nonlocal best_val, final_evaluated
        if final:
            final_evaluated = True
        pl, vl, al, acc = evaluate()
        if train_stats is not None:
            ts = train_stats
        else:
            vals = run_gpu.cpu().tolist()
            ts = [vals[0] / max(1, run_batches), vals[1] / max(1, run_batches),
                  vals[2] / max(1, run_batches), vals[3] / max(1, acc_batches)]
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
            "ring_idx": cur_ring_idx,
        })

    def batch_stream():
        if use_gpu_ring:
            loader = AsyncGPURingLoader(
                train_files, args.batch, seed=args.seed,
                start_pass=start_pass, start_chunk_cursor=start_group,
                start_batch_idx=start_group_step, start_ring_idx=start_ring_idx,
                dev=dev,
            )
            try:
                while True:
                    p_i, c_i, b_i, dev_b = loader.next_batch()
                    yield p_i, c_i, b_i, loader.active_ring_idx, dev_b, True
            finally:
                loader.close()
        else:
            pin = dev.startswith("cuda")
            for p_i, g_i, gs_i, hb in prefetched_batches(
                train_files, args.batch, args.mix_shards, args.seed,
                start_pass, start_group, start_group_step, pin=pin,
            ):
                yield p_i, g_i, gs_i, 0, hb, False

    if step < total_steps:
        prev_pass = start_pass
        for p_idx, g_idx, gs, r_idx, payload_b, on_dev in batch_stream():
            if p_idx != prev_pass:
                print(f"WARNING: positions target exceeds 1 pass; starting pass {p_idx + 1}",
                      flush=True)
                prev_pass = p_idx
            cur_pass, cur_group, cur_gs, cur_ring_idx = p_idx, g_idx, gs, r_idx
            set_lrs(step)
            aux_w_t.fill_(aux_weight(step))
            batch = payload_b if on_dev else to_device_batch(payload_b, dev)
            # Sample train top-1 accuracy every 20 steps (+ log/eval steps) to avoid
            # scanning [B, 4096] argmax on every batch.
            calc_acc = (step % 20 == 0) or ((step + 1) % args.log_every == 0) or (step + 1 == total_steps)
            loss, pl, vl, al, acc = train_step_fn(batch, aux_w_t, calc_acc)
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            opt_muon.step()
            opt_adam.step()
            step += 1
            with torch.no_grad():
                run_gpu[0].add_(pl.detach())
                run_gpu[1].add_(vl.detach())
                run_gpu[2].add_(al.detach())
                if calc_acc:
                    run_gpu[3].add_(acc.detach())
                    acc_batches += 1
            run_batches += 1

            do_log = step % args.log_every == 0
            do_eval = step % args.eval_every == 0 or step == total_steps
            if do_log or do_eval:
                assert torch.isfinite(run_gpu).all(), f"non-finite loss near step {step}"
                vals = run_gpu.cpu().tolist()
                r = [vals[0] / max(1, run_batches), vals[1] / max(1, run_batches),
                     vals[2] / max(1, run_batches), vals[3] / max(1, acc_batches)]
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
                acc_batches = 0
            if step >= total_steps:
                break

    if step > 0 and not final_evaluated:
        maybe_eval(final=True)
    save_checkpoint(model, os.path.join(args.out, "final.pt"))
    print(f"done steps={step} -> {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
