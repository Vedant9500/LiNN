#!/usr/bin/env python3
"""Train LiNN v3 Stage 0 on 160-byte REC_DT_V2 shards.

Uses `AsyncGPURingLoader` (os.pread + dual pinned double-buffers + GPU randperm)
on CUDA with >=131k rows, falling back cleanly on CPU or tiny test fixtures.
Optimizer: `MARSMuon` on 2D block matrices + fused `AdamW` on embeddings/norms/GAB/heads.
Schedule: WSD (500-step warmup, constant, linear decay over final 25%), with
optional EMA/SWA averaging over the cooldown tail.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import threading
import time

import numpy as np
import torch

from eval_pawn import puzzle_accuracy
from loss_v3 import (
    LossHelperTables,
    LossV3Config,
    REC_DT_V2,
    compute_losses_v3,
)
from model_v3 import (
    PawnV3Config,
    PawnV3Transformer,
    count_params,
    save_v3_checkpoint,
)
from optim_pawn import MARSMuon


def load_records_v2(path: str) -> np.memmap:
    mm = np.memmap(path, dtype=REC_DT_V2, mode="r")
    assert len(mm) * REC_DT_V2.itemsize == os.path.getsize(path), path
    return mm


def load_raw_u8_v2(path: str) -> np.memmap:
    n_bytes = os.path.getsize(path)
    assert n_bytes % REC_DT_V2.itemsize == 0, path
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n_bytes // REC_DT_V2.itemsize, REC_DT_V2.itemsize))


def iter_raw_batches(train_files: list[str], batch_size: int, seed: int, dev: str):
    """Fallback batch iterator for CPU or small (<131k rows) fixtures."""
    pass_idx = 0
    while True:
        rng = np.random.default_rng(seed + pass_idx * 100003)
        order = rng.permutation(len(train_files))
        chunks = [load_raw_u8_v2(train_files[i]) for i in order]
        all_rows = np.concatenate(chunks, axis=0)
        perm = rng.permutation(len(all_rows))
        for s in range(0, len(all_rows) - batch_size + 1, batch_size):
            batch_np = np.ascontiguousarray(all_rows[perm[s:s + batch_size]])
            yield pass_idx, 0, s // batch_size + 1, torch.from_numpy(batch_np).to(dev)
        pass_idx += 1


class AsyncGPURingLoaderV2:
    """Streams 160-byte `REC_DT_V2` rows into a GPU ring buffer via `os.pread`."""

    def __init__(
        self,
        weighted_files: list[tuple[str, int]],
        batch_size: int,
        seed: int = 0,
        chunk_rows: int = 128,
        ring_rows: int = 131072,
        start_pass: int = 0,
        start_chunk_cursor: int = 0,
        start_batch_idx: int = 0,
        start_ring_idx: int = 0,
        dev: str = "cuda",
    ):
        self.files = [p for p, _ in weighted_files]
        self.batch_size = batch_size
        self.seed = seed
        self.chunk_rows = chunk_rows
        self.ring_rows = ring_rows
        self.dev = dev
        self.rec_size = REC_DT_V2.itemsize
        self.chunk_bytes = chunk_rows * self.rec_size
        self.chunks_per_ring = ring_rows // chunk_rows
        assert self.chunks_per_ring * chunk_rows == ring_rows

        self.fds = [os.open(p, os.O_RDONLY) for p in self.files]
        base_chunks = []
        for fi, (fd, (_, mult)) in enumerate(zip(self.fds, weighted_files)):
            n_rows = os.fstat(fd).st_size // self.rec_size
            for _ in range(mult):
                for ci in range(n_rows // chunk_rows):
                    base_chunks.append((fi, ci * self.chunk_bytes))
        self.base_chunks = np.array(base_chunks, dtype=np.int64)
        assert len(self.base_chunks) >= self.chunks_per_ring, (
            f"need >= {self.chunks_per_ring} chunks, got {len(self.base_chunks)}"
        )

        self.gpu_ring = torch.empty((ring_rows, self.rec_size), device=dev, dtype=torch.uint8)
        self.pinned = [
            torch.empty((ring_rows, self.rec_size), dtype=torch.uint8).pin_memory(),
            torch.empty((ring_rows, self.rec_size), dtype=torch.uint8).pin_memory(),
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
        self._fill_error: BaseException | None = None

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
        self._buf_meta[buf_slot] = (self.pass_idx, self.chunk_cursor, self.ring_idx)
        self.ring_idx += 1
        mv = self.mvs[buf_slot]
        cb = self.chunk_bytes
        for j in range(self.chunks_per_ring):
            if self.chunk_cursor >= len(self.pass_chunks):
                self.pass_idx += 1
                self._build_pass_order(self.pass_idx)
                self.chunk_cursor = 0
            fi = int(self.pass_chunks[self.chunk_cursor, 0])
            off = int(self.pass_chunks[self.chunk_cursor, 1])
            self.chunk_cursor += 1
            data = os.pread(self.fds[fi], cb, off)
            if len(data) != cb:
                raise IOError(f"short pread on chunk fi={fi} off={off}: {len(data)} != {cb}")
            mv[j * cb:(j + 1) * cb] = data

    def _fill_thread(self, buf_slot: int):
        # Capture prefetch exceptions: join() alone would swallow them and
        # training would silently continue on stale buffer contents.
        try:
            self._fill_buf(buf_slot)
        except BaseException as e:  # noqa: BLE001 - re-raised in _swap_in
            self._fill_error = e

    def _swap_in(self):
        if self._prefetch_th is not None:
            self._prefetch_th.join()
            if self._fill_error is not None:
                raise RuntimeError("ring-loader prefetch failed") from self._fill_error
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
        self._fill_error = None
        th = threading.Thread(target=self._fill_thread, args=(next_slot,), daemon=True)
        th.start()
        self._prefetch_th = th

    def next_batch(self):
        if self.batch_idx >= self.n_batches:
            self._swap_in()
        s = self.batch_idx * self.batch_size
        idx = self.perm[s:s + self.batch_size]
        self.batch_idx += 1
        return (
            self.active_pass,
            self.active_cursor,
            self.batch_idx,
            self.gpu_ring[idx],
        )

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
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=10_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--mlp-mult", type=float, default=2.0)
    ap.add_argument("--muon-lr", type=float, default=0.012)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--tau-pol", type=float, default=0.25)
    ap.add_argument("--sharp-alpha", type=float, default=1.0)
    ap.add_argument("--w-mlh", type=float, default=0.05)
    ap.add_argument("--w-v-scalar", type=float, default=0.50)
    ap.add_argument("--split-vh", action="store_true")
    ap.add_argument("--q-anchor-grad-scale", type=float, default=0.0)
    ap.add_argument("--pol-include-negs", action="store_true")
    ap.add_argument("--w-neg-pol", type=float, default=0.0)
    ap.add_argument("--neg-pol-min-gap", type=float, default=0.12)
    ap.add_argument("--neg-pol-max-margin", type=float, default=2.8)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--puzzles", default=None)
    ap.add_argument("--puzzle-limit", type=int, default=2000)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lr-min", type=float, default=0.05)
    ap.add_argument("--tail-positions", type=int, default=0)
    ap.add_argument("--tail-lr-start", type=float, default=0.05)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_specs = [d.strip() for d in args.data.split(",") if d.strip()]
    weighted_files: list[tuple[str, int]] = []
    first_dir = None
    for spec in data_specs:
        if "*" in spec:
            dd, mult_s = spec.rsplit("*", 1)
            mult = int(mult_s)
        else:
            dd, mult = spec, 1
        if first_dir is None:
            first_dir = dd
        for p in sorted(glob.glob(os.path.join(dd, "train_*.bin"))):
            weighted_files.append((p, mult))
    train_files = [p for p, _ in weighted_files]
    val_path = os.path.join(first_dir, "val.bin")
    assert weighted_files and os.path.exists(val_path), f"missing train/val in {args.data}"

    total_rows = sum((os.path.getsize(p) // REC_DT_V2.itemsize) for p in train_files)
    eff_rows = sum((os.path.getsize(p) // REC_DT_V2.itemsize) * mult for p, mult in weighted_files)
    total_steps = max(1, args.positions // args.batch)
    warmup = min(500, max(1, total_steps // 10))
    decay_start = int(0.75 * total_steps)
    print(
        f"train_v3: dev={dev} files={len(train_files)} unique_rows={total_rows:,} eff_rows={eff_rows:,} "
        f"steps={total_steps:,} batch={args.batch} warmup={warmup} decay={decay_start}"
    )

    cfg = PawnV3Config(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        mlp_mult=args.mlp_mult,
        use_aux=True,
        use_v3_heads=True,
        split_vh=args.split_vh,
        q_anchor_grad_scale=args.q_anchor_grad_scale,
    )
    model = PawnV3Transformer(cfg, use_triton_attn=not args.no_triton).to(dev)
    print(f"model_v3: params={count_params(model):,} (stripped={sum(p.numel() for n, p in model.named_parameters() if not any(n.startswith(k) for k in ('aux_', 'rep_', 'pk_under', 'v_sf_bins', 'v_wdl', 'err_head', 'mlh_head', 'v_err_in', 'v_mlh_in', 'aq', 'ak', 'promo_q'))):,})")

    loss_cfg = LossV3Config(
        tau_pol=args.tau_pol,
        sharp_alpha=args.sharp_alpha,
        w_mlh=args.w_mlh,
        w_v_scalar=args.w_v_scalar,
        pol_include_negs=args.pol_include_negs,
        w_neg_pol=args.w_neg_pol,
        neg_pol_min_gap=args.neg_pol_min_gap,
        neg_pol_max_margin=args.neg_pol_max_margin,
        mirror_aug=not args.no_mirror,
    )
    tables = LossHelperTables(dev, cfg.n_hl_bins, cfg.hl_sigma_bins)

    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        is_block_mat = (
            name.startswith("blocks.")
            and p.ndim == 2
            and any(k in name for k in (".qkv.", ".proj.", ".up.", ".down."))
        )
        (muon_params if is_block_mat else adam_params).append(p)
    opt_muon = MARSMuon(muon_params, lr=args.muon_lr, momentum=0.95, gamma=0.025,
                        nesterov=True, weight_decay=0.0, ns_steps=5, ortho="ns5")
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, betas=(0.9, 0.95),
                                 weight_decay=0.0, fused=(dev == "cuda"))

    ema_sd: dict[str, torch.Tensor] | None = None
    start_step = 0
    best_val = float("inf")
    loader_state = {"pass": 0, "cursor": 0, "batch": 0, "ring": 0}
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev, weights_only=True)
        model.load_state_dict(ckpt["sd"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", best_val))
        loader_state = ckpt.get("loader", loader_state)
        ema_sd = {k: v.to(dev) for k, v in ckpt["ema_sd"].items()} if "ema_sd" in ckpt else None
        print(f"resumed at step {start_step}, best_val={best_val:.4f}")

    is_tail = args.tail_positions > 0
    if is_tail:
        tail_steps = max(1, args.tail_positions // args.batch)
        total_steps = start_step + tail_steps
        decay_start = start_step
        print(f"cooldown tail: start={start_step} -> total={total_steps} ({tail_steps} steps, lr {args.tail_lr_start}->{args.lr_min})")

    def lr_factor(s: int) -> float:
        if is_tail:
            frac = (s - start_step) / max(1, total_steps - start_step)
            return max(args.lr_min, args.tail_lr_start * (1.0 - frac))
        if s < warmup:
            return (s + 1) / warmup
        if s < decay_start:
            return 1.0
        return max(args.lr_min, 1.0 - (s - decay_start) / max(1, total_steps - decay_start))

    def aux_weight(s: int) -> float:
        if is_tail:
            return 0.01
        if s < decay_start:
            return 0.08
        frac = min(1.0, (s - decay_start) / max(1, total_steps - decay_start))
        return 0.08 - 0.07 * frac

    def set_lrs(s: int):
        f = lr_factor(s)
        for pg in opt_muon.param_groups:
            pg["lr"] = args.muon_lr * f
        for pg in opt_adam.param_groups:
            pg["lr"] = args.adam_lr * f

    def forward_and_loss(raw_batch, aw_t, calc_acc: bool):
        return compute_losses_v3(model, raw_batch, loss_cfg, tables, aw_t, want_aux=True, compute_acc=calc_acc)

    train_step_fn = torch.compile(forward_and_loss, mode=args.compile_mode) if args.compile else forward_and_loss

    val_raw = load_raw_u8_v2(val_path)
    val_loss_cfg = LossV3Config(
        tau_pol=args.tau_pol,
        sharp_alpha=args.sharp_alpha,
        w_v_scalar=args.w_v_scalar,
        pol_include_negs=args.pol_include_negs,
        w_neg_pol=args.w_neg_pol,
        neg_pol_min_gap=args.neg_pol_min_gap,
        neg_pol_max_margin=args.neg_pol_max_margin,
        mirror_aug=False,  # deterministic validation
    )

    @torch.no_grad()
    def evaluate(eval_model):
        eval_model.eval()
        tot_pol = tot_vsf = tot_vwdl = tot_q = tot_hinge = tot_acc = 0.0
        n_b = 0
        for s in range(0, len(val_raw), args.batch):
            chunk = np.array(val_raw[s:s + args.batch], copy=True)
            raw_t = torch.from_numpy(chunk).to(dev)
            _, m = compute_losses_v3(eval_model, raw_t, val_loss_cfg, tables, 0.0, want_aux=False, compute_acc=True)
            tot_pol += float(m["pol"])
            tot_vsf += float(m["v_sf"])
            tot_vwdl += float(m["v_wdl"])
            tot_q += float(m["q"])
            tot_hinge += float(m["hinge"])
            tot_acc += float(m["acc"])
            n_b += 1
        eval_model.train()
        return {
            "val_pol": tot_pol / n_b,
            "val_vsf": tot_vsf / n_b,
            "val_vwdl": tot_vwdl / n_b,
            "val_q": tot_q / n_b,
            "val_hinge": tot_hinge / n_b,
            "val_acc": tot_acc / n_b,
        }

    use_ring = (dev == "cuda") and (total_rows >= 131072)
    ring_loader = None
    fallback_iter = None
    if use_ring:
        ring_loader = AsyncGPURingLoaderV2(
            weighted_files, args.batch, seed=args.seed,
            start_pass=loader_state["pass"],
            start_chunk_cursor=loader_state["cursor"],
            start_batch_idx=loader_state["batch"],
            start_ring_idx=loader_state["ring"],
            dev=dev,
        )
    else:
        fallback_iter = iter_raw_batches(train_files, args.batch, args.seed, dev)

    def save_ckpt(path: str, step: int, extra_stats: dict | None = None):
        payload_extra = {
            "step": step,
            "best_val": best_val,
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "loader": {
                "pass": ring_loader.active_pass if ring_loader else 0,
                "cursor": ring_loader.active_cursor if ring_loader else 0,
                "batch": ring_loader.batch_idx if ring_loader else 0,
                "ring": ring_loader.active_ring_idx if ring_loader else 0,
            },
        }
        if ema_sd is not None:
            payload_extra["ema_sd"] = {k: v.cpu() for k, v in ema_sd.items()}
        if extra_stats:
            payload_extra.update(extra_stats)
        save_v3_checkpoint(model, path, payload_extra)

    def maybe_eval(step: int, final: bool = False):
        nonlocal best_val
        res = evaluate(model)
        puz_str = ""
        if args.puzzles and os.path.exists(args.puzzles):
            # Evaluate stripped Stage-0 view (4096-way pol + scalar val)
            orig_v3 = model.cfg.use_v3_heads
            model.cfg.use_v3_heads = False
            try:
                puz = puzzle_accuracy(model, device=dev, path=args.puzzles,
                                      limit=(None if final else args.puzzle_limit), batch=512)
                res["puzzles_acc"] = puz["acc"]
                puz_str = f" puz={puz['acc']*100:.2f}%"
            finally:
                model.cfg.use_v3_heads = orig_v3

        ema_str = ""
        if final and ema_sd is not None:
            ema_model = PawnV3Transformer(copy.copy(cfg), use_triton_attn=not args.no_triton).to(dev)
            ema_model.load_state_dict(ema_sd)
            ema_res = evaluate(ema_model)
            res["ema_val_pol"] = ema_res["val_pol"]
            res["ema_val_acc"] = ema_res["val_acc"]
            ema_str = f" | ema_pol={ema_res['val_pol']:.4f} ema_acc={ema_res['val_acc']*100:.2f}%"
            if args.puzzles and os.path.exists(args.puzzles):
                ema_model.cfg.use_v3_heads = False
                epuz = puzzle_accuracy(ema_model, device=dev, path=args.puzzles, limit=None, batch=512)
                res["ema_puzzles_acc"] = epuz["acc"]
                ema_str += f" ema_puz={epuz['acc']*100:.2f}%"
                ema_model.cfg.use_v3_heads = True  # restore before save (cfg is persisted)
            save_v3_checkpoint(ema_model, os.path.join(args.out, "ema_final.pt"), {"step": step, **res})

        print(
            f"[eval step={step}] val_pol={res['val_pol']:.4f} val_acc={res['val_acc']*100:.2f}% "
            f"val_vsf={res['val_vsf']:.4f} val_vwdl={res['val_vwdl']:.4f} "
            f"val_q={res['val_q']:.4f} hinge={res['val_hinge']:.4f}{puz_str}{ema_str}"
        )
        with open(os.path.join(args.out, "metrics.jsonl"), "a") as mf:
            mf.write(json.dumps({"step": step, **res}) + "\n")
        if res["val_pol"] < best_val:
            best_val = res["val_pol"]
            save_ckpt(os.path.join(args.out, "best.pt"), step, res)
        save_ckpt(os.path.join(args.out, "last.pt"), step, res)

    model.train()
    t_start = time.time()
    t_log = t_start
    run_sum = np.zeros(7, dtype=np.float64)
    n_log = 0
    last_acc = 0.0

    try:
        for step in range(start_step, total_steps):
            set_lrs(step)
            aw = aux_weight(step)
            aw_t = torch.tensor(aw, device=dev, dtype=torch.float32)
            calc_acc = ((step + 1) % args.log_every == 0) or (step == total_steps - 1)

            if ring_loader is not None:
                pass_idx, _, _, raw_batch = ring_loader.next_batch()
            else:
                pass_idx, _, _, raw_batch = next(fallback_iter)

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss, m = train_step_fn(raw_batch, aw_t, calc_acc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()

            # EMA over final 25% WSD cooldown tail
            if step >= decay_start:
                with torch.no_grad():
                    if ema_sd is None:
                        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        d = args.ema_decay
                        for k, v in model.state_dict().items():
                            ema_sd[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

            run_sum += np.array([
                float(m["total"]), float(m["pol"]), float(m["v_sf"]),
                float(m["v_wdl"]), float(m["q"]), float(m["hinge"]),
                float(m["rep"]),
            ])
            n_log += 1
            if calc_acc:
                last_acc = float(m["acc"])

            if (step + 1) % args.log_every == 0:
                now = time.time()
                dt = now - t_log
                t_log = now
                pos_s = (n_log * args.batch) / max(dt, 1e-6)
                av = run_sum / n_log
                print(
                    f"step={step + 1}/{total_steps} pass={pass_idx} lr={lr_factor(step):.3f} "
                    f"tot={av[0]:.4f} pol={av[1]:.4f} vsf={av[2]:.4f} wdl={av[3]:.4f} "
                    f"q={av[4]:.4f} hng={av[5]:.4f} rep={av[6]:.4f} acc={last_acc*100:.1f}% "
                    f"({pos_s:.0f} pos/s)",
                    flush=True,
                )
                run_sum[:] = 0.0
                n_log = 0

            if (step + 1) % args.eval_every == 0 and (step + 1) < total_steps:
                maybe_eval(step + 1, final=False)

        maybe_eval(total_steps, final=True)
        save_ckpt(os.path.join(args.out, "final.pt"), total_steps)
        print(f"DONE {total_steps} steps in {(time.time() - t_start)/60:.1f} min")
    finally:
        if ring_loader is not None:
            ring_loader.close()


if __name__ == "__main__":
    main()
