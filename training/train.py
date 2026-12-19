#!/usr/bin/env python3
"""Train LiNN with v3 heads on 160-byte REC_DT_V2 shards.

Uses `AsyncGPURingLoader` (os.pread + dual pinned double-buffers + GPU randperm)
on CUDA with >=131k rows, falling back cleanly on CPU or tiny test fixtures.
Optimizer: `MARSMuon` on 2D block matrices + fused `AdamW` on embeddings/norms/GAB/heads.
Schedule: WSD (500-step warmup, constant, linear decay over final 25%), with
optional EMA/SWA averaging over the cooldown tail.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import glob
import hashlib
import json
import os
import subprocess
import threading
import time

import numpy as np
import torch

from distill import DISTILL_REC_DT, DistillLossConfig, compute_losses_distill
from eval_pawn import puzzle_accuracy
from geometry import GEO_PACKS, INPUT_MASK_INDICES
from loss import (
    LossHelperTables,
    LossV3Config,
    REC_DT_V2,
    compute_losses_v3,
)
from model import (
    PawnV3Config,
    PawnV3Transformer,
    count_params,
    save_v3_checkpoint,
)
from optim_pawn import MARSMuon


class ThermalGuard:
    """Closed-loop VRAM-junction pause/resume (adapted from LOD `train.py`).

    Reads GPU memory-junction + hotspot temps via NVAPI `0x65FE3AAD`
    (168-byte ver=2 struct; works on this Linux box via
    `libnvidia-api.so.1`, where NVML `temperature.memory` is N/A).
    When junction >= pause_mem, sleeps in-process until it falls below
    resume_mem. Disabled (with a loud startup warning) if NVAPI is absent.
    """

    def __init__(self, pause_mem: float = 103.0, resume_mem: float = 98.0, check_every: int = 20):
        self.pause_mem = float(pause_mem)
        self.resume_mem = float(resume_mem)
        self.check_every = max(1, int(check_every))
        self._nvapi = self._init_nvapi()
        self.pause_events = 0
        self.pause_seconds = 0.0
        self.last_mem: float | None = None
        self.last_edge: float | None = None
        self.last_power: float | None = None
        self.enabled = self._nvapi is not None
        print(f"[thermal] guard {'ENABLED' if self.enabled else 'DISABLED (NVAPI unavailable)'} "
              f"pause>={self.pause_mem:.0f}C resume<{self.resume_mem:.0f}C every {self.check_every} steps",
              flush=True)

    @staticmethod
    def _init_nvapi():
        for lib_name in ("libnvidia-api.so.1", "nvapi64.dll"):
            try:
                lib = ctypes.CDLL(lib_name)
                break
            except OSError:
                continue
        else:
            return None
        try:
            lib.nvapi_QueryInterface.restype = ctypes.c_void_p
            lib.nvapi_QueryInterface.argtypes = [ctypes.c_uint32]

            def _resolve(fid, restype, argtypes):
                addr = lib.nvapi_QueryInterface(fid)
                return ctypes.CFUNCTYPE(restype, *argtypes)(addr) if addr else None

            init_fn = _resolve(0x0150E828, ctypes.c_int, [])
            enum_fn = _resolve(0xE5AC921F, ctypes.c_int, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)])
            sensors_fn = _resolve(0x65FE3AAD, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p])
            if not (init_fn and enum_fn and sensors_fn) or init_fn() != 0:
                return None
            handles = (ctypes.c_void_p * 64)()
            count = ctypes.c_uint32(0)
            if enum_fn(handles, ctypes.byref(count)) != 0 or count.value == 0:
                return None
            buf = (ctypes.c_int32 * 42)()
            return sensors_fn, handles[0], buf
        except Exception:
            return None

    def read_mem_junction(self) -> float | None:
        if self._nvapi is None:
            return None
        sensors_fn, handle, buf = self._nvapi
        try:
            ctypes.memset(buf, 0, ctypes.sizeof(buf))
            buf[0] = 168 | (2 << 16)
            buf[1] = 0xFF
            if sensors_fn(handle, buf) != 0:
                return None
            raw = int(buf[17])  # memory junction, 1/256 C units (LOD/HWiNFO layout)
            return round(raw / 256.0, 2) if 0 < raw < 150 * 256 else None
        except Exception:
            return None

    @staticmethod
    def read_edge_power() -> tuple[float | None, float | None]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=5, text=True).strip()
            parts = [p.strip() for p in out.split(",")]
            temp = float(parts[0]) if parts and parts[0] not in ("N/A", "[N/A]") else None
            power = float(parts[1]) if len(parts) > 1 and parts[1] not in ("N/A", "[N/A]") else None
            return temp, power
        except Exception:
            return None, None

    def check(self, step: int):
        if not self.enabled or (step + 1) % self.check_every != 0:
            return
        mem = self.read_mem_junction()
        edge, power = self.read_edge_power()
        self.last_mem, self.last_edge, self.last_power = mem, edge, power
        if mem is None or mem < self.pause_mem:
            return
        self.pause_events += 1
        t0 = time.time()
        print(f"[thermal] PAUSE at step {step + 1}: vram_junc={mem:.1f}C (limit {self.pause_mem:.0f}C) "
              f"edge={edge}C power={power}W", flush=True)
        while mem is not None and mem >= self.resume_mem:
            time.sleep(10.0)
            mem = self.read_mem_junction()
        slept = time.time() - t0
        self.pause_seconds += slept
        edge, power = self.read_edge_power()
        self.last_mem, self.last_edge, self.last_power = mem, edge, power
        print(f"[thermal] RESUME at step {step + 1}: vram_junc={mem}C after {slept:.0f}s pause "
              f"(event #{self.pause_events}) edge={edge}C power={power}W", flush=True)


def load_records_v2(path: str) -> np.memmap:
    mm = np.memmap(path, dtype=REC_DT_V2, mode="r")
    assert len(mm) * REC_DT_V2.itemsize == os.path.getsize(path), path
    return mm


def load_raw_u8_v2(path: str, rec_size: int = REC_DT_V2.itemsize) -> np.memmap:
    n_bytes = os.path.getsize(path)
    assert n_bytes % rec_size == 0, path
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n_bytes // rec_size, rec_size))


def export_counts(model):
    """Match the Stage-0 and Stage-1 head selections in export.py."""
    train_only = {"aux_sq", "aux_flag", "rep_q", "rep_k", "mlh_head", "v_mlh_in"}
    stage1_only = {"pk_under", "v_sf_bins", "v_wdl", "err_head", "v_err_in",
                   "v_wdl_in", "aq", "ak", "promo_q"}
    stage1_leaf = {"skip_q_fwd", "skip_q_rev"}
    stage0 = stage1 = 0
    for name, tensor in model.state_dict().items():
        head = name.split(".", 1)[0]
        leaf = name.rsplit(".", 1)[-1]
        if head not in train_only:
            stage1 += tensor.numel()
            if head not in stage1_only and leaf not in stage1_leaf:
                stage0 += tensor.numel()
    return stage0, stage1


def parse_mlp_mult(val: str) -> float:
    if "/" in val:
        num, den = val.split("/", 1)
        return float(num) / float(den)
    return float(val)


def parse_attn_skip(val: str, layers: int) -> tuple[int, ...]:
    if not val:
        return ()
    out = []
    for part in val.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p == "last":
            out.append(layers - 1)
        else:
            idx = int(p)
            out.append(layers + idx if idx < 0 else idx)
    return tuple(sorted(set(out)))


def load_holdout_index(path, train_files, puzzles=None):
    """Validate the exact shards and validation inputs scanned by prep_v2_holdout."""
    with open(path, "rb") as f:
        raw = f.read()
    index = json.loads(raw)
    shards = index["shards"]
    if index["version"] != 1 or set(shards) != {os.path.realpath(p) for p in train_files}:
        raise ValueError("holdout index version or training files differ, rebuild the index")
    inputs = index["holdouts"]
    required = {os.path.realpath(os.path.join(os.path.dirname(p), "val.bin")) for p in train_files}
    if puzzles:
        required.add(os.path.realpath(puzzles))
    if not required.issubset(inputs):
        raise ValueError("validation or puzzle file missing from holdout index")

    def check(name, signature):
        st = os.stat(name)
        if [st.st_size, st.st_mtime_ns] != signature:
            raise ValueError(f"stale holdout index for {name}")

    for name, signature in inputs.items():
        check(name, signature)
    excluded = {}
    for p in train_files:
        entry = shards[os.path.realpath(p)]
        check(p, entry["signature"])
        rows = entry["exclude"]
        n = entry["signature"][0] // REC_DT_V2.itemsize
        if rows != sorted(set(rows)) or any(type(i) is not int or not 0 <= i < n for i in rows):
            raise ValueError(f"invalid holdout row list for {p}")
        excluded[p] = rows
    return excluded, hashlib.sha256(raw).hexdigest()


def chunk_repairs(path, excluded, chunk_rows, rec_size: int = REC_DT_V2.itemsize):
    """Fill excluded prefix rows from clean tail rows before truncating the shard.

    Each retained row occurs exactly once. Cache only sparse replacement bytes
    so the normal ring loader still does one contiguous pread per chunk.
    """
    repairs = {}
    if not excluded:
        return repairs
    data = load_raw_u8_v2(path, rec_size=rec_size)
    end = len(data) - len(excluded)
    banned = set(excluded)
    donors = (i for i in range(end, len(data)) if i not in banned)
    for i in excluded:
        if i >= end:
            break
        chunk, offset = divmod(i, chunk_rows)
        repairs.setdefault(chunk, []).append((offset * rec_size, data[next(donors)].tobytes()))
    return repairs


def iter_raw_batches(
    train_files: list[str],
    batch_size: int,
    seed: int,
    dev: str,
    excluded=None,
    rec_size: int = REC_DT_V2.itemsize,
):
    """Fallback batch iterator for CPU or small (<131k rows) fixtures."""
    pass_idx = 0
    while True:
        rng = np.random.default_rng(seed + pass_idx * 100003)
        order = rng.permutation(len(train_files))
        chunks = []
        for i in order:
            path = train_files[i]
            raw = load_raw_u8_v2(path, rec_size=rec_size)
            rows = (excluded or {}).get(path)
            chunks.append(np.delete(raw, rows, axis=0) if rows else raw)
        all_rows = np.concatenate(chunks, axis=0)
        perm = rng.permutation(len(all_rows))
        for s in range(0, len(all_rows) - batch_size + 1, batch_size):
            batch_np = np.ascontiguousarray(all_rows[perm[s:s + batch_size]])
            yield pass_idx, 0, s // batch_size + 1, torch.from_numpy(batch_np).to(dev)
        pass_idx += 1


class AsyncGPURingLoaderV2:
    """Streams fixed-size `REC_DT_V2` or `DISTILL_REC_V1` rows into a GPU ring buffer via `os.pread`."""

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
        excluded=None,
        rec_size: int = REC_DT_V2.itemsize,
    ):
        self.files = [p for p, _ in weighted_files]
        self.batch_size = batch_size
        self.seed = seed
        self.chunk_rows = chunk_rows
        self.ring_rows = ring_rows
        self.dev = dev
        self.rec_size = rec_size
        self.chunk_bytes = chunk_rows * self.rec_size
        self.chunks_per_ring = ring_rows // chunk_rows
        assert self.chunks_per_ring * chunk_rows == ring_rows

        self.fds = [os.open(p, os.O_RDONLY) for p in self.files]
        self.repairs = []
        base_chunks = []
        for fi, (fd, (path, mult)) in enumerate(zip(self.fds, weighted_files)):
            skip = (excluded or {}).get(path, [])
            self.repairs.append(chunk_repairs(path, skip, chunk_rows, rec_size=rec_size))
            n_rows = os.fstat(fd).st_size // self.rec_size - len(skip)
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
            for offset, replacement in self.repairs[fi].get(off // cb, ()):
                start = j * cb + offset
                mv[start:start + self.rec_size] = replacement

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


def cycle_boundaries(total_steps: int, cycles: int, hold_frac: float):
    """Per-cycle (start, length, decay_start_local, decay_len, hold) for cyclic WSD.

    Each cycle: constant LR, then linear decay over its final 25% (legacy formula
    ``max(lr_min, 1 - frac)``), then — except after the last cycle — a low-LR hold
    at ``lr_min``. ``cycles=1`` reproduces legacy WSD exactly (decay over the
    final 25% of the run, no hold)."""
    cycles = max(1, cycles)
    base = total_steps // cycles
    out = []
    for c in range(cycles):
        start = c * base
        length = base if c < cycles - 1 else total_steps - start
        hold = int(hold_frac * length) if c < cycles - 1 else 0
        hold = min(hold, length // 4)
        eff = length - hold
        decay_start = int(0.75 * eff)
        out.append((start, length, decay_start, max(1, eff - decay_start), hold))
    return out


def cycle_layout(step: int, total_steps: int, cycles: int, hold_frac: float,
                 ramp_steps: int, lr_min: float):
    """Cyclic-WSD state at ``step``: (lr_factor, cycle_idx, in_decay, decay_frac).

    Cycles after the first ramp linearly from ``lr_min`` back to 1.0 over
    ``ramp_steps`` (capped at a quarter of the constant phase so tiny smoke
    runs still exercise the ramp). ``in_decay`` spans decay + hold."""
    bounds = cycle_boundaries(total_steps, cycles, hold_frac)
    c = 0
    for i, (start, length, _, _, _) in enumerate(bounds):
        if step >= start:
            c = i
    start, length, decay_start, decay_len, hold = bounds[c]
    local = step - start
    if local >= decay_start + decay_len:  # hold at lr_min
        return lr_min, c, True, 1.0
    if local >= decay_start:
        frac = (local - decay_start) / decay_len
        return max(lr_min, 1.0 - frac), c, True, min(1.0, frac)
    if c > 0:
        ramp = min(ramp_steps, max(1, decay_start // 4))
        if local < ramp:
            return lr_min + (1.0 - lr_min) * (local / ramp), c, False, 0.0
    return 1.0, c, False, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--holdout-index", help="Validated row exclusions from prep_v2_holdout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=10_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--mlp-mult", type=parse_mlp_mult, default=2.0)
    ap.add_argument("--mlp-hid", type=int, default=0)
    ap.add_argument("--policy-dim", type=int, default=32)
    ap.add_argument("--q-dim", type=int, default=32)
    ap.add_argument("--rel-gab", action="store_true")
    ap.add_argument("--geo-pack", default="none", choices=tuple(GEO_PACKS))
    ap.add_argument("--geo-mode", default="decoupled", choices=("decoupled", "coupled", "static"))
    ap.add_argument("--attn-skip", default="", help="Comma-separated block indices or 'last' (T2)")
    ap.add_argument("--input-masks", default="none", choices=tuple(INPUT_MASK_INDICES))
    ap.add_argument("--no-square", action="store_true", help="Disable absolute square embedding (I4)")
    ap.add_argument("--king-rel", action="store_true", help="Enable king-relative (dr,df) embeddings (I4)")
    ap.add_argument("--pawn-struct", action="store_true", help="Enable in-forward passed/isolated pawn embeddings (I5)")
    ap.add_argument("--attack-counts", action="store_true", help="Enable in-forward own/opp geometric attack-count embeddings")
    ap.add_argument("--think-concat", action="store_true", help="Concat think tokens for value heads (T1)")
    ap.add_argument("--loop-block", type=int, default=-1, help="Execute this block index twice (S4)")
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
    ap.add_argument("--no-aux-sq", action="store_true", help="Disable only square-mask BCE, keeping flag and reply losses")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--puzzles", default=None)
    ap.add_argument("--puzzle-limit", type=int, default=2000)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lr-min", type=float, default=0.05)
    ap.add_argument("--lr-cycles", type=int, default=1, help="Cyclic WSD cycles: constant->decay repeated, reheating to max LR between cycles (1=legacy single WSD)")
    ap.add_argument("--lr-cycle-hold-frac", type=float, default=0.05, help="Fraction of each non-final cycle held at lr-min after its decay")
    ap.add_argument("--lr-cycle-ramp-steps", type=int, default=500, help="Steps to ramp lr-min -> max at the start of each cycle after the first")
    ap.add_argument("--tail-positions", type=int, default=0)
    ap.add_argument("--tail-lr-start", type=float, default=0.05)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thermal-guard", action="store_true", help="pause/resume on VRAM junction temp (NVAPI)")
    ap.add_argument("--thermal-pause-mem", type=float, default=103.0, help="pause when VRAM junction >= this C (GDDR limit ~105C on this laptop)")
    ap.add_argument("--thermal-resume-mem", type=float, default=98.0, help="resume when VRAM junction < this C")
    ap.add_argument("--thermal-check-every", type=int, default=20, help="check junction temp every N steps")
    ap.add_argument("--distill", action="store_true", help="Train on 640-byte DISTILL_REC_V1 shards")
    ap.add_argument("--distill-val", default=None, help="Validation REC_DT_V2 val.bin path when using --distill")
    ap.add_argument("--distill-target", default="forward", choices=("forward", "visit_prop", "search_q"))
    ap.add_argument("--distill-trunc", default="residual", choices=("renorm", "residual"))
    ap.add_argument("--distill-q-temp", type=float, default=0.05)
    ap.add_argument("--distill-prior-mix", type=float, default=0.15, help="Blend of full-legal teacher_prob in visit_prop/search_q")
    ap.add_argument("--distill-fallback-forward", action="store_true", help="Per-row fallback to forward renorm when search flag is absent")
    ap.add_argument("--distill-sf-hl-mix", type=float, default=0.50, help="Blend of hard SF HL-Gauss target into v_sf_bins when sf_v_cp is present")
    ap.add_argument("--distill-err-teacher", action="store_true", help="Train err_head against teacher_wp_sf instead of sf_v_cp")
    ap.add_argument("--w-hard-pol", type=float, default=0.0)
    ap.add_argument("--w-hard-v", type=float, default=0.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    rec_size = DISTILL_REC_DT.itemsize if args.distill else REC_DT_V2.itemsize
    data_specs = [d.strip() for d in args.data.split(",") if d.strip()]
    weighted_files: list[tuple[str, int]] = []
    first_dir = None
    for spec in data_specs:
        if "*" in spec:
            dd, mult_s = spec.rsplit("*", 1)
            mult = int(mult_s)
        else:
            dd, mult = spec, 1
        if os.path.isfile(dd):
            files = [dd]
            if first_dir is None:
                first_dir = os.path.dirname(dd)
        else:
            if first_dir is None:
                first_dir = dd
            files = sorted(glob.glob(os.path.join(dd, "train_*.bin")))
        if not files or mult <= 0:
            raise ValueError(f"empty or invalid data source: {spec}")
        for p in files:
            weighted_files.append((p, mult))
    train_files = [p for p, _ in weighted_files]
    val_path = args.distill_val if args.distill_val else os.path.join(first_dir, "val.bin")
    assert weighted_files and os.path.exists(val_path), f"missing train/val in {args.data} / {val_path}"

    excluded, index_sha = {}, None
    if args.holdout_index:
        excluded, index_sha = load_holdout_index(args.holdout_index, train_files, args.puzzles)
        print(f"holdout: excluded={sum(map(len, excluded.values())):,} sha256={index_sha}")
    counts = {p: os.path.getsize(p) // rec_size - len(excluded.get(p, [])) for p in train_files}
    total_rows = sum(counts.values())
    eff_rows = sum(counts[p] * mult for p, mult in weighted_files)
    if eff_rows < args.batch:
        raise ValueError("fewer retained training rows than one batch")
    total_steps = max(1, args.positions // args.batch)
    warmup = min(500, max(1, total_steps // 10))
    decay_start = int(0.75 * total_steps)
    if args.lr_cycles < 1:
        raise ValueError("--lr-cycles must be >= 1")
    cycle_bounds = cycle_boundaries(total_steps, args.lr_cycles, args.lr_cycle_hold_frac)
    snapshot_steps = {start + length: c for c, (start, length, _, _, _) in enumerate(cycle_bounds[:-1])}
    print(
        f"train: dev={dev} files={len(train_files)} rows={total_rows:,} eff_rows={eff_rows:,} "
        f"steps={total_steps:,} batch={args.batch} warmup={warmup} decay={decay_start} "
        f"lr_cycles={args.lr_cycles} cycle_bounds={cycle_bounds if args.lr_cycles > 1 else 'single'}"
    )

    cfg = PawnV3Config(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        mlp_mult=args.mlp_mult,
        mlp_hid=args.mlp_hid,
        policy_dim=args.policy_dim,
        q_dim=args.q_dim,
        use_aux=True,
        use_v3_heads=True,
        split_vh=args.split_vh,
        q_anchor_grad_scale=args.q_anchor_grad_scale,
        rel_gab=args.rel_gab,
        geo_pack=args.geo_pack,
        geo_mode=args.geo_mode,
        attn_skip_layers=parse_attn_skip(args.attn_skip, args.layers),
        input_masks=args.input_masks,
        use_square=not args.no_square,
        use_king_rel=args.king_rel,
        use_pawn_struct=args.pawn_struct,
        use_attack_counts=args.attack_counts,
        think_concat=args.think_concat,
        loop_block=args.loop_block,
    )
    model = PawnV3Transformer(cfg, use_triton_attn=not args.no_triton).to(dev)
    stage0, stage1 = export_counts(model)
    print(f"model: params={count_params(model):,} stage0={stage0:,} stage1={stage1:,}")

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
        aux_sq_loss=not args.no_aux_sq,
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
    ema_cycle = -1
    start_step = 0
    best_val = float("inf")
    loader_state = {"pass": 0, "cursor": 0, "batch": 0, "ring": 0}
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev, weights_only=True)
        if ckpt.get("holdout_sha256") != index_sha:
            raise ValueError("resume checkpoint uses a different holdout index")
        model.load_state_dict(ckpt["sd"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", best_val))
        loader_state = ckpt.get("loader", loader_state)
        ema_sd = {k: v.to(dev) for k, v in ckpt["ema_sd"].items()} if "ema_sd" in ckpt else None
        ema_cycle = int(ckpt.get("ema_cycle", -1))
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
        f, _, _, _ = cycle_layout(s, total_steps, args.lr_cycles,
                                  args.lr_cycle_hold_frac, args.lr_cycle_ramp_steps, args.lr_min)
        return f

    def aux_weight(s: int) -> float:
        if is_tail:
            return 0.01
        _, _, in_decay, frac = cycle_layout(s, total_steps, args.lr_cycles,
                                            args.lr_cycle_hold_frac, args.lr_cycle_ramp_steps, args.lr_min)
        if not in_decay:
            return 0.08
        return 0.08 - 0.07 * frac

    def set_lrs(s: int):
        f = lr_factor(s)
        for pg in opt_muon.param_groups:
            pg["lr"] = args.muon_lr * f
        for pg in opt_adam.param_groups:
            pg["lr"] = args.adam_lr * f

    distill_cfg = DistillLossConfig(
        target_mode=args.distill_target,
        trunc_mode=args.distill_trunc,
        search_q_temp=args.distill_q_temp,
        search_prior_mix=args.distill_prior_mix,
        fallback_forward=args.distill_fallback_forward,
        sf_hl_mix=args.distill_sf_hl_mix,
        err_use_sf=not args.distill_err_teacher,
        w_v_scalar=args.w_v_scalar,
        w_hard_pol=args.w_hard_pol,
        w_hard_v=args.w_hard_v,
        mirror_aug=not args.no_mirror,
        aux_sq_loss=not args.no_aux_sq,
    ) if args.distill else None

    def forward_and_loss(raw_batch, aw_t, calc_acc: bool):
        if distill_cfg is not None:
            return compute_losses_distill(model, raw_batch, distill_cfg, tables, aw_t, want_aux=True, compute_acc=calc_acc)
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
        tot_pol = tot_vsf = tot_vwdl = tot_q = tot_hinge = tot_acc = tot_err = 0.0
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
            tot_err += float(m["err"])
            n_b += 1
        eval_model.train()
        return {
            "val_pol": tot_pol / n_b,
            "val_vsf": tot_vsf / n_b,
            "val_vwdl": tot_vwdl / n_b,
            "val_q": tot_q / n_b,
            "val_hinge": tot_hinge / n_b,
            "val_acc": tot_acc / n_b,
            "val_err": tot_err / n_b,
        }

    use_ring = (dev == "cuda") and sum(counts[p] // 128 * mult for p, mult in weighted_files) >= 1024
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
            excluded=excluded,
            rec_size=rec_size,
        )
    else:
        fallback_iter = iter_raw_batches([p for p, mult in weighted_files for _ in range(mult)],
                                         args.batch, args.seed, dev, excluded, rec_size=rec_size)

    distill_meta = {}
    if args.distill:
        for p in train_files:
            mp = f"{p}.meta.json"
            if os.path.exists(mp):
                with open(mp) as mf:
                    distill_meta[p] = json.load(mf)
    provenance = {"holdout_sha256": index_sha, "train_args": vars(args), "distill_meta": distill_meta}

    def save_ckpt(path: str, step: int, extra_stats: dict | None = None):
        payload_extra = {
            **provenance,
            "step": step,
            "ema_cycle": ema_cycle,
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
        # Atomic write: a crash mid-save must not corrupt the only resume copy.
        tmp_path = f"{path}.tmp{os.getpid()}"
        save_v3_checkpoint(model, tmp_path, payload_extra)
        os.replace(tmp_path, path)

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
            res.update({f"ema_{k}": v for k, v in ema_res.items()})
            ema_str = f" | ema_pol={ema_res['val_pol']:.4f} ema_acc={ema_res['val_acc']*100:.2f}%"
            ema_str += (f" ema_vsf={ema_res['val_vsf']:.4f} ema_vwdl={ema_res['val_vwdl']:.4f}"
                        f" ema_q={ema_res['val_q']:.4f} ema_err={ema_res['val_err']:.4f}")
            if args.puzzles and os.path.exists(args.puzzles):
                ema_model.cfg.use_v3_heads = False
                epuz = puzzle_accuracy(ema_model, device=dev, path=args.puzzles, limit=None, batch=512)
                res["ema_puzzles_acc"] = epuz["acc"]
                ema_str += f" ema_puz={epuz['acc']*100:.2f}%"
                ema_model.cfg.use_v3_heads = True  # restore before save (cfg is persisted)
            save_v3_checkpoint(ema_model, os.path.join(args.out, "ema_final.pt"), {**provenance, "step": step, **res})

        print(
            f"[eval step={step}] val_pol={res['val_pol']:.4f} val_acc={res['val_acc']*100:.2f}% "
            f"val_vsf={res['val_vsf']:.4f} val_vwdl={res['val_vwdl']:.4f} "
            f"val_q={res['val_q']:.4f} val_err={res['val_err']:.4f} hinge={res['val_hinge']:.4f}{puz_str}{ema_str}"
        )
        with open(os.path.join(args.out, "metrics.jsonl"), "a") as mf:
            mf.write(json.dumps({"step": step, **res}) + "\n")
        if res["val_pol"] < best_val:
            best_val = res["val_pol"]
            save_ckpt(os.path.join(args.out, "best.pt"), step, res)
        if np.isfinite(res["val_pol"]):
            save_ckpt(os.path.join(args.out, "last.pt"), step, res)
        else:  # never overwrite the last good resume point with poisoned weights
            print(f"[warn step={step}] non-finite val_pol={res['val_pol']}; skipping last.pt save")

    model.train()
    thermal = ThermalGuard(args.thermal_pause_mem, args.thermal_resume_mem,
                           args.thermal_check_every) if args.thermal_guard else None
    t_start = time.time()
    t_log = t_start
    run_sum = np.zeros(8, dtype=np.float64)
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
            if not np.isfinite(float(m["total"])):  # fail fast; last.pt still holds last good eval
                raise RuntimeError(f"non-finite loss at step {step + 1}: {float(m['total'])}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()

            # EMA over each cycle's decay phase (final 25% for legacy single-cycle WSD).
            # Resets at every cycle's decay start; the pre-reheat EMA is snapshotted
            # to ema_cycle{c}.pt at the cycle boundary so reheating cannot pollute it.
            if is_tail:
                ema_cyc, in_ema_window = 0, step >= decay_start
            else:
                _, ema_cyc, in_ema_window, _ = cycle_layout(
                    step, total_steps, args.lr_cycles,
                    args.lr_cycle_hold_frac, args.lr_cycle_ramp_steps, args.lr_min)
            if in_ema_window:
                with torch.no_grad():
                    if ema_sd is None or ema_cycle != ema_cyc:
                        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        ema_cycle = ema_cyc
                    else:
                        d = args.ema_decay
                        for k, v in model.state_dict().items():
                            ema_sd[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

            if not is_tail and (step + 1) in snapshot_steps and ema_sd is not None:
                cyc_done = snapshot_steps[step + 1]
                snap_model = PawnV3Transformer(copy.copy(cfg), use_triton_attn=not args.no_triton).to(dev)
                snap_model.load_state_dict(ema_sd)
                snap_path = os.path.join(args.out, f"ema_cycle{cyc_done}.pt")
                save_v3_checkpoint(snap_model, snap_path, {**provenance, "step": step + 1, "cycle": cyc_done})
                print(f"[cycle {cyc_done}] EMA snapshot saved to {snap_path} at step {step + 1}", flush=True)
                del snap_model

            if thermal is not None:
                thermal.check(step)

            run_sum += np.array([
                float(m["total"]), float(m["pol"]), float(m["v_sf"]),
                float(m["v_wdl"]), float(m["q"]), float(m["hinge"]),
                float(m["rep"]), float(m["err"]),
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
                thermal_str = (
                    f" junc={thermal.last_mem}C edge={thermal.last_edge}C pwr={thermal.last_power}W"
                    if thermal is not None else ""
                )
                print(
                    f"step={step + 1}/{total_steps} pass={pass_idx} lr={lr_factor(step):.3f} "
                    f"tot={av[0]:.4f} pol={av[1]:.4f} vsf={av[2]:.4f} wdl={av[3]:.4f} "
                    f"q={av[4]:.4f} hng={av[5]:.4f} rep={av[6]:.4f} err={av[7]:.4f} acc={last_acc*100:.1f}%{thermal_str} "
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
        if thermal is not None:
            print(f"[thermal] pauses={thermal.pause_events} total_pause_s={thermal.pause_seconds:.0f}")
    finally:
        if ring_loader is not None:
            ring_loader.close()


if __name__ == "__main__":
    main()
