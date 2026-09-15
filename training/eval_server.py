#!/usr/bin/env python3
"""Batched GPU eval server for Rust PUCT workers (Phase 2d-1, train path).

Protocol (TCP, little-endian, per request on a connection):
  client -> u32 N, then N x 6656 f32 (104 planes x 64, plane 101 pre-scaled)
  server -> N x 137 f32 (from64, to64, promo5, wdl3, cp)
Batching happens ACROSS connections: per-conn threads enqueue positions;
the batcher runs one torch forward per (max_batch or max_wait_ms) window
and routes outputs back. Sequential single-search callers still win: the
GPU stays fed by concurrent game workers, not by intra-search waves.

Usage: python3 eval_server.py PT --port 9876 [--arch micro --batch 128 --wait-ms 1.0 --log-every 50000]

R1 accounting: every net forward counts against the generation budget.
The batcher keeps a global forwards counter and logs it regularly;
deep-rescore forwards run through the same server (same counter), so the
rescore quota deducts automatically. Per-game/per-worker splits come from
the Rust JSONL sidecar (sims_used per move); this counter is the server-side
cross-check (detects hidden extra net calls gaming the counter).
"""
import socket
import struct
import sys
import threading
import queue
import time

import numpy as np
import torch

# Full fp32: TF32 matmuls trade accuracy for speed we don't need at these
# batch sizes, and pollute torch<->Rust parity (4e-2 vs 1e-5 on conv heads).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

sys.path.insert(0, "/mnt/data/LiNN/training")

PLANES = 104 * 64
OUTS = 64 + 64 + 5 + 3 + 1


def recvn(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return bytes(buf)


def handle(conn, inbox, args):
    try:
        while True:
            (n,) = struct.unpack("<I", recvn(conn, 4))
            raw = recvn(conn, n * PLANES * 4)
            # Zero-copy: np.frombuffer shares the bytes (read-only is
            # fine — the H2D copy below is the only copy). The old
            # torch.frombuffer(bytearray(raw)) copied 26 KB per request.
            xs = torch.from_numpy(
                np.frombuffer(raw, dtype=np.float32)).reshape(n, 104, 8, 8)
            rep = queue.Queue(maxsize=1)
            inbox.put((xs, rep, conn))
            out = rep.get()
            conn.sendall(out.numpy().tobytes())
    except (ConnectionError, BrokenPipeError):
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def batcher(model, inbox, max_batch, wait_ms, log_every):
    import time
    model.eval()
    forwards = 0
    batches = 0
    batch_pos = 0
    t0 = time.time()
    while True:
        xs0, rep0, conn0 = inbox.get()
        batch = [(xs0, rep0, conn0)]
        total = xs0.shape[0]
        deadline = time.time() + wait_ms / 1000.0
        while total < max_batch:
            try:
                item = inbox.get(timeout=max(0.0, deadline - time.time()))
                batch.append(item)
                total += item[0].shape[0]
            except queue.Empty:
                break
        with torch.no_grad():
            x = torch.cat([b[0] for b in batch], dim=0).to(
                "cuda", non_blocking=True)
            outs = model(x)
            if len(outs) == 6:
                F_, T_, P_, W_, V_, _ = outs
            else:
                F_, T_, P_, W_, V_ = outs
            y = torch.cat([F_, T_, P_, W_, V_.unsqueeze(1)], dim=1).float().cpu()
        off = 0
        for xs, rep, _ in batch:
            rep.put(y[off:off + xs.shape[0]])
            off += xs.shape[0]
        # R1 forwards accounting (deducts rescore too: same counter).
        forwards += total
        batches += 1
        batch_pos += total
        if forwards // log_every != (forwards - total) // log_every:
            dt = time.time() - t0
            print(f"eval_server forwards={forwards} ({forwards/max(dt,1e-3):.0f}/s, batch<={max_batch}, avg_batch={batch_pos/max(1,batches):.1f})",
                  flush=True)


def main():
    pt, port, arch, max_batch, wait_ms, log_every = sys.argv[1], 9876, "micro", 128, 1.0, 50000
    for t in sys.argv[2:]:
        if t.startswith("--port="):
            port = int(t.split("=", 1)[1])
        elif t.startswith("--arch="):
            arch = t.split("=", 1)[1]
        elif t.startswith("--batch="):
            max_batch = int(t.split("=", 1)[1])
        elif t.startswith("--wait-ms="):
            wait_ms = float(t.split("=", 1)[1])
        elif t.startswith("--log-every="):
            log_every = int(t.split("=", 1)[1])
    sd = torch.load(pt, map_location="cuda", weights_only=True)
    if arch == "micro":
        from model_micro import Micro
        model = Micro()
    else:
        from model_nano import Nano
        model = Nano()
    model.load_state_dict(sd)
    model.to("cuda").eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"eval_server {arch} {n} params on :{port} "
          f"(batch<={max_batch}, wait<={wait_ms}ms)", flush=True)
    inbox = queue.Queue()
    threading.Thread(target=batcher, args=(model, inbox, max_batch, wait_ms, log_every),
                     daemon=True).start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(32)
    print("serving ...", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn, inbox, None),
                         daemon=True).start()


if __name__ == "__main__":
    main()
