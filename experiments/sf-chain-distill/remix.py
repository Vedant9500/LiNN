#!/usr/bin/env python3
"""Unified phase+skill+depth remix (offline, run once in background).

Problem: sub5m stratifies by DEPTH only (mean pieces 25.1, 50% >=28);
school is endgame-only (mean 13.2, 44% <=10); scale10k has 0% <=8-piece.
Training remixes at train time (load_all + fen_split in train_depth.py:
RAM spike, OOM risk, not reusable). This script remixes OFFLINE into
{prefix}.train.jsonl / {prefix}.val.jsonl + .manifest.json so training
just does `--chains TRAIN --val-file VAL` and starts (no remix at train).

Classes (priority, per-class dedup like filter_finetune.py):
  mate    - any moves[].mate_stm is not None (finishing; was 2% scale, 14% lich)
  evade   - stm king in check (king safety; ~5% wild)
  hang    - own piece hanging undefended (threat plane-16; exchange pricing)
  end     - pieces <=10, non-mate (endgames; 0% in scale, thin in lich)
  opening - pieces >=28, non-mate (real-game theory; replaces random-walk soup)
  mid     - everything else (middlegame mass)
Key = (fen,depth) per class (same FEN at other depths kept: different FiLM row).
Val split = md5(seed:fen) < val_frac (seed 7 = same as sub5m, comparable;
hash on FEN only so same position never straddles train/val across classes).

Depth balance within each class (d20-heavy raw: 58/18/8/4/11):
  fractions d20/d30/d40/d50/d60 = 0.20/0.20/0.20/0.15/0.25 (favor deep teacher;
  deepest head generalizes best: d10 val best in v2, d60 val best in lichfix).

Fast path: mate/pieces need no chess; check skipped once evade caps full;
threat (expensive, 64x is_attacked) skipped once hang caps full. Breaks early
when all train caps full (like build_school.py).

KQK: rare in wild (<0.1%); appended from --kqk-file (probes-kqk.jsonl,
gen_probes.py synthetic SF-d30 mates) if given.

Usage (background, games drive has 115G free):
  nohup python3 remix.py /mnt/games/lichess_data/lichS0.jsonl,/mnt/games/lichess_data/lichS1.jsonl,/mnt/windows_d/lichess_data/lichS5.jsonl /mnt/games/lichess_data/remix1 > out/remix1.log 2>&1 &
  # then train (no remix at train time):
  python3 train_depth.py --chains /mnt/games/lichess_data/remix1.train.jsonl --val-file /mnt/games/lichess_data/remix1.val.jsonl --depths lich --mode aware-mixed --epochs-per-stage 6 --batch 256 --mirror --ent-coef 0.003 --head cond --tier micro --neg-mode bottom --neg-n 2 --threat --mate-value urgency --value-loss huber --mat-w 0.1 --encode-workers 8 --schedule cosine --amp --seq-chunks 8 --ckpt out/remix1 --out out/remix1.pt
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_depth import bucket_depth
from depth_nano import LICH_DEPTHS

BUCKETS = list(LICH_DEPTHS)
DEPTH_FRAC = {20: 0.20, 30: 0.20, 40: 0.20, 50: 0.15, 60: 0.25}
# train caps (total ~1.93M; +mirror in train_depth.py -> ~3.9M, micfix scale)
CLASS_CAPS = {
    "mate": 250000,
    "evade": 80000,
    "hang": 120000,
    "end": 280000,
    "opening": 400000,
    "mid": 800000,
}
PRIORITY = ("mate", "evade", "hang", "end", "opening", "mid")


def fen_to_val(fen, val_frac, seed):
    h = hashlib.md5(f"{seed}:{fen}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < val_frac


def bucket_of(depth):
    if depth >= BUCKETS[-1]:
        return BUCKETS[-1]
    return min(BUCKETS, key=lambda b: abs(b - depth))


def classify(r, board_mod, threat_mod, need_check, need_threat):
    """-> class name. Cheap tests first; chess only if caps still need it."""
    ms = r.get("moves") or []
    if any(m.get("mate_stm") is not None for m in ms):
        return "mate"
    fen = r["fen"]
    pieces = sum(1 for ch in fen.split()[0] if ch.isalpha())
    if need_check:
        try:
            b = board_mod.Board(fen + " 0 1" if len(fen.split()) == 4 else fen)
            if b.is_check():
                return "evade"
        except Exception:
            pass
    if need_threat:
        try:
            if threat_mod.threat_planes_stm(fen)[4].sum() > 0:
                return "hang"
        except Exception:
            pass
    if pieces <= 10:
        return "end"
    if pieces >= 28:
        return "opening"
    return "mid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", help="comma-separated raw chains jsonl (lichS*.jsonl)")
    ap.add_argument("out_prefix", help="e.g. /mnt/games/lichess_data/remix1")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--caps", default="",
                    help="override e.g. mate=10k,mid=50k (rest defaults)")
    ap.add_argument("--max-scan", type=int, default=0,
                    help="max input rows to scan (0=until caps full or EOF)")
    ap.add_argument("--kqk-file", default="out/probes-kqk.jsonl",
                    help="appended as extra endgame rows (''=skip)")
    ap.add_argument("--progress", type=int, default=500000)
    ap.add_argument("--stall-break", type=int, default=2000000,
                    help="stop early if this many consecutive scanned rows add zero "
                    "train rows (position space saturated: later shards re-analyze "
                    "the same FENs, dedup rejects all). 0=disable.")
    a = ap.parse_args()

    caps = dict(CLASS_CAPS)
    if a.caps:
        for tok in a.caps.split(","):
            k, v = tok.split("=")
            v = int(v.rstrip("kK")) * 1000 if v.lower().endswith("k") else int(v)
            caps[k.strip()] = v
    # per (class, bucket) train caps from depth fractions
    cell_cap = {(c, b): int(caps[c] * DEPTH_FRAC[b]) for c in caps for b in BUCKETS}
    val_cell_cap = {(c, b): max(500, cell_cap[(c, b)] // 10) for c in caps for b in BUCKETS}

    import chess
    import threat as threat_mod

    pools = {(c, b): [] for c in caps for b in BUCKETS}
    vpools = {(c, b): [] for c in caps for b in BUCKETS}
    seen = collections.Counter()       # per-class input count (reservoir denom)
    dedup = {c: set() for c in caps}   # per-class (fen,depth)
    val_seen = collections.Counter()
    train_done = {c: False for c in caps}

    def train_full():
        return all(
            all(len(pools[(c, b)]) >= cell_cap[(c, b)] for b in BUCKETS)
            for c in caps)

    rng = random.Random(a.seed)
    files = a.inputs.split(",")
    t0 = time.time()
    scanned = kept = 0
    stall_kept = 0
    stall_rows = 0
    for path in files:
        stalled = False
        with open(path.strip()) as f:
            for line in f:
                scanned += 1
                if a.max_scan and scanned > a.max_scan:
                    break
                if scanned % a.progress == 0:
                    el = time.time() - t0
                    cur = {c: sum(len(pools[(c, b)]) for b in BUCKETS) for c in caps}
                    print(f"scan={scanned} kept={kept} {cur} el={el:.0f}s",
                          flush=True)
                    if train_full():
                        print("all train caps full -> stop scan", flush=True)
                        break
                    if a.stall_break > 0:
                        if kept == stall_kept:
                            stall_rows += a.progress
                            if stall_rows >= a.stall_break:
                                print(f"stall: +0 train rows over {stall_rows} "
                                      f"scanned (position space saturated, dedup "
                                      f"rejects all) -> stop scan, keep partial",
                                      flush=True)
                                stalled = True
                                break
                        else:
                            stall_kept, stall_rows = kept, 0
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                bkt = bucket_of(r.get("depth", 20))
                need_check = not all(
                    len(pools[("evade", b)]) >= cell_cap[("evade", b)]
                    and len(vpools[("evade", b)]) >= val_cell_cap[("evade", b)]
                    for b in BUCKETS)
                need_threat = not all(
                    len(pools[("hang", b)]) >= cell_cap[("hang", b)]
                    and len(vpools[("hang", b)]) >= val_cell_cap[("hang", b)]
                    for b in BUCKETS)
                try:
                    cls = classify(r, chess, threat_mod, need_check, need_threat)
                except Exception:
                    continue
                key = (r["fen"], r.get("depth"))
                if key in dedup[cls]:
                    continue
                dedup[cls].add(key)
                is_val = fen_to_val(r["fen"], a.val_frac, a.seed)
                if is_val:
                    val_seen[cls] += 1
                    pool, cap = vpools[(cls, bkt)], val_cell_cap[(cls, bkt)]
                    denom = val_seen[cls] // 10 + 1
                else:
                    seen[cls] += 1
                    pool, cap = pools[(cls, bkt)], cell_cap[(cls, bkt)]
                    denom = seen[cls]
                if len(pool) < cap:
                    pool.append(line)
                    kept += 1
                elif rng.random() < cap / max(1, denom):
                    pool[rng.randrange(cap)] = line
        if train_full() or stalled or (a.max_scan and scanned >= a.max_scan):
            break

    # KQK append (tiny, always kept; same hash split)
    nkqk = 0
    if a.kqk_file:
        try:
            with open(a.kqk_file) as f:
                for line in f:
                    r = json.loads(line)
                    bkt = bucket_of(r.get("depth", 30))
                    (vpools if fen_to_val(r["fen"], a.val_frac, a.seed)
                     else pools)[("end", bkt)].append(line)
                    nkqk += 1
            print(f"kqk: appended {nkqk} rows from {a.kqk_file} into end pools",
                  flush=True)
        except FileNotFoundError:
            print(f"kqk: {a.kqk_file} missing -> skipped", flush=True)

    # crash-safe write: .tmp then rename
    tr_p, va_p, mf_p = a.out_prefix + ".train.jsonl", a.out_prefix + ".val.jsonl", \
        a.out_prefix + ".manifest.json"
    ntr = nva = 0
    with open(tr_p + ".tmp", "w") as ft, open(va_p + ".tmp", "w") as fv:
        for c in PRIORITY:
            for b in BUCKETS:
                for line in pools[(c, b)]:
                    ft.write(line)
                    ntr += 1
                for line in vpools[(c, b)]:
                    fv.write(line)
                    nva += 1
    os.rename(tr_p + ".tmp", tr_p)
    os.rename(va_p + ".tmp", va_p)
    manifest = {
        "inputs": files, "seed": a.seed, "val_frac": a.val_frac,
        "caps": caps, "depth_frac": DEPTH_FRAC,
        "scanned": scanned, "train": ntr, "val": nva,
        "train_per_class": {c: sum(len(pools[(c, b)]) for b in BUCKETS)
                            for c in caps},
        "val_per_class": {c: sum(len(vpools[(c, b)]) for b in BUCKETS)
                          for c in caps},
        "train_per_cell": {f"{c}/d{b}": len(pools[(c, b)])
                           for c in caps for b in BUCKETS},
        "kqk_appended": nkqk,
        "train_cmd": (
            f"python3 train_depth.py --chains {tr_p} --val-file {va_p} "
            "--depths lich --mode aware-mixed --epochs-per-stage 6 --batch 256 "
            "--mirror --ent-coef 0.003 --head cond --tier micro --neg-mode bottom "
            "--neg-n 2 --threat --mate-value urgency --value-loss huber --mat-w 0.1 "
            "--value-w 0.5 --wdl-w 0.5 "
            "--encode-workers 8 --schedule cosine --amp --seq-chunks 8 "
            "--ckpt out/remix1 --out out/remix1.pt"),
    }
    with open(mf_p, "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"DONE scan={scanned} train={ntr} val={nva} "
          f"per_class={manifest['train_per_class']} -> {tr_p} {va_p}", flush=True)
    print(manifest["train_cmd"], flush=True)


if __name__ == "__main__":
    main()
