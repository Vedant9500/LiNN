#!/usr/bin/env python3
"""Sample + audit the Lichess SF-evals dataset (isolated probe).

Two sources, same underlying data:
1. HF denormalized parquet: Lichess/chess-position-evaluations (958M rows,
   one row per PV: fen|line|depth|knodes|cp|mate). Range-download ONE shard
   via HTTP (no full clone).
2. database.lichess.org raw nested JSONL (one doc per FEN, evals[] with
   pvs[] — keeps sibling-PV grouping + multi-eval/depth history). Needs the
   full .zst; we fetch only the first N MB via Range and parse complete lines.

Audit questions for our pipeline:
- Q1: sibling-PV structure — how many PVs share (fen, eval)? (dictates whether
  we can rebuild top-3 soft targets like our chains.jsonl rows)
- Q2: depth/knodes distribution (are these d20+ monsters or mixed?)
- Q3: FEN form — buyck policy rows need full FEN (halfmove/fullmove); lichess
  FENs are short (pieces/wtm/castling/ep only). Is suffixing "0 1" sound?
  (Yes for encoding: planes 101/102/103 zero-ish; history slots already zero.)
- Q4: line legality — walk each PV on python-chess, count illegal breaks.
- Q5: overlap with our 30k random FENs (exact-match rate -> dedup need).
"""
import collections
import io
import json
import os
import statistics
import sys
import urllib.request
import chess

API = "https://huggingface.co/api/datasets/Lichess/chess-position-evaluations"
PARQUET = "https://huggingface.co/datasets/Lichess/chess-position-evaluations/resolve/main/data/data_0000.parquet"
RAW = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "lichess_audit")

N_PARQ = 20000   # parquet rows to scan
RAW_MB = 48      # raw zst prefix MB to fetch


def audit_parquet_rows(rows):
    n = len(rows)
    sibs = collections.Counter()   # (#PVs sharing fen,depth,knodes) -> #groups
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["fen"], r["depth"], r["knodes"])].append(r)
    for g, rs in groups.items():
        sibs[len(rs)] += 1
    depths = [r["depth"] for r in rows]
    kn = [r["knodes"] for r in rows]
    mate = sum(1 for r in rows if r["mate"] is not None)
    illegal = bad_first = short = 0
    checked = 0
    for (fen, _, _), rs in list(groups.items())[:3000]:
        for r in rs:
            uci = r["line"].split()
            if not uci:
                short += 1
                continue
            try:
                b = chess.Board(fen + " 0 1")
            except Exception:
                bad_first += 1
                continue
            try:
                for u in uci:
                    b.push_uci(u)
                checked += 1
            except Exception:
                illegal += 1
    return {
        "rows": n, "groups": len(groups),
        "sib_hist": dict(sorted(sibs.items())[:12]),
        "depth_min": min(depths), "depth_med": statistics.median(depths),
        "depth_max": max(depths),
        "kn_med": int(statistics.median(kn)), "kn_max": int(max(kn)),
        "mate_frac": mate / max(1, n),
        "legal_checked": checked, "illegal_pv": illegal,
        "bad_fen": bad_first, "empty_line": short,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== parquet shard-0 scan via HF range ==", flush=True)
    import pyarrow.parquet as pq
    from datasets import load_dataset
    # Reliable path: HF streaming reads only the needed row-group byte ranges.
    ds = load_dataset("Lichess/chess-position-evaluations", split="train",
                      streaming=True)
    rows = []
    for r in ds:
        rows.append({"fen": r["fen"], "line": r["line"], "depth": r["depth"],
                     "knodes": r["knodes"], "cp": r["cp"], "mate": r["mate"]})
        if len(rows) >= N_PARQ:
            break
    print(f"streamed {len(rows)} rows", flush=True)
    a = audit_parquet_rows(rows)
    print(json.dumps(a, indent=1), flush=True)
    with open(os.path.join(OUT, "parquet_audit.json"), "w") as f:
        json.dump(a, f, indent=1)
    with open(os.path.join(OUT, "parquet_sample.jsonl"), "w") as f:
        for r in rows[:2000]:
            f.write(json.dumps(r) + "\n")
    print("== raw nested JSONL prefix ==", flush=True)
    try:
        import zstandard
    except ImportError:
        print("no zstandard module, skipping raw probe")
        return
    req = urllib.request.Request(RAW, headers={"Range": f"bytes=0-{RAW_MB*1024*1024}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        zblob = r.read()
    print(f"fetched {len(zblob)/1e6:.1f} MB zst prefix", flush=True)
    dctx = zstandard.ZstdDecompressor()
    stream = dctx.stream_reader(io.BytesIO(zblob))
    text = stream.read(200_000_000).decode("utf-8", "replace")
    lines = text.split("\n")
    docs, n_pv_hist = 0, collections.Counter()
    evals_hist = collections.Counter()
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            doc = json.loads(ln)
        except Exception:
            continue  # cut off mid-stream
        docs += 1
        evs = doc.get("evals", [])
        evals_hist[len(evs)] += 1
        for e in evs:
            n_pv_hist[len(e.get("pvs", []))] += 1
        if docs >= 3000:
            break
    raw = {"docs": docs, "n_evals_hist": dict(sorted(evals_hist.items())[:10]),
           "n_pvs_hist": dict(sorted(n_pv_hist.items())[:10])}
    print(json.dumps(raw, indent=1), flush=True)
    with open(os.path.join(OUT, "raw_audit.json"), "w") as f:
        json.dump(raw, f, indent=1)


if __name__ == "__main__":
    main()
