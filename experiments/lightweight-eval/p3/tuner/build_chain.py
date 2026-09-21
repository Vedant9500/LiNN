#!/usr/bin/env python3
"""P3b chain dataset builder (step 1): stream chain JSONL -> deduped pool.

Reads lich1m.jsonl fully + lichS0.jsonl up to --cap rows. Groups by
normalized FEN (placement/side/castling/ep; clocks dropped), keeps DEEPEST
depth row per FEN. Skips FENs whose deepest rank-1 row has mate_stm != null.
Label = rank-1 stm_cp converted to WHITE-relative (negate when black to
move), clipped to +-1000. gid = md5(structkey) % 100 where structkey =
(side, sorted white pawn sqs, black pawn sqs, non-pawn material counts per
side, castling) — the FEN-hash-bucket split key (by-game split impossible,
no game ids; tune.py's sorted 85/15 bucket split consumes gid directly).

Output TSV: fen6  label_white  depth  gid  (fen6 = 4-field chain FEN).
Deterministic. Prints pool stats + depth histogram.
Usage: build_chain.py <out.tsv> [--s0cap N]
"""
import hashlib
import json
import sys

LICH1M = "/mnt/data/LiNN/experiments/sf-chain-distill/out/lich1m.jsonl"
LICHS0 = "/mnt/windows_d/lichess_data/lichS0.jsonl"


def structkey(fen6):
    parts = fen6.split(" ")
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    wp, bp, wn = [], [], {}
    for r, row in enumerate(placement.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                sq = r * 8 + f
                if ch == "P":
                    wp.append(sq)
                elif ch == "p":
                    bp.append(sq)
                else:
                    wn[ch] = wn.get(ch, 0) + 1
                f += 1
    mat = ",".join(f"{k}{wn.get(k, 0)}" for k in "PNBRQKpnbrqk")
    return f"{stm}|{castling}|{ep}|{','.join(map(str, sorted(wp)))}|{','.join(map(str, sorted(bp)))}|{mat}"


def main():
    out_path = sys.argv[1]
    s0cap = 600000
    for i, a in enumerate(sys.argv[2:]):
        if a == "--s0cap":
            s0cap = int(sys.argv[3 + i])
    best = {}  # normfen -> (depth, label_white, gid, fen6)
    counts = {"rows": 0, "mate_skip_rows": 0, "s0_used": 0}

    def feed(path, cap):
        n = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                counts["rows"] += 1
                n += 1
                if n > cap:
                    break
                fen6 = r["fen"].strip()
                m1 = r["moves"][0]
                norm = " ".join(fen6.split(" ")[:4])
                cur = best.get(norm)
                if cur is not None and cur[0] >= r["depth"]:
                    continue
                if m1.get("mate_stm") is not None:
                    counts["mate_skip_rows"] += 1
                    if cur is not None and cur[0] < r["depth"]:
                        del best[norm]  # deeper row is mate: drop FEN
                    continue
                cp = m1["stm_cp"]
                stm = fen6.split(" ")[1]
                white = cp if stm == "w" else -cp
                if abs(white) > 1000:
                    counts["clipped"] = counts.get("clipped", 0) + 1
                white = max(-1000, min(1000, white))
                gk = structkey(fen6)
                gid = int(hashlib.md5(gk.encode()).hexdigest(), 16) % 100
                best[norm] = (r["depth"], white, gid, fen6)
        return n

    feed(LICH1M, 10 ** 12)
    counts["s0_used"] = feed(LICHS0, s0cap)
    clipped = 0
    with open(out_path, "w") as f:
        for norm, (depth, white, gid, fen6) in best.items():
            f.write(f"{fen6}\t{white}\t{depth}\t{gid}\n")
    ds = sorted(d for d, _, _, _ in best.values())
    deep = sum(1 for d in ds if d >= 30)
    print(f"pool: rows_streamed={counts['rows']} s0_rows_used={counts['s0_used']} "
          f"mate_rows_skipped={counts['mate_skip_rows']} clipped={counts.get('clipped', 0)}",
          flush=True)
    print(f"pool: unique_nonmate={len(best)} deep>=30={deep} "
          f"({100.0 * deep / max(1, len(best)):.1f}%)", flush=True)
    print(f"pool: depth min/med/max={ds[0]}/{ds[len(ds) // 2]}/{ds[-1]}", flush=True)
    import collections
    h = collections.Counter((d // 10) * 10 for d in ds)
    print("pool: depth_hist(decade)=" + " ".join(f"{k}:{h[k]}" for k in sorted(h)),
          flush=True)


main()
