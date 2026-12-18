#!/usr/bin/env python3
"""Game-gate: judge a candidate net by searchless GAME results, not puzzles.

Plays the candidate against the champion anchor (default: v5 final INT8) with
the Rust match_h2h driver and, unless --no-david, against TinyPawn David via
scripts/david_match.py. Prints Elo +/- 1SE for each pairing and a verdict
against the anchor:

  PROMOTE  Elo - 2*SE > 0    (clearly stronger than champion)
  HOLD     confidence interval covers 0 (play more games)
  REJECT   Elo + 2*SE < 0    (clearly weaker than champion)

Every run appends one JSON line to the ledger (--ledger), so variant
decisions stay auditable. Puzzle scores are intentionally not consulted:
puzzle accuracy and playing strength dissociate (distill students tied on
puzzles but gained +21/+29 Elo in games; see docs/v5-pilots-2026-12-15.md).

Examples:
  python3 scripts/game_gate.py /path/to/candidate-int8.bin
  python3 scripts/game_gate.py /path/to/cand.bin --anchor /path/to/champion.bin --no-david
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANCHOR = "/mnt/games/lily_v5flash/runs/v5-main250m-tail/int8.bin"
DEFAULT_LEDGER = "/mnt/games/lily_v5flash/runs/game-gate.jsonl"
RUNS_DIR = Path("/mnt/games/lily_v5flash/runs")

H2H_RE = re.compile(
    r"A vs B: \+(\d+) =(\d+) -(\d+) score (\S+) Elo\(A-B\) ([+-]?\d+) \+- (\d+)")
DAVID_WDL_RE = re.compile(
    r"candidate vs TinyPawn-David searchless: \+(\d+) =(\d+) -(\d+)")
DAVID_ELO_RE = re.compile(
    r"Elo\(candidate-david\)=([+-]?\d+) \+- (\d+)")


def tag(path: str) -> str:
    p = Path(path)
    return f"{p.parent.name}-{p.stem}"


def verdict(elo: float, se: float) -> str:
    if elo - 2 * se > 0:
        return "PROMOTE"
    if elo + 2 * se < 0:
        return "REJECT"
    return "HOLD"


def run(cmd, what):
    print(f"$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:], file=sys.stderr)
        sys.exit(f"game_gate: {what} failed (exit {r.returncode})")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description="Searchless game-gate for a candidate net")
    ap.add_argument("candidate", help="candidate PAWN bin (PAWN1 fp32 or PAWN2 int8)")
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR, help="champion net to beat")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--david", dest="david", action="store_true", default=True,
                    help="also play TinyPawn David (default)")
    ap.add_argument("--no-david", dest="david", action="store_false",
                    help="skip the David pairing (weak candidates, pure A/B gates)")
    ap.add_argument("--history", dest="history", action="store_true", default=True,
                    help="play the David pairing history-aware (repetition guard; default, worth ~+34 Elo)")
    ap.add_argument("--no-history", dest="history", action="store_false",
                    help="play the David pairing with the plain stateless protocol")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER)
    args = ap.parse_args()

    cand, anchor = args.candidate, args.anchor
    for p, what in ((cand, "candidate"), (anchor, "anchor")):
        if not Path(p).exists():
            sys.exit(f"game_gate: {what} not found: {p}")
    match_h2h = ROOT / "target/release/match_h2h"
    if not match_h2h.exists():
        sys.exit(f"game_gate: {match_h2h} missing - build first: "
                 "cargo build --release --locked --bin match_h2h --bin searchless_server")

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "candidate": str(Path(cand).resolve()),
        "anchor": str(Path(anchor).resolve()),
        "games": args.games,
        "seed": args.seed,
    }

    # --- vs champion anchor (primary gate) ---
    out_h2h = RUNS_DIR / f"gate-{tag(cand)}-vs-{tag(anchor)}.jsonl"
    stdout = run([str(match_h2h), cand, anchor,
                  f"--games={args.games}", f"--workers={args.workers}",
                  f"--seed={args.seed}", f"--out={out_h2h}"], "match_h2h")
    m = H2H_RE.search(stdout)
    if not m:
        sys.exit(f"game_gate: could not parse match_h2h output:\n{stdout[-2000:]}")
    w, d, l, score, elo, se = m.groups()
    elo, se = int(elo), int(se)
    v = verdict(elo, se)
    record["vs_anchor"] = {
        "w": int(w), "d": int(d), "l": int(l), "score": float(score),
        "elo": elo, "se": se, "verdict": v, "out": str(out_h2h),
    }
    print(f"\nvs champion anchor: +{w} ={d} -{l} score {score} "
          f"Elo {elo:+d} +- {se} (1SE) -> {v}")

    # --- vs TinyPawn David (absolute-strength tracking) ---
    if args.david:
        out_david = RUNS_DIR / f"gate-{tag(cand)}-vs-david.jsonl"
        cmd = [sys.executable, str(ROOT / "scripts/david_match.py"),
               "--net", cand, "--games", str(args.games),
               "--seed", str(args.seed), "--out", str(out_david)]
        if args.history:
            cmd.append("--history")
        stdout = run(cmd, "david_match")
        mw, me = DAVID_WDL_RE.search(stdout), DAVID_ELO_RE.search(stdout)
        if not (mw and me):
            sys.exit(f"game_gate: could not parse david_match output:\n{stdout[-2000:]}")
        dw_, dd_, dl_ = mw.groups()
        delo, dse = int(me.group(1)), int(me.group(2))
        record["vs_david"] = {
            "w": int(dw_), "d": int(dd_), "l": int(dl_),
            "elo": delo, "se": dse, "history": args.history, "out": str(out_david),
        }
        print(f"vs TinyPawn David:  +{dw_} ={dd_} -{dl_} "
              f"Elo {delo:+d} +- {dse} (1SE)")

    record["gate"] = record["vs_anchor"]["verdict"]
    with open(args.ledger, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nGATE: {record['gate']}  (ledger: {args.ledger})")


if __name__ == "__main__":
    main()
