#!/usr/bin/env python3
"""P2 hybrid data mixer — rl_bestmove_reward (experiment-local).

Recipe (ROADMAP.md P2 + Appendix): game portion Self-play 55-60% / cross
15-20% / LTC-elite 15-20% / chain-distill 5-8% (shares of the GAME rows,
midpoints normalized), plus top-ups puzzles <=15% / blunders <=7% of the
FINAL mix. Downstream order per Appendix: filter -> balance thirds (puzzles
passthrough) -> split --strict-fen -> encode. Gate: split overlap 0,
wdl-weights correct.

Chain-distill slot: sf-chain-distill chains JSONL
({fen,depth,moves:[{rank,move,stm_cp,mate_stm}]}) converts here to league
rows. Chains carry no game result, so they ride TAG==puzzle (wdl-weight 0
by dataset.py:154 — the ONLY tag with WW=0; a TAG=distill would wrongly
train WDL). RESULT is a 0.5 placeholder, never trained (R4 N/A: positions,
not games). Policy target = soft PI over the SF top-k, T=175cp (the P2
T~150-200cp pin; FIXES_NEXT lesson: PI weights must be ints, x1000).
Deepest-depth row per FEN only — mixed depths on one FEN are contradictory
(chain README: d4-top1==d10-top1 just 64%). G=chain-<hash> groups all
depths of one FEN so R10 grouping keeps them together.

Subcommands (all training/* imports are read-only):
  convert  chains.jsonl OUT.txt         [--chain-n K --temp 175 --seed S]
  mix      OUT.txt --self A --cross B --ltc C [--distill D|--chains J]
           --puzzles E --blunders F     [--game-total N --seed S]
  verify   MIX.txt OUTDIR               [--seed S]
    strict split + independent zero-intersection assert + WW audit
    (TAG==puzzle => WW 0; game rows => valid RESULT => WW 1) + dataset.py
    encode spot-check counts.
"""
import hashlib
import json
import math
import os
import random
import subprocess
import sys

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
from dataset import split_row  # noqa: E402
from split_games import canonical  # noqa: E402

# P2 pins: game-portion share midpoints (ROADMAP bands), top-up caps.
SHARES = {"self": 0.575, "cross": 0.175, "ltc": 0.175, "distill": 0.065}
BANDS = {"self": (0.55, 0.60), "cross": (0.15, 0.20), "ltc": (0.15, 0.20),
         "distill": (0.05, 0.08)}
CAP_PUZ, CAP_BLUND = 0.15, 0.07
EPS = 0.005


def white_cp(fen_s, stm_cp, mate_stm):
    b = chess.Board(fen_s)
    if mate_stm is not None:
        wm = (mate_stm > 0) == (b.turn == chess.WHITE)
        return 1500 if wm else -1500
    return stm_cp if b.turn == chess.WHITE else -stm_cp


def cmd_convert(a):
    defs = {"chain-n": 0, "temp": 175.0, "seed": 7}
    inp, outp = a[0], a[1]
    for t in a[2:]:
        k, _, v = t.lstrip("-").partition("=")
        if k in ("chain-n", "seed"):
            defs[k] = int(v)
        elif k == "temp":
            defs[k] = float(v)
    best, seen = {}, 0
    with open(inp) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            seen += 1
            try:
                r = json.loads(line)
            except Exception:
                continue
            f = r.get("fen", "")
            if not r.get("moves") or (f in best and
                                      r.get("depth", 0) <= best[f][0]):
                if f not in best and r.get("moves"):
                    best[f] = (r.get("depth", 0), r)
                continue
            best[f] = (r.get("depth", 0), r)
    rows, skip = [], {"check": 0, "illegal": 0, "cp": 0, "empty": 0}
    for fen_s, (_, r) in best.items():
        try:
            b = chess.Board(fen_s)
        except Exception:
            skip["empty"] += 1
            continue
        if b.is_check():
            skip["check"] += 1
            continue
        ms = r["moves"][:5]
        try:
            cps = [white_cp(fen_s, m["stm_cp"], m.get("mate_stm")) for m in ms]
            if any(abs(c) > 1500 and m.get("mate_stm") is None
                   for c, m in zip(cps, ms)):
                skip["cp"] += 1
                continue
            u0 = ms[0]["move"]
            if chess.Move.from_uci(u0) not in b.legal_moves:
                skip["illegal"] += 1
                continue
        except Exception:
            skip["empty"] += 1
            continue
        w = [max(1, round(1000 * math.exp(-(cps[0] - c) / defs["temp"])))
             for c in cps]
        pi = " ".join(f"{m['move']}:{x}" for m, x in zip(ms, w))
        g = "chain-" + hashlib.md5(canonical(fen_s).encode()).hexdigest()[:12]
        rows.append(f"{fen_s} | {u0} | {cps[0]} | 0.5 | puzzle | G={g} "
                    f"| PI={pi}\n")
    rng = random.Random(defs["seed"])
    rng.shuffle(rows)
    if defs["chain-n"]:
        rows = rows[:defs["chain-n"]]
    with open(outp, "w") as f:
        f.writelines(rows)
    print(f"convert {inp} -> {outp}: fens={seen} unique={len(best)} "
          f"kept={len(rows)} skipped={skip} temp={defs['temp']}")


def read_rows(path):
    with open(path) as fh:
        return [l if l.endswith("\n") else l + "\n" for l in fh if l.strip()]


def cmd_mix(a):
    outp, src, seed, game_total = a[0], {}, 7, 0
    i = 1
    while i < len(a):
        t = a[i]
        if t.startswith("--self="):
            src["self"] = [t.split("=", 1)[1]]
        elif t.startswith("--cross="):
            src.setdefault("cross", []).append(t.split("=", 1)[1])
        elif t.startswith("--ltc="):
            src["ltc"] = [t.split("=", 1)[1]]
        elif t.startswith("--distill="):
            src["distill_rows"] = [t.split("=", 1)[1]]
        elif t.startswith("--chains="):
            src["chains"] = t.split("=", 1)[1]
        elif t.startswith("--puzzles="):
            src["puzzles"] = t.split("=", 1)[1]
        elif t.startswith("--blunders="):
            src["blunders"] = t.split("=", 1)[1]
        elif t.startswith("--seed="):
            seed = int(t.split("=", 1)[1])
        elif t.startswith("--game-total="):
            game_total = int(t.split("=", 1)[1])
        i += 1
    rng = random.Random(seed)
    pools = {}
    for k in ("self", "cross", "ltc"):
        rows = []
        for p in src.get(k, []):
            rows.extend(read_rows(p))
        rng.shuffle(rows)
        pools[k] = rows
    if "chains" in src:
        conv = os.path.join(os.path.dirname(outp), "_chain_conv.txt")
        cmd_convert([src["chains"], conv] + ["--chain-n=0",
                                             f"--seed={seed}"])
        pools["distill"] = read_rows(conv)
    else:
        pools["distill"] = read_rows(src.get("distill_rows", [""])[0]) \
            if src.get("distill_rows") else []
        rng.shuffle(pools["distill"])
    tot = sum(SHARES.values())
    share = {k: SHARES[k] / tot for k in SHARES}
    if not game_total:
        game_total = min(int(len(pools[k]) / share[k]) for k in share
                         if pools[k])
    take = {k: int(game_total * share[k]) for k in share}
    for k in share:
        assert len(pools[k]) >= take[k], \
            f"{k}: pool {len(pools[k])} < need {take[k]} (lower --game-total)"
    game_rows = [l for k in ("self", "cross", "ltc", "distill")
                 for l in pools[k][:take[k]]]
    G = len(game_rows)
    puz_pool = read_rows(src["puzzles"])
    blu_pool = read_rows(src["blunders"])
    rng.shuffle(puz_pool)
    rng.shuffle(blu_pool)
    # Top-ups fit against ACTUAL totals (iterate: each trim only shrinks
    # the other's denominator, so this converges in a few passes).
    n_puz, n_blu = len(puz_pool), len(blu_pool)
    for _ in range(5):
        n_blu = min(n_blu, int((G + n_puz) * CAP_BLUND / (1 - CAP_BLUND)))
        n_puz = min(n_puz, int((G + n_blu) * CAP_PUZ / (1 - CAP_PUZ)))
    mix = game_rows + puz_pool[:n_puz] + blu_pool[:n_blu]
    rng.shuffle(mix)
    with open(outp, "w") as f:
        f.writelines(mix)
    n = len(mix)
    actual = {k: take[k] / len(game_rows) for k in take}
    for k, (lo, hi) in BANDS.items():
        assert lo - EPS <= actual[k] <= hi + EPS, (k, actual[k])
    assert n_puz / n <= CAP_PUZ + EPS and n_blu / n <= CAP_BLUND + EPS
    meta = {"seed": seed, "game_total": len(game_rows),
            "take": take, "share_actual": {k: round(v, 4) for k, v in
                                           actual.items()},
            "n_puzzles": n_puz, "puz_frac": round(n_puz / n, 4),
            "n_blunders": n_blu, "blund_frac": round(n_blu / n, 4),
            "n_total": n, "sources": {k: (src.get(k) or src.get(k + "_rows"))
                                      for k in ("self", "cross", "ltc")},
            "caps": {"puzzles": CAP_PUZ, "blunders": CAP_BLUND}}
    with open(outp + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"mix -> {outp}: total={n} game={len(game_rows)} {take} "
          f"puz={n_puz} ({n_puz/n:.3f}) blund={n_blu} ({n_blu/n:.3f})")


def cmd_verify(a):
    mixp, outdir = a[0], a[1]
    seed = int(next((t.split("=", 1)[1] for t in a[2:]
                     if t.startswith("--seed=")), "7"))
    os.makedirs(outdir, exist_ok=True)
    trp, vap = os.path.join(outdir, "train.txt"), os.path.join(outdir,
                                                               "val.txt")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "training",
                                                      "split_games.py"),
                        mixp, trp, vap, "--strict-fen", f"--seed={seed}"],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    assert r.returncode == 0, r.stderr[-500:]
    def canons(path):
        s = set()
        for l in open(path):
            if not l.strip():
                continue
            row = split_row(l)
            assert row is not None, f"unparseable row in {path}"
            s.add(canonical(row[0]))
        return s
    ctr, cva = canons(trp), canons(vap)
    inter = ctr & cva
    assert not inter, f"split overlap {len(inter)} (gate: 0)"
    print(f"gate split-overlap: 0 ({len(ctr)}/{len(cva)} unique canons)")
    # WW audit: TAG==puzzle => WW 0 (dataset.py:154, by construction);
    # game rows must carry a valid RESULT => WW 1.
    npuz = ngame = bad = 0
    for path in (trp, vap):
        for l in open(path):
            if not l.strip():
                continue
            _f, _m, _c, res, tag, _g = split_row(l)
            if tag == "puzzle":
                npuz += 1
            else:
                try:
                    assert float(res) in (0.0, 0.5, 1.0)
                    ngame += 1
                except Exception:
                    bad += 1
    assert bad == 0, f"{bad} game rows with bad RESULT"
    print(f"gate wdl-weights: puzzle(WW=0)={npuz} game(WW=1)={ngame} bad={bad}")
    # Empirical spot-check: dataset.py encode summary counts.
    e = subprocess.run([sys.executable, os.path.join(ROOT, "training",
                                                      "dataset.py"),
                        trp, os.path.join(outdir, "enc"),
                        "--workers=2"], capture_output=True, text=True)
    line = [l for l in e.stdout.splitlines() if "puzzles=" in l]
    print("dataset.py:", line[-1].strip() if line else e.stdout[-300:])
    assert e.returncode == 0, e.stderr[-500:]
    print("VERIFY PASS: overlap 0, wdl-weights correct")


CMDS = {"convert": cmd_convert, "mix": cmd_mix, "verify": cmd_verify}


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    assert cmd in CMDS, f"usage: mix_hybrid.py {{{'|'.join(CMDS)}}} ..."
    CMDS[cmd](rest)
