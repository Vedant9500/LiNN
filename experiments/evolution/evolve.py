"""Seeded (1 + 2k) evolution of Lily's policy projections."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "nets/lily_v3.bin"
ARENA = HERE / "target/release/lily-arena"


def heads(buf):
    """Locate only the FP32 policy projections in a PAWN2 file."""
    if buf[:5] != b"PAWN2":
        raise ValueError("expected a PAWN2 net")
    pos = 5

    def read(n=4):
        nonlocal pos
        if pos + n > len(buf):
            raise ValueError("truncated net")
        pos += n
        return int.from_bytes(buf[pos-n:pos], "little")

    matrices = {}
    for _ in range(read()):
        length = read(1)
        name = buf[pos:pos+length].decode()
        pos += length
        shape = tuple(read() for _ in range(read(1)))
        count = math.prod(shape)
        kind = read(1)
        if kind == 1:
            pos += count
            scales = read()
            pos += 4 * scales
        elif kind == 0:
            if name in ("pq.weight", "pk.weight"):
                matrices[name] = np.ndarray(shape, "<f4", buf, pos)
            pos += 4 * count
        else:
            raise ValueError("unknown tensor storage")
    if pos != len(buf) or len(matrices) != 2:
        raise ValueError("malformed net or missing policy heads")
    return matrices


def siblings(parent, rng, sigma):
    # Both signs see the same opening schedule. No training or search changes.
    children = [bytearray(parent), bytearray(parent)]
    left, right = map(heads, children)
    for key, w in left.items():
        d = np.outer(*(rng.standard_normal(n) for n in w.shape))
        d *= sigma * np.linalg.norm(w) / np.linalg.norm(d)
        right[key][:] = w - d
        w[:] = w + d
        if not (np.isfinite(w).all() and np.isfinite(right[key]).all()):
            raise ValueError("nonfinite mutation")
    return children


def arena(paths, workers, **job):
    payload = json.dumps(dict(paths=list(map(str, paths)), **job))
    env = dict(os.environ, RAYON_NUM_THREADS=str(workers))
    return json.loads(subprocess.check_output([ARENA], input=payload, text=True, env=env))


def book(args, count, exclude=()):
    rng = random.Random(args.seed)
    unique = {}
    for _ in range(20):
        draws = [[rng.random() for _ in range(10)] for _ in range(count - len(unique))]
        for line in arena([args.base], args.workers, draws=draws):
            if line and line["hash"] not in exclude:
                unique.setdefault(line["hash"], line)
        if len(unique) == count:
            return list(unique.values())
    raise RuntimeError("could not sample enough distinct openings")


def standings(games, n):
    rows = [dict(w=0, d=0, l=0, points=0.) for _ in range(n)]
    for game in games:
        for side, score in (("white", game["score"]), ("black", 1 - game["score"])):
            row = rows[game[side]]
            row[{1: "w", .5: "d", 0: "l"}[score]] += 1
            row["points"] += score
    return rows


def tournament(args, tag, paths, names, lines, budget):
    games = arena(paths, args.workers, openings=lines, budget=budget)
    n = len(paths)
    if len(games) != n * (n - 1) * len(lines):
        raise RuntimeError("incomplete tournament")
    rows = standings(games, n)
    best = max(range(n), key=lambda i: rows[i]["points"])  # incumbent first on ties
    summary = dict(tag=tag, budget=budget, names=names, standings=rows, winner=best,
                   openings=[line["hash"] for line in lines], games=len(games))
    with (args.out / f"{tag}.jsonl").open("x") as f:
        for game in games:
            print(json.dumps(game), file=f)
    with (args.out / "results.jsonl").open("a") as f:
        print(json.dumps(summary), file=f)
    pressure = f"{budget} evals" if budget else "searchless"
    print(tag, f"({pressure})", " ".join(
        f"{name} +{r['w']} ={r['d']} -{r['l']}" for name, r in zip(names, rows)),
        "leader(s)", ", ".join(name for name, row in zip(names, rows)
                                if row["points"] == rows[best]["points"]), flush=True)
    return best


def run(args):
    parent = args.base.read_bytes()
    heads(parent)
    args.out.mkdir(exist_ok=False, parents=True)
    config = dict(vars(args), base_sha256=hashlib.sha256(parent).hexdigest(), numpy=np.__version__)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    lines = book(args, args.generations * args.openings + args.holdout)
    (args.out / "book.json").write_text(json.dumps(lines, indent=2))
    rng = np.random.default_rng(args.seed)
    champion = "ancestor"
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        paths = [Path(tmp) / f"{i}.bin" for i in range(1 + 2 * args.pairs)]
        for g in range(args.generations):
            tag = f"g{g+1:03}"
            paths[0].write_bytes(parent)
            names = [champion]
            for i in range(args.pairs):
                plus, minus = siblings(parent, rng, args.sigma)
                paths[1+2*i].write_bytes(plus)
                paths[2+2*i].write_bytes(minus)
                names.extend([f"{tag}.{i+1}+", f"{tag}.{i+1}-"])
            start = g * args.openings
            winner = tournament(args, tag, paths, names, lines[start:start+args.openings], args.budget)
            parent = paths[winner].read_bytes()
            champion = names[winner]
            (args.out / f"{tag}.bin").write_bytes(parent)
    final = args.out / "champion.bin"
    final.write_bytes(parent)
    print("Final parent", champion, hashlib.sha256(parent).hexdigest(), flush=True)
    for budget in dict.fromkeys([args.budget, args.transfer]):
        tournament(args, f"test-{budget}", [args.base, final], ["ancestor", "final"],
                   lines[-args.holdout:], budget)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    for key, default in dict(generations=3, pairs=2, openings=2, budget=4,
                             transfer=8, holdout=10, workers=8, seed=279).items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--sigma", type=float, default=.04)
    a = p.parse_args()
    if min(a.generations, a.pairs, a.openings, a.workers, a.holdout) < 1:
        p.error("counts must be positive")
    if min(a.budget, a.transfer, a.seed) < 0 or not 0 < a.sigma <= 1:
        p.error("budgets and seed must be nonnegative and sigma in (0,1]")
    a.base = a.base.resolve()
    subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", HERE / "target"],
                   cwd=HERE, check=True)
    run(a)
