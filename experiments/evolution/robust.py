"""Evolution with shared opponents, paired promotion tests and frozen holdouts."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from evolve import BASE, HERE, arena, heads, siblings, standings
from evolve import book as short_book


def book(cfg, count):
    if not getattr(cfg, "balanced", False):
        return short_book(cfg, count)
    from balanced import balanced_book

    if digest(Path(cfg.stockfish).read_bytes()) != cfg.stockfish_sha256:
        raise ValueError("Stockfish binary changed")
    return balanced_book(cfg, count)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def paired_test(games):
    """Player 1 vs 0. Exact one-sided sign randomization of opening margins."""
    pairs = {}
    for g in games:
        if {g["white"], g["black"]} != {0, 1}:
            raise ValueError("expected a head-to-head match")
        d = pairs.setdefault(g["opening"], {})
        if g["white"] in d or g["score"] not in (0, 0.5, 1):
            raise ValueError("duplicate color or invalid score")
        d[g["white"]] = g["score"]
    if not pairs or any(len(d) != 2 for d in pairs.values()):
        raise ValueError("unpaired opening")
    # In half-point units, 2*(candidate white score - parent white score).
    margins = [int(2 * (d[1] - d[0])) for d in pairs.values()]
    observed = sum(margins)
    counts = Counter({0: 1})
    for m in filter(None, margins):
        new = Counter()
        for s, n in counts.items():
            new[s + m] += n
            new[s - m] += n
        counts = new
    tail = sum(n for s, n in counts.items() if s >= observed)
    return {
        "score": 0.5 + observed / (4 * len(pairs)),
        "p": tail / sum(counts.values()),
        "nonzero": sum(m != 0 for m in margins),
    }


def passes(result, cfg, attempts=None):
    return result["score"] >= cfg.margin + 0.5 and result["p"] <= cfg.alpha / (
        attempts or cfg.generations
    )


def propose(parent, children, points, strategy, step_fraction=1.0):
    """Mirrored fitness contrasts, with total absolute coefficient bounded by one."""
    if strategy == "winner":
        return children[points.index(max(points))]
    diff = [a - b for a, b in zip(points[::2], points[1::2])]
    scale = sum(map(abs, diff))
    if not scale:
        return parent
    out = bytearray(parent)
    for name, w in heads(out).items():
        acc = np.zeros_like(w, dtype=np.float64)
        for i, weight in enumerate(diff):
            plus = heads(children[2 * i])[name]
            minus = heads(children[2 * i + 1])[name]
            acc += (weight / (2 * scale)) * (plus.astype(float) - minus)
        w[:] = w + step_fraction * acc
    return bytes(out)


def drift(base, candidate):
    start = heads(base)
    return max(
        float(np.linalg.norm(w - start[key]) / np.linalg.norm(start[key]))
        for key, w in heads(candidate).items()
    )


def panel(history, anchor, depth):
    # The parent is always first. Never count a duplicate opponent twice.
    candidates = [history[-1], history[0], ("anchor", anchor)]
    candidates.extend(reversed(history[1:-1][-depth:]) if depth else [])
    unique = {}
    for name, data in candidates:
        unique.setdefault(digest(data), (name, data))
    return list(unique.values())


class Run:
    def __init__(self, cfg, verify=False):
        self.cfg = cfg
        self.out = Path(cfg.out)
        self.verify = verify
        self.games = 0
        self.reasons = Counter()
        self.stages = []

    def artifact(self, name, data):
        path = self.out / name
        if self.verify or path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"inconsistent checkpoint: {path}")
        else:
            save(path, data)

    def match(self, tag, players, fixtures, lines, budget):
        names, nets = zip(*players)
        spec = {
            "names": list(names),
            "hashes": list(map(digest, nets)),
            "budget": budget,
            "fixtures": [list(f) for f in fixtures],
            "openings": [l["hash"] for l in lines],
        }
        path = self.out / (tag + ".json")
        if self.verify or path.exists():
            record = json.loads(path.read_text())
            if spec != record["spec"]:
                raise ValueError(f"stage configuration mismatch: {tag}")
            games = record["games"]
        else:
            with tempfile.TemporaryDirectory(dir=self.out) as tmp:
                paths = [Path(tmp) / f"{i}.bin" for i in range(len(nets))]
                for p, data in zip(paths, nets):
                    p.write_bytes(data)
                games = arena(paths, self.cfg.workers, fixtures=fixtures, openings=lines, budget=budget)
            save(path, json.dumps({"spec": spec, "games": games}).encode())
        openings = {l["hash"]: l["moves"] for l in lines}
        expected = {(w, b, key) for a, c in fixtures for w, b in [(a, c), (c, a)] for key in openings}
        for number, game in enumerate(games, 1):
            expected.remove((game["white"], game["black"], game["opening"]))
            if self.verify:
                from verify import replay

                pgn = replay(game, openings[game["opening"]], names, tag, number)
                print(pgn, file=self.pgn, end="\n\n")
            self.reasons[game["reason"]] += 1
        if expected:
            raise ValueError(f"missing games: {tag}")
        self.games += len(games)
        self.stages.append(tag)
        return games

    def inputs(self, count):
        c = self.cfg
        base, anchor = Path(c.base).read_bytes(), Path(c.anchor).read_bytes()
        if (digest(base), digest(anchor)) != (c.base_sha256, c.anchor_sha256):
            raise ValueError("base or anchor changed")
        heads(base)
        path = self.out / "book.json"
        if not self.verify and not path.exists():
            save(path, json.dumps(book(c, count)).encode())
        lines = json.loads(path.read_text())
        if len(lines) != count or len({l["hash"] for l in lines}) != count:
            raise ValueError("bad opening split")
        if self.verify and lines != book(c, count):
            raise ValueError("opening book does not match seed")
        return base, anchor, lines

    def challenge(self, tag, history, pool, challenger, gate, guard, row, attempts=None):
        c = self.cfg
        trial = [pool[0], challenger]
        direct = self.match(tag + "-promotion", trial, [(0, 1)], gate, c.budget)
        result = row["promotion"] = paired_test(direct)
        decision = "promotion failed"
        if passes(result, c, attempts):
            # Test the challenger and incumbent on identical historical opponents.
            fixtures = [(i, j + 2) for i in (0, 1) for j in range(len(pool) - 1)]
            safe = True
            if fixtures:
                cross = self.match(tag + "-history", trial + pool[1:], fixtures, guard, c.budget)
                table = standings(cross, len(pool) + 1)
                row["history_points"] = [r["points"] for r in table[:2]]
                safe = table[1]["points"] >= table[0]["points"]
            if c.transfer != c.budget:
                deeper = self.match(tag + "-transfer", trial, [(0, 1)], guard, c.transfer)
                row["transfer"] = paired_test(deeper)
                safe &= row["transfer"]["score"] >= 0.5
            decision = "promoted" if safe else "guard failed"
        if decision == "promoted":
            history.append(challenger)
            self.artifact(tag + ".bin", challenger[1])
        return decision

    def execute(self):
        c = self.cfg
        width = c.openings + c.promotion + c.guard
        count = c.generations * width + c.holdout
        base, anchor, lines = self.inputs(count)
        history = [("ancestor", base)]
        results = []
        rng = np.random.default_rng(c.seed)
        for g in range(c.generations):
            tag = f"g{g + 1:03}"
            start = g * width
            train = lines[start : start + c.openings]
            gate = lines[start + c.openings : start + width - c.guard]
            guard = lines[start + width - c.guard : start + width]
            pool = panel(history, anchor, c.history)
            incumbent, parent = pool[0]
            radius = getattr(c, "probe_sigma", c.sigma)
            kids = [kid for _ in range(c.pairs) for kid in siblings(parent, rng, radius)]
            players = [(f"{tag}.{i // 2 + 1}{'+-'[i % 2]}", k) for i, k in enumerate(kids)]
            n = len(kids)
            fixtures = [(i, n + j) for i in range(n) for j in range(len(pool))]
            games = self.match(tag + "-screen", players + pool, fixtures, train, c.budget)
            points = [r["points"] for r in standings(games, len(players) + len(pool))[:n]]
            child = propose(parent, kids, points, c.strategy, c.sigma / radius)
            delta = drift(base, child)
            row = {
                "tag": tag,
                "incumbent": incumbent,
                "points": points,
                "candidate": digest(child),
                "drift": delta,
            }
            if child == parent:
                decision = "no signal"
            elif delta > c.max_drift:
                decision = "drift cap"
            else:
                decision = self.challenge(tag, history, pool, (tag, child), gate, guard, row)
            row.update(decision=decision, champion=history[-1][0])
            results.append(row)
            self.artifact(tag + "-decision.json", json.dumps(row, indent=2).encode())
            if not self.verify:
                gate_info = row.get("promotion")
                distinct = len({(m["opening"], tuple(m["moves"])) for m in games})
                msg = f"screen={distinct}/{len(games)} distinct, drift={delta:.2%}"
                if gate_info:
                    msg += (
                        f" score={gate_info['score']:.1%} p={gate_info['p']:.4g}"
                        f" unequal={gate_info['nonzero']}/{c.promotion}"
                    )
                if "history_points" in row:
                    msg += f" panel(parent,child)={row['history_points']}"
                if "transfer" in row:
                    msg += f" transfer={row['transfer']['score']:.1%}"
                print(tag, msg, decision, "parent", history[-1][0], flush=True)

        self.finish(history, lines, results)

    def finish(self, history, lines, results):
        c = self.cfg
        base = history[0][1]
        self.artifact("champion.bin", history[-1][1])
        tests = {}
        if history[-1][1] != base:
            for budget in dict.fromkeys([c.budget, c.transfer]):
                games = self.match(
                    f"test-{budget}", [history[0], history[-1]], [(0, 1)], lines[-c.holdout :], budget
                )
                tests[budget] = dict(**paired_test(games), **standings(games, 2)[1])
        summary = {
            "champion": history[-1][0],
            "sha256": digest(history[-1][1]),
            "games": self.games,
            "promotions": len(history) - 1,
            "tests": tests,
            "stages": self.stages,
            "decisions": results,
            "endings": self.reasons,
        }
        self.artifact("summary.json", json.dumps(summary, indent=2).encode())
        print(
            self.games,
            "games,",
            len(history) - 1,
            "promotions, champion",
            history[-1][0],
            tests or "unchanged, no self-match",
        )


def restore(path, verify, runner=Run):
    c = argparse.Namespace(**json.loads((path / "config.json").read_text()))
    c.out = path
    if getattr(c, "version", None) != getattr(runner, "version", None):
        raise ValueError("use the same runner that created this run")
    run = runner(c, verify)
    if verify:
        if not __debug__:
            raise RuntimeError("verification requires assertions")
        with (path / "games.pgn.tmp").open("w") as run.pgn:
            run.execute()
        (path / "games.pgn.tmp").replace(path / "games.pgn")
    else:
        run.execute()


def parser(description, sigma_help="maximum relative step per head"):
    p = argparse.ArgumentParser(description=description)
    action = p.add_mutually_exclusive_group(required=True)
    for opt in ("out", "resume", "verify"):
        action.add_argument("--" + opt, type=Path)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--anchor", type=Path, default=BASE.with_name("lily_v2.bin"))
    p.add_argument(
        "--balanced", action="store_true", help="screen random 10–12 full-move starts with Stockfish"
    )
    p.add_argument("--stockfish", type=Path, default=Path("/home/vedant/sf-src/src/stockfish"))
    p.add_argument("--sf-nodes", type=int, default=20000, help="nodes per position with --balanced")
    p.add_argument("--max-cp", type=int, default=30, help="absolute centipawn limit with --balanced")
    for key, default in {
        "generations": 3,
        "pairs": 3,
        "openings": 8,
        "promotion": 48,
        "history": 2,
        "guard": 12,
        "budget": 0,
        "transfer": 8,
        "holdout": 50,
        "workers": 8,
        "seed": 418,
    }.items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--sigma", type=float, default=0.005, help=sigma_help)
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--max-drift", type=float, default=0.05)
    return p


def launch(p, c, runner=Run, attempts=None):
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target-dir", HERE / "target"],
        cwd=HERE,
        check=True,
    )
    if c.verify or c.resume:
        restore(c.verify or c.resume, bool(c.verify), runner)
        return
    if min(c.generations, c.pairs, c.openings, c.promotion, c.guard, c.holdout, c.workers) < 1:
        p.error("counts must be positive")
    if min(c.budget, c.transfer, c.seed, c.history) < 0:
        p.error("budgets, history size and seed must be nonnegative")
    if not (0 < c.sigma <= 1 and 0 < c.alpha < 1 and 0 <= c.margin <= 0.5 and 0 < c.max_drift <= 1):
        p.error("invalid sigma, alpha, margin or drift")
    if 2.0 ** (-c.promotion) > c.alpha / (attempts or c.generations):
        p.error("too few promotion opening pairs for the chosen alpha and generations")
    if c.balanced:
        if c.sf_nodes < 1 or c.max_cp < 0:
            p.error("--sf-nodes must be positive and --max-cp nonnegative")
        c.stockfish = c.stockfish.resolve()
        if not c.stockfish.is_file():
            p.error("supply a Stockfish executable with --stockfish")
        c.stockfish_sha256 = digest(c.stockfish.read_bytes())
    c.base, c.anchor = c.base.resolve(), c.anchor.resolve()
    c.base_sha256 = digest(c.base.read_bytes())
    c.anchor_sha256 = digest(c.anchor.read_bytes())
    c.numpy = np.__version__
    c.out.mkdir(parents=True, exist_ok=False)
    save(c.out / "config.json", json.dumps(vars(c), default=str, indent=2).encode())
    runner(c).execute()


def main():
    p = parser(__doc__)
    p.add_argument("--strategy", choices=["es", "winner"], default="es")
    p.add_argument("--probe-sigma", type=float, help="ES sampling radius (default: sigma)")
    c = p.parse_args()
    if not (c.verify or c.resume):
        if c.probe_sigma is None:
            c.probe_sigma = c.sigma
        if not c.sigma <= c.probe_sigma <= 1:
            p.error("probe sigma must be between sigma and 1")
        if c.strategy == "winner" and c.probe_sigma != c.sigma:
            p.error("winner mode uses the actual winning child, so both sigmas must match")
    launch(p, c)


if __name__ == "__main__":
    main()
