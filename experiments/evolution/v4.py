"""Evolve independent Lily populations with measured changes in move choice."""

import json
import random
import tempfile
from itertools import combinations
from pathlib import Path

import chess
import numpy as np

from evolve import arena, siblings, standings
from robust import Run, digest, drift, launch, panel, parser

STYLES = ("score", "forcing", "quiet")


def board_at(line):
    board = chess.Board()
    for move in line["moves"]:
        board.push_uci(move)
    return board


def probe_book(cfg, openings):
    """Both colors, multiple game phases, no forced moves or tournament starts."""
    rng = random.Random(f"probe:{cfg.seed}")
    seen = {line["hash"] for line in openings}
    probes = []
    for _ in range(20):
        draws = [
            [rng.random() for _ in range(rng.randint(16, 64))] for _ in range(cfg.probes - len(probes))
        ]
        for line in arena([cfg.base], cfg.workers, draws=draws):
            if not line or line["hash"] in seen or board_at(line).legal_moves.count() < 2:
                continue
            probes.append(line)
            seen.add(line["hash"])
        if len(probes) == cfg.probes:
            return probes
    raise RuntimeError("insufficient probe positions")


def forcing_count(boards, moves):
    count = 0
    for board, token in zip(boards, moves, strict=True):
        move = board.parse_uci(token)
        count += board.is_capture(move) or board.gives_check(move)
    return count


def select(rows, style, slack):
    """Allow the two specialists to trade a bounded amount of screen score for style."""
    best = max(row["score"] for row in rows)
    eligible = [r for r in rows if best - r["score"] <= slack + 1e-12]
    sign = {"score": 0, "forcing": 1, "quiet": -1}[style]
    return max(eligible, key=lambda r: (sign * r["forcing"], r["score"]))


def resize(sigma, low, high, grow, maximum):
    # Retain the direction. Double/halve until bracketed, then bisect.
    if grow:
        low = sigma
        sigma = min(maximum, sigma * 2) if high is None else (low + high) / 2
    else:
        high = sigma
        sigma = (low + high) / 2
    return sigma, low, high


class Evolution(Run):
    version = 4

    def probes(self, openings):
        path = self.out / "probes.json"
        if self.verify or not path.exists():
            self.artifact(path.name, json.dumps(probe_book(self.cfg, openings)).encode())
        self.lines = json.loads(path.read_text())
        self.boards = [board_at(line) for line in self.lines]
        hashes = {l["hash"] for l in self.lines}
        if (
            len(self.lines) != self.cfg.probes
            or len(hashes) != self.cfg.probes
            or hashes.intersection(l["hash"] for l in openings)
        ):
            raise ValueError("invalid probe split")

    def decisions(self, tag, nets):
        """Store UCI choices for audit. Regenerate them during verification."""
        path = self.out / (tag + "-moves.json")
        spec = {
            "nets": list(map(digest, nets)),
            "budget": self.cfg.budget,
            "probes": digest(json.dumps(self.lines).encode()),
        }
        if self.verify or not path.exists():
            with tempfile.TemporaryDirectory(dir=self.out) as tmp:
                paths = [Path(tmp) / f"{i}.bin" for i in range(len(nets))]
                for p, data in zip(paths, nets):
                    p.write_bytes(data)
                rows = arena(paths, self.cfg.workers, probes=self.lines, budget=self.cfg.budget)
            moves = list(zip(*rows, strict=True))
            self.artifact(path.name, json.dumps({"spec": spec, "moves": moves}).encode())
        record = json.loads(path.read_text())
        if record["spec"] != spec or len(record["moves"]) != len(nets):
            raise ValueError(f"inconsistent probe results: {tag}")
        return record["moves"]

    def calibrate(self, tag, base, parent, original, seeds):
        c = self.cfg
        # Opposite signs share an initial direction. Radius is fitted per child.
        pending = {
            f"{tag}.{i + 1}{'+-'[sign]}": (seed, sign, c.sigma, 0, None)
            for i, seed in enumerate(seeds)
            for sign in (0, 1)
        }
        log = {name: [] for name in pending}
        admitted = {}
        for step in range(c.retries + 1):
            if not pending:
                break
            candidates = {}
            for name, (seed, sign, sigma, _, _) in pending.items():
                kid = siblings(parent, np.random.default_rng(seed), sigma)[sign]
                delta = drift(base, kid)
                log[name].append({"sigma": sigma, "drift": delta})
                if delta <= c.max_drift:
                    candidates[name] = kid
            measured = {}
            if candidates:
                answers = self.decisions(f"{tag}-try{step}", list(candidates.values()))
                measured = dict(zip(candidates, answers, strict=True))
            retry = {}
            for name, (seed, sign, sigma, low, high) in pending.items():
                attempt = log[name][-1]
                grow = False
                if name in measured:
                    moves = measured[name]
                    changed = sum(x != y for x, y in zip(original, moves, strict=True))
                    attempt.update(changed=changed, forcing=forcing_count(self.boards, moves))
                    if c.min_change <= changed / c.probes <= c.max_change:
                        admitted[name] = (candidates[name], moves)
                        attempt["status"] = "admitted"
                        continue
                    grow = changed / c.probes < c.min_change
                    attempt["status"] = "too few" if grow else "too many"
                else:
                    attempt["status"] = "drift cap"
                adjusted = resize(sigma, low, high, grow, c.max_sigma)
                if adjusted[0] != sigma:
                    retry[name] = (seed, sign, *adjusted)
            pending = retry
        return log, admitted

    def breed(self, tag, base, anchor, leader, train, style, generation):
        c = self.cfg
        label, parent, original = leader
        prefix = f"{tag}-{style}"
        seeds = np.random.SeedSequence([c.seed, generation, STYLES.index(style)]).spawn(c.pairs)
        log, kids = self.calibrate(prefix, base, parent, original, seeds)
        report = {"parent": label, "parent_sha256": digest(parent), "attempts": log}
        if not kids:
            report["selected"] = label
            return leader, report
        # Preserve direction order on ties, regardless of the number of retries.
        names = [name for name in log if name in kids]
        players = [(name, kids[name][0]) for name in names] + [("anchor", anchor)]
        games = self.match(
            prefix + "-screen", players, [(i, len(names)) for i in range(len(names))], train, c.budget
        )
        table = standings(games, len(players))
        rows = [
            {
                "name": name,
                "score": table[i]["points"] / (2 * len(train)),
                "forcing": log[name][-1]["forcing"],
            }
            for i, name in enumerate(names)
        ]
        winner = select(rows, style, c.style_slack)["name"]
        net, moves = kids[winner]
        report.update(screen=rows, selected=winner, sha256=digest(net))
        return (winner, net, moves), report

    def qualify(self, tag, leaders, anchor, history, lines, row):
        c = self.cfg
        pool = panel(history, anchor, c.history)
        field = {}
        for name, data, _ in leaders.values():
            if data != history[-1][1]:
                field.setdefault(digest(data), (name, data))
        players = list(field.values())
        if not players:
            return "no challenger"
        if len(players) > 1:
            fixtures = list(combinations(range(len(players)), 2))
            games = self.match(tag + "-qualifier", players, fixtures, lines[: c.openings], c.budget)
            scores = [r["points"] for r in standings(games, len(players))]
            row["qualifier"] = {player[0]: score for player, score in zip(players, scores)}
            nominee = players[scores.index(max(scores))]
        else:
            nominee = players[0]
        row.update(nominee=nominee[0], candidate=digest(nominee[1]))
        return self.challenge(
            tag,
            history,
            pool,
            nominee,
            lines[c.openings : -c.guard],
            lines[-c.guard :],
            row,
            c.generations // c.interval,
        )

    def execute(self):
        c = self.cfg
        width = c.openings + c.promotion + c.guard
        count = c.generations * c.openings + (c.generations // c.interval) * width + c.holdout
        base, anchor, lines = self.inputs(count)
        self.probes(lines)
        initial = self.decisions("ancestor", [base])[0]
        history = [("ancestor", base)]
        leaders = {style: ("ancestor", base, initial) for style in STYLES}
        results = []
        offset = 0
        for g in range(1, c.generations + 1):
            tag = f"g{g:03}"
            train = lines[offset : offset + c.openings]
            offset += c.openings
            populations = {}
            row = {"tag": tag, "populations": populations, "incumbent": history[-1][0]}
            for style in STYLES:
                leaders[style], populations[style] = self.breed(
                    tag, base, anchor, leaders[style], train, style, g
                )
            decision = "local only"
            if g % c.interval == 0:
                decision = self.qualify(
                    tag, leaders, anchor, history, lines[offset : offset + width], row
                )
                offset += width
            row.update(decision=decision, champion=history[-1][0])
            self.artifact(tag + "-decision.json", json.dumps(row, indent=2).encode())
            results.append(row)
            if not self.verify:
                fields = []
                for style, pop in populations.items():
                    if "screen" in pop:
                        picked = pop["attempts"][pop["selected"]][-1]
                        fields.append(
                            f"{style}={len(pop['screen'])}/{2 * c.pairs} admitted "
                            f"changed={picked['changed']}/{c.probes} sigma={picked['sigma']:.2%} "
                            f"checks/captures={picked['forcing']}"
                        )
                    else:
                        fields.append(f"{style}=retained")
                if "promotion" in row:
                    result = row["promotion"]
                    fields.append(
                        f"{row['nominee']} score={result['score']:.1%} p={result['p']:.4g} "
                        f"unequal={result['nonzero']}/{c.promotion}"
                    )
                print(tag, *fields, decision, "champion", history[-1][0], flush=True)
        for style, (_, data, _) in leaders.items():
            self.artifact(style + ".bin", data)
        self.finish(history, lines, results)


def main():
    p = parser(__doc__, sigma_help="initial mutation size per policy projection")
    p.set_defaults(version=4, generations=6, pairs=2, sigma=0.01, max_drift=0.12)
    p.add_argument("--interval", type=int, default=3, help="generations between champion challenges")
    p.add_argument("--probes", type=int, default=192, help="fixed decision positions (default 192)")
    p.add_argument(
        "--min-change", type=float, default=0.02, help="minimum fraction of moves changed from parent"
    )
    p.add_argument(
        "--max-change", type=float, default=0.05, help="maximum fraction of moves changed from parent"
    )
    p.add_argument("--max-sigma", type=float, default=0.08, help="maximum step per projection")
    p.add_argument("--retries", type=int, default=4, help="resizing attempts per child")
    p.add_argument(
        "--style-slack",
        type=float,
        default=0.05,
        help="largest score gap allowed for specialist selection",
    )
    c = p.parse_args()
    if not (c.verify or c.resume):
        if not 1 <= c.interval <= c.generations:
            p.error("interval must be between 1 and generations")
        if not (
            c.probes > 0
            and 0 < c.min_change <= c.max_change <= 1
            and any(c.min_change <= n / c.probes <= c.max_change for n in range(1, c.probes + 1))
        ):
            p.error("change range must allow a positive whole number of changed decisions")
        if not (0 < c.sigma <= c.max_sigma <= 1 and c.retries >= 0 and 0 <= c.style_slack <= 1):
            p.error("invalid sigma limits, retries or style slack")
    launch(p, c, Evolution, c.generations // c.interval if c.out else None)


if __name__ == "__main__":
    main()
