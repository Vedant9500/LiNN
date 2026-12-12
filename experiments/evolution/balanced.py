"""Sample paired starts after 10–12 full moves, screened by Stockfish."""

import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.engine

from evolve import arena


def evaluate(engine, lines, nodes):
    for line in lines:
        board = chess.Board()
        for move in line["moves"]:
            board.push_uci(move)
        # Reset search history for each position, independent of worker assignment.
        info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
        line["white_cp"] = info["score"].white().score()


def balanced_book(cfg, count):
    rng = random.Random(cfg.seed)
    path = Path(cfg.stockfish).resolve()
    seen = set()
    accepted = []
    workers = min(cfg.workers, count)
    with ExitStack() as stack:
        engines = []
        for _ in range(workers):
            sf = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(path), cwd=path.parent))
            sf.configure({"Threads": 1})
            engines.append(sf)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        # Keep the sampling order regardless of which engine finishes first.
        limit = max(256, 50 * count)
        sampled = 0
        while sampled < limit:
            size = min(512, limit - sampled, max(16, 2 * (count - len(accepted))))
            draws = [[rng.random() for _ in range(2 * rng.randint(10, 12))] for _ in range(size)]
            sampled += size
            lines = []
            for line in arena([cfg.base], cfg.workers, draws=draws):
                if line and line["hash"] not in seen:
                    seen.add(line["hash"])
                    lines.append(line)
            jobs = [
                pool.submit(evaluate, engine, lines[i::workers], cfg.sf_nodes)
                for i, engine in enumerate(engines)
            ]
            for job in jobs:
                job.result()
            for line in lines:
                cp = line["white_cp"]
                if cp is not None and abs(cp) <= cfg.max_cp:
                    accepted.append(line)
                    if len(accepted) == count:
                        return accepted
            if size == 512:
                print(f"Balanced openings {len(accepted)}/{count} after {sampled} draws", flush=True)
    raise RuntimeError(
        f"Only {len(accepted)}/{count} balanced openings after {sampled} draws. Try a larger --max-cp."
    )
