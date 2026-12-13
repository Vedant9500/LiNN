# Lily

A 3.16M-parameter transformer chess engine. Searchless, it solves 80.6% of the DeepMind 10,000 puzzles. With its own search, it solves 97.4%, and beats Blunder 8.5.5 by 65.1% at 10+0.1.

Built from scratch in Rust and PyTorch, on one RTX 4060 laptop.

![DeepMind puzzle results](assets/puzzle-results.svg)

## Results

| Test | Result |
| --- | --- |
| DeepMind puzzles, searchless | 80.6% (8,056 / 10,000) |
| DeepMind puzzles, Mode C, 400 evals | 97.4% (9,737 / 10,000) |
| Blunder 8.5.5, 10+0.1, 86 games | 65.1% (48W / 22L / 16D), about 2,800 CCRL Blitz ballpark |

Against a real engine, that Blunder match is the headline game result, not just the puzzle numbers above.

## Flash: the 0.74M-parameter model (2026-12-13)

`nets/lily_v4_flash.bin` is a much smaller net — 742,795 parameters, 917K on disk — trained on 150M positions (Stockfish MultiPV plus an action-value slice, decontaminated puzzles and self-play). It is not the champion, but it gets most of the way there at a quarter of the size:

| Test | Flash |
| --- | --- |
| DeepMind puzzles, searchless | 74.6% (7,456 / 10,000) |
| DeepMind puzzles, Mode C, 400 evals | 96.5% (965 / 1,000 subset) |
| Hard-miss regression set, Mode C, 400 evals | 92 / 263 (v2: 110, v3: 25) |
| Inference, sequential batch 1 | ~0.9 ms/eval |
| Games, equal clock vs v3 | ~2,680 Elo (±85, anchored estimate) |

That Elo is ~90 below v3 at equal clock (fixed-node Stockfish ladder, flash at double the evals to match move time), so V2 stays champion — Flash wins on speed, size, and hard tactics. Full audit, gates, and method: `docs/v4-flashlite-2026-12-13.md`. Try it: `./target/release/uci --net=nets/lily_v4_flash.bin`

## What is unique

- **A net that is already strong with no search.** An 8-layer transformer over the 64 squares, with geometric attention bias and a bilinear policy head scoring all 4,096 from-to move pairs. Trained in one pass on Stockfish MultiPV evaluations, with win-probability targets.
- **Mode C search.** A persistent, batch-of-one PUCT search. The tree survives across moves, transpositions are linked, and solver proofs propagate with mate distance. The root move is picked by robust-Q. Its recursive-mean backup flipped the long-standing Nf6+ sacrifice blind spot.
- **Guarded, and fast.** `cozy-chess` is ground truth for legality, with explicit repetition and fifty-move handling. Eval is about 1.73 ms at batch 1, with AVX-512 VNNI INT8 kernels.

![How Lily picks a move](assets/how-it-works.svg)

## Try it

```sh
cargo build --release --bin uci
./target/release/uci
```

Watch Lily play Stockfish live in your browser:

```sh
python3 scripts/stockfish_vs_lily.py   # http://127.0.0.1:8765
```

Measure it yourself:

```sh
./target/release/infer nets/lily_v2.bin --bench
./target/release/puzzles_fast nets/lily_v2.bin <puzzles.csv> --mode=c --fast-budget=400
scripts/fastchess-match.sh <opponent> <name> 50 10+0.1
```

UCI options: `Net`, `Hash`, `Search` (`c` = Mode C, default; `ab` = legacy AB hybrid), `AlwaysEscalate`.

## Layout

- `src/pawn_net.rs` — net loader and forward pass, INT8 kernels
- `src/fast_search.rs` — Mode C, A, B, and AB search, NN cache, mate oracle
- `src/board.rs` — guarded board plus repetition history
- `src/bin/uci.rs` — the engine, plus `infer`, `puzzles_fast`, `match_fast`
- `scripts/stockfish_vs_lily.py`, `scripts/webui/` — live match runner and browser UI
- `nets/lily_v2.bin` — champion net, UCI default
- `nets/lily_v3.bin` — experimental v3 net, local-only, see `nets/lily_v3.bin.provenance.txt`
- `nets/lily_v4_flash.bin` — 0.74M-parameter Flash net (~2,680 Elo), local-only, see `nets/lily_v4_flash.bin.provenance.txt`
- `regression/` — known-failure positions and the hard 263-puzzle miss set

## What is next

Close the Flash gap: at 0.74M parameters it already plays ~2,680-Elo chess and solves hard tactics better than the 3.16M v3 — the next models (v5/v6) chase the remaining ~90 Elo to v3 without giving the speed back. V2 stays champion until a smaller net beats it in games, not just on puzzles.

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.
