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
- `regression/` — known-failure positions and the hard 263-puzzle miss set

## What is next

Lily v3, with Dueling-Q and error heads in Mode C. A 10M-position pilot already solves 968/1,000 puzzles at 400 evals and picks the correct move in the Nf6+ position. V2 stays champion until v3 beats it on puzzles and in games.

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.
