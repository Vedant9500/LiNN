# Lily

A transformer chess engine built from scratch in Rust and PyTorch, on one RTX 4060 laptop. The champion net (v2, 3.16M parameters) solves 80.6% of the DeepMind 10,000 puzzles searchless and 97.4% with its own search, and beats Blunder 8.5.5 by 65.1% at 10+0.1. A 0.74M-parameter model (Flash, v4) gets most of the way there — 74.6% searchless, ~2,680 Elo — at half the eval cost.

![DeepMind puzzle results](assets/puzzle-results.svg)

## Results

| Net | Params | Puzzles, searchless | Puzzles, Mode C @400 | Hard-miss set (263) | Games |
| --- | --- | --- | --- | --- | --- |
| v2 — champion | 3.16M | 80.6% (8,056 / 10,000) | 97.4% (9,737 / 10,000) | 110 | ~2,800 ballpark: 65.1% vs Blunder 8.5.5 at 10+0.1 (86 games) |
| v3 — experimental | 3.16M | 77.8% (7,776 / 10,000) | 97.6% (976 / 1,000) | 25 | ≈2,770 (anchored estimate) |
| Flash v4 | 0.74M | 74.6% (7,456 / 10,000) | 96.5% (965 / 1,000) | 92 | ≈2,680 ±85 (anchored estimate) |

Mode C counts for v3 and Flash are 1,000-puzzle subsets; v2's is the full 10,000. The hard-miss set is a held-out regression set of puzzles the champion originally missed. v3/Flash Elo comes from a fixed-node Stockfish ladder anchored to the Blunder match — see `docs/v4-flashlite-2026-12-13.md`. Against a real engine, that Blunder match is the headline game result, not just the puzzle numbers above.

## The nets

- **v2 — champion (UCI default).** An 8-layer transformer over the 64 squares, with geometric attention bias and a bilinear policy head scoring all 4,096 from-to move pairs. Trained in one pass on Stockfish MultiPV evaluations, with win-probability targets. Still the strongest known Lily net in games.
- **v3 — experimental.** Same size class as v2, with Dueling-Q and error heads built for Mode C. It solves fewer puzzles searchless than v2 and far fewer of the hard-miss set, and was never promoted — kept as the reference point the smaller models are measured against.
- **Flash v4 — the small model.** 742,795 parameters (dim 96 × 7 layers), 917K on disk. Trained on 150M positions: Stockfish MultiPV plus an action-value slice, decontaminated puzzles and self-play, after a full audit fixed legality, contamination, and loss bugs in the pipeline. At ~0.9 ms/eval it searches fast, solves hard tactics better than v3 (92 vs 25 on the hard-miss set), and plays ~90 Elo below v3 at equal clock. Try it: `./target/release/uci --net=nets/lily_v4_flash.bin` — published weights: [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash) (SHA-256 in `nets/lily_v4_flash.bin.sha256`).

## What is unique

- **A net that is already strong with no search.** Even the 0.74M Flash model picks the right move in 74.6% of puzzles from a single forward pass.
- **Mode C search.** A persistent, batch-of-one PUCT search. The tree survives across moves, transpositions are linked, and solver proofs propagate with mate distance. The root move is picked by robust-Q. Its recursive-mean backup flipped the long-standing Nf6+ sacrifice blind spot.
- **Guarded, and fast.** `cozy-chess` is ground truth for legality, with explicit repetition and fifty-move handling. Eval is ~1.9 ms at batch 1 for v2/v3 and ~0.9 ms for Flash, with AVX-512 VNNI INT8 kernels.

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
./target/release/infer nets/lily_v4_flash.bin --bench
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
- `nets/lily_v4_flash.bin` — 0.74M-parameter Flash net (~2,680 Elo); gitignored locally but published at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), see `nets/lily_v4_flash.bin.provenance.txt`
- `regression/` — known-failure positions and the hard 263-puzzle miss set

## What is next

Close the Flash gap: at 0.74M parameters it already plays ~2,680-Elo chess and solves hard tactics better than the 3.16M v3 — the next models (v5/v6) chase the remaining ~90 Elo to v3 without giving the speed back. V2 stays champion until a smaller net beats it in games, not just on puzzles.

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.
