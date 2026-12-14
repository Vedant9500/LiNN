# Lily (LiNN)

**Lily** is a transformer chess engine built from scratch in Rust and PyTorch on one RTX 4060 laptop. Its compact model, **Lily Flash v4**, has **742,795 parameters (0.74M / 743K)** in **917 KiB** — **21% smaller than [Pawn](https://github.com/d3xvn/pawn) (0.94M / 942K)** — and solves **74.34%** of DeepMind's 10,000 chess puzzles with no search (`74.56%` FP32) and **96.8%** with Mode C search (`~2,680 Elo`). To our knowledge, **Lily Flash v4 (0.74M) is the smallest non-weight-shared chess transformer to exceed 74% searchless accuracy on DeepMind's 10,000-puzzle benchmark.**

The champion default net (**Lily v2**, **3.16M parameters**) solves **80.4%–80.6%** of the DeepMind 10,000 puzzles searchless, **97.4%** with Mode C search, and beats **Blunder 8.5.5** by **65.1%** at 10+0.1 (`~2,770–2,800` Blitz Elo).

**[Play Lily Flash in your browser](https://colossen.com/work/linn/)** (runs locally on your device) · **[Download Flash v4 weights (MIT)](https://huggingface.co/vedant95/lily-v4-flash)**

![DeepMind puzzle results](assets/puzzle-results.svg)

## How Lily compares to other small chess models

Comparison on DeepMind's 10,000-puzzle benchmark (exact-sequence match, or any alternative checkmate, with zero lookahead):

| Model | Parameters | Searchless (DeepMind 10k) | With Search | Notes |
| --- | ---: | ---: | ---: | --- |
| **Lily Flash v4** | **0.74M (743K)** | **74.34%** *(74.56% FP32)* | **96.8%** *(Mode C @400)* | 917 KiB INT8, ~0.51 ms/eval (1T), ~2,680 Elo |
| [Pawn](https://github.com/d3xvn/pawn) | 0.94M (942K) | 74.6% | 95.0% *(PUCT @256)* | 8 layers × dim 96, MLX |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% | — | Geometric Attention Bias reference |
| **Lily v3** | 3.16M | 77.7% *(77.8% FP32)* | **97.6%** *(Mode C @400)* | ~1.42 ms/eval (1T), ≈2,770 Elo |
| **Lily v2 (champion)** | 3.16M | **80.4%** *(80.6% FP32)* | **97.4%** *(Mode C @400)* | ~1.42 ms/eval (1T), 65.1% vs Blunder 8.5.5 |
| [DeepMind Searchless](https://arxiv.org/abs/2402.04494) | 9M | 85.5% | — | Searchless Chess (270M variant ≈ 2895 Lichess Blitz) |

> **What about even smaller models?** By raw parameter count alone, [Kern 0](https://brimkern.com/kern) (244K, and 69K Nano) is smaller because it reuses a single transformer block 6 times (weight-sharing), and [Maia-1900](https://github.com/CSSLab/maia-chess) (0.87M) targets human move prediction rather than best play. Neither reports a DeepMind 10k searchless puzzle score. Among standard non-weight-shared chess transformers benchmarked on DeepMind's 10,000 puzzles, **Lily Flash v4 (0.74M)** is smaller than **Pawn (0.94M)** while matching its >74% searchless accuracy.

## Lily models

| Net | Params | Searchless (10k) | Mode C @400 | Hard-miss set (263) | Eval speed (1T, B=1) | Games / Elo |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Flash v4** | **0.74M** | 74.34% *(7,434 / 10,000)* | **96.8%** *(968 / 1,000)* | 90 | **~0.51 ms** (~1,950/s; ~7,100/s @4T) | ≈2,680 ±85 *(anchored)* |
| **v2 — champion** | 3.16M | **80.40%** *(8,040 / 10,000)* | **97.4%** *(9,737 / 10,000)* | 110–111 | ~1.42 ms (~700/s) | **65.1% vs Blunder 8.5.5** at 10+0.1 (86g) |
| **v3 — experimental** | 3.16M | 77.73% *(7,773 / 10,000)* | **97.6%** *(976 / 1,000)* | 25 | ~1.42 ms (~700/s) | ≈2,770 *(anchored)* |

Mode C counts for v3 and Flash are 1,000-puzzle subsets; v2's is the full 10,000 (978 / 1,000 on the same subset with current kernels). Searchless baseline before BF16 attention + INT8 head optimizations: Flash 74.56%, v3 77.76%, v2 80.65%. The hard-miss set is a held-out regression set of 263 puzzles the champion originally missed. v3/Flash Elo comes from a fixed-node Stockfish 19 ladder anchored to the Blunder match — see `docs/v4-flashlite-2026-12-13.md`. With `Threads=4` and Smooth TM + smart pruning (see `docs/smooth-tm-smart-pruning-2026-12-14.md`), Flash reaches ~7,100 evals/s and beats baseline 4-thread v3 at equal `10+0.1` wall-clock by **`+62.93 ± 30.21` Elo** (`100.00%` LOS, 240 games, `8moves_v3.pgn`).

## The nets

- **Flash v4 — the 0.74M-parameter model.** 742,795 parameters (dim 96 × 7 layers, 6 heads), 917 KiB on disk (~0.89 MB resident in memory). Trained on 150M positions: Stockfish MultiPV plus an action-value slice, decontaminated puzzles and self-play, after a full audit fixed legality, contamination, and loss bugs in the pipeline. At **~0.51 ms/eval** (~1,950 evals/s single-core, **~7,100 evals/s on 4 threads**), it solves hard tactics far better than v3 (90 vs 25 on the hard-miss set) and beats Pawn's parameter count (743K vs 942K) while keeping >74% searchless puzzle accuracy. Try it: `./target/release/uci --net=nets/lily_v4_flash.bin` — weights: [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash) (SHA-256 in `nets/lily_v4_flash.bin.sha256`).
- **v2 — champion (UCI default).** An 8-layer, 3.16M-parameter transformer (dim 192 × 8 layers) over the 64 squares, with geometric attention bias and a bilinear policy head scoring all 4,096 from-to move pairs. Trained in one pass on Stockfish MultiPV evaluations with win-probability targets. Still the strongest Lily net in single-threaded games.
- **v3 — experimental.** Same 3.16M size class as v2, with Dueling-Q and error heads built for Mode C. Kept as the reference point the smaller models are measured against.

## What is unique

- **Sub-1M chess intelligence with zero search.** Even the 0.74M-parameter Flash model picks the exact DeepMind puzzle solution in 74.3%–74.6% of puzzles from a single forward pass.
- **Mode C search.** A persistent, batch-of-one PUCT search (with shared-tree `Threads` SMP, reuse-aware smooth time management, and `root_mode=1` visit-impossibility smart pruning). The tree survives across moves (BFS-compacted above 200k nodes), transpositions are linked, and solver proofs propagate with mate distance. The root move is picked by robust-Q with recursive-mean backup.
- **Guarded and fast in pure Rust.** `cozy-chess` is ground truth for legality, with explicit repetition and fifty-move handling. Forward passes run on hand-tuned AVX-512 VNNI INT8 and BF16 kernels (~0.51 ms/eval for Flash, ~1.42 ms/eval for v2/v3), with AVX2/scalar fallbacks.

![How Lily picks a move](assets/how-it-works.svg)

## Try it

```sh
cargo build --release --bin uci
./target/release/uci                              # defaults to champion v2 (3.16M)
./target/release/uci --net=nets/lily_v4_flash.bin # 0.74M Flash v4
```

Watch Lily play Stockfish live in your browser:

```sh
python3 scripts/stockfish_vs_lily.py   # http://127.0.0.1:8765
```

Measure it yourself:

```sh
./target/release/infer nets/lily_v4_flash.bin --bench
./target/release/infer nets/lily_v2.bin --bench
./target/release/puzzles_fast nets/lily_v4_flash.bin <puzzles.csv> --mode=s1
./target/release/puzzles_fast nets/lily_v4_flash.bin <puzzles.csv> --mode=c --fast-budget=400
scripts/fastchess-match.sh <opponent> <name> 50 10+0.1
```

UCI options: `Net`, `Threads` (1–64, default `1`), `Hash`, `Search` (`c` = Mode C, default; `ab` = legacy AB hybrid; `d` = Mode D), `AlwaysEscalate`.

## Layout

- `src/pawn_net.rs` — net loader and forward pass, AVX-512 VNNI INT8 + BF16 kernels
- `src/fast_search.rs` — Mode C (single & threaded), A, B, AB, and D search, NN cache, mate oracle
- `src/board.rs` — guarded board plus repetition history
- `src/bin/uci.rs` — UCI engine binary, plus `infer`, `puzzles_fast`, `match_fast`
- `scripts/stockfish_vs_lily.py`, `scripts/webui/` — live match runner and browser UI
- `nets/lily_v2.bin` — 3.16M champion net, UCI default
- `nets/lily_v3.bin` — 3.16M experimental v3 net, local-only, see `nets/lily_v3.bin.provenance.txt`
- `nets/lily_v4_flash.bin` — 0.74M (742,795-param) Flash v4 net; gitignored locally and published at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), see `nets/lily_v4_flash.bin.provenance.txt`
- `regression/` — known-failure positions and the hard 263-puzzle miss set

## What is next

Close the Flash gap: at 0.74M parameters it already solves >74% of DeepMind puzzles searchless, hits ~2,680 Elo single-threaded (~2,770+ at 4 threads), and solves hard tactics far better than the 3.16M v3 — the next models (v5/v6) chase v2's strength at the same sub-1M parameter budget. V2 stays the single-threaded UCI default until a smaller net beats it in games, not just on puzzles.

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.
