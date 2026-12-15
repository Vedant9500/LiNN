# Lily (LiNN)

**Lily** is a transformer chess engine built from scratch in Rust and PyTorch on one RTX 4060 laptop. Its compact model, **Lily Flash v4**, has **742,795 parameters (0.74M / 743K)** in **917 KiB** — **21% smaller than [Pawn](https://github.com/d3xvn/pawn) (0.94M / 942K)** — and solves **74.34%** of DeepMind's 10,000 chess puzzles with no search (`74.51%` FP32) and **96.8%** with Mode C search on a 1,000-puzzle subset (`~2,680 Elo`). To our knowledge, **Lily Flash v4 (0.74M) is the smallest non-weight-shared chess transformer to exceed 74% searchless accuracy on DeepMind's 10,000-puzzle benchmark.**

The champion default net (**Lily v2**, **3.16M parameters**) solves **80.4%–80.6%** of the DeepMind 10,000 puzzles searchless, **97.4%** with Mode C search, and beats **Blunder 8.5.5** by **65.1%** at 10+0.1 (`~2,770–2,800` Blitz Elo).

The newest model, **Lily v4-full** (2,752,620 exported parameters, dim 192 × 8 layers, trained 2026-12-14/15 on the audited Flash data recipe), already exceeds v2 on puzzle metrics — **81.69%** searchless on the full 10k, **116/263** on the hard-miss set — with searchless game strength statistically even with v2/v3. It stays a candidate rather than the default until Mode C game gates (fixed-node and equal-clock matches vs v2/v3) are run.

**[Play Lily Flash in your browser](https://colossen.com/work/linn/)** (runs locally on your device) · **[Download Flash v4 weights (MIT)](https://huggingface.co/vedant95/lily-v4-flash)** · **[Download default v2 + candidate v4-full weights](https://github.com/Vedant9500/LiNN/releases/tag/nets-2026-12-15)** (`nets/*.bin` is gitignored — put downloads under `nets/`)

![DeepMind puzzle results](assets/puzzle-results.svg)

## How Lily compares to other small chess models

Comparison on DeepMind's 10,000-puzzle benchmark (exact-sequence match, or any alternative checkmate, with zero lookahead):

| Model | Parameters | Searchless (DeepMind 10k) | With Search | Notes |
| --- | ---: | ---: | ---: | --- |
| **Lily Flash v4** | **0.74M (743K)** | **74.34%** *(74.51% FP32)* | **96.8%** *(Mode C @400)* | 917 KiB INT8, ~0.51 ms/eval (1T), ~2,680 Elo |
| [TinyPawn David](https://github.com/Xtardy/tinypawn) | 0.88M | 77.5% *(77.1% INT8)* | — *(searchless)* | d96 × 8L + line-of-sight/x-ray attention masks, distilled from Goliath; runs on ESP8266 |
| [Pawn](https://github.com/d3xvn/pawn) | 0.94M (942K) | 74.6% | 95.0% *(PUCT @256)* | 8 layers × dim 96, MLX |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% | — | Geometric Attention Bias reference |
| **Lily v3** | 3.16M | 77.7% *(77.8% FP32)* | **97.6%** *(Mode C @400)* | ~1.42 ms/eval (1T), ≈2,770 Elo |
| **Lily v2 (champion)** | 3.16M | **80.4%** *(80.6% FP32)* | **97.4%** *(Mode C @400)* | ~1.42 ms/eval (1T), 65.1% vs Blunder 8.5.5 |
| **Lily v4-full (candidate)** | 2.75M | **81.69%** | **98.1%** *(Mode C @400)* | dim192 × 8L mlp1.5; searchless SF-ladder MLE 2157; Mode C game gates pending |
| [TinyPawn Goliath](https://github.com/Xtardy/tinypawn) | 6.2M | 83.6% *(INT8)* | — *(searchless)* | d192 × 16L, ESP32-S3; David's distillation teacher |
| [DeepMind Searchless](https://arxiv.org/abs/2402.04494) | 9M | 85.5% | — | Searchless Chess (270M variant ≈ 2895 Lichess Blitz) |

> **What about even smaller models?** By raw parameter count alone, [Kern 0](https://brimkern.com/kern) (244K, and 69K Nano) is smaller because it reuses a single transformer block 6 times (weight-sharing), and [Maia-1900](https://github.com/CSSLab/maia-chess) (0.87M) targets human move prediction rather than best play. Neither reports a DeepMind 10k searchless puzzle score. **TinyPawn David (0.88M, 77.5%)** is currently the strongest sub-1M model on this benchmark, ahead of Pawn (0.94M, 74.6%); **Lily Flash v4 (0.74M)** remains the smallest non-weight-shared transformer above 74%.

## Lily models

| Net | Params | Searchless (10k) | Mode C @400 | Hard-miss set (263) | Eval speed (1T, B=1) | Games / Elo |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Flash v4** | **0.74M** | 74.34% *(7,434 / 10,000)* | **96.8%** *(968 / 1,000)* | 90 | **~0.51 ms** (~1,950/s; ~7,100/s @4T) | ≈2,680 ±85 *(anchored)* |
| **v2 — champion** | 3.16M | **80.40%** *(8,040 / 10,000)* | **97.4%** *(9,737 / 10,000)* | 110–111 | ~1.42 ms (~700/s) | **65.1% vs Blunder 8.5.5** at 10+0.1 (86g) |
| **v3 — experimental** | 3.16M | 77.73% *(7,773 / 10,000)* | **97.6%** *(976 / 1,000)* | 25 | ~1.42 ms (~700/s) | ≈2,770 *(anchored)* |
| **v4-full — candidate** | 2.75M | **81.69%** *(8,169 / 10,000)* | **98.1%** *(981 / 1,000)* | **116** | ~1.26 ms (~790/s) | Searchless MLE 2157 (SF scale); Mode C gates pending |

The [v5 data audit](docs/v5-tactical-geometry-2026-12-15.md#21-reproduce-the-control) found zero exact puzzle-line matches in the v4 training shards. Mirror augmentation could produce decision positions from 127 puzzles. The effect on v4 results is unknown. The v5 control filters both orientations when eligible.

Mode C counts for v3, Flash and v4-full are 1,000-puzzle subsets. V2's is the full 10,000 (978 / 1,000 on the same subset with current kernels). Searchless baseline before BF16 attention + INT8 head optimizations: Flash 74.56%, v3 77.76%, v2 80.65%. The hard-miss set is a regression set of 263 puzzles the champion originally missed. v3/Flash Elo comes from a fixed-node Stockfish 19 ladder anchored to the Blunder match — see `docs/v4-flashlite-2026-12-13.md`. With `Threads=4` and Smooth TM + smart pruning (see `docs/smooth-tm-smart-pruning-2026-12-14.md`), Flash reaches ~7,100 evals/s and beats baseline 4-thread v3 at equal `10+0.1` wall-clock by **`+62.93 ± 30.21` Elo** (`100.00%` LOS, 240 games, `8moves_v3.pgn`). v4-full searchless SF-ladder MLE is 2157 (400 games, seed 42; v2 2150, v3 2102, Flash 1973 on the same protocol — see `docs/searchless-elo-2026-12-14.md`); searchless head-to-head vs v2 is even within noise at 100 games.

## The nets

- **Flash v4 — the 0.74M-parameter model.** 742,795 parameters (dim 96 × 7 layers, 6 heads), 917 KiB on disk (~0.89 MB resident in memory). Trained on 150M positions: Stockfish MultiPV plus an action-value slice, puzzles and self-play with exact canonical exclusions. At **~0.51 ms/eval** (~1,950 evals/s single-core, **~7,100 evals/s on 4 threads**), it solves hard tactics far better than v3 (90 vs 25 on the hard-miss set) and beats Pawn's parameter count (743K vs 942K) while keeping >74% searchless puzzle accuracy. Try it: `./target/release/uci --net=nets/lily_v4_flash.bin` — weights: [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash) (SHA-256 in `nets/lily_v4_flash.bin.sha256`).
- **v4-full — candidate.** The 2.75M-parameter successor uses dim 192 × 8 layers, mlp 1.5, trained on 250M positions with the audited Flash data recipe (HF MultiPV≥3 + action-value contrast negatives + puzzles/self-play with exact canonical exclusions, negative-aware policy loss; see `docs/v4-flashlite-2026-12-13.md`, `docs/v4-readiness-2026-12-14.md`). Best Lily puzzle scores to date (81.69% searchless, 116/263 hard-miss) and searchless games even with v2; awaiting Mode C game gates before any default switch. Try it: `./target/release/uci --net=nets/lily_v4.bin` — weights: [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full) (SHA-256 in `nets/lily_v4.bin.sha256`, see `nets/lily_v4.bin.provenance.txt`).
- **v2 — champion (UCI default).** An 8-layer, 3.16M-parameter transformer (dim 192 × 8 layers) over the 64 squares, with geometric attention bias and a bilinear policy head scoring all 4,096 from-to move pairs. Trained in one pass on Stockfish MultiPV evaluations with win-probability targets. Still the strongest Lily net in single-threaded games with search.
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
./target/release/uci --net=nets/lily_v4.bin       # 2.75M v4-full candidate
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
- `nets/lily_v2.bin` — 3.16M champion net, UCI default; gitignored in-repo, published at [huggingface.co/vedant95/lily-v2](https://huggingface.co/vedant95/lily-v2), see `nets/lily_v2.bin.provenance.txt`
- `nets/lily_v3.bin` — 3.16M experimental v3 net, local-only, see `nets/lily_v3.bin.provenance.txt`
- `nets/lily_v4_flash.bin` — 0.74M (742,795-param) Flash v4 net; gitignored locally and published at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), see `nets/lily_v4_flash.bin.provenance.txt`
- `nets/lily_v4.bin` — 2.75M v4-full candidate net; gitignored in-repo, published at [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full), see `nets/lily_v4.bin.provenance.txt`
- `regression/` — known-failure positions and the hard 263-puzzle miss set

## What is next

Two open fronts. **Champion gate:** v4-full must beat v2 in Mode C *games* (fixed-node SF ladder + equal-clock head-to-head), not just puzzles, before it becomes the UCI default. **Sub-1M frontier:** TinyPawn David (0.88M, 77.5%) now leads Flash (0.74M, 74.34%). David uses line-of-sight and x-ray masks, more data, and distillation from Goliath. The [v5 Flash pilots](docs/v5-tactical-geometry-2026-12-15.md#7-pilot-queue) will test geometry and distillation separately.

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.
