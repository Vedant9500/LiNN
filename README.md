# Lily (LiNN)

[![Searchless puzzles vs parameter count](docs/img/puzzles.svg)](docs/img/puzzles.svg)

Lily is a chess engine I built in Rust and PyTorch and trained on one RTX 4060 laptop. The net reads the board as a transformer over the 64 squares. Its headline model, Lily Flash v4, has 742,795 parameters (0.74M) in 917 KiB, 21% smaller than [Pawn](https://github.com/d3xvn/pawn) (0.94M), and it solves 74.34% of DeepMind's 10,000 puzzles from a single forward pass with no search. With Mode C search that goes up to 96.8% on a 1,000-puzzle subset, roughly 2,680 Elo.

As far as I know Flash is the smallest chess transformer that is not weight-shared to get over 74% searchless on that benchmark.

The default net is still the older Lily v2 (3.16M). It solves 80.4% of the 10k puzzles searchless and 97.4% with search, and it beats Blunder 8.5.5 by 65.1% at 10+0.1 (about 2,770-2,800 Blitz Elo). The newest net, v4-full (2.75M), is ahead of v2 on puzzles at 81.69% searchless and 116/263 on the hard-miss set, but it has not passed the Mode C game gates yet, so I have not made it the default. Numbers are under [Numbers](#numbers) below.

## Play it

You can play Flash in your browser at [colossen.com/work/linn](https://colossen.com/work/linn/), where it runs locally on your device. The Flash weights are MIT-licensed on [Hugging Face](https://huggingface.co/vedant95/lily-v4-flash), and the v2 default plus the v4-full candidate are in the [nets-2026-12-15 release](https://github.com/Vedant9500/LiNN/releases/tag/nets-2026-12-15). Downloads go under `nets/`, since `nets/*.bin` is gitignored.

## Run it

Build the UCI binary with:

```sh
cargo build --release --bin uci
./target/release/uci                              # defaults to champion v2 (3.16M)
./target/release/uci --net=nets/lily_v4_flash.bin # 0.74M Flash v4
./target/release/uci --net=nets/lily_v4.bin       # 2.75M v4-full candidate
```

There is also a small runner that plays Lily against Stockfish in the browser:

```sh
python3 scripts/stockfish_vs_lily.py   # http://127.0.0.1:8765
```

And the commands I use for timing and puzzle runs:

```sh
./target/release/infer nets/lily_v4_flash.bin --bench
./target/release/infer nets/lily_v2.bin --bench
./target/release/puzzles_fast nets/lily_v4_flash.bin <puzzles.csv> --mode=s1
./target/release/puzzles_fast nets/lily_v4_flash.bin <puzzles.csv> --mode=c --fast-budget=400
scripts/fastchess-match.sh <opponent> <name> 50 10+0.1
```

The UCI options are `Net`, `Threads` (1-64, default `1`), `Hash`, `Search` (`c` for Mode C, the default, `ab` for the legacy AB hybrid, `d` for Mode D) and `AlwaysEscalate`.

## Numbers

Puzzle scores use DeepMind's 10,000-puzzle benchmark. A puzzle counts only if the whole solution line matches exactly, or the move is another checkmate, and the searchless rows use zero lookahead.

| Net | Params | Searchless (10k) | Mode C @400 | Hard-miss (263) | Speed (1T, B=1) | Elo / games |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Flash v4** | **0.74M** | 74.34% *(74.51% FP32)* | **96.8%** *(968 / 1,000)* | 90 | **~0.51 ms** (~1,950/s; ~7,100/s @4T) | ≈2,680 *(anchored)* |
| **v2 (champion)** | 3.16M | **80.40%** *(80.6% FP32)* | **97.4%** *(9,737 / 10,000)* | 110–111 | ~1.42 ms (~700/s) | **65.1% vs Blunder 8.5.5**, 10+0.1 (86g) |
| **v3 (experimental)** | 3.16M | 77.73% *(77.8% FP32)* | **97.6%** *(976 / 1,000)* | 25 | ~1.42 ms (~700/s) | ≈2,770 *(anchored)* |
| **v4-full (candidate)** | 2.75M | **81.69%** | **98.1%** *(981 / 1,000)* | **116** | ~1.26 ms (~790/s) | Searchless MLE 2157; Mode C gates pending |

### How Lily compares to other small models

| Model | Params | Searchless (10k) | With search | Notes |
| --- | ---: | ---: | ---: | --- |
| **Lily Flash v4** | **0.74M (743K)** | **74.34%** *(74.51% FP32)* | **96.8%** *(Mode C @400)* | 917 KiB INT8, ~0.51 ms/eval (1T), ~2,680 Elo |
| [TinyPawn David](https://github.com/Xtardy/tinypawn) | 0.88M | 77.5% *(77.1% INT8)* | none | d96 × 8L + line-of-sight/x-ray masks, distilled from Goliath; runs on ESP8266 |
| [Pawn](https://github.com/d3xvn/pawn) | 0.94M (942K) | 74.6% | 95.0% *(PUCT @256)* | 8 layers × dim 96, MLX |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% | none | Geometric Attention Bias reference |
| **Lily v3** | 3.16M | 77.7% *(77.8% FP32)* | **97.6%** *(Mode C @400)* | ~1.42 ms/eval (1T), ≈2,770 Elo |
| **Lily v2 (champion)** | 3.16M | **80.4%** *(80.6% FP32)* | **97.4%** *(Mode C @400)* | ~1.42 ms/eval (1T), 65.1% vs Blunder 8.5.5 |
| **Lily v4-full (candidate)** | 2.75M | **81.69%** | **98.1%** *(Mode C @400)* | dim192 × 8L mlp1.5; searchless SF-ladder MLE 2157; Mode C gates pending |
| [TinyPawn Goliath](https://github.com/Xtardy/tinypawn) | 6.2M | 83.6% *(INT8)* | none | d192 × 16L, ESP32-S3; David's distillation teacher |
| [DeepMind Searchless](https://arxiv.org/abs/2402.04494) | 9M | 85.5% | none | Searchless Chess (270M variant ≈ 2895 Lichess Blitz) |

There are smaller nets by raw count. Kern 0 (244K, and 69K for Nano) [reuses one transformer block six times](https://brimkern.com/kern), so it is weight-shared, and [Maia-1900](https://github.com/CSSLab/maia-chess) (0.87M) predicts human moves instead of playing the best one. Neither of them reports a DeepMind 10k searchless score. On that benchmark David (0.88M, 77.5%) is the strongest model under 1M parameters right now, ahead of Pawn (0.94M, 74.6%).

A few things about these counts are easy to misread. The Mode C numbers for Flash, v3 and v4-full come from 1,000-puzzle subsets, while v2's 97.4% is the full 10,000 (it gets 978/1,000 on the same subset with the current kernels). The hard-miss column is a fixed regression set of 263 puzzles that the champion originally missed (`regression/hard-misses263.csv`). Searchless scores before the BF16 attention and INT8 head work were Flash 74.56%, v3 77.76% and v2 80.65%, in case you want the pre-optimization baselines.

The Elo figures for Flash and v3 are anchored, not absolute. They come from a fixed-node Stockfish 19 ladder tied to the Blunder match, which is written up in `docs/v4-flashlite-2026-12-13.md`. With `Threads=4` plus Smooth TM and smart pruning (`docs/smooth-tm-smart-pruning-2026-12-14.md`), Flash runs at about 7,100 evals/s and beat a 4-thread v3 baseline by +62.93 ± 30.21 Elo at equal 10+0.1 clock (100.00% LOS, 240 games, `8moves_v3.pgn`). On the searchless Stockfish ladder (400 games, seed 42) the MLEs were v4-full 2157, v2 2150, v3 2102 and Flash 1973, from `docs/searchless-elo-2026-12-14.md`; a 100-game searchless head-to-head between v4-full and v2 was even, inside noise.

One audit worth knowing about: the [v5 data audit](docs/v5-tactical-geometry-2026-12-15.md#21-reproduce-the-control) found zero exact puzzle-line matches in the v4 training shards, although mirror augmentation could in principle produce decision positions from 127 puzzles. I don't know what effect that has on the v4 numbers. The v5 control filters both orientations.

## How it works

[![Lily architecture](docs/img/architecture.svg)](docs/img/architecture.svg)

The net is a transformer over the 64 squares. Attention gets a geometric bias term (next figure), the policy side is a bilinear head that scores all 4,096 from-to pairs, and there are value heads on top. Flash is dim 96 with 7 layers and 6 heads. From a single forward pass it finds the exact DeepMind solution in 74.3% to 74.6% of puzzles, so most of the tactics I care about are already in the net before any search runs.

[![How one Lily token is built](docs/img/tokens.svg)](docs/img/tokens.svg)

Each square token is a sum of learned vectors for the piece on that square and for the square itself, with the castling and en-passant code broadcast to all 64 tokens. Empty squares still get a token. A few extra think tokens are appended before the blocks, and the value side reads those.

[![Geometric attention bias](docs/img/gab.svg)](docs/img/gab.svg)

The geometric attention bias (GAB) is a learned bias for every pair of squares, mixed per head from a pooled summary of the board and added to the attention logits. In Flash the templates are about 9% of the Stage-1 parameters (69,632 of 742,795), which is why the v5 rel-GAB pilot in `docs/v5-tactical-geometry-2026-12-15.md` is aimed at them first. The shading in the figure is a schematic, not measured bias values.

Mode C is the search I actually use in games. It is a persistent, batch-of-one PUCT search where the tree carries over from move to move instead of starting empty each time. Transpositions are linked, solver proofs propagate with mate distance, and the tree gets compacted above 200k nodes. On top of that there is shared-tree `Threads` SMP, the reuse-aware smooth time management, and `root_mode=1` visit-impossibility pruning at the root. The move played is the robust-Q winner under recursive-mean backup.

[![Mode C persistent tree](docs/img/mode-c.svg)](docs/img/mode-c.svg)

Legality comes from `cozy-chess`, with repetition and fifty-move rules handled explicitly in `src/board.rs`. The forward pass is pure Rust with AVX-512 INT8 (VNNI) and BF16 kernels where the CPU supports them, and AVX2 or scalar fallbacks where it doesn't. That is most of the speed story: Flash costs about 0.51 ms per eval and v2/v3 about 1.42 ms.

[![Lily speed-ups](docs/img/speed.svg)](docs/img/speed.svg)

## The nets

Flash v4 is the small one: 742,795 parameters (dim 96, 7 layers, 6 heads) in 917 KiB on disk, about 0.89 MB resident. I trained it on 150M positions made of Stockfish MultiPV plus an action-value slice, puzzles and self-play, with exact canonical exclusions so puzzle positions do not leak in. It is the fastest net here at about 0.51 ms per eval (roughly 1,950/s on one core, 7,100/s on four threads) and it is much better than v3 on hard tactics (90 against 25 on the hard-miss set). You run it with `./target/release/uci --net=nets/lily_v4_flash.bin`. The weights are at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), and `nets/lily_v4_flash.bin.sha256` has the checksum.

v4-full is the candidate successor. It is bigger (2,752,620 parameters, dim 192 × 8 layers, mlp 1.5) and trained on 250M positions in December 2026 with the audited version of the Flash recipe: HF MultiPV≥3 plus action-value contrast negatives, puzzles and self-play with exact canonical exclusions, and a negative-aware policy loss (see `docs/v4-flashlite-2026-12-13.md` and `docs/v4-readiness-2026-12-14.md`). Its puzzle numbers are the best of any Lily net so far and its searchless games are level with v2, but the Mode C game gates have not been run yet. Try `./target/release/uci --net=nets/lily_v4.bin`; weights are at [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full) with a checksum in `nets/lily_v4.bin.sha256` and details in `nets/lily_v4.bin.provenance.txt`.

The other two are the 3.16M nets. v2 is the default and still the strongest of my nets in single-threaded games with search; it is dim 192 × 8 with geometric attention bias and a bilinear policy head over all 4,096 from-to pairs, trained in one pass on Stockfish MultiPV with win-probability targets. v3 is the same size, kept around as an experimental reference because its Dueling-Q and error heads were built for Mode C, and it is what the smaller nets get measured against.

## Limits

v4-full does not become the default on puzzle scores alone. It still has to beat v2 in Mode C games, meaning a fixed-node Stockfish ladder and an equal-clock head-to-head, before I switch.

At the sub-1M end, TinyPawn David (0.88M, 77.5%) now leads Flash (0.74M, 74.34%). David has line-of-sight and x-ray masks, more training data, and distillation from Goliath behind it. The [v5 Flash pilots](docs/v5-tactical-geometry-2026-12-15.md#7-pilot-queue) test the geometry and distillation pieces separately, so at least that gap should get easier to attribute than it is today.

## Repository layout

The loader and forward pass are in `src/pawn_net.rs`, the searches (Mode C single and threaded, plus the older A, B, AB and D modes, the NN cache and the mate oracle) in `src/fast_search.rs`, and the guarded board with repetition history in `src/board.rs`. The binaries live in `src/bin/uci.rs` and alongside it (`infer`, `puzzles_fast`, `match_fast`), `scripts/stockfish_vs_lily.py` with `scripts/webui/` runs the live Stockfish matches in the browser, and `regression/` holds the known-failure positions and the 263-puzzle hard-miss set.

The nets themselves are not in git. `nets/lily_v2.bin` (3.16M, the UCI default) is published at [huggingface.co/vedant95/lily-v2](https://huggingface.co/vedant95/lily-v2) and `nets/lily_v4_flash.bin` (742,795 parameters) at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), while `nets/lily_v4.bin` (2.75M candidate) is at [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full). `nets/lily_v3.bin` is local only. Each one has a `provenance.txt` next to it in `nets/` saying where it came from. Old training code and nets were archived to `/mnt/data/LiNN-Archive-20261210/`, and git history has the rest.

## Credits

- [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn): the small searchless-transformer lineage Lily is measured against.
- DeepMind's 10,000-puzzle benchmark and [Searchless Chess](https://arxiv.org/abs/2402.04494).
- Stockfish: MultiPV training labels, the fixed-node Elo ladder, and the live-play opponent.
- `cozy-chess`: move-generation ground truth.
- Figures in `docs/img/` come from `docs/img/make_figures.py` (plain SVG, no dependencies). Edit the script, not the SVGs.

License: MIT.
