# Lily (LiNN): a sub-1M transformer chess engine

[![Searchless puzzles vs parameter count](docs/img/puzzles.svg)](docs/img/puzzles.svg)

Lily plays chess with a small transformer over the 64 squares. Its headline model, **Lily Flash v4**, has **742,795 parameters (0.74M)** in **917 KiB**, 21% smaller than [Pawn](https://github.com/d3xvn/pawn) (0.94M), and solves **74.34%** of DeepMind's 10,000 puzzles from a single forward pass, with no search. With Mode C search that rises to **96.8%** on a 1,000-puzzle subset (~2,680 Elo). The newer **Lily Flash v5** (740,061 parameters, same 0.74M class) solves **77.99%** searchless and beats Flash v4 by **+51 Elo** in direct searchless matches (pooled 1,000 games); it stays a candidate until its Mode C game gates pass.

To our knowledge, Flash v5 (740,061 parameters) is the smallest non-weight-shared chess transformer to exceed 74% searchless accuracy on that benchmark, and the strongest sub-1M model there by puzzles — though TinyPawn David still leads it by 36 Elo in searchless games.

The champion default, **Lily v2 (3.16M)**, solves **80.4%** of the 10k puzzles searchless and **97.4%** with search, and beats Blunder 8.5.5 by 65.1% at 10+0.1 (~2,770–2,800 Blitz Elo). The larger candidate, **v4-full (2.75M)**, already leads on puzzles (**81.69%** searchless, **116/263** on the hard-miss set) but it stays a candidate until its Mode C game gates pass. See [Numbers](#numbers).

## Play it

- **[Play Lily Flash in your browser](https://colossen.com/work/linn/)** (runs locally on your device).
- **[Lily Flash v4 weights (MIT)](https://huggingface.co/vedant95/lily-v4-flash)**
- **[Lily Flash v5 weights (MIT)](https://huggingface.co/vedant95/lily-v5-flash)**
- **[Default v2 + candidate v4-full weights](https://github.com/Vedant9500/LiNN/releases/tag/nets-2026-12-15)**

`nets/*.bin` is gitignored, so put downloads under `nets/`.

## Run it

```sh
cargo build --release --bin uci
./target/release/uci                              # defaults to champion v2 (3.16M)
./target/release/uci --net=nets/lily_v4_flash.bin # 0.74M Flash v4
./target/release/uci --net=nets/lily_v5_flash.bin # 0.74M Flash v5 (current default v5 Flash)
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

## Numbers

All puzzle scores are on DeepMind's 10,000-puzzle benchmark: exact-sequence match, or any alternative checkmate, with zero lookahead, unless a row says otherwise.

| Net | Params | Searchless (10k) | Mode C @400 | Hard-miss (263) | Speed (1T, B=1) | Elo / games |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Flash v5** | **0.74M** | **77.99%** | — *(Mode C gates pending)* | — | — | **+51 vs Flash v4** searchless (1,000g); −36 vs TinyPawn David |
| **Flash v4** | **0.74M** | 74.34% *(74.51% FP32)* | **96.8%** *(968 / 1,000)* | 90 | **~0.51 ms** (~1,950/s; ~7,100/s @4T) | ≈2,680 *(anchored)* |
| **v2 (champion)** | 3.16M | **80.40%** *(80.6% FP32)* | **97.4%** *(9,737 / 10,000)* | 110–111 | ~1.42 ms (~700/s) | **65.1% vs Blunder 8.5.5**, 10+0.1 (86g) |
| **v3 (experimental)** | 3.16M | 77.73% *(77.8% FP32)* | **97.6%** *(976 / 1,000)* | 25 | ~1.42 ms (~700/s) | ≈2,770 *(anchored)* |
| **v4-full (candidate)** | 2.75M | **81.69%** | **98.1%** *(981 / 1,000)* | **116** | ~1.26 ms (~790/s) | Searchless MLE 2157; Mode C gates pending |

### How Lily compares to other small models

| Model | Params | Searchless (10k) | With search | Notes |
| --- | ---: | ---: | ---: | --- |
| **Lily Flash v5** | **0.74M (740K)** | **77.99%** | gates pending | 917,179-byte INT8; +51 Elo vs Flash v4 (searchless, 1,000g); −36 vs David |
| **Lily Flash v4** | **0.74M (743K)** | **74.34%** *(74.51% FP32)* | **96.8%** *(Mode C @400)* | 917 KiB INT8, ~0.51 ms/eval (1T), ~2,680 Elo |
| [TinyPawn David](https://github.com/Xtardy/tinypawn) | 0.88M | 77.5% *(77.1% INT8)* | none (searchless) | d96 × 8L + line-of-sight/x-ray masks, distilled from Goliath; runs on ESP8266 |
| [Pawn](https://github.com/d3xvn/pawn) | 0.94M (942K) | 74.6% | 95.0% *(PUCT @256)* | 8 layers × dim 96, MLX |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% | none | Geometric Attention Bias reference |
| **Lily v3** | 3.16M | 77.7% *(77.8% FP32)* | **97.6%** *(Mode C @400)* | ~1.42 ms/eval (1T), ≈2,770 Elo |
| **Lily v2 (champion)** | 3.16M | **80.4%** *(80.6% FP32)* | **97.4%** *(Mode C @400)* | ~1.42 ms/eval (1T), 65.1% vs Blunder 8.5.5 |
| **Lily v4-full (candidate)** | 2.75M | **81.69%** | **98.1%** *(Mode C @400)* | dim192 × 8L mlp1.5; searchless SF-ladder MLE 2157; Mode C gates pending |
| [TinyPawn Goliath](https://github.com/Xtardy/tinypawn) | 6.2M | 83.6% *(INT8)* | none (searchless) | d192 × 16L, ESP32-S3; David's distillation teacher |
| [DeepMind Searchless](https://arxiv.org/abs/2402.04494) | 9M | 85.5% | none | Searchless Chess (270M variant ≈ 2895 Lichess Blitz) |

Smaller still, by raw count alone: [Kern 0](https://brimkern.com/kern) (244K, and 69K Nano) reuses a single transformer block 6 times (weight-sharing), and [Maia-1900](https://github.com/CSSLab/maia-chess) (0.87M) targets human move prediction rather than best play. Neither reports a DeepMind 10k searchless score.

So **Lily Flash v5 (0.74M, 77.99%)** is currently the strongest sub-1M model on this puzzle benchmark, ahead of TinyPawn David (0.88M, 77.5%) — though David still leads Flash v5 by 36 Elo in searchless games (pooled 1,000 games, history-aware). **Lily Flash v5 (740,061 parameters)** is the smallest non-weight-shared transformer above 74% known to us.

### Reading the numbers

- **Puzzle counts.** Mode C counts for v3, Flash and v4-full are 1,000-puzzle subsets. v2's is the full 10,000 (978 / 1,000 on that same subset with current kernels). Searchless baselines before the BF16 attention + INT8 head optimizations: Flash 74.56%, v3 77.76%, v2 80.65%.
- **Hard-miss set.** 263 puzzles the champion originally missed, kept as a regression set (`regression/hard-misses263.csv`).
- **Elo anchoring.** v3/Flash Elo comes from a fixed-node Stockfish 19 ladder anchored to the Blunder match; see `docs/v4-flashlite-2026-12-13.md`.
- **Threads and time management.** With `Threads=4` and Smooth TM + smart pruning (see `docs/smooth-tm-smart-pruning-2026-12-14.md`), Flash reaches ~7,100 evals/s and beats baseline 4-thread v3 at equal `10+0.1` wall-clock by **+62.93 ± 30.21 Elo** (100.00% LOS, 240 games, `8moves_v3.pgn`).
- **Searchless ladder.** v4-full's searchless SF-ladder MLE is 2157 (400 games, seed 42; v2 2150, v3 2102, Flash 1973 on the same protocol; see `docs/searchless-elo-2026-12-14.md`). Searchless head-to-head vs v2 is even within noise at 100 games. Flash v5 is not on this SF ladder; its direct searchless match vs Flash v4 is +51 Elo (pooled 1,000 games, seeds 42+43).
- **v5 data audit.** The audit found zero exact puzzle-line matches in the v4 training shards. Mirror augmentation could produce decision positions from 127 puzzles; the effect on v4 results is unknown. The v5 control filters both orientations when eligible; see [docs/v5-tactical-geometry-2026-12-15.md](docs/v5-tactical-geometry-2026-12-15.md#21-reproduce-the-control).

## How it works

[![Lily architecture](docs/img/architecture.svg)](docs/img/architecture.svg)

**The model** is a transformer over the 64 squares with geometric attention bias and a bilinear policy head scoring all 4,096 from-to move pairs. Flash v4 (dim 96 × 7 layers, 6 heads) picks the exact DeepMind solution in 74.3%–74.6% of puzzles from a single forward pass, sub-1M chess intelligence with zero search. Flash v5 (dim 96 × 8 layers, FFN 128, rel-GAB + decoupled `los4_att2` geometry + pe2 masks) reaches 77.99% the same way.

[![How one Lily token is built](docs/img/tokens.svg)](docs/img/tokens.svg)

[![Relative geometric attention bias (rel-GAB)](docs/img/gab.svg)](docs/img/gab.svg)

[![Line-of-sight and attack geometry (los4_att2)](docs/img/los-att.svg)](docs/img/los-att.svg)

**Mode C search** is a persistent, batch-of-one PUCT search. The tree survives across moves (BFS-compacted above 200k nodes), transpositions are linked, and solver proofs propagate with mate distance. It adds shared-tree `Threads` SMP, reuse-aware smooth time management, and `root_mode=1` visit-impossibility smart pruning; the root move is picked by robust-Q with recursive-mean backup.

**Fine-tuned on its own games.** The current Flash v5 was not retrained from scratch: its base net played 50,000 searchless games against itself, Stockfish labelled 366,572 sampled positions, and only the last block + heads were updated (512 steps, half of each batch replay). The checkpoint was picked by the game gate (+51 Elo vs Flash v4; −36 vs David, improved from −56) — a 2,048-step variant overfit self-play style (−119 vs David) despite better self-play metrics.

[![Self-play fine-tune (sp512)](docs/img/selfplay-ft.svg)](docs/img/selfplay-ft.svg)

**The engine is guarded and fast in pure Rust.** `cozy-chess` is ground truth for legality, with explicit repetition and fifty-move handling. Forward passes run on hand-tuned AVX-512 VNNI INT8 and BF16 kernels (~0.51 ms/eval for Flash, ~1.42 ms/eval for v2/v3), with AVX2/scalar fallbacks.

## The nets

- **Flash v4: the 0.74M model.** 742,795 parameters (dim 96 × 7 layers, 6 heads), 917 KiB on disk (~0.89 MB resident). Trained on 150M positions: Stockfish MultiPV plus an action-value slice, puzzles and self-play with exact canonical exclusions. At ~0.51 ms/eval (~1,950/s single-core, ~7,100/s on 4 threads) it solves hard tactics far better than v3 (90 vs 25 on the hard-miss set). Try it: `./target/release/uci --net=nets/lily_v4_flash.bin`. Weights: [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash) (SHA-256 in `nets/lily_v4_flash.bin.sha256`).

- **Flash v5: the current 0.74M model.** 740,061 parameters (dim 96 × 8 layers, FFN 128, rel-GAB + `los4_att2` decoupled geometry + pe2 masks), 917,179 bytes on disk. The 250M+10M b1-recipe base fine-tuned on 50k Stockfish-labelled self-play games (last block + heads, 512 steps); 77.99% searchless and +51 Elo vs Flash v4 in pooled searchless matches. Try it: `./target/release/uci --net=nets/lily_v5_flash.bin`. Weights: [huggingface.co/vedant95/lily-v5-flash](https://huggingface.co/vedant95/lily-v5-flash) (MIT; SHA-256 in `nets/lily_v5_flash.bin.sha256`, see `nets/lily_v5_flash.bin.provenance.txt`). Not the UCI default pending Mode C gates.

- **v4-full (candidate).** 2.75M parameters, dim 192 × 8 layers, mlp 1.5, trained 2026-12-14/15 on 250M positions with the audited Flash recipe (HF MultiPV≥3 + action-value contrast negatives + puzzles/self-play with exact canonical exclusions, negative-aware policy loss; see `docs/v4-flashlite-2026-12-13.md`, `docs/v4-readiness-2026-12-14.md`). Try it: `./target/release/uci --net=nets/lily_v4.bin`. Weights: [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full) (SHA-256 in `nets/lily_v4.bin.sha256`, see `nets/lily_v4.bin.provenance.txt`).

- **v2 (champion, UCI default).** 8-layer, 3.16M-parameter transformer (dim 192 × 8) with geometric attention bias and a bilinear policy head over all 4,096 from-to pairs. Trained in one pass on Stockfish MultiPV evaluations with win-probability targets. Still the strongest Lily net in single-threaded games with search.

- **v3 (experimental).** Same 3.16M size class as v2, with Dueling-Q and error heads built for Mode C. Kept as the reference point the smaller models are measured against.

## Limits and next steps

Two open fronts:

- **Champion gate.** v4-full and Flash v5 must beat v2 in Mode C *games* (fixed-node SF ladder + equal-clock head-to-head), not just puzzles, before either becomes the UCI default.
- **Sub-1M frontier.** Flash v5 now leads sub-1M models on searchless puzzles (77.99% vs TinyPawn David's 77.5%), but David still leads in searchless games by 36 Elo (pooled 1,000 games, history-aware). Closing that gap is the open problem: the v5 geometry pilots and forward-distillation screens are complete ([pilot log](docs/v5-pilots-2026-12-15.md) — distillation failed its puzzle gate at 10M but its students won searchless games, so future variants must be game-gated), and the v6 sequential-history pilot found history tokens help next-move prediction (+0.30pp vs a constant-token control on held-out Lc0 games) but hurt greedy gameplay, so no Rust parity port was justified ([v6 pilot](docs/v6-sequential-history-pilot-2026-12-18.md)).

## Repository layout

| Path | What it is |
| --- | --- |
| `src/pawn_net.rs` | Net loader and forward pass, AVX-512 VNNI INT8 + BF16 kernels |
| `src/fast_search.rs` | Mode C (single & threaded), A, B, AB, and D search, NN cache, mate oracle |
| `src/board.rs` | Guarded board plus repetition history |
| `src/bin/uci.rs` | UCI engine binary, plus `infer`, `puzzles_fast`, `match_fast` |
| `scripts/stockfish_vs_lily.py`, `scripts/webui/` | Live match runner and browser UI |
| `regression/` | Known-failure positions and the hard 263-puzzle miss set |

<details>
<summary>Net files (published weights, provenance, checksums)</summary>

- `nets/lily_v2.bin`: 3.16M champion net, UCI default; gitignored in-repo, published at [huggingface.co/vedant95/lily-v2](https://huggingface.co/vedant95/lily-v2), see `nets/lily_v2.bin.provenance.txt`
- `nets/lily_v3.bin`: 3.16M experimental v3 net, local-only, see `nets/lily_v3.bin.provenance.txt`
- `nets/lily_v4_flash.bin`: 0.74M (742,795-param) Flash v4 net; gitignored locally and published at [huggingface.co/vedant95/lily-v4-flash](https://huggingface.co/vedant95/lily-v4-flash), see `nets/lily_v4_flash.bin.provenance.txt`
- `nets/lily_v5_flash.bin`: 0.74M (740,061-param) Flash v5 net (current default v5 Flash, game-gate anchor); gitignored locally and published at [huggingface.co/vedant95/lily-v5-flash](https://huggingface.co/vedant95/lily-v5-flash), see `nets/lily_v5_flash.bin.provenance.txt`
- `nets/lily_v4.bin`: 2.75M v4-full candidate net; gitignored in-repo, published at [huggingface.co/vedant95/lily-v4-full](https://huggingface.co/vedant95/lily-v4-full), see `nets/lily_v4.bin.provenance.txt`

</details>

Legacy training code and old nets were archived to `/mnt/data/LiNN-Archive-20261210/`. Git history retains everything.

## Credits

- [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn): the small searchless-transformer lineage Lily is measured against.
- DeepMind's 10,000-puzzle benchmark and [Searchless Chess](https://arxiv.org/abs/2402.04494).
- Stockfish: MultiPV training labels, the fixed-node Elo ladder, and the live-play opponent.
- `cozy-chess`: move-generation ground truth.
- Figures in `docs/img/` are generated by `docs/img/make_figures.py` (plain SVG, no dependencies); edit the script, not the SVGs.

License: MIT.
