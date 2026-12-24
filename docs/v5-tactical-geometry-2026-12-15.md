# Lily v5 — tactical-geometry attention pack (2026-12-15)

**Status note (2026-12-24):** design/proposal doc. The §7 pilot queue was
executed (see [v5-pilots-2026-12-15.md](v5-pilots-2026-12-15.md)); the
shipped v5 Flash is the Stage-C winner (L8/FFN128 + `los4_att2` decoupled
+ rel-GAB + pe2) scaled to 250M+10M, then fine-tuned (`sp512`) — see
`nets/lily_v5_flash.bin.provenance.txt`. §1 competitor figures are as
measured 2026-12-15; for current David comparisons see README Numbers
(Flash v5 leads on searchless puzzles, trails David by 36 Elo in games).

**The [filtered 10M control](#22-a0-results) is complete.** The unchanged
Flash architecture scored **65.87% INT8** and **66.04% FP32** on DeepMind
10k. Start with T2 in [the pilot queue](#7-pilot-queue). The holdout index,
corrected probes, square-loss switch and EMA metrics are implemented.
The v5 architecture pilots are complete (see
[v5-pilots-2026-12-15.md](v5-pilots-2026-12-15.md)); the forward-distillation
screens found no ≥0.8pp gain at 10M.

Goal — close the searchless gap to TinyPawn David while staying at or below
742,795 exported parameters. Preserve Flash v4’s Mode C result of 968/1,000
at 400 evaluations and benchmark against its ~0.52 ms single-thread latency.

Test tactical geometry and distillation separately before combining them.
The available v4-full teacher exports **2,752,620** parameters. A stronger
policy from a larger teacher and a more efficient student architecture may
interact, so neither gain is guaranteed to transfer.

## 1. The competitor, verified

Source: HF `xaviertardy/tinypawn` card + `david-float/config.json` +
repo `train/model.py` / `docs/ARCHITECTURE.md`, fetched 2026-12-15.

| | TinyPawn David | TinyPawn Goliath | Lily Flash v4 | Lily v4-large |
|---|---|---|---|---|
| Params | 880,538 | 6,172,410 | **742,795** stage-1 | 2,752,620 stage-1 |
| Shape | d96 L8 H4 mlp2.0 | d192 L16 H6 | d96 L7 H6 mlp1.5 | d192 L8 H6 mlp1.5 |
| DeepMind 10k searchless | 77.5% fp / 77.1% int8 | 83.7 / 83.6 | 74.51% FP32 / 74.34% INT8 | 81.64% pre-tail / 81.69% tail (int8) |
| Main training | 418M Lichess evals, **distilled from Goliath** | 418M Lichess evals | 150M positions seen, hard SF labels | same shard pool, 250M positions seen |
| Named trick | line-of-sight attention masks | same | — | — |
| Search | none (ESP8266, 2.82 s/move) | none | Mode C: 96.8% @400 (puzzles-1000) | Mode C@400: 981–983/1000 |

David’s [shipped config](https://huggingface.co/xaviertardy/tinypawn/blob/main/david-float/config.json) includes the following settings.

```json
{"dim":96,"layers":8,"unique_blocks":8,"heads":4,"mlp_mult":2.0,
 "rel_gab":true,"los_masks":true,"xray":true,
 "chess_masks":false,"attack_masks":false,"attack_counts":false,
 "pieces_only":false,"value_head":"full","pos":"square",
 "gab_templates":16,"gab_hidden":32}
```

**What David does not ship** (flags exist in their `model.py`, all off):
attack-mask channels, attack-count input embeddings, static chess masks,
pieces-only tokens and looped blocks. Their effect on Flash is unknown.

[TinyPawn’s architecture notes](https://github.com/Xtardy/tinypawn/blob/main/docs/ARCHITECTURE.md)
report David at 77.52% float and 77.07% INT8 and describe queen-only
promotion scoring. Lily Stage-1 scores underpromotions too. Report this
difference alongside comparisons. The card and architecture notes give no
isolated LOS ablation. David has 19% more parameters, another layer, a
wider FFN, relative GAB, LOS/x-ray, more training positions and distillation.
We cannot assign the observed gap to any single difference.

## 2. Phase-0 audit (verified against checkpoints/logs, 2026-12-15)

Answers to the external plan's open questions:

- **Pre-tail teacher checkpoints exist for both runs.** v4-large:
  `/mnt/games/lily_v4flash/runs/v4-main1/{ema_final.pt,main-ema.bin}` (pre-tail)
  and `v4-main1-tail/{ema_final.pt,tail-ema.bin}` (tail). Flash likewise
  (`full1/` + `full1-tail/`). The distill B-vs-C pilot (pre-tail vs tail
  teacher) needs no retraining.
- **Flash used EMA + tail.** WSD schedule: warmup 500, constant LR to 75%
  (`decay_start=109,863/146,484`), linear decay to `lr_min=0.05`; EMA
  (decay 0.995) accumulated over the final-25% decay phase only
  (`train.py`); then a separate 10,000-step cooldown tail (10.24M positions), LR 0.05→0,
  EMA again. Published Flash = **tail EMA**. v4-large used the identical
  pattern (250M + 10M tail).
- **Measured throughput.** Flash main processed 150M positions in
  243.0 min (10.29k positions/s including validation). The median of
  the 292 logged intervals in `full1.log` was 10.69k and the peak was
  11.32k. Compilation, evaluation and EMA work affect wall time. The
  old compiled 10M screen took 18.6 min. Compare new cells with A0
  under matched conditions, including the same logging and guard settings.
- **Head-reallocation lever is dead (two independent reasons).**
  Audited from `full1/final.pt` tensors: train total 749,747 = stage-1
  742,795 + aux/rep heads 6,887 + `mlh_head` 65 (stripped at export).
  Stage-1 breakdown: blocks 90,048 + 6×90,049 = 630,342 (85%), GAB templates 69,632,
  embeddings ~10.2k, and **all v3 heads together only 20,068**
  (`pk_under` 9,312; `v_sf_bins` 4,160; `aq`/`ak` 3,104 ea; `v_wdl` 195;
  `promo_q` 128; `err_head` 65). And every one is consumed by *default*
  Mode C: `use_q_fpu=true` (dueling-Q FPU reads `aq/ak` + `v_anchor` from
  `v_sf_bins`), `err_cpuct_scale=0.5` (`err_hat` modulates c_puct,
  `fast_search.rs:1939`), `v_wdl` overrides the scalar value (`wps_override`
  in `pawn_net.rs`), `pk_under` scores underpromotions in policy and `promo_q`
  supplies promotion offsets to the action-Q gather. Only `mlh_head` (65 params) is dead, and it's already
  stripped. Deleting everything frees <¼ of one block (90,049) and breaks
  default search paths. **Do not spend pilot slots here.** (The one big
  non-block item is the GAB templates tensor — see §4, rel-GAB.)
- **"Scale data to ~250M unique" needs new boards, not a longer schedule.**
  The v4 mix has 150,782,122 unweighted rows (HF-mpv3-110M ×1 + AV-full ×1
  + puzzles ×6 of 56k + selfplay ×2; `full1.log` header, 151,103,100
  effective). v4-large's "250M positions" were rows *seen* ≈1.66 passes over
  that same pool. File sizes do not establish cross-source uniqueness.
  Reaching 250M unique positions needs at least ~100M new boards. SF MultiPV labeling at
  that scale is a CPU project; but a distillation substrate needs **no SF
  labels** (the teacher labels any board), so Lichess-eval boards are the
  cheap expansion path if unique-count matters. No hidden spare pool exists
  on disk (`shards-hf-mpv3-full` is an 8.3G subset of the 17G 110M shards).

### 2.1 Reproduce the control

The v4 prep excluded exact canonical evaluation keys. A second route to
the same input remained open through the file flip in `training/loss.py`
when castle and EP are both zero. Among 150,782,122 raw training rows we
found zero direct hits on the 56,473 keys from all DeepMind puzzle lines,
803 eligible mirror hits, and 1,374 exact matches to HF validation in the
other sources. Of the 803 rows, 317 map to 267 decision positions across
127 puzzles. For example, zero-based row 9807 in the puzzles shard mirrors
to the first decision of `0MJaA`. These are possible exposures. The original
augmentation draws and effect on solves are unknown.

`prep_v2_holdout` collects all validation files before scanning training.
The index protects the complete DeepMind lines, hard263, the blindspot EPD,
the ChessBench test bag and all four validation sets under the same mirror
rule. A separate pass checked the direct and mirrored form of every retained
record against the original holdouts. It found **zero remaining matches**.
Of 12,721 exclusions, 8,285 were direct and 4,436 were mirror-only.

| Source | Raw rows | Excluded | Multiplier |
|---|---:|---:|---:|
| HF MultiPV | 110,000,000 | 9,602 | 1 |
| AV full | 40,686,208 | 3,028 | 1 |
| Puzzles | 56,266 | 7 | 6 |
| Self-play | 39,648 | 84 | 2 |

This leaves 150,769,401 rows and 151,090,260 weighted rows. The CUDA
loader fills excluded slots from the retained tail of each shard, then
uses complete 128-row chunks as before (151,084,928 weighted rows per
pass). The CPU fallback filters before shuffling. Source shards stay
unchanged. This split protects training against holdouts, without
deduplicating training rows across different providers.

Run from the repository root. Use the local test EPD only as an exclusion
list. The equipment-specific paths below refer to the existing dataset.

```bash
BASE=/mnt/games/lily_v4flash
DATA="$BASE/shards-hf-mpv3-110m,$BASE/shards-av-full,$BASE/shards-puzzles-v4clean*6,$BASE/shards-selfplay-v4clean*2"
PZ=/mnt/games/linn-trackb/data/puzzles.csv
V5=/mnt/games/lily_v5flash
OUT="$V5/runs/a0-10m"
INDEX="$V5/holdout-v1.json"
mkdir -p "$V5/runs"
```

The local index already exists. To rebuild it after any input changes,
choose a new `INDEX` path and run the following once.

```bash
cargo build --release --locked --bin prep_v2_holdout
target/release/prep_v2_holdout --data "$DATA" --out "$INDEX" \
    --puzzles "$PZ,regression/hard-misses263.csv" \
    --epd /mnt/data/lily/blindspots.epd \
    --bag /mnt/games/lily_v3/chessbench/test_action_value.bag
```

Pass `--holdout-index` in **every v5 training run**. Apply the same
holdouts before mining or generating teacher targets. Rebuild the index
for each new shard mix. Legacy runs without this flag retain their old
split. The trainer checks paths, sizes and mtimes,
records the index SHA-256 and arguments in checkpoints, and rejects a
different index on resume. For the local control the digest is
`571b96cefba741bb1c3026c5f82c4b79785feeae552bf8c9e3c7c560baa7e397`.

For a repeat, set `OUT` to a fresh directory. To rescore the existing
control, skip the training block. The historical `ab10m-h6`
65.14% was the final uncompiled Python evaluation. On the old data,
`ab10m-h6compile/ema_final.pt` scored 65.38% FP32 and 65.39% INT8 in
Rust. Use the clean A0 below for pilot comparisons.

```bash
mkdir "$OUT" && python -u training/train.py --data "$DATA" --holdout-index "$INDEX" \
    --out "$OUT" --positions 10000000 --seed 0 --compile --batch 1024 \
    --dim 96 --layers 7 --heads 6 --mlp-mult 1.5 --pol-include-negs \
    --w-neg-pol 0.2 --neg-pol-min-gap 0.12 --neg-pol-max-margin 2.8 \
    --tau-pol 0.25 --sharp-alpha 1.0 --w-v-scalar 0.5 --w-mlh 0.05 \
    --muon-lr 0.012 --adam-lr 3e-3 --lr-min 0.05 --thermal-guard \
    --eval-every 4000 --puzzles "$PZ" --puzzle-limit 2000 2>&1 | tee "$OUT/train.log"
```

Evaluate the EMA using the same Rust binary and legal move set. The
trainer’s Python puzzle line uses 4,096 slots and omits underpromotions.
PAWN1 alone still allows runtime quantization and BF16 attention.

```bash
cargo build --release --locked --bin puzzles_fast
python training/export.py "$OUT/ema_final.pt" "$OUT/fp.bin" --stage1
python training/export.py "$OUT/ema_final.pt" "$OUT/int8.bin" --stage1 --int8
LINN_NO_INT8=1 LINN_NO_BF16=1 target/release/puzzles_fast "$OUT/fp.bin" "$PZ" \
    --mode=s1 --workers=4 --misses-out="$OUT/fp-misses.csv"
target/release/puzzles_fast "$OUT/int8.bin" "$PZ" \
    --mode=s1 --workers=4 --misses-out="$OUT/int8-misses.csv"
```

### 2.2 A0 results

Use the **Stage-1 EMA INT8 score of 6,587/10,000** as the reference
for 10M policy screens. Report FP32 alongside it. For T1 use the EMA
validation losses below (§15.1). The local run is
`/mnt/games/lily_v5flash/runs/a0-10m/`. Both exports have 742,795
parameters. The older log label `stripped=722,727` describes Stage 0.

| Rust s1, seed 0 | Solved | Accuracy | Paired comparison file |
|---|---:|---:|---|
| FP32, PAWN1 with INT8 and BF16 disabled | 6,604 | 66.04% | `fp-misses.csv` |
| INT8, PAWN2 with default kernels | 6,587 | 65.87% | `int8-misses.csv` |

The INT8 export gained 51 puzzles and lost 68 against FP32. Match
`miss<index>` identifiers only for identical puzzle files in the same
order. Against the historical compiled INT8 run, A0 gained 735 and
lost 687. Filtering changed the chunk permutation and the sampled
positions, so the +0.48 point difference cannot isolate the effect of
excluding holdouts. The Python EMA puzzle score was 65.93%.

| HF validation | Policy loss | Accuracy | SF bins | WDL | Q | Error head |
|---|---:|---:|---:|---:|---:|---:|
| Final raw | 1.8087 | 46.67% | 2.0096 | 0.4577 | 0.4373 | 0.0788 |
| Final EMA | 1.8075 | 46.65% | 2.0060 | 0.4563 | 0.4365 | 0.0783 |

The compiled run completed 9,765 steps × 1,024 = 9,999,360 positions
in 19.1 minutes. The median of all 97 logged 100-step intervals was
9,751 positions/s and the peak was 10,109. Including compilation,
validation and puzzle checks, the trainer averaged about 8,725 positions/s
with zero thermal pauses. Budget roughly 19 minutes for another A0 on
this host, plus export and Rust evaluation. Use the same interval length
and evaluation schedule when measuring the cost of a feature.

## 3. Tier 1 — tactical-geometry pack (the proposal)

Compute ray and attack channels **inside forward from the augmented board**
and reuse them across blocks. I1 uses the four masks already stored in
the shard, with the same mirror applied to masks and boards. At inference
recompute those masks from the live board (§11.6).

The pilot adds fixed maps to the learned GAB bias on the square submatrix.
Use a separate zero-initialized projection from the 32-dimensional
board vector for the first test. The coupled variant grows `mix` to
`heads × (gab_templates + n_channels)` and normalizes all coefficients
together. Compare it as a separate change (§3.4).

Our encoding is token-identical to TinyPawn's (STM-canonical: own PNBRQK =
1–6, opp = 7–12, black-to-move flipped `sq^56`, always "up the board"), so
their mask code ports near-verbatim. Reference implementations to port
(`train/model.py` in Xtardy/tinypawn): `build_rays`, `los_masks`,
`build_leaper_masks`, `attack_matrix`.

### 3.1 LOS and x-ray channels (four standard, two optional)

For each ordered pair (i,j) on a common ray (orthogonal or diagonal), let
n = pieces strictly between i and j (occupancy only). Channels:

| ch | condition |
|---|---|
| 0 | orthogonal, n = 0 (clear ray, first blocker included) |
| 1 | diagonal, n = 0 |
| 2 | orthogonal, n = 1 (x-ray through one piece) |
| 3 | diagonal, n = 1 |
| 4 | orthogonal, n ≥ 2 |
| 5 | diagonal, n ≥ 2 |

Use channels 0–3 as in David. Reserve channels 4–5 for a separate ablation.
Computation (their trick): rays table `(64,8,7)`; occupancy gathered along
rays `(B,64,8,7)`, `before = cumsum − self` gives n per target; indexed
assignment into `(64,65)` then slice `:64`. Symmetric, zero params.

The hypothesis is that giving every block the exact blocker count category
for each ray frees capacity for other tactics. David uses these channels,
but the gain on Flash still needs a controlled comparison.

### 3.2 Attack-mask channels (2) — not in David

`att[i,j] = 1` iff the piece on i attacks j under its own move rules
(sliders stop at first piece, included), built as
`los_orth·[i∈{R,Q}] + los_diag·[i∈{B,Q}] + leapers·[type matches]`
with leaper channels for knight / king / own-pawn-capture / opp-pawn-capture
(pawn directions are canonical-frame constants — static tables).
Use `att` for attacks and `attᵀ` for attacked-by. Include geometric attacks
by pinned pieces. Legal mobility requires a separate check. The optional
king-ray channel (§5.1) marks the line itself.

### 3.3 Attack-count input embeddings (1,536 params) — not in David

Per square j: `n_own = Σ_i own(i)·att[i,j]`, `n_opp = Σ_i opp(i)·att[i,j]`,
clamped 0–7, embedded with two tables `Embedding(8,d)` and added to the
input embedding alongside piece/square/castle/ep. This puts SEE-adjacent
facts (hanging pieces: own piece with `n_opp>0, n_own=0`; king-zone pressure;
defended vs undefended) in the residual stream from layer 0, for both
policy and all value/Q heads. Cost at d96: 2·8·96 = 1,536 params.

### 3.4 Pack cost and integration constraints

- For the coupled variant each added channel costs `(32+1)×6 + 2 = 200`
  parameters per block, including the two shared LayerNorm affine terms.
  LOS4 and both attack directions add 8,400 over seven blocks. The separate
  linear projection adds 8,316 instead. The original eight-channel proposal
  plus two count tables adds 12,736 with joint normalization.
- Extending `norm2` changes the original channels’ mean and variance even
  when the extra rows start at zero. Test baseline parity with the separate
  projection, preserving existing tensors and their initialization.
- Bias applies to the 64×64 square submatrix only; think tokens get zero
  fixed-channel bias (pad as today). Both attention paths (Triton hd32 and
  SDPA hd16) consume the summed bias unchanged — cast to Q dtype as today.
- INT8: channels are *computed*, not stored; the enlarged `gab.mix.weight`
  is a `blocks.*` 2D tensor and quantizes per-row under the existing rule.
- Rust (`pawn_net.rs`): compute channels **once per forward** from the
  `(B,64)` board tokens (ray walks: 64×8×7 steps + attack matrix; trivial
  vs matmuls), reuse across all blocks with per-block coefficients.
  Encode map identity, order and normalization with explicit metadata or
  versioned tensor names. Six maps can mean LOS6 or LOS4 plus two attacks.
  Validate shapes and reject unknown combinations. For legacy weights
  without geometry tensors, check bit-identical scores on v2/v3/Flash.
- Python parity gate (required before any pilot is trusted): mask tensors
  from Python vs Rust equal on random boards; mirrored-board property
  (`masks(mirror(b)) == mirror(masks(b))`); end-to-end logit parity
  Python↔Rust on a fixed checkpoint through the existing test harness.
- Training-speed gate: mask computation must cost ≤15% pos/s at batch 1024
  (measure in smoke; the indexed-assignment trick is bandwidth-bound).

## 4. Tier 2 — rel-GAB funds the pack (and more)

Our templates Linear is `16 → 4096` (65,536 + 4,096 bias = 69,632).
Relative GAB (David's): `16 → 225` (15×15 relative offsets `dr,dc ∈ [−7,7]`),
bias gathered by a static `(64,64)` rel-index table: **3,825 params,
frees 65,807.** Absolute-square bias information is still available via the
square embedding and the board-pooled GAB coefficients; David's results are
evidence rel loses little at this scale (not proof for our recipe — pilot).

These proposed Stage-1 totals assume coupled normalization unless noted.
The first block has one fewer parameter because it lacks `vr_logit`.
Count all exported tensors again after implementation.

| Configuration | Parameters | Space under 742,795 |
|---|---:|---:|
| Flash L7, absolute GAB | 742,795 | 0 |
| L7 absolute, LOS4 + attack2 | 751,195 | −8,400 |
| L7 relative, LOS4 + attack2 | 685,388 | 57,407 |
| L8 relative, FFN 120, LOS4 + attack2 | 721,341 | 21,454 |
| Same + shared T1 + one-block T2 | 739,797 | 2,998 |
| Same + I1 full (four binary tables) | 740,565 | 2,230 |
| Original S, L7 relative, eight maps + counts | 689,724 | 53,071 |
| Original M, S with FFN 168 | 738,108 | 4,687 |
| Original B, S with an eighth block | 781,373 | −38,578 |

A separate linear projection without fixed-channel LayerNorm saves another
12 parameters per block for six maps. Check runtime separately. Fitting
the parameter cap does not guarantee Flash latency.

For relative GAB the template projection emits 225 values per head and bias construction
gathers via rel table. Touches the AVX512/VNNI templates kernel
(`templates_t`/`templates_q` layouts in `pawn_net.rs`). Verify the Rust
gather against the Python implementation before scoring P4.

## 5. Tier 3 — extensions beyond the TinyPawn menu

5.1 **King-ray pin/skewer channels (2ch, ~+2.8k mix params).** Xray-1
masks further masked to pairs where one endpoint is a king (own-king line,
opp-king line). `att` cannot express "piece between slider and king"
because the pinned piece blocks the attack edge; this channel marks the
king line with one intervening piece. An actual pin also requires
the appropriate enemy slider and friendly blocker. ~5 lines on top of §3 machinery,
both sides. Defer until the six-map pack shows a gain.

5.2 **In-check evasion channel (1ch).** When the STM king is in check by a
slider, squares on the ray between checker and king, plus the checker
square, as a broadcast bias channel. Puzzles over-represent in-check /
forcing positions, so this may show a puzzle-metric effect larger than its
game effect — read it on both (§7 gates games too).

5.3 **Ray-mixing stem (deferred).** Pre-attention aggregation of tokens
along rays before block 0. The expensive version of §3.1; only if Tier 1
shows ray information is valuable and bias channels saturate.

## 6. Parked (second wave, not v5 scope)

- **Full-stack looping with step embeddings** (David uses distinct blocks):
  fewer unique blocks × more passes. Compare at *equal compute*, not equal
  positions — a looped×2 pilot doubles train time per position.
- **Deep supervision**: policy/value heads applied at intermediate blocks
  during training only; zero inference cost. Moderate refactor of
  `model.forward`.
- **Pieces-only tokens**: skip empty squares in attention. Real inference
  speedup potential in middlegame, but a variable-length rewrite of the
  Rust forward — speed lever, not accuracy; revisit only if eval
  throughput binds Mode C.
- **Ternary/BitNet blocks**: deployment is already INT8; accuracy risk at
  our scale, no claim to chase.

## 7. Pilot queue

This is the active sequence for Flash. Keep the data, index, seed, optimizer,
schedule, export and evaluator in §2.1 fixed. Capture the exact arguments
and index digest for each run. Match the number of positions and training
schedule to the control, report compute cost and save per-puzzle misses.
The architecture variants beyond A0 need implementation.

| Stage | Change | Primary decision |
|---|---|---|
| A0, 10M | Unmodified Flash, compiled, filtered data | [Complete](#22-a0-results) · 65.87% INT8, 66.04% FP32 |
| T2, 10M | Last-block attention skip, forward and reverse, centered | Rust s1 on 10k, Q loss, no unstable gradients |
| I1, 10M | No masks, pinned + escape, all four masks, each with square BCE on/off | Isolate input benefit and cost of copying the input |
| I4, 10M | Absolute, king-relative, both | Reuse A0 for absolute only |
| T1, 10M | Shared think concat | EMA value, Q and error, then Mode C if promising |
| P1/P2, 10M | LOS4, then LOS4 + attack2, decoupled first | Measure the incremental benefit, then compare joint normalization |
| P4, 10M then 40M | Relative versus absolute GAB on the same candidate | Confirm loss ≤0.3 points at 40M before spending the savings |
| B, 40M | Fresh matched control versus combined winner | ≥0.8 points on 10k and no supported Mode C or game regression |
| C | L8 with FFN 120 versus funded L7 | Compare under the parameter and throughput limits |

Reuse A0 for the no-mask, square-BCE-on cell. Use `--no-aux-sq` to
disable only the square BCE. Keep the global flag and reply supervision
and their schedule identical. Optional follow-ups include counts with or
without least-valuable-attacker flags, king zones, passed pawns, wider
heads and looping. Keep distillation separate through the first decision.

**Evidence.** Compare gains and losses on the same puzzles. Use a paired
interval or McNemar test and repeat borderline wins with a second seed.
The historical compiled EMA recovered 728 and lost 678 against uncompiled
EMA in INT8, a +0.50 point difference with a rough paired 95% interval
of ±0.73 points. That interval excludes seed variance. Ten-million runs
are screens. Reserve independent positions and games to confirm decisions
after repeated selection on the public 10k.

**Release gates.** Report Stage-1 FP32 and INT8 separately, Mode C at
400 on puzzles-1000 and hard263, the fixed-node SF ladder, searchless
and equal-clock Mode C matches against Flash, single-thread latency,
training throughput and exact exported parameters. Enforce the 742,795
cap for a Flash release. Compare with a current, matched baseline.
Do not ship on an improvement in hard263 alone.

## 8. Distillation experiments

A geometry student can learn from a teacher without geometry features.
Keep the first geometry and distillation runs separate for attribution.

- Distill pilot design (from external plan, endorsed with corrections):
  A hard-label control vs B distill-from-v4-pre-tail vs C distill-from-
  v4-tail (soft policy over legal moves + WDL + action-Q), same 40–60M
  slice. Both teacher checkpoints exist. On 10k the tail recovers 134
  and loses 129 puzzles relative to pre-tail. The 100-game searchless files
  scored 50% pre-tail and 44% tail against v2, and 51% and 60% against v3.
  The −42 Elo figure is the tail result against v2. These comparisons
  do not establish a direct pre-tail versus tail winner.
- Implement teacher labeling separately. Share decontaminated boards
  and legal move indices across arms, generate distinct targets for each
  checkpoint, and preserve the exact teacher identifier. Enumerate legal
  moves including castling and underpromotions before selecting top-k.
  A factorized policy alone cannot tell which moves are legal.
- For truncated labels, store the retained mass and define whether the
  residual is a separate target or whether both distributions are
  renormalized on the same support. Compare the choice against dense legal
  targets on a sample. Mask padding, mirror move indices alongside the
  board, and keep WDL and Q in the side-to-move frame. Hard-label loss
  terms need explicit masks on unlabeled boards. The current trainer
  handles supervised SF labels only.
- Compare B and C independently with A. If neither reaches +0.8 points,
  check temperature, legal support and label format before scaling. Use
  David’s precision-matched published scores from §1 when reporting results.

## 9. Risks and honest unknowns

- LOS/x-ray gains are unmeasured. Pooled features may already encode
  enough blocker information to leave little room for improvement.
  Budget each cell separately, including compilation and evaluation.
- Attack counts could interact with mirror augmentation or INT8 mix
  quantization unexpectedly — parity + int8-drop gates catch both.
- Rel-GAB may cost absolute-square bias (center control, king zones) that
  square embeddings only partly replace. P4 is gated at −0.3pt tolerance
  precisely because the 65.8k saving is worth a small loss.
- The Mode C puzzle results are near saturation. Flash improved hard263
  over v3 but scored −89±43 Elo in a historical fixed-budget comparison.
  Later four-thread clock results used different time management. Measure
  strength in games on the same search build and time control.

## 10. Sources

- TinyPawn HF card + David config: https://huggingface.co/xaviertardy/tinypawn
- TinyPawn code (model flags, LOS/xray/attack implementations, GAB):
  https://github.com/Xtardy/tinypawn (`train/model.py`, `docs/ARCHITECTURE.md`)
- Lily Flash provenance + param counts: `nets/lily_v4_flash.bin.provenance.txt`,
  `docs/v4-flashlite-2026-12-13.md` (historical H3/H6 comparison and full-run logs)
- v4-large gates (81.69/81.64, Mode C 981/983, hard263 116, separate matches against v2/v3):
  local EMA files under `/mnt/games/lily_v4flash/runs/{v4-main1,v4-main1-tail}/`
  and `/tmp/opencode/v4{main,tail}EMA-vs-v{2,3}-searchless.jsonl` on the audit machine.
- External v5 plan (2026-12-15, user-supplied): distillation-first lever
  ranking, pilot-then-full-run structure, kill criteria — adopted in §7–8
  with the two corrections in §2.

## 11. Addendum: external survey — SF, Lc0, KataGo, GM cognition (2026-12-15)

Follow-up survey for "instinct" features: things a searchless tiny net
cannot calculate but can be *told* exactly, cheaply. Design rule that
emerged: **compute new features inside `forward` from board tokens**
(stencils, rays, king offsets — no shard regeneration), except features
already stored in every shard record (the aux masks + halfmove bucket).

### 11.1 Stockfish NNUE feature families

The local Stockfish 19 sources under `src/nnue/features/` suggest three
experiments. Each differs from the corresponding Stockfish feature.

- `HalfKAv2_hm::make_index` combines an oriented piece-square index with
  a king bucket. I4 would instead encode file and rank differences to
  both kings. Compare these offsets with absolute squares and with both.
- `FullThreats` encodes selected attacker and target combinations. For
  example, pawn diagonal threats target knights and rooks in this build.
  I3 splits Lily’s geometric attack map by attacker class. That map
  includes empty destinations and omits the target type.
- `PP_3Wide` indexes pawn pairs alongside the threat features. I5 uses
  a specific pawn-structure predicate. The corrected probe (§12) shows
  that Flash already learns a useful passed-pawn signal in one block.

None of these design choices establishes how much the corresponding
feature would help Lily. Keep I4 in the first round and defer I3 and I5.

### 11.2 Lc0 — input-localization and target lessons

- Two ideas from Lc0’s input format are **castling localized to the rook squares**
  (newer formats mark the actual rook squares holding rights, vs our
  global castle embedding broadcast to all 64 tokens) → candidate I7
  (zero params); **hectoplies plane** (halfmove clock ÷100 as a scalar
  plane) → our `hm_bucket` aux[2] already exists in shards, **but measured
  degenerate**: HF shards are ~100% bucket 0 (mean 0.0/20k sampled; AV and
  puzzles ≈0.02–0.03; only selfplay carries signal, mean 0.2). Rule50
  input is data-blocked on the static shards — deprioritized unless shards
  are regenerated with real clocks.
- Repetition-count planes are global scalars in Lc0; ours must stay
  stateless (Mode C owns repetition in search). Skip.
- Canonicalization transforms (flip/mirror chosen by castling rights) +
  history-stop-early: we already stm-canonicalize and mirror-augment
  (conservatively, castle/ep-free only). No change.
- **Policy targets are MCTS visit fractions**, value targets are
  search+outcome WDL, plus an MLH (moves-left) head. Our SF-MultiPV labels
  are the supervised analog of visit targets. A *Mode C visit* distillation
  variant requires search labels and a separate throughput estimate (§15.4).

### 11.3 KataGo and auxiliary supervision

KataGo’s ownership and score targets in *Accelerating Self-Play Learning
in Go* motivate a question about local supervision. Lily already predicts
four tactical bitboards with square BCE. I1 tests whether supplying them
as inputs helps, and whether predicting those same bits still helps once
the model can copy them. Future value targets at multiple horizons would
require new labels. Keep file mirroring as data augmentation under §2.1.

### 11.4 Candidate moves and pattern recognition

The pattern-recognition work of de Groot and Gobet & Simon motivates
testing features that could help a player select candidate moves quickly.
Examples include checking moves, loose pieces, king escapes and pins.
Treat the analogy as motivation only. A bias toward forcing moves can
also hide a quiet defense. Compare I9 in games and inspect failures where
the correct move had a low prior.

### 11.5 Instinct pack — ranked candidates beyond §3–5

Measured data status (20k-row samples from all four shard sources,
2026-12-15): aux masks populated everywhere — `gives_check` nonzero in
46–70% of rows, `pinned` 14–27%, `unsafe_check` 37–64%, `escape` ~100%.
`hm_bucket` degenerate on static shards (above). `rep_state` nonzero only
in selfplay.

| # | Candidate | Source | Params | Data/eng status | Rust inference cost |
|---|---|---|---|---|---|
| I1 | **Aux masks as inputs**: embed the 4 stored bitboards per square (`gives_check` = squares with a checking legal move; `unsafe_check` = checking-from squares whose landing square is attacked after; `pinned` = absolute pins, both colors; `escape` = king-adjacent squares outside friendly occupancy and current enemy attacks, both kings). Note asymmetry: first pair is STM-relative, second both-colors absolute. | ours (prep already computes); KataGo decomposition logic | ~768 (4×Embedding(2,d)) | **zero data work** — masks in every record; Python: pass `masks_u8` into forward (already unpacked for aux loss); mirror aug already flips them | recompute at encode time via refactored prep helpers from cozy Board (legal-move plays for gives/unsafe_check — measure; gate ≤10% eval-time overhead). `pinned`/`escape` are bitboard-cheap |
| I4 | **King-relative offsets**: per square, factorized (Δrank, Δfile) embeddings to own king and to opp king (15+15 per king) | SF HalfKA king buckets; GM king-safety | ~5,760 (4×15×d) | in-forward from tokens (argmax king codes); mirror-safe (recomputed post-mirror) | trivial (find kings in token array) |
| I2 | **Tiered attack counts**: attacker-class counts (P/N/B/R/Q × own/opp = 10 channels, clamped) projected at input, replacing/augmenting plain counts (§3.3) | SF FullThreats typing; GM exchange instinct ("capture or trap") | ~1,056 (Linear 10→d) | needs att matrix from §3.2 (same machinery) | rides attack-matrix compute |
| I5 | **Passed-pawn flags**: own/opp pawn with no enemy pawn ahead on same+adjacent files (higher ranks for own pawns, lower for opponents); optionally isolated-pawn flag | SFNNv14 opposed pawns, v20 pawn layout | ~384–768 (binary embeddings) | in-forward via cumsum over pawn grids; no shard change | trivial loops over tokens |
| I7 | **Castling localized**: apply castle embedding only at king/rook squares holding rights (rook squares per right), not broadcast to all tokens | Lc0 castling planes | 0 (same table, selective add) | in-forward from boards+castle aux | selective add in token loop, trivial |
| I3 | **Typed attack channels**: §3.2 split by attacker class (6ch) | SF FullThreats | ~+8k mix (7 blocks) | rides §3.2 machinery | rides attack-matrix compute |
| I9 | **Forcing-move search prior** (no retrain): env-gated Mode C prior modulation by move class at expansion (capture/check computed Rust-side from Board) | GM candidate generation | 0 | Rust-only experiment on existing Flash net; gate on matches, never puzzles (Einstellung risk: double-counting policy) | per-expansion flags, ~free |
| I8 | **SEE-at-gather**: static-exchange value per legal move as additive policy/Q term | SF search core; GM capture-vs-trap | ~0 (1–2 learned weights) | **phase-2**: needs legal-move + SEE substrate (Rust distill-label generation); Python-batch SEE is the blocker | cheap in Rust (board present) |
| — | Rule50/halfmove input | Lc0 hectoplies | — | **blocked**: hm_bucket ≈ constant 0 on static shards (measured) | — |

### 11.6 Mask semantics and inference

`pinned_both` detects absolute pins. `king_zone_escape` uses the current
attack map and can include captures. A king move may uncover a slider,
so the mask approximates legal flight squares. Preserve the stored
definition at inference. `gives_check` and `unsafe_check` both flag
**origin** squares. A square can have several checking moves, only one
of which needs an attacked destination for the unsafe bit. Reuse the
Rust prep helpers for live boards. Check the Python puzzle path too,
since it only supplies board and aux tokens today.

## 12. What can a linear probe read?

The original probe subtracted an unflipped pawn grid while the cumulative
sum was still reversed. This changed 28,085 labels among 83,745 own pawns.
The corrected implementation reverses the sum back before subtraction,
matching a direct scan of all higher ranks. The first block is
`model.blocks[0]`. The earlier hook used index 1 and measured two blocks.

Run `python training/probe_tactical.py --seed 0` for the Flash tail EMA.
It fits a linear classifier on all squares of the first 12,288 HF rows
and scores eligible squares in the next 4,096. It captures the actual
input to the first block, its output, and the final normalized features.
Equal scores share a rank. Entries below give ROC AUC / average precision.

| Target and eligible squares | Prevalence | Input | First block | Final |
|---|---:|---:|---:|---:|
| Passed pawn, own pawns | 3.46% | .7524 / .1504 | .8965 / .5371 | .6472 / .1184 |
| Pinned, occupied | 0.73% | .5630 / .0087 | .7160 / .0222 | .6192 / .0157 |
| Gives check, own pieces | 5.62% | .9220 / .4295 | .9430 / .5080 | .9272 / .3880 |
| Unsafe check, own pieces | 4.34% | .9000 / .3717 | .9198 / .3766 | .9081 / .2643 |
| Escape, empty squares adjacent to either king | 77.50% | .6312 / .8423 | .7271 / .8902 | .7547 / .9095 |
| Opponent attacks, all | 47.03% | .8068 / .7897 | .9570 / .9612 | .9533 / .9542 |
| Own attacks, all | 46.89% | .8133 / .7930 | .9557 / .9617 | .9371 / .9229 |

Passed-pawn average precision rises from .1504 to .5371 after one block.
The old 37% prevalence and the conclusion that the net barely improves
on rank and piece identity are withdrawn. Pin detection remains difficult,
which motivates testing I1 with pinned and escape alone. These probes
use one seed and a split of training data. A weak linear readout can
coexist with useful nonlinear information. Only the pilots can show
whether adding any feature helps policy, value or games.

### 12.1 Architecture fit — where each feature belongs

- **Pair facts → attention bias** (LOS, x-ray, attack and king-ray). A
  fixed pair map lets the model access blocker information in one block.
- **Square facts → input embeddings** (masks, counts, passed pawns and
  king-relative offsets). Early blocks can transform these features.
- **Global facts → think tokens.** Phase and material are candidates.
- **Zero initialization.** Preserve shared weights, initialize additive
  embeddings or output projections to zero, and check the initial logits.
  Do not zero both factors of a multiplicative injection. Coupled LayerNorm
  and replacing an existing embedding change the starting function.
- **GAB coefficient bottleneck:** mix predicts `heads×(16+n_ch)` coeffs
  from a 32-dim `z`. At n_ch=8 (optional pack) that's 144 outputs from 32
  dims per block — workable; at n_ch≥20 (typed attack + king-ray + …) coeff
  prediction noise grows and `norm2` (over templates+channels jointly)
  dilutes learned-template coefficients. Alternative for fixed channels:
  **static per-head scalars** (board-independent, `n_ch×heads` params per
  block, no mix involvement) — one pilot cell to compare board-dependent
  (TinyPawn) vs static.
- **Attention paths:** bias addition is path-identical for Triton (hd32,
  v4/H3) and SDPA (hd16, Flash H6; compiled training hides its cost).
  Mask computation is once per forward, einsum per block. Gate: ≤15%
  pos/s training overhead, ≤10% Rust eval overhead (legal-move plays for
  `gives_check`/`unsafe_check` recompute is the only non-trivial cost;
  pinned/escape/attack/LOS are bitboard/token-cheap).
- **Rank-32 pair bottleneck:** `pq·pk` and `aq·ak` are rank-32 bilinear
  forms. Even perfect pair bias in the backbone must pass pair decisions
  through a 32-dim dot product at the head. `policy_dim` 32→48 costs
  7,760 exported parameters including `pk_under`. Widening Q too adds
  another 3,168 for `aq`, `ak` and `promo_q`.

### 12.2 Flash vs full model

| | Flash (d96 L7 H6 hd16) | v4-large (d192 L8 H6 hd32) |
|---|---|---|
| Pinned linear AUC, first block → final | .7160 → .6192 | corrected probe pending |
| Feature gain at equal data | unmeasured | unmeasured |
| Estimated 40M training time before evaluation | 67–69 min at 9.7–10k positions/s | ~1.7 h at 6.6k positions/s |
| GAB templates share | 69,632 = 9.4% (rel-GAB matters) | 2.5% (rel-GAB minor) |
| Mask recompute overhead in Rust | ~fixed µs vs 0.52 ms eval — gate ≤10% | same µs vs 1.26 ms — negligible |
| Role in v5 | **the product** — pilot here | teacher (featureless OK); one confirmation pilot only if a future full run is planned |

### 12.3 Interactions: merge, duplicate, oppose

**Merge (shared machinery, complementary homes — stack freely):**
LOS + attack + king-ray channels (one rays/attack computation feeds all);
attack counts derived free once the attack matrix exists; masks-as-inputs
(square home) + LOS/attack bias (pair home) — same board, different
questions, no duplication.

**Duplicate (same fact, two channels — factorial-test, don't stack blind):**
Pinned inputs (I1) and one-blocker king rays (§5.1) overlap. Only the
pin mask checks the attacker and blocker types and colors.
`gives_check` mask (I1) vs in-check evasion channel (§5.2): related but
different players' perspective; evasion channel is about the *defender*.
Absolute square embedding vs king-relative offsets (I4): overlapping
position codes — cell {square only} × {king-rel only} × {both} required;
"both" may just slow learning (double-described position).

**Oppose / mutual harm (design around):**
- **Auxiliary supervision.** I1 can make some square labels trivial to
  copy. Test the three input subsets with and without square supervision
  (§7). Keep flag and reply supervision in every cell.
- **Many fixed channels vs norm2 + 32-dim mix bottleneck** (§12.1): cap
  Tier-1 at 8 channels until the static-scalar variant is compared.
- **Count embeddings at random init** can dominate piece embeddings early
  (counts take ~half the squares' signal). Zero-init gating (§12.1) removes
  this failure mode by construction.
- **Hard attention restriction** (masking out non-LOS pairs) would fight
  GAB's learned global bias and think-token communication — soft additive
  bias only, as designed.
- **Puzzle-metric traps:** forcing-move features (I9, evasion channel) can
  raise puzzle accuracy while degrading game play (prior overconfidence →
  Mode C smart-pruning interactions). Games gates (§7) already cover this;
  I9 additionally gates on h2h only.

### 12.4 Remove / tune-down candidates (things possibly confusing the model now)

Optional 10M comparisons include training-only losses and changes to the
exported model. Benchmark inference again for the latter.
- `aux_sq` loss when masks are inputs (above); also `aux_w` 0.08→0.01
  schedule without masks-in (is the current aux weight pulling capacity?).
- `rep_q/rep_k` reply aux (`w_reply=0.15`, 6,208 train params): helps or
  steals? Ablate off.
- Localize the castle broadcast (I7, zero extra parameters).
- Square embedding (6,144) under king-rel factorial (§12.3).
- Absolute GAB templates under LOS channels: once exact geometry channels
  exist, learned absolute templates may be the redundant component —
  rel-GAB swap (P4) becomes *more* attractive stacked, not less.
- `policy_dim/q_dim` 32→48 widening (+10,928 exported): tests the rank bottleneck (§12.1).
- `v2` scalar head: dead at inference when `v_wdl` present (Rust overrides
  wp), trained at weight 0.5 — 65 params, negligible; leave.
- EP embedding: ep≠∅ in only 0.2% of sampled rows — table is mostly
  undertrained; harmless, leave.

### 12.5 Data audit per feature (measured where noted)

| Feature | Source | Coverage | Mirror | Rust inference |
|---|---|---|---|---|
| aux masks (I1) | stored in every record (rec[64..96]) | all 4 sources; nonzero 14–100% by mask | loss mirror flips masks ✓ | recompute from Board at encode (prep helpers) |
| LOS/xray/attack/kings (Tier1/3) | computed in-forward from tokens | boards everywhere ✓ | recomputed post-mirror ✓ | token loops in forward |
| attack counts / tiered (I2) | from attack matrix in-forward | ✓ | ✓ | ✓ |
| king-relative (I4), passed pawn (I5), castle-local (I7) | in-forward from tokens/aux | castle≠0 in 41% sampled rows | ✓ recomputed | ✓ trivial |
| halfmove/rule50 | aux[2] stored | **degenerate ≈0 static shards** | n/a | board clock ✓ but data-blocked |
| SEE (I8) | not stored; needs legal-move gen | — | — | Rust-only; phase-2 distill substrate |

### 12.6 Decision rule

Use the queue in §7. Test individual features at 10M, then run the
combined winner against a matched 40M control. Track the size and speed
of the combined export even when each feature passes on its own.

## 13. Previously parked variants revisited: think-concat + layer-0 threats

Both were specified in earlier sessions (`v4-readiness-2026-12-14.md` §
"Still off in the base recipe", `v4-flashlite-2026-12-13.md` §4,
`v4-3300-research-and-blueprint.md` B1) and **not** counted in §11–12 of
this doc. Corrected here.

### 13.1 Layer-0 pin-aware threat inputs — counted, but adopt the original definitions

The proposed inputs are pin-masked attacker and defender counts,
a comparison for hanging pieces, and Chebyshev-distance ≤2 zones around
both kings. I1 already covers pins and some king-adjacent squares. The
two wider zone embeddings add 384 parameters at d96. The checking masks
go beyond those features.

Treat removing every pinned attacker as a heuristic. A pinned slider can
still move along the pin. Keep the raw attack matrix intact, apply masking
only for the counts experiment and test along-pin captures, batteries,
en passant and Chess960 before training. A simple count comparison omits
piece values and recapture sequences.

Pilot counts in the forward pass with parity tests. Reuse prep logic for
the stored masks at inference (§11.6). Evaluate gains independently of
the optional pawn-structure features.

### 13.2 Think-concat — not counted; add as value-head ablation

Current: `xn_th = xn[:,64:].mean(1)` → shared `v1: d→64` → scalar/WDL/err/
SF-bins heads. Motivation (v3 neuron audit, fnd-a9761ea06fcf): think
tokens specialize (t2 reads danger at 0.556 where t0 reads 0.979 on the
same child) and **mean pooling dilutes the wary token**. Readiness design:
concat 4 think tokens → per-head `Linear(4d→64)` for scalar/WDL/err via
the (already Rust-supported) `split_vh` plumbing, no hard-wired register
specialization (supersedes blueprint B1's "role-specialized registers").
Evidence against a big effect: frozen-feature pooling probe in classft1
(fnd-5dbe3260fbe5) was negligible (concat MSE 0.0059 vs mean 0.0063) —
but that probes retrained heads on frozen v3 features for one blindspot
pattern, not a from-scratch training ablation. Readiness gate was a 10M
dim192 ablation + Rust dump parity; for the Flash student use dim96.

Shared concat changes `v1` from 96×64 to 384×64 and adds **18,432**
parameters for Flash or 36,864 for v4-full. A three-projection Flash
export adds 67,712 including biases relative to a single shared
projection. The training-only moves-left projection is stripped.

For an initial parity check concatenate normalized think tokens in token
order. Set the new weight to four copies of the old matrix divided by
four, and copy the bias once. Keep the d-wide mean for `aux_flag`.
Update the Rust loader, pooling and value projection together. Accept
only the supported input shapes and compare scalar, WDL, SF bins, Q
and error outputs with the Python reference. See §15.1 for selection.

### 13.3 Pilot placement

T1 is a standalone value experiment. Compare pin-masked counts and
king-zone membership later, after the pack and input ablations (§7).

## 14. External review adjudication (2026-12-15)

Review by a second model, adjudicated point-by-point against measured
local numbers. Verdicts: **accept** / **partial** / **reject**, with the
doc/pilot changes each causes.

### 14.1 Eligible-square probes

See §12 for the corrected GPU measurements and eligibility definitions.
The earlier all-square and second-block results are superseded.

### 14.2 Pushbacks

1. **Probe class imbalance — ACCEPT.** Use §12 and the 40M decision gate.
2. **David gap.** A 0.8–1.5 point gain from geometry is a planning
   estimate. Neither a gain of that size nor a further gain from
   distillation has been measured on Lily.
3. **Default maps.** Use LOS0–3 plus att and its transpose. Add the
   two deeper screens only in a separate experiment. Compare separate
   and coupled coefficients as specified in §3.4.
4. **Rust tax on gives_check recompute — PARTIAL.** Measure first: gate is
   ≤10% eval overhead using the *existing* prep helpers (single source,
   §13.1). The suggested bitboard ray-intersection shortcut is incomplete
   as stated — discovered checks (moved piece uncovers a slider) and
   knight/pawn check-givers are not king-ray intersections; a correct
   bitboard version must reproduce the prep definition exactly and keep
   parity. Optimize only if the measurement demands it.
5. **Depth budget.** Eight blocks at FFN 120 use 665,095 parameters
   before channel growth. With 46,646 non-block parameters and 9,600
   for six coupled channels the export totals 721,341. The equivalent
   FFN 128 model reaches 739,773 before extra inputs or concat. Use
   `4/3` as a numeric multiplier in code for 128. The literal 1.33
   truncates to 127 at d96. See §4.

### 14.3 Suggestions

- **S1 Attention-to-policy skip — ACCEPT (new pilot T2, high priority).**
  Use the last block’s pre-softmax QK scores with GAB bias. Each
  direction gets separate weights for policy and Q (24 parameters for
  H6, 48 for two tapped blocks). The skip bypasses the 32-dimensional
  head bottleneck. SDPA and Triton do not expose raw scores directly.
  Benchmark recomputing the tapped QK scores against manual attention.
  In Rust, accumulate separate policy and Q contributions from the
  existing scratch before softmax. See §§15.2 and 16.1.
- **S2 LVA / en-prise flags — ACCEPT as I2b, merged into the counts cell.**
  Min-attacker-class per square from the att matrix (masked-min over
  attackers, pin-masked per §13.1) + `attacked_by_lesser` /
  `undefended_attacked` × both colors, zero-init embeddings (~0.4–0.8k).
  Correction to the claim: this is *not* ~90% of SEE (no recapture chain);
  it captures hanging + lesser-attacker facts. It overlaps tiered counts
  (counts-by-class ⊃ LVA implicitly) — pilot cell is {counts} vs
  {counts+LVA flags} vs {LVA flags only}, not a blind stack.
- **S3 Mode C distillation.** Compare a forward-only teacher, search
  labels at 64 evaluations, and selective search on disagreements.
  Use the same mined boards and equal student compute. Build a Rust
  dumper for root visits and Q, measure its throughput, and apply
  the holdouts in §2.1 before mining. See §§15.4 and 16.2.
- **S4 Single-block loop (B3 twice) — ACCEPT as Stage-C cell, ranked below
  the funded distinct 8th block.** +192 params (2-step embedding), +14%
  compute (0.52→0.59 ms). But rel-GAB already funds a *distinct* 8th
  block under cap (§14.2, item 5). A looped block is the fallback if params are
  needed for width instead. Cells: (a) 8 distinct mlp1.25 rel-GAB,
  (b) 7 mlp1.5 rel-GAB + B3 loop. David ships no looping (unique=layers).
- **S5 H=4, head dimension 24.** Treat this as a capacity experiment.
  It uses SDPA because the training Triton path requires head dimension
  32. Rust BF16 also requires a multiple of 16, so measure latency
  instead of inferring it from the smaller bias tensor.

### 14.4 Pilot queue

§7 consolidates the proposal and all three review rounds. The 75.5–76.2%
geometry estimate is an untested prior. Measure the distillation gain
separately with the two teachers in §8.

## 15. Review round 2 — pilot-metric corrections (2026-12-15)

Second external review; all three catches accepted and baked into the
pilot specs. Verified against `loss.py`/`model.py` where noted.

### 15.1 T1 (think-concat) must not be screened on searchless policy

Verified: think-concat changes only the pooled vector feeding
`v1 → {scalar val, v_sf_bins, v_wdl, err, mlh}` (+ Q through the
`v_sf_bins` anchor). The policy path (`pq/pk` on square tokens) is
untouched except via trunk gradients, so `puzzles_fast s1` (pure policy
argmax) can false-negative a real value-side win. **T1 screening metrics:**
use `ema_val_vsf` and `ema_val_vwdl` as primary metrics, with
`ema_val_err` and `ema_val_q` as diagnostics. The trainer now records
these in `metrics.jsonl` and `ema_final.pt`. Unprefixed `val_*` entries
belong to the raw model. Check Mode C@400 on puzzles-1000 and hard263
if the EMA value metrics improve. Report s1 as a sanity check.

### 15.2 T2 (attention-skip) implementation details

- **Tap A and Aᵀ:** per tapped block, weights = fwd×{policy,Q} +
  rev×{policy,Q} per head = 4·H = 24 params (H=6). Attention direction is
  not symmetric (a head may naturally flow to→from); the transposed tap
  costs one extra weighted add of the same buffer — in Rust the same
  scores loop scatter-adds `w_rev[h]·score[i,j]` into `[j,i]`.
  Use separate zero-initialized forward and reverse weights for policy
  and Q, with centered scores as in §16.1.
- **Where to add the skip.** Add the policy term after scaling the dot
  product. Share the square-pair term across the queen and underpromotion
  slots while retaining their distinct base logits. For Q, add the skip
  to the scaled bilinear `r` before `eps_adv − softplus(−r)`. This preserves
  the dueling upper bound. Test all 4,288 policy slots, legal gathers,
  padded Q slots, both colors, castling and promotions in Python and Rust.
- **Row-centering (adopted over the reviewer's monitor-only suggestion):**
  attention logits are invariant to per-row constants `c[i]` (softmax over
  keys), but the global (from,to) policy softmax is not — raw taps inject
  uncontrolled row offsets scaled by QK/bias magnitudes. Center each
  tapped head's logits over the 64 square keys (`A − mean_j A`) before
  the weighted add: removes the nuisance exactly, keeps pair structure.
  The uncentered "urgency prior" variant is noted as an ablation only if
  centered T2 wins. Smoke gate: first-500-step loss curve smoothness vs
  control (grad-norm spikes = reject uncentered, keep centered).

### 15.3 I1 Plan B: pinned+escape subset if Rust latency bites

The first-block AP is .5080 for giving check and .0222 for pins on
their respective eligible sets (§12). Compare I1-full and I1-pe2 via
the §7 ablation. Prefer the pinned and escape subset if it ties the
full version or if computing all four masks costs more than 10%
latency. The subset must pass its own game and latency checks.
The two checking masks require legal move playback under the existing
definition. Include that work in the inference benchmark.

### 15.4 S3 (Mode-C distillation) budget/target fixes

Start with 64 evaluations per board on a sharp subset. At two
million boards that is 128M evaluations. A five-hour estimate assumes
Flash’s measured four-thread rate. A larger teacher needs its own
benchmark. Compare softmax over visited root Q values (initial T of
0.05 in win-probability units) with visit proportions. Try 128 only if
low coverage prevents a useful comparison at 64. Mine using predicted
error, policy entropy or disagreement with the Lichess SF best move.
Confirm a gain over forward labels at equal student compute before scaling.

## 16. Review round 3 — centering order, Q-space, Leela BT evidence (2026-12-15)

Third external review; all three points verified and adopted.

### 16.1 T2: center BEFORE transpose (pinned specification)

For tapped head `h`, square submatrix `A[h] ∈ R^{64×64}` of pre-softmax
logits (keys = first 64 of T=68 scores):

```
A_c[h,i,j] = A[h,i,j] − mean_k A[h,i,k]   # square keys k=0..63
skip = Σ_h (w_fwd[h]·A_c[h] + w_rev[h]·A_c[h]ᵀ)
```

Centering after transposing centers over the wrong axis: the row
nuisance `c[i]` becomes a column offset and survives. Center-then-
transpose removes `c[i]` from both taps (each transposed element carries
its source row's centering with it). Rust: per row `i`, center
`scores[0..64]`, then scatter-add `w_fwd·s` to `[i,j]` and `w_rev·s` to
`[j,i]` in the same loop — **before** `softmax_exp512` overwrites the
scratch in place. Compute the centered difference in a register or
separate buffer. Keep the original scores intact because the four
think keys remain part of the 68-key softmax. Implementation trap: both attention paths
(`attn_head_avx512` packed-row kernel and the scalar fallback) must
accumulate identically; parity-test the skip contribution on both paths.

### 16.2 S3: Q-space verified + entropy-calibrated temperature

Visited root-edge values are win probabilities in [0,1] from the
root player’s perspective. Assert the range on search labels. Sweep
temperature on the pilot slice and compare mean target entropy with
the forward policy. Check for collapsed targets explicitly.

An unvisited root edge has no search-backed sample. In `edge_q_c` its
fallback can be a child estimate or first-play urgency, which may fall
outside the probability range. Export a visit mask and use only visited
edges for the search target. Exclude rows with fewer than two visited
moves from the policy KL. Normalize the student and comparison teacher
on the same support when calibrating entropy. A teacher-filled target
for unvisited moves is a separate arm. Benchmark the actual network
and labeler before committing to a CPU budget.

### 16.3 Leela transformer evidence

The [Lc0 transformer report](https://lczero.org/blog/2024/02/transformer-progress/)
describes small gains from widening the FFN, favorable results for
small attention heads with smolgen and a global board embedding. The
models and self-play training regime differ substantially from Flash.

Use those observations to prioritize a distinct eighth block at FFN
width 120 and keep H6 for the first screen. Measure H4 separately if
needed (§14.3). A low-rank global board embedding remains optional.
Even a shared 832→32→96 projection would cost about 30k parameters,
well beyond the remaining space in the combined example in §4.
