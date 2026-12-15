# Lily v4 FlashLite (700–750k) — data, config & gates

**Date:** 2026-12-13
**Goal:** smallest honest model in the 700–750k-param band that (a) maximizes
searchless puzzle accuracy for its size and (b) runs fast in Mode C
(~1k NN evals/s single-thread vs v3's ~430). Export format PAWN2 Stage-1
(live `pk_under`/`v_sf_bins`/`v_wdl`/`err`/dueling-Q, aux stripped) — the
proven `lily_v3.bin` path, no new Rust features.

> **2026-12-15 audit note.** The contamination checks below measured
> direct matches. The [v5 audit](v5-tactical-geometry-2026-12-15.md#21-reproduce-the-control)
> also tested eligible file mirrors and validation overlap across sources.
> The historical v4 scores use the original split. Use the v5 holdout
> index and fresh control for new comparisons.

## 1. v3 mistakes this run must not repeat (all re-audited 2026-12-13)

| # | v3 defect | Evidence | flashlite fix |
|---|---|---|---|
| 1 | ChessBench ingested ungrouped: 100% rows `num_pvs=0, v_cp=CP_PAD, reply=PAD` (16.76M rows dead for pol/value) | audit of `shards-cb-v2`; `prep_v2_bag.rs:86` single-move call | `prep_v2_bag.rs` rewritten sort-based FEN grouping, `<2` moves skipped; verified on test bag (61,833 emitted = probe prediction) |
| 2 | 55.5% of HF rows single-PV (no contrast) | audit `shards-hf60m-v2` head: `num_pvs==1` 58.3% | HF re-prepped `--min-pvs 3 --forced-max-legal 3` (91.8% ≥3 PVs) |
| 3 | `wdl_game` inverted in loss | fixed in `loss_v3.py` (committed) | retained; only selfplay slice carries `wdl_game` |
| 4 | Policy loss masked out hard negatives | `loss_v3.py` `l_pol` over `0..num_pvs` only | `--pol-include-negs` + Smooth-L1 neg margin (`w=0.2, gap≥0.12wp, margin≤2.8`) |
| 5 | 6.1M Lichess puzzles unused | — | SF-20k-node labeled slice, capped share, decontaminated |
| 6 | No train-train dedup (0.57% dup boards in HF mpv3) | dup audit | `RecordWriterV2` u64-hash dedup on (boards,castle,ep) + unit test |
| 7 | CB test positions could leak into train slices | — | `--exclude-bag test_action_value.bag` added to parquet prep; all slices exclude puzzles.csv (10k eval) + hard-misses263 + blindspots.epd |

## 2. Key correction to the v4-plan data assumption

The v4-plan assumed grouped ChessBench ≈45% of mix. **Measured: false for
train shards.** `train_av_00000.bag` holds 16,764,154 shuffled
`(fen,move,wp)` samples over 16,460,166 unique FENs (96.4% singletons;
300,143 FENs with ≥2 moves). Moves of one position are scattered across the
2,148 DM shards (1.1 TB total) — grouping needs all of them. The cartesian
bag is DM's *test* bag (62,561 FENs × all legal moves) → kept as held-out
Q-accuracy val (`shards-cbtest-val`), excluded from all train slices.

Substitute gold slice: **HF `Ramora0/chess-av-mates`** — the same DM
action-value labels reorganized per position (`fen, moves[], p_win[]`)
in 812 parquet files (~650k positions each). 10 files downloaded
(822 MB @ ~3.3 MB/s; curl needs `--speed-limit` stall detection — one
transfer hung at 47 MB without it). New `prep_v2_av.rs` → builder packs
top-8 + worst-4. Duplicate moves in source rows deduped in
`build_chessbench_record_v2` (new).

## 3. Dataset (all under `/mnt/games/lily_v4flash/`)

| Slice | Source | Rows | Labels | Audit |
|---|---|---:|---|---|
| `shards-hf-mpv3-110m` | Lichess HF parquet (1.003B lines), min-depth16, mpv≥3 or forced≤3 legal | 110.0M + 200k val | SF dump MultiPV≤5, reply 99.4% | ≥3 PVs 91.2%, `v_cp` PAD 0% (7m21s prep) |
| `shards-av-full` | chess-av-mates files 00000–00063 | ~41.4M + 200k val | SF16 ~50ms/move, all legal moves | num_pvs=8 ~90%, scored 11.2/row, neg tail ~90% |
| `shards-puzzles-v4clean` | Dec `prep_puzzles_v4.py` jsonl (40k puzzles SF≥20k), rebuilt via `prep_v2_jsonl` with canonical exclusions | 56,266 + 263 val | MultiPV5@20k + tempting negs@20k; pre-blunder board only Rating≥2000 | num_pvs≥4 96.5%, neg regret median 0.51wp, contamination 0 |
| `shards-selfplay-v4clean` | `selfplay_blunder.jsonl` rebuilt via `prep_v2_jsonl` with canonical exclusions | 39,648 + 214 val | engine self-play, `wdl_game` (now correctly oriented) | q_mask ~90%, contamination 0 |

Bulk supervision is 99%+ *prelabeled* data (HF deep lines + DM SF16 AV).
Local SF-20k labeling was tried for an expanded 250k-puzzle slice and
**killed by owner decision 2026-12-13**: a model cannot exceed its
labeler's strength, SF@20k judgment caps the slice, and the machine-hours
buy ~0.5%→3% effective mix share. The December slice (sunk cost) stays as
a small tactical garnish; future targeted labeling (DAgger on model
mistakes at 40–100k nodes) is a separate, later round.

Decontamination (every slice): `puzzles.csv` (10k DM-protocol eval) +
`hard-misses263.csv` + `blindspots.epd` (35) + CB test bag FENs, via
`pos_key`; train/val split inside each slice by writer stride.

Mix weights (effective): HF ×1, AV ×1, puzzles ×6, selfplay ×2
→ 151.1M eff rows (full1.log header: unique 150,782,122, eff 151,103,100 —
exact arithmetic). Total seen 150M positions ≈ 1.0 eff pass (HF/AV ~1 epoch,
puzzles ~6 epochs of 56k rows). [Corrected 2026-12-14: an earlier draft of
this line said AV ×3 / 73.5M eff/pass, which was the pre-launch plan, not
the run as launched; see docs/v4-readiness-2026-12-14.md.]

## 4. Model (locked)

`dim=96, layers=7, heads=3 (hd32), mlp_mult=1.5, gab_pool=4, gab_hidden=32,
gab_templates=16, policy_dim=32, q_dim=32, n_think=4`, shared-`vh` heads
(`split_vh=False`), detached dueling anchor (`q_anchor_grad_scale=0`) —
the exact head stack proven by v2/v3/mini96. Param counts (script-verified):
train 738,883 · **Stage-1 export ~731,931** · PAWN2-stripped 711,863.

Heads=3 (not 6) is a measured speed fix: hd16 falls back to SDPA with a
materialized mask (5,080 pos/s uncontended); hd32 takes the Triton fused
attention path (7,900 pos/s, +55%) with identical step-300 val metrics.
Batch 2048 measured *slower* (7,452) — batch stays 1024. Smoke-train
numbers at 4.6k were additionally depressed ~10% by running against
16 SF-labeling workers; full run gets the machine alone.
mini96 (dim96/L6/H6/mlp2.0, killed at 5.8M positions on old HF data)
exports and benches in Rust at 0.98 ms/eval seq vs v3 2.33 ms — flash shape
is Rust-proven at this width/depth class.

Deliberately NOT in v1 flashlite (each is a separate ablation afterwards):
layer-0 pin-masked threat *inputs* (masks stay aux targets only — no new
Rust/Python parity surface), `split_vh`, partial-grad anchor, looped
blocks, Syzygy slice, DAgger self-play round. Rationale: user mandate was
data quality + zero silly bugs; proven-path-only architecture.

## 5. Training (locked)

- `train_v3.py`, batch 1024, Muon 0.012 / AdamW 3e-3, WSD (warmup 500,
  decay last 25%, lr-min 0.05), EMA over decay tail, mirror aug ON.
- Loss: `tau_pol=0.25` (s-space), `sharp_alpha=1.0`, `w_v_scalar=0.5`,
  `--pol-include-negs`, `--w-neg-pol 0.2 --neg-pol-min-gap 0.12
  --neg-pol-max-margin 2.8`, `w_mlh=0.05` (default).
- 120M positions seen ≈ 6–7 h at ~5k pos/s (smoke will confirm rate).

## 6. Gates (in order; do not skip)

1. `cargo test --release --lib prep_v2` — 8/8 (incl. new dedup tests). ✓
2. `training/test_v3.py` — seeded overfit test (was flaky unseeded).
3. Shard audits (this doc §3) for every slice. ✓ HF/AV done.
4. 2M-position smoke → Stage-1 export → `infer --bench` (≤1.15 ms),
   Rust `puzzles_fast s1` @2000 vs Python `puzzle_accuracy` @2000
   (PAWN2-stripped export for exact comparison), UCI Mode C no-crash.
5. Full run → export EMA + final, Stage-1 INT8.
6. Eval: searchless 10k (`puzzles_fast s1`), hard-misses263 @400,
   `match_fast` vs SF node tiers + vs lily_v2/v3 short SPRT before any
   default-net switch.

## 7. Pre-launch audit (2026-12-13, two independent code reviews + dataset deep-audit)

### Fixed before launch (all with regression tests where applicable)
- **Python `loss_v3.py` aux targets were zero for squares 8–63** (bytes shifted
  by `8*byte+j`): aux supervision silently wrong in every run to date.
  Now u64-shift extraction (`aux_mask_targets`) + test.
- **Python `scored_mask` admitted `UNSCORED_NON_PV` slots inside
  `num_scored`** (`q_cp > -32768` includes `-32767`): latent today (builders
  place unscored ≥ `num_scored`), now excluded explicitly + test.
- Rust builders now **drop illegal PV/neg moves** (Chess960 king-takes-rook
  lines from the Lichess dump: ~1 phantom target per 2000 HF rows measured).
- Rust exclusions **fail closed** (panic on unreadable/malformed exclusion
  files; previously returned empty sets silently).
- Rust game-builder hinge slots now Fisher-Yates sampled (was movegen-order
  biased); CB builder emits **no dead singleton rows** after dedup;
  `unsafe_check` mask uses normalized castling destination.
- Rust writer: canonical dedup hash checked **before** val routing and
  inserted for val rows too (canonical twins can no longer split train/val).
- Rust FenAcc group choice now prefers knodes over nominal depth.
- **Canonical-key decontamination** (`--exclude-eval-canonical`): eval
  positions excluded by model-input key (boards+castle+ep), catching
  color-swap twins that absolute `pos_key` misses. Measured before fix:
  33 canonical hits / first 500k HF rows; after rebuild: 0.
- Python export loads `strict=True` + asserts `eps_adv=0.05` (Rust hard-codes
  it); ring-loader prefetch errors now propagate instead of training on
  stale buffers; JSONL numeric fields clamped (no u8 wrap).

### Verified correct (traced both sides)
Underpromotion slot algebra (Python model ↔ loss ↔ Rust gather), s-space
hierarchy, HL-Gauss targets, mirror XOR/LUT, `wdl_game` blend (the v3 fix),
GAB pooling/templates orientation, value-residual blend, token/castle/ep/
flip conventions prep↔Rust↔Python, GELU (exact erf both sides, Rust
approx err ~1e-7), loader weighting/resume determinism, Muon/AdamW split.
Dataset deep-audit (2,000-row canonical reconstructions per slice):
0 illegal scored moves (AV/puzzles/selfplay rebuilds), masks `gives_check`/
`escape`/flags 100% match recomputation, `v_cp == q_cp[0]` always,
reply legality 100%, PV monotonicity 100%, cross-slice board overlap ≤0.04%.

### Accepted risks (documented, not fixed — deliberate)
- Rust leaf `wp` for Stage-1 nets comes from the **`v_wdl` head override**
  (not scalar `v2`, not `v_sf` expectation): parity checks must compare
  against Python `v_wdl` wp. By design (v3 shipped this way).
- AV `mate` column unused: saturated `p_win=1.0` ties mating moves
  (generic-mate s-code); loses mate-distance ordering only.
- Writer dedup is first-wins (a shallow duplicate can block a deeper one;
  measured rate ~0.5%, labels random order — negligible).
- Ring loader drops <128 tail rows per file (≤64/file; 0.003% at 2M-shard
  sizes). `parse_board` drops hm>100 / invalid FENs silently (rare).
- Legacy PAWN2 nets ban underpromotions in Rust (documented intent);
  Stage-1 flash exports `pk_under`, unaffected.
- Extra aux heads vs pawn's minimal 2-loss recipe: gradient-competition
  risk retained knowingly (heads are live Mode-C inputs, not waste);
  minimal-loss ablation is a v4.1 candidate. Pawn's other knobs
  (Muon 0.02 in MLX scaling, wp-space τ=0.02) differ from our proven
  in-tree values (MARSMuon 0.012, s-space τ=0.25) — kept proven values.

## 8. Status

- [x] Shard audits, bag probe, grouping fix, writer dedup, parquet
      `--exclude-bag`, `prep_v2_av.rs`, cargo tests 8/8 → 11/11 + 2/2 bin
- [x] HF slice 110M + AV slice 40.7M rebuilt with all fixes; puzzles/
      selfplay rebuilt clean; contamination 0, illegal moves 0 (all slices)
- [x] Smoke 2M (H6) + Rust parity/bench; H3 speed fix measured
- [x] Smoke2 2M (H3, final mix, aux fix): puz 51.95% Python / 50.95% Rust
      @2000, 7,892 pos/s train, Rust infer 0.65 ms/eval seq (~1,540/s),
      Stage-1 export 731,931 params — all gates green
- [x] 10M A/B (identical data/seed): **H6 65.14% > H3 62.45%** full-10k
      puzzles (+2.7pt, ~5σ; val_pol 1.810 vs 1.839). H6 uncompiled slow
      (36.9 min) from SDPA fallback at hd16.
- [x] `--compile` validated: H6 compiled = 11,100 pos/s (2.2×), quality
      identical (65.11%/65.33% EMA @10M, 18.6 min). Full-run config locks
      to **H6 + compile** (150M ≈ 3.8h). Rust infer: H6 ~1.0 ms vs H3
      0.65 ms — distillation to H3 is the optional post-step if deployment
      speed beats the +2.7pt.
- [x] Full run launched 2026-12-13 on explicit owner go-ahead (option 1):
      H6 + `--compile`, 150M positions, seed 0, log
      `/mnt/games/lily_v4flash/runs/full1.log`, ~10.6k pos/s ⇒ ETA ~4h.
      (First auto-launch was killed by owner directive before this.)
- [x] Full run complete: 150M pos, 243.0 min, puzzles full-10k **74.16%**
      (EMA 74.34%), val_pol 1.6927. Pre-tail backup preserved verbatim in
      `runs/full1-backup-main/` (+ `lily_v4flash_main_ema.bin`, 742,795p).
- [x] LR→0 cooldown tail (owner-requested +10k steps, 0.05→0.0):
      DONE 156,484 steps in 20.8 min, EMA puz@2000 74.42% vs main 74.34%.
      Tail export `runs/full1-tail/lily_v4flash_tail_ema.bin` **wins by a
      nose**: Rust s1 full-10k 7,456 vs 7,433 (+23); hard263 ModeC@400
      92 vs 91; puzzles-1000 ModeC@400 965 vs 966 (tie). Keep tail.
- [x] Rust gates on flash (main/tail ≈ identical; tail numbers above):
      infer seq B=1 **0.88–0.94 ms** (v3/v2 1.89–1.90 ms same session);
      searchless s1 10k **74.3–74.6%** (v3 77.76%, v2 80.65%);
      puzzles-1000 ModeC@400 **966** (v3 976, v2 979);
      hard263 ModeC@400 **91–92/263** (v3 25 — reproduces documented
      base exactly; v2 110). Note legacy `--mode=mcts` numbers
      (flash 78, v3 66, v2 89) are a different searcher — don't quote.
- [x] Elo ladder complete (match_fast ModeC, SF19 fixed nodes, pooled
      n=84 @2500 / n=60 @5000 per net; JSONL in `runs/elo/`):
      equal-clock pairing flash@800 (657 ms/move) vs v3@400 (690–720):
      Δ = **−88.7 Elo at BOTH tiers** (SF2500: .607 vs .720; SF5000:
      .375 vs .500), pooled −89 ±43 (1σ). Anchored on v3 ≈2770±75
      (Blunder n=86): **flash ≈ 2680 ±85 Blitz-equiv (1σ)**. Implied
      SF tier strengths (given that anchor): 2606 @2.5k nodes,
      2770 @5k nodes (~164 Elo/doubling there). Per-eval (flash@400
      vs v3@400, probes n=24): −269±85 @2500, −154±90 @5000 — flash's
      anomalous budget scaling 400→800 (+140–180 Elo in probes, vs
      repo's historical ~30/doubling) is what closes most of the gap
      at equal clock. Threefold rates high but similar across nets
      (raw scores reported; no repetition audit run). **Flash is
      ~90 Elo below v3 at equal clock — not a default-net upgrade on
      strength; its wins are speed/size/tactics (hard263 92 vs 25).**
- [ ] match_fast SPRT / default-net switch — **not yet** (awaiting Elo
      ladder + owner decision; backup binary makes switch reversible)
