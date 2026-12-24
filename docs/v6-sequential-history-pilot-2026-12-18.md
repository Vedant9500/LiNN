# V6 sequential-history pilot — design + verification brief (2026-12-18, post-review revision)

**Purpose.** Test whether giving the PAWN transformer attention over the last
12 played moves (history tokens) improves next-move prediction and searchless
gameplay, training on *sequential game data* (Lc0 self-play games) instead of
static per-position rows.

**Hypothesis (revised after review).** The teacher is Lc0's MCTS search: its
policy targets were produced by a network whose inputs include a history
stack (previous positions + repetition counters), so targets *can* carry
history-dependent signal beyond the board alone — primarily repetition-state
decisions (the board input carries neither repetition counts nor halfmove
clock; both are degenerate in our static shards). The pilot measures whether
a history-token student can represent teacher decisions a board-only twin
cannot, and whether that transfers to games. Literature history gains
(+1.4pp Chessformer, +5.2pp Otter) are for human-move prediction; transfer
to a search-teacher target is the open question here.

**Arms (all identical except history input; same seed/order/data):**

| Arm | Tokens | Purpose |
|---|---|---|
| K=0 | 68 | Baseline (no history) |
| K=12 constant | 80 | Extra capacity / padding-info control (placeholder a2a3 in real slots) |
| K=12 real | 80 | Actual move-history benefit |
| K=4 real | 72 | Cheaper history (verifier: 93% of repetition opportunities covered at 4 plies vs 98.8% at 12) |

**Decision rule.** Primary: paired held-out legal-gather accuracy with
**game-level bootstrap CI** (rows within a game are correlated; row-level
McNemar overstates confidence). Secondary: Python searchless games with
paired openings (same opening, colors reversed), Elo CI by resampling
opening pairs. 500 games ≈ ±22 Elo (95%) — too wide for a −10 margin, so
the gate uses 1,000 games and compares the CI lower bound to the margin.
Metrics are reported separately (accuracy gate ≠ match gate), plus an
exploratory repetition slice (§5). Promotion to Rust parity requires
accuracy CI excluding 0 **and** match lower bound ≥ −10.

**Status:** external review completed 2026-12-18 (findings in
`target/v6-review/report.md`, probe scripts `check.py`/`bench.py`); all
critical/high findings fixed and regression-verified (§7). **Pilot run
2026-12-18: complete — see §10.** Headline: real history improves held-out
teacher agreement vs both controls, but dummy-constant tokens dominate
Python greedy games; history-on-own-moves feedback appears harmful in play.

---

## 1. Data source: Lc0 self-play training archives

- **Origin:** `https://storage.lczero.org/files/training_data/test91/`
  (hourly tars ~30–54MB). 44 latest tars downloaded (2.0GB). Many hourly
  tars are 10KB placeholders (pruned) — conversion skips <1MB files.
  Yield measured on a 15MB probe prefix: **71,502 positions / 604 games
  (~118 plies/game, ≈4,800 positions/MB)**.
- **Labels — Lc0, not Stockfish (corrected after review).** The
  `lc0-rescorer` tool (built from `LeelaChessZero/lc0`, meson
  `-Drescorer=true`) serializes Lc0's own `best_idx`/`best_q` from the
  training chunks into Stockfish NNUE *file format*; it performs **no
  Stockfish inference** in this conversion mode. Independent verification
  matched the full score sequence of 602 complete chunks (71,412 positions):
  every converted score matches the converter's Q transform of Lc0 `best_q`,
  every result matches `result_q`; played move ≠ best move on 28,234 rows
  (39.5%). Zero-visit rows can fall back to the played move upstream (none
  in the probe). Use complete archives (not tar prefixes) for training data.
- **Value target calibration:** prep converts `score` to win-prob via pawn's
  `cp_to_wp`, which differs from Lc0's native expected score `(best_q+1)/2`
  by 0.0084 mean abs — a deliberate, documented calibration choice (shared
  by all arms); native-Q preservation is a follow-up (§9).
- **Rescorer build note (external):** upstream lc0 aborts with
  `FAILED TO LOAD SYZYGY` without tablebases. Local fix (one hunk in
  `src/trainingdata/rescorer.cc` ~L1346, equivalent to Pawitt's community
  patch which no longer applies cleanly): warn and continue instead of
  returning. Downstream probes already guard by
  `count <= tablebase->max_cardinality()` (0 ⇒ skipped). Binary:
  `/tmp/opencode/lc0-build/rescorer` (not committed).

Plain block format (one per position, games back-to-back, `ply` resets):

```
fen <fen>
move <Lc0 MCTS best move, UCI>   <- NOT the played move; castling encoded
                                   king-takes-rook (e1h1), knight promotion
                                   UNSUFFIXED (Lc0 encoder convention)
score <cp int, stm perspective>  <- Q transform of Lc0 best_q
ply <int>
result <-1|0|1>                  <- stm perspective outcome (result_q)
e
```

Conversion: `training/convert_lc0.sh` (extract → rescorer → publish only on
exit 0 **and** output ending with complete `e` terminator; partial outputs
never masquerade as finished). Outputs `/mnt/games/lily_v6seq/plain/*.plain`.

## 2. Prep: `training/prep_seq.py`

Input `.plain` files (streamed per file); output `train.npz`/`heldout.npz`.

1. **Parse** blocks; split games where `ply` is non-increasing.
2. **Derive played moves** by FEN-diffing consecutive rows (legal-move search
   on a board carried forward through the game). Any failed link drops the
   whole game (probe: 23/603 dropped, all nonstandard starts).
3. **Encode board** via existing `pawn_board.encode_fen` (unchanged):
   STM-canonical codes 0–12, aux `[castle_bits, ep_file]` STM-relative,
   plus `flip` stored per row.
4. **Validate + normalize the label** (review fix): castling normalized with
   `pawn_board.normalize_castle_uci` (Lc0 `e1h1` → `e1g1`) *before* indexing;
   target checked against the canonical legal slots
   (`legal_move_indices(board, flip)`); missing best move / unparseable
   score / illegal target ⇒ **row dropped** (never slot-0, never fake draw).
   Probe: 1,230/69,105 targets (1.78%) were illegal pre-fix, all castling;
   post-fix illegal = 0 (verifier `check.py`). Unsuffixed pawn promotions
   recovered as knight (`best_promo=1`; 6 such rows in probe).
5. **History** `hist[N,12,3]` int16 `[from,to,promo]`: slot 0 = 1 ply ago …
   slot 11 = 12 plies ago, flipped by the *current* row's flip; promo
   `0 none, 1 N, 2 B, 3 R, 4 Q`; padding `from=to=64`.
6. **Identity/split:** game id = blake2b(first fen + n_rows + last fen)
   digest (content-based ⇒ stable across input reordering; identical games
   group together). Split by `gid % 50 == 0` → heldout. Disjointness across
   splits asserted in `main`. `gid` stored per row for game-level bootstrap.
7. **Decontamination:** rows whose `pos_key3` appears along DM puzzle
   solutions are dropped (56,488 keys). Chess960 games dropped.

Output schema: `boards u8[N,64]`, `aux u8[N,2]`, `flip u8[N,]`,
`best_idx i32[N,]`, `best_promo u8[N,]`, `score_wp f32[N,]`,
`outcome_wp f32[N,]` (unused by pilot loss), `ply u8[N,]`,
`hist i16[N,12,3]`, `gid i64[N,]`. Exclusion set is a worker global
(initializer), not re-pickled per task.

Smoke (300-game probe): 291 games kept → 32,372 train + 606 heldout rows;
~1.3% of rows dropped by label validation.

## 3. Model changes: `training/model.py` (backward compatible)

Gated on `PawnV3Config.history_moves: int = 0` (validation ≥ 0; **K>12 is
rejected at trainer/eval level** since prep stores 12 slots):

- **New params (only if K>0):** `hist_from`/`hist_to` `(65, d/2)` (64=pad),
  `hist_proj Linear(d,d)` **zero-init**, `hist_promo` `(5,d)`, `hist_age`
  `(K,d)`. Token = `proj(cat[from,to]) + promo + age[slot]`, appended after
  the 4 think tokens (sequence 68+K). RNG state (CPU+CUDA) is saved/restored
  around hist construction so shared init is untouched — verified
  bit-identical shared weights between arms.
- **Attention:** GAB/geo bias is computed on the 64 square tokens and
  zero-padded to full T by the existing path. Pilot cfg has head_dim 16
  (dim96/heads6), so the **SDPA path** is used (custom triton kernel
  requires head_dim 32) — bias padding there is explicit `F.pad`.
- **Pooling:** `xn[:,64:64+n_think]` (identical to legacy at K=0; think-only
  at K>0 — history reaches heads via attention).
- Unmodified: export/Rust (no parity for history model in this pilot).

## 4. Trainer: `training/train_seq.py`

- Config cloned from `c-l8-ffn128` checkpoint with `input_masks="none"`
  (pe2 dropped both arms — needs per-board masks) and per-arm
  `history_moves` / `history_mode ∈ {real, constant}`.
  Constant mode: every *real* slot → placeholder `(8,16,0)` (a2a3), padding
  slots stay pad — same token count/compute, zero move information.
- Loss (identical): hard CE on `pol[:4096]` vs `best_idx` +
  `0.5*BCE(val, score_wp)`. AdamW 3e-3 cosine (no MARSMuon — identical both
  arms; isolation over recipe fidelity for the pilot), batch 1024, single
  epoch, `torch.compile` with fallback, grad-clip 5, `ThermalGuard` from
  `train.py` (≥103°C pause / <98°C resume).
- History slicing: stored 12 slots are recent-first; arm K uses `[:,:K]`.
- Data GPU-resident as uint8 boards / int16 hist, cast per batch
  (int64 materialization at 10M rows ≈ 8GB — would OOM; caught pre-launch).
- Held-out monitoring every 500 steps is **chunked in 1024-row forwards**
  (an 8192-row single forward, as first written, risks OOM).

## 5. Eval: `training/eval_seq.py` (Python-only)

All gathering uses `pawn_board.legal_move_indices(board, flip)` pairs —
logits are STM-frame, move objects are absolute. (Pre-fix code gathered
absolute slots for Black: 4,788/4,855 Black-to-play DM puzzles didn't even
contain the correct slot. Regression: verifier's BlackOracle test passes.)

- **`heldout`:** legal-gather accuracy, vectorized masked argmax (one GPU
  sync per batch). Reports per-model accuracy, paired discordants, and
  **game-bootstrap CI** for the delta (resample whole games via stored
  `gid`; row-level McNemar shown but not used for decisions).
  **`--rep-slice`:** on held-out games, positions with wp>0.60 where both a
  repeating move (returns to a previous position in the game) and a
  non-repeating legal move exist: reports slice size, teacher repeat rate,
  per-model repeat rate. (Probe reference: 935 such positions in 69k rows;
  teacher repeated in 82; previous board within 4/8/12 plies for
  872/908/924 — availability, not learnability.)
- **`puzzles`:** DM-10k batched solve loop (opponent first move applied;
  model moves must match the solution; any mating move counts). History =
  moves played so far in the puzzle (empty at start), truncated/padded to
  the model's K and mode.
- **`games`:** paired openings — model A temp-samples 8 opening plies once
  per pair; both color assignments play the identical opening with its real
  history. Argmax thereafter, `claim_draw` adjudication, no hand repetition
  guard (learned play only). Elo from Laplace-smoothed score (finite at
  0/N and N/N); CI by bootstrap over opening pairs.

## 6. Already landed earlier (context)

- `55e2d86` history-aware searchless *inference* (server HA/HS protocol):
  +34 Elo vs David from the hand-coded repetition guard alone. The pilot
  asks what the net learns end-to-end. Python pilot games deliberately do
  **not** use that guard.
- `6cb992f` game-gate script — Rust-side promotion gate once a history
  model has Rust parity (separate follow-up).

## 7. Post-review verification status

External review (2026-12-18) findings → disposition:

| Finding | Status |
|---|---|
| Black-move coordinates absolute in puzzles/games | **Fixed** — legal pairs everywhere; verifier BlackOracle passes; 20,139 legal round-trips re-verified |
| Castling labels illegal (1.78%) | **Fixed** — normalize_castle_uci + legal-set validation, invalid rows dropped; check.py illegal count = 0 |
| Teacher misdescribed as Stockfish NNUE | **Fixed** — docs corrected: Lc0 best_idx/best_q serialized to plain format; no SF inference |
| Missing best move → slot 0; bad score → silent draw | **Fixed** — rows dropped and counted |
| Unsuffixed knight promotions | **Fixed** — promo recovered from board state (best_promo=1) |
| K=4 crash / K=16 silent truncation | **Fixed** — K slicing in all paths; K>12 rejected |
| Monitoring forward 8,192 rows at once | **Fixed** — chunked 1024 |
| Split depends on input ordering | **Fixed** — content-hash gid, stored per row, disjointness asserted |
| Row-level McNemar overstates confidence | **Fixed** — game-bootstrap CI primary; paired-opening games + pair bootstrap |
| Elo = +∞ on 0/N | **Fixed** — Laplace smoothing |
| Puzzles denominator hard-coded 10,000 | **Fixed** — actual row count |
| Conversion partial output = success | **Fixed** — publish only on rc=0 + terminal `e` |
| RNG fork seeds accelerators | **Fixed** — CPU+CUDA state save/restore; twin shared init verified bit-identical |
| Prep retains all games in memory; exclusion re-pickled | **Fixed** — per-file streaming, worker-global exclusion |
| Head-dim/triton concern | Moot — head_dim 16 ⇒ SDPA path |
| Prep link-search speed | Accepted as-is: verifier bench 23.11s/68.5k transitions single-thread ⇒ ≈4 min parallel at 10M (their 6.75× prototype not adopted; carried-board restructure already removes re-parsing) |

Still unverified (no CUDA in verifier session; our GPU smokes are tiny):
10M-scale GPU memory/throughput and `torch.compile` behavior over a full
run — first training arm doubles as the measurement; watch step-500
monitoring and first-1000-step pos/s before committing all four arms.

Regression suite: verifier's `target/v6-review/check.py` passes (Black
oracle ✓, illegal labels 0, missing promo codes 0, 69,105 retained rows,
rep-slice reference counts reproduced). `training/test_model.py` passes;
`training/test_v5.py` OK (1 pre-existing skip). Note: check.py's
`process_game` unpack now needs a `_flips` discard (return gained a field).

## 8. Run plan (executed 2026-12-18; results in §10)

```
# 1) conversion (running): training/convert_lc0.sh  -> /mnt/games/lily_v6seq/plain/
# 2) prep:  python training/prep_seq.py plain/*.plain --out /mnt/games/lily_v6seq/data
#    expect ~10M rows (top up with test80 tars if stubs leave us short)
# 3) arms (sequential, same seed 0):
python training/train_seq.py --data .../data --history-moves 0  --out .../nohist.pt
python training/train_seq.py --data .../data --history-moves 12 --history-mode constant --out .../k12const.pt
python training/train_seq.py --data .../data --history-moves 12 --out .../k12real.pt
python training/train_seq.py --data .../data --history-moves 4  --out .../k4real.pt
# 4) evals:
eval_seq.py heldout k12real.pt nohist.pt --cap 200000 --rep-slice   (and vs k12const)
eval_seq.py puzzles <each arm>
eval_seq.py games k12real.pt nohist.pt --games 1000                (and vs k12const)
```

## 9. Limitations / follow-ups

Single-best-move hard targets (full Lc0 visit distribution + native Q are
in the chunks — soft-distillation arm is the obvious next experiment);
value calibration via cp-transform instead of native expected score;
pe2/MARSMuon/mirror-aug dropped for pilot purity; Python-only eval (Rust
parity is a follow-up project); Lc0 test91 self-play distribution only.

## 10. Results (2026-12-18, all four arms trained)

Setup: seed 0, single epoch over 9,350,559 train rows (batch 1024, AdamW
3e-3 cosine), ~7.1–7.9k pos/s/arm, zero thermal pauses except the resumed
tail of k4real. Mid-run checkpoints every 2,000 steps (`train_seq`
`--ckpt-every`/`--resume`, commit `3c67189`) let k4real survive a manual
pause at step ~4,200 and resume exactly at step 4,000. Checkpoints:
`/mnt/games/lily_v6seq/runs/{nohist,k12const,k12real,k4real}.pt`.

### Held-out legal-gather accuracy (196,085 rows, game-bootstrap CI95)

| Arm | Accuracy | Δ vs nohist | Δ vs k12const |
|---|---:|---:|---:|
| K=0 | 45.80% | — | −0.14pp |
| K=12 const | 45.94% | +0.14pp | — |
| K=4 real | 46.12% | **+0.320pp [+0.150, +0.484]** | — |
| K=12 real | 46.25% | **+0.447pp [+0.270, +0.614]** | **+0.302pp [+0.134, +0.470]** |

K4 vs K12 real: −0.127pp [−0.291, +0.034] (inconclusive, K12 nominally
ahead; K4 captures most of the gain). **Real history information improves
teacher agreement beyond the capacity control** — accuracy leg passes
against both baselines. Repetition slice (n=2,538, teacher repeats 210):
k12real repeats 384, nohist 319 — the history model does repeat more,
overshooting the teacher.

### Puzzles (DM-10k, Python batched solver)

nohist 44.07% · k12const 39.43% · k12real 45.86% · k4real 47.28%.
(Secondary metric; absolute levels are low because pilot arms train from
scratch on 9.35M rows for one epoch. Constant arm is distribution-
sensitive here: puzzle histories start near-empty, unlike training.)

### Paired-opening Python games (1,000 games, argmax, claim_draw)

| Match (A vs B) | W–D–L (A) | Elo | CI95 |
|---|---:|---:|---|
| k12real vs nohist | 9–973–18 | −3 | [−7, +0] |
| k4real vs nohist | 19–890–91 | −25 | [−32, −18] |
| k12real vs k12const | 76–502–422 | −125 | [−138, −113] |
| k12const vs nohist | 424–568–8 | +154 | [+146, +161] |

Replications (swapped sides / seed 777): const beats nohist by +143…+144
and k12real by +118 — the constant arm's games dominance is robust to
side and seed. Note the primary pair is draw-saturated (973/1000 draws,
27 decisive games): its CI lower bound (−7 ≥ −10) passes the literal
rule but carries little information.

### Direct games vs b1-10M (`c-l8-ffn128`, production recipe)

`eval_seq` gained pe2 mask support (commit `eded1b1`; validated:
b1-10M python puzzles 70.49% vs Rust s1 FP32 70.52%). 1,000 paired
games per orientation (temperature openings by model A, seed 42). The
b1-generated orientation uses an identical opening set for every v6 arm
(cleanest cross-arm comparison); v6-generated openings are much more
punishing (opening-set/generator confound, ~100 Elo swing):

| v6 arm | v6 opens (Elo vs b1) | b1 opens (Elo vs b1) | Pooled 2,000g (W–D–L) | Pooled Elo |
|---|---:|---:|---|---:|
| nohist | −221 (5–427–568) | −81 (135–501–364) | 140–928–932 | −146 |
| k12const | −179 (4–517–479) | −68 (143–520–337) | 147–1037–816 | −121 |
| k12real | −175 (14–507–479) | −64 (147–524–329) | 161–1031–808 | −117 |
| k4real | −150 (2–589–409) | −61 (155–516–329) | 157–1105–738 | −104 |

Read: (1) every pilot arm loses heavily to b1-10M in both orientations —
the pilot nets are ~60–220 Elo below the production-recipe 10M screen,
consistent with the 23pp puzzle gap; (2) under the common b1-generated
opening set the ordering matches held-out accuracy exactly
(k4 ≈ k12real > const > nohist, real arms ~+17–20 Elo over baseline at
identical openings); (3) the constant arm's internal dominance does
**not** transfer — vs b1 it sits with the real arms (−121 pooled),
confirming the internal const anomaly is weak-net greedy-harness
dynamics (feedback-immune play breaks drawish twin mirrors), not
absolute strength.

### Verdict

- **Prediction:** supported. History tokens carry real teacher signal
  (+0.30pp over an identical-capacity constant control, CI excludes 0).
- **Gameplay:** refuted under this harness. Dummy constant tokens beat
  real history by ~120 Elo in greedy play; real-history vs baseline is
  draw-saturated parity, K4 loses to baseline (−25). Working hypothesis:
  conditioning on *own* greedy move histories is out-of-distribution
  (training histories are Lc0's) and feeds back into repetition/drawish
  loops, while constant tokens are feedback-immune and act as registers.
- **Decision:** the literal doc rule (accuracy CI excludes 0 AND primary
  match LB ≥ −10) passes for k12real, but the vs-control match failure
  and draw saturation mean **Rust parity is not justified** on this
  evidence. The constant-token internal anomaly did not transfer vs
  b1-10M (above), so the register-token theory is refuted; the remaining
  follow-up is training history models with noisy/own-move histories
  (scheduled sampling) to fix the feedback shift, gated at production
  recipe level if pursued at all.
