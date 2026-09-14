# LiNN training — code lives here, data lives in `~/lily-data/`

Same rule as the NNUE project: this dir versions `*.py`/`*.rs` + this README;
every `*.tsv/*.txt/*.data/*.binpack/*.pgn/checkpoints/shards` is gitignored
(see `../.gitignore`). Bulk layout (authoritative, 2026-09-14, ~27G total):

```
~/lily-data/
├── elite2_{fens.tsv,scored.tsv,quiet.txt,train.txt,aug.txt}  # 7.35M champ recipe
├── elite2_holdout.txt                                        # 20k game-disjoint
├── fishtest19{.txt,_train.txt,_aug.txt,_holdout.txt}         # depth≥16 evals
├── nnue25m/fishtest/
│   ├── ltc1_{raw,bal,aug}.txt          # 24.4M → 17.1M → 34.2M
│   ├── ltc_26-08-*.pgn.gz              # source PGNs, MOVES SURVIVE here
│   ├── ltc2_{raw,bal}.txt + ltc2_sub*  # second file (MIX29)
│   ├── mix50_aug.txt (14.71M, CHAMP) / mix29_aug.txt (29.4M, no crown)
│   └── *ply25* / cur_*                 # rejected ablations
├── proof500k/{base,scorpio,fish}.{txt,data} + checkpoints/*-{20,40}/
├── nnue25m/{shards,holdout,logs}/      # staging + all H2H PGNs
~/.cache/huggingface/datasets--nuriyev--lichess-elite/        # 26.3M games
```

## Format contract

- EXISTING files: `FEN | cp | result` — value signal only, NO played move
  (verified by head on all three families). Consume as-is for the
  distill-MSE term (join on FEN).
- LiNN policy files (WRITTEN by the scripts below): `FEN|MOVE|RESULT` (elite)
  or `FEN|MOVE|CP|RESULT` (LTC, cp free from embedded evals), MOVE in UCI.
  Each may carry `|TAG` (`puzzle` = tactics row: policy-only, wdl-weight 0).
  4-col lines disambiguate by 4th-field numerics (numeric = CP, else TAG).
  Sampled every-2nd ply ≥8, same quiet (`|cp|≤1500`, drop mates) + balance
  (posS 50%) + mirror-aug chain as champ.
  Never derive policy data from FEN-only files — parse from the PGN/HF stream.
- Labels (`dataset.py` → memmap + `.labels.npz`): from/to/promo/wdl/res/cp
  (cp NaN if absent) + `M` stm-rel material diff in pawns (always) + `WW`
  wdl weight (0 for puzzle rows, else 1). Old npz without M/WW load with
  M=0/MW-off/WW=1 defaults.
- Distill decision (locked): NO rescore — cp comes from joined/embedded
  labels (SF-scored elite2_scored, depth≥16 LTC evals). Teacher `mix50-40`
  defines the distribution, not a per-FEN query (matches docs/04).

## Scripts (all tested 2026-09-14, see proof log below)

- `elite_policy.py OUT TARGET [MAX_GAMES] [SKIP] [HOLDOUT] [MOD]` — HF stream
  → `FEN|MOVE|RESULT`. Anchor = elite_parse.py (post-move even ply, white
  stm); MOVE = next move played from that FEN; anchors with no next move
  skipped (~1/game). FENs join 1:1 with elite2_scored.tsv (proven 100%).
- `ltc_policy.py IN.pgn.gz OUT [EVERY] [MAX_GAMES] [HOLDOUT] [MOD]` — fishtest
  PGNs → `FEN|MOVE|CP|RESULT`, same filters as fishtest_parse.py
  (depth≥16, |cp|≤1500, no-check) + legality re-check per line
  (`drop_illegal` must stay 0). FEN = pre-move (stm=mover), MOVE = the move.
- `aug_policy.py IN OUT` — mirror-augment, 3-col and 4-col. Every mirrored
  move legality-checked (`mirror_bad` must be 0); input moves checked too
  (`bad_in` must be 0). Exact 2× lines.
- `join_cp.py POLICY SCORED OUT` — cp labels by exact FEN dict-join
  (4M scored ≈ 1G RAM). See transposition caveat below.
- `puzzle_mix.py IN OUT [--fmt csv|epd]` — Lichess puzzle CSV (FEN,Moves;
  solver plies replayed, 1–3 rows/puzzle) or EPD `bm` (one row/position)
  → `FEN|MOVE|1.0|puzzle`. Proof: WAC 300/300, drop_illegal=0.
- `dataset.py IN PREFIX` — rows → planes.mmap + labels.npz (+M/WW, cp
  coverage + tag counts in summary). `model_micro.py` adds the material
  head (`m_mat`, /39); `train_nano.py --arch micro` trains it (0.10·MSE)
  with WW-masked WDL (Nano loss bit-identical, head absent).
- `filter_policy.py IN OUT` — quiet filter (|cp|≤1500, no-check, legal
  re-check, TAG kept). `balance_policy.py IN OUT` — game rows to result
  thirds (seeded; puzzles pass through; empty-class guard keeps all).
- `scale2c.sh` — full-scale driver (LTC 9k games + elite 200k → join/filter/
  balance/aug → ~0.8M-row encode → Micro 50ep, ckpts every 5). Idempotent
  steps, all bulk in `~/lily-data/linn/`, log `scale2c.log`.
- `--save-every=N` in `train_nano.py` — `{out}-ep{N}.pt` checkpoints.

## Proof log (2026-09-14, /tmp scratch)

- LTC 500 games: 27,065 quads (~54/game, matches 53/game doc density),
  drop_illegal=0, drops (check 2337 / depth 4145 / cp 17) mirror fishtest_parse.
- aug 4-col: 27,065 → 54,130 exact double, bad_in=0, mirror_bad=0,
  stm 11879W/15186B → 27065/27065 exact; spot-check b1c3→b8c6 correct.
- Elite 100 games (live HF stream): 3,917 triples (~39/game),
  drop_bad=0, drop_nonext=52.
- aug 3-col: 3,917 → 7,834, bad_in=0, mirror_bad=0.
- join vs elite2_scored.tsv: **3917/3917 = 100.00%** — anchor identity proven.

## Phase 1b proof (2026-09-14, PTY `Nano proof train`, RTX 4060)

- `dataset.py` on aug proof: 54,330/54,330 kept (100.00%), 0.36 GB mmap.
- `model_nano.py`: 511,515 params (0.512M), shapes F/T[64] P[5] WDL[3] cp[1].
- `train_nano.py` 10ep (48,897 train / 5,433 val, batch 1024, cosine 3e-3):
  loss 6.45→3.08, top1 6.1→22.9%, sign 46.7→65.6%, ~5s/ep, saved 2.0 MB.
- `cargo test` 6 green (Phase 0 intact). Full curve in commit message.

## Phase 1c — export + Rust inference (loader/forward/encoder)

- `export_nano.py IN.pt OUT.bin`: state_dict → `LINN1` binary (magic +
  u32LE count, per tensor u8-namelen/name/u8-ndim/dims-u32LE/f32LE, no pickle
  in Rust). Proof net: 49 tensors, 511,515 params.
- `src/net.rs`: `Nano::load/forward`, `encode_planes` (stm-oriented, matches
  `dataset.py` incl. black-stm mirror), `legal_logits` (F[from]+T[to]+P[promo]
  over the legal list → `policy::softmax_over_legal`). No new deps.
- `src/bin/infer.rs`: `infer <net.bin> [fen] [--dump]` demo (net proposes,
  guard disposes). Proof net plays Nf3 from startpos, ~35 ms/forward scalar
  release (SIMD/batching is Phase 4 work).
- Parity (torch vs Rust, proof net, 137 outs): startpos max-diff 5.4e-05,
  post-e4 (mirror path) 4.8e-05 — bit-close, argmax-identical.

## Phase 2a proof (2026-09-14, PTY `Micro proof train`, RTX 4060)

- `model_micro.py`: 8xSE-ResNet128 (SEBlock shared with Nano), 2,518,187
  params (2.52M, in the 2–3M band), same heads/loss via `--arch micro`.
- 2ep on the 54k proof split: loss 8.23→5.30, top1 5.4→7.9%, ~11s/ep.
- Aux heads (material/moves-left) deferred to dataset v2 (Phase 2b).

## Phase 2b proof (2026-09-14, PTY `Micro 2b proof train`, RTX 4060)

- Mixed 54,630 rows (54,330 game + 300 WAC puzzle): encode 100%, cp 99.5%
  (only puzzles lack cp, by design), puzzles=300 tagged.
- Micro 2ep (49,167/5,463): loss 9.77→5.19 (pol 9.23→4.65, mat 0.0026→
  0.0017), top1 5.7→7.7%, matMAE 1.22→1.12 pawns, wdl 46.0% stable
  (puzzle rows masked from WDL train + val).

## Phase 2c results (2026-09-14/15, PTY `Scale2c relaunch`, ~2h, RTX 4060)

- Data: LTC 9k games → 481,499 quads (drop_illegal=0) + elite 200k
  (join 100%, quiet 92.9%) → balance 3×171,847 → aug 1,031,082 + 300 WAC
  → encode 1,031,382/1,031,382, cp 100.0%, 6.4 GB mmap.
- Micro 50ep (928,244/103,138, batch 1024, cosine 3e-3): loss 4.91→0.12,
  top1 19.4→91.5%, wdl 49.1→85.0%, sign 72.7→77.8%, ~146s/ep, 9.7 MB.
- CAVEAT: val is random-split — mirror pairs + transpositions leak across
  train/val, so 91.5% overstates generalization. Game-disjoint holdout +
  H2H in 2d is the real gate.
- Fixes: arg-parser dash bug (`--save-every` never fired — no ep
  checkpoints this run; verified now), memmap read-only warning (copy).
- Micro parity (torch↔Rust, 137 outs): 8.8e-05 / 9.3e-05; `infer` loads
  the 63-tensor Micro .bin (m_mat unused in Rust), 151 ms scalar forward.

## Transposition caveat (measured, harmless)

Same FEN occurs up to 88× in scored with cp spread ±20 (SMP search noise
across 14 workers) and different results (reached in different games).
join_cp keeps the LAST occurrence — fine for quiet filter + distill-MSE
(NNUE already trains through this noise; elite2 ships the same duplicates).
Same-FEN-different-MOVE in policy files is NOT noise: it is the empirical
move distribution (humans disagree in transpositions) — keep all rows, never
dedup. For exact champ-parity cp, score policy FENs with NNUE elite_score.py
instead of joining.
