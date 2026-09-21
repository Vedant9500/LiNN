# Progress log

- 2026-09-21: research done. 92-line pack (`00_INDEX.md`, `01_eval_params`,
  `02_tuning_to_stockfish`, `03_fast_search`, `04_sequence_history`).
- 2026-09-21: P1 prototype done (`proto/`, crate `ab-proto`).
  8/8 tests green (perft 20/400/8902, mate-in-1
  `rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2` at depth 2,
  eval symmetry incl. tapered-tempo endgame case, qsearch recapture).
  Bench (release, startpos): depth 4 = 42,560 nodes / 0.012 s / ~3.56 M NPS.
  Branch: `proto-ab-eval`; main-engine dirs untouched.
- 2026-09-21: verifier FAIL + bugfix, now 10/10 green (added
  `root_returns_none_on_drawn_positions`, `qsearch_searches_evasions_in_check`).
- 2026-09-21: P1b adaptive-depth research done (`05_adaptive_depth.md`,
  synthesis of singular/time-manager drafts, no src changes). Ranked:
  (1) check+one-reply 1-ply extension first, (2) TT-singular-lite+multi-cut
  after minimal TT, (3) skip mate-threat/recapture/fractional. TimeManager
  design (ID + aspiration +-25cp + easy-move K=3 + optimum/maximum) with
  bench mode that never truncates. Next: ID + TimeManager + aspiration.
- 2026-09-21 (secretary re-verify): `proto/` 10/10 green (eval 3 + search 7).
  Bugfix confirmed in `search.rs`: fifty-move/insufficient-material root
  None (`terminal_value` + root guard), qsearch no-stand-pat-in-check with
  all-evasion search, ordering values match `eval.rs` (325/325/975,
  victim*10 - attacker/32). Bench release re-run (startpos):
  d1 40/1356116, d2 510/2731640, d3 5706/3333493, d4 51844/2731173
  (nodes/NPS; node growth vs 09-21 42560 reflects evasion-search fix).
  Root `cargo test` green (40+1+3=44), league untouched.
- 2026-09-21: P1b adaptive search done (`proto/src/timeman.rs`,
  ID + aspiration + easy-move in `proto/src/search.rs`, clocked bench line).
  18/18 tests green (debug + release): 10 pre-existing + 2 timeman
  (baseline formula 1000/20+10/2=55 opt/220 max; FixedDepth never stops)
  + 6 adaptive (FixedDepth==legacy move+score d1..d4; aspiration==full;
  single-reply Kg8-h8 instant depth 0; easy-move fires, ==FixedDepth(4);
  50ms clock truncates under max+slack; fool's-mate Qh4# stops depth<=2).
  Bench (release, startpos): d1 40/868319, d2 510/2410481, d3 5706/2827170,
  d4 51844/2955807 (nodes/NPS); clock 1s -> depth 4, score 62 (Nc3),
  480256 nodes, 200ms used <= 200ms maximum, early_exit=false.
  Branch: `p1b-adaptive`; only `experiments/lightweight-eval/` touched.
  DEVIATIONS (2, both forced by measurement): (a) startpos scores oscillate
  ~74cp odd/even (d1..d4 = -12/62/-12/62), so a +-25cp window fails first-try
  every iteration and consecutive-step stability can never hold; easy-move
  therefore compares same-parity endpoints (|s_d - s_{d-2}|<=25cp) and counts
  only full-window fallback as fail-high/low (widening-resolved scores are
  exact). (b) aspiration falls back to full window after 3 failed widens
  (delta += delta/4+2 each) instead of widening to mate scores (~37 probes).
  ABORT-sentinel overflow guard: raw child score checked for stop before
  negation. Clock max_depth capped at 64 (safety bound; ID always stops on
  time first). Fail-low (>=50cp drop) grants ONE extra iteration past optimum.
- 2026-09-21: P2a eval features done (`proto/src/eval.rs` + its tests only;
  no search.rs/lib.rs changes). Pawn structure: isolated -20 MG, doubled -15
  MG (per afflicted pawn), passed ramp by own-relative rank 2-8
  MG {0,2,15,22,64,166,284} / EG {0,38,36,50,81,184,269} (report 01 values).
  Pawn-hash: 1024-entry direct-mapped thread-local table keyed by pawn-only
  mix of the two pawn bitboards (Board::hash covers all pieces, not used;
  cached value is the side-independent w-b differential, stm applied as sign
  outside); atomic hit/miss counters + clear/reset fns. Mobility: safe
  attacks (excl. own-occupied + enemy-pawn-attacked) x linear slopes N/B/R/Q
  6/5/4/2 cp/sq MG=EG (taper-neutral; first-order fit of SF MobilityBonus
  shape, N steepest/Q flattest), knight-by-own-pawn +8, exposed minor
  (N/B on enemy-pawn square w/o own-pawn cover) -12. evaluate() still
  stm-relative i32, tapered. 14/14 eval tests green (11 new: struct tuples
  (-20,0)/(-68,38)/(44,81)/(146,184)/(-44,-81)/(0,0); eval deltas -20/-35/75
  at phase-12/12/0 pairs with mobility cancelling by construction; mobility
  (48,48)/(36,36)/(56,56) incl. exclusion + micro terms; cache hit-identical
  + hit/miss deltas). In-scope suites 30/30 green (eval 14 + search 7 +
  adaptive 7 + timeman 2). NPS (release startpos d4, 3 runs): before
  3020553/2906342/2979606 (median 2979606, 51844 nodes) -> after
  2809617/2794758/2753374 (median 2794758, 47642 nodes) = -6.2%, within the
  10% budget (node-count shift is cutoff movement from new eval values).
  Branch: `p2a-eval-features`; only `experiments/lightweight-eval/` touched.
  DEVIATIONS (2): (a) cache key excludes stm (side-independent differential;
  halves misses across plies vs pawns+side). (b) sibling P2 search work
  (tt.rs/p2_tests) appeared concurrently in-tree; its p1_parity + nmp tests
  fail independent of this change (both sides of those comparisons use the
  same evaluate(), so eval cannot cause their node-count divergence).
- 2026-09-21: P2c sparring-stall fix (branch `p2c-sparring-fix`; only
  `proto/src/search.rs` + `proto/src/bin/sparring.rs` touched).
  STALL: 50-game gate played games 1-5 in ~1-2 min then hung 10+ min on
  game 6 (series 6, ruy P2-black). A temporary per-move tracer (removed
  afterwards) showed game 6 reaching a queen endgame where single moves cost
  60-112M nodes / 22-45s each: ply 74 P2-full d4
  `7Q/8/3p4/1p3K2/6p1/3k2P1/8/8 b - - 0 40` = 69.0M nodes / 26.1s, ply 78
  P2-full d4 `8/8/3p4/8/1pk3K1/6P1/1Q6/8 b - - 0 42` = 111.8M / 45.5s; same
  FENs at P1-parity d3 = 44.8M / 15.1s, P1 d4 = 166.4M / 58.9s. No stall root
  was itself in check: the fan-out is inside the tree — P2b qsearch searches
  ALL evasions with no stand-pat cutoff to Q_MAX_PLY=16, so open queen
  endgames chain checking evasions at ~10-30x fan-out per check ply.
  FIX (`search.rs`): `Q_EVASION_FULL_PLY=2` — full evasion search only below
  qply 2 in check; deeper in-check nodes search captures/promotions only
  (static-eval leaf when none), applied to `qsearch` and `qsearch_t`. After:
  9.8k/7.4k nodes (P1-d4/P2-d4) on the 69M FEN, <=4.7k on the 112M FEN
  (~10,000x collapse; best move shifted b5b4 -> d3c4 at -827 vs -826,
  horizon noise). All 40 pre-existing tests green with NO pin updates (the
  cap never triggers on pinned positions); +2 new node-cap tests (42/42
  debug and release).
  RAILS (`sparring.rs`): per-move 2M node cap via new `search_p2_capped`
  (aborts past the cap, plays best fully-completed root move; per-move
  FORFEIT line + flag on the game line; aborted subtrees never touch the TT;
  cap checks sit before every score negation so the ABORT sentinel is never
  negated); per-game elapsed added to each game line; 300-ply cap kept.
  VERIFY: reproducer `--games 2 --start-index 4` completes in 1.9s with 0
  forfeits; 20-game gate completes in 11.6s wall with REAL score 13.5/20
  (67.5%, +8 =11 -1, Elo +127 +/-52, GATE PASS), nodes/move P1 9427 vs
  P2 16104.
- 2026-09-21: P2b search upgrades done (`proto/src/tt.rs` new, `proto/src/search.rs`
  P2 section, `lib.rs` +1 line `pub mod tt`, `proto/src/bin/sparring.rs` new;
  eval.rs/bench/timeman untouched). TT: 16MB default fixed table (pow2 slots),
  {key,depth,bound,value,best} entries, full-key probe, depth-preferred replace,
  mate adjust by ply, negamax-only probe/store (qsearch excluded: shallow/
  volatile, documented in tt.rs). PVS: full window first move, null window rest
  + full-depth null re-search after reduced fail-high + full research in-window.
  NMP: R=2 (R=3 depth>=6), guards depth>=3 + not-in-check (`null_move` None) +
  non-PV + material (any pawn else 2+ minor/major; K-minor endgames exempt),
  fail-soft, no verification. LMR: late (index>=3) quiets (not noisy/check),
  depth>=3, not killer/TT-move; reduce 1 (2 depth>=6) + research on fail-high.
  Killers (2/ply, quiet cutoffs) folded into `use_lmr`, so P1-parity (all flags
  off, no TT) is bit-for-bit legacy (move+score+NODES pinned). Flags:
  `SearchFlags::{p2_full,p1_parity}` gate TT/PVS/NMP/LMR. Tests 42/42 green
  (debug 13.8s): +4 tt (16MB pow2 sizing, store/probe, mate roundtrip,
  depth-preferred incl. collision) +6 p2 (parity==legacy move+score+nodes;
  PVS==plain-AB move+score on 6 FENs x depths incl. Kiwipete/Sicilian/endgames
  d4; TT-hit same move+score; warmed-TT startpos-d4 nodes < no-TT baseline;
  P2-full startpos-d4 legal, |err|<=300cp vs exact, fewer nodes + mate-in-1
  Qh4# intact) +2 node-cap; 30 pre-existing/P2a-eval untouched and green.
  GATE (equal-nodes): single-invocation 50 games, P2-full(d4)+16MB TT vs
  P1-parity(d3), 25 openings (5 hand + 20 seeded 6-ply book, seed 12648430),
  strict color alternation (25/25): P2 +19 =30 -1, 34/50 = 68.0%, se 0.037,
  95% CI +/-7.3%, Elo +131 +/-30, nodes/move P1 12000 vs P2 29430 (2.45x at
  +1 ply: equal-ish), TT 364698 hits/1401802 stores, 3 forfeits (all P2,
  game-40 QR endgame shuffle, drew), wall 42.3s, exit 0 GATE PASS. Consistent
  with the sibling 20-game rail-shakedown (67.5%, Elo +127). Only loss: game 8
  french P2(b) 0-1; no score fudging (FORFEIT lines + single loss in log).
  DEVIATIONS (6): (a) killers live under `use_lmr` (no 5th flag; keeps parity
  exact). (b) root TT store skipped when NMP/LMR on (inexact-risk values never
  stored as Exact). (c) `TEST_SERIAL` mutex over all search-touching tests:
  NODES is a shared global and libtest threads corrupted exact node asserts
  (the flake the P2a entry saw). (d) per-FEN test depth caps (debug suite
  76s -> 14s). (e) gate ran on the merged tree: 2M/move node cap (same both
  sides, deterministic, FORFEIT-flagged) + deep-evasion limit (sibling rails;
  required — uncapped monsters hit 300s+/game). (f) LMR "not PV" read as the
  PV/first move (structural full-window path, never reduces); late moves in PV
  nodes may reduce (research repairs).

## 2026-09-21 — 100-game gate re-run (post-stall-fix, user-requested)
- `sparring -- --games 100` release, 87.7s wall: P2 +38 =57 -5,
  score 66.5/100 (66.5%), 95% CI +/-5.6%, Elo +119 +/-22. GATE PASS.
- Nodes/move: P1 13635 (d3) vs P2 30756 (d4) — P2 used ~2.25x nodes, so
  this is a fixed-depth gate, not strictly equal-node; equal-node
  calibration still open. TT 708451 hits / 2766863 stores. Forfeits: 3
  (2M node-cap aborts).

## 2026-09-21 — Equal-depth d4 gate: P1(d4) vs P2-full(d4), 100 games
- 284.9s wall: P2 +16 =64 -20, score 48/100 (48.0%), 95% CI +/-5.9%
  (42.1-53.9%), Elo -14 +/-21 (-35..+7). GATE: nominal FAIL (<50).
- Reading: statistical wash (CI straddles 50% / 0 Elo) — P2 ~= P1
  strength at equal depth, using ~4x fewer nodes (P1 116512 vs P2 28266
  nodes/move). Confound: 22 FORFEITs (2M node-cap aborts, unattributed
  by side; game 99 alone had FORFEITx5 with P1 at 25M game nodes).
  Combined with d3 gate (+31 +/-21): P2 = same class, faster.
  TT 860597 hits / 3343915 stores.

## 2026-09-21 — P2d node-parity calibration + equal-depth gate (branch `p2d-calibration`; only `proto/` + this file touched)
- CALIBRATION (`proto/src/bin/calibrate.rs` new): 15 positions (5 hand FENs
  + 10 seeded 6-ply book, seed 12648430), one search per config at d3, fresh
  TT per P2 search, no TT for P1. Baseline P1-parity(d3) mean 12453
  nodes/move. Candidates: (a) full 5370 (0.431x), (b) lmr-plus1 5370
  (0.431x), (c) nmp-off 5370 (0.431x) — all three IDENTICAL: at d3 NMP/LMR
  are dormant (children searched at depth 2 < 3), so the (a)-(c) set is
  TT+PVS-only. Added (d) no-tt 5592 (0.449x): TT is NOT the saver, PVS
  null-windows are (legacy root/negamax use full window on every move).
  RECOMMENDATION: NONE within +/-10% (closest no-tt 0.449x). +/-10% parity
  is unreachable by flags at fixed depth: d3 spans 0.43-1.0x (1.0x = P1
  itself) and d4 sits at ~2.3x — no integer depth or flag combo lands near
  1.0x. Bit-for-bit reproducible (two release runs diff-clean).
- FLAGS (`search.rs`, minimal): `SearchFlags.lmr_extra: u8` (0 in
  `p2_full`/`p1_parity`, so parity stays bit-for-bit) + ctors
  `p2_full_lmr_plus1`, `p2_nmp_off`, `p2_no_tt`; LMR reduction becomes
  base+extra (no underflow: depth>=3 on the reduce path, extra<=1).
  Sparring gains `--p2-config full|lmr-plus1|nmp-off|no-tt` (default full).
  Tests 43/43 green (debug 14.0s): 42 pre-existing +1
  `calibration_picks_same_winner_twice` (2 FENs, d2, winner+ratios equal
  across two runs; fast 0.2s).
- PARITY GATE (equal-depth, NOT equal-node — none exists): `sparring --
  --games 100 --p1-depth 3 --p2-depth 3 --p2-config full` release, wall
  28.8s, exit 0: P2 +22 =65 -13, 54.5/100 (54.5%), 95% CI +/-5.8%, Elo
  +31 +/-21, GATE PASS (>=50% rule; CI touches 50%: 48.7-60.3%). Nodes/move
  P1 9418 vs P2 5523 = 0.586x (game-level; calibration predicted 0.431x on
  cold openings — middlegame mix + warmed TT shift it, still far outside
  the band). TT 118226 hits / 614362 stores. Forfeits: 0. Reading: at the
  same depth P2's search is ~equal strength (+31 Elo, marginal) while
  visiting ~40% fewer nodes — the d4-vs-d3 Elo (+119) came from the extra
  ply, which cost 2.25x nodes.

## 2026-09-21 — P3a texel pilot: infra + 10k pilot (branch `p3a-texel-pilot`; never touched `src/`, `training/`, `nets/`, root Cargo files; work under `experiments/lightweight-eval/p3/` + proto bins only)
- STOCKFISH (`p3/tools/stockfish`, gitignored): official release build
  Stockfish 17.1 (ubuntu x86-64-avx2). UCI handshake green; startpos
  `go depth 10` -> bestmove a2a3; `bench 16 4 13` = 8123407 nodes /
  1559ms / 5210652 NPS. NOTE: first download truncated (69MB partial,
  segfault); re-download verified byte-exact vs release asset (80087040 B).
- DATASET PILOT (`p3/data/`, gitignored): 10000 quiet positions from 323
  seeded proto self-play games (seed 90210, 6-ply LCG book, both sides
  fixed depth 2 as fast-TC proxy, plies>=8 stride 4, not-in-check,
  |static-qsearch|<150cp, FEN-deduped). Annotated SF depth 10, 4x1-thread
  workers, 14.6s wall (~677 pos/s): 9882 kept, 118 mates skipped.
  Format FEN,SF_cp,phase TSV, clip +-1000 (0.3% clipped). Stats: 321 games,
  phase 0..24 mean 21.1 (middlegame-heavy), |SF| mean 296cp, |q0| mean 314cp.
  By-game 85/15 split: 272 games / 8406 train, 49 games / 1476 val.
- TUNER SKELETON: `EvalParams` 30-vector in `proto/src/eval.rs`
  (values mg+eg 10, tempo, bishop-pair, rook open/half, passer add mg/eg,
  mobility slopes 4, king shield mg + king-center eg, PST scales 6,
  isolated/doubled) with DEFAULTS pinned to legacy constants; new terms
  default 0/0% so `evaluate()==evaluate_with_params(DEFAULT)` bit-identical
  (new test `params_default_matches_legacy` pins 6 legacy scores
  62/83/12/231/-310/183 + vec round-trip + bounds). Pawn cache extended
  with passed-count; bypassed for non-DEFAULT params (no stale tuner reads).
  New proto bins: `gen_quiet` (dataset), `feats` (one-hot features from the
  REAL evaluate, q0 self-check clean), `score_with` (exact tuned scoring),
  `qsearch_score` accessor in `search.rs`. Tuner `p3/tuner/` (python+numpy):
  K fit once on init train (K=0.9570), full-batch Adam 500ep lr 0.01 in
  normalized-delta space (loss=mean(R-sigma)^2+3e-4 L2) + int round/clamp +
  coordinate hill-climb polish on TRAIN (val stays clean). Re-run
  bit-deterministic (params + K identical).
- PILOT RUN (EXACT `score_with` numbers, 1476 held-out): val sigma-MSE
  0.037022 -> 0.032080, clip-MAE 159.72 -> 148.50cp. Train 0.021483 ->
  0.018770. NO promotion claim (pilot scale). Success criterion met:
  pipeline end-to-end + val error < init error. Tuned vector e.g. pawn
  80/80 (floor), N 351/280, B 360/280, R 547/467, Q 1041/906, tempo 19,
  pair 32, mob 3/11/7/3, isolated -10, doubled 0, PST/king/passer 0 —
  several at bounds, expect movement at full scale.
- P3b COST PROJECTION (200k positions, measured rates): generation ~60min
  (10k/3min), SF annotation ~5min (677 pos/s x4 workers), feats ~3s,
  tune ~1-2min (numpy full-batch; hill-climb is 30x4 cheap train-loss
  evals). Total ~1.2h wall on this 16-core box, well under a day.
- Tests: proto 43/43 green (debug 14.5s + release), incl. new params test.
  DEVIATIONS (4): (a) fixed depth-2 self-play as fast-TC proxy (not clocked;
  deterministic). (b) L2 on normalized deltas (raw 3e-4*||theta||^2 would
  dwarf the MSE ~0.02 — documented in tune.py). (c) hill-climb polish on
  TRAIN not VAL (keeps val clean). (d) val split by sorted game-id order
  (first 85% train) rather than random — deterministic, no seed needed.

## 2026-09-21 — P3a teacher upgrade: Stockfish 17.1 -> 19 (branch `p3a-texel-pilot`; `p3/tools/` + `p3/data/` + this file only; no refit, GOAL.md untouched)
- SF19 (`p3/tools/stockfish`, gitignored; 17.1 kept as `p3/tools/stockfish-17.1`):
  official sf_19 release 2026-09-05 (SFNNv16), linux x86-64 UNIVERSAL binary
  (no avx2/bmi2 choice needed; auto-dispatch, AVX2+AVX512 present on this box),
  tarball 81388977 B exact vs release asset, sha256 9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
  (no checksums in release notes; byte-size + UCI handshake as verification).
  UCI handshake green (`id name Stockfish 19`, NNUE nn-1a298aa575a0 loaded);
  startpos `go depth 10` -> cp 31 pv e2e4 (proper sequenced smoke; NOTE: piped
  `quit` aborts search, single-depth-1 `bestmove` is a harness artifact, not an
  engine fault). `bench 16 4 13` = 8387565 nodes / 1368ms / 6131260 NPS
  (vs 17.1's 5210652 NPS on same box/spec, +18%).
- RE-ANNOTATE same 10k candidates (`p3/data/annotated_sf19.tsv`), identical
  settings (depth 10, Threads 1, Hash 16, 4 workers): in=10000 out=9863
  skipped(mate)=137 (vs 17.1: 9882/118; net -19: 29 new mates @19, 10 resolved).
  Label agreement on 9853 common: corr 0.9833, sign-agree 97.25%, bias
  mean(19-17.1) +6.5cp, mean abs diff 101.8cp (median 59, p90 258, p99 389),
  exact 1.8% / within-5cp 8.9% / within-25cp 32.1% / within-50cp 47.3%.
  SF19 scores run hotter: mean|cp| 382.8 vs 294.4, clip(+-1000) 3.25% vs 0.25%.
  Old `annotated.tsv` (17.1) left intact for comparison.
- DECISION: P3b uses SF19 labels (stronger teacher, same protocol; tuner must
  re-fit K/init on SF19 scale — NOT done here). No refit in this step.
- Tests: proto untouched, 43/43 + calibrate 1/1 green (debug).

## 2026-09-21 — P3b full run on CHAIN labels (course correction; branch `p3a-texel-pilot`; `proto/src/bin/` + `p3/` + this file only; never `src/`, `training/`, `nets/`, root Cargo, GOAL.md/README/ROADMAP)
- COURSE CHANGE: killed the 200k self-play generator (~21k rows in, heat
  stopped, partial deleted) — real-game deep-SF chain labels used instead:
  `experiments/sf-chain-distill/out/lich1m.jsonl` fully + first 600k rows of
  `/mnt/windows_d/lichess_data/lichS0.jsonl` (mount verified, nothing
  downloaded). Grouped by normalized FEN keep-DEEPEST, deepest-mate FENs
  skipped, rank-1 stm_cp -> stm-relative clip +-1000 (white-relative archived
  only mid-pipeline). Pool: 791355 rows streamed, 104629 mate-rows skipped,
  7525 clipped, 342966 unique non-mate (25.7% depth>=30, med 25).
  Quiet-filter (proto `chain_prep`: not-in-check, |static-qsearch|<150cp,
  4-field FENs get `0 1` clocks): 298843 kept / 26288 noisy / 17788 in-check
  / 47 parsefail (13.8s). Selected 200k deep-first (seed 20260921): 39.6%
  depth>=30, depth min/med/max 20/27/145, mean|label| 108.0cp, clip-boundary
  1.58%, buckets train 170575 / val 29425 (85.3/14.7).
- SIGN CHECK: 6/6 stm-sign agree chain-vs-SF19@depth10 (deltas
  16/15/219/43/158/132cp; deep chain hotter in won positions, expected).
  XCHECK 5k (SF19@depth10 re-annotation, 4 workers, 5000/5000/0):
  sign-agree 87.04%, bias -3.4cp, MAE 44.6cp, corr 0.8652, P(<=25/50)
  65.4/81.7% — unbiased, no block.
- FIT: K re-fit interior optimum K=0.3701 (deterministic re-run
  bit-identical). Tuned vector e.g. pawn 80/130, N 280/360, B 289/360, R
  450/541, Q 909/1050, tempo 15, pair 28, mob 8/12/10/5, isol -27, doubl -15;
  11 params at bounds (listed in `p3/tuned_2026-09-21.json`), expect movement
  if bounds ever widen (NOT done here).
- VALIDATE (held-out n=29425; EXACT `score_with` + stdlib-only `rescore.py`
  second pass, identical): val sigma-MSE 0.026134 -> 0.025205 (-3.6%),
  clip-MAE 129.03 -> 132.23cp (+2.5%). Nominally beats pilot 148.5cp, but
  label scales differ (mean|108| vs 296) — honest read: MSE improved, point
  MAE slightly regressed. MAE bands (tuned-init): 0-128cp bands +6..+12cp,
  decisive 128-1000cp band -18cp. Calibration ECE init 0.0058 vs tuned
  0.0067 (both sub-1%; full deciles in `full_out_chain/calibrate.log`).
  Stretch |tuned-init| median 28cp (target <60 ✓), p90 71, mean 33.8.
  Agreement d2/2000: moves 66.10%, exact-score 4.25%, mean|ds| 31.24cp.
  GATE 200 games d3 (tuned vs default, p1-parity both, 2M rails, seed 24680,
  deterministic re-run identical): +28 =131 -41, 93.5/200 (46.8%), se 0.0207,
  95% CI +/-4.1%, Elo -23 +/-14, nodes DEF 11127 vs TUNED 12332, forfeits 0/0,
  wall 113.9s — nominal FAIL, CI straddles 50%: statistical wash, no tactical
  collapse. NO promotion to proto defaults (separately gated; this gate says
  don't). NO league play (P4).
- ARTIFACTS: `p3/tuned_2026-09-21.json` (params + all numbers + deviations);
  `p3/data/full_out_chain/` (K, tuned_params, tune/rescore/calibrate/agree/
  gate logs, val splits); new bins `agree`, `gate_tuned`, `chain_prep` + eval
  `with_eval_params` override (additive; default path untouched); tuner
  scripts `build_chain/select_chain/xcheck/rescore/calibrate`.
- Tests: proto 44/44 green (43 + calibrate 1, debug). Wall ~15 min total vs
  ~70 min self-play+annotation projection (~55 min + all annotation heat
  saved; only cost was ~6 min killed-gen heat). DEVIATIONS (3): (a) FEN-hash-
  bucket 85/15 split (gid=md5(structkey)%100, structkey pins same-pawn-
  structure positions to one side) — by-game impossible, no game ids.
  (b) chain labels direct + 5k xcheck instead of full annotation.
  (c) white->stm label conversion to match tuner protocol (first attempt ran
  white-relative targets vs stm predictions: K slammed to 0.10 bound, corr
  0.03; fixed: corr 0.455, K interior).

## 2026-09-22 — P3b-retry: un-break PST knobs + residual features + refit (branch `p3b-retry`; never touched `src/`, `training/`, `nets/`, root Cargo, GOAL.md/README/ROADMAP; `proto/` + `p3/` + this file only; same 200k chain labels, no new data)
- KNOB FIX (audit bug): 6 PST anchors were unlearnable — `feats` +1-unit steps
  vs integer `t*(100+s)/100` needs |t|>=100 (max table 80), gradient exactly 0
  (confirmed: all-6 PST feature columns all-zero over 200k rows). Fix: each
  unit is now 10% (`t*(100+10*s)/100`), bounds ±50 -> ±5 (same ±50%
  amplitude); at s=0 the factor is exactly 100/100 so
  `params_default_matches_legacy` still green. Post-fix all 6 move
  `evaluate()` at ±1 (new `pst_knobs_perturb_at_unit_step` test); all 48
  feature columns now carry signal (min 1406 queen_eg rows, PST-rook 3124).
- FEATURES (`proto/src/eval.rs`, all in `EvalParams` LEN 30->48, defaults =
  legacy behavior): (a) king safety — enemy attack units N/B=2,R=3,Q=5 on the
  king zone + fixed S-curve `SAFETY_TABLE` 0..500cp (/8 amplitude) + storm-lite
  (advanced enemy pawns on king files, cap 4), S-curve gated on >=2 attackers
  or queen, tapered MG+EG (`king_safety_mg/eg`, `king_storm_mg/eg`);
  (b) passer refinement — center-file ramp `PASSER_FILE_W` a..h 0,1,2,3,3,2,1,0
  (mg+eg) + EG king proximity (own-king support 7-chebyshev, foe blockade of
  the front square subtracted); (c) taper splits — tempo_eg, bishop_pair_eg,
  rook_open/half_eg, mob_n/b/r/q_eg (def = legacy shared slope), isolated_eg,
  doubled_eg (def 0). New tests: `taper_split_knobs_move_eval`,
  `king_safety_terms_move_eval` (incl. gate-shut lone minor),
  `passer_refinement_moves_eval`. Bins (`feats`/`score_with`/`agree`/
  `gate_tuned`) + `tune.py` now dimension-generic (NPAR=48); `tune.py` also
  writes `val_phase.txt`, `metrics_exact.py` reports OP/MG/EG clip-MAE.
  DEVIATION: queen PST test FEN drops the black queen (symmetric ±1 truncation
  steps cancelled exactly); storm-MG test uses e7->e4 (startpos king is e1).
- REFIT (same pipeline, same files/split: train 170575 / val 29425): K refit
  interior K=0.3701129165723377 (bit-identical to P3b). Tuned e.g. tempo 18,
  pair 25, mob_mg 6/12/12/4, mob_eg 12/10/4/4, safety 3/2, ownking 1,
  pst_pawn -2, isolated -28, doubled -16. EXACT val (`score_with`, rescore
  second pass identical, PASS): sigma-MSE 0.026134 -> 0.024854 (-4.9%),
  clip-MAE 129.03 -> 131.26cp (+2.2, REGRESSED); phase MAE deltas EG +6.46
  (n=4059), MG +1.34 (n=2517), OP +1.57 (n=22849). Calibration ECE init
  0.0058 vs tuned 0.0067. Stretch |tuned-init| median 30 / p90 85 / mean 39.4.
  Agreement d2/2000: moves 63.30%, exact 3.35%, mean|ds| 34.29cp. GATE 200g d3
  (seed 24680): +27 =132 -41, 93/200 (46.5%), se 0.0205, CI +/-4.0%,
  Elo -24 +/-14, nodes DEF 12210 vs TUNED 13155, forfeits 1/2, wall 140.1s —
  FAIL. NO promotion (needs MAE >5cp better AND >=50%; got +2.2 worse, 46.5%).
  Honest read: features fixed the blindness (MSE -4.9%) but Texel sigma-MSE
  still trades point-MAE; eval remains statistically tied with default.
- ARTIFACTS: `p3/tuned_2026-09-22.json`, `p3/data/feats_chain_retry.tsv`,
  `p3/data/full_out_retry/` (K, params, tune/rescore/metrics/calibrate/agree/
  gate logs, val splits + phases). Tests: proto 47 lib + 1 calibrate green in
  BOTH debug and release (43 pre-existing + 4 new).

## 2026-09-21 — PGN exporter: P2-full self-play game for Lichess analysis (branch `p3b-retry`; `proto/src/bin/play_pgn.rs` + `pgn/` + this file only; never `src/`, `training/`, `nets/`, root Cargo, GOAL.md/README/ROADMAP)
- NEW BIN `proto/src/bin/play_pgn.rs`: P2-full vs P2-full (`SearchFlags::p2_full()`,
  one shared TT), seeded LCG book (`--book-plies`, default 6, `--seed`) from
  startpos, fixed `--depth` (default 4); sparring.rs adjudication
  (mate/stalemate/fifty/insufficient/threefold/300-ply + 200cp eval) + 2M
  node-cap rail; progress to stderr. Writes `pgn/GAME_<seed>.uci` (book+game
  UCI moves one per line, `# book:`/`# TERM`/`# RESULT` comments).
- NEW SCRIPT `pgn/uci_to_pgn.py` (stdlib + python-chess, UCI-movetext fallback):
  emits `GAME_<seed>.pgn` (Event/Site/Date/Round/White/Black/Result tags,
  White=Black="LiNN-AB-P2", SAN movetext, result) next to the .uci.
- RUN (seed 1790007791, depth 4): `pgn/GAME_1790007791.pgn`, 109 moves, 1-0
  (white mates Re5#), book f2f4 f7f5 e2e3 h7h6 f1d3 e7e5, 0 forfeits, wall ~2s.
  Verified: python-chess read-back 109 moves, Result 1-0, final position mate.
- Tests: proto `cargo test` green (47 lib + 1 calibrate, 0 failed).

## 2026-09-21 — Depth-6 sibling game + P2-full scaling study (branch `p3b-retry`; `proto/src/bin/scalebench.rs` + `pgn/` + this file only)
- SIBLING GAME (same seed 1790007791, same 6-ply book f2f4 f7f5 e2e3 h7h6 f1d3 e5, depth 6):
  `pgn/GAME_1790007791_d6.uci`/`.pgn`, 73 plies, 1-0 (mate Bg7#), 0 forfeits,
  wall 4.4s (release). DIVERGENCE ply 9 (White 5th): d4 game 5.fxe5 (f4e5),
  d6 game 5.Qh4+ (h5h4). D6 line: 4.Qh5+ Ke7 5.Qh4+ g5 6.fxg5 d5 ... 37.Bg7#.
  Verified: python-chess read-back 73 plies, final position checkmate.
  (Bin writes CWD-relative `experiments/lightweight-eval/pgn/` — run from repo
  root; a stray CWD-relative run was moved to `GAME_*_d6` so the d4 files are
  untouched, md5-verified.)
- SCALING (new bin `proto/src/bin/scalebench.rs`, release, fresh TT per depth,
  P2-full, no depth hit the 60s stop): nodes / ms per depth:
  startpos d1-8: 50/0.1, 570/0.2, 2476/1.3, 9707/4.7, 28690/12.7, 80980/41.4,
    255363/137.0, 548585/290.4 (~1.9M NPS).
  kiwipete d1-8: 4412/4.0, 10536/8.4, 34025/24.9, 174531/128.5, 1092270/785.5,
    2195341/2029.1, 5356292/7759.3, 12000260/17586.9 (~0.7M NPS, qsearch-heavy).
- b_eff=(nodes_d/nodes_{d-2})^0.5: startpos 7.04/4.13/3.40/2.89/2.98/2.60
  (d3-d8); kiwipete 2.78/4.07/5.67/3.55/2.21/2.34. Last-step b: 2.60 / 2.34.
- EXTRAPOLATION (last-step b, measured NPS): startpos d10 ~3.7M nodes ~2s,
  d12 ~25M ~13s, d14 ~170M ~90s; kiwipete d10 ~66M ~96s, d12 ~359M ~9min,
  d14 ~2.0B ~50min.
- SF19 COMPARISON: SF bench 16 4 13 = 6.1M NPS on this box and reaches d12-14
  in ms because b_eff~1.5-2 via heavy pruning + NNUE ordering. Ours: ~1.9M NPS
  (startpos) / ~0.7M (kiwipete) with b_eff~2.3-2.6. Honest read: our eval is
  microseconds/node (cheap per node); we lose on nodes-per-depth (weak
  pruning/ordering), secondarily on NPS — not on per-node eval cost.

## 2026-09-21 — P2-full depth scaling: d6 vs d4 same-engine match (branch `p3b-retry`; `proto/src/bin/sparring.rs` + `proto/src/search.rs` + this file only)
- FLAG (`sparring.rs`): `--both-full` fields the SAME `--p2-config` flag set on
  both sides at `--p1-depth` vs `--p2-depth`, each side its own 16MB TT
  (cleared per game, no cross-depth contamination), strict color alternation
  (`p2_is_white(i)=i%2==0`). Default (flag absent) is move-for-move the old
  gate (P1 side still `p1_parity`+no TT; unused second table contributes zero
  hits/stores). Also adds `--p2-config no-nmp-lmr` (new
  `SearchFlags::p2_no_nmp_lmr`: NMP+LMR off, PVS+TT kept) as the scaling
  ablation (b); ablation (a) reuses existing `no-tt`.
- TESTS: +2 in `sparring.rs` (`both_full_agrees_with_p2_full_on_fixture`:
  same flags+depth+own fresh TT => same move on Kiwipete d3;
  `colors_alternate_and_balance`: strict alternation, 50/50 over 100).
  Proto `cargo test` green (47 lib + 1 calibrate + 2 sparring).
- MATCH (release, seed 12648430 — same family as prior gates, 50 openings =
  5 hand + 45 seeded 6-ply book, P2=d6 vs P1-side=d4 both P2-full):
  `sparring -- --games 100 --p1-depth 4 --p2-depth 6 --both-full`:
  P2(d6) +62 =35 -3, 79.5/100 (79.5%), 95% CI +/-5.4%, Elo +235 +/-29,
  GATE PASS. Nodes/move: d4 21552 vs d6 216150 (~10.0x for +2 ply).
  TT 9077989 hits / 31749118 stores. Forfeits: 65 (all d6 side, 2M cap).
  Wall 588.2s.
- VERDICT: HEALTHY. d6 beats d4 decisively (+235 Elo, far above the +100-ish
  bar) — the d6-ACPL anecdote was line noise, not a scaling pathology.
  NO ablation run (criteria: run only if d6 <= d4). Forfeits concentrate on
  the d6 side as expected (deeper search hits the 2M rail first) without
  costing it the match. If scaling is ever re-questioned, the single next
  ablation is (a) `--p2-config no-tt` both-full 20 games (TT bug is the
  cheaper suspect: shared-key collisions scale with depth).

## 2026-09-22 — P4a SPSA loop infra + pilot (branch `p4a-spsa`; `proto/src/bin/spsa_match.rs` + `p4/` + this file only; never `src/`, `training/`, `nets/`, root Cargo, GOAL.md/README/ROADMAP)
- PARAM VECTOR: float theta(48) in `PARAM_NAMES` order, engine files are
  round+clamp to `PARAM_BOUNDS` (`p4/spsa.py`). Per-param base step
  `c_base = max(1, round(0.05*max(|default|,(hi-lo)/2,20)))` =
  [5,5,16,16,16,16,25,25,49,49,1,2,2,2,2,2,1x...] (material 5/16/25/49,
  everything else 1-2). Floor 1 = perturbation-visibility floor: knob tests
  prove all 48 knobs move `evaluate()` at +/-1, and the PST audit proved
  sub-1 steps are dead in integer math. Gains Spall/report-02:
  `a_k = 0.5/(k+1+10)^0.602`, `c_ik = c_base/(k+1)^0.101`.
  DEVIATION (documented in code): update scaled by c_base (step in
  normalized phi=theta/c_base units) — textbook `theta += a*g` would freeze
  queen-scale params (c~49 moves 1/50th of pawn-scale per iter, rounding
  kills them); with scaling every param moves ~a_k*y/2 of its own unit.
- GAME PAIRS: new bin `proto/src/bin/spsa_match.rs` (gate_tuned pattern:
  fixed d3 both sides, p1_parity, no TT, strict PLUS-white alternation,
  2M rail, 300-ply cap adjudicated by DEFAULT eval, seeded LCG book from
  the 24680 family, per-iter seed 24680+1000*(k+1)). PLUS=theta+c*delta vs
  MINUS=theta-c*delta, Bernoulli +/-1 (rng seed 7); `SPSA_SCORE` line parsed
  by driver; exit always 0 (lopsided split is data). +1 test
  (`plus_colors_alternate_and_balance`).
- PILOT 10 iters x 20 games = 200 games (spec's "400" double-counts: +vs-
  played directly, each game IS the two-sided measurement), wall 123s.
  Plus scores/20: 10, 9, 9.5, 10, 10.5, 10.5, 11, 10.5, 12.5, 8.5 (noise
  around 50%, plus lean mid-run, iter 9 y=-3). Step norms (c-units)
  0-1.84, drift 0 -> 2.99 c-units monotonic-ish, no param hit a bound
  (final e.g. pawn 98, queen 1006/964, pair 49, safety 1/0) — STABLE, no
  explosion. Log `p4/pilot/spsa.jsonl` (iter, a_k, c_decay, seed,
  score+/-, y, delta, theta, step_norm, drift) + per-iter theta/plus/minus
  .txt = drift-plot data. Best `p4/spsa_best.json` (p3-tuned schema).
- VERIFICATION GATE (final vs DEFAULT, gate_tuned, 100 games d3, seed 97531,
  fresh book): +13 =76 -11, 51/100 (51.0%), se 0.0246, CI +/-4.8%,
  Elo +7 +/-17, nodes DEF 10597 vs TUNED 9868, forfeits 0/0, wall 56.5s —
  nominal PASS (>=50%) but statistical wash (CI straddles 50%). Report only,
  NO promotion (needs margin over 200+ games with CI clear of 50%).
- LEAGUE-GATE FEASIBILITY (research, no code): VERDICT = NO-GO on direct
  integration, adapted gate instead. (1) `training/league.py` members are
  `{name, .pt torch weights, exported .bin, arch, PUCT hyper}`; games run
  through `target/release/selfplay` + `training/eval_server.py` (torch GPU,
  104-plane -> policy/value TCP protocol) and tactics through
  `target/release/tactics` on EPD suites; promotion needs H2H +100 Elo
  CI>0, tactics-no-regress, handicap>=40%, pareto, budget. (2) The AB proto
  has no net to field: no .pt/.bin, doesn't speak the eval-server protocol,
  runs alpha-beta not PUCT sims — and `nets/` is EMPTY (nothing to serve).
  An adapter would mean a foreign-engine mode in `selfplay.rs` + `league.py`
  (both `src/`+`training/`, out of scope and the wrong direction — league
  measures net strength). ADAPTED GATE (justification: league philosophy is
  "game results are the only strength signal; loss never promotes" — same
  signal SPSA optimizes): (a) SPSA vector beats P2-default AB over 200+
  games d3 with 95% CI clear of 50% (this pilot's 51.0% +/-4.8% does NOT
  clear it); (b) zero forfeit/node regression vs default (this pilot:
  0/0, 9868 vs 10597 nodes/move ✓); (c) agreement-vs-default sanity (no
  tactical collapse, P3-style agree numbers). Tactics-suite half has no AB
  runner yet (no EPD bin in proto) — deferred to P4b, not faked here.
- Tests: proto `cargo test` green 47 lib + 2 sparring + 1 spsa_match + 1
  calibrate (51 total, debug). Total wall ~3 min (123s pilot + 56.5s gate).

## 2026-09-22 — P4b SPSA full run 100x60 + verification gate (branch `p4b-spsa-full`; `p4/spsa.py` + `p4/full/` + `p4/spsa_best.json` + this file only; never `src/`, `training/`, `nets/`, root Cargo, GOAL.md/README/ROADMAP)
- START: DEFAULT params (pilot drift judged noise — documented choice, not pilot-final). Fresh streams: delta RNG seed 99 (pilot used 7), game-seed base 54680+1000*(k+1) = 55680..154680 (pilot used 25680..34680), so no iter reuses a pilot matchup. Same gains/perturbation rule as pilot (Spall a=0.5/A=10/alpha=0.602/gamma=0.101, c_base floor 1, normalized-phi update). 60 games/pair, strict PLUS-white alternation (30/30), d3 p1_parity no-TT, 2M rail. Box stayed healthy (load ~1.6), no reduction to 40 needed.
- RUN: 100/100 iters complete, 6000 games, wall 3391s (~56.5min, ~34s/iter), EXIT=0. Log `p4/full/spsa_full.jsonl` (pilot schema: iter,a_k,c_decay,seed,games,score+/-,y,delta,theta,step_norm,drift). Best-so-far (= max single-iter plus-share) checkpointed to `p4/spsa_best.json` EVERY iter (best+latest theta; kill-safe). No per-iter .txt (jsonl carries theta).
- LEARNING CURVE: flat — no signal. Plus-score first-10 avg 30.40/60 vs last-10 avg 30.90/60 (+0.5 game, noise). y-mean +0.18 over 100 iters, y>0 in 49/100 (coin flip). Best single iter 35/60 (58.3%) @k17; nothing after k17 beat it (83 straight iters). Step norms decayed with schedule (first-10 avg 1.02 -> last-10 avg 0.46 c-units) while drift random-walked 1.08 -> 10.39 c-units — motion without direction. 20 games/iter pilot understated noise; 60 games/iter confirms: eval-vector game results at d3 are too draw-heavy (~74% draws in gate) for 48-dim SPSA to bite at this budget.
- VERIFICATION GATE (best-so-far `p4/full/theta_best.txt` vs P2-default, gate_tuned, 300 games d3, fresh seed 313377, full log `p4/full/verify_gate.txt`): TUNED +41 =223 -36, 152.5/300 (50.8%), se 0.0146, 95% CI +/-2.9% (band [47.9%,53.7%] straddles 50%), Elo +6 +/-10, nodes DEF 11361 vs TUNED 11012 (no regression), forfeits TUNED 1 / DEF 2, wall 175.2s. Nominal PASS (>=150) but statistical wash.
- PROMOTION BARS: (a) CI strictly clear of 50% — FAIL (lower bound 47.9%); (b) forfeits <= default's — PASS (1<=2); (c) agree-bin sanity `agree theta_best val_fens --depth 2 --max 2000` = 88.45% vs pre-tune baseline 90.50% (`p4/full/agree_baseline.txt`) — PASS (delta -2.05pp, within 5pp; no personality collapse). DECISION: NO promotion — bar (a) fails; proto defaults untouched, no params diff cut.
- VERDICT: SPSA-on-game-results is FLAT at 6000 games (pilot wash replicated at 3x per-iter games and 10x iters). Next cheapest signal upgrade if P4 continues: (1) quiet-position-only matchups (draw rate is the noise floor — adjudicate/filter drawish books), (2) fewer dims (top-k material/mobility only) or bigger c on material knobs, (3) longer matches per iter (120+) — all need wall budget 3-5x this run. Do NOT re-tune blind at 60/iter.
- Tests: proto `cargo test` green 47 lib + 2 sparring + 1 spsa_match + 1 calibrate (51 total, debug) at start and end. Total wall ~60min (3391s run + 175s gate + ~1min agree x2).
