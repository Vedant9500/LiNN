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
