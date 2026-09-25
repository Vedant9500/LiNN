# GOAL — Lightweight parametric evaluator + fast search (no NNUE)

## Objective
Test idea: replace NNUE with ~30 tunable numbers (piece values mg/eg, PST anchors, mobility slopes, pawn/king/rook terms, tempo) + tapered eval, tuned to Stockfish scores via Texel/SPSA, paired with fast AB stack (PVS+NMP+LMR+aspiration+TT+quiescence). Research eval params, tuning pipeline, fast search, sequence/history-without-NN. Log all reports under experiments/.

## Baseline (pinned)
- Commit: working-tree baseline pre-merge (only `?? experiments/lightweight-eval/` untracked; `git diff --stat` empty).
- Harness: `cargo test` (~32 green per scout), `cargo run --release --bin smoke`, `training/league.py tournament/tactics`.
- Codebase: src/search.rs (1287 lines, PUCT-MCTS + qsearch :442, no AB/PVS/NMP/LMR), src/net.rs (1128), src/board.rs (187); nets/ empty.

## Guardrails
- cozy-chess ground truth (board.rs:67-72 illegal panics); masked policy only (policy.rs:51, search.rs:541); lily/NNUE READ ONLY; R9 promote=H2H+100 Elo+tactics+hc≥40%+Pareto.
- No src/tests/CI/harness edits (research-only iter); diff budget <=200 lines / <=5 files; one change per iteration.

## Attempt (Iter 1-2 + P1 prototype + P1b research)
- 5 streams: scout + eval-params + tuning + fast-search + sequence/history (isolated branches, background).
- Secretary merged 4 drafts (+scout) into experiments/lightweight-eval/: 00_INDEX:12, 01:25, 02:23, 03:19, 04:13 = 92 lines total, 5 files.
- Fresh verifier: PASS (only `?? experiments/lightweight-eval/`, harness touched N, src refs spot-checked, conflicts none; minor flags: 04 "+99% AB gains" vague, 03 "~151ms fwd" from draft unverified locally).
- P1 prototype built (`proto/` ab-proto): tapered eval + negamax + qsearch.
  Verifier FAIL (missing drawn-root + in-check cases) -> bugfix in
  `search.rs` (fifty-move/insufficient-material root None, qsearch
  no-stand-pat-in-check + all-evasion search, ordering 325/325/975):
  now 10/10 green.
- P1b adaptive-depth research: read singular + time-manager drafts, wrote
  `05_adaptive_depth.md` (extensions ranked, TimeManager design, formulas;
  no src changes, no invented numbers).
- P1b implemented + DONE: ID + TimeManager + aspiration ±25 + easy-move K=3
  (`proto/src/search.rs` + `timeman.rs`); FixedDepth(0) greedy-parity fix
  (`max_depth.min(1)` start, search.rs only) + depth-0 regression test.

## Metric
- Completeness 5/5 files, 92/200 lines, verifier PASS, harness untouched. No Elo claim (research phase).
- Prototype: `proto/` 10/10 green (eval 3 + search 7); bench release
  re-run startpos d1-d4 nodes 40/510/5706/51844, NPS ~1.36/2.73/3.33/2.73M.
  Root `cargo test` 40+1+3=44 green, league untouched.
- P1b: `proto/` 19/19 green; release bench startpos d4 51844 nodes
  ~2.9M NPS; 1s-clock run respects max (200ms ≤ max 200ms); root harness
  44 green per prior secretary.

## Decision
- KEEP experiments/lightweight-eval/ (working tree, uncommitted). Reverted nothing (no competing variants). Next: cheapest-Elo prototype 01-Phase-B + 04-E3, then Texel pipeline per 02.
- P1 exit met (tests green + bench recorded). P1b research done; next
  implement P1b exit: ID + TimeManager + aspiration + easy-move, bench
  mode never truncates. Main-engine swap still gated (P4 league gate).
- P1b exit met (ID+aspiration pinned to legacy, easy-move fires, clock
  caps respected, bench never truncates). Next: cheapest-Elo prototype
  01-Phase-B + 04-E3, then Texel pipeline per 02.
- RL bestmove_reward docs: new experiments/rl_bestmove_reward/ (README reward
  formula, METHODS PPO/GRPO+KL, DATA R1/R2/R3+hybrid+curriculum, CONTINUAL
  unfrozen+replay, ROBUSTNESS anti-draw-hack, NEXT_STEPS). Docs-only, no
  src/tests/CI edits. Note: 6 new untracked files exceed <=5-file budget by
  one; merger may fold NEXT_STEPS into README to return to 5.
- Attempt: rl_bestmove_reward Formula-A rewrite (6 files: README/METHODS/DATA/CONTINUAL/ROBUSTNESS/NEXT_STEPS).
- Metric: 6/6 files ≤36 lines each (159 total), docs-only, no src/tests/CI edits, no push.
- Decision: KEEP experiments/rl_bestmove_reward/ as research notes; next per NEXT_STEPS.md build order (sf_spar.py first).
- Correction: stale 6-file/159 counts superseded — 4 files (README 42, METHODS 30, CONTINUAL 36, ROADMAP 41 =149 + GOAL diff 8 =157, 5 paths).
- Metric: 4/4 files ≤42 lines each (149 docs total, 157 with GOAL diff), docs-only, no src/tests/CI edits, no push.
- R9 gates per training/league.py:555-590: H2H+100 CI>0, tactics-no-regress 98/8/7@50 (rebaselined 2026-09-23 post-Sep17 engine change; was 239/3/8), handicap>=40%, Pareto non-dominated, budget avg_sims<=budget.
- Roadmap P0-P4 per ROADMAP 41: P0 sf_spar.py first, P1-P4 follow NEXT_STEPS build order with budget.py:43-52 shrink-on-pass.
- Decision: KEEP experiments/rl_bestmove_reward/ as 4-file research notes; next build sf_spar.py first under R9 gates.
- RL arc done 2026-09-25 (RESULTS.md in experiment dir): sf_spar + mix_hybrid
  + shadow + nightly(bf16) + grpo + robust all built, verified, self-tested.
  GRPO iters 1-6 (K=8->16, dense shaping from iter6): H2H -76.5/-17.4/-0.0/
  +17.4/-40.7/-46.6 (noise ~+-70, plateau), tactics 56-60 (bar 98/8/7,
  rebaselined post-Sep17 engine change), KL ~0 (iter6 0.022 in-band).
  Blundermine sign bug found+fixed (experiment-local copy). λ=1e3/lr=1.5e-4
  pinned. Next: anti-draw pressure, then P2-hybrid retrain; H2H promotion
  + merge-Elo + λ-vs-WAC stay live-gated.
- Decision: KEEP all + training/sf_spar.py; COMMIT this session.
