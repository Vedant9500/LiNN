# Roadmap: lightweight-eval → gated engine eval

- P0 research — DONE. 92-line pack (`00_INDEX.md` + `01..04_*`): eval
  params, Texel-vs-SF tuning, fast-search pattern, sequence history.
  Exit: pack reviewed in.
- P1 prototype — DONE (this crate). Tapered MG/EG eval + plain alpha-beta
  + quiescence, 10 tests green (incl. drawn-root-None + evasion-search fix),
  bench to depth 4.
  Entry: P0 done. Exit: `cargo test` green, bench numbers recorded — MET.
- P1b adaptive depth + time — research DONE (`05_adaptive_depth.md`, no src
  changes). Entry: P1 exit met + singular/time drafts available. Exit:
  ID + TimeManager(optimum/maximum) + aspiration(+-25cp) + easy-move(K=3)
  implemented, bench mode never truncates, `cargo test` green, bench logged.
- P2 strength — +pawn-hash/mobility terms, transposition table, PVS, NMP/LMR.
  Entry: P1 bench accepted. Exit: beats P1 at equal nodes + Elo gate vs
  main engine at fixed time.
- P3 Texel-tune vs SF — CLOSED (negative result, 2026-09-21). Two full attempts
  on 200k deep-label positions: (a) 30 params: val MSE -3.6%, MAE +2.5%;
  (b) retry with fixed PST knobs + king-safety + passer terms + taper splits
  (48 params): MSE -4.9%, MAE +2.2%, gate 46.5% FAIL. Measured linear ceiling
  ~130cp MAE; tuned eval statistically tied with defaults, NOT promoted.
  Lesson: deep-search labels embed knowledge static linear eval can't fit;
  MSE (ranking) improves while point-MAE doesn't. Entry was P2 gate passed.
  Exit NOT met — closed, not promoted.
- P4 SPSA/league-gate — CLOSED (verdict: keep defaults, 2026-09-22). Pilot
  (10x20) + full run (100x60 = 6000 games): learning curve flat (30.4->30.9,
  y-mean 0.18), 300-game fresh-seed gate 50.8% CI straddles 50%, Elo +6 +/-10.
  NO promotion. Diagnosis: ~74% draw rate at d3 is the noise floor for
  48-dim SPSA; both tuning paradigms (Texel labels, SPSA results) agree the
  hand-set params are at the local optimum. Remaining Elo is in SEARCH
  (selectivity/NPS/SMP per LILY_REBUILD_SPEC §6), not eval weights.
