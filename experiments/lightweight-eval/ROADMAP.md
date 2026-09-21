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
- P3 Texel-tune vs SF — tune eval weights onlahar labeled positions against
  Stockfish scores. Entry: P2 gate passed. Exit: tuning improves
  prediction error on held-out set, no search-neutral regression.
- P4 SPSA/league-gate — self-play SPSA + league qualification before any
  default-engine swap. Entry: P3 held-out win. Exit: league gate green.
