# 06 — Roadmap (gates are truth)

- [x] **Phase 0 — Guarded scaffold.** cozy-chess + legal-list mask +
  masked-random 100-game smoke, 0% illegal (`cargo test` 6 green,
  `cargo run --release --bin smoke`: 100 games, illegal=0). Fixed 1968 head
  deferred to Phase 1 (deliberate: legal-list ops make illegal unrepresentable).
- [ ] **Phase 1 — G1 800 Elo.** Nano 0.5M supervised on elite2 (policy acc
  ~35%), 50 sims, beats masked-random 90%. Nets versioned + hashed.
  - [x] 1a policy data: `elite_policy.py` + `ltc_policy.py` + `aug_policy.py`
    + `join_cp.py` (proof: LTC 500g→27k, elite 100g→3.9k, join 100%,
    mirror_bad=0 — see `training/README.md`).
  - [x] 1b dataset + Nano + train loop: `dataset.py` + `model_nano.py`
    + `train_nano.py` (proof: LTC 500g→54k aug rows, encode 100% kept,
    10ep loss 6.45→3.08, top1 6.1→22.9%, `cargo test` 6 green).
  - [x] 1c inference loader: `export_nano.py` + `src/net.rs` + `src/bin/infer.rs`
    (proof: 49 tensors load, torch↔Rust max-diff 5e-05 both stm orientations,
    startpos→Nf3, `cargo test` 12 green).
- [ ] **Phase 2 — G2/G3 1500–1800.** Micro 2–3M, distill from mix50-40,
  puzzle mix 10%, WAC ≥200/300, mini 9/10, E-suite green.
  - [x] 2a Micro model: `model_micro.py` (8xSE-ResNet128, 2,518,187 params)
    + `--arch nano|micro` in `train_nano.py` (proof: 2ep loss 8.23→5.30,
    top1 5.4→7.9%, ~11s/ep on 4060).
  - [x] 2b dataset v2 + puzzles: `puzzle_mix.py` (WAC 300/300) + M/WW labels
    + material head + WW-masked WDL, no-rescore distill locked (proof: mixed
    54.6k encode 100% cp 99.5%, 2ep loss 9.77→5.19, matMAE 1.22→1.12).
  - [x] 2c scale run: `filter_policy.py` + `balance_policy.py` +
    `scale2c.sh` (LTC 481k + elite 186k → bal 516k → aug 1.03M rows, Micro
    50ep loss 4.91→0.12, top1 19.4→91.5%, wdl 49→85%; val INFLATED by
    mirror-pair leakage — true number needs game-disjoint holdout in 2d).
  - [x] selfplay baseline: `src/bin/selfplay.rs` → PGN (micro-g2 54-move
    legal draw vs itself, temp-sampled policy, no search yet).
  - [x] 2d-1 PUCT search: `src/search.rs` (batched Evaluator trait, DAG +
    cycle-draw guard, tree reuse, Dirichlet) + `training/eval_server.py`
    (GPU batching, TF32 off) + 26-line ECO book (`src/openings.rs`,
    switched-side pairs) + parallel `--workers` + castle-square fix in
    `legal_logits` (cozy e1h1 vs trained e1g1). Gate: search-50 vs one-ply
    52 games S37 O0 D15, unbeaten, all games unique.
- [ ] **Phase 3 — G4 league.** PBT-lite pop-4, 20k-game tournaments, Pareto
  cull, 60-game paired promotion (+100 Elo, CI above zero).
  - [x] 3a league spec frozen: `docs/08_SELFPLAY.md` R1–R10 + G0 params
    (pop=4, SIMS_MAX=50, top-k=16, N_min=20, rescore 8%, puzzle 10% easy).
  - [x] 3b harness: per-move sim logging + avg-sims (`search::SearchStats`,
    JSONL sidecar), uncertain-flag hook (`flag_uncertain_teacher`), handicap
    `--w-sims/--b-sims`, PGN Gen/SimsUsedAvg/Seed/BookLine headers,
    eval-server forwards counter, `training/g0_dryrun.sh` + provenance.
  - [x] 3c G0 dry run green (2026-09-15): 4 clones × 8 paired @50 sims +
    50-vs-200 handicap proof, 36 games / 3369 logged moves, exit 0.
    Clones-only mean 48.59 → G0 budget anchored 48.59 (`g0dry/budget.json`;
    G1 must average ≤43.73). Uncertain 4.5% (in 8% quota), cap_ok=True,
    headers 36/36, ~23k games/day pace → 20k tournament ≈ 1 day.
  - [ ] 3d full league (in progress): R5 deep-rescore teacher, archive/PFSP
    + exploiters, Pareto cull, game-disjoint train/val fix (2c leakage),
    60-game promotion + tactics@low-sims gates. R1 ratchet enforced via
    `budget.py advance/check` (γ=0.9, shrink-on-pass / HOLD-on-fail).
    - [x] 3d-1 game-disjoint: `|G=id|` rows (`pgn_to_rows.py` always tags,
      parsers opt-in), TAG+G survive filter/balance/aug (mirrors keep source
      id), `split_games.py` (group-enforced, overlap reported, --strict-fen),
      `train_nano.py --val-prefix` (legacy random path warns). Proven on
      g0dry PGNs: 0 shared game ids across splits at npz level.
    - [x] 3d-2 tactics gates: `src/bin/tactics.rs` (bm solve + am avoid,
      --misses-out feeds R5) + selfplay `--book-only` (exploiter E-suite
      lines). Baselines micro-g2@50: WAC 233/300, mini 3/10, blind 8/9.
    - [x] 3d-3 R5 rescore: `training/rescore.py` (SF d12, (G,ply) join on raw
      rows, RESULT untouched, TAG=sf12, 8% quota, node accounting). Proven:
      70/134 rescored, bad_teacher=0, tags survive to encoded train text.
    - [x] 3d-4 league driver: `training/league.py` (init/datagen/tournament/
      tactics/promote/select/retrain) + selfplay `--opp-net` cross-net games
      + per-move ms. Smoked on /tmp/league0 (2×micro-g2): 4-game H2H +
      handicap plumbing correct, Elo exact (±95.4 for 2W2D), gates correctly
      FAIL a degenerate candidate, select copies champ + mutates hyperparams
      only, provenance records parent+mutation).
      NOTE: WAC@5=264/300 > WAC@50=233/300 — priors sharp, search adds noise
      at this level; gates compare AT SAME sims.
    - [x] G1 pop locked (A): m1/m2/m3 mains (c_puct 1.5/2.0/2.5) + e1
      exploiter (dragon/Scotch, vs main), all micro-g2 weights, champ=m1,
      state in `~/lily-data/linn/league-g1/`. 5k-game shakedown datagen next.
- [ ] **Phase 4 — Ship.** int8 quant, <10 ms CPU @200 sims, <15 MB,
  single static binary, CPU-only gates green.

Each phase ships only when doc checkboxes + gates update in the same change.
Nets promote on H2H + tactics, never on loss alone.
