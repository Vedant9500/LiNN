# 08 — Self-play league rules (evolutionary loop spec)

Status: SPEC before first league run. Implements the intuition goal from
`03_EVOLUTION.md` + `04_PIPELINE.md` Stage B/C: a net searching at depth 5–6
must learn to sense threats at depth 8–9 (NNUE-style), not just memorize its
own shallow lines. Evolution selects for this; deep targets make it possible.

Constraint source: RTX 4060 8 GB + 6 CPU workers, batched GPU eval
(`training/eval_server.py`, ~0.04 ms/pos at batch-128). Pop 4–6, Micro 2.5M
default. Small wins ties (see `02_TINY_ARCH.md`).

---

## R1 — Fixed compute budget per net (user rule)

Each net gets the SAME budget per generation. No buying Elo with extra search.

- **Per-move cap:** `SIMS_MAX` evals (gen-0: 50). A move may use FEWER (see R3),
  never more. Counts every net forward on that move (PUCT leaves + root eval).
- **Per-game cap:** `SIMS_MAX × 300 plies` worst-case; games hitting the cap
  without termination are adjudicated (see R8), not extended.
- **Per-generation wall clock:** fixed datagen window (e.g. 24 h or 20k games,
  whichever first). Idle GPUs don't bank credit.
- **Deep-rescore quota (see R5)** comes OUT of the same budget: e.g. 90% moves
  at `SIMS_MAX`, up to 10% flagged positions re-searched deep. Total forwards
  per generation must stay within cap — deep insight has an opportunity cost.
- **Accounting:** eval-server batcher logs forwards/game/worker. Gaming the
  counter (extra quiescence net calls, hidden verifiers) counts against the
  cap. Classical no-net extensions (capture/check quiescence) are free but
  must be identical code for all nets in a generation.
- **Fitness includes efficiency:** `fitness = Elo − λ·log(params) − μ·ms/move`
  (`03_EVOLUTION.md`: λ=50, μ=2) PLUS `Elo-per-1k-evals`. A net that matches
  Elo on 30 avg sims beats one needing 50.
- **Shrinking budget ratchet (user rule):** the per-move CAP (`SIMS_MAX`)
  is headroom and stays score-gated (R2: 50→100→200 only on passed gates).
  The per-generation EFFICIENCY BUDGET — what nets are actually expected to
  spend — SHRINKS on every passed tournament and never relaxes:
  - `avg_sims_budget`: ×0.9 per passed tournament, floor 10 avg sims/move.
    G0 is anchored at 3c sign-off as `min(SIMS_MAX, dry-run mean avg-sims)`,
    so G1 must beat 90% of what G0 actually spent, not 90% of the cap.
  - `wall_window`: ×0.9 per passed tournament, floor 4 h (G0: 24 h or 20k
    games, whichever first). Fewer hours must still yield the game count —
    throughput gains pay for the shrink.
  - `ms/move` needs no explicit ratchet: fitness `−μ·ms/move` (μ=2) plus
    `Elo-per-1k-evals` already prices time; the shrinking sims budget drags
    ms/move down with it.
  - `rescore_quota` stays a PERCENTAGE (8%) of the generation budget, so it
    shrinks in absolute forwards automatically — deep insight gets dearer
    every generation, pressure to flag well rises with it.
- **Ratchet rules (anti-gaming):**
  - Shrink ONLY on a passed tournament (all R9 gates green), one knob at a
    time, logged in this file. Failed tournament → HOLD (budget stays; never
    relax upward — no budget bailouts for a regressing net).
  - Promotion requires budget compliance: avg-sims ≤ current budget
    (tightens R2.3). A net that needs more search than the budget allows
    FAILS even with +Elo — it bought strength with compute.
  - Floors are hard: avg 10 sims, 4 h window. Below the floor the ratchet
    stops; further pressure comes from puzzles/curriculum, not less compute.

Why: without a hard cap, selection just rewards "searched deeper".
With a cap, the only way to win is better priors / better value / smarter
allocation — i.e. intuition.

## R2 — Depth curriculum + deep-puzzle sprinkle (user rule)

Depth and puzzle difficulty RISE with generation score, never with wall time.

- **Gen-0 (G0):** datagen 50 sims, puzzles = mate-in-1 + WAC-easy only,
  10% of every replay batch (`puzzle_mix.py` TAG rows, `WW=0` so WDL stays pure).
- **Promote datagen 50 → 100 → 200** only when ALL hold:
  1. H2H vs previous gen ≥ +50 Elo (60-game paired, 95CI above zero),
  2. tactics no-regress (WAC/mini/blindspots, solved AT CURRENT sims),
  3. budget compliance (avg sims/move ≤ current generation budget, R1
     ratchet — the budget itself shrinks ×0.9 per passed tournament).
- **Puzzle sprinkle schedule (score-gated):**
  - G0–G1: 10% easy (mate-1, hanging pieces).
  - G2+: add 2–3% medium (mate-2/3, WAC-hard) — small dose, high weight on
    policy CE (puzzle rows are policy-only).
  - G4+: 1% deep (mate-4+, E-suite dragon/Scotch lines from NNUE hardening).
  - Cap puzzles at 15% of any batch. Puzzles teach threats; games teach play.
    Inverting the ratio produces a puzzle-solver that drops pieces in real games.
- **Never jump two depth steps.** Skipping 50 → 200 hides whether the net
  learned intuition or just got more search.

## R3 — Learned search allocation: the net decides where to look (user rule)

Within `SIMS_MAX`, each net controls extend vs prune per position. Required
mechanisms (all nets share the harness `src/search.rs`, differ only in
net-guided decisions):

1. **Policy narrowing:** search only top-k priors (k=16 default; Matilda:
   played move in top-16 99.9%). k itself is evolvable per net (8–24).
   Narrower + deeper per budget is the main efficiency lever.
2. **Confidence early-stop:** after `N_min` sims (e.g. 20), stop if root visit
   concentration high (top move ≥70% visits) AND policy entropy low AND
   `|Q_root − V_root| < 0.1`. Banked sims are logged, count toward efficiency.
3. **Uncertainty deepening (within cap):** spend saved sims where
   policy entropy high, visit distribution flat, or child values disagree
   (`max|Q_i − V| > 0.25`). This is "think harder in hard positions".
4. **Classical quiescence (no net, free):** capture/check/promotion
   extension at leaves via `qsearch` (`src/search.rs`: MVV-LVA ordered,
   stand pat, depth `--qdepth`, blended into backed-up values at weight
   `--qweight`), identical code for all nets. G1 A/B on micro-g2 @50 sims:
   q3/w0.7 → WAC 239 (+6, +16/−10 split), mini/blind no-regress; w1.0 hits
   249 but sidelines the value head (rejected for league — needs H2H, not
   WAC, per the anti-metric doctrine). League default qdepth=3 qweight=0.7
   (G0 datagen ran q0; tournament onward uses q3 — noted in HANDOVER).

Guardrails (prevent learned cowardice):

- No hard prune of checks, captures, or promotions from the candidate set —
  narrowing applies to quiet moves only.
- Minimum coverage: every top-k candidate gets ≥1 visit before stop.
- Log per-move: `sims_used, entropy, top1_visits%, stop_reason`. Nets that
  prune everything and blunder get caught by tactics gates (R9), not by fiat.
- Evolvable knobs per net: `k, N_min, entropy_threshold, c_puct`
  (PBT mutates these, not weights — `03_EVOLUTION.md` skip list stays).

## R4 — Terminal truth (anti-ceiling rule)

Value target = game RESULT (depth-∞), never shallow MCTS `Q`.

- Train `WDL-CE` on `1/0.5/0` only. Shallow `Q` may WEIGHT sampling priority,
  never replace the label. Otherwise the net ceilings at its own depth —
  the exact failure the intuition goal forbids.
- `cp-distill` target comes from the deep teacher (mix50-40 / depth≥16 LTC),
  never from self-search eval. Self-eval is the student, not the teacher.

## R5 — Selective deep distillation (how depth-5 learns depth-9)

Full-depth rescore of everything is unaffordable; rescore of nothing
caps the ceiling. Rescore the uncertain 5–10%:

- **Flag:** top-2 visits within 15%, or `|V_shallow − V_teacher| > 0.3`,
  or puzzle-miss positions. Join is (G, ply, uci): JSONL ply counts
  halfmoves before the move, row ply counts the move (hence +1), uci must
  match — the pre-2026-09-15 (G,ply) join missed by one and rescored the
  parent of each uncertain position.
- **Teacher:** 400–800 sims self-search OR Stockfish d12 / Lily deep / mix50-40.
  Teacher move + value OVERWRITES the shallow target for that row.
- **R5b visit-distribution target (AZ π):** every search move logs the full
  root visit vector (`visits` in JSONL). `pgn_to_rows --jsonl` attaches it
  as `PI=u:n ...` (same +1/uci join); policy loss is soft CE over π where
  present, hard CE on the played move otherwise (puzzles, legacy rows).
  Rescored rows get PI one-hot on the teacher move (overwrite semantic).
- **Budget:** teacher forwards deduct from the generation quota (R1). Nets
  that flag everything starve their own datagen — pressure to flag well.
- **Provenance:** each row logs `teacher={none,search400,sf12,mix50}`.
  Never mix teacher depths unweighted in one loss term (Lily v4/v5 lesson).

## R6 — Diversity: no single-line collapse

- Every generation: 30% games from the ECO book, switched colors,
  Dirichlet(0.3) at root in datagen, temp 1.0 → 0.2 anneal over first 20
  plies (`--greedy-after=20`). G1+: the book is `training/book_lichess.txt`
  (3153 lichess master-game lines, 4–16 plies, UCI, replay-validated at
  load via `--book-file`; built by `training/make_book.py` from
  lichess-org/chess-openings a–e.tsv — same family as the Kaggle
  all-chess-openings mirror). Pairs share a line (variance reduction);
  3153 lines ≫ 625 pairs so every pair opens uniquely. Exploiters use
  `training/book_dragon_scotch.txt` (101 Dragon/Scotch lines, R7 focus
  with variety). Builtin 26-line `src/openings.rs` stays the default
  (gates/tests) and the fallback when no `--book-file` is given.
- **R6a random prelude (G1 lesson):** `--prelude=6` uniform-random legal
  plies after the book (or from startpos). Policy-independent variety:
  when the supervised policy is near-delta (micro-g2 P(1.g3)=0.988),
  temp/Dirichlet sampling cannot diversify, so the harness RNG supplies
  unique lines (seeded per game; occasionally one-sided = conversion
  practice). `report_variety` in `league.py` prints unique-prefix counts
  per datagen file — near-duplicate output fails the generation.
- **R6b contempt (G1 lesson):** `--contempt=0.2` scores search-internal
  terminal draws −0.2 for the side that allowed them (mates unchanged).
  Net evals, JSONL values, and PGN labels stay calibrated (R4) — only
  visit shaping moves. Harness-level, identical for all nets (R1 fair).
  There is no reward scalar anywhere (WDL is a classifier, not REINFORCE;
  draw-aversion lives in search, never in value targets).
- **RNG rule (G1 lesson):** per-game RNG streams MUST differ.
  `XorShift64::new` diffuses seeds (SplitMix64); raw `seed.max(CONST)`
  clamping collapsed all 872 startpos games to one line. Same seed →
  same stream (R10 reproducibility kept).
- Novelty bonus in selection: beats-archive + unseen-ECO counts
  (behavior char = ECO, avg length, mobility).

## R7 — Anti-forgetting: archive + exploiters (AlphaStar-lite)

- Archive: last 15 checkpoints. Main plays 80% self / 20% archive via
  PFSP-hard (sample opponents proportional to win-rate vs main).
- 1–2 exploiters train ONLY vs current main (dragon Yugoslav, Scotch e5f4 —
  NNUE E-suite lines). A main that forgets old lines loses archive games
  and gets culled.

## R8 — Adjudication + PGN hygiene

- Adjudicate drawn: 5-fold-safe fifty-material / repetition via `HistoryBoard`
  (search-internal repetitions are DAG-cycle draws in `search.rs`, real-game
  repetitions are the outer board's job — don't conflate).
- Adjudicate won: only when deep teacher agrees at `|cp| > 800` for 4
  consecutive plies. Shallow eval never adjudicates (prevents "resign because
  I'm blind" data poisoning).
- **R8b resignation (AZ rule):** side to move resigns after
  `--resign-streak` (4) consecutive searched moves with `q_root` AND
  `best_q` under `--resign-v` (−0.9 ≈ 5% winrate), past `--resign-min-ply`
  (16) halfmoves. Dead tails burn sims for no signal — resigned games keep
  the result label (R4), only the forced tail is cut. Every 10th game never
  resigns (false-positive audit, AZ 10% rule; grep PGNs for `resigns`).
  Enabled in datagen AND tournaments (AZ resigns in matches too).
- Every game: full PGN with header
  `{gen, net, sims_used_avg, teacher_quota_used, seed, book_line}`.
  No header → row excluded from training.

## R9 — Promotion: H2H + tactics + efficiency (all three)

A net promotes iff ALL hold (60-game paired H2H, 15 openings × 2 colors × 2).
Tournament conditions (AZ eval hygiene): greedy max-visits from move 1
(`--greedy-after=0`), Dirichlet 0/0 — no exploration noise in gates.
Datagen keeps noise+temp; gates must not:


1. **Strength:** +100 Elo vs champ, 95CI above zero (paired colors).2. **Tactics no-regress:** WAC-300 / blindspots-9 / mini-10 at CURRENT sims.
   A net that needs 200 sims to hold what the champ holds at 50 FAILS.
3. **Handicap foresight:** candidate @50 sims holds ≥40% vs champ @200 sims
   (the direct "depth-5 senses depth-9" test).
4. **Efficiency Pareto:** not dominated on (Elo, params, ms/move, avg-sims).
   Loss/MAE never promotes alone (5+ documented reversals in NNUE).

Bottom-1 each tournament copies top-1 weights + mutates hyperparams only
(LR ×0.8/1.2, c_puct 1.5–3.5, temp ±0.1, R3 knobs). No weight crossover
(locked skip list).

## R10 — Reproducibility

Seeds logged per game (`--seed=`), game-disjoint train/val (mirror pairs +
transpositions never split across — the 2c 91.5% inflation lesson),
`.provenance` + `.sha256` per promoted net in `nets/` (same rule as NNUE champs).

---

## The loop (one generation)

```
for each net in pop(4-6):
  datagen (shrinking window+budget, fixed SIMS_MAX cap, R1/R6):
    selfplay --sims=SIMS_MAX --book=on --greedy-after=20 --workers=6
    → PGNs + per-move logs (R3) + uncertain flags (R5)
  rescore (≤8% rows, deduct quota, R5):
    deep teacher → overwrite policy/value target + provenance tag
  retrain (expert iteration, gradients INSIDE):
    loss = policy-CE + 0.5·WDL(result) + 0.15·distill-MSE + 0.10·mat
    replay = per-member FIFO window (current + last 2 gens, uniform shuffle,
    AZ-style continuous training from current weights via --init-from) +
    ≤15% puzzles topped up per retrain, never snapshotted (R2 schedule)
    + ≤20% fellow mains' rows pre-rescore (value sees off-policy lines;
    exploiters excluded, focus kept; G ids preserved so R10 holds)
    puzzle rows: policy-only (WW=0)
tournament (every 20k games):
  round-robin 50 games/pair @SIMS_MAX + handicap 50-vs-200 (R9.3)
  BayesElo + tactics @SIMS_MAX + efficiency/budget audit (R1 ratchet)
select (evolution OUTSIDE):
  Pareto cull + bottom-copies-top PBT mutate (hyperparams/R3 knobs only)
  archive push (15) + curriculum check (R2: unlock 100/200? harder puzzles?)
  + budget ratchet (R1: passed? shrink avg-budget+window ×0.9 : HOLD)
```

## Failure modes this blocks

| Failure | Blocked by |
|---|---|
| Shallow ceiling (net = its own depth) | R4 terminal truth + R5 deep rescore |
| Buying Elo with search | R1 hard cap + R9.4 Pareto |
| Single-line collapse | R6 book/noise/temp + novelty bonus |
| Forgetting old lines | R7 archive/PFSP + exploiters |
| Puzzle-solver that can't play | R2 15% cap + R9 H2H required |
| Resign-blindness poisoning data | R8 deep-teacher adjudication only |
| MAE-down/Elo-down promotion | R9 all-three gates |
| Val inflation via mirror leakage | R10 game-disjoint splits |
| Efficiency plateau (nets stop getting cheaper) | R1 shrinking budget ratchet + R9 budget-compliance gate |

## Open parameters (set at G0 kickoff, mutate after)

`SIMS_MAX=50, k=16, N_min=20, rescore_quota=8%, puzzle_mix=10% easy,
λ=50, μ=2, pop=4, tournament_every=20k games, handicap_bar=40%,
shrink γ=0.9, floors avg-sims 10 / window 4h,
G0 avg-budget=min(50, dry-run mean) fixed at 3c sign-off`.
Change only on a passed tournament, one knob at a time, logged in this file.
