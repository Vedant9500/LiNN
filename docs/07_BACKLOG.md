# 07 — Backlog: game observations → work items, one at a time

Source game: `~/lily-data/linn/micro-g2-game1.pgn` (micro-g2 vs itself,
temp-0.5 one-ply policy, no search). Work top-down; each item ships with its
gate before the next starts. Tactic pressure lives in the evolutionary loop
per `03_EVOLUTION.md` (gradient: 10% puzzle mix + weekly fine-tune; selection:
WAC/blind/mini no-regress gates) — not as a separate phase.

## What the game showed

Strengths (keep): legal 108/108 by construction; coherent opening (fianchetto,
development); captures hanging pieces (`21. Nf6+`, `22. Qxb7`, `27. Bxg6`);
sometimes matches engine moves — policy imitation works.
Flaws (fix): no calculation (one-ply blunders invisible to it); threefold
drift (`51. Nh7+ Kg7 52. Ng5 Kf6 ...`) — no repetition-awareness, no contempt;
single line (temp sampling only); value heads (WDL/cp/material) idle.

## 2d search decision (researched 2026-09-15, verdict: MCTS stays)

| Alternative | Verdict |
|---|---|
| Pure alpha-beta | Needs a *cheap* eval; our value head costs 151 ms/node scalar. Rejected as primary (it is Lily's job, and Lily exists). |
| Likelihood Search / LKS (CatGPT) | Targets MCTS failure modes at high node counts, GPU-batched. One-project experimental — watch, don't adopt. |
| Best-first / proof-number search | Great for forced mates, weak for general play. Rejected as primary. |
| Beam / greedy policy | What we have now, minus sampling. The baseline, not the fix. |
| **Batched PUCT + policy narrowing + quiescence + classical verifier** | **Adopted.** See below. |

Why MCTS survives: every 2024–2026 result (Lc0, CrazyAra, HybridChessNet,
Matilda's Lc0 backend) uses policy+value + MCTS — no alternative beats it
for net-guided play. Our problem isn't MCTS, it's *unbatched scalar
inference*: 151 ms/forward on CPU vs ~1–2 ms amortized batched on the 4060
(student replication: no batching leaves the GPU idle; Lc0 batches 8–256).
Speed comes from batching, not from a different algorithm.

Adopted 2d search = five pieces, in order:
1. **Batched PUCT-MCTS** (the fix that matters): collect leaf positions
   across sims, evaluate in GPU batches. 100 sims × ~2 ms ≈ 0.2 s/move.
2. **Policy narrowing**: search only top-k policy candidates (Matilda
   evidence: played move is in top-16 99.9%) — narrower + deeper per budget.
3. **Quiescence**: cheap classical capture-check extension at leaves
   (no net calls) for tactical stability.
4. **Alpha-beta verifier** (Eclipse pattern): shallow classical search
   alongside MCTS as a blunder safety net; corrects the move when it finds
   a tactic the tree missed.
5. **Search-contempt scheduling** (2025, +70 Elo over PUCT at equal compute
   for training-game quality): asymmetric sim counts tune the w-d-l spread
   of self-play games — cheaper, better league data on one GPU.

## Ordered backlog

- [ ] **2d-1 search** (`src/search.rs`): batched PUCT + DAG table +
  Dirichlet noise + draw-aware values. Gate: beats one-ply self 90%+.
- [ ] **2d-2 honest numbers**: game-disjoint holdout top1 (true value vs
  the inflated 91.5%) + H2H vs masked-random + Lily tiers (Elo anchor).
- [ ] **2d-3 play hygiene**: repetition-avoidance/contempt, opening
  book-or-high-temp first moves, 50→200 sim scaling, WDL/cp at root.
- [ ] **2d-4 tactics gates**: WAC ≥150/300, mini, E-suite (needs 2d-1).
- [ ] **2e puzzle DB**: Lichess puzzle corpus download → real 10% mix
  (now 300 WAC rows in 1M). Moves WAC, feeds league fine-tune.
- [ ] **2f data scale**: elite-full 7M + LTC-full — BLOCKED on disk
  (5.8 GB free, rows cost 6.6 KB mmap; ceiling ≈1.5M). Needs freed space,
  a second drive, or a streaming loader.
- [ ] **Phase 4 speed**: batching done in 2d-1; int8 + SIMD → <10 ms
  (enables 200 sims on laptop CPU).
- [ ] **Phase 3 league**: PBT-lite only after 2d gates green (else the
  league optimizes noise).
- [ ] **Net size**: Micro 2.5M stands through 1800+. Scale params only on
  a documented plateau with 400 sims + green tactics.
