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

- [x] **2d-1 search** (`src/search.rs`): batched PUCT + DAG table +
  Dirichlet noise + draw-aware values. Gate: ~~beats one-ply self 90%+~~
  search-50 vs one-ply 52 games **S37 O0 D15 unbeaten** (26 book lines ×
  switched sides, all unique). Bonus fixes: repetition-cycle guard (was an
  infinite loop → OOM), tree reuse, castle-square prior recovery.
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

## Speed: measured numbers kill the worry (2026-09-15, RTX 4060)

Micro forward latency (torch, CUDA): batch-1 **1.35 ms**, batch-8
0.155 ms/pos, batch-32 **0.064 ms/pos**, batch-128 **0.038 ms/pos**.
The "0.2 s/move" fear assumed scalar CPU (151 ms); batched GPU is ~40×
cheaper per position before any quant/SIMD work.

Throughput math (batched PUCT + 6 game workers): 100 sims ≈ 10 ms eval +
tree overhead ≈ 0.02–0.05 s/move → ~80 plies ≈ 2–4 s/game/worker →
**35–60k games/day**, headroom over the 20k tournament cadence. Early
league runs 25–50 sims + search-contempt (2–4× more). No millions of games
needed either: SL warm-start is done, and the 2026 single-GPU blueprint
(HybridChessNet) converges in 5 RL iterations × tens of games.

Missing piece (part of 2d-1): a **batched inference server** — Python torch
process serving leaf batches over localhost IPC, Rust search workers as
clients. Pure-Rust scalar stays the *ship* path (Phase 4); Python+torch is
the *train* path. No libtorch in Rust, ever.

## Lily integration (someday plan, staged)

Lily (`/mnt/data/lily`, read-only from here): full Rust engine — negamax +
PVS/LMR/NMP, Lazy SMP, incremental NNUE eval, UCI, selfplay harness
(`selfplay.rs`/`spcli.rs`), tactics suites. Same stack (cozy-chess 0.3),
so integration is glue, not surgery. NEVER edit Lily from LiNN sessions;
integration lands as Lily-side changes later.

- **Stage 1 (no Lily edits):** LiNN gets a UCI binary; H2H vs Lily via
  cutechess/ported `h2h_match.py`. This is 2d-2 and the Elo anchor.
- **Stage 2 (Lily reads LiNN):** `src/net.rs` is dependency-free beyond
  cozy-chess *by design* — vendor it into Lily; use LiNN policy for move
  ordering (better pruning, free Elo) and LiNN value as eval term /
  blunder check beside NNUE.
- **Stage 3 (hybrid):** Lily alpha-beta + LiNN policy ordering + NNUE eval,
  with LiNN MCTS as a UCI-selectable search mode (Eclipse/Matilda pattern
  at engine level).
