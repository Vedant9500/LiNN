# 00 — Overview: what LiNN is and how it wins on a laptop

## Problem

You have ~20M+ elite games (Lichess elite `nuriyev/lichess-elite`, 26.3M games
streamed; processed `elite2` 7.3M positions + LTC 34M in `~/lily-data/`).
You want a net that (a) already knows the rules, (b) learns *how to play*
from that data, (c) keeps improving by playing itself, (d) stays tiny.

## Key insight: don't scale the net, scale the search + data

Measured results (2024–2026 literature, all CPU-relevant):

| Target | Cheapest recipe | Params | CPU/move | Data |
|---|---|---|---|---|
| 800 | 1M policy net + 25 MCTS sims | 1M | <5 ms | <1M games |
| 1200–1500 | 3–5M net + 50–100 sims, or NNUE-256 + alpha-beta | 3–5M | 5–15 ms | 2–5M games |
| 1800 | ViT-small 2.6M searchless, or 5M + 100 sims | 3–5M | 10–30 ms | ~300M positions |
| 2000+ | 10–12M + 400–800 sims, or NNUE-1024 + full search | 10M | 50–200 ms CPU / 5 ms GPU | your 20M games suffice |

Search alone is worth ~800 Elo (25 sims 1327 → 800 sims 2175 on the same
11.7M net). So LiNN stays at **0.5–5M params** and buys Elo with MCTS sims.

## What LiNN is (vs Lily vs NNUE)

- **NNUE (`/mnt/data/NNUE`):** eval-only `P → cp`. No policy. Needs alpha-beta
  to play. Champ `mix50-40` is our **value teacher**.
- **Lily (`/mnt/data/lily`):** full engine (alpha-beta + NNUE + personality).
  Our **search + tactics-guard reference** and sparring partner.
- **LiNN (here):** policy+value `P → (move distribution, WDL)`. Plays with
  PUCT-MCTS. Only new weights in the project.

## Elo ladder (gates, not wishes)

- [ ] G0 guarded: masked random policy, 100% legal, plays full games (~400 Elo).
- [ ] G1 800: Nano supervised, policy acc ~35%, 50 sims, beats masked-random 90%.
- [ ] G2 1500: Micro supervised, acc ~50%, 100 sims, WAC-50k ≥150/300.
- [ ] G3 1800: + puzzle fine-tune + 200 sims, WAC ≥200/300, mini 9/10.
- [ ] G4 2000+: self-play league (PBT-lite), 60-game H2H promotion, tactics hold.

Promotion rule (copied from NNUE project): MAE/loss never promotes alone.
Need **H2H wins + tactics guards + tree-size sanity** together.

## Why evolution (and what it actually means here)

Weights learn by gradient (only sample-efficient path at 1M+ params).
Evolution operates on the *population*:

- 4–6 nets (main + exploiters + archive of last 15).
- Every 20k self-play games: round-robin @100 sims, BayesElo.
- Bottom copies top's weights, mutates hyperparams (LR, c_puct, temp).
- Pareto kill: dominated on (Elo, params, ms/move) is deleted.
- Novelty bonus: beats archive + plays unseen ECO openings.

Detail: `03_EVOLUTION.md`.
