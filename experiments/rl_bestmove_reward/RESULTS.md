# RL Best-Move Reward — Results (P0 → GRPO-6)

Date: 2026-09-23/25. Code: this dir (grpo.py, nightly.py, shadow.py,
mix_hybrid.py, robust.py, blundermine.py) + training/sf_spar.py.
Data: ~/lily-data/linn/grpo-{1..6}/, nightly-g4. Anchor throughout: m1.

## Phase gates (all green where demoable)

- P0: SF19 pinned (d6 0.7ms / d12 11ms, threads 1, hash 128); cargo 44 green.
- P1: sf_spar.py (Formula A, d6 dense + 8% d12, 1.58ms/move, repro-identical).
- P2: mix_hybrid.py (shares 58.1/17.7/17.7/6.6 in band; split overlap 0;
  wdl-weights correct). Chain-distill verdict: useful for the 5-8% slot via
  adapter (TAG=puzzle, deepest-per-FEN, T=175).
- P3: shadow.py (LoRA-r8 4954 params, EWC, KL) + nightly.py (bf16 2.6x,
  replay/Fisher/canary/merge). λ sweep: 1e3 holds tactics; lr halved to
  1.5e-4 on KL breach (0.136 -> 0.085, GO).
- P4: robust.py (ladder/fortress/antistall/tbdrills/entropy/curriculum/
  ratchet) all verified on real data.

## GRPO iterations (K=8 iters 1-3, K=16 iters 4-6; 15 lines; lr 1e-4, lam 1e3)

| iter | update | H2H vs m1 | tactics | KL / champ-drift |
|---|---|---|---|---|
| supervised LoRA (3ep, same data) | — | -76.5 (8-31-21) | 57/8/7 | 0.153 breach |
| 1 (K=8) | GO | -17.4 (11-35-14) | 58/8/7 | ~0 |
| 2 (K=8, black-only*) | GO | — | — | ~0 |
| 3 (K=8, bilateral) | GO | -0.0 (13-34-13) | 58/8/7 | 0.0001 |
| 4 (K=16) | GO | +17.4 (16-31-13) | 56/8/7 | ~0 |
| 5 (K=16) | GO | -40.7 (8-37-15) | 56/8/7 | ~0 |
| 6 (K=16, dense shaping, 4x step) | GO | -46.6 (8-36-16) | 60/8/7 | 0.022 / 0.027 |

*iter-2 rows were black-movers-only (since fixed: bilateral sampling pinned
via RL_EVERY/RL_MIN_PLY + side-coverage diag + content-verified join).

R9 (+100, CI>0) never in reach; 60-game CIs are +-70-90. Trajectory
-76 -> -17 -> 0 -> +17 -> -41 -> -47 reads as noise around ~-20, not climb.
Draw rate crept 52% -> 62%: suspected don't-lose bias (next lever).

## Tactics baseline

league.json gate rebaselined 2026-09-23: 239/3/8 -> 98/8/7 @50 (code 2a8556f;
Sep-17 ValueHead fix moved all scores ~0.58x; verified m1 reproduces 58
twice). Fresh ladder: m1 58/8/7, m2 90/8/7, m3 98/8/6, e1 58/8/7.

## Bugs found by verification (all fixed, all with tests)

1. blundermine.py stm_cp returned SF side-to-move cp as white-relative:
   decay leaderboard inverted (Q-hang -8.7 missed, 1.e4 +0.63 phantom).
   Fixed in experiment-local copy; 8/8 vs 4/8 swing capture. training/ copy
   untouched (G2/G3 blunders.txt mined buggy — re-mine before P2 retrain).
2. sf_spar pawns-vs-cp unit bug (everything "best") + TT bleed (44cp same
   FEN) -> per-game ucinewgame, repro-identical.
3. shadow.py attach_lora stranded adapters on CPU for CUDA models.
4. nightly.py NaN C handling, Fisher single-head coverage, merge gate now
   agreement-based, memmap batch assembly 3.0s -> 0.33s.
5. grpo.py join: centering asserted on rows not episodes; rounding tolerance;
   sampling flags single-sourced after 3 desyncs.

## Pinned nightly config

LoRA-r8 heads-only, lam=1e3, lr=1.5e-4 (3e-4 breaches KL over 3ep),
KL beta=0.02, bf16 compute / fp32 masters+Fisher+KL+merge, replay-keep-3
(wired, single-source runs so far), EWC anchor=birth, trust region chained
per iteration + champ-drift guard (WATCH >0.2; observed <=0.03).

## Open next (in order)

1. Anti-draw pressure (reward-side; tests the plateau hypothesis).
2. P2-hybrid full retrain as fresh init (genuine new information).
3. 120-game H2H when a promotion case needs proving; H2H promotion,
   merge Elo-neutrality, λ-vs-WAC all still live-gated (need games).
