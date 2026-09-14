# 03 — Evolution: PBT-lite league + multi-objective pressure

## What evolution is NOT here

- NOT NEAT (fails beyond ~1k params; chess needs 1M+; crossover of topologies
  + tiny populations = millions of games per +50 Elo; peaked ~1700 historically).
- NOT CMA-ES/OpenAI-ES on weights (`O(d²)` or random hill-climb; 10–100× more
  games than SGD beyond 10k params; sparse 1/0/−1 kills signal).
- NOT naive coevolution (cycles A>B>C>A, forgetting, no archive → oscillation).

## What it IS: gradients inside, evolution outside

```
inner loop (per net):  SGD on (policy CE + WDL + moves-left + aux)
                       ← MCTS expert iteration (search improves policy,
                          policy improves search — Lamarckian inheritance)
outer loop (league):   exploit (copy top-20% weights) + explore (mutate
                       LR, c_puct, temp) — Population-Based Training
                       + Pareto cull on (Elo, params, ms/move)
                       + novelty bonus (unseen ECO, beats archive)
```

This is AlphaZero's loop + AlphaStar's league + Jaderberg PBT, shrunk to
1 GPU + 16 CPUs.

## League (pop = 4–6, hobby AlphaStar)

- 1 MAIN: 80% games vs latest self, 20% vs archive (PFSP-hard: sample past
  opponents proportional to win-rate vs main — fixes forgetting).
- 1–2 EXPLOITERS: init from supervised base, train ONLY vs current main
  (find blind spots; e.g. dragon Yugoslav, Scotch lines from NNUE E-suite).
- ARCHIVE: last 15 checkpoints, plus forced-opening book (30% games start
  from book position, first 10 moves) + Dirichlet noise + temp 1.0→0.2 anneal.
- Every 20k games: round-robin 50 games/pair @100 sims, BayesElo. Bottom-1
  copies top-1 weights + mutates (LR ×0.8/1.2, c_puct 1.5–3.5, temp ±0.1).

Expected throughput on your box: 5–10k self-play games/day @50–200 sims
(1 GPU + 6 CPU, batched MCTS). Same rate as Lc0-contrib hobby runs.

## Evolutionary pressures (explicit, measurable)

1. **Efficiency (selection, not gradient):**
   `fitness = Elo − λ·log(params) − μ·ms_per_move`
   (start λ=50, μ=2). Every 5k games: kill Pareto-dominated nets.
   This is NEAT's minimal-start idea reused correctly — small wins ties.
2. **Tactics (gradient + selection):**
   - Gradient: replay mix 90% self-play + 10% Lichess puzzles; weekly
     1-epoch fine-tune on 50k puzzles (+50–100 Elo proven).
   - Selection gate: WAC-50k, blindspots 9, mini 10 must not regress
     (copy NNUE guards; current champ: WAC 223/300, blind 6/9, mini 9/10).
3. **Memory (gradient):** history-8 input + repetition/moves-left heads;
   metric: repetition-detection acc ≥95% on holdout.
4. **Diversity/novelty (selection):** behavior char = (ECO code, avg length,
   mobility). Bonus for beating archive + playing unseen ECO. Prevents
   single-line collapse without full POET/QD machinery.

## Don't shape win/loss with material hacks

Causes horizon greed. Use auxiliary heads (material-count, moves-left) for
gradient + keep game result pure (1/0.5/0). PPO/A2C-from-scratch without
search plateaus ~1700 — MCTS expert iteration is the only path to 2000+.

## Skip list (locked until G4 green)

NEAT/CMA weight evolution, LSTM/GRU recurrence, full POET environment
coevolution, PPO-from-scratch. Each has a documented failure mode at this
scale; re-propose only with H2H evidence.
