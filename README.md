# LiNN — Lightweight intelligent Neural Network (chess)

Mission: a **small, laptop-friendly** neural net that *plays* chess (not just
evaluates it), learns from your 20M+ elite games, then improves itself by
self-play under explicit evolutionary pressure for **size, speed, tactics,
and soundness**.

Non-goals: beating Stockfish. Matching Leela-300M. Any net that needs a GPU
at inference time.

## Hard constraints (locked)

1. **Laptop-first:** CPU inference <10 ms/move at 100–200 MCTS sims,
   net file <15 MB, total RAM <500 MB. Train on RTX 4060 8 GB, play anywhere.
2. **Guarded:** the net NEVER decides legality. `cozy-chess` movegen is ground
   truth; net outputs masked policy logits over pseudo-legal moves only.
   Illegal-move rate is a metric, never a game loss (fallback = random legal).
3. **Small:** 0.5–5M params. Search gives ~800 Elo free — we buy Elo with
   search + data, never with width.
4. **Evolutionary, but with gradients:** weights learn by SGD (supervised →
   MCTS expert-iteration). *Evolution* operates one level up: population of
   4–6 nets, Pareto selection on Elo vs params vs latency, mutated
   hyperparams (PBT-lite). No NEAT/CMA-ES on weights (proven dead for chess
   at >10k params — see `docs/03_EVOLUTION.md`).

## Three projects, one rule

| Path | Role | Access |
|---|---|---|
| `/mnt/data/LiNN` (here) | Policy+value player net + self-play league + docs. All new work. | READ/WRITE |
| `/mnt/data/lily` | Reference engine: search, movegen, selfplay harness, tactics suites. | READ ONLY |
| `/mnt/data/NNUE` | Reference eval net + `bullet` trainer + champ `mix50-40` (teacher). | READ ONLY |

Why separate: Lily already plays with NNUE-eval + alpha-beta. LiNN adds what
neither has — a **policy head** (which move to play) trained on human elite
games, then self-played. It *distills from* the NNUE champ as value teacher,
it does not fork it.

## Layout

```
LiNN/
├── README.md               # this file
├── docs/
│   ├── 00_OVERVIEW.md      # what/why, Elo ladder, what success looks like
│   ├── 01_GUARDED.md       # rules guard, input encoding, action masking
│   ├── 02_TINY_ARCH.md     # laptop architectures (Nano/Micro/Small)
│   ├── 03_EVOLUTION.md     # PBT-lite league, efficiency/tactics/memory pressure
│   ├── 04_PIPELINE.md      # supervised → self-play → evolution, concrete cmds
│   ├── 05_RUST_STACK.md    # Rust vs C++ verdict + crates
│   ├── 06_ROADMAP.md       # gates + per-phase proof log
│   └── 07_BACKLOG.md       # game observations → ordered work items
├── src/                    # Phase 0 scaffold (guarded movegen + masking)
├── training/               # data + league scripts (code versioned, data ignored)
└── nets/                   # versioned champions only (+.sha256 + .provenance)
```

## Status

- Research complete (AlphaZero/Lc0, NNUE, Maia-3/Chessformer, CrazyAra,
  ViT-small, PBT/League, bullet) — see docs.
- Phase 0 SHIPPED: `linn` crate (`cozy-chess` guard + legal-list policy,
  6 tests green) + `smoke` 100-game gate (100% legal, 0 panics).
- Phase 1 NEXT: supervised Nano 0.5M → 800 Elo with 50 sims.

## Rules for agents

1. Build in `/mnt/data/LiNN`. Read Lily/NNUE for proven answers, implement here.
2. Never edit `/mnt/data/lily` or `/mnt/data/NNUE`.
3. Nets promote only on head-to-head + tactics guards, never on loss alone.
4. Every phase ships only when its doc checkboxes are ticked in the same change.
