# Adaptive depth + time management (research, no src changes)

Status 2026-09-21: synthesis of `singular_draft.md` + `timeman_draft.md`
(research inputs in /tmp/opencode/, not committed). No `proto/src/` changes.
Target: fixed-depth bench + clocked play for `proto/src/search.rs`
(negamax + qsearch, MVV-LVA, stand-pat, Q_MATE=100_000, Q_MAX_PLY=16;
no TT/PVS/NMP/LMR).

## 1. Extensions ranked (Elo/line)

1. **Check + one-reply extension, 1 ply — DO FIRST.** Extend when giving
   check, when side to move is in check (evasion), or when exactly one
   legal move exists. Replies to check are few so no explosion; otherwise
   horizon effect hides mates. Cap with `extensionsUsed < 2*rootDepth`
   (or `ply < 2*rootDepth`, `depth = min(depth, MAX_PLY-1)`); optional
   SEE-negative-check exclusion (Hyatt/Crafty: do not extend losing
   checks). Prerequisite qsearch-in-check fix (no stand-pat while in
   check; search all evasions) is already in `search.rs:143-165`.
2. **TT-singular-lite + multi-cut prune — DO SECOND, needs TT.**
   Gate: non-root, candidate == TT move, TT bound LOWER, TT value valid
   and non-mate, depth >= ~6, TT depth >= depth-3, no excluded-move
   recursion. Toy params: `sBeta = ttValue - depth*12`;
   excluded null-window search at `(depth-1)/2`; extend 1 ply if singular
   (2 plies if far below margin); multi-cut `if (value >= beta) return
   value`. Skip on mate scores; no recursion via excluded-move flag.
   Until minimal TT (key+move+value+bound+depth) lands, skip — check
   extension alone covers Fool's-mate-class lines.
3. **SKIP for now:** mate-threat extension (needs null-move pruning, which
   proto lacks); recapture extension (proto qsearch already covers
   captures/recaptures; modern engines rate it weak); fractional plies.

Explosion guards: per-path cap, no SE recursion, mate/TB scores excluded,
depth floors, SEE guard on checks, shuffling guard, Q_MAX_PLY cap kept.

## 2. Minimal TimeManager design (bench AND clocked play)

```rust
pub struct Clock { pub white_ms: i64, pub black_ms: i64, pub winc_ms: i64,
                   pub binc_ms: i64, pub movestogo: Option<u32>,
                   pub overhead_ms: i64 /* default 10 */ }
pub struct Limits { pub clock: Option<Clock>, pub fixed_depth: Option<u32>,
                    pub max_nodes: Option<u64>, pub movetime_ms: Option<i64> }
pub struct TimeManager { pub optimum_ms: i64, pub maximum_ms: i64,
                         pub start: Instant, pub nodes: u64,
                         pub best_stable: u8 }
```

- Bench mode (`clock=None, fixed_depth=Some(d)`): manager disabled except
  node counting + easy-move statistics logged, never truncates. Keeps
  current `search_best_move` reproducible.
- Clocked play: iterative-deepening loop with aspiration; after each
  completed iteration update stability counters; break on easy-move exit
  or elapsed >= optimum; inner search polls `must_stop` every 1024-2048
  nodes and aborts to prior-iteration best move.
- Node counting stays via existing `NODES` atomic; add per-root-move
  effort counts for later effort scaling.
- Easy-move early exit (between iterations only): single legal move, or
  same best move K=3 iterations + score stable within ~1/4 pawn + no
  fail-high/low + (mate found or elapsed >= optimum/4). Converse: on
  fail-low / score drop, extend (finish iteration, ignore optimum once).
- Supporting mechanisms: iterative deepening as effort probe (prior PV/TT
  move first), aspiration windows as cheap/expensive detector, LMR as
  implicit adaptivity (phase 2), IID-lite for ordering without TT move
  (phase 2).

## 3. Formulas (Stockfish/CPW values, scaled to ab-proto eval P=100)

- Baseline (CPW): `target = base/20 + inc/2` (sudden death: base/moves_left).
- Stockfish sudden-death shape: optimum/maximum derived from time left,
  movestogo, overhead, and ply-dependent scales; ponder adds ~1/4.
- Dynamic total-time shape (per completed iteration): optimum scaled by
  falling-eval, time-reduction (stable-best), best-move-instability, and
  node-effort terms. Phase 1 implements only optimum/maximum +
  stable-best and falling-eval lites; effort term waits for TT/root counts.
- Single legal move: small cap; mate found stops immediately.
- Aspiration phase 1: `delta0 = 25cp`, widen failed side only
  (`delta += delta/4 + 2`); depth-1 iterations use full window.

## 4. Roadmap for ab-proto

1. ID + node-pollable stop + `TimeManager{optimum,maximum}` (CPW baseline;
   repeat prior PV first — most of TT-repetition benefit at root).
2. Aspiration (+-25cp) + easy-move rule + single-move/mate exits.
3. TT (hash move first) -> check/one-reply extension -> IID-lite ->
   LMR-lite -> singular-lite + dynamic time terms.

## Sources

- CPW: Singular/Check/One-Reply/Recapture/Mate-Threat Extensions,
  Multi-Cut, Extensions (Moreland), Time Management, Iterative Deepening,
  Aspiration Windows, IID (chessprogramming.org, CC BY-SA 3.0).
- Anantharaman/Campbell/Hsu 1988 + 1991; Hsu 2002 Behind Deep Blue;
  Bjornsson/Marsland multi-cut; Donninger 1993; Heinz 1997 DarkThought;
  Beal & Smith 1995; Hyatt 1984; HGM IID quote.
- Stockfish master `src/search.cpp` (singular/beta margins, extension,
  multi-cut, negative ext, shuffling guard) and `src/timeman.cpp`
  (optimum/maximum, overhead, ponder) + SF15 tag values.
