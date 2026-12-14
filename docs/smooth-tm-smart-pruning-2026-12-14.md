# Reuse-Aware Smooth Time Management & Smart Pruning (`2026-12-14`)

## Summary

Mode C clock play (`go wtime/btime ...`) now defaults to **reuse-aware Smooth TM + `root_mode=1` visit-impossibility smart pruning** (`SearchCOptions.smooth_tm = true`, `smart_pruning_factor = 1.6`), running cleanly on both single-threaded (`search_c`) and shared-tree threaded (`run_search_c_threaded`, `Threads > 1`) search.

On `lily_v4_flash.bin` (`Threads=4`), this turns saved clock from high-reuse and one-sided positions into deeper middlegame searches—gaining roughly **+50 Elo** over baseline fixed-fraction (`remaining / 22`) time allocation and flipping Flash vs `lily_v3.bin` (`Threads=4`, equal `10+0.1` wall-clock) to **`+62.93 ± 30.21` Elo (`100.00%` LOS, 240 games)**.

## Design (`src/fast_search.rs`, `src/bin/uci.rs`)

### 1. Persistent `SmoothTmState` on `EvalCtx`
`EvalCtx.tm` tracks three per-game EMAs across moves (reset on `ucinewgame` / `Net` / `Hash` change or stale history):
- `sims_per_ms` (init `1.5`, α = `0.25`): root visits gained per millisecond (naturally includes cache/transposition hits).
- `tree_reuse_factor` (init `0.25`, 4-move half-life, capped at `0.48`): measured in **post-decay** units (`reused_v / prev_root_visits`), matching `reuse_decay = 0.5`.
- `timeuse_factor` (init `0.70`, 10-move half-life, floored at `0.30`): fraction of planned effective budget used before smart pruning stops.

Updates run **only** on real `wtime`/`btime` clock searches (`ctx.clock_go.is_some()`); `go nodes`, `go movetime`, `go depth`, `go mate`, `go infinite`, and forced/instant-mate exits never touch `EvalCtx.tm`.

### 2. Reuse-Aware Budget + `1 / timeuse_factor` Compensation
1. Reserve `20 ms` move overhead: `usable_ms = remaining_ms.saturating_sub(20)`.
2. Apply an opening-to-middlegame phase multiplier (`0.60` at move 1 → `1.15` at move 25 → `1.0` by move 40, when `movestogo` is unset).
3. Target total tree size:
   - `avg_new_sims = ((usable_ms + moves_left * inc_ms) * sims_per_ms / moves_left) * phase_mul`
   - `avg_total_sims = avg_new_sims / (1.0 - tree_reuse_factor)`
   - `target_new_sims = max(0.20 * avg_new_sims, avg_total_sims - reused_v)`
   - `budget_ms = min(0.28 * usable_ms, (target_new_sims / sims_per_ms) / timeuse_factor)`
4. Low-clock scramble safety: below `50 ms` remaining, deadline drops to `1 ms` and `budget_nn` caps at `4`; below `8 ms` effective budget, `search_c` skips spawning worker threads to eliminate thread-pool/IPC overrun in zero-increment endings.

### 3. `root_mode=1` Visit-Impossibility Smart Pruning
Because `pick_best_c` (`root_mode = 1`) chooses the highest-`Q` move among edges with `2 * visits >= max_v`, a challenger only needs `ceil(0.5 * max_v)` visits (not `max_v`) to threaten `leader`. `should_smart_prune_root_mode1` sets stop only after passing the `~20%` minimum fresh-visit floor when:
- `visits_leader == max_v` (no Q-vs-visits conflict at the root), and
- `(second_max_v + rem_sims + in_flight) * 2 < max_v`, where `rem_sims = ceil((rem_ms * sims_per_ms) / smart_pruning_factor)` and `in_flight` accounts for concurrent worker evaluations in `run_search_c_threaded`.

Checked every `16` main-worker sims in `threaded_worker_loop` (~64 total sims at `Threads=4`) and every `64` sims in the single-threaded loop.

### 4. Flags & Defaults
- `LINN_C_SMOOTH_TM`: default **on** (`0` opts out to classic `budget_for`). Legacy `LINN_C_SMART_CLOCK=1` (1T only) still activates if `LINN_C_SMOOTH_TM` is unset.
- `LINN_C_SMART_PRUNE_FACTOR`: default **`1.6`** (`<= 0.0` disables smart pruning while keeping Smooth TM budgeting).
- `LINN_C_SUBTREE_DECAY`: remains default **off** (`0`).

## Match Verification (`fastchess`, `Threads=4`, `8moves_v3.pgn`)

| Matchup | TC | Adjudication | Games | Score | Elo | LOS | Timeouts |
|---|---|---|---:|---|---|---|---|
| `Flash SmoothTM (1.0)` vs `Flash Base` | `10+0.1` | none | 400 | `214.0/400` (`82W-54L-264D`) | **+24.36 ± 17.64** | **99.67%** | 0 |
| `Flash Prune 1.3` vs `Flash Prune 1.0` | `10+0.1` | none | 400 | `210.5/400` (`76W-55L-269D`) | **+18.26 ± 17.99** | **97.70%** | 0 |
| `Flash Prune 1.3` vs `Flash Base` *(pre-20ms fix)* | `10+0` | none | 80 | `44.0/80` (`21W-13L-46D`) | `+34.86 ± 55.12` | 89.59% | 4 *(0–9ms)* |
| `Flash Prune 1.3` vs `Flash Base` *(post-20ms fix)* | `10+0` | none | 80 | `37.5/80` (`16W-21L-43D`) | `-21.74 ± 45.79` | 17.40% | **0** |
| `Flash Prune 1.3 + SubDecay` vs `Prune 1.3` | `4+0.04` | draw+resign | 400 | `190.0/400` (`92W-112L-196D`) | `-17.39 ± 21.75` | 5.81% | 0 |
| `Flash Prune 1.6` vs `Flash Prune 1.3` | `4+0.04` | draw+resign | 400 | `206.0/400` (`117W-105L-178D`) | **+10.43 ± 21.94** | **82.47%** | 0 |
| **`Flash SmoothTM 1.6` vs `Lily v3 Base`** | `10+0.1` | draw+resign | 240 | `141.5/240` (`82W-39L-119D`) | **+62.93 ± 30.21** | **100.00%** | 0 |

Move-time redistribution observed across 21,191 vs 21,180 moves in `SmoothTM (1.0)` vs `Base` (`10+0.1`): identical pace (`mean 0.257s` vs `0.241s`, `p50 0.222s` vs `0.222s`), while fast cuts (`<0.15s`) rose `21.2% → 27.0%` and deep middlegame searches (`>=0.50s`) rose `0.0% → 9.0%` (max `0.940s` vs `0.497s`). With `Prune 1.3` vs `1.0` (`10+0.1`, ~21.8k moves/side), `<0.15s` rose `29.0% → 29.7%` and `>=0.50s` rose `9.0% → 9.4%` (`max 1.132s`).
