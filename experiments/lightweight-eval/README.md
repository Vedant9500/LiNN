# Lightweight-eval prototype (ab-proto)

What: standalone alpha-beta + tapered handcrafted-eval crate proving the
lightweight-eval idea before touching the main engine. Own crate at
`proto/` (dep: `cozy-chess = "0.3"` only) so iteration can't disturb
`src/`, `training/`, `nets/`.

Why: decide whether a cheap classical eval + search grounds the net's blind
spots (see `03_fast_search.md`) with measurable cost.

How to run (inside `proto/`):

```sh
cargo test          # 10 tests, all green
cargo run --release --bin bench   # time-to-depth from startpos
```

Layout: `proto/src/eval.rs` (tapered eval), `proto/src/search.rs`
(negamax + quiescence, pattern from `src/search.rs:320-487`),
`proto/src/bin/bench.rs`.

Results (release re-run, 2026-09-21, post-bugfix):

| depth | nodes | time | NPS |
|---|---|---|---|
| 1 | 40 | ~0.0 ms | ~1.36 M |
| 2 | 510 | ~0.2 ms | ~2.73 M |
| 3 | 5,706 | ~2 ms | ~3.33 M |
| 4 | 51,844 | ~19 ms | ~2.73 M |

Node growth vs first run (42,560 at d4) reflects the qsearch-in-check fix
(all evasions searched, no stand-pat in check). Prior table: d1 40/0.93M,
d2 445/1.88M, d3 4938/3.88M, d4 42560/3.56M.

Eval: startpos = +62 (tempo 12 + bishop-pair 50, phase 24).
Mate-in-1 (`Qh4#` fools-mate FEN below) found at depth 2.
