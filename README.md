# LiNN — Lily's Neural Network

Guarded chess engine: `cozy-chess` movegen is ground truth for legality;
a transformer pawn net (trackb2-s2, AVX-512 INT8 kernels) proposes moves
and values, and **Mode C** — persistent B=1 PUCT with FPU selection,
exact win/loss/draw solver propagation, mate-in-1 checks before NN
evals, transposition linking, and subtree reuse across moves — picks
the move. Root choice is robust-Q (best backed-up Q among root edges
with ≥½ the max visits).

## Build & play

```sh
cargo build --release --bin uci
./target/release/uci   # UCI, net defaults to nets/trackb2-s2.bin
```

UCI options: `Net`, `Hash`, `Search` (`c` = Mode C, default;
`ab` = legacy AB hybrid), `AlwaysEscalate`. Clock play converts to a
node budget via a rolling measured ms/eval with a hard deadline.

Bench/measure tools (kept):

```sh
./target/release/infer nets/trackb2-s2.bin --bench     # eval timing
./target/release/puzzles_fast nets/trackb2-s2.bin <puzzles.csv> --mode=c --fast-budget=200
./target/release/match_fast nets/trackb2-s2.bin --mode=c --levels 2500 --games=100 --fast-budget=400
scripts/fastchess-match.sh <opponent> <name> 50 10+0.1  # equal-clock, concurrency 4
scripts/build-pgo.sh                                  # optional PGO build
```

## Layout

- `src/board.rs` — guarded board + repetition history
- `src/pawn_net.rs` — PAWN net loader/forward (INT8 VNNI kernels)
- `src/fast_search.rs` — searches A/B/AB and Mode C; NN cache; mate oracle
- `src/net.rs`, `src/policy.rs`, `src/search.rs` — shared net/policy + legacy MCTS (puzzles tool)
- `src/bin/uci.rs` — the engine; `infer`, `puzzles_fast`, `match_fast` — tools
- `nets/trackb2-s2.bin` — champion net
- `regression/` — known-failure positions with tracking tests

## Archive

Legacy training pipeline, experiments, docs, old nets/binaries, and
selfplay/prep tooling were moved (not deleted) to
`/mnt/data/LiNN-Archive-20261210/` mirroring this layout — restore any
piece with `mv` from there. Git history also retains everything.

## Strength (equal clock, 1 core)

- ~65% vs Blunder 8.5.5 at 10+0.1 (fastchess, conc 4) → ~2800 CCRL Blitz ballpark
- Puzzles @400 evals: 984/1000 (mode C + robust-Q)
