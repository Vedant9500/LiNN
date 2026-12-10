#!/usr/bin/env bash
# Two-stage PGO build for linn release binaries.
#
# Stage 1 builds with -Cprofile-generate and trains on representative
# workloads (infer bench exercises seq/par pawn forwards at B=1/4/8;
# puzzles_fast adds fast-search paths when its CSV is available).
# Stage 2 rebuilds with -Cprofile-use. Measured gain ~4% on
# `infer --bench` seq B=1 (1.81 -> 1.73ms) on the 7840HS dev box.
#
# Notes:
# - Profile data is per-machine and per-codebase-version; regenerate
#   whenever hot code changes materially. Stale .profraw files are
#   wiped at stage 1.
# - A subsequent plain `cargo build` (no RUSTFLAGS) rebuilds without
#   PGO and overwrites these binaries — that is expected.
# - Extra cargo args pass through to the final build, e.g.
#   `scripts/build-pgo.sh --bins` is not needed; all release bins build.
set -euo pipefail
cd "$(dirname "$0")/.."

PGO_DIR="${PGO_DIR:-/tmp/linn-pgo}"
mkdir -p "$PGO_DIR"
rm -f "$PGO_DIR"/*.profraw

echo "== stage 1: instrumented build =="
RUSTFLAGS="-Cprofile-generate=$PGO_DIR" \
  cargo build --release --bin infer --bin puzzles_fast --bin uci

echo "== stage 1: training runs =="
if [ -f nets/lily_v2.bin ]; then
  ./target/release/infer nets/lily_v2.bin --bench >/dev/null 2>&1 || true
fi
if [ -f /mnt/games/linn-trackb/data/puzzles.csv ]; then
  ./target/release/puzzles_fast nets/lily_v2.bin /mnt/games/linn-trackb/data/puzzles.csv \
    --mode=s1 --limit=200 --workers=8 >/dev/null 2>&1 || true
  ./target/release/puzzles_fast nets/lily_v2.bin /mnt/games/linn-trackb/data/puzzles.csv \
    --mode=ab --limit=100 --workers=8 >/dev/null 2>&1 || true
  ./target/release/puzzles_fast nets/lily_v2.bin /mnt/games/linn-trackb/data/puzzles.csv \
    --mode=c --limit=200 --workers=8 >/dev/null 2>&1 || true
fi

echo "== stage 2: profile-use build =="
RUSTFLAGS="-Cprofile-use=$PGO_DIR" cargo build --release "$@"

echo "done: PGO binaries in target/release/ (profile data in $PGO_DIR)"
