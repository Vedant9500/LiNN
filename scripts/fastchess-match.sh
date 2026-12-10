#!/usr/bin/env bash
# LiNN (UCI) vs a CCRL opponent via fastchess, equal blitz clock, 1 thread/engine.
#
# Prereqs (all local, none committed):
#   fastchess binary   https://github.com/Disservin/fastchess (make in repo root)
#   opponent engine    e.g. Ethereal 12.25 built from source (~/.../Ethereal-src/src/Ethereal)
#   8moves_v3.pgn      https://github.com/official-stockfish/books (34,700 openings)
#
# Usage:
#   scripts/fastchess-match.sh <opponent-binary> [opponent-name] [rounds] [tc]
# Defaults: opponent Ethereal 12.25, 100 rounds (=200 games paired), 20+0.2.
# SPRT bounds elo0=-20 elo1=20 alpha=beta=0.05 (descriptive, not a gate):
# it only stops early on overwhelming evidence; pentanomial stats are
# printed either way. Engine time management is inside the UCI binary
# (node budget from clock share + hard deadline; see src/bin/uci.rs).
set -euo pipefail
cd "$(dirname "$0")/.."

OPP_BIN="${1:-/tmp/opencode/Ethereal-src/src/Ethereal}"
OPP_NAME="${2:-Ethereal12.25}"
ROUNDS="${3:-100}"
TC="${4:-20+0.2}"
FASTCHESS="${FASTCHESS:-/tmp/opencode/fastchess-src/fastchess}"
BOOK="${BOOK:-/tmp/opencode/8moves_v3.pgn}"
OUT_PGN="${OUT_PGN:-/tmp/opencode/linn-vs-${OPP_NAME}.pgn}"
# Concurrency: fastchess runs 2 engine processes per concurrent game.
# Default 4 (=8 processes) matches the 8 physical cores (16 HT threads);
# concurrency 8 oversubscribes SMT siblings and asymmetrically drags
# LiNN's AVX-512 VNNI evals (and its deadline) vs the opponent's
# integer search. Override with CONCURRENCY=n for throughput runs where
# wall-clock fidelity does not matter (never for clock A/Bs).
CONCURRENCY="${CONCURRENCY:-4}"
# LiNN search mode: c (default, matches the UCI binary default) | ab  (UCI `Search` string option)
SEARCH_MODE="${SEARCH_MODE:-c}"

"$FASTCHESS" \
  -engine cmd=./target/release/uci name=LiNN option.Net=$(pwd)/nets/lily_v2.bin option.Search="$SEARCH_MODE" \
  -engine cmd="$OPP_BIN" name="$OPP_NAME" \
  -each proto=uci tc="$TC" \
  -rounds "$ROUNDS" -games 2 -repeat -concurrency "$CONCURRENCY" -recover \
  -openings file="$BOOK" format=pgn order=random \
  -pgnout file="$OUT_PGN" \
  -sprt elo0=-20 elo1=20 alpha=0.05 beta=0.05
