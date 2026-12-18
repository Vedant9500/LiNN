#!/bin/bash
# Extract downloaded Lc0 test91 tars and rescore each to a .plain file.
# A plain file is only published (renamed into place) after the rescorer
# exits 0 AND the output ends with a complete 'e' block terminator, so a
# partial/truncated conversion can never masquerade as a finished shard.
set -u
RAW=${1:-/mnt/games/lily_v6seq/raw}
PLAIN=${2:-/mnt/games/lily_v6seq/plain}
WORK=${3:-/mnt/games/lily_v6seq/work}
RES=${RES:-/tmp/opencode/lc0-build/rescorer}
mkdir -p "$PLAIN" "$WORK"
total_pos=0
fails=0
for tar in "$RAW"/*.tar; do
  sz=$(stat -c%s "$tar")
  name=$(basename "$tar" .tar)
  out="$PLAIN/$name.plain"
  if [ -s "$out" ]; then echo "skip $name (exists)"; continue; fi
  if [ "$sz" -lt 1000000 ]; then echo "skip $name (stub ${sz}B)"; continue; fi
  rm -rf "$WORK/x"; mkdir -p "$WORK/x"
  if ! tar xf "$tar" -C "$WORK/x" 2>/dev/null; then
    echo "FAIL extract $name"; fails=$((fails+1)); continue
  fi
  rundir=$(find "$WORK/x" -name "*.gz" -printf "%h\n" | head -1)
  if [ -z "$rundir" ]; then echo "FAIL no chunks $name"; fails=$((fails+1)); continue; fi
  tmp="$out.tmp"
  timeout 1800 "$RES" rescore --input="$rundir" --no-delete-files \
    --nnue-plain-file="$tmp" --nnue-best-score=true --nnue-best-move=true \
    --deblunder=false --threads=16 > "$WORK/rescore.log" 2>&1
  rc=$?
  last=$(tail -1 "$tmp" 2>/dev/null)
  if [ $rc -eq 0 ] && [ "$last" = "e" ]; then
    mv "$tmp" "$out"
    n=$(grep -c "^fen " "$out" || true)
    total_pos=$((total_pos + n))
    echo "ok $name positions=$n cumulative=$total_pos"
  else
    echo "FAIL rescore $name rc=$rc last_line='$last' (see $WORK/rescore.log)"
    rm -f "$tmp"; fails=$((fails+1))
  fi
  rm -rf "$WORK/x"
done
echo "TOTAL_POSITIONS=$total_pos FAILURES=$fails"
