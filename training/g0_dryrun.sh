#!/usr/bin/env bash
# G0 dry run: 4 hyperparam clones x 8 paired games @50 sims + handicap proof.
# Per 08_SELFPLAY.md G0 params: SIMS_MAX=50, top-k=16, N_min=20,
# rescore_quota=8% (accounted, not executed here), puzzle_mix=10% easy
# (training-side, not datagen), tournament_every=20k (this is 36 games).
#
# Clones share ONE weight file (micro-g2) with distinct search hyperparams.
# PBT mutates hyperparams/search knobs ONLY — never weight noise (R9).
# Distinct weights arrive after the first retrain; this run proves the
# harness: paired book, switched colors, per-move logs, avg-sims, uncertain
# flags, handicap mode, PGN headers, server forwards counter.
#
# Usage: bash training/g0_dryrun.sh [NET.pt-or-.bin] [OUTDIR]
#   NET default ~/lily-data/linn/micro-g2.pt ; OUTDIR default ~/lily-data/linn/g0dry/
set -euo pipefail
NET_IN="${1:-$HOME/lily-data/linn/micro-g2.pt}"
OUT="${2:-$HOME/lily-data/linn/g0dry}"
PORT=9876
SIMS=50
mkdir -p "$OUT"

# Rust datagen loads LINN1 .bin; accept .pt (export) or .bin (direct).
if [[ "$NET_IN" == *.pt ]]; then
  NET_PT="$NET_IN"
  NET="$OUT/net.bin"
  python3 /mnt/data/LiNN/training/export_nano.py "$NET_PT" "$NET" | head -n 3
else
  NET="$NET_IN"
  NET_PT="$NET_IN"
  cp "$NET" "$OUT/net.bin"
  NET="$OUT/net.bin"
fi

# Provenance first (R10): every datagen output must trace to a hashed net.
sha256sum "$NET" | awk '{print $1}' > "$OUT/net.sha256"
{
  echo "net=$(basename "$NET")"
  echo "src_pt=$(basename "$NET_PT")"
  echo "sha256=$(cat "$OUT/net.sha256")"
  echo "gen=G0-dry"
  echo "sims_max=$SIMS top_k=16 n_min=20 rescore_quota=8% puzzle_mix=10%easy"
  echo "book=26-line-ECO book_frac=0.3 dirichlet=0.3/0.25 temp=0.5 greedy_after=20"
  echo "date=$(date -u +%FT%TZ)"
} > "$OUT/net.provenance.txt"
echo "net $NET sha256 $(cat "$OUT/net.sha256")"

# Eval server (batched GPU, R1 counter cross-checks the JSONL sims_used sums).
# NOTE: the server loads the torch .pt (not the Rust .bin).
python3 /mnt/data/LiNN/training/eval_server.py "$NET_PT" --port=$PORT --arch=micro --log-every=20000 > "$OUT/server.log" 2>&1 &
SRV=$!
trap "kill $SRV 2>/dev/null || true" EXIT
for i in $(seq 1 60); do grep -q "serving ..." "$OUT/server.log" 2>/dev/null && break; sleep 1; done
grep -q "serving" "$OUT/server.log" || { echo "server failed:"; cat "$OUT/server.log"; exit 1; }

BIN=/mnt/data/LiNN/target/release/selfplay
COMMON="--sims=$SIMS --server=127.0.0.1:$PORT --workers=6 --greedy-after=20 --book=on --book-frac=0.3 --top-k=16 --n-min=20 --dir-alpha=0.3 --dir-eps=0.25 --temp=0.5"
# 4 clones: same weights, distinct PBT-mutable knobs (c_puct ladder).
i=0
for CPUCT in 1.5 2.0 2.5 3.0; do
  i=$((i+1))
  SEED=$((1000 + i))
  echo "--- clone$i c_puct=$CPUCT seed=$SEED (8 games) ---"
  "$BIN" "$NET" 8 "$OUT/clone$i.pgn" $COMMON --c-puct=$CPUCT --seed=$SEED --gen=G0-dry --log="$OUT/clone$i.jsonl" 2>&1 | tail -n 12
done
# Handicap proof (R9.3 mechanics): same net, 50 vs 200 sims, paired colors.
echo "--- handicap 50-vs-200 (4 games) ---"
"$BIN" "$NET" 4 "$OUT/handicap.pgn" --server=127.0.0.1:$PORT --workers=4 --greedy-after=20 --book=on --book-frac=1.0 --top-k=16 --n-min=20 --w-sims=50 --b-sims=200 --seed=777 --gen=G0-dry --log="$OUT/handicap.jsonl" 2>&1 | tail -n 8

echo "--- headers check (R8/R10: Gen/SimsUsedAvg/Seed/BookLine on every game) ---"
grep -c '^\[Gen ' "$OUT"/clone*.pgn "$OUT/handicap.pgn"
grep -c '^\[SimsUsedAvg ' "$OUT"/clone*.pgn "$OUT/handicap.pgn"
grep -c '^\[BookLine ' "$OUT"/clone*.pgn "$OUT/handicap.pgn"
echo "--- log summary (R1/R3/R5) ---"
OUT="$OUT" python3 - <<'EOF'
import json, glob, os
out = os.environ["OUT"]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*.jsonl"))):
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if line: rows.append(json.loads(line))
print(f"moves={len(rows)}", end=" ")
if rows:
    print(f"avg_sims={sum(r['sims_used'] for r in rows)/len(rows):.1f} "
          f"uncertain={sum(r['uncertain'] for r in rows)} ({100*sum(r['uncertain'] for r in rows)/len(rows):.1f}%) "
          f"early={[r['stop'] for r in rows].count('early-stop')} "
          f"max_sims={max(r['sims_used'] for r in rows)} cap_ok={all(r['sims_used']<=r['sims_max'] for r in rows)}")
EOF
echo "--- server forwards (R1 cross-check) ---"
grep forwards "$OUT/server.log" | tail -n 3 || tail -n 3 "$OUT/server.log"
echo "--- G0 budget anchor (R1 ratchet: min(SIMS_MAX, clones mean avg-sims)) ---"
python3 - "$OUT" <<'EOF'
import json, glob, os, subprocess
out = os.sys.argv[1]
sims = moves = 0
for f in sorted(glob.glob(os.path.join(out, "clone*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        sims += r["sims_used"]; moves += 1
mean = sims / moves
subprocess.run(["python3", "/mnt/data/LiNN/training/budget.py", "init",
                os.path.join(out, "budget.json"),
                "--sims-max=50", f"--baseline-avg={mean:.2f}",
                "--wall-hours=24", "--games=20000"], check=True)
print(f"G0 anchor: clones mean {mean:.2f} -> budget {min(50, mean):.2f} (G1 must average <={min(50, mean)*0.9:.2f})")
EOF
echo "dry run complete: $OUT"
