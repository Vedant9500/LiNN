#!/usr/bin/env bash
# P3b full-run driver (SF19 teacher, 200k). Run AFTER candidates_200k.tsv is
# complete (200000 lines). Sequential; annotate is the pole (~5-10 min).
set -euo pipefail
P3=/mnt/data/LiNN/experiments/lightweight-eval/p3
PROTO=/mnt/data/LiNN/experiments/lightweight-eval/proto
SF=$P3/tools/stockfish   # Stockfish 19 (17.1 kept as stockfish-17.1, unused)
D=$P3/data
OUT=$D/full_out
mkdir -p "$OUT"
LOG=$D/p3b_pipeline.log
exec > >(tee -a "$LOG") 2>&1

echo "=== P3b pipeline start $(date -u) ==="
wc -l "$D/candidates_200k.tsv"

echo "--- annotate (SF19 depth10, 4 workers) ---"
python3 "$P3/tuner/annotate.py" "$SF" "$D/candidates_200k.tsv" "$D/annotated_sf19_200k.tsv" --workers 4

echo "--- feats ---"
"$PROTO/target/release/feats" < "$D/candidates_200k.tsv" > "$D/feats_200k.tsv" 2> "$D/feats_200k.log"
cat "$D/feats_200k.log"

echo "--- tune (Texel K refit + Adam + hill-climb) ---"
python3 "$P3/tuner/tune.py" "$D/feats_200k.tsv" "$D/annotated_sf19_200k.tsv" "$OUT" 2>&1 | tee "$OUT/tune.log"

echo "--- exact val scoring (score_with) ---"
"$PROTO/target/release/score_with" $(cat "$OUT/tuned_params.txt") < "$OUT/val_fens.txt" > "$OUT/val_qtuned.txt"
wc -l "$OUT/val_qtuned.txt"

echo "--- metrics_exact (tuner-independent formulas) ---"
./target/release/score_with >/dev/null 2>&1 || true
python3 "$P3/tuner/metrics_exact.py" "$OUT" < "$OUT/val_qtuned.txt" | tee "$OUT/metrics_exact.log"

echo "--- rescore (independent second pass, stdlib-only) ---"
python3 "$P3/tuner/rescore.py" "$OUT" < "$OUT/val_qtuned.txt" | tee "$OUT/rescore.log"

echo "--- calibrate (predicted vs actual deciles) ---"
python3 "$P3/tuner/calibrate.py" "$OUT" < "$OUT/val_qtuned.txt" | tee "$OUT/calibrate.log"

echo "--- agree (fixed-depth tuned-vs-default, val sample) ---"
"$PROTO/target/release/agree" "$OUT/tuned_params.txt" "$OUT/val_fens.txt" --depth 2 --max 2000 | tee "$OUT/agree.log"

echo "--- gate_tuned (200 games, equal depth 3) ---"
"$PROTO/target/release/gate_tuned" "$OUT/tuned_params.txt" --games 200 --depth 3 --seed 24680 | tee "$OUT/gate.log"

echo "=== P3b pipeline done $(date -u) ==="
