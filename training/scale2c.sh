#!/bin/bash
# Phase 2c scale run: LTC (local PGNs) + elite (HF stream) policy data
# -> join/filter/balance/aug -> encode -> Micro 50ep.
# All bulk in ~/lily-data/linn/ (scratch); only code is versioned.
# Steps are idempotent (skip when output exists) — safe to re-run/restart.
set -eux
D=~/lily-data/linn
mkdir -p "$D"
exec > >(tee -a "$D/scale2c.log") 2>&1
cd /mnt/data/LiNN

PGN1=~/lily-data/nnue25m/fishtest/ltc_26-08-02_6a6f621f.pgn.gz

# 1. LTC policy quads (local disk, fastest millions). ~54 rows/game.
test -s "$D/ltc_raw.txt" || python3 training/ltc_policy.py "$PGN1" "$D/ltc_raw.txt" 2 9000
# 2. Elite policy triples (HF stream, bounded). ~39 rows/game.
test -s "$D/elite_raw.txt" || timeout 4h python3 training/elite_policy.py "$D/elite_raw.txt" 200000 || true
test -s "$D/elite_raw.txt" || { echo "elite stream produced nothing"; exit 1; }
# 3. Teacher cp for elite (exact-FEN join, proven 100%).
test -s "$D/elite_cp.txt" || python3 training/join_cp.py "$D/elite_raw.txt" ~/lily-data/elite2_scored.tsv "$D/elite_cp.txt"
# 4. Quiet filter (both families; LTC should pass ~100%).
test -s "$D/elite_quiet.txt" || python3 training/filter_policy.py "$D/elite_cp.txt" "$D/elite_quiet.txt" --workers 8
test -s "$D/ltc_quiet.txt" || python3 training/filter_policy.py "$D/ltc_raw.txt" "$D/ltc_quiet.txt" --workers 8
# 5. Balance game rows to result thirds; puzzles pass through.
test -s "$D/game_bal.txt" || { cat "$D/elite_quiet.txt" "$D/ltc_quiet.txt" > "$D/game_all.txt"; python3 training/balance_policy.py "$D/game_all.txt" "$D/game_bal.txt"; }
# 6. Mirror-augment games, append tactics rows.
test -s "$D/game_aug.txt" || python3 training/aug_policy.py "$D/game_bal.txt" "$D/game_aug.txt"
test -s "$D/puz.txt" || python3 training/puzzle_mix.py /mnt/data/lily/tactics/wac.epd "$D/puz.txt" --fmt=epd
test -s "$D/final.txt" || cat "$D/game_aug.txt" "$D/puz.txt" > "$D/final.txt"
# 7. Encode (expect ~0.8M rows / ~5GB mmap).
test -s "$D/micro1m.planes.mmap" || python3 training/dataset.py "$D/final.txt" "$D/micro1m" --workers 8
# 8. Micro 50ep (checkpoints every 5; ~4min/ep @1M rows-micro-1024).
# workers=0: no forked loaders (no shm/semaphore pressure, OOM-lean).
python3 training/train_nano.py "$D/micro1m" --epochs=50 --batch=1024 --lr=3e-3 --out="$D/micro-g2" --workers=0 --arch=micro --save-every=5
echo "SCALE2C DONE"
