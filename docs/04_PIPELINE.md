# 04 — Pipeline: supervised → self-play → evolution

Data lives in `~/lily-data/` (scratch, gitignored); `LiNN/training/` holds
only code. Full layout (verified 2026-09-14):

Elite (human 2400+, the winning distribution):
- `elite2_{fens.tsv,scored.tsv,quiet.txt,train.txt,aug.txt}` — final aug
  **7.35M** positions (champ recipe: filter |cp|≤1500, drop mates, mirror-aug).
- `elite2_holdout.txt` — 20k quiet holdout, game-disjoint (strided mod-1000),
  never balanced/augmented.

Engine self-play (fishtest LTC, pre-labeled depth≥16, no rescore):
- `fishtest19{.txt,_train.txt,_aug.txt,_holdout.txt}` — depth≥16 mover-rel labels.
- `nnue25m/fishtest/ltc1_{raw,bal,aug}.txt` — 24.4M → 17.1M → **34.2M** (2.1G).
- `ltc2_{raw,bal}.txt` + `ltc_26-08-*.pgn.gz` (511M + 434M, still on disk) —
  second LTC file (MIX29 source).
- `ltc1_aug_draw10.txt` — 21.4M draw-dropped variant (DEAD arm, keep for record).

Mixes (the winners):
- `mix50_aug.txt` + `mix50_shuf.data` (449M) — **14.71M**, current champ.
- `mix29_aug.txt` + `mix29_shuf.data` — 29.4M (NO crown — 2× same-dist ≠ Elo).
- `{elite,ltc_sub,mix50}_ply25*` + `cur_*` — ply-filter/curriculum ablations
  (BOTH rejected, keep logs only).

Checkpoints (every net ever trained):
- `proof500k/checkpoints/{proof_base,proof_scorpio,proof_fish,ltc34m,ltc_draw10,mix50,mix29,cur_elt25,cur_ltc25,mix25,c1_mix50}-{20,40}/quantised.bin`
- `proof500k/{base,scorpio,fish}.{txt,data,_shuf.data}` — 500k proof slices.

Staging / sources:
- `nnue25m/{shards,holdout,logs}` — shard plan, game-disjoint holdouts, all H2H PGNs.
- HF cache `~/.cache/huggingface/datasets--nuriyev--lichess-elite` (26.3M games).
- Footprint ~27G (25G nnue25m + 732M proof500k + ~2.5G flat). Only dataset file
  inside a repo is the vendored champ itself (`NNUE/nets/mix50-40.bin`).
- Tactics: WAC 300 / blindspots 9 / mini 10 in `/mnt/data/lily/tactics/`.
- Teacher: `mix50-40.bin` (MAE 141 elite-holdout) + local Stockfish d9.

## ⚠️ Format gap: existing files have NO played move (verified)

Every line above is `FEN | cp | result` (spot-checked elite2_aug,
fishtest19_train, mix50_aug — 7.35M/14.7M line counts match). That trains
**value** (what NNUE does) but NOT **policy** (which move was played).
LiNN Stage A needs `FEN | MOVE | RESULT` (+ optional cp for distillation).
Sources that still carry moves — use these, do not try to reconstruct moves
from FEN-only files:
- HF lichess-elite stream: PGN movetext is available at parse time
  (`elite_parse.py` replays with `python-chess` but drops the move —
  the LiNN port must EMIT it: every-2nd ply ≥8, same sampling).
- LTC PGNs on disk (`ltc_26-08-*.pgn.gz`): movetext + embedded `{eval/depth}`
  labels — emit `FEN|MOVE|CP|RESULT` directly, no Stockfish cost.

## Stage A — Supervised pretrain (week 1, → 800–1800 Elo)

Goal: policy that imitates elite humans + value distilled from champ.

1. Parse POLICY data (new script, mirrors `elite_parse.py` sampling):
   `training/elite_policy.py` streams HF elite (or replays LTC PGNs) →
   emits `FEN|MOVE|RESULT` every-2nd ply ≥8 → same quiet/balance/mirror
   chain as the champ recipe. Target: 5–7M policy positions from elite
   (NOT from FEN-only files — the move is gone there).
2. Train Nano 0.5M, batch 1024–2048, 50 epochs, LR 0.02→0.002 cosine:
   loss = policy-CE (played move) + 0.5·WDL-CE (game result) + 0.15·distill-MSE
   (NNUE champ `mix50-40` eval on same FEN — value files above plug in here
   directly) + aux (moves-left, material).
3. Expect: policy acc ~35% (Nano) → ~55–60% (Micro); with 100–200 MCTS sims
   this is 1500–2000 blitz (CrazyAra proof: 569k human games → beats WC 4–1).
4. Gate G1/G2: acc + WAC + 15-game H2H vs masked-random/Lily (paired colors).

Commands (ports of NNUE `training/`, to be created in `LiNN/training/`):

```
# Stage A step 1: emit policy triples (FEN|MOVE|RESULT) — new parse, moves survive
python3 training/elite_policy.py policy_train.txt 5000000
# value-distill labels come from EXISTING files (no rescore):
#   ~/lily-data/elite2_aug.txt (FEN|cp|result) joins on FEN for the distill-MSE term
cargo run --release --bin train -- --net nano --data policy_train.txt --epochs 50
cargo run --release --bin eval -- --net nets/nano-40.bin --holdout ~/lily-data/elite2_holdout.txt
```

## Stage B — MCTS self-play / expert iteration (weeks 2–4, → 2000+)

Same loop as AlphaZero, shrunk: 50–200 sims/move (not 800), batch MCTS,
replay 500k–1M FIFO, temp 1.0 first 20 moves, Dirichlet(0.3) noise.

- Datagen: `rayon` parallel self-play, PGN + FEN+policy-target shards.
- Retrain continuously (DirectSequential loader, same schedule as
  `proof500k.rs`: batch 16384, cosine, wdl 0.15).
- 10% puzzle positions mixed into every replay batch (tactics pressure).
- Throughput: ~5–10k games/day on RTX 4060 + 6 CPU.

## Stage C — PBT-lite league (ongoing, the "recursive improvement")

Per `03_EVOLUTION.md`: pop 4, tournament every 20k games, exploit
(bottom copies top + mutates), Pareto cull (Elo vs MB vs ms), archive 15,
exploiter slot vs main only. Promotion: 60-game paired H2H (15 openings ×
2 colors × 2 cycles, same rig as `h2h_match.py --fair-zero --paired`),
Elo +100 with 95CI above zero + tactics no-regress.

## Stage D — Distill back to laptop (ship)

- Quantize champ to int8, `include_bytes!`, SIMD dispatch (copy `NNUE/simd.rs`).
- Final gates on CPU-only laptop: <10 ms/move @200 sims, <15 MB, WAC hold,
  E-suite (Scotch e5f4 + dragon Rxd5 lines from NNUE hardening) green.

## What NOT to do

- Never mix depths unweighted (d9 vs d30 scale shift — Lily v4/v5 pollution lesson).
- Never promote on loss/MAE alone (5+ documented MAE≠play reversals in NNUE).
- Never train on engine-draw-heavy pure LTC at hl384 scale (2.0/15 vs champ).
