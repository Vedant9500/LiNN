# 04 — Pipeline: supervised → self-play → evolution

Data you already have (`~/lily-data/`, no re-download):

- `elite2_aug.txt` 7.35M (human 2400+, d9 rescored, champ recipe).
- `nnue25m/fishtest/ltc1_aug.txt` 34M + `mix50_aug.txt` 14.7M (elite+LTC).
- `elite2_holdout.txt` 20k (game-disjoint via strided mod-1000 split).
- WAC 300 / blindspots 9 / mini 10 in `/mnt/data/lily/tactics/`.
- Teacher: `mix50-40.bin` (NNUE champ, MAE 141 elite-holdout) + Stockfish d9.

## Stage A — Supervised pretrain (week 1, → 800–1800 Elo)

Goal: policy that imitates elite humans + value distilled from champ.

1. Filter elite to quiet, balanced (reuse NNUE scripts):
   `filter.py` (|cp|≤1500, drop mates) → `balance.py` (posS 50%, in-range 55%)
   → `aug.py` (mirror). Already done for elite2 — reuse slices.
2. Train Nano 0.5M, batch 1024–2048, 50 epochs, LR 0.02→0.002 cosine:
   loss = policy-CE (played move) + 0.5·WDL-CE (game result) + 0.15·distill-MSE
   (NNUE champ eval on same FEN) + aux (moves-left, material).
3. Expect: policy acc ~35% (Nano) → ~55–60% (Micro); with 100–200 MCTS sims
   this is 1500–2000 blitz (CrazyAra proof: 569k human games → beats WC 4–1).
4. Gate G1/G2: acc + WAC + 15-game H2H vs masked-random/Lily (paired colors).

Commands (ports of NNUE `training/`, to be created in `LiNN/training/`):

```
python3 training/elite_policy.py ~/lily-data/elite2_aug.txt policy_train.txt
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
