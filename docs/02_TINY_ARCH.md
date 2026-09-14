# 02 — Tiny architectures (laptop-first)

Constraint: RTX 4060 8 GB trains; **any laptop CPU plays**. So inference must
be fast without GPU, file small, no libtorch weight.

## Tiers (pick one, promote only by H2H)

| Tier | Arch | Params | File (int8) | CPU latency | Target |
|---|---|---|---|---|---|
| Nano (G1) | 6-block ResNet 64 filters, SE, 1968-policy + WDL | ~0.5M | ~2 MB | ~2 ms | 800–1200 @50 sims |
| Micro (G2/G3, RECOMMENDED) | 8-block ResNet 128 / or 5-layer ViT-256 (64 sq tokens + GAB) | ~2–3M | ~5–10 MB | ~5–10 ms | 1500–1800 @100–200 sims |
| Small (G4) | 10-block 128 SE-ResNet / RISE-mobile bottleneck | ~5–10M | ~12 MB | ~15–30 ms | 2000+ @400 sims |

Why Micro first: ViT-small 2.64M hits 1817 searchless; with 100 sims the same
size passes 1800 easily. ResNet-128 is simpler to quantize to int8 than ViT.

## Reference points (don't copy size, copy ideas)

- AlphaZero 20×256 (~24M) / 30×384 (100M+): reference only, 10–50× too big.
- Lc0 BT4 15×1024 (300M): never.
- Stockfish NNUE HalfKA 1024 (10M sparse, 1M evals/s): copy *technique*
  (incremental accumulator, int8 SIMD) for the value path later, not now.
- Maia-3/Chessformer 5M (beats prior SOTA, +100 Elo in Lc0): copy Geometric
  Attention Bias + source-dest policy head if ViT route chosen.
- CrazyAra RISEv3 (mobile inverted bottleneck + SE + 5×5): best param/latency
  trade for ResNet route — copy for Small tier.
- Pos2MoveV2 11.7M + 800 sims = 2100 Elo: proves search scaling, not a size goal.

## Quantization (ship int8, train fp32)

- Train fp32 on 4060. Export int8 (per-channel, QA255/QB64 style from NNUE).
- Policy logits stay fp16 (argmax-sensitive); value trunk int8.
- SIMD: `std::arch` AVX2 (`_mm256_dpbusd_epi32`) + NEON fallback; scalar
  fallback for portability. Same pattern as `/mnt/data/NNUE/src/simd.rs`.
- Single static binary, `include_bytes!(net.bin)`. No ONNX/libtorch at runtime.

## Memory: why no LSTM (explicit decision)

Chess is fully observable Markov. Evidence:

- AlphaZero/Lc0/CrazyAra: no recurrence. 8-history stack + MCTS = memory.
- LSTM/GRU trials: 5–10× slower, BPTT unstable, zero Elo gain vs CNN+MCTS.
- Transformers help as *architecture* (+30–60 Elo), not as recurrence over time.

LiNN memory = (1) 8-history input planes, (2) MCTS transposition table
(DAG, from CrazyAra — free Elo), (3) opening archive in the league
(novelty bonus prevents 1.e4-only collapse). No recurrent weights in v1.
Revisit only if repetition-detection acc <95%.

## Recommendation

**Start Nano-ResNet (0.5M) for G1** (trains in hours, debugs the whole loop),
**then Micro (2–3M) for G2+** and stay there through self-play. Go Small only
if Micro plateaus below 1900 with 400 sims and tactics guards green.
