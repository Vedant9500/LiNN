# Smarter / Faster / Better-optimized — research notes (2026-09-16)

## 0. Overtraining note (user's LLM analogy — VERIFIED logic, different ceiling)
LLM labs overtrain tiny models past Chinchilla because the constraint is
*inference* cost, not train cost (Gemma-2 2B on ~2T tokens ≈ 40x optimal;
inference-optimal D/N → 100s–10k per Sardana et al.).
Same logic applies to us: constraint is laptop CPU <10ms + net <15MB, so
Nano 0.5M (`training/model_nano.py`) / Micro 2.5M (`training/model_micro.py`)
should be trained far past compute-optimal. More data is the right lever #1.

Measured scale math (our 1M-row conversion rate: 191k chains/1M parquet):
- Now: 344k train rows / 0.51M params ≈ 0.7 rows/param.
- Full lichess (958M rows → ~183M chains → ~366M mirrored) ≈ 700 rows/param
  Nano, ~145 rows/param Micro. LLM-style 100s/param reachable; each row is
  denser than a token (top-3 distribution + cp + PV).
Three differences vs LLMs:
1. **Diversity > count.** Lichess rows are correlated (openings, transpositions,
   sibling PVs). Cap pos/game, dedup by FEN (use
   `mateuszgrzyb/lichess-stockfish-normalized`, 316M unique FEN), stratify
   opening/mid/endgame. Repeats past ~4 epochs degrade like LLM repeats.
2. **Teacher ceiling.** We distill SF: loss → teacher, never past it. Logs show
   it: lichess cpmAE ~100 vs our d4-10 ~270. Approaches SF, never exceeds.
3. **Capacity binds first.** 10k run: train 35% / val 20% = capacity-limited.
   Rule: Nano to ~1-5M chains; if val flats while train climbs → Micro, not
   more rows.

## 1. Smarter (strength per param)
- **Teacher quality.** Fixed-NODE labels > fixed-depth (uniform quality;
  avoids depth-variance noise). Our lichess rows vary depth 20-245 — filter
  depth>=20 done; consider knodes floor too.
  Ref: `Pawitt/stockfish-policy` (fixed-node MultiPV labels).
- **Targets.** Soft > hard for tiny nets (more bits/pos, lower grad variance).
  Tune our cp/200 temp (Hinton τ; Stanton et al. show moderate τ focuses small
  capacity on top-k). Try HL-Gauss label smoothing (ChessBench uses σ≈0.05).
  Refs: https://arxiv.org/abs/1503.02531,
  https://arxiv.org/abs/2402.04494 (ChessBench: 10M games, 15B action-values,
  AV > SV > BC; 270M transformer → 2895 blitz searchless),
  https://github.com/google-deepmind/searchless_chess
- **Action-values = 30x labels.** ChessBench: predicting Q(s,a) per legal move
  beats state-value/BC at equal data. Our factorized head could score
  per-candidate moves the same way (we already log all-legal; lichess gives
  top-5+).
- **Value in WDL space, not cp.** tanh(cp/800) MSE ok; WDL 3-way CE separates
  decisive vs drawish equals; calibrate cp→win% via official WDL fitter.
  Refs: https://lczero.org/blog/2020/04/wdl-head,
  https://github.com/official-stockfish/WDL_model,
  https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md
- **Aux heads (near-free dense labels).** Micro already has material head
  (`training/model_micro.py:20`); add moves-left, repetition/is-draw, high-T
  soft-policy (T=4) head. KataGo-style aux gives ~1.3-1.6x effective speedup.
  Refs: Maia-2 skill-aware attention https://arxiv.org/abs/2409.20553,
  Lc0 contempt/WDl https://lczero.org/blog/2023/07/the-lc0-v0.30.0-wdl-rescale/contempt-implementation
- **Architecture (tiny-net tricks).** We have SE + factorized from/to+promo
  (Chessformer/Maia-3 style, ~400 vs ~260k params) + pre-act no-BN (Rust-exact
  port). Next: Geometric Attention Bias, mobile inverted bottleneck (CrazyAra
  RISEv3), depthwise-separable convs.
  Refs: CrazyAra https://arxiv.org/abs/1908.06660,
  Klein book https://arxiv.org/abs/2209.01506,
  Maia-1 https://www.maiachess.com/blog/maia-v1
- **Data to steal.** Gigafish (3.9B fens, 1B trained, loss never flattened):
  https://blog.lukesalamone.com/posts/distilling-stockfish — strongest
  evidence for "keep scaling data". Deduped lichess:
  https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized
- **Loss mix.** `L=(1-b)*CE(hard)+b*T²*KL(soft)`: hard prevents inheriting
  teacher blind spots, soft speeds/regularizes. Quiet-only filtering (drop
  checks/captures where static-vs-quiescence >60cp) saves tiny capacity.
- **Metric fix.** Top1-exact understates (d4 move in d10 top-3 70%). Add top-3
  hit + policy KL alongside top1-agree.

## 2. Faster (inference, <10ms CPU)
- **int8 PTQ/QAT.** Value trunk int8 per-channel, policy logits fp16
  (argmax-sensitive). NNUE recipe: QA scales +Accumulator quantization
  (256/64/128), negligible loss on shallow nets.
  Ref: https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md,
  https://pytorch.org/blog/int8-quantization/ (~3x geomean on x86)
- **SIMD.** AVX2 `_mm256_dpbusd_epi32` + NEON fallback; int8 matmul up to 7x
  kernel-level on ARM. Our Rust port (`src/net.rs`) is the place.
- **Native port, no runtime.** `include_bytes!(net.bin)`, conv-biasless+ReLU+SE
  only — no ONNX/libtorch at inference (already the league design).
- **Search-side (free Elo).** PUCT + early-stop + top-k quiet narrowing + same-code
  quiescence + transposition table already in `src/search.rs`; 100-200 sims
  give ~800 Elo free per `docs/02_TINY_ARCH.md`. Batch GPU eval
  (`training/eval_server.py`) for throughput.

## 3. Training efficiency (already have → keep)
Mirror-aug R10-safe ✓, FEN-disjoint val ✓, best-val ship ✓, cosine + grad-clip +
wd ✓, HF streaming (no 42GB download) ✓, `--only-stage` crash recovery ✓.

## 4. Prioritized next steps
1. **10ep lichess** (curve never flattened: 19→21→22.8% all BEST). Free.
2. **5-10M rows → ~1-2M chains** on Nano; watch val-vs-train gap.
3. **Temp sweep** (cp/100/200/400) + top-3-hit metric. Cheap, informs all runs.
4. **Single-PV rows → value-only training** (recover the dropped 95k/1M).
5. **Micro-FiLM 2.5M** when Nano val flats (~1-5M chains expected).
6. **int8 export + Rust latency bench** before any Small-tier talk.

## 5. Architectures (researched 2026-09-16, user Q: transformer/RNN/HRM vs CNN)

- **CNN (current): KEEP as baseline.** Still SOTA for play (AlphaZero/Lc0).
  Upgrade path inside CNN: MobileNet inverted-bottleneck + chess-specific
  kernels (rook/bishop/knight masks) — Cazenave shows better accuracy with
  FEWER params; masks act as chess-matched regularizer.
  Ref: https://www.lamsade.dauphine.fr/~cazenave/papers/ComparingArchitecturesChess.pdf
- **Transformer/ViT: the real alternative.** Evidence is strong at small scale:
  ViT-Small 2.64M → 1817 searchless Elo, 10x param-efficiency vs ResNet
  (mateuszgrzyb/searchless-chess, 316M positions); Maia-3-5M 55.4%
  move-match via Chessformer GAB + attention source-dest head (ICLR 2026);
  neural-chess v3.1: pure square-token transformer, conv stem = dead weight,
  70k params beats SF-easiest. Why it fits our blunder problem: self-attention
  sees any-square→any-square in ONE layer (pins/forks/skewers are global);
  CNN needs stacked 3x3s to grow receptive field. 64 tokens → attention is
  O(64²), trivial. Fits Micro tier (5-layer ViT-256 ≈ 2.5M, already in
  docs/02_TINY_ARCH.md as the alternative).
  Refs: https://arxiv.org/abs/2605.19091, https://github.com/mateuszgrzyb-pl/searchless-chess,
  https://github.com/pbaer/neural-chess
  Cost: Rust port = matmuls (portable, slower than conv without SIMD); int8
  harder than conv. Train in PyTorch first, port if WAC/Elo wins.
- **RNN/LSTM: NO.** Chess is fully observable Markov — history planes + search
  already = memory (docs/02 settled this). LSTMs add sequential bottleneck
  (no GPU parallelism), BPTT instability, 5-10x slowdown, zero Elo gain in
  every trial. Dead end, don't revisit.
- **HRM: NO (for us).** Seductive (27M, Sudoku/Maze near-perfect, no CoT) but
  ARC-Prize teardown: hierarchy itself ≈ no gain vs same-size transformer;
  gains came from outer-loop refinement + test-time training ON eval tasks via
  puzzle_id embeddings — i.e. memorization substrate, can't generalize to
  unseen positions. Chess has 10^120 positions and <10ms budget; HRM needs
  recurrent unrolling steps at inference (latency) and has zero chess results.
  Revisit only if someone publishes HRM-chess with held-out gains.
  Refs: https://arxiv.org/abs/2506.21734, https://arcprize.org/blog/hrm-analysis
- **Decision:** Nano-CNN now → next arch bet = 2-3M square-token ViT
  (GAB-lite + attention policy head) on identical lichess chains, judged by
  WAC@0 + Elo. Flat Blanche of CNN upgrades (chess-kernel masks) is the
  cheap parallel bet.
