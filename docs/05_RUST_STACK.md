# 05 — Rust vs C++ verdict: Rust (fallback C++)

**Winner: Rust. Fallback: C++.** Reason: you already ship Rust
(Lily + NNUE crate + bullet trainer), and Rust matches C++ where it matters.

## Evidence

| Need | Rust | C++ |
|---|---|---|
| Movegen | `cozy-chess` ~600M nps, `ultrachess` 836M (3.7× shakmaty). Stockfish-class. | `chess.hpp` header-only, Gigantua 2100M. Faster extreme, irrelevant vs eval cost. |
| Tiny-net training | `bullet` (jw1912): domain NNUE trainer, Rust+CUDA, SOTA 2025–26, already used for champ. `Burn` 0.21 for policy/value prototyping in same binary. | LibTorch full API but GB binaries + CMake hell. Python+ONNX split breaks the self-play-in-one-binary loop. |
| Inference (what ships) | Hand-rolled int8 SIMD (`std::arch` AVX2/NEON) + `include_bytes!` single binary. Proven: NNUE crate 78 ns forward, 6.5× SIMD, zero-alloc gate. | Same technique, no advantage; dependency hell for same result. |
| Self-play loop | `rayon` + ownership = safe parallel MCTS/datagen/search, no GIL/races. | Doable, memory-safety burden. |

## Stack (locked for v1)

- `cozy-chess` (movegen) + hand-rolled policy/value net + PUCT-MCTS +
  `bullet` (value-distill recipe) + `Burn` (policy training prototype) or
  plain `candle` for inference-only experiments.
- `cargo` single binary: movegen + search + self-play datagen + inference.
- Training on RTX 4060 via `CubeCL-CUDA` (Burn) / bullet-CUDA; inference CPU-only.

## Fallback (C++)

`chess.hpp` + custom NNUE + ONNX Runtime + Python PyTorch trainer. Choose only
if you pivot to 50M+ transformer where hand-rolled SIMD is impractical and you
need the Python ecosystem. Not v1.

## Phase 0 scaffold (next change)

`cargo init --lib`, `cozy-chess` dep, `Board` wrapper (FEN + history-8),
`PolicyMask` (logits[1968] → legal gather → softmax), masked-random player,
100-game self-play smoke test, 0% illegal gate. No weights yet.
