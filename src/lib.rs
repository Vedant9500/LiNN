//! Lily (LiNN — Lily's Neural Network): guarded transformer chess engine.
//! `cozy-chess` movegen is ground truth; the net only ever proposes
//! moves from the legal list.
//!
//! Includes Flash v4 (0.74M / 742,795 params, ~0.51 ms/eval) and the
//! 3.16M champion `lily_v2` (`pawn_net`, AVX-512 INT8/BF16 kernels) +
//! Mode C persistent PUCT search (`fast_search`, default in `src/bin/uci.rs`).
//! Bench tools: `infer` (eval timing / dumps), `puzzles_fast`, `match_fast`.
//! Legacy training/selfplay code lives in the external archive (see git history).

pub mod board;
pub mod fast_search;
pub mod net;
pub mod pawn_net;
pub mod policy;
pub mod prep_v2;
pub mod search;

pub use board::{HistoryBoard, GameOutcome};
pub use policy::{softmax_over_legal, argmax_index, sample_index};
