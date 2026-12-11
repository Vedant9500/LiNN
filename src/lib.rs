//! LiNN (Lily's Neural Network): guarded chess — rules are code,
//! strategy is learned. `cozy-chess` movegen is ground truth; the net
//! only ever proposes moves from the legal list.
//!
//! Current champion: lily_v2 PAWN net (`pawn_net`, AVX-512 INT8
//! kernels) + Mode C persistent PUCT search (`fast_search`, default in
//! the UCI binary `src/bin/uci.rs`). Bench tools: `infer` (eval timing /
//! dumps), `puzzles_fast`, `match_fast`. Legacy training/selfplay code
//! lives in the external archive (see git history).

pub mod board;
pub mod fast_search;
pub mod net;
pub mod pawn_net;
pub mod policy;
pub mod prep_v2;
pub mod search;

pub use board::{HistoryBoard, GameOutcome};
pub use policy::{softmax_over_legal, argmax_index, sample_index};
