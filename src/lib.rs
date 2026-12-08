//! LiNN Phase 0: guarded chess — rules are code, strategy is learned.
//!
//! The net NEVER decides legality. `cozy-chess` movegen is ground truth;
//! policy code operates on the legal-move list only. Fixed 1968-logit head
//! mapping arrives with the first weights (Phase 1); until then every op is
//! over `Vec<Move>` legal lists, so an illegal move is unrepresentable.

pub mod audit;
pub mod board;
pub mod fast_search;
pub mod net;
pub mod openings;
pub mod pawn_net;
pub mod policy;
pub mod prep_common;
pub mod search;

pub use board::{HistoryBoard, GameOutcome};
pub use policy::{softmax_over_legal, argmax_index, sample_index};
