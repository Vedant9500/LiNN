//! Guarded board: `cozy-chess` is ground truth + repetition tracking.
//!
//! Caller guarantees nothing; every move played comes from the legal list,
//! so illegal positions cannot be constructed through this API.

use cozy_chess::{Board, GameStatus, Move};
use std::collections::HashMap;

/// Terminal or ongoing outcome of a guarded game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameOutcome {
    Ongoing,
    /// Winner to move's opponent mated them: `White`/`Black` won, or draw.
    WhiteWins,
    BlackWins,
    Draw(&'static str),
}

/// Board + position history for threefold + 50-move rule.
/// History stores hashes of piece placement + side to move (cheap, enough
/// for Phase 0 self-play adjudication; full 8-plane history for the net
/// input arrives in Phase 1).
pub struct HistoryBoard {
    board: Board,
    seen: HashMap<u64, u8>,
    plies: u32,
}

fn hash_board(b: &Board) -> u64 {
    // cozy-chess 0.3 exposes an inherent Zobrist-style `hash()`.
    b.hash()
}

impl HistoryBoard {
    pub fn startpos() -> Self {
        Self::from_board(Board::default())
    }

    /// Start from an arbitrary position (e.g. a book FEN). Repetition history
    /// begins here — earlier game history is unknown, same bootstrap as the
    /// net's zeroed history planes.
    pub fn from_board(board: Board) -> Self {
        let mut seen = HashMap::new();
        seen.insert(hash_board(&board), 1);
        Self { board, seen, plies: 0 }
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn plies(&self) -> u32 {
        self.plies
    }

    /// How many times `b` already occurs in game history (0 = never).
    /// A move leading to `b` creates occurrence `count + 1`; fast-search's
    /// winning-repetition guard uses this (docs/09 §10.4.2).
    pub fn repetition_count(&self, b: &Board) -> u8 {
        self.seen.get(&hash_board(b)).copied().unwrap_or(0)
    }

    /// All legal moves. Zero allocs beyond the returned Vec (caller reuses).
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut v = Vec::with_capacity(32);
        self.board.generate_moves(|pm| {
            v.extend(pm);
            false
        });
        v
    }

    /// Play a move that MUST come from [`legal_moves`](Self::legal_moves).
    /// Panics loudly on illegal input — guards, not validation.
    pub fn play(&mut self, mv: Move) {
        let legal = self.legal_moves();
        assert!(
            legal.contains(&mv),
            "LiNN guard: attempted illegal move {mv:?}"
        );
        self.board.play_unchecked(mv);
        self.plies += 1;
        *self.seen.entry(hash_board(&self.board)).or_insert(0) += 1;
    }

    /// Adjudicate: mate / stalemate / 50-move / threefold / insufficient.
    pub fn outcome(&self) -> GameOutcome {
        if self.board.halfmove_clock() >= 100 {
            return GameOutcome::Draw("fifty-move");
        }
        if self.seen.values().any(|&c| c >= 3) {
            return GameOutcome::Draw("threefold");
        }
        // Cheap insufficient-material: K vs K, K+minor vs K.
        if insufficient_material(&self.board) {
            return GameOutcome::Draw("material");
        }
        // status() is only valid when moveless; check move count first
        // (cozy computes status from movelessness internally, but calling it
        // every ply costs movegen — do it only when needed).
        let mut n = 0;
        self.board.generate_moves(|_| {
            n += 1;
            true // early exit after first legal move
        });
        if n > 0 {
            return GameOutcome::Ongoing;
        }
        match self.board.status() {
            GameStatus::Won => {
                // Side to move is mated, so the OTHER side won.
                match self.board.side_to_move() {
                    cozy_chess::Color::White => GameOutcome::BlackWins,
                    cozy_chess::Color::Black => GameOutcome::WhiteWins,
                }
            }
            GameStatus::Drawn => GameOutcome::Draw("stalemate"),
            GameStatus::Ongoing => GameOutcome::Ongoing, // unreachable, be safe
        }
    }
}

pub(crate) fn insufficient_material(b: &Board) -> bool {
    use cozy_chess::{Color, Piece};
    let mut non_kings = 0;
    for c in [Color::White, Color::Black] {
        for p in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
        ] {
            non_kings += (b.colored_pieces(c, p)).len();
        }
    }
    if non_kings == 0 {
        return true; // K vs K
    }
    if non_kings == 1 {
        // Single minor, no pawns/majors.
        for c in [Color::White, Color::Black] {
            if !(b.colored_pieces(c, Piece::Knight)).is_empty()
                || !(b.colored_pieces(c, Piece::Bishop)).is_empty()
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_has_20_legal() {
        let h = HistoryBoard::startpos();
        assert_eq!(h.legal_moves().len(), 20);
    }

    #[test]
    fn illegal_play_panics() {
        let mut h = HistoryBoard::startpos();
        let bad = Move {
            from: cozy_chess::Square::E2,
            to: cozy_chess::Square::E5,
            promotion: None,
        };
        // e2e5 is illegal from startpos (blocked); must panic, never corrupt.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| h.play(bad)));
        assert!(r.is_err());
    }

    #[test]
    fn stalemate_is_draw() {
        // Classic stalemate: Black to move, no legal moves, not in check.
        let b: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        let h = HistoryBoard { board: b, seen: HashMap::new(), plies: 0 };
        assert_eq!(h.outcome(), GameOutcome::Draw("stalemate"));
    }

    #[test]
    fn mate_scores_winner() {
        // Fool's mate final: White to move and mated → Black wins.
        let b: Board =
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
                .parse()
                .unwrap();
        let h = HistoryBoard { board: b, seen: HashMap::new(), plies: 0 };
        assert_eq!(h.outcome(), GameOutcome::BlackWins);
    }
}
