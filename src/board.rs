//! Guarded board: `cozy-chess` is ground truth + repetition tracking.
//!
//! Caller guarantees nothing; every move played comes from the legal list,
//! so illegal positions cannot be constructed through this API.

use cozy_chess::{Board, GameStatus, Move, Piece};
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
#[derive(Clone)]
pub struct HistoryBoard {
    board: Board,
    seen: HashMap<u64, u8>,
    plies: u32,
}

/// The EP file if an en-passant capture is actually legal here
/// (mirrors cozy's `same_position` effective-EP: a side-to-move pawn
/// attacks the EP square and playing it is legal, pins included).
fn effective_ep_file(b: &Board) -> Option<cozy_chess::File> {
    let ep = b.en_passant()?;
    let color = b.side_to_move();
    let (ep_rank_idx, atk_rank_idx) = match color {
        cozy_chess::Color::White => (5usize, 4usize), // target rank 6, pawn on rank 5
        cozy_chess::Color::Black => (2usize, 3usize), // target rank 3, pawn on rank 4
    };
    let f = ep as i32;
    for df in [-1i32, 1i32] {
        let af = f + df;
        if !(0..8).contains(&af) {
            continue;
        }
        let from = cozy_chess::Square::index_const(atk_rank_idx * 8 + af as usize);
        if b.piece_on(from) == Some(Piece::Pawn) && b.color_on(from) == Some(color) {
            let to = cozy_chess::Square::index_const(ep_rank_idx * 8 + f as usize);
            if b.is_legal(Move { from, to, promotion: None }) {
                return Some(ep);
            }
        }
    }
    None
}

fn hash_board(b: &Board) -> u64 {
    // Repetition identity (FIDE): EP counts only when an EP capture is
    // legal. cozy's raw hash() includes the EP file after every double
    // push, which split uncapturable-EP positions from their repeats.
    if effective_ep_file(b).is_some() {
        b.hash()
    } else {
        b.hash_without_ep()
    }
}

/// Effective-EP Zobrist key for transposition DAGs (`CTree`) and repetition
/// tracking: preserves EP file when a legal en-passant capture exists, and
/// strips it otherwise.
pub fn effective_ep_hash(b: &Board) -> u64 {
    hash_board(b)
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

    /// Raw repetition-count map (board hash -> occurrences), for epoch
    /// snapshots in search (Bug 7): a continuing game only appends counts.
    pub fn repetition_counts(&self) -> &HashMap<u64, u8> {
        &self.seen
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
        let e = self.seen.entry(hash_board(&self.board)).or_insert(0);
        *e = e.saturating_add(1);
    }

    /// Adjudicate: mate / stalemate first (a mate delivered on the
    /// 100th halfmove stands), then fifty-move, threefold (current
    /// position only), insufficient material.
    pub fn outcome(&self) -> GameOutcome {
        // status() is only valid when moveless; check move count first
        // (cozy computes status from movelessness internally, but calling it
        // every ply costs movegen — do it only when needed).
        let mut n = 0;
        self.board.generate_moves(|_| {
            n += 1;
            true // early exit after first legal move
        });
        if n == 0 {
            return match self.board.status() {
                GameStatus::Won => {
                    // Side to move is mated, so the OTHER side won.
                    match self.board.side_to_move() {
                        cozy_chess::Color::White => GameOutcome::BlackWins,
                        cozy_chess::Color::Black => GameOutcome::WhiteWins,
                    }
                }
                GameStatus::Drawn => GameOutcome::Draw("stalemate"),
                GameStatus::Ongoing => GameOutcome::Ongoing, // unreachable, be safe
            };
        }
        if self.board.halfmove_clock() >= 100 {
            return GameOutcome::Draw("fifty-move");
        }
        if self.repetition_count(&self.board) >= 3 {
            return GameOutcome::Draw("threefold");
        }
        if insufficient_material(&self.board) {
            return GameOutcome::Draw("material");
        }
        GameOutcome::Ongoing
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
    if non_kings == 2 {
        // Lone bishops, one per side, on same-coloured squares: dead.
        let mut squares: Vec<cozy_chess::Square> = Vec::new();
        for c in [Color::White, Color::Black] {
            let bb = b.colored_pieces(c, Piece::Bishop);
            if bb.len() != 1 {
                return false;
            }
            squares.extend(bb.iter());
        }
        let colour = |s: cozy_chess::Square| (s.file() as usize + s.rank() as usize) % 2;
        return colour(squares[0]) == colour(squares[1]);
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

    /// Bug 6c: mate delivered on the 100th halfmove is a win, not a
    /// fifty-move draw (legal-empty checked before the fifty rule).
    #[test]
    fn mate_at_hm100_is_win_not_fifty_draw() {
        let b: Board =
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 100 3"
                .parse()
                .unwrap();
        let h = HistoryBoard::from_board(b);
        assert_eq!(h.outcome(), GameOutcome::BlackWins);
        // Non-terminal at hm=100 is still the fifty-move draw.
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 1".parse().unwrap();
        assert_eq!(HistoryBoard::from_board(b).outcome(), GameOutcome::Draw("fifty-move"));
    }

    /// Bug 6c: threefold adjudication is about the *current* position.
    #[test]
    fn threefold_current_position_only() {
        let mut h = HistoryBoard::startpos();
        for s in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            h.play(s.parse().unwrap());
        }
        assert_eq!(h.outcome(), GameOutcome::Ongoing); // startpos seen 2x
        for s in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            h.play(s.parse().unwrap());
        }
        assert_eq!(h.outcome(), GameOutcome::Draw("threefold")); // seen 3x
    }

    /// Bug 6c: K+B vs K+B with same-coloured bishops is dead; opposite
    /// colours are not.
    #[test]
    fn kb_vs_kb_same_colour_is_dead() {
        let same: Board = "7k/8/8/8/5b2/8/8/2B1K3 w - - 0 1".parse().unwrap(); // Bc1, Bf4 both dark
        assert!(insufficient_material(&same));
        let opp: Board = "7k/8/8/5b2/8/8/8/2B1K3 w - - 0 1".parse().unwrap(); // Bc1 dark, Bf5 light
        assert!(!insufficient_material(&opp));
        assert_eq!(HistoryBoard::from_board(same).outcome(), GameOutcome::Draw("material"));
    }

    /// Bug 6b: repetition identity ignores an EP file that nobody can
    /// capture, but distinguishes a legally capturable EP.
    #[test]
    fn repetition_identity_ep_aware() {
        // After 1.e4 the EP file is set but no black pawn can capture:
        // the same placement with ep="-" is the same position.
        let mut h = HistoryBoard::startpos();
        h.play("e2e4".parse().unwrap());
        let no_ep: Board = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".parse().unwrap();
        assert_eq!(h.repetition_count(&no_ep), 1, "uncapturable EP must not split identity");

        // With a white pawn on e5 and black pawn just played d7-d5,
        // exd6 e.p. is legal: ep="-" is a *different* position.
        let with_ep: Board = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2".parse().unwrap();
        let without_ep: Board = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2".parse().unwrap();
        let h2 = HistoryBoard::from_board(with_ep.clone());
        assert_eq!(h2.repetition_count(&with_ep), 1);
        assert_eq!(h2.repetition_count(&without_ep), 0, "capturable EP must split identity");
    }
}
