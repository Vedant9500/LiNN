//! Opening book: 26 ECO-spread lines played as move sequences (Phase 2d).
//!
//! Why sequences, not FENs: playing through [`HistoryBoard`](crate::HistoryBoard)
//! keeps repetition history, move numbering, and full PGN movetext correct.
//! Method (CCRL/TCEC practice): rotate lines, play each twice with colors
//! reversed (switched-side testing) — never grind one startpos.
//! Lines verified legal with python-chess (`training/` generator); exits are
//! quiet main-line positions with >=20 replies. ECO spread: A3 B8 C7 D4 E4.

/// Book opening lines: (name, UCI moves from startpos).
/// Verified legal with python-chess; exits are quiet, >=20 replies.
pub const OPENINGS: &[(&str, &[&str])] = &[
    ("Ruy Lopez Closed", &["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1"]),
    ("Italian Giuoco Piano", &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3"]),
    ("Sicilian Najdorf", &["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("Sicilian Dragon", &["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6"]),
    ("French Winawer", &["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4"]),
    ("Caro Advance", &["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"]),
    ("Caro Main", &["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4"]),
    ("QGD Orthodox", &["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7"]),
    ("Nimzo Indian", &["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("KID Classical", &["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e7e5"]),
    ("Grunfeld", &["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"]),
    ("London System", &["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6", "g1f3", "c7c5"]),
    ("Scotch Game", &["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4"]),
    ("Petroff", &["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6"]),
    ("Scandinavian", &["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"]),
    ("English", &["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"]),
    ("Evans Gambit", &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4"]),
    ("Vienna", &["e2e4", "e7e5", "b1c3", "g8f6", "f2f4"]),
    ("KGA", &["e2e4", "e7e5", "f2f4", "e5f4", "g1f3"]),
    ("Slav", &["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3"]),
    ("Dutch Leningrad", &["d2d4", "f7f5", "c2c4", "g8f6", "g2g3", "g7g6"]),
    ("Benoni", &["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6"]),
    ("Alekhine", &["e2e4", "g8f6", "e4e5", "f6d5", "d2d4"]),
    ("Pirc", &["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"]),
    ("Ruy Berlin", &["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"]),
    ("Catalan", &["d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5", "f1g2"]),
];

/// Parse a book UCI string against the current board.
///
/// cozy-chess encodes castling king-captures-rook (`e1h1`), while PGN/UCI
/// convention (and our training labels) use king-destination (`e1g1`).
/// A king moving two squares sideways is unambiguously a castle, so we
/// rewrite the target to the rook square — but ONLY for kings (a rook can
/// legally play e1g1 too).
pub fn book_move(board: &cozy_chess::Board, uci: &str) -> cozy_chess::Move {
    let mv: cozy_chess::Move = uci.parse().unwrap();
    if board.piece_on(mv.from) != Some(cozy_chess::Piece::King) {
        return mv;
    }
    let (ff, rf) = (mv.from.file() as u8, mv.from.rank() as u8);
    let (tf, rt) = (mv.to.file() as u8, mv.to.rank() as u8);
    if rf == rt && tf.abs_diff(ff) == 2 {
        let rook_file = if tf > ff { cozy_chess::File::H } else { cozy_chess::File::A };
        return cozy_chess::Move {
            from: mv.from,
            to: cozy_chess::Square::new(rook_file, mv.from.rank()),
            promotion: None,
        };
    }
    mv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HistoryBoard;
    use std::collections::HashSet;

    #[test]
    fn all_lines_replay_legal() {
        assert_eq!(OPENINGS.len(), 26);
        let mut names = HashSet::new();
        for (name, moves) in OPENINGS {
            assert!(names.insert(*name), "duplicate {name}");
            assert!((5..=12).contains(&moves.len()), "{name}: odd length");
            let mut h = HistoryBoard::startpos();
            for u in *moves {
                let mv = book_move(h.board(), u);
                assert!(h.legal_moves().contains(&mv), "{name}: illegal {u}");
                h.play(mv);
            }
            // Quiet exit with replies (castling line included).
            assert!(h.legal_moves().len() >= 20, "{name}: too few replies");
        }
    }
}
