//! S2 audit: S1-default + forced-evidence veto chain (value-net-free).
//!
//! Rust port of `experiments/s1s2/s2_audit.py:audit_pick` (S2 ship rule).
//! Per position: S1 ranks the top-k legal moves; each candidate is audited
//! in order with a 1.5-ply full-width material-truth scan:
//!   - delivers mate -> ACCEPT immediately;
//!   - self-stalemate -> veto;
//!   - any reply delivers mate -> VETO (forced evidence, always);
//!   - worst reply drops stm-relative material >= threshold -> VETO,
//!     unless `guard_checks` and the candidate gives check (sac-attack
//!     pattern: 1.5-ply material can't see past a sound sac — 40% of WAC
//!     solutions give check).
//! First non-vetoed candidate wins; all vetoed -> fall back to #1.
//! No net calls: pure movegen + material counting (microseconds/position).

use cozy_chess::{Board, Move, Piece};

fn piece_cp(p: Piece) -> i32 {
    match p {
        Piece::Pawn => 100,
        Piece::Knight => 320,
        Piece::Bishop => 330,
        Piece::Rook => 500,
        Piece::Queen => 900,
        Piece::King => 0,
    }
}

/// Stm-relative material in centipawns (K=0). After candidate+reply (2 plies)
/// the side to move equals the root side, so leaf values compare directly
/// to the root value — same frame as the Python audit.
pub fn material_stm(b: &Board) -> i32 {
    let mut s = 0i32;
    for i in 0..64 {
        let sq = cozy_chess::Square::index(i);
        let (Some(pc), Some(cc)) = (b.piece_on(sq), b.color_on(sq)) else {
            continue;
        };
        let v = piece_cp(pc);
        if cc == b.side_to_move() {
            s += v;
        } else {
            s -= v;
        }
    }
    s
}

/// True when `b` has no legal moves (early-exit count, no alloc).
fn moveless(b: &Board) -> bool {
    let mut n = 0;
    b.generate_moves(|_| {
        n += 1;
        true
    });
    n == 0
}

/// Veto chain over S1-ordered `cands` (must be non-empty, all legal on
/// `board`). Returns `(pick, n_vetoed)`; `n_vetoed` counts rejections before
/// the pick (== position index, or `cands.len()` on all-vetoed fallback).
pub fn audit_pick(board: &Board, cands: &[Move], threshold_cp: i32, guard_checks: bool) -> (Move, usize) {
    assert!(!cands.is_empty(), "audit: no candidates (adjudicate first)");
    let m0 = material_stm(board);
    for (pos, &mv) in cands.iter().enumerate() {
        let mut b = board.clone();
        b.play_unchecked(mv);
        if moveless(&b) {
            // Candidate ends the game: mate delivered = accept now;
            // stalemate offered = veto, try next.
            if !b.checkers().is_empty() {
                return (mv, pos);
            }
            continue;
        }
        let gives_check = !b.checkers().is_empty();
        let mut mated = false;
        let mut worst = i32::MAX;
        let mut done = false;
        b.generate_moves(|pm| {
            for r in pm {
                let mut lb = b.clone();
                lb.play_unchecked(r);
                if moveless(&lb) {
                    if !lb.checkers().is_empty() {
                        mated = true; // reply mates us: forced evidence
                        done = true;
                        break;
                    }
                    worst = worst.min(0); // reply stalemates: draw = 0
                    continue;
                }
                // 2 plies -> stm == root stm: directly comparable.
                worst = worst.min(material_stm(&lb));
            }
            done
        });
        if mated {
            continue;
        }
        if !(guard_checks && gives_check) && worst < m0 - threshold_cp {
            continue;
        }
        return (mv, pos);
    }
    (cands[0], cands.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(u: &str) -> Move {
        u.parse().unwrap()
    }

    #[test]
    fn material_startpos_is_zero_both_stm() {
        let b: Board = Board::default();
        assert_eq!(material_stm(&b), 0);
        let mut b2 = b.clone();
        b2.play_unchecked(mv("e2e4")); // black stm, symmetric
        assert_eq!(material_stm(&b2), 0);
    }

    #[test]
    fn material_counts_sides() {
        // White up a knight: +320 stm-relative either side to move.
        let b: Board = "4k3/8/8/8/8/8/8/4KN2 w - - 0 1".parse().unwrap();
        assert_eq!(material_stm(&b), 320);
    }

    #[test]
    fn quiet_startpos_accepts_first() {
        let b = Board::default();
        let (pick, nvet) = audit_pick(&b, &[mv("e2e4"), mv("d2d4")], 300, true);
        assert_eq!((pick, nvet), (mv("e2e4"), 0));
    }

    #[test]
    fn delivered_mate_accepted_immediately() {
        // Scholar's: Qxf7# ends the game — accept, nothing vetoed.
        let b: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1"
            .parse()
            .unwrap();
        let (pick, nvet) = audit_pick(&b, &[mv("h5f7"), mv("f2f3")], 300, true);
        assert_eq!((pick, nvet), (mv("h5f7"), 0));
    }

    #[test]
    fn mate_allowing_move_vetoed() {
        // Fool's pattern: f5 allows ...Qh4#, Nf3 doesn't (python-verified).
        let b: Board = "rnbqkbnr/pppp1ppp/8/4p3/5PP1/8/PPPPP2P/RNBQKBNR w KQkq - 0 1"
            .parse()
            .unwrap();
        let (pick, nvet) = audit_pick(&b, &[mv("f4f5"), mv("g1f3")], 300, true);
        assert_eq!((pick, nvet), (mv("g1f3"), 1));
    }

    #[test]
    fn check_guard_keeps_unsound_looking_sac() {
        // Qxh7+ wins a pawn for the queen at 1.5 ply (python-verified:
        // unguarded vetoes, guarded keeps — the WAC sac-attack pattern).
        let b: Board = "6k1/5ppp/8/8/8/3Q4/5PPP/6K1 w - - 0 1".parse().unwrap();
        let (pick, nvet) = audit_pick(&b, &[mv("d3h7"), mv("g1h1")], 300, false);
        assert_eq!((pick, nvet), (mv("g1h1"), 1));
        let (pick, nvet) = audit_pick(&b, &[mv("d3h7"), mv("g1h1")], 300, true);
        assert_eq!((pick, nvet), (mv("d3h7"), 0));
    }
}
