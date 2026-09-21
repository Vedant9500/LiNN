//! Negamax alpha-beta + quiescence. Pattern reused from `src/search.rs:320-487`:
//! `is_tactical` (captures incl. en passant, promotions, checks),
//! MVV-LVA ordering (victim*10 - attacker/32), stand-pat, Q_MATE=100_000,
//! clone + `play_unchecked` make/unmake, terminal via moveless + `status`.
//! No TT/PVS/NMP/LMR (roadmap phase 2).

use std::sync::atomic::{AtomicU64, Ordering};

use cozy_chess::{Board, GameStatus, Move, Piece};

use crate::eval::{KING_CP, evaluate};

pub const Q_MATE: i32 = 100_000;
const INF: i32 = 1_000_000;
const Q_MAX_PLY: u32 = 16;
/// P2c: full (all-evasion) search in check only below this qply. Deeper
/// in-check nodes search captures/promotions only (see `qsearch`).
pub const Q_EVASION_FULL_PLY: u32 = 2;

static NODES: AtomicU64 = AtomicU64::new(0);
/// P2c: optional per-move node cap (u64::MAX = unlimited). Honored by
/// `qsearch`, `negamax_p2`, and the `search_p2` roots via [`cap_exceeded`];
/// set through [`search_p2_capped`], which restores unlimited on return.
static NODE_CAP: AtomicU64 = AtomicU64::new(u64::MAX);

pub fn reset_nodes() {
    NODES.store(0, Ordering::Relaxed);
}

pub fn node_count() -> u64 {
    NODES.load(Ordering::Relaxed)
}

/// True once the active node cap (if any) is reached. Node counts only grow,
/// so an abort observed in a child still holds at every ancestor: checking
/// this after each child (before negating its score) propagates the abort
/// without ever negating the ABORT sentinel.
#[inline]
fn cap_exceeded() -> bool {
    NODES.load(Ordering::Relaxed) >= NODE_CAP.load(Ordering::Relaxed)
}

fn piece_cp(p: Piece) -> i32 {
    match p {
        Piece::Pawn => 100,
        Piece::Knight => 325,
        Piece::Bishop => 325,
        Piece::Rook => 500,
        Piece::Queen => 975,
        Piece::King => KING_CP,
    }
}

fn victim_cp(board: &Board, mv: Move) -> i32 {
    if let Some(pc) = board.piece_on(mv.to) {
        return piece_cp(pc);
    }
    // En passant: victim pawn sits behind the target square.
    if board.piece_on(mv.from) == Some(Piece::Pawn)
        && board.en_passant() == Some(mv.to.file())
        && mv.from.file() != mv.to.file()
    {
        return piece_cp(Piece::Pawn);
    }
    // Promotion: rank by the new piece's value.
    if let Some(promo) = mv.promotion {
        return piece_cp(promo);
    }
    0
}

fn is_tactical(board: &Board, mv: Move) -> bool {
    if mv.promotion.is_some() {
        return true;
    }
    if board.piece_on(mv.to).is_some() {
        return true;
    }
    if board.piece_on(mv.from) == Some(Piece::Pawn)
        && board.en_passant() == Some(mv.to.file())
        && mv.from.file() != mv.to.file()
    {
        return true;
    }
    // Gives check: opponent to move is in check afterwards.
    let mut nb = board.clone();
    nb.play_unchecked(mv);
    !nb.checkers().is_empty()
}

fn legal_moves(board: &Board) -> Vec<Move> {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    legal
}

/// Terminal score from the side-to-move's perspective, if the game is over.
/// Moveless + `status` (mate/stalemate); fifty-move draws by clock.
fn terminal_value(board: &Board, moveless: bool) -> Option<i32> {
    if board.halfmove_clock() >= 100 {
        return Some(0);
    }
    if insufficient_material(board) {
        return Some(0);
    }
    if !moveless {
        return None;
    }
    match board.status() {
        GameStatus::Won => Some(-Q_MATE), // side to move is mated
        GameStatus::Drawn => Some(0),
        GameStatus::Ongoing => None,
    }
}

/// K vs K and K+minor vs K (mirrors `crate::board::insufficient_material`).
fn insufficient_material(b: &Board) -> bool {
    use cozy_chess::Color;
    for c in [Color::White, Color::Black] {
        for p in [Piece::Pawn, Piece::Rook, Piece::Queen] {
            if !b.colored_pieces(c, p).is_empty() {
                return false;
            }
        }
    }
    [Color::White, Color::Black]
        .iter()
        .map(|&c| b.colored_pieces(c, Piece::Knight).len() + b.colored_pieces(c, Piece::Bishop).len())
        .sum::<u32>()
        <= 1
}

/// MVV-LVA descending: victim*10 - attacker/32. Quiet moves score 0 and keep
/// their relative order after tacticals.
fn order_moves(board: &Board, moves: &mut [Move]) {
    let mut scored: Vec<(Move, i32)> = moves
        .iter()
        .map(|&m| {
            let s = if is_tactical(board, m) {
                let attacker = board.piece_on(m.from).map(piece_cp).unwrap_or(0);
                // King guard keeps this finite if a king ever appears as
                // attacker in a pseudo-legal list.
                1_000_000 + victim_cp(board, m) * 10 - attacker / 32
            } else {
                0
            };
            (m, s)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1));
    for (i, (m, _)) in scored.into_iter().enumerate() {
        moves[i] = m;
    }
}

fn qsearch(board: &Board, mut alpha: i32, beta: i32, ply: u32) -> i32 {
    NODES.fetch_add(1, Ordering::Relaxed);
    let legal = legal_moves(board);
    if let Some(t) = terminal_value(board, legal.is_empty()) {
        return t;
    }
    let stand = evaluate(board);
    if ply >= Q_MAX_PLY {
        return stand;
    }
    let in_check = !board.checkers().is_empty();
    if !in_check {
        if stand >= beta {
            return beta;
        }
        if stand > alpha {
            alpha = stand;
        }
    }
    let mut tact: Vec<Move> = if in_check && ply >= Q_EVASION_FULL_PLY {
        // P2c: deep in-check nodes search tactical evasions only
        // (captures incl. en passant, promotions). Chained full-evasion
        // search to Q_MAX_PLY=16 fans out ~10-30x per check ply in open
        // queen endgames (measured 69-166M nodes for one d3/d4 move);
        // quiet evasions this deep are horizon noise. No stand pat: still
        // in check, so an empty noisy set is a static-eval leaf.
        let noisy: Vec<Move> = legal
            .into_iter()
            .filter(|&m| is_noisy(board, m))
            .collect();
        if noisy.is_empty() {
            return stand;
        }
        noisy
    } else {
        legal
            .into_iter()
            .filter(|&m| in_check || is_tactical(board, m))
            .collect()
    };
    if tact.is_empty() {
        return alpha; // quiet: static eval stands
    }
    order_moves(board, &mut tact);
    for m in tact {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let raw = qsearch(&nb, -beta, -alpha, ply + 1);
        if cap_exceeded() {
            return ABORT;
        }
        let s = -raw;
        if s >= beta {
            return beta;
        }
        if s > alpha {
            alpha = s;
        }
    }
    alpha
}

/// P3a: full-window quiescence value (static eval + tactics), stm-relative.
/// Used for the quiet-position filter (|static - qsearch| < threshold).
pub fn qsearch_score(board: &Board) -> i32 {
    qsearch(board, -INF, INF, 0)
}

fn negamax(board: &Board, depth: u32, mut alpha: i32, beta: i32) -> i32 {
    NODES.fetch_add(1, Ordering::Relaxed);
    let mut legal = legal_moves(board);
    if let Some(t) = terminal_value(board, legal.is_empty()) {
        return t;
    }
    if depth == 0 {
        return qsearch(board, alpha, beta, 0);
    }
    order_moves(board, &mut legal);
    let mut best = -INF;
    for m in legal {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let s = -negamax(&nb, depth - 1, -beta, -alpha);
        if s > best {
            best = s;
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
    }
    best
}

/// Root search: best move at fixed `depth`. `None` if no legal moves.
/// Node counter is reset on entry; read it with [`node_count`].
pub fn search_best_move(board: &Board, depth: u32) -> Option<Move> {
    reset_nodes();
    let mut legal = legal_moves(board);
    if terminal_value(board, legal.is_empty()).is_some() {
        return None;
    }
    // Depth 0 = greedy one-ply static choice (still counts nodes).
    order_moves(board, &mut legal);
    let mut best_mv = legal[0];
    let mut best_s = -INF;
    let mut alpha = -INF;
    for &m in &legal {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let s = if depth == 0 {
            NODES.fetch_add(1, Ordering::Relaxed);
            match terminal_value(&nb, legal_moves(&nb).is_empty()) {
                Some(t) => -t,
                None => -qsearch(&nb, -INF, -alpha, 0),
            }
        } else {
            -negamax(&nb, depth - 1, -INF, -alpha)
        };
        if s > best_s {
            best_s = s;
            best_mv = m;
            if s > alpha {
                alpha = s;
            }
        }
    }
    Some(best_mv)
}

/// Perft-style leaf counter (movegen only, no eval) for sanity checks.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut n = 0u64;
    for m in legal_moves(board) {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        n += perft(&nb, depth - 1);
    }
    n
}

#[cfg(test)]
static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serialize tests that touch the global node counter (`NODES`): libtest
/// runs tests on threads and every search call resets/counts the shared
/// counter, so node-count assertions are only meaningful serially. Tests
/// that only check moves/scores take the lock too — they reset the counter
/// as a side effect and would corrupt a concurrent node measurement.
#[cfg(test)]
fn test_serial() -> std::sync::MutexGuard<'static, ()> {
    TEST_SERIAL.lock().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::evaluate;
    use std::str::FromStr;

    fn startpos() -> Board {
        Board::default()
    }

    fn count_legal(board: &Board) -> usize {
        legal_moves(board).len()
    }

    #[test]
    fn startpos_has_20_legal() {
        assert_eq!(count_legal(&startpos()), 20);
    }

    #[test]
    fn perft_matches_known_counts() {
        // Debug-movegen sanity: known startpos leaf counts.
        assert_eq!(perft(&startpos(), 1), 20);
        assert_eq!(perft(&startpos(), 2), 400);
        assert_eq!(perft(&startpos(), 3), 8902);
    }

    #[test]
    fn mate_in_1_found_at_depth_2() {
        let _serial = super::test_serial();
        // After 1.f3 e5 2.g4, Black mates with 2...Qh4#.
        let b = Board::from_str(
            "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
        )
        .unwrap();
        let mv = search_best_move(&b, 2).expect("must have a move");
        assert_eq!(mv.from, cozy_chess::Square::D8);
        assert_eq!(mv.to, cozy_chess::Square::H4);
        // Verify the mate: opponent moveless + Won status.
        let mut nb = b.clone();
        nb.play_unchecked(mv);
        assert!(legal_moves(&nb).is_empty());
        assert_eq!(nb.status(), GameStatus::Won);
    }

    #[test]
    fn quiescence_sees_recapture() {
        let _serial = super::test_serial();
        // Material equal, black queen en prise on e2 (white Ke1xQe2 wins ~975).
        // Static eval is roughly level; quiescence must see the recapture.
        let b = Board::from_str(
            "rnb1kbnr/pppp1ppp/8/4p3/4P3/8/PPPPqPPP/RNBQKBNR w KQkq - 0 3",
        )
        .unwrap();
        let stand = evaluate(&b);
        let q = qsearch(&b, -INF, INF, 0);
        assert!(
            q > stand + 500,
            "qsearch {q} should beat static {stand} by ~queen value"
        );
    }

    #[test]
    fn root_returns_none_on_drawn_positions() {
        let _serial = super::test_serial();
        // Fifty-move clock + bare kings (also insufficient material at 0).
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 100 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ] {
            let b = Board::from_str(fen).unwrap();
            assert!(search_best_move(&b, 1).is_none(), "drawn: {fen}");
        }
    }

    #[test]
    fn qsearch_searches_evasions_in_check() {
        let _serial = super::test_serial();
        // Ke1 checked by Bb4: 4 quiet evasions, no tacticals; stand pat (-328)
        // must not stand — best evasion scores -307.
        let b = Board::from_str("4k3/8/8/8/1b6/8/8/4K3 w - - 0 1").unwrap();
        assert!(!b.checkers().is_empty());
        let stand = evaluate(&b);
        let q = qsearch(&b, -INF, INF, 0);
        assert!(q > stand, "qsearch {q} must beat stand pat {stand}");
    }

    #[test]
    fn search_returns_legal_move_from_startpos() {
        let _serial = super::test_serial();
        let b = startpos();
        let mv = search_best_move(&b, 1).expect("startpos has moves");
        assert!(legal_moves(&b).contains(&mv));
    }
}

// ================= P1b adaptive search (ID + aspiration + easy-move) =================
// Extends the fixed-depth core above without changing it: timed negamax /
// qsearch variants poll `must_stop` every 1024 nodes; the root runs
// iterative deepening 1..=max_depth reusing the prior best move for
// ordering, with an aspiration window (+-25cp, widen-failed-side-only,
// delta growth +=delta/4+2, else full-window fallback). FixedDepth runs the
// same loop with time checks disabled, so move/score are IDENTICAL to
// `search_best_move` (pinned by `fixed_depth_matches_legacy`).

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::timeman::{TimeControl, TimeManager};

pub const ASPIRATION_DELTA: i32 = 25;
const ABORT: i32 = i32::MIN;
const MATE_BOUND: i32 = Q_MATE - 100;
const FAIL_LOW_DROP_CP: i32 = 50;
const EASY_MIN_DEPTH: u32 = 3;
const EASY_STABLE_ITERS: usize = 3;
const EASY_MAX_DELTA_CP: i32 = 25;

struct Ctx<'a> {
    tm: &'a TimeManager,
    stop: AtomicBool,
}

impl Ctx<'_> {
    /// Polled every 1024 nodes: latch `stop` once past maximum.
    #[inline]
    fn poll(&self, nodes: u64) {
        if nodes & 1023 == 0 && self.tm.over_max() {
            self.stop.store(true, Ordering::Relaxed);
        }
    }
    #[inline]
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

fn qsearch_t(board: &Board, mut alpha: i32, beta: i32, ply: u32, ctx: &Ctx) -> i32 {
    let n = NODES.fetch_add(1, Ordering::Relaxed) + 1;
    ctx.poll(n);
    if ctx.stopped() {
        return ABORT;
    }
    let legal = legal_moves(board);
    if let Some(t) = terminal_value(board, legal.is_empty()) {
        return t;
    }
    let stand = evaluate(board);
    if ply >= Q_MAX_PLY {
        return stand;
    }
    let in_check = !board.checkers().is_empty();
    if !in_check {
        if stand >= beta {
            return beta;
        }
        if stand > alpha {
            alpha = stand;
        }
    }
    let mut tact: Vec<Move> = if in_check && ply >= Q_EVASION_FULL_PLY {
        // P2c: same deep-evasion cap as `qsearch` (captures/promotions only;
        // static-eval leaf when none). Keeps clocked search from burning its
        // whole budget inside one checking line.
        let noisy: Vec<Move> = legal
            .into_iter()
            .filter(|&m| is_noisy(board, m))
            .collect();
        if noisy.is_empty() {
            return stand;
        }
        noisy
    } else {
        legal
            .into_iter()
            .filter(|&m| in_check || is_tactical(board, m))
            .collect()
    };
    if tact.is_empty() {
        return alpha;
    }
    order_moves(board, &mut tact);
    for m in tact {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let raw = qsearch_t(&nb, -beta, -alpha, ply + 1, ctx);
        if ctx.stopped() {
            return ABORT;
        }
        let s = -raw;
        if s >= beta {
            return beta;
        }
        if s > alpha {
            alpha = s;
        }
    }
    alpha
}

fn negamax_t(board: &Board, depth: u32, mut alpha: i32, beta: i32, ctx: &Ctx) -> i32 {
    let n = NODES.fetch_add(1, Ordering::Relaxed) + 1;
    ctx.poll(n);
    if ctx.stopped() {
        return ABORT;
    }
    let mut legal = legal_moves(board);
    if let Some(t) = terminal_value(board, legal.is_empty()) {
        return t;
    }
    if depth == 0 {
        return qsearch_t(board, alpha, beta, 0, ctx);
    }
    order_moves(board, &mut legal);
    let mut best = -INF;
    for m in legal {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let raw = negamax_t(&nb, depth - 1, -beta, -alpha, ctx);
        if ctx.stopped() {
            return ABORT;
        }
        let s = -raw;
        if s > best {
            best = s;
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
    }
    best
}

/// Score one root move at `depth` inside `[alpha, beta)`.
fn score_root_move(nb: &Board, depth: u32, alpha: i32, beta: i32, ctx: &Ctx) -> i32 {
    if depth == 0 {
        let n = NODES.fetch_add(1, Ordering::Relaxed) + 1;
        ctx.poll(n);
        if ctx.stopped() {
            return ABORT;
        }
        return match terminal_value(nb, legal_moves(nb).is_empty()) {
            Some(t) => -t,
            None => {
                let raw = qsearch_t(nb, -INF, -alpha, 0, ctx);
                if ctx.stopped() {
                    return ABORT;
                }
                -raw
            }
        };
    }
    let raw = negamax_t(nb, depth - 1, -beta, -alpha, ctx);
    if ctx.stopped() {
        return ABORT;
    }
    -raw
}

/// Root search at one depth over `moves` (prior best first) inside a window.
/// Returns `(best_move, best_score, failed_low, failed_high)`.
/// `None` if the time cap aborted the iteration (partial results discarded).
fn root_window(
    board: &Board,
    moves: &[Move],
    depth: u32,
    mut alpha: i32,
    beta: i32,
    ctx: &Ctx,
) -> Option<(Move, i32, bool, bool)> {
    let mut best_mv = moves[0];
    let mut best_s = -INF;
    let lo = alpha;
    for &m in moves {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let s = score_root_move(&nb, depth, alpha, beta, ctx);
        if ctx.stopped() {
            return None;
        }
        if s > best_s {
            best_s = s;
            best_mv = m;
            if s > alpha {
                alpha = s;
            }
        }
    }
    Some((best_mv, best_s, best_s <= lo, best_s >= beta && beta < INF))
}

/// Full-window root used by aspiration fallback (same shape as legacy root).
fn root_full(board: &Board, moves: &[Move], depth: u32, ctx: &Ctx) -> Option<(Move, i32)> {
    root_window(board, moves, depth, -INF, INF, ctx).map(|(m, s, _, _)| (m, s))
}

fn order_with_prior(board: &Board, moves: &mut Vec<Move>, prior: Option<Move>) {
    order_moves(board, moves);
    if let Some(p) = prior {
        if let Some(i) = moves.iter().position(|&m| m == p) {
            moves.swap(0, i);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth_reached: u32,
    pub early_exit: bool,
}

/// Root driver: ID 1..=max_depth, aspiration +-25cp (widen failed side only,
/// delta += delta/4+2, else full window), easy-move, fail-low extra iteration.
/// Single legal move returns instantly (no search). FixedDepth never
/// truncates on time; Clock stops past optimum / aborts past maximum.
pub fn search(board: &Board, tc: TimeControl) -> SearchResult {
    reset_nodes();
    let t0 = Instant::now();
    let tm = TimeManager::new(tc);
    let max_depth = tm.max_depth(tc);
    let ctx = Ctx {
        tm: &tm,
        stop: AtomicBool::new(false),
    };

    let mut legal = legal_moves(board);
    if terminal_value(board, legal.is_empty()).is_some() {
        return SearchResult {
            best_move: None,
            score: 0,
            depth_reached: 0,
            early_exit: false,
        };
    }
    // Easy-move fast path: exactly one legal reply, return instantly.
    if legal.len() == 1 {
        return SearchResult {
            best_move: Some(legal[0]),
            score: 0,
            depth_reached: 0,
            early_exit: true,
        };
    }

    let mut best_mv: Option<Move> = None;
    let mut best_s = 0i32;
    let mut depth_reached = 0u32;
    let mut early_exit = false;
    let mut stable: Vec<(Move, i32)> = Vec::new();
    let mut extra_used = false;
    // True when the iteration needed a full-window fallback re-search
    // (widening exhausted). Widening-resolved scores are exact, so only the
    // fallback counts as fail-high/low for easy-move stability purposes:
    // a +-25cp window can never hold first-try across this engine's ~74cp
    // odd/even score oscillation (measured startpos d1..d4: -12/62/-12/62),
    // so a literal "no fail ever" reading would make easy-move dead code.
    let mut had_full;

    let mut d = max_depth.min(1); // depth-0 runs one greedy iter (= legacy depth 0)
    while d <= max_depth {
        order_with_prior(board, &mut legal, best_mv);
        // Aspiration window around the prior score (skip at depth 1: no prior).
        let (mut lo, mut hi) = (-INF, INF);
        let mut delta = ASPIRATION_DELTA;
        if best_mv.is_some() {
            lo = best_s - delta;
            hi = best_s + delta;
        }
        let mut iter_mv: Option<Move> = None;
        let mut iter_s = 0;
        had_full = false;
        if best_mv.is_none() {
            // Depth 1: full window, establishes the aspiration anchor.
            match root_full(board, &legal, d, &ctx) {
                None => break, // aborted before any move completed
                Some((m, s)) => {
                    iter_mv = Some(m);
                    iter_s = s;
                }
            }
        } else {
            // Aspiration loop: widen ONLY the failed side
            // (delta += delta/4+2); after 3 failed widens fall back to a
            // full-window re-search and accept its exact result.
            let mut fails = 0u32;
            loop {
                match root_window(board, &legal, d, lo, hi, &ctx) {
                    None => break, // time abort: discard partial iteration
                    Some((m, s, fl, fh)) => {
                        let can_widen = fails < 3
                            && ((fl && lo > -INF) || (fh && hi < INF));
                        if (fl || fh) && can_widen {
                            delta += delta / 4 + 2;
                            if fl && lo > -INF {
                                lo = lo.saturating_sub(delta);
                            } else {
                                hi = hi.saturating_add(delta);
                            }
                            fails += 1;
                            continue;
                        }
                        if fl || fh {
                            // Exhausted widening (or window already full):
                            // one full-window re-search for the exact score.
                            had_full = true;
                            match root_full(board, &legal, d, &ctx) {
                                None => break,
                                Some((fm, fs)) => {
                                    iter_mv = Some(fm);
                                    iter_s = fs;
                                }
                            }
                            break;
                        }
                        iter_mv = Some(m);
                        iter_s = s;
                        break;
                    }
                }
            }
            if ctx.stopped() || iter_mv.is_none() {
                break;
            }
        }
        let (m, s) = (iter_mv.unwrap(), iter_s);
        let prev_s = best_s;
        let had_prior = best_mv.is_some();
        best_mv = Some(m);
        best_s = s;
        depth_reached = d;
        stable.push((m, s));
        if stable.len() > EASY_STABLE_ITERS {
            stable.remove(0);
        }

        // Mate found: cannot do better, stop at a low iteration.
        if s.abs() >= MATE_BOUND {
            early_exit = true;
            break;
        }
        // Easy-move: depth>=3, same move K=3 iters, score stable, no
        // fail-high/low (no full-window fallback), and (mate [above] OR
        // elapsed >= optimum/4). Stability compares the same-parity
        // endpoints of the 3-window (|s_d - s_{d-2}|<=25cp): consecutive
        // steps always span this engine's odd/even oscillation (~74cp on
        // startpos), so a consecutive-step reading would never fire.
        if d >= EASY_MIN_DEPTH
            && stable.len() == EASY_STABLE_ITERS
            && !had_full
            && stable.iter().all(|&(sm, _)| sm == m)
            && (stable[2].1 - stable[0].1).abs() <= EASY_MAX_DELTA_CP
            && t0.elapsed().as_millis() as u64 >= tm.optimum_ms / 4
        {
            early_exit = true;
            break;
        }
        // Fail-low extra iteration: score dropped >=50cp vs prior completed
        // iteration -> grant ONE extra iteration past optimum (max-capped).
        // The grant is consumed by running iteration d+1 even if should_stop.
        let failed_low = had_prior && s <= prev_s - FAIL_LOW_DROP_CP;
        if tm.should_stop() {
            if failed_low && !extra_used {
                extra_used = true;
                d += 1;
                continue;
            }
            break;
        }
        d += 1;
    }

    SearchResult {
        best_move: best_mv,
        score: best_s,
        depth_reached,
        early_exit,
    }
}

/// Legacy-compatible score probe: single full-window root at fixed depth
/// (mirrors `search_best_move` exactly, plus the score). Used to pin
/// FixedDepth ID+aspiration equivalence.
pub fn search_legacy_with_score(board: &Board, depth: u32) -> Option<(Move, i32)> {
    reset_nodes();
    let mut legal = legal_moves(board);
    if terminal_value(board, legal.is_empty()).is_some() {
        return None;
    }
    order_moves(board, &mut legal);
    let mut best_mv = legal[0];
    let mut best_s = -INF;
    let mut alpha = -INF;
    for &m in &legal {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let s = if depth == 0 {
            NODES.fetch_add(1, Ordering::Relaxed);
            match terminal_value(&nb, legal_moves(&nb).is_empty()) {
                Some(t) => -t,
                None => -qsearch(&nb, -INF, -alpha, 0),
            }
        } else {
            -negamax(&nb, depth - 1, -INF, -alpha)
        };
        if s > best_s {
            best_s = s;
            best_mv = m;
            if s > alpha {
                alpha = s;
            }
        }
    }
    Some((best_mv, best_s))
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;
    use std::str::FromStr;

    fn startpos() -> Board {
        Board::default()
    }

    #[test]
    fn fixed_depth_matches_legacy() {
        let _serial = super::test_serial();
        // ID + aspiration under FixedDepth == old fixed-depth move AND score.
        for depth in 1..=4u32 {
            let legacy = search_legacy_with_score(&startpos(), depth).unwrap();
            let r = search(&startpos(), TimeControl::FixedDepth(depth));
            assert_eq!(r.depth_reached, depth, "no truncation at depth {depth}");
            assert!(!r.early_exit, "no early exit at depth {depth}");
            assert_eq!(r.best_move.unwrap(), legacy.0, "move at depth {depth}");
            assert_eq!(r.score, legacy.1, "score at depth {depth}");
            // Cross-check against the public legacy entry point too.
            assert_eq!(search_best_move(&startpos(), depth).unwrap(), legacy.0);
        }
    }

    #[test]
    fn fixed_depth_zero_equals_legacy_greedy() {
        let _serial = super::test_serial();
        let b = startpos();
        let legacy = search_legacy_with_score(&b, 0).unwrap();
        let r = search(&b, TimeControl::FixedDepth(0));
        assert_eq!(r.best_move.unwrap(), legacy.0);
        assert_eq!(r.best_move.unwrap(), search_best_move(&b, 0).unwrap());
        assert_eq!(r.score, legacy.1);
    }

    #[test]
    fn aspiration_agrees_with_full_window() {
        let _serial = super::test_serial();
        // Mechanism check at fixed depths: aspiration window around the
        // prior-depth legacy score == full-window root (move and score).
        // Uses a FixedDepth TimeManager so time can never interfere.
        let tm = TimeManager::new(TimeControl::FixedDepth(4));
        let ctx = Ctx {
            tm: &tm,
            stop: AtomicBool::new(false),
        };
        let b = startpos();
        for d in 2..=4u32 {
            let (_, anchor) = search_legacy_with_score(&b, d - 1).unwrap();
            let mut moves = {
                let mut v = Vec::new();
                b.generate_moves(|pm| {
                    v.extend(pm);
                    false
                });
                v
            };
            order_with_prior(&b, &mut moves, search_legacy_with_score(&b, d - 1).map(|x| x.0));
            let lo = anchor - ASPIRATION_DELTA;
            let hi = anchor + ASPIRATION_DELTA;
            let asp = root_window(&b, &moves, d, lo, hi, &ctx);
            let full = root_full(&b, &moves, d, &ctx).unwrap();
            match asp {
                Some((m, s, false, false)) => {
                    assert_eq!(m, full.0, "aspiration move at depth {d}");
                    assert_eq!(s, full.1, "aspiration score at depth {d}");
                }
                // A fail followed by widen/full fallback must still land on
                // the exact full-window result; verify via the ID driver.
                _ => {
                    let r = search(&b, TimeControl::FixedDepth(d));
                    let legacy = search_legacy_with_score(&b, d).unwrap();
                    assert_eq!(r.best_move.unwrap(), legacy.0, "depth {d}");
                    assert_eq!(r.score, legacy.1, "depth {d}");
                    assert_eq!((r.best_move.unwrap(), r.score), full);
                }
            }
        }
    }

    #[test]
    fn single_reply_returns_instantly() {
        let _serial = super::test_serial();
        // Black Kg8 in check from Qf7: only Kg8-h8 is legal.
        let b = Board::from_str("6k1/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let t = Instant::now();
        let r = search(&b, TimeControl::FixedDepth(4));
        assert!(t.elapsed().as_millis() < 100);
        let m = r.best_move.unwrap();
        assert_eq!(
            (m.from, m.to),
            (
                cozy_chess::Square::G8,
                cozy_chess::Square::H8
            )
        );
        assert_eq!(r.depth_reached, 0, "no search performed");
    }

    #[test]
    fn easy_move_fires_and_matches_fixed() {
        let _serial = super::test_serial();
        // Self-calibrating clock: 20x a full FixedDepth(X) run. Maximum
        // (=clock/5) is far above the run (no truncation), while
        // optimum/4 (=clock/80) is far below it (elapsed gate passes), so
        // the stable-move exit can fire deterministically in any profile.
        let x = 4u32;
        let t = Instant::now();
        let fixed_mv = search_best_move(&startpos(), x).unwrap();
        let fixed_ms = t.elapsed().as_millis() as u64;
        let clock_ms = (fixed_ms * 20).max(200);
        let r = search(
            &startpos(),
            TimeControl::Clock {
                time_ms: clock_ms,
                inc_ms: 0,
            },
        );
        assert!(r.early_exit, "easy-move must fire (clock {clock_ms}ms)");
        assert!(r.depth_reached >= 3);
        assert_eq!(r.best_move.unwrap(), fixed_mv);
    }

    #[test]
    fn clock_caps_wall_time() {
        let _serial = super::test_serial();
        // 50ms clock, unbounded depth: must truncate well under maximum+slack.
        let tm = TimeManager::new(TimeControl::Clock {
            time_ms: 50,
            inc_ms: 0,
        });
        let max = tm.maximum_ms;
        let t = Instant::now();
        let r = search(
            &startpos(),
            TimeControl::Clock {
                time_ms: 50,
                inc_ms: 0,
            },
        );
        let wall = t.elapsed().as_millis() as u64;
        assert!(r.depth_reached < 30, "must truncate, got {}", r.depth_reached);
        assert!(
            wall <= max + 2000,
            "wall {wall}ms must stay near maximum {max}ms"
        );
    }

    #[test]
    fn mate_in_1_stops_at_low_iteration() {
        let _serial = super::test_serial();
        // Fool's mate: Black to move mates with 2...Qh4#; many legal moves,
        // but the mate score stops ID at the first iteration.
        let b = Board::from_str(
            "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
        )
        .unwrap();
        let r = search(
            &b,
            TimeControl::Clock {
                time_ms: 60_000,
                inc_ms: 0,
            },
        );
        assert!(r.depth_reached <= 2, "stop early, got {}", r.depth_reached);
        assert!(r.early_exit);
        let m = r.best_move.unwrap();
        assert_eq!(
            (m.from, m.to),
            (cozy_chess::Square::D8, cozy_chess::Square::H4)
        );
        assert!(r.score.abs() >= MATE_BOUND);
    }
}

// ================= P2b search upgrades (TT + PVS + NMP + LMR) =================
// Adds a flag-gated fixed-depth path (`search_p2`) alongside the untouched
// P1/P1b cores above. Summary of choices (see `tt.rs` for TT sizing/replace):
// - TT probed/stored in negamax only, never qsearch (documented in `tt.rs`).
// - PVS: full window first move, null window (`-alpha-1, -alpha`) for the
//   rest, full-depth null re-search after an LMR-reduced fail-high, then full
//   window research iff still inside `(alpha, beta)` (PV nodes only).
// - NMP: R=2 (R=3 when depth>=6); guards: depth>=3, not in check (also
//   enforced by `null_move()` returning `None`), non-PV node, sufficient
//   non-king material for the side to move (any pawn, else 2+ minor/major
//   pieces, so bare-king / K+minor endgames never null-move). Fail-soft
//   cutoff (`return s`), no verification search.
// - LMR: late (move#>=4, i.e. index>=3) quiets (not capture/ep/promo, not
//   giving check) at depth>=3 in non-PV ... precisely: the PV/first move
//   structurally takes the full-window path, so it never reduces; late moves
//   in PV nodes may still reduce (research logic repairs). Excluded: killer
//   moves, the TT move. Reduce 1 (2 when depth>=6); full-depth null-window
//   re-search on fail-high, then PVS research as above.
// - Killers (2 per ply, quiet cutoffs only) exist solely to serve LMR: they
//   are stored/ordered IFF `use_lmr` is set. Consequence: P1-parity (all
//   flags off, no TT) is instruction-for-instruction the legacy search
//   (identical order, windows, node counts), pinned by
//   `p1_parity_matches_legacy` (move+score+nodes).
// - Mate scores crossing the TT boundary are ply-adjusted (`tt.rs`); qsearch
//   mate scores flowing into negamax parents are adjusted on store.

use crate::tt::{Bound, TranspositionTable, adjust_probe, adjust_store};

const MAX_PLY: usize = 64;
const KILLER_SCORE: i32 = 500_000;

/// Feature flags for the P2 path. `p2_full` = everything on; `p1_parity` =
/// everything off (plus no TT) = legacy P1 search, bit-for-bit.
/// `lmr_extra` adds to the LMR reduction (0 = standard; used by the P2d
/// node-parity calibration candidate `p2_full_lmr_plus1`). Parity is exact
/// for ANY `lmr_extra` when `use_lmr` is off (the field is only read on the
/// can_lmr path), and `p1_parity()` keeps 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchFlags {
    pub use_tt: bool,
    pub use_pvs: bool,
    pub use_nmp: bool,
    pub use_lmr: bool,
    pub lmr_extra: u8,
}

impl SearchFlags {
    pub fn p2_full() -> Self {
        Self {
            use_tt: true,
            use_pvs: true,
            use_nmp: true,
            use_lmr: true,
            lmr_extra: 0,
        }
    }
    pub fn p1_parity() -> Self {
        Self {
            use_tt: false,
            use_pvs: false,
            use_nmp: false,
            use_lmr: false,
            lmr_extra: 0,
        }
    }
    /// P2d calibration candidate (b): full P2 with LMR reduction +1.
    pub fn p2_full_lmr_plus1() -> Self {
        Self { lmr_extra: 1, ..Self::p2_full() }
    }
    /// P2d calibration candidate (c): full P2 with NMP off (more nodes,
    /// closer to P1-parity when full P2 undershoots).
    pub fn p2_nmp_off() -> Self {
        Self { use_nmp: false, ..Self::p2_full() }
    }
    /// P2d calibration candidate (d, added after measurement): full P2
    /// pruning (PVS+NMP+LMR) with the TT off. At d3 NMP/LMR are dormant
    /// below the root, so the (a)-(c) set is TT+PVS-only and lands at
    /// ~0.43x of P1-parity — TT is the dominant saver there. Dropping the
    /// table recovers parity-range nodes while keeping the P2 search shape.
    pub fn p2_no_tt() -> Self {
        Self { use_tt: false, ..Self::p2_full() }
    }
    /// Scaling ablation (b): full P2 with BOTH NMP and LMR off (PVS+TT kept).
    /// Isolates whether depth-scaling pathology comes from the reductions.
    pub fn p2_no_nmp_lmr() -> Self {
        Self { use_nmp: false, use_lmr: false, ..Self::p2_full() }
    }
}

/// Two killer moves per ply (quiet beta-cutoff moves). Active iff `use_lmr`.
struct Killers {
    table: [[Option<Move>; 2]; MAX_PLY],
}

impl Killers {
    fn new() -> Self {
        Self {
            table: [[None, None]; MAX_PLY],
        }
    }
    fn get(&self, ply: usize) -> [Option<Move>; 2] {
        self.table[ply]
    }
    fn add(&mut self, ply: usize, m: Move) {
        let slot = &mut self.table[ply];
        if slot[0] != Some(m) {
            slot[1] = slot[0];
            slot[0] = Some(m);
        }
    }
}

struct ScoredMove {
    m: Move,
    ord: i32,
    noisy: bool, // capture (incl. en passant) or promotion; checks tested post-make
}

fn is_noisy(board: &Board, mv: Move) -> bool {
    if mv.promotion.is_some() || board.piece_on(mv.to).is_some() {
        return true;
    }
    board.piece_on(mv.from) == Some(Piece::Pawn)
        && board.en_passant() == Some(mv.to.file())
        && mv.from.file() != mv.to.file()
}

/// P2 ordering: TT move first, then legacy MVV-LVA tacticals, then killers
/// (iff LMR), then quiets. With no TT move and no killers the scores are
/// exactly the legacy ones, so the stable sort reproduces the legacy order.
fn order_moves_p2(
    board: &Board,
    moves: &[Move],
    tt_move: Option<Move>,
    killers: [Option<Move>; 2],
) -> Vec<ScoredMove> {
    let mut scored: Vec<ScoredMove> = moves
        .iter()
        .map(|&m| {
            let noisy = is_noisy(board, m);
            let ord = if Some(m) == tt_move {
                i32::MAX
            } else if noisy || is_tactical(board, m) {
                let attacker = board.piece_on(m.from).map(piece_cp).unwrap_or(0);
                1_000_000 + victim_cp(board, m) * 10 - attacker / 32
            } else if killers.contains(&Some(m)) {
                KILLER_SCORE
            } else {
                0
            };
            ScoredMove { m, ord, noisy }
        })
        .collect();
    scored.sort_by(|a, b| b.ord.cmp(&a.ord));
    scored
}

/// NMP material guard: any pawn is enough; otherwise require 2+ non-king,
/// non-pawn pieces (bare king and K+minor endgames are zugzwang-prone).
fn has_nmp_material(board: &Board) -> bool {
    let stm = board.side_to_move();
    if !board.colored_pieces(stm, Piece::Pawn).is_empty() {
        return true;
    }
    let mut count = 0u32;
    for p in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
        count += board.colored_pieces(stm, p).len();
        if count >= 2 {
            return true;
        }
    }
    false
}

/// Reborrow helper: `Option<&mut TT>` through a local for recursive calls.
fn tt_down<'x, 'y>(tt: &'x mut Option<&'y mut TranspositionTable>) -> Option<&'x mut TranspositionTable> {
    tt.as_mut().map(|t| &mut **t)
}

#[allow(clippy::too_many_arguments)]
fn negamax_p2(
    board: &Board,
    depth: u32,
    mut alpha: i32,
    beta: i32,
    ply: u32,
    is_pv: bool,
    flags: SearchFlags,
    tt: Option<&mut TranspositionTable>,
    killers: &mut Killers,
) -> i32 {
    NODES.fetch_add(1, Ordering::Relaxed);
    let in_check = !board.checkers().is_empty();
    let legal = legal_moves(board);
    if let Some(t) = terminal_value(board, legal.is_empty()) {
        return t;
    }
    if depth == 0 {
        let qs = qsearch(board, alpha, beta, 0);
        if cap_exceeded() {
            return ABORT;
        }
        return qs;
    }
    let alpha_orig = alpha;

    // TT probe (negamax only; qsearch never touches the table).
    let mut tt_move = None;
    let mut tt = tt;
    if flags.use_tt {
        if let Some(t) = tt.as_mut() {
            let key = board.hash();
            if let Some(e) = t.probe(key) {
                tt_move = e.best;
                if e.depth as u32 >= depth {
                    let v = adjust_probe(e.value, ply);
                    match e.bound {
                        Bound::Exact => return v,
                        Bound::Lower => {
                            if v >= beta {
                                return v;
                            }
                            if v > alpha {
                                alpha = v;
                            }
                        }
                        Bound::Upper => {
                            if v <= alpha {
                                return v;
                            }
                        }
                    }
                }
            }
        }
    }

    // Null-move pruning (never at PV nodes, never in check).
    if flags.use_nmp && depth >= 3 && !in_check && !is_pv && has_nmp_material(board) {
        let r = if depth >= 6 { 3 } else { 2 };
        if let Some(nb) = board.null_move() {
            let raw = negamax_p2(&nb, depth - 1 - r, -beta, -beta + 1, ply + 1, false, flags, tt_down(&mut tt), killers);
            if cap_exceeded() {
                return ABORT;
            }
            let s = -raw;
            if s >= beta {
                return s;
            }
        }
    }

    let kill = if flags.use_lmr && (ply as usize) < MAX_PLY {
        killers.get(ply as usize)
    } else {
        [None, None]
    };
    let sms = order_moves_p2(board, &legal, tt_move, kill);
    let mut best = -INF;
    let mut best_mv = sms[0].m;
    for (i, sm) in sms.iter().enumerate() {
        let mut nb = board.clone();
        nb.play_unchecked(sm.m);
        let gives_check = !nb.checkers().is_empty();
        let s = if i == 0 || !flags.use_pvs {
            let raw = negamax_p2(&nb, depth - 1, -beta, -alpha, ply + 1, is_pv && i == 0, flags, tt_down(&mut tt), killers);
            if cap_exceeded() {
                return ABORT;
            }
            -raw
        } else {
            // PVS null window, possibly LMR-reduced. The first (PV) move
            // structurally never reduces, satisfying the "not PV" exclusion;
            // killers / the TT move / checking / noisy moves never reduce.
            let quiet = !sm.noisy && !gives_check;
            let can_lmr = flags.use_lmr
                && depth >= 3
                && i >= 3
                && quiet
                && !kill.contains(&Some(sm.m))
                && tt_move != Some(sm.m);
            let r = if can_lmr {
                (if depth >= 6 { 2 } else { 1 }) + flags.lmr_extra as u32
            } else {
                0
            };
            let mut s = {
                let raw = negamax_p2(
                    &nb,
                    depth - 1 - r,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    flags,
                    tt_down(&mut tt),
                    killers,
                );
                if cap_exceeded() {
                    return ABORT;
                }
                -raw
            };
            if s > alpha && r > 0 {
                let raw = negamax_p2(&nb, depth - 1, -alpha - 1, -alpha, ply + 1, false, flags, tt_down(&mut tt), killers);
                if cap_exceeded() {
                    return ABORT;
                }
                s = -raw;
            }
            if s > alpha && s < beta {
                let raw = negamax_p2(&nb, depth - 1, -beta, -alpha, ply + 1, true, flags, tt_down(&mut tt), killers);
                if cap_exceeded() {
                    return ABORT;
                }
                s = -raw;
            }
            s
        };
        if s > best {
            best = s;
            best_mv = sm.m;
            if s > alpha {
                alpha = s;
                if alpha >= beta {
                    if flags.use_lmr && !sm.noisy && !gives_check && (ply as usize) < MAX_PLY {
                        killers.add(ply as usize, sm.m);
                    }
                    break;
                }
            }
        }
    }

    if cap_exceeded() {
        // Partial search (cap hit somewhere in the subtree): the score is a
        // mix of completed and aborted lines — never store it in the TT and
        // never let the caller mistake it for an exact/bound value.
        return ABORT;
    }
    if flags.use_tt {
        if let Some(t) = tt.as_mut() {
            let bound = if best <= alpha_orig {
                Bound::Upper
            } else if best >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            t.store(board.hash(), depth, bound, adjust_store(best, ply), Some(best_mv));
        }
    }
    best
}

/// P2 root: fixed-depth best move + score under `flags`. `tt: None` disables
/// the table (P1-parity baseline). Node counter is reset on entry; read it
/// with [`node_count`]. Returns `None` if no legal moves.
pub fn search_p2(
    board: &Board,
    depth: u32,
    flags: SearchFlags,
    tt: Option<&mut TranspositionTable>,
) -> Option<(Move, i32)> {
    search_p2_capped(board, depth, flags, tt, u64::MAX).0
}

fn set_node_cap(max_nodes: u64) {
    NODE_CAP.store(max_nodes, Ordering::Relaxed);
}

/// Capped P2 root: identical to [`search_p2`], but the search aborts past
/// `max_nodes` nodes and returns the best fully-completed root move so far
/// with `capped=true` (`u64::MAX` disables the cap). If the very first root
/// move aborts, the fallback is the first ordered move with score 0.
/// Resets the node counter on entry and restores the unlimited cap on return.
pub fn search_p2_capped(
    board: &Board,
    depth: u32,
    flags: SearchFlags,
    tt: Option<&mut TranspositionTable>,
    max_nodes: u64,
) -> (Option<(Move, i32)>, bool) {
    reset_nodes();
    set_node_cap(max_nodes);
    let out = search_p2_root(board, depth, flags, tt);
    set_node_cap(u64::MAX);
    out
}

fn search_p2_root(
    board: &Board,
    depth: u32,
    flags: SearchFlags,
    tt: Option<&mut TranspositionTable>,
) -> (Option<(Move, i32)>, bool) {
    let legal = legal_moves(board);
    if terminal_value(board, legal.is_empty()).is_some() {
        return (None, false);
    }
    let mut killers = Killers::new();
    let mut tt = tt;
    let root_tt_move = if flags.use_tt {
        tt.as_ref()
            .and_then(|t| t.probe(board.hash()))
            .and_then(|e| e.best)
    } else {
        None
    };
    let kill0 = [None, None]; // no killers exist before the first move is searched
    let sms = order_moves_p2(board, &legal, root_tt_move, kill0);
    let mut best: Option<(Move, i32)> = None;
    let mut alpha = -INF;
    for (i, sm) in sms.iter().enumerate() {
        let mut nb = board.clone();
        nb.play_unchecked(sm.m);
        let s = if depth == 0 {
            // Greedy one-ply static choice, mirroring the legacy root exactly.
            NODES.fetch_add(1, Ordering::Relaxed);
            match terminal_value(&nb, legal_moves(&nb).is_empty()) {
                Some(t) => -t,
                None => {
                    let raw = qsearch(&nb, -INF, -alpha, 0);
                    if cap_exceeded() {
                        return (Some(best.unwrap_or((sms[0].m, 0))), true);
                    }
                    -raw
                }
            }
        } else if i == 0 || !flags.use_pvs {
            let raw = negamax_p2(&nb, depth - 1, -INF, -alpha, 1, true, flags, tt_down(&mut tt), &mut killers);
            if cap_exceeded() {
                return (Some(best.unwrap_or((sms[0].m, 0))), true);
            }
            -raw
        } else {
            let raw = negamax_p2(&nb, depth - 1, -alpha - 1, -alpha, 1, false, flags, tt_down(&mut tt), &mut killers);
            if cap_exceeded() {
                return (Some(best.unwrap_or((sms[0].m, 0))), true);
            }
            let mut s = -raw;
            if s > alpha {
                let raw2 = negamax_p2(&nb, depth - 1, -INF, -alpha, 1, true, flags, tt_down(&mut tt), &mut killers);
                if cap_exceeded() {
                    return (Some(best.unwrap_or((sms[0].m, 0))), true);
                }
                s = -raw2;
            }
            s
        };
        match best {
            Some((_, bs)) if s <= bs => {}
            _ => {
                best = Some((sm.m, s));
            }
        }
        if s > alpha {
            alpha = s;
        }
    }
    let (best_mv, best_s) = best.expect("non-terminal position has a legal move");
    // Root store only when the full-window root is exact (no NMP/LMR); the
    // value helps only on exact position repeats sharing this table.
    if flags.use_tt && !flags.use_nmp && !flags.use_lmr {
        if let Some(t) = tt.as_mut() {
            t.store(board.hash(), depth, Bound::Exact, adjust_store(best_s, 0), Some(best_mv));
        }
    }
    (Some((best_mv, best_s)), cap_exceeded())
}

#[cfg(test)]
mod p2_tests {
    use super::*;
    use std::str::FromStr;

    const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    const KIWIPETE_FEN: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const SICILIAN_FEN: &str = "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2";
    const ITALIAN_FEN: &str = "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
    const KP_ENDGAME_FEN: &str = "8/5pk1/8/8/8/5PK1/8/8 w - - 0 1";
    const KR_ENDGAME_FEN: &str = "4k3/4p3/8/8/8/8/4R3/4K3 w - - 0 1";

    fn pvs_only() -> SearchFlags {
        SearchFlags {
            use_tt: false,
            use_pvs: true,
            use_nmp: false,
            use_lmr: false,
            lmr_extra: 0,
        }
    }

    #[test]
    fn flags_constructors() {
        assert_eq!(
            SearchFlags::p2_full(),
            SearchFlags {
                use_tt: true,
                use_pvs: true,
                use_nmp: true,
                use_lmr: true,
                lmr_extra: 0,
            }
        );
        assert_eq!(
            SearchFlags::p1_parity(),
            SearchFlags {
                use_tt: false,
                use_pvs: false,
                use_nmp: false,
                use_lmr: false,
                lmr_extra: 0,
            }
        );
        assert_eq!(SearchFlags::p2_full_lmr_plus1().lmr_extra, 1);
        assert!(!SearchFlags::p2_nmp_off().use_nmp);
    }

    #[test]
    fn p1_parity_matches_legacy() {
        let _serial = super::test_serial();
        // All flags off + no TT == legacy fixed-depth root: move, score, AND
        // node counts (same order, same windows). Pins the sparring baseline.
        // Per-FEN depth caps keep debug time sane (kiwipete d3 is covered by
        // the TT/pruning tests below at the same cost class).
        const DEPTHS: [(&str, u32); 6] = [
            (STARTPOS_FEN, 3),
            (KIWIPETE_FEN, 2),
            (SICILIAN_FEN, 2),
            (ITALIAN_FEN, 2),
            (KP_ENDGAME_FEN, 4),
            (KR_ENDGAME_FEN, 4),
        ];
        for (fen, max) in DEPTHS {
            let b = Board::from_str(fen).unwrap();
            for depth in 1..=max {
                let legacy = search_legacy_with_score(&b, depth).unwrap();
                let legacy_nodes = node_count();
                let got = search_p2(&b, depth, SearchFlags::p1_parity(), None).unwrap();
                let got_nodes = node_count();
                assert_eq!(got.0, legacy.0, "move {fen} d{depth}");
                assert_eq!(got.1, legacy.1, "score {fen} d{depth}");
                assert_eq!(got_nodes, legacy_nodes, "nodes {fen} d{depth}");
            }
        }
    }

    #[test]
    fn pvs_matches_plain_ab() {
        let _serial = super::test_serial();
        // PVS (only) move+score == plain alpha-beta on 6 FENs x depths
        // (per-FEN caps keep debug time sane; kiwipete d3 is covered by
        // the TT/pruning tests at the same cost class).
        const DEPTHS: [(&str, u32); 6] = [
            (STARTPOS_FEN, 2),
            (KIWIPETE_FEN, 2),
            (SICILIAN_FEN, 3),
            (ITALIAN_FEN, 3),
            (KP_ENDGAME_FEN, 4),
            (KR_ENDGAME_FEN, 4),
        ];
        for (fen, max) in DEPTHS {
            let b = Board::from_str(fen).unwrap();
            for depth in 1..=max {
                let plain = search_legacy_with_score(&b, depth).unwrap();
                let got = search_p2(&b, depth, pvs_only(), None).unwrap();
                assert_eq!(got.0, plain.0, "PVS move {fen} d{depth}");
                assert_eq!(got.1, plain.1, "PVS score {fen} d{depth}");
            }
        }
    }

    #[test]
    fn node_cap_aborts_with_best_so_far() {
        let _serial = super::test_serial();
        // Tiny cap on an expensive position: must abort (capped=true) yet
        // still return a legal best-so-far move. Kiwipete d3 visits well
        // over 10k nodes.
        let b = Board::from_str(KIWIPETE_FEN).unwrap();
        let mut tt = TranspositionTable::with_default_size();
        let (r, capped) = search_p2_capped(&b, 3, SearchFlags::p2_full(), Some(&mut tt), 10_000);
        assert!(capped, "10k cap must fire on kiwipete d3");
        assert!(legal_moves(&b).contains(&r.unwrap().0));
        // Same via the no-TT parity path.
        let (r, capped) = search_p2_capped(&b, 3, SearchFlags::p1_parity(), None, 10_000);
        assert!(capped, "10k cap must fire on parity path too");
        assert!(legal_moves(&b).contains(&r.unwrap().0));
    }

    #[test]
    fn unlimited_cap_matches_search_p2() {
        let _serial = super::test_serial();
        // u64::MAX cap == plain search_p2 (move, score, and node count).
        for (fen, depth) in [(STARTPOS_FEN, 3), (KIWIPETE_FEN, 2)] {
            let b = Board::from_str(fen).unwrap();
            let plain = search_p2(&b, depth, SearchFlags::p2_full(), None).unwrap();
            let plain_nodes = node_count();
            let (got, capped) =
                search_p2_capped(&b, depth, SearchFlags::p2_full(), None, u64::MAX);
            assert!(!capped, "unlimited cap must never fire ({fen} d{depth})");
            let got = got.unwrap();
            assert_eq!(got.0, plain.0, "move {fen} d{depth}");
            assert_eq!(got.1, plain.1, "score {fen} d{depth}");
            assert_eq!(node_count(), plain_nodes, "nodes {fen} d{depth}");
        }
    }

    #[test]
    fn tt_hit_returns_same_value() {        let _serial = super::test_serial();
        // Warmed-table re-search returns the same move+score as the cold run.
        let b = Board::from_str(SICILIAN_FEN).unwrap();
        let mut tt = TranspositionTable::with_default_size();
        let cold = search_p2(&b, 3, SearchFlags::p2_full(), Some(&mut tt)).unwrap();
        let _cold_nodes = node_count();
        let warm = search_p2(&b, 3, SearchFlags::p2_full(), Some(&mut tt)).unwrap();
        assert_eq!(warm.0, cold.0, "TT-hit move must match");
        assert_eq!(warm.1, cold.1, "TT-hit score must match");
    }

    #[test]
    fn tt_move_first_reduces_nodes() {
        let _serial = super::test_serial();
        // Same FEN/depth: warmed-TT re-search visits strictly fewer nodes
        // than the no-TT baseline (TT-move-first ordering + cutoffs).
        // Startpos d4 keeps debug time in seconds.
        let b = Board::from_str(STARTPOS_FEN).unwrap();
        let (plain_mv, plain_s) = search_legacy_with_score(&b, 4).unwrap();
        let plain_nodes = node_count();
        let mut tt = TranspositionTable::with_default_size();
        let _ = search_p2(&b, 4, SearchFlags::p2_full(), Some(&mut tt)).unwrap();
        let (warm_mv, warm_s) = search_p2(&b, 4, SearchFlags::p2_full(), Some(&mut tt)).unwrap();
        let warm_nodes = node_count();
        assert_eq!(warm_s, plain_s, "warmed TT score must match exact");
        assert_eq!(warm_mv, plain_mv, "warmed TT move must match exact");
        assert!(
            warm_nodes < plain_nodes,
            "warmed TT {warm_nodes} must beat no-TT {plain_nodes}"
        );
    }

    #[test]
    fn nmp_lmr_sane_and_saves_nodes() {
        let _serial = super::test_serial();
        // Full P2 terminates with a legal move near the exact score while
        // visiting fewer nodes than plain AB. Startpos d4: the first depth
        // where NMP/LMR engage below the root (children at depth 3), and
        // cheap enough for debug.
        let b = Board::from_str(STARTPOS_FEN).unwrap();
        let plain = search_legacy_with_score(&b, 4).unwrap();
        let plain_nodes = node_count();
        let mut tt = TranspositionTable::with_default_size();
        let got = search_p2(&b, 4, SearchFlags::p2_full(), Some(&mut tt)).unwrap();
        let got_nodes = node_count();
        assert!(legal_moves(&b).contains(&got.0));
        assert!(
            (got.1 - plain.1).abs() <= 300,
            "pruning error {} vs exact {}",
            got.1,
            plain.1
        );
        assert!(
            got_nodes < plain_nodes,
            "P2-full {got_nodes} must visit fewer nodes than AB {plain_nodes}"
        );
        // Mate-in-1 still found with all pruning on (no-cutoff correctness).
        let m = Board::from_str("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2").unwrap();
        let mut tt2 = TranspositionTable::new(1);
        let (bmv, bscore) = search_p2(&m, 2, SearchFlags::p2_full(), Some(&mut tt2)).unwrap();
        assert_eq!((bmv.from, bmv.to), (cozy_chess::Square::D8, cozy_chess::Square::H4));
        assert!(bscore > MATE_BOUND);
    }
}
