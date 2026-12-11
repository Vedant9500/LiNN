//! Research probe: how deep does plain PVS alpha-beta + quiescence get in
//! wall time when the leaf eval costs ~nothing (material/PST), through the
//! current cozy clone+generate_moves path? Lower bound for a Mode D design.
//! Usage: probe_ab [seconds_per_position]

use cozy_chess::{Board, Color, Piece};
use linn::fast_search::{is_capture, legal_moves, play, see_approx_cp, terminal_wp_stm};
use std::collections::HashMap;

const VAL: [i32; 6] = [100, 300, 320, 500, 900, 20000];
const MATE: i32 = 100_000;

fn pst(piece: Piece, stm_rel_sq: usize) -> i32 {
    // stm_rel_sq: canonical square (rank-flipped for black). Crude tables.
    let f = (stm_rel_sq % 8) as i32;
    let r = (stm_rel_sq / 8) as i32;
    match piece {
        Piece::Pawn => 10 * r + (if f == 3 || f == 4 { 5 } else { 0 }),
        Piece::Knight => { let d = (f - 3).abs().max((r - 3).abs()); [40, 25, 10, 0][d.min(3) as usize] },
        Piece::King => -10 * r,
        _ => 0,
    }
}

fn evaluate(board: &Board) -> i32 {
    let stm = board.side_to_move();
    let mut s = 0i32;
    for &pc in &[Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King] {
        let vi = VAL[match pc { Piece::Pawn => 0, Piece::Knight => 1, Piece::Bishop => 2, Piece::Rook => 3, Piece::Queen => 4, _ => 5 }];
        for sq in board.colored_pieces(stm, pc) {
            let rel = (sq as u8 as usize) ^ if stm == Color::Black { 56 } else { 0 };
            s += vi + pst(pc, rel);
        }
        for _sq in board.colored_pieces(!stm, pc) {
            s -= vi;
        }
    }
    s
}

#[derive(Clone, Copy, PartialEq)]
enum Bound { Exact, Lower, Upper }
struct TtE { depth: i32, bound: Bound, score: i32, mv: Option<cozy_chess::Move> }

struct Ab {
    tt: HashMap<u64, TtE>,
    nodes: u64,
    qnodes: u64,
    hist: [[[i32; 64]; 64]; 2],
    killers: Vec<[Option<cozy_chess::Move>; 2]>,
    deadline: std::time::Instant,
    stop: bool,
}

impl Ab {
    fn order(&self, board: &Board, moves: &mut Vec<cozy_chess::Move>, tt_mv: Option<cozy_chess::Move>, ply: usize) {
        let stm = board.side_to_move();
        let si = if stm == Color::White { 0 } else { 1 };
        let score = |m: &cozy_chess::Move| -> i32 {
            if Some(*m) == tt_mv { return 10_000_000; }
            if let Some(k) = self.killers.get(ply).and_then(|k| k.iter().find(|x| **x == Some(*m))) { let _ = k; return 5_000_000; }
            let cap_v = board.piece_on(m.to).map(|p| VAL[match p { Piece::Pawn => 0, Piece::Knight => 1, Piece::Bishop => 2, Piece::Rook => 3, Piece::Queen => 4, _ => 5 }]).unwrap_or(0);
            if cap_v > 0 || is_capture(board, *m) {
                let mv_val = board.piece_on(m.from).map(|p| VAL[match p { Piece::Pawn => 0, Piece::Knight => 1, Piece::Bishop => 2, Piece::Rook => 3, Piece::Queen => 4, _ => 5 }]).unwrap_or(100);
                return 1_000_000 + 10 * cap_v - mv_val / 10 + if see_approx_cp(board, *m) >= 0 { 500_000 } else { 0 };
            }
            self.hist[si][m.from as usize][m.to as usize]
        };
        moves.sort_by_key(|m| std::cmp::Reverse(score(m)));
    }

    fn qsearch(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.qnodes += 1;
        if self.qnodes & 4095 == 0 && std::time::Instant::now() >= self.deadline { self.stop = true; }
        if self.stop { return alpha; }
        let in_check = board.checkers().0 != 0;
        let stand = if in_check { -MATE } else { evaluate(board) };
        let mut best = stand;
        if !in_check && stand >= beta { return stand; }
        if !in_check && stand > alpha { alpha = stand; }
        let mut moves = legal_moves(board);
        if moves.is_empty() { return if in_check { -MATE + ply as i32 } else { stand }; }
        moves.retain(|&m| {
            if in_check { true }
            else if m.promotion.is_some() { true }
            else if is_capture(board, m) { see_approx_cp(board, m) >= 0 }
            else { false }
        });
        self.order(board, &mut moves, None, ply);
        for m in moves {
            let child = play(board, m);
            let sc = -self.qsearch(&child, -beta, -alpha, ply + 1);
            if self.stop { return alpha; }
            if sc > best { best = sc; }
            if sc > alpha { alpha = sc; }
            if alpha >= beta { break; }
        }
        best
    }

    fn search(&mut self, board: &Board, mut depth: i32, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.nodes & 4095 == 0 && std::time::Instant::now() >= self.deadline { self.stop = true; }
        if self.stop { return alpha; }
        if ply > 0 {
            if let Some(w) = terminal_wp_stm(board, &legal_moves(board)) {
                return match w { 0.0 => -MATE + ply as i32, 0.5 => 0, _ => MATE - ply as i32 };
            }
        }
        let in_check = board.checkers().0 != 0;
        if depth <= 0 { return self.qsearch(board, alpha, beta, ply); }
        if in_check { depth += 1; }

        let key = board.hash();
        let (tt_mv, tt_hit) = match self.tt.get(&key) {
            Some(e) => (e.mv, if e.depth >= depth {
                match e.bound {
                    Bound::Exact => Some(e.score),
                    Bound::Lower if e.score >= beta => Some(e.score),
                    Bound::Upper if e.score <= alpha => Some(e.score),
                    _ => None,
                }
            } else { None }),
            None => (None, None),
        };
        if let Some(s) = tt_hit { return s; }

        let mut moves = legal_moves(board);
        if moves.is_empty() { return if in_check { -MATE + ply as i32 } else { 0 }; }
        self.order(board, &mut moves, tt_mv, ply);
        while self.killers.len() <= ply { self.killers.push([None, None]); }

        let mut best = -MATE - 1;
        let mut best_mv = None;
        let (old_alpha, mut move_no) = (alpha, 0usize);
        for m in moves {
            move_no += 1;
            let child = play(board, m);
            let score = if move_no == 1 {
                -self.search(&child, depth - 1, -beta, -alpha, ply + 1)
            } else {
                // PVS null window + simple LMR for quiets after the 3rd move
                let r = if depth >= 3 && move_no > 3 && !in_check && !is_capture(board, m) && m.promotion.is_none() { 1 } else { 0 };
                let s = -self.search(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1);
                if s > alpha && s < beta {
                    -self.search(&child, depth - 1, -beta, -alpha, ply + 1)
                } else { s }
            };
            if self.stop { return alpha; }
            if score > best {
                best = score; best_mv = Some(m);
                if score > alpha { alpha = score; }
            }
            if alpha >= beta {
                if !is_capture(board, m) {
                    let si = if board.side_to_move() == Color::White { 0 } else { 1 };
                    let bonus = (depth * depth).min(400);
                    let h = &mut self.hist[si][m.from as usize][m.to as usize];
                    *h += bonus - *h * bonus.abs() / 1024;
                    let k = &mut self.killers[ply];
                    if k[0] != Some(m) { k[1] = k[0]; k[0] = Some(m); }
                }
                break;
            }
        }
        let bound = if best <= old_alpha { Bound::Upper } else if best >= beta { Bound::Lower } else { Bound::Exact };
        self.tt.insert(key, TtE { depth, bound, score: best, mv: best_mv });
        best
    }
}

fn main() {
    let secs: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
    ];
    for fen in fens {
        let board: Board = fen.parse().unwrap();
        let mut ab = Ab { tt: HashMap::new(), nodes: 0, qnodes: 0, hist: [[[0; 64]; 64]; 2], killers: Vec::new(), deadline: std::time::Instant::now(), stop: false };
        ab.deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(secs);
        let mut done_depth = 0;
        let mut last_score = 0;
        for depth in 1..64 {
            ab.stop = false;
            let t0 = std::time::Instant::now();
            let score = ab.search(&board, depth, -MATE, MATE, 0);
            let dt = t0.elapsed().as_secs_f64();
            if ab.stop { break; }
            done_depth = depth; last_score = score;
            if dt > secs { break; }
        }
        let total = ab.nodes + ab.qnodes;
        println!("{:.40} depth={} nodes={} qnodes={} nps={:.0} score={}cp tt={}",
            fen, done_depth, ab.nodes, ab.qnodes, total as f64 / secs, last_score, ab.tt.len());
    }
    // raw movegen throughput
    let b: Board = fens[1].parse().unwrap();
    let t0 = std::time::Instant::now();
    let mut n = 0u64;
    while t0.elapsed().as_secs_f64() < 1.0 {
        let l = legal_moves(&b);
        n += l.len() as u64;
        std::hint::black_box(&l);
    }
    println!("movegen: {:.0} positions/s ({} moves in 1s)", n as f64 / 35.0, n);
}
