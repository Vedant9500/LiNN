//! P4a SPSA pair match: PLUS-params vs MINUS-params (antithetic pair).
//!
//! Same harness shape as `gate_tuned.rs` (fixed depth both sides, p1_parity
//! flags, NO TT, deterministic seeded book, strict color alternation, 2M/move
//! node-cap rails with FORFEIT flags, 300-ply cap adjudicated by DEFAULT eval
//! |white| > 200cp, draw rules as in sparring) except the two sides field two
//! DIFFERENT perturbed eval vectors: PLUS = theta + c*delta, MINUS =
//! theta - c*delta (passed as whitespace-int files). The ONLY difference
//! between the sides is the eval vector, so the score split is the SPSA
//! two-sided measurement y(+)-y(-) for one antithetic delta.
//!
//! Prints per-game lines, a summary, and a machine-readable
//! `SPSA_SCORE plus=<x>/<n>` line for the Python driver. Exit code is always
//! 0 (a lopsided split is data, not failure).
//!
//! Usage: spsa_match <plus_params.txt> <minus_params.txt> [--games 20 --depth 3 --seed 24680]

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::str::FromStr;
use std::time::Instant;

use cozy_chess::{Board, Color, GameStatus, Move, Piece};

use ab_proto::eval::{EvalParams, evaluate, with_eval_params};
use ab_proto::search::{SearchFlags, node_count, search_p2_capped};

const HAND_OPENINGS: [(&str, &str); 5] = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("sicilian", "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"),
    ("ruy", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("french", "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6 0 3"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
];

const MAX_PLIES: u32 = 300;
const ADJUD_CP: i32 = 200;
const MAX_NODES_PER_MOVE: u64 = 2_000_000;

fn legal_moves(board: &Board) -> Vec<Move> {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    legal
}

fn insufficient_material(b: &Board) -> bool {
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

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, modulo: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % modulo
    }
}

fn gen_openings(seed: u64, count: usize, plies: u32) -> Vec<(String, Board)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut rng = Lcg(seed);
    let mut guard = 0u64;
    while out.len() < count && guard < 100_000 {
        guard += 1;
        let mut b = Board::default();
        let mut ok = true;
        for _ in 0..plies {
            let legal = legal_moves(&b);
            if legal.is_empty() {
                ok = false;
                break;
            }
            let m = legal[rng.next(legal.len())];
            b.play_unchecked(m);
        }
        if !ok || legal_moves(&b).is_empty() || insufficient_material(&b) {
            continue;
        }
        if seen.insert(b.hash()) {
            let n = out.len();
            out.push((format!("book-{n}"), b));
        }
    }
    assert_eq!(out.len(), count, "book generation failed to converge");
    out
}

/// Even series indices => PLUS is White (strict alternation, 50/50 over any
/// even game count).
fn plus_is_white(series_i: usize) -> bool {
    series_i % 2 == 0
}

fn search_capped(board: &Board, depth: u32, prm: &EvalParams) -> (Option<(Move, i32)>, bool) {
    with_eval_params(prm, || {
        search_p2_capped(board, depth, SearchFlags::p1_parity(), None, MAX_NODES_PER_MOVE)
    })
}

struct GameOutcome {
    plus_score: f64,
    plies: u32,
    plus_nodes: u64,
    plus_moves: u64,
    minus_nodes: u64,
    minus_moves: u64,
    forfeits: u32,
    elapsed_s: f64,
}

fn play_game(opening: &Board, plus_white: bool, depth: u32, plus: &EvalParams, minus: &EvalParams) -> GameOutcome {
    let mut board = opening.clone();
    let mut reps: HashMap<u64, u32> = HashMap::new();
    reps.insert(board.hash(), 1);
    let (mut plus_nodes, mut plus_moves, mut minus_nodes, mut minus_moves) = (0u64, 0u64, 0u64, 0u64);
    let mut forfeits = 0u32;
    let mut plies = 0u32;
    let game_t0 = Instant::now();
    let white_result = loop {
        let legal = legal_moves(&board);
        if legal.is_empty() {
            break match board.status() {
                GameStatus::Won => {
                    if board.side_to_move() == Color::White {
                        -1.0
                    } else {
                        1.0
                    }
                }
                _ => 0.0,
            };
        }
        if board.halfmove_clock() >= 100 || insufficient_material(&board) {
            break 0.0;
        }
        if plies >= MAX_PLIES {
            // Adjudicate with DEFAULT eval (neutral arbiter, same as gate).
            let e = evaluate(&board);
            let white_cp = if board.side_to_move() == Color::White { e } else { -e };
            break if white_cp > ADJUD_CP {
                1.0
            } else if white_cp < -ADJUD_CP {
                -1.0
            } else {
                0.0
            };
        }
        let plus_turn = (board.side_to_move() == Color::White) == plus_white;
        let (mv, capped) = if plus_turn {
            search_capped(&board, depth, plus)
        } else {
            search_capped(&board, depth, minus)
        };
        let mv = mv.expect("non-terminal position must have a move").0;
        let nodes = node_count();
        if capped {
            forfeits += 1;
            println!(
                "FORFEIT {} ply={plies} nodes={nodes} move={}{} fen={board}",
                if plus_turn { "PLUS" } else { "MINUS" },
                mv.from,
                mv.to,
            );
            std::io::stdout().flush().ok();
        }
        if plus_turn {
            plus_nodes += nodes;
            plus_moves += 1;
        } else {
            minus_nodes += nodes;
            minus_moves += 1;
        }
        board.play_unchecked(mv);
        plies += 1;
        let c = reps.entry(board.hash()).or_insert(0);
        *c += 1;
        if *c >= 3 {
            break 0.0;
        }
    };
    let plus_score = if white_result == 0.0 {
        0.5
    } else if (white_result > 0.0) == plus_white {
        1.0
    } else {
        0.0
    };
    GameOutcome {
        plus_score,
        plies,
        plus_nodes,
        plus_moves,
        minus_nodes,
        minus_moves,
        forfeits,
        elapsed_s: game_t0.elapsed().as_secs_f64(),
    }
}

fn read_params(path: &str) -> EvalParams {
    let params: Vec<i32> = fs::read_to_string(path)
        .unwrap_or_else(|_| panic!("read {path}"))
        .split_whitespace()
        .map(|x| x.parse().expect("int param"))
        .collect();
    assert_eq!(params.len(), EvalParams::LEN, "want LEN params in {path}");
    let mut v = [0i32; EvalParams::LEN];
    v.copy_from_slice(&params);
    EvalParams::from_vec(&v)
}

fn arg_val(args: &[String], name: &str, default: &str) -> String {
    let flag = format!("--{name}");
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() >= 3, "usage: spsa_match <plus.txt> <minus.txt> [--games 20 --depth 3 --seed S]");
    let plus = read_params(&args[1]);
    let minus = read_params(&args[2]);
    let games: usize = arg_val(&args, "games", "20").parse().expect("--games N");
    let depth: u32 = arg_val(&args, "depth", "3").parse().expect("--depth D");
    let seed: u64 = arg_val(&args, "seed", "24680").parse().expect("--seed S");
    assert!(games > 0 && games % 2 == 0, "--games must be positive and even (color balance)");

    let mut openings: Vec<(String, Board)> = HAND_OPENINGS
        .iter()
        .map(|(n, f)| (n.to_string(), Board::from_str(f).unwrap()))
        .collect();
    let need = games.div_ceil(2).saturating_sub(openings.len());
    openings.extend(gen_openings(seed, need, 6));

    println!("spsa_match: PLUS(d{depth}) vs MINUS(d{depth}), {games} games, {} openings, seed {seed}", openings.len());
    let t0 = Instant::now();
    let (mut w, mut d, mut l) = (0u32, 0u32, 0u32);
    let (mut plus_nodes, mut plus_moves, mut minus_nodes, mut minus_moves) = (0u64, 0u64, 0u64, 0u64);
    let mut forfeits_total = 0u32;
    for i in 0..games {
        let (ref name, ref opening) = openings[(i / 2) % openings.len()];
        let plus_white = plus_is_white(i);
        let g = play_game(opening, plus_white, depth, &plus, &minus);
        match g.plus_score {
            1.0 => w += 1,
            0.5 => d += 1,
            _ => l += 1,
        }
        plus_nodes += g.plus_nodes;
        plus_moves += g.plus_moves;
        minus_nodes += g.minus_nodes;
        minus_moves += g.minus_moves;
        forfeits_total += g.forfeits;
        println!(
            "game {:>3}: {name:<9} PLUS({}) {:<4} {} plies (nodes PLUS {} / MINUS {}) {:.1}s{}",
            i + 1,
            if plus_white { "w" } else { "b" },
            if g.plus_score == 1.0 {
                "1-0"
            } else if g.plus_score == 0.0 {
                "0-1"
            } else {
                "1/2"
            },
            g.plies,
            g.plus_nodes,
            g.minus_nodes,
            g.elapsed_s,
            if g.forfeits > 0 {
                format!(" FORFEITx{}", g.forfeits)
            } else {
                String::new()
            },
        );
        std::io::stdout().flush().ok();
    }
    let score = w as f64 + d as f64 * 0.5;
    println!("---");
    println!("games {games}: PLUS +{w} ={d} -{l}  score {score}/{games}");
    println!(
        "nodes/move: PLUS {} vs MINUS {} (d{depth})",
        plus_nodes / plus_moves.max(1),
        minus_nodes / minus_moves.max(1),
    );
    println!("forfeits (2M node-cap aborts): {forfeits_total}");
    println!("wall {:.1}s", t0.elapsed().as_secs_f64());
    println!("SPSA_SCORE plus={score}/{games}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Colors strictly alternate and balance over any even prefix.
    #[test]
    fn plus_colors_alternate_and_balance() {
        for i in 0..100 {
            assert_eq!(plus_is_white(i), i % 2 == 0);
        }
        let whites = (0..100).filter(|&i| plus_is_white(i)).count();
        assert_eq!(whites, 50);
    }
}
