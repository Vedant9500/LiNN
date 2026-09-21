//! P3b search-neutral check (part 2): TUNED-params vs DEFAULT-params gate.
//!
//! Same harness shape as `sparring.rs` (fixed depth both sides, deterministic,
//! strict color alternation, 2M/move node-cap rails with FORFEIT flags,
//! 300-ply cap adjudicated by DEFAULT eval |white| > 200cp, draw rules as in
//! sparring) except both engines run `p1_parity` flags with NO TT — the ONLY
//! difference is the eval vector (tuned via `with_eval_params` vs DEFAULT).
//! Isolates the eval change: any score drift is the tuned vector's doing.
//!
//! PASS iff TUNED score >= 50% (search-neutral: no tactical regression).
//! Exit code 1 on FAIL.
//!
//! Usage: gate_tuned <tuned_params.txt> [--games 200 --depth 3 --seed 24680]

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

fn search_capped(board: &Board, depth: u32, tuned: Option<&EvalParams>) -> (Option<(Move, i32)>, bool) {
    match tuned {
        Some(p) => with_eval_params(p, || {
            search_p2_capped(board, depth, SearchFlags::p1_parity(), None, MAX_NODES_PER_MOVE)
        }),
        None => search_p2_capped(board, depth, SearchFlags::p1_parity(), None, MAX_NODES_PER_MOVE),
    }
}

struct GameOutcome {
    tuned_score: f64,
    plies: u32,
    def_nodes: u64,
    def_moves: u64,
    tuned_nodes: u64,
    tuned_moves: u64,
    forfeits_tuned: u32,
    forfeits_def: u32,
    elapsed_s: f64,
}

fn play_game(opening: &Board, tuned_white: bool, depth: u32, tuned: &EvalParams) -> GameOutcome {
    let mut board = opening.clone();
    let mut reps: HashMap<u64, u32> = HashMap::new();
    reps.insert(board.hash(), 1);
    let (mut def_nodes, mut def_moves, mut tuned_nodes, mut tuned_moves) = (0u64, 0u64, 0u64, 0u64);
    let (mut forfeits_tuned, mut forfeits_def) = (0u32, 0u32);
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
            // Adjudicate with DEFAULT eval (neutral arbiter).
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
        let tuned_turn = (board.side_to_move() == Color::White) == tuned_white;
        let (mv, capped) = if tuned_turn {
            search_capped(&board, depth, Some(tuned))
        } else {
            search_capped(&board, depth, None)
        };
        let mv = mv.expect("non-terminal position must have a move").0;
        let nodes = node_count();
        if capped {
            if tuned_turn {
                forfeits_tuned += 1;
            } else {
                forfeits_def += 1;
            }
            println!(
                "FORFEIT {} ply={plies} nodes={nodes} move={}{} fen={board}",
                if tuned_turn { "TUNED" } else { "DEF" },
                mv.from,
                mv.to,
            );
            std::io::stdout().flush().ok();
        }
        if tuned_turn {
            tuned_nodes += nodes;
            tuned_moves += 1;
        } else {
            def_nodes += nodes;
            def_moves += 1;
        }
        board.play_unchecked(mv);
        plies += 1;
        let c = reps.entry(board.hash()).or_insert(0);
        *c += 1;
        if *c >= 3 {
            break 0.0;
        }
    };
    let tuned_score = if white_result == 0.0 {
        0.5
    } else if (white_result > 0.0) == tuned_white {
        1.0
    } else {
        0.0
    };
    GameOutcome {
        tuned_score,
        plies,
        def_nodes,
        def_moves,
        tuned_nodes,
        tuned_moves,
        forfeits_tuned,
        forfeits_def,
        elapsed_s: game_t0.elapsed().as_secs_f64(),
    }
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
    let params: Vec<i32> = fs::read_to_string(&args[1])
        .expect("read tuned_params.txt")
        .split_whitespace()
        .map(|x| x.parse().expect("int param"))
        .collect();
    assert_eq!(params.len(), EvalParams::LEN, "want LEN tuned params");
    let mut v = [0i32; EvalParams::LEN];
    v.copy_from_slice(&params);
    let tuned = EvalParams::from_vec(&v);
    let games: usize = arg_val(&args, "games", "200").parse().expect("--games N");
    let depth: u32 = arg_val(&args, "depth", "3").parse().expect("--depth D");
    let seed: u64 = arg_val(&args, "seed", "24680").parse().expect("--seed S");
    assert!(games > 0, "--games must be positive");

    let mut openings: Vec<(String, Board)> = HAND_OPENINGS
        .iter()
        .map(|(n, f)| (n.to_string(), Board::from_str(f).unwrap()))
        .collect();
    let need = games.div_ceil(2).saturating_sub(openings.len());
    openings.extend(gen_openings(seed, need, 6));

    println!("gate_tuned: TUNED(d{depth}) vs DEFAULT(d{depth}), {games} games, {} openings, seed {seed}", openings.len());
    let t0 = Instant::now();
    let (mut w, mut d, mut l) = (0u32, 0u32, 0u32);
    let mut scores: Vec<f64> = Vec::with_capacity(games);
    let (mut def_nodes, mut def_moves, mut tuned_nodes, mut tuned_moves) = (0u64, 0u64, 0u64, 0u64);
    let (mut ft, mut fd) = (0u32, 0u32);
    for i in 0..games {
        let (ref name, ref opening) = openings[(i / 2) % openings.len()];
        let tuned_white = i % 2 == 0;
        let g = play_game(opening, tuned_white, depth, &tuned);
        match g.tuned_score {
            1.0 => w += 1,
            0.5 => d += 1,
            _ => l += 1,
        }
        scores.push(g.tuned_score);
        def_nodes += g.def_nodes;
        def_moves += g.def_moves;
        tuned_nodes += g.tuned_nodes;
        tuned_moves += g.tuned_moves;
        ft += g.forfeits_tuned;
        fd += g.forfeits_def;
        println!(
            "game {:>3}: {name:<9} TUNED({}) {:<4} {} plies (nodes DEF {} / TUNED {}) {:.1}s{}",
            i + 1,
            if tuned_white { "w" } else { "b" },
            if g.tuned_score == 1.0 {
                "1-0"
            } else if g.tuned_score == 0.0 {
                "0-1"
            } else {
                "1/2"
            },
            g.plies,
            g.def_nodes,
            g.tuned_nodes,
            g.elapsed_s,
            if g.forfeits_tuned + g.forfeits_def > 0 {
                format!(" FORFEITx{}(T{}+D{})", g.forfeits_tuned + g.forfeits_def, g.forfeits_tuned, g.forfeits_def)
            } else {
                String::new()
            },
        );
        std::io::stdout().flush().ok();
    }
    let n = games as f64;
    let score = w as f64 + d as f64 * 0.5;
    let mean = score / n;
    let var = scores.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>() / (n - 1.0).max(1.0);
    let se = (var / n).sqrt();
    let (elo_str, elo_err_str) = if mean <= 0.0 || mean >= 1.0 {
        ("n/a".to_string(), String::new())
    } else {
        let diff = -400.0 * ((1.0 / mean - 1.0).log10());
        let err = 400.0 / std::f64::consts::LN_10 * se / (mean * (1.0 - mean));
        (format!("{diff:+.0}"), format!("+/-{err:.0}"))
    };
    println!("---");
    println!("games {games}: TUNED +{w} ={d} -{l}  score {score}/{games} ({:.1}%)", mean * 100.0);
    println!("error bars: se {se:.4}  95% CI +/-{:.1}%  Elo {elo_str} {elo_err_str}", 1.96 * se * 100.0);
    println!(
        "nodes/move: DEF {} (d{depth}) vs TUNED {} (d{depth})",
        def_nodes / def_moves.max(1),
        tuned_nodes / tuned_moves.max(1),
    );
    println!("forfeits (2M node-cap aborts): TUNED {ft} / DEF {fd}");
    println!("wall {:.1}s", t0.elapsed().as_secs_f64());
    if mean >= 0.5 {
        println!("GATE: PASS (TUNED {score} >= {games}/2)");
    } else {
        println!("GATE: FAIL (TUNED {score} < {games}/2)");
        std::process::exit(1);
    }
}
