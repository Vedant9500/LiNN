//! Equal-nodes sparring gate (P2b): P2-full vs P1-parity at fixed depth.
//!
//! Same-engine asymmetric-depth mode: `--both-full` fields P2 flags on BOTH
//! sides (each side its own TT, cleared per game) at `--p1-depth` vs
//! `--p2-depth`. Default (flag absent) is byte-for-byte the old gate.
//!
//! Method (all fixed-depth, i.e. time can never truncate either side):
//! - P2-full = `SearchFlags::p2_full()` + shared 16 MB TT (cleared per game).
//! - P1-parity = `SearchFlags::p1_parity()` + no TT (== legacy P1 search
//!   move-for-move, pinned by `p1_parity_matches_legacy`).
//! - Openings: 5 hand-picked FENs (startpos, Sicilian, Ruy Lopez, French,
//!   Kiwipete) + seeded on-the-fly book (default 20 random 6-ply lines from
//!   startpos, fixed LCG seed => reproducible, uniqueness-checked). Each
//!   opening is played twice, once per color; games strictly alternate which
//!   engine is White, so both sides play White equally often.
//! - Depths default to P1=3 / P2=4 (the equal-nodes calibration: P2's
//!   pruning lets it search one ply deeper at roughly P1's node budget; the
//!   run prints both sides' average nodes/move so the claim is checkable).
//! - Draw rules: stalemate, fifty-move clock, insufficient material
//!   (K vs K, K+minor vs K), threefold repetition (Zobrist `hash()` counts),
//!   300-ply cap adjudicated by eval (|white-relative eval| > 200cp wins,
//!   else draw).
//!
//! Prints per-game lines plus a summary: W/L/D (P2 perspective), score with
//! standard error and 95% CI, Elo difference with error bars, average
//! nodes/move per side, TT hit stats, and a GATE PASS/FAIL line (PASS iff
//! P2 score >= 50%; exit code 1 on FAIL). Safety rails: per-move 2M node cap
//! (abort + best-so-far, FORFEIT-flagged), per-game elapsed in each game line,
//! 300-ply cap (see MAX_PLIES).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::str::FromStr;
use std::time::Instant;

use cozy_chess::{Board, Color, GameStatus, Move, Piece};

use ab_proto::eval::evaluate;
use ab_proto::search::{SearchFlags, node_count, search_p2_capped};
use ab_proto::tt::TranspositionTable;

const HAND_OPENINGS: [(&str, &str); 5] = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("sicilian", "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"),
    ("ruy", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("french", "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6 0 3"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
];

const MAX_PLIES: u32 = 300;
const ADJUD_CP: i32 = 200;
// P2c safety rail: per-move node cap. A search passing this aborts and plays
// its best fully-completed root move (FORFEIT-flagged), so one pathological
// position can never stall the gate again.
const MAX_NODES_PER_MOVE: u64 = 2_000_000;

fn legal_moves(board: &Board) -> Vec<Move> {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    legal
}

/// K vs K and K+minor vs K (mirrors the engine's draw logic).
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

/// Seeded random book lines from startpos: `count` unique, non-terminal
/// positions after `plies` pseudo-random legal plies.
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

/// Color alternation: even series indices => P2 is White. Over any even
/// games count each side is White exactly half the games.
fn p2_is_white(series_i: usize) -> bool {
    series_i % 2 == 0
}

struct GameOutcome {
    p2_score: f64,
    plies: u32,
    p1_nodes: u64,
    p1_moves: u64,
    p2_nodes: u64,
    p2_moves: u64,
    forfeits: u32,
    elapsed_s: f64,
}

fn play_game(
    opening: &Board,
    p2_white: bool,
    p1_depth: u32,
    p2_depth: u32,
    p2_flags: SearchFlags,
    both_full: bool,
    tt_p1: &mut TranspositionTable,
    tt_p2: &mut TranspositionTable,
) -> GameOutcome {
    tt_p1.clear();
    tt_p2.clear();
    let mut board = opening.clone();
    let mut reps: HashMap<u64, u32> = HashMap::new();
    reps.insert(board.hash(), 1);
    let (mut p1_nodes, mut p1_moves, mut p2_nodes, mut p2_moves) = (0u64, 0u64, 0u64, 0u64);
    let mut forfeits = 0u32;
    let mut plies = 0u32;
    let game_t0 = Instant::now();
    // White-relative result: +1 white wins, -1 black wins, 0 draw.
    let white_result = loop {
        let legal = legal_moves(&board);
        if legal.is_empty() {
            break match board.status() {
                GameStatus::Won => {
                    // Side to move is mated; the mover (other side) wins.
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
        let p2_turn = (board.side_to_move() == Color::White) == p2_white;
        let (mv, capped) = if p2_turn {
            let (r, capped) =
                search_p2_capped(&board, p2_depth, p2_flags, Some(tt_p2), MAX_NODES_PER_MOVE);
            (r.expect("non-terminal position must have a move").0, capped)
        } else if both_full {
            // Same-engine mode: the "P1" side runs the SAME P2 flags at its
            // own depth with its own TT half (no cross-depth contamination).
            let (r, capped) =
                search_p2_capped(&board, p1_depth, p2_flags, Some(tt_p1), MAX_NODES_PER_MOVE);
            (r.expect("non-terminal position must have a move").0, capped)
        } else {
            let (r, capped) =
                search_p2_capped(&board, p1_depth, SearchFlags::p1_parity(), None, MAX_NODES_PER_MOVE);
            (r.expect("non-terminal position must have a move").0, capped)
        };
        let nodes = node_count();
        if capped {
            // Safety rail fired: best-so-far played, flag the game line and
            // leave a per-move marker with the position for diagnosis.
            forfeits += 1;
            println!(
                "FORFEIT {} ply={plies} nodes={nodes} move={}{} fen={board}",
                if p2_turn { "P2" } else { "P1" },
                mv.from,
                mv.to,
            );
            std::io::stdout().flush().ok();
        }
        if p2_turn {
            p2_nodes += nodes;
            p2_moves += 1;
        } else {
            p1_nodes += nodes;
            p1_moves += 1;
        }
        board.play_unchecked(mv);
        plies += 1;
        let c = reps.entry(board.hash()).or_insert(0);
        *c += 1;
        if *c >= 3 {
            break 0.0;
        }
    };
    let p2_score = if white_result == 0.0 {
        0.5
    } else if (white_result > 0.0) == p2_white {
        1.0
    } else {
        0.0
    };
    GameOutcome {
        p2_score,
        plies,
        p1_nodes,
        p1_moves,
        p2_nodes,
        p2_moves,
        forfeits,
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
    let args: Vec<String> = std::env::args().collect();
    let games: usize = arg_val(&args, "games", "50").parse().expect("--games N");
    let p1_depth: u32 = arg_val(&args, "p1-depth", "3").parse().expect("--p1-depth D");
    let p2_depth: u32 = arg_val(&args, "p2-depth", "4").parse().expect("--p2-depth D");
    let seed: u64 = arg_val(&args, "seed", "12648430").parse().expect("--seed S");
    let book_plies: u32 = arg_val(&args, "book-plies", "6").parse().expect("--book-plies K");
    // Series offset: game series index is `i + start_index` (opening pick and
    // color alternation derive from it), so a 50-game series can be run in
    // contiguous chunks across invocations with one seed.
    let start_index: usize = arg_val(&args, "start-index", "0").parse().expect("--start-index N");
    // P2d parity gate: which P2 flag set to field. Must match a calibration
    // candidate name (`calibrate --help`): full | lmr-plus1 | nmp-off.
    // `no-nmp-lmr` (NMP+LMR off, PVS+TT kept) is the depth-scaling ablation.
    // In `--both-full` mode the same set is fielded on both sides.
    let p2_config = arg_val(&args, "p2-config", "full");
    let p2_flags = match p2_config.as_str() {
        "full" => SearchFlags::p2_full(),
        "lmr-plus1" => SearchFlags::p2_full_lmr_plus1(),
        "nmp-off" => SearchFlags::p2_nmp_off(),
        "no-tt" => SearchFlags::p2_no_tt(),
        "no-nmp-lmr" => SearchFlags::p2_no_nmp_lmr(),
        other => panic!("unknown --p2-config {other} (want full|lmr-plus1|nmp-off|no-tt|no-nmp-lmr)"),
    };
    let both_full = args.iter().any(|a| a == "--both-full");
    assert!(games > 0, "--games must be positive (color balance holds over a full even series)");

    let mut openings: Vec<(String, Board)> = HAND_OPENINGS
        .iter()
        .map(|(n, f)| (n.to_string(), Board::from_str(f).unwrap()))
        .collect();
    for b in openings.iter().map(|(_, b)| b) {
        assert!(!legal_moves(b).is_empty(), "hand opening must be non-terminal");
    }
    let need = games.div_ceil(2).saturating_sub(openings.len());
    openings.extend(gen_openings(seed, need, book_plies));

    println!(
        "sparring: P2-{p2_config}(d{p2_depth}) vs {}(d{p1_depth}), {games} games, {} openings, seed {seed}{}",
        if both_full { format!("P2-{p2_config} BOTH-FULL") } else { "P1-parity".to_string() },
        openings.len(),
        if both_full { " --both-full" } else { "" },
    );
    let mut tt_p1 = TranspositionTable::with_default_size();
    let mut tt_p2 = TranspositionTable::with_default_size();
    let t0 = Instant::now();
    let (mut w, mut d, mut l) = (0u32, 0u32, 0u32);
    let mut forfeits_total = 0u32;
    let mut scores: Vec<f64> = Vec::with_capacity(games);
    let (mut p1_nodes, mut p1_moves, mut p2_nodes, mut p2_moves) = (0u64, 0u64, 0u64, 0u64);
    for i in 0..games {
        let series_i = i + start_index;
        let (ref name, ref opening) = openings[(series_i / 2) % openings.len()];
        let p2_white = p2_is_white(series_i);
        let g = play_game(opening, p2_white, p1_depth, p2_depth, p2_flags, both_full, &mut tt_p1, &mut tt_p2);
        match g.p2_score {
            1.0 => w += 1,
            0.5 => d += 1,
            _ => l += 1,
        }
        scores.push(g.p2_score);
        p1_nodes += g.p1_nodes;
        p1_moves += g.p1_moves;
        p2_nodes += g.p2_nodes;
        p2_moves += g.p2_moves;
        forfeits_total += g.forfeits;
        println!(
            "game {:>3}: {name:<9} P2({}) {:<4} {} plies (nodes P1 {} / P2 {}) {:.1}s{}",
            series_i + 1,
            if p2_white { "w" } else { "b" },
            if g.p2_score == 1.0 {
                "1-0"
            } else if g.p2_score == 0.0 {
                "0-1"
            } else {
                "1/2"
            },
            g.plies,
            g.p1_nodes,
            g.p2_nodes,
            g.elapsed_s,
            if g.forfeits > 0 {
                format!(" FORFEITx{}", g.forfeits)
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
    let (hits, stores) = {
        let (h1, s1) = tt_p1.hit_rate();
        let (h2, s2) = tt_p2.hit_rate();
        (h1 + h2, s1 + s2)
    };
    println!("---");
    println!("games {games}: P2 +{w} ={d} -{l}  score {score}/{games} ({:.1}%)", mean * 100.0);
    println!("error bars: se {se:.4}  95% CI +/-{:.1}%  Elo {elo_str} {elo_err_str}", 1.96 * se * 100.0);
    println!(
        "nodes/move: P1 {} (d{p1_depth}) vs P2 {} (d{p2_depth})",
        p1_nodes / p1_moves.max(1),
        p2_nodes / p2_moves.max(1),
    );
    println!("TT: {hits} hits / {stores} stores");
    println!("forfeits (2M node-cap aborts): {forfeits_total}");
    println!("wall {:.1}s", t0.elapsed().as_secs_f64());
    if mean >= 0.5 {
        println!("GATE: PASS (P2 {score} >= {games}/2)");
    } else {
        println!("GATE: FAIL (P2 {score} < {games}/2)");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_proto::search::search_p2;

    /// Both-full mode must agree with a standalone p2_full search: same
    /// flags + same depth + own fresh TT => same move on a fixture FEN.
    #[test]
    fn both_full_agrees_with_p2_full_on_fixture() {
        let b = Board::from_str(HAND_OPENINGS[4].1).unwrap(); // kiwipete
        let flags = SearchFlags::p2_full();
        let mut tt_a = TranspositionTable::with_default_size();
        let mut tt_b = TranspositionTable::with_default_size();
        let (m1, _) = search_p2(&b, 3, flags, Some(&mut tt_a)).unwrap();
        // Emulate the both-full "P1 side": same flags, own table.
        let (m2, _) = search_p2(&b, 3, flags, Some(&mut tt_b)).unwrap();
        assert_eq!(m1, m2);
    }

    /// Colors strictly alternate and balance over any even prefix.
    #[test]
    fn colors_alternate_and_balance() {
        for i in 0..100 {
            assert_eq!(p2_is_white(i), i % 2 == 0);
        }
        let whites = (0..100).filter(|&i| p2_is_white(i)).count();
        assert_eq!(whites, 50);
    }
}
