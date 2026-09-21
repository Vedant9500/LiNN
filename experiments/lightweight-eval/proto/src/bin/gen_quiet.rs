//! P3a pilot dataset generator: quiet positions from proto self-play.
//!
//! Method (report 02 §4, pilot scale): seeded 6-ply random book lines from
//! startpos (LCG, fixed seed => reproducible) + both-sides proto at fixed
//! depth 2 (fast-TC proxy: ~10^2-10^3 nodes/move, deterministic).
//! Collect plies >= 8, stride 4: keep positions not in check with
//! |static - qsearch| < 150cp. Dedupe FENs. Output TSV to stdout:
//! `game_id \t fen \t phase \t q0` (q0 = init static eval, stm-relative).
//! Caller splits by game 85/15 and annotates with Stockfish.
//!
//! Usage: gen_quiet <seed> <want_n> <max_games>

use std::collections::HashSet;
use std::env;

use cozy_chess::{Board, Color, GameStatus, Piece};

use ab_proto::eval::{evaluate, game_phase};
use ab_proto::search::{qsearch_score, search_best_move};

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

fn legal_count(board: &Board) -> usize {
    let mut n = 0usize;
    board.generate_moves(|_| {
        n += 1;
        false
    });
    n
}

fn random_book_line(rng: &mut Lcg) -> Board {
    let mut b = Board::default();
    for _ in 0..6 {
        let n = legal_count(&b);
        if n == 0 {
            break;
        }
        let pick = rng.next(n);
        let mut i = 0usize;
        let mut chosen = None;
        b.generate_moves(|pm| {
            for m in pm {
                if i == pick {
                    chosen = Some(m);
                }
                i += 1;
            }
            false
        });
        match chosen {
            Some(m) => b.play_unchecked(m),
            None => break,
        }
    }
    b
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
        .map(|&c| {
            b.colored_pieces(c, Piece::Knight).len()
                + b.colored_pieces(c, Piece::Bishop).len()
        })
        .sum::<u32>()
        <= 1
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(90210);
    let want: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let max_games: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4000);
    let mut rng = Lcg(seed);
    let mut seen: HashSet<String> = HashSet::new();
    let mut kept = 0usize;
    let mut game_id = 0usize;
    while kept < want && game_id < max_games {
        game_id += 1;
        let mut b = random_book_line(&mut rng);
        for ply in 0..300u32 {
            if b.status() != GameStatus::Ongoing || insufficient_material(&b) {
                break;
            }
            match search_best_move(&b, 2) {
                Some(m) => b.play_unchecked(m),
                None => break,
            }
            // Drop book/early plies (book is 6 + stride alignment), stride 4.
            if ply < 8 || ply % 4 != 0 {
                continue;
            }
            if !b.checkers().is_empty() {
                continue;
            }
            let s = evaluate(&b);
            let q = qsearch_score(&b);
            if (s - q).abs() >= 150 {
                continue;
            }
            let fen = b.to_string();
            if !seen.insert(fen.clone()) {
                continue;
            }
            println!("{}\t{}\t{}\t{}", game_id, fen, game_phase(&b), s);
            kept += 1;
            if kept >= want {
                break;
            }
        }
    }
    eprintln!("gen_quiet: kept={kept} games={game_id} seed={seed}");
}
