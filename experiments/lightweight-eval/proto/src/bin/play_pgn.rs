//! Single-game PGN-export self-play: P2-full vs P2-full from a random opening.
//!
//! Method: seeded LCG book (like `sparring.rs`): `book-plies` pseudo-random
//! legal plies from startpos, then both sides `SearchFlags::p2_full()` at
//! fixed `--depth` with one shared TT. Adjudication mirrors `sparring.rs`:
//! mate/stalemate, fifty-move clock, insufficient material (K vs K,
//! K+minor vs K), threefold repetition, 300-ply cap adjudicated by eval
//! (|white-relative eval| > 200cp wins, else draw). Safety rail: per-move
//! 2M node cap (abort + best-so-far, FORFEIT-flagged).
//!
//! Output: `experiments/lightweight-eval/pgn/GAME_<seed>.uci` (one UCI move
//! per line covering book + played moves; `#` header/trailer comment lines:
//! `# seed:`, `# depth:`, `# book:`, `# TERM <reason>`, `# RESULT ...`).
//! Progress goes to stderr so Lichess-bound users don't wait blind.

use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use cozy_chess::{Board, Color, GameStatus, Move, Piece};

use ab_proto::eval::evaluate;
use ab_proto::search::{SearchFlags, node_count, search_p2_capped};
use ab_proto::tt::TranspositionTable;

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

fn uci(mv: &Move) -> String {
    let mut s = format!("{}{}", mv.from, mv.to);
    if let Some(p) = mv.promotion {
        s.push(match p {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            _ => panic!("illegal promotion piece in {mv:?}"),
        });
    }
    s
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

/// Seeded random book: `plies` pseudo-random legal plies from startpos.
/// Restarts the line if it hits a terminal position mid-way.
fn gen_book(seed: u64, plies: u32) -> (Board, Vec<String>) {
    let mut rng = Lcg(seed);
    let mut guard = 0u64;
    loop {
        guard += 1;
        assert!(guard < 100_000, "book generation failed to converge");
        let mut b = Board::default();
        let mut line = Vec::new();
        let mut ok = true;
        for _ in 0..plies {
            let legal = legal_moves(&b);
            if legal.is_empty() {
                ok = false;
                break;
            }
            let m = legal[rng.next(legal.len())];
            line.push(uci(&m));
            b.play_unchecked(m);
        }
        if ok && !legal_moves(&b).is_empty() && !insufficient_material(&b) {
            return (b, line);
        }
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
    let seed: u64 = arg_val(&args, "seed", "1").parse().expect("--seed S");
    let depth: u32 = arg_val(&args, "depth", "4").parse().expect("--depth D");
    let book_plies: u32 = arg_val(&args, "book-plies", "6").parse().expect("--book-plies K");

    let (mut board, book) = gen_book(seed, book_plies);
    eprintln!("play_pgn: seed {seed} depth {depth} book-plies {book_plies}");
    eprintln!("play_pgn: book: {}", book.join(" "));

    let flags = SearchFlags::p2_full();
    let mut tt = TranspositionTable::with_default_size();
    tt.clear();
    let mut reps: HashMap<u64, u32> = HashMap::new();
    reps.insert(board.hash(), 1);
    let mut moves: Vec<String> = book.clone();
    let term: String;
    let mut forfeits = 0u32;
    let mut plies = 0u32;
    let t0 = Instant::now();
    // White-relative result: +1 white wins, -1 black wins, 0 draw.
    let white_result = loop {
        let legal = legal_moves(&board);
        if legal.is_empty() {
            term = match board.status() {
                GameStatus::Won => String::from("mate"),
                _ => String::from("stalemate"),
            };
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
        if board.halfmove_clock() >= 100 {
            term = String::from("fifty");
            break 0.0;
        }
        if insufficient_material(&board) {
            term = String::from("insufficient");
            break 0.0;
        }
        if plies >= MAX_PLIES {
            let e = evaluate(&board);
            let white_cp = if board.side_to_move() == Color::White { e } else { -e };
            term = String::from("plycap-adjudication");
            break if white_cp > ADJUD_CP {
                1.0
            } else if white_cp < -ADJUD_CP {
                -1.0
            } else {
                0.0
            };
        }
        let (r, capped) = search_p2_capped(&board, depth, flags, Some(&mut tt), MAX_NODES_PER_MOVE);
        let mv = r.expect("non-terminal position must have a move").0;
        let nodes = node_count();
        if capped {
            forfeits += 1;
            eprintln!("play_pgn: FORFEIT ply={plies} nodes={nodes} move={} (best-so-far)", uci(&mv));
        }
        moves.push(uci(&mv));
        board.play_unchecked(mv);
        plies += 1;
        let c = reps.entry(board.hash()).or_insert(0);
        *c += 1;
        if *c >= 3 {
            term = String::from("threefold");
            break 0.0;
        }
        if plies % 10 == 0 {
            eprintln!("play_pgn: ply {plies} ({:.1}s)...", t0.elapsed().as_secs_f64());
        }
    };
    let result = if white_result > 0.0 {
        "1-0"
    } else if white_result < 0.0 {
        "0-1"
    } else {
        "1/2-1/2"
    };
    let wall_s = t0.elapsed().as_secs_f64();
    eprintln!("play_pgn: done: {} moves, RESULT {result} ({term}), forfeits {forfeits}, wall {wall_s:.1}s", moves.len());

    let dir = "experiments/lightweight-eval/pgn";
    std::fs::create_dir_all(dir).expect("create pgn dir");
    let path = format!("{dir}/GAME_{seed}.uci");
    let mut f = std::fs::File::create(&path).expect("create .uci file");
    writeln!(f, "# seed: {seed}").unwrap();
    writeln!(f, "# depth: {depth}").unwrap();
    writeln!(f, "# book: {}", book.join(" ")).unwrap();
    for m in &moves {
        writeln!(f, "{m}").unwrap();
    }
    writeln!(f, "# TERM {term}").unwrap();
    writeln!(f, "# RESULT {result}").unwrap();
    println!("{path}");
    std::io::stdout().flush().ok();
}
