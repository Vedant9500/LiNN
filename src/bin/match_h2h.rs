//! Head-to-head searchless match: net A vs net B, 1 PAWN eval per move
//! (same `searchless_move` + temp-sampled opening plies as match_fast
//! --mode=searchless). Colors alternate by game index (even idx: A White).
//!
//! Usage: match_h2h <netA.bin> <netB.bin> [--games=100] [--workers=8]
//!   [--open-plies=8] [--temp=0.5] [--seed=42] [--out=path.jsonl]

use cozy_chess::{Board, Color};
use linn::fast_search::{self, EvalCtx};
use linn::pawn_net::{self, PawnNet};
use linn::policy::cmp_f32;
use linn::HistoryBoard;
use rayon::prelude::*;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E3779B97F4A7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5BB);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn sample_opening(ctx: &mut EvalCtx, board: &Board, legal: &[cozy_chess::Move], temp: f32, rng: &mut Rng) -> cozy_chess::Move {
    let ev = ctx.eval_one(board, legal);
    if temp <= 0.0 {
        let i = ev.logits.iter().enumerate()
            .max_by(|a, b| cmp_f32(*a.1, *b.1)).unwrap().0;
        return legal[i];
    }
    let w: Vec<f32> = ev.probs.iter().map(|p| p.powf(1.0 / temp)).collect();
    let s: f32 = w.iter().sum();
    let mut r = rng.next_f32() * s;
    for (i, x) in w.iter().enumerate() {
        r -= *x;
        if r <= 0.0 {
            return legal[i];
        }
    }
    legal[w.len() - 1]
}

struct GameOut {
    idx: usize,
    a_white: bool,
    res: &'static str,
    termination: &'static str,
    final_fen: String,
    moves: Vec<String>,
    nn_a: usize,
    nn_b: usize,
}

fn play_game(net_a: &Arc<PawnNet>, net_b: &Arc<PawnNet>, idx: usize, a_white: bool,
             open_plies: usize, temp: f32, seed: u64) -> GameOut {
    let mut hist = HistoryBoard::startpos();
    let mut ctx_a = EvalCtx::new(net_a, fast_search::DEFAULT_CACHE_CAP);
    let mut ctx_b = EvalCtx::new(net_b, fast_search::DEFAULT_CACHE_CAP);
    let mut rng = Rng(seed ^ (idx as u64).wrapping_mul(0xD1B54A32D192ED03));
    let mut moves_uci: Vec<String> = Vec::new();
    let (mut nn_a, mut nn_b) = (0usize, 0usize);

    while hist.plies() < 400 {
        use linn::board::GameOutcome;
        if hist.outcome() != GameOutcome::Ongoing {
            break;
        }
        let board = hist.board().clone();
        let stm_white = board.side_to_move() == Color::White;
        let a_turn = stm_white == a_white;
        let ctx = if a_turn { &mut ctx_a } else { &mut ctx_b };
        let before = ctx.nn_evals;
        let legal = hist.legal_moves();
        let mv = if (hist.plies() as usize) < open_plies {
            sample_opening(ctx, &board, &legal, temp, &mut rng)
        } else {
            fast_search::searchless_move(ctx, Some(&hist), &board).0.expect("searchless returned no move in live position")
        };
        if a_turn { nn_a += ctx.nn_evals - before; } else { nn_b += ctx.nn_evals - before; }
        moves_uci.push(cozy_chess::util::display_uci_move(&board, mv).to_string());
        hist.play(mv);
    }

    use linn::board::GameOutcome;
    let (res_static, term_static): (&'static str, &'static str) = match hist.outcome() {
        GameOutcome::WhiteWins => ("1-0", "checkmate"),
        GameOutcome::BlackWins => ("0-1", "checkmate"),
        GameOutcome::Draw("threefold") => ("1/2-1/2", "threefold_repetition"),
        GameOutcome::Draw("fifty-move") => ("1/2-1/2", "fifty_move"),
        GameOutcome::Draw("material") => ("1/2-1/2", "insufficient_material"),
        GameOutcome::Draw(_) => ("1/2-1/2", "stalemate"),
        GameOutcome::Ongoing => ("1/2-1/2", "move_cap"),
    };
    GameOut {
        idx, a_white, res: res_static, termination: term_static,
        final_fen: hist.board().to_string(), moves: moves_uci, nn_a, nn_b,
    }
}

fn arg_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name)
        .map(|i| args[i + 1].as_str())
        .or_else(|| args.iter().find_map(|a| a.strip_prefix(&format!("{name}="))))
}

fn load_pawn(path: &str) -> Arc<PawnNet> {
    match pawn_net::Model::load(path).expect("load net") {
        pawn_net::Model::Pawn(pn) => Arc::new(pn),
        pawn_net::Model::Nano(_) => panic!("match_h2h needs PAWN nets"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: match_h2h <netA.bin> <netB.bin> [--games=100] [--workers=8] [--open-plies=8] [--temp=0.5] [--seed=42] [--out=path.jsonl]");
        std::process::exit(2);
    }
    let (path_a, path_b) = (args[1].clone(), args[2].clone());
    let games: usize = arg_flag(&args, "--games").and_then(|s| s.parse().ok()).unwrap_or(100);
    let workers: usize = arg_flag(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(8);
    let open_plies: usize = arg_flag(&args, "--open-plies").and_then(|s| s.parse().ok()).unwrap_or(8);
    let temp: f32 = arg_flag(&args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let seed: u64 = arg_flag(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let out_path = arg_flag(&args, "--out").map(str::to_string);

    let net_a = load_pawn(&path_a);
    let net_b = load_pawn(&path_b);
    println!("match_h2h searchless A={path_a} B={path_b} games={games} workers={workers} open_plies={open_plies} temp={temp} seed={seed}");
    let tasks: Vec<usize> = (0..games).collect();
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let results: Vec<GameOut> = pool.install(|| {
        tasks.par_iter().map(|&idx| {
            let out = play_game(&net_a, &net_b, idx, idx % 2 == 0, open_plies, temp, seed);
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 10 == 0 || d == games {
                eprintln!("[{d}/{games}] elapsed {:.0}s", t0.elapsed().as_secs_f64());
            }
            out
        }).collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    println!("played {} games in {elapsed:.0}s", results.len());

    if let Some(p) = &out_path {
        let mut sorted: Vec<&GameOut> = results.iter().collect();
        sorted.sort_by_key(|r| r.idx);
        let mut f = std::fs::File::create(p).expect("create out");
        for r in &sorted {
            writeln!(f, "{}", serde_json::json!({
                "idx": r.idx, "a_white": r.a_white, "res": r.res,
                "termination": r.termination, "final_fen": r.final_fen,
                "plies": r.moves.len(), "moves": r.moves,
                "nn_a": r.nn_a, "nn_b": r.nn_b,
            })).expect("write out");
        }
        println!("wrote {p}");
    }

    let score_of = |r: &GameOut| -> f64 {
        let a_won = (r.a_white && r.res == "1-0") || (!r.a_white && r.res == "0-1");
        if r.res == "1/2-1/2" { 0.5 } else if a_won { 1.0 } else { 0.0 }
    };
    let (mut w, mut d, mut l) = (0usize, 0usize, 0usize);
    let (mut w_w, mut d_w, mut n_w) = (0usize, 0usize, 0usize);
    let (mut w_b, mut d_b, mut n_b) = (0usize, 0usize, 0usize);
    let (mut rep, mut nn_a_tot, mut nn_b_tot, mut plies_tot) = (0usize, 0usize, 0usize, 0usize);
    for r in &results {
        let s = score_of(r);
        if s == 1.0 { w += 1; } else if s == 0.5 { d += 1; } else { l += 1; }
        if r.a_white {
            n_w += 1;
            if s == 1.0 { w_w += 1; } else if s == 0.5 { d_w += 1; }
        } else {
            n_b += 1;
            if s == 1.0 { w_b += 1; } else if s == 0.5 { d_b += 1; }
        }
        if r.termination == "threefold_repetition" { rep += 1; }
        nn_a_tot += r.nn_a;
        nn_b_tot += r.nn_b;
        plies_tot += r.moves.len();
    }
    let n = results.len().max(1) as f64;
    let score = (w as f64 + 0.5 * d as f64) / n;
    let elo = 400.0 * (score.max(1e-4) / (1.0 - score).max(1e-4)).log10();
    let var = results.iter().map(|r| { let s = score_of(r); (s - score) * (s - score) }).sum::<f64>() / n;
    let se_score = (var / n).sqrt();
    let se_elo = 400.0 / (std::f64::consts::LN_10 * score.max(1e-4) * (1.0 - score).max(1e-4)) * se_score;
    println!("A vs B: +{w} ={d} -{l} score {score:.3} Elo(A-B) {elo:+.0} +- {se_elo:.0} (1SE)");
    println!("A White: +{} ={} -{} score {:.3} | A Black: +{} ={} -{} score {:.3}",
        w_w, d_w, n_w - w_w - d_w, (w_w as f64 + 0.5 * d_w as f64) / n_w.max(1) as f64,
        w_b, d_b, n_b - w_b - d_b, (w_b as f64 + 0.5 * d_b as f64) / n_b.max(1) as f64);
    println!("threefold {rep}/{} avg_plies {:.0} avg_nn/move A {:.2} B {:.2}",
        results.len(), plies_tot as f64 / n,
        nn_a_tot as f64 / (plies_tot / 2).max(1) as f64,
        nn_b_tot as f64 / (plies_tot / 2).max(1) as f64);
    let _ = std::io::stdout().flush();
}
