//! Persistent searchless-move server: reads lines on stdin, writes UCI moves.
//!
//! Protocol (one request per line):
//!   `A <fen>`        argmax-policy move (searchless_move, no history)
//!   `S <temp> <fen>` sample from softmax(policy logits / temp) over legal moves
//!
//! Used by external harnesses (e.g. Phoenix vs TinyPawn-David driver in Python)
//! that need a resident net instead of process-per-move spawns.
use std::io::{BufRead, Write};
use std::str::FromStr;

use cozy_chess::Board;
use linn::fast_search::{self, EvalCtx};
use linn::pawn_net::Model;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: searchless_server <net.bin> [seed]");
        std::process::exit(2);
    }
    let net = match Model::load(&args[1]).expect("load net") {
        Model::Pawn(pn) => std::sync::Arc::new(pn),
        _ => panic!("searchless_server needs PAWN nets"),
    };
    let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(42);
    let mut rng = Rng(seed ^ 0x9E3779B97F4A7C15);
    let mut ctx = EvalCtx::new(&net, fast_search::DEFAULT_CACHE_CAP);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin read");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (temp, fen) = if let Some(rest) = line.strip_prefix("S ") {
            let (t, f) = rest.split_once(' ').expect("S <temp> <fen>");
            (Some(t.parse::<f32>().expect("temp")), f)
        } else if let Some(f) = line.strip_prefix("A ") {
            (None, f)
        } else {
            writeln!(out, "ERR bad request").ok();
            out.flush().ok();
            continue;
        };
        let board = Board::from_str(fen).expect("fen parse");
        let legal = fast_search::legal_moves(&board);
        if legal.is_empty() {
            writeln!(out, "ERR no legal").ok();
            out.flush().ok();
            continue;
        }
        let mv = match temp {
            None => fast_search::searchless_move(&mut ctx, None, &board)
                .0
                .expect("searchless returned no move"),
            Some(t) => {
                let ev = ctx.eval_one(&board, &legal);
                let mx = ev.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut ws: Vec<f64> = ev
                    .logits
                    .iter()
                    .map(|&l| (((l - mx) / t) as f64).exp())
                    .collect();
                let sum: f64 = ws.iter().sum();
                let mut r = rng.next_f64() * sum;
                let mut pick = 0usize;
                for (i, w) in ws.iter_mut().enumerate() {
                    r -= *w;
                    if r <= 0.0 {
                        pick = i;
                        break;
                    }
                    pick = i;
                }
                legal[pick]
            }
        };
        writeln!(out, "{}", cozy_chess::util::display_uci_move(&board, mv)).ok();
        out.flush().ok();
    }
}
