//! P3a exact scorer: `score_with <30 ints...> < fens.txt` prints one exact
//! `evaluate_with_params` score per input FEN line (raw FEN or candidate-TSV
//! row — the FEN is taken as the 2nd tab column if tabs are present).
//! Used to report EXACT tuned errors (no linear approximation).

use std::env;
use std::io::{self, BufRead};
use std::str::FromStr;

use cozy_chess::Board;

use ab_proto::eval::{EvalParams, evaluate_with_params};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 30 {
        eprintln!("usage: score_with <30 ints>");
        std::process::exit(2);
    }
    let mut v = [0i32; 30];
    for (i, a) in args.iter().enumerate() {
        v[i] = a.parse().unwrap();
    }
    let prm = EvalParams::from_vec(&v);
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let fen = if cols.len() > 2 { cols[1] } else { line.as_str() };
        let b = Board::from_str(fen).unwrap();
        println!("{}", evaluate_with_params(&b, &prm));
    }
}
