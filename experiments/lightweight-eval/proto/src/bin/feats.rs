//! P3a feature extractor: one-hot Texel features via the REAL evaluate().
//!
//! Reads candidate TSV (`game_id \t fen \t phase \t q0`) on stdin, writes to
//! stdout `game_id \t fen \t phase \t q0 \t f0 ... fN` where
//! `f_i = q(DEFAULT + e_i) - q(DEFAULT)` with `e_i` the i-th unit vector in
//! `EvalParams::to_vec` order (N = `EvalParams::LEN`). Since q is linear in
//! the params (up to integer-division rounding), `q(theta) ≈ q0 +
//! F·(theta - theta0)`. Every 500th row is self-checked:
//! `|q0 - evaluate(fen)|` must be 0 (else the row is still emitted but a
//! warning goes to stderr).

use std::io::{self, BufRead};

use std::str::FromStr;

use cozy_chess::Board;

use ab_proto::eval::{EvalParams, evaluate, evaluate_with_params};

fn main() {
    let base = EvalParams::DEFAULT.to_vec();
    let stdin = io::stdin();
    let mut n = 0usize;
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (game_id, fen, phase, q0) = (cols[0], cols[1], cols[2], cols[3]);
        let b = Board::from_str(fen).unwrap();
        let q = evaluate(&b);
        if n % 500 == 0 && q.to_string() != q0 {
            eprintln!("feats WARN row {n}: q0 mismatch {q} vs {q0}");
        }
        let mut feats = [0i32; EvalParams::LEN];
        for i in 0..EvalParams::LEN {
            let mut v = base;
            v[i] += 1;
            let p = EvalParams::from_vec(&v);
            feats[i] = evaluate_with_params(&b, &p) - q;
        }
        let f: Vec<String> = feats.iter().map(|x| x.to_string()).collect();
        println!("{game_id}\t{fen}\t{phase}\t{q}\t{}", f.join(" "));
        n += 1;
    }
    eprintln!("feats: rows={n}");
}
