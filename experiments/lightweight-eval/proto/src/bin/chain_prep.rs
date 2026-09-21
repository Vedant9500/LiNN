//! P3b chain prep: quiet-filter + candidate rows from chain pool.
//!
//! Reads pool TSV (`fen6 \t label_white \t depth \t gid`) on stdin, appends
//! `0 1` clocks (chain FENs are 4-field; cozy needs full FEN), and emits
//! candidate rows `gid \t fen \t phase \t q0 \t label \t depth` (extra cols
//! pass through `feats` untouched) for positions that are not in check with
//! `|evaluate - qsearch| < 150cp` (same quiet filter as the pilot).
//! All other positions are dropped. Counts to stderr.

use std::io::{self, BufRead};
use std::str::FromStr;

use cozy_chess::Board;

use ab_proto::eval::{evaluate, game_phase};
use ab_proto::search::qsearch_score;

fn main() {
    let stdin = io::stdin();
    let (mut n, mut kept, mut noisy, mut incheck, mut bad) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        n += 1;
        let cols: Vec<&str> = line.split('\t').collect();
        let (fen6, label, depth, gid) = (cols[0], cols[1], cols[2], cols[3]);
        let fen = format!("{fen6} 0 1");
        let b = match Board::from_str(&fen) {
            Ok(b) => b,
            Err(_) => {
                bad += 1;
                continue;
            }
        };
        if !b.checkers().is_empty() {
            incheck += 1;
            continue;
        }
        let s = evaluate(&b);
        let q = qsearch_score(&b);
        if (s - q).abs() >= 150 {
            noisy += 1;
            continue;
        }
        println!("{gid}\t{fen}\t{}\t{s}\t{label}\t{depth}", game_phase(&b));
        kept += 1;
    }
    eprintln!("chain_prep: in={n} kept={kept} noisy={noisy} incheck={incheck} parsefail={bad}");
}
