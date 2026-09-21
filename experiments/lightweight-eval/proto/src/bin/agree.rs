//! P3b search-neutral check (part 1): fixed-depth move agreement between
//! DEFAULT params and tuned params on held-out FENs.
//!
//! For each input FEN (one per line, raw or TSV-with-FEN-in-col-2): run
//! `search_p2` with `p1_parity` flags (no TT, deterministic) at fixed depth
//! twice — once with DEFAULT eval, once with tuned eval via
//! `with_eval_params` — and compare best move + score. Prints agreement %,
//! mean |score diff|, and P(|diff| <= 25cp).
//!
//! Usage: agree <tuned_params.txt> <fens.txt> [--depth 2 --max 2000]

use std::env;
use std::fs;
use std::io::{self, BufRead};
use std::str::FromStr;

use cozy_chess::Board;

use ab_proto::eval::{EvalParams, with_eval_params};
use ab_proto::search::{SearchFlags, search_p2};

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
        .expect("read params")
        .split_whitespace()
        .map(|x| x.parse().expect("int param"))
        .collect();
    assert_eq!(params.len(), EvalParams::LEN, "want LEN tuned params");
    let mut v = [0i32; EvalParams::LEN];
    v.copy_from_slice(&params);
    let tuned = EvalParams::from_vec(&v);
    let depth: u32 = arg_val(&args, "depth", "2").parse().expect("--depth D");
    let max: usize = arg_val(&args, "max", "2000").parse().expect("--max N");
    let fens_path = args[2].clone();

    let f = fs::File::open(&fens_path).expect("open fens");
    let mut n = 0usize;
    let (mut agree, mut exact) = (0usize, 0usize);
    let (mut sum_abs, mut within25) = (0i64, 0usize);
    for line in io::BufReader::new(f).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        if n >= max {
            break;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let fen = if cols.len() > 2 { cols[1] } else { line.as_str() };
        let b = Board::from_str(fen).unwrap();
        let d = search_p2(&b, depth, SearchFlags::p1_parity(), None);
        let t = with_eval_params(&tuned, || search_p2(&b, depth, SearchFlags::p1_parity(), None));
        match (d, t) {
            (Some((md, sd)), Some((mt, st))) => {
                n += 1;
                if md.from == mt.from && md.to == mt.to && md.promotion == mt.promotion {
                    agree += 1;
                }
                if sd == st {
                    exact += 1;
                }
                let ds = (st - sd).abs() as i64;
                sum_abs += ds;
                if ds <= 25 {
                    within25 += 1;
                }
            }
            _ => eprintln!("agree WARN: terminal position skipped"),
        }
    }
    println!("agree: n={n} depth={depth}");
    println!("agree: move-agreement {agree}/{n} ({:.2}%)", 100.0 * agree as f64 / n as f64);
    println!("agree: exact-score {exact}/{n} ({:.2}%)", 100.0 * exact as f64 / n as f64);
    println!("agree: mean|dscore| {:.2}cp  P(<=25cp) {:.2}%", sum_abs as f64 / n as f64, 100.0 * within25 as f64 / n as f64);
}
