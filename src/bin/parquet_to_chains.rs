//! Parquet shard -> chains.jsonl (Rust port of `shard_to_chains.py`).
//!
//! Same contract as the Python converter (`lichess_to_chains.convert`):
//! group sibling PVs by (fen, depth, knodes), keep groups with >= 2 PVs and
//! depth >= `--min-depth`, stm-flip cp/mate, Chess960-castle-tolerant legality
//! check, mate->cp mapping `sign*(100000-100*N)`, emit top-3 + PV chains.
//!
//! Differences that make it fast:
//! - `cozy-chess` movegen (~600M nps) instead of `python-chess` (~10k).
//! - Row groups stream through a bounded worker pool; one output shard per RG.
//! - `--first-only`: validate the first PV move only (the training target);
//!   the PV tail is display data, never trained on. Full walk is default for
//!   byte-parity with Python.
//!
//! Lichess lines use king-captures-rook castling (`e1h1`), which is
//! `cozy-chess`'s NATIVE form (`"e1h1".parse::<Move>()` just works). Output
//! uses STANDARD UCI (`e1g1`) via `display_uci_move`: python-chess normalizes
//! on push, and the source lichess data itself mixes both forms line-by-line,
//! so normalizing is the only consistent choice (and what the encoder's
//! `chess.Move.from_uci` + legality check expects downstream).
//!
//! Usage:
//!   parquet_to_chains SHARD.parquet OUT_PREFIX [--min-depth 20] [--jobs 8]
//!     [--first-only] [--limit-groups 2]
//!   # then: cat OUT_PREFIX.rg*.jsonl > OUT.jsonl

use arrow::array::{Array, Int16Array, Int32Array, Int8Array, StringArray, UInt8Array};
use cozy_chess::{Board, Move};
use cozy_chess::util::parse_uci_move;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::str::FromStr;
use std::time::Instant;

#[derive(Debug, Clone)]
struct PvRow {
    fen: String,
    line: String,
    depth: i64,
    knodes: i64,
    cp: Option<i64>,
    mate: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
struct ChainMove {
    rank: u8,
    #[serde(rename = "move")]
    mv: String,
    stm_cp: i64,
    mate_stm: Option<i64>,
    pv: Vec<String>,
    nodes: i64,
}

#[derive(Debug, Clone, Serialize)]
struct ChainRow {
    fen: String,
    depth: i64,
    moves: Vec<ChainMove>,
}

fn mate_to_cp(mate_stm: i64) -> i64 {
    (100000 - 100 * mate_stm.abs()) * if mate_stm > 0 { 1 } else { -1 }
}

/// Parse one UCI token against `board`. The source mixes BOTH castle forms
/// line-by-line (verified: `e8g8` and `e8h8` both occur; python-chess accepts
/// both as legal). cozy native is king-captures-rook (`e1h1` parses via
/// `FromStr`); standard (`e1g1`) normalizes via `parse_uci_move`.
fn parse_token(board: &Board, tok: &str) -> Option<Move> {
    if let Ok(mv) = Move::from_str(tok) {
        return Some(mv);
    }
    parse_uci_move(board, tok).ok()
}

fn is_legal(board: &Board, mv: Move) -> bool {
    let mut found = false;
    board.generate_moves(|pvs| {
        for m in pvs {
            if m == mv {
                found = true;
                break;
            }
        }
        found
    });
    found
}

/// Walk a PV: `first_only` checks just the training target; otherwise every
/// ply must be legal (Python parity). Returns RAW lichess tokens verbatim.
/// (Why raw is correct: python-chess accepts BOTH `e1h1` and `e1g1` as legal
/// king moves and never rewrites on push — verified live. So Python's output
/// tokens are always byte-identical to the source line. The `e1g1` tokens in
/// Python output were `e1g1` in the source; the `e1h1` ones were `e1h1`.)
fn walk_pv(fen6: &str, toks: &[&str], first_only: bool) -> Option<Vec<String>> {
    let mut board: Board = fen6.parse().ok()?;
    let n = if first_only { 1.min(toks.len()) } else { toks.len() };
    for tok in &toks[..n] {
        let mv = parse_token(&board, tok)?;
        if !is_legal(&board, mv) {
            return None;
        }
        board.play_unchecked(mv);
    }
    if !first_only {
        for tok in &toks[n..] {
            let mv = parse_token(&board, tok)?;
            if !is_legal(&board, mv) {
                return None;
            }
            board.play_unchecked(mv);
        }
    }
    Some(toks.iter().map(|s| s.to_string()).collect())
}

fn convert_group(fen: &str, depth: i64, kn: i64, rows: &[&PvRow], first_only: bool) -> Option<ChainRow> {
    let fen6 = format!("{fen} 0 1");
    if Board::from_str(&fen6).is_err() {
        return None;
    }
    let stm: i64 = if fen.split(' ').nth(1) == Some("w") { 1 } else { -1 };
    let mut moves: Vec<(String, i64, Option<i64>, Vec<String>)> = Vec::with_capacity(rows.len());
    for r in rows {
        let toks: Vec<&str> = r.line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let pv = walk_pv(&fen6, &toks, first_only)?;
        let (cp, mate_stm) = match r.mate {
            Some(m) => {
                let ms = m * stm;
                (mate_to_cp(ms), Some(ms))
            }
            None => (r.cp.unwrap_or(0) * stm, None),
        };
        moves.push((pv[0].clone(), cp, mate_stm, pv));
    }
    if moves.is_empty() {
        return None;
    }
    moves.sort_by(|a, b| b.1.cmp(&a.1));
    // Keep up to 5 PVs: top-3 are soft-target positives, ranks 4-5 are
    // hard negatives (SF-plausible wrong moves) for contrastive training
    // (--neg-mode bottom). Groups with fewer PVs fall back to random negs.
    let chain_moves = moves
        .into_iter()
        .take(5)
        .enumerate()
        .map(|(i, (mv, stm_cp, mate_stm, pv))| ChainMove {
            rank: (i + 1) as u8,
            mv,
            stm_cp,
            mate_stm,
            pv,
            nodes: kn,
        })
        .collect();
    Some(ChainRow { fen: fen.to_string(), depth, moves: chain_moves })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: parquet_to_chains SHARD.parquet OUT_PREFIX [--min-depth 20] [--jobs 8] [--first-only] [--limit-groups N]");
        std::process::exit(1);
    }
    let parquet_path = args[1].clone();
    let out_prefix = args[2].clone();
    let mut min_depth: i64 = 20;
    let mut jobs: usize = 8;
    let mut first_only = false;
    let mut limit_groups: usize = 0;
    let mut skip_batches: usize = 0;
    let mut max_batches: usize = 0;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--min-depth" => { min_depth = args[i + 1].parse().unwrap(); i += 2; }
            "--jobs" => { jobs = args[i + 1].parse().unwrap(); i += 2; }
            "--first-only" => { first_only = true; i += 1; }
            "--limit-groups" => { limit_groups = args[i + 1].parse().unwrap(); i += 2; }
            "--skip-batches" => { skip_batches = args[i + 1].parse().unwrap(); i += 2; }
            "--max-batches" => { max_batches = args[i + 1].parse().unwrap(); i += 2; }
            x => { eprintln!("unknown arg {x}"); std::process::exit(1); }
        }
    }
    // NOTE: `jobs` worker threads share one mpsc receiver (`jobs` batches in
    // flight max, each ~1M rows ≈ 150MB). Results stream to disk per batch.

    // Two-phase: collect batch descriptors first (cheap), then stream
    // row-group-by-row-group THROUGH rayon with bounded concurrency.
    // (OOM lesson: never materialize all 54M rows as owned Strings upfront —
    // the reader + batches Vec peaked past the 14GB box alongside G3.)
    use std::sync::{mpsc::channel, Arc, Mutex};
    let (tx, rx) = channel::<(usize, Vec<PvRow>)>();
    let rx = Arc::new(Mutex::new(rx));
    let parquet_path2 = parquet_path.clone();
    let reader_thread = std::thread::spawn(move || {
        let file = File::open(&parquet_path2).expect("open parquet");
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet reader")
            .with_batch_size(1 << 20)
            .build()
            .expect("batches");
        let mut bi = 0usize;
        for batch in reader {
            let batch = batch.expect("batch");
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }
            let fen = batch.column_by_name("fen").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
            let line = batch.column_by_name("line").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
            let depth_col = batch.column_by_name("depth").unwrap();
            let knodes_col = batch.column_by_name("knodes").unwrap();
            let cp_col = batch.column_by_name("cp").unwrap();
            let mate_col = batch.column_by_name("mate").unwrap();
            let get_i64 = |arr: &dyn Array, r: usize| -> Option<i64> {
                if arr.is_null(r) {
                    return None;
                }
                if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() { return Some(a.value(r) as i64); }
                if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() { return Some(a.value(r) as i64); }
                if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() { return Some(a.value(r) as i64); }
                if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() { return Some(a.value(r) as i64); }
                if let Some(a) = arr.as_any().downcast_ref::<arrow::array::Int64Array>() { return Some(a.value(r)); }
                if let Some(a) = arr.as_any().downcast_ref::<arrow::array::UInt32Array>() { return Some(a.value(r) as i64); }
                if let Some(a) = arr.as_any().downcast_ref::<arrow::array::UInt64Array>() { return Some(a.value(r) as i64); }
                None
            };
            let mut rows = Vec::with_capacity(n);
            for r in 0..n {
                // `value()` borrows from batch; copy out before batch drops.
                rows.push(PvRow {
                    fen: fen.value(r).to_string(),
                    line: line.value(r).to_string(),
                    depth: get_i64(depth_col, r).unwrap_or(0),
                    knodes: get_i64(knodes_col, r).unwrap_or(0),
                    cp: get_i64(cp_col, r),
                    mate: get_i64(mate_col, r),
                });
            }
            drop(batch);
            // Chunked mode: skip leading batches / stop after max (each chunk
            // is its own short-lived process -> RSS resets, OOM-proof).
            if bi < skip_batches {
                bi += 1;
                continue;
            }
            if max_batches > 0 && bi >= skip_batches + max_batches {
                break;
            }
            if tx.send((bi, rows)).is_err() {
                break;
            }
            bi += 1;
            if limit_groups > 0 && bi >= limit_groups {
                break;
            }
        }
    });
    // Bounded worker pool: at most `jobs` batches in flight (each ~1M rows).
    // Scope keeps borrows simple; results stream to disk, never accumulate.
    let t0 = Instant::now();
    let (done_tx, done_rx) = channel::<(usize, String, [usize; 3])>();
    let out_prefix2 = out_prefix.clone();
    std::thread::scope(|s| {
        for _ in 0..jobs {
            let rx_c = Arc::clone(&rx);
            let done_tx_c = done_tx.clone();
            let out_p = out_prefix2.clone();
            s.spawn(move || {
                loop {
                    let next = rx_c.lock().unwrap().recv();
                    let (bi, rows) = match next {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let mut groups: HashMap<(String, i64, i64), Vec<&PvRow>> = HashMap::new();
                    for r in &rows {
                        if r.depth < min_depth {
                            continue;
                        }
                        groups.entry((r.fen.clone(), r.depth, r.knodes)).or_default().push(r);
                    }
                    let mut single = 0usize;
                    let mut bad = 0usize;
                    let path = format!("{out_p}.rg{bi}.jsonl");
                    let f = File::create(&path).unwrap();
                    let mut w = BufWriter::new(f);
                    let mut n_chains = 0usize;
                    for ((fen, depth, kn), rs) in &groups {
                        if rs.len() < 2 {
                            single += 1;
                            continue;
                        }
                        match convert_group(fen, *depth, *kn, rs, first_only) {
                            Some(row) => {
                                writeln!(w, "{}", serde_json::to_string(&row).unwrap()).unwrap();
                                n_chains += 1;
                            }
                            None => bad += 1,
                        }
                    }
                    drop(groups);
                    drop(rows);
                    w.flush().unwrap();
                    done_tx_c.send((bi, path, [n_chains, single, bad])).unwrap();
                    }
            });
        }
        drop(done_tx);
        let mut chains = 0usize;
        let mut singles = 0usize;
        let mut bads = 0usize;
        let mut nb = 0usize;
        for (bi, path, stats) in done_rx {
            eprintln!("batch {bi}: chains={} single_pv={} bad={} -> {}", stats[0], stats[1], stats[2], path);
            chains += stats[0];
            singles += stats[1];
            bads += stats[2];
            nb += 1;
        }
        let dt = t0.elapsed();
        eprintln!("DONE batches={nb} chains={chains} single_pv={singles} bad={bads} in {dt:.1?}");
    });
    reader_thread.join().unwrap();
}
