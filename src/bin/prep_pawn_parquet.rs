//! Track B prep (parquet front-end): HuggingFace `Lichess/chess-position-evaluations`
//! de-normalized rows (fen, line, depth, knodes, cp, mate) -> 121-byte records
//! via `linn::prep_common` (same record builder/writer as `prep_pawn`).
//!
//! Rows for one position arrive contiguously, grouped by (depth, knodes)
//! eval instance. Per fen we accumulate all its groups and emit the deepest
//! one (tie-break most PVs) — the same rule the jsonl front-end applies to
//! an eval's `evals[]` list. PV order within a group is file order.
//!
//! Usage:
//!   prep_pawn_parquet FILE.parquet [FILE.parquet ...] OUT_DIR
//!                     [--puzzles puzzles.csv] [--exclude-epd a.epd,b.epd]
//!                     [--max-pos 60000000] [--val-pos 200000] [--val-stride 0]
//!                     [--shard-pos 2000000] [--min-depth 16] [--max-lines 0]

use arrow::array::{Array, Int16Array, Int32Array, Int64Array, Int8Array,
                   StringArray, UInt32Array, UInt64Array, UInt8Array};
use linn::prep_common::{arg_flag, build_record, exclusion_from_epd,
                        exclusion_from_puzzles, PrepOpts, PvIn, RecordWriter, REC};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::time::Instant;

fn get_i64(arr: &dyn Array, r: usize) -> Option<i64> {
    if arr.is_null(r) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() { return Some(a.value(r) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() { return Some(a.value(r) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() { return Some(a.value(r) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() { return Some(a.value(r) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() { return Some(a.value(r)); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() { return Some(a.value(r) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() { return Some(a.value(r) as i64); }
    None
}

/// Accumulates all eval groups of the current fen; emits the chosen
/// (deepest, then most-PVs) group when the fen changes.
#[derive(Default)]
struct FenAcc {
    fen: String,
    groups: Vec<(i64, i64, Vec<PvIn>)>, // (depth, knodes, pvs)
}

impl FenAcc {
    fn take(&mut self) -> Option<(String, i64, Vec<PvIn>)> {
        if self.groups.is_empty() {
            return None;
        }
        let groups = std::mem::take(&mut self.groups);
        let fen = std::mem::take(&mut self.fen);
        let (depth, _, pvs) = groups
            .into_iter()
            .max_by_key(|(d, _, pvs)| (*d, pvs.len()))?;
        Some((fen, depth, pvs))
    }

    fn push(&mut self, fen: &str, depth: i64, knodes: i64, pv: PvIn)
            -> Option<(String, i64, Vec<PvIn>)>
    {
        if fen != self.fen {
            let done = self.take();
            self.fen = fen.to_string();
            self.groups.push((depth, knodes, vec![pv]));
            return done;
        }
        match self.groups.iter_mut().find(|(d, k, _)| *d == depth && *k == knodes) {
            Some(g) => g.2.push(pv),
            None => self.groups.push((depth, knodes, vec![pv])),
        }
        None
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut positional: Vec<String> = Vec::new();
    let mut expect_value = false;
    for a in &args[1..] {
        if expect_value {
            expect_value = false;
            continue;
        }
        if a.starts_with("--") {
            expect_value = !a.contains('=');
            continue;
        }
        positional.push(a.clone());
    }
    if positional.len() < 2 {
        eprintln!("usage: prep_pawn_parquet FILE.parquet [...] OUT_DIR [--flags]");
        std::process::exit(1);
    }
    let out_dir = positional.pop().unwrap();
    let inputs = positional;
    let get = |name: &str, default: &str| -> String {
        arg_flag(&args, name).unwrap_or_else(|| default.to_string())
    };
    let max_pos: u64 = get("--max-pos", "0").parse().unwrap_or(0);
    let val_pos: u64 = get("--val-pos", "200000").parse().unwrap_or(200000);
    let val_stride: u64 = get("--val-stride", "0").parse().unwrap_or(0);
    let shard_pos: u64 = get("--shard-pos", "2000000").parse().unwrap_or(2000000);
    let min_depth: i64 = get("--min-depth", "16").parse().unwrap_or(16);
    let prep_opts = PrepOpts {
        min_depth,
        min_pvs: get("--min-pvs", "0").parse().unwrap_or(0),
        min_knodes: get("--min-knodes", "0").parse().unwrap_or(0),
        decided_drop: get("--decided-drop", "0").parse().unwrap_or(0.0),
        opening_drop: get("--opening-drop", "0").parse().unwrap_or(0.0),
    };
    let max_lines: u64 = get("--max-lines", "0").parse().unwrap_or(0);

    let mut exclude = HashSet::new();
    if let Some(p) = arg_flag(&args, "--puzzles") {
        exclude.extend(exclusion_from_puzzles(&p));
    }
    if let Some(list) = arg_flag(&args, "--exclude-epd") {
        for p in list.split(',') {
            if !p.is_empty() {
                exclude.extend(exclusion_from_epd(p.trim()));
            }
        }
    }
    println!("prep_pawn_parquet: exclusion keys = {}", exclude.len());

    let mut writer = RecordWriter::with_val_stride(
        &out_dir, val_pos, shard_pos, max_pos, exclude, val_stride);
    let t0 = Instant::now();
    let mut rows_read = 0u64;
    let mut parse_none = 0u64;
    let mut done = false;
    let mut acc = FenAcc::default();

    // Process one batch of completed position candidates.
    macro_rules! process {
        ($cands:expr) => {
            if !$cands.is_empty() {
                let results: Vec<Option<(String, [u8; REC])>> = $cands
                    .par_iter()
                    .map(|(fen, depth, pvs)| build_record(fen, *depth, pvs, &prep_opts))
                    .collect();
                for r in results {
                    match r {
                        Some((key, rec)) => {
                            if writer.write(&key, &rec) {
                                done = true;
                                break;
                            }
                        }
                        None => parse_none += 1,
                    }
                }
            }
        };
    }

    'files: for input in &inputs {
        let file = File::open(input).unwrap_or_else(|e| panic!("open {input}: {e}"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap_or_else(|e| panic!("parquet {input}: {e}"))
            .with_batch_size(1 << 20)
            .build()
            .unwrap_or_else(|e| panic!("batches {input}: {e}"));
        for batch in reader {
            let batch = batch.expect("parquet batch");
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }
            let fen_col = batch.column_by_name("fen").unwrap()
                .as_any().downcast_ref::<StringArray>().unwrap();
            let line_col = batch.column_by_name("line").unwrap()
                .as_any().downcast_ref::<StringArray>().unwrap();
            let depth_col = batch.column_by_name("depth").unwrap();
            let knodes_col = batch.column_by_name("knodes").unwrap();
            let cp_col = batch.column_by_name("cp").unwrap();
            let mate_col = batch.column_by_name("mate").unwrap();
            let mut candidates: Vec<(String, i64, Vec<PvIn>)> = Vec::new();
            for r in 0..n {
                if max_lines > 0 && rows_read >= max_lines {
                    break;
                }
                rows_read += 1;
                let pv = PvIn {
                    knodes: get_i64(knodes_col, r).unwrap_or(0),
                    cp: get_i64(cp_col, r),
                    mate: get_i64(mate_col, r),
                    first: line_col.value(r)
                        .split_whitespace().next().unwrap_or("").to_string(),
                };
                if let Some(cand) = acc.push(
                    fen_col.value(r),
                    get_i64(depth_col, r).unwrap_or(0),
                    get_i64(knodes_col, r).unwrap_or(0),
                    pv,
                ) {
                    candidates.push(cand);
                }
            }
            drop(batch);
            process!(candidates);
            let el = t0.elapsed().as_secs_f64();
            eprintln!(
                "prep_pawn_parquet: rows={rows_read} val={} train={} skipped={} elapsed={el:.0}s rate={:.0} rows/s",
                writer.val_written, writer.train_written,
                parse_none + writer.skipped,
                rows_read as f64 / el.max(1e-9)
            );
            if done || (max_lines > 0 && rows_read >= max_lines) {
                break 'files;
            }
        }
    }
    if !done {
        let last = acc.take();
        let cands: Vec<(String, i64, Vec<PvIn>)> = last.into_iter().collect();
        process!(cands);
    }
    println!(
        "prep_pawn_parquet DONE val={} train={} skipped={} rows={rows_read}",
        writer.val_written, writer.train_written,
        parse_none + writer.skipped
    );
    writer.finish();
}
