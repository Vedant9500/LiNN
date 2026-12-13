//! Convert per-position action-value parquet rows (HF `Ramora0/chess-av-mates`:
//! `fen`, `moves[]`, `p_win[]`, `mate[]` — DeepMind ChessBench reorganized so
//! each row is one FEN with every legal move's Stockfish-16 win probability)
//! into 160-byte `REC_DT_V2` shards via `linn::prep_v2::build_chessbench_record_v2`
//! (top-8 PVs + worst tail in slots 8..12, STM-relative cp from inverted wp).
//! The `mate` column is currently unused (saturated wp already encodes mates).
//!
//! Usage:
//!   prep_v2_av FILE.parquet [FILE.parquet ...] OUT_DIR
//!              [--puzzles puzzles.csv[,puzzles2.csv]] [--exclude-epd a.epd,b.epd]
//!              [--exclude-bag test_action_value.bag]
//!              [--max-pos 20000000] [--val-pos 200000] [--shard-pos 2000000]
//!              [--min-moves 2]

use arrow::array::{Array, Float64Array, ListArray, StringArray};
use linn::prep_v2::{
    arg_flag, build_chessbench_record_v2, exclusion_from_bag, exclusion_from_epd,
    exclusion_from_epd_canonical, exclusion_from_puzzles_canonical, exclusion_from_puzzles_list,
    RecordWriterV2, REC_V2,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::time::Instant;

fn row_moves(col: &ListArray, r: usize) -> Option<Vec<String>> {
    if col.is_null(r) {
        return None;
    }
    let slice = col.value(r);
    let arr = slice.as_any().downcast_ref::<StringArray>()?;
    let mut out = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        if arr.is_null(i) {
            return None;
        }
        out.push(arr.value(i).to_string());
    }
    Some(out)
}

fn row_f64s(col: &ListArray, r: usize) -> Option<Vec<f64>> {
    if col.is_null(r) {
        return None;
    }
    let slice = col.value(r);
    let arr = slice.as_any().downcast_ref::<Float64Array>()?;
    let mut out = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        if arr.is_null(i) {
            return None;
        }
        out.push(arr.value(i));
    }
    Some(out)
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
        eprintln!("usage: prep_v2_av FILE.parquet [...] OUT_DIR [--flags]");
        std::process::exit(1);
    }
    let out_dir = positional.pop().unwrap();
    let inputs = positional;
    let get = |name: &str, default: &str| -> String {
        arg_flag(&args, name).unwrap_or_else(|| default.to_string())
    };
    let max_pos: u64 = get("--max-pos", "0").parse().unwrap_or(0);
    let val_pos: u64 = get("--val-pos", "0").parse().unwrap_or(0);
    let shard_pos: u64 = get("--shard-pos", "2000000").parse().unwrap_or(2000000);
    let min_moves: usize = get("--min-moves", "2").parse().unwrap_or(2);

    let mut exclude = HashSet::new();
    if let Some(p) = arg_flag(&args, "--puzzles") {
        exclude.extend(exclusion_from_puzzles_list(&p));
    }
    if let Some(list) = arg_flag(&args, "--exclude-epd") {
        for p in list.split(',') {
            if !p.is_empty() {
                exclude.extend(exclusion_from_epd(p.trim()));
            }
        }
    }
    if let Some(list) = arg_flag(&args, "--exclude-bag") {
        for p in list.split(',') {
            if !p.is_empty() {
                exclude.extend(exclusion_from_bag(p.trim()));
            }
        }
    }
    println!("prep_v2_av: exclusion keys = {}", exclude.len());

    let mut writer = RecordWriterV2::with_val_stride(&out_dir, val_pos, shard_pos, max_pos, exclude, 0);
    {
        let mut bk: HashSet<[u8; 66]> = HashSet::new();
        if let Some(p) = arg_flag(&args, "--exclude-eval-canonical") {
            for c in p.split(',') {
                if !c.trim().is_empty() {
                    bk.extend(exclusion_from_puzzles_canonical(c.trim()));
                }
            }
        }
        if let Some(p) = arg_flag(&args, "--exclude-epd-canonical") {
            for c in p.split(',') {
                if !c.trim().is_empty() {
                    bk.extend(exclusion_from_epd_canonical(c.trim()));
                }
            }
        }
        if !bk.is_empty() {
            println!("prep_v2_av: board-key exclusions = {}", bk.len());
            writer.set_exclude_boards(bk);
        }
    }
    let t0 = Instant::now();
    let mut rows_read = 0u64;
    let mut parse_none = 0u64;
    let mut dropped = 0u64;
    let mut done = false;

    'files: for input in &inputs {
        let file = File::open(input).unwrap_or_else(|e| panic!("open {input}: {e}"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap_or_else(|e| panic!("parquet {input}: {e}"))
            .with_batch_size(1 << 18)
            .build()
            .unwrap_or_else(|e| panic!("batches {input}: {e}"));
        for batch in reader {
            let batch = batch.expect("parquet batch");
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }
            let fen_col = batch
                .column_by_name("fen")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let moves_col = batch
                .column_by_name("moves")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            let pwin_col = batch
                .column_by_name("p_win")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();

            // Extract owned rows first (arrow slices borrow the batch).
            let mut owned: Vec<(String, Vec<(String, f64)>)> = Vec::with_capacity(n);
            for r in 0..n {
                if fen_col.is_null(r) {
                    dropped += 1;
                    continue;
                }
                let Some(moves) = row_moves(moves_col, r) else {
                    dropped += 1;
                    continue;
                };
                let Some(wps) = row_f64s(pwin_col, r) else {
                    dropped += 1;
                    continue;
                };
                if moves.len() != wps.len() || moves.len() < min_moves {
                    dropped += 1;
                    continue;
                }
                owned.push((fen_col.value(r).to_string(), moves.into_iter().zip(wps).collect()));
            }
            drop(batch);
            rows_read += n as u64;

            let results: Vec<Option<(String, [u8; REC_V2])>> = owned
                .par_iter()
                .map(|(fen, mvs)| build_chessbench_record_v2(fen, mvs))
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
            let el = t0.elapsed().as_secs_f64();
            eprintln!(
                "prep_v2_av: rows={rows_read} val={} train={} skipped={} elapsed={el:.0}s rate={:.0} rows/s",
                writer.val_written,
                writer.train_written,
                parse_none + writer.skipped,
                rows_read as f64 / el.max(1e-9),
            );
            if done {
                break 'files;
            }
        }
    }
    println!(
        "prep_v2_av DONE val={} train={} skipped={} parse_none={parse_none} dropped={dropped} rows={rows_read}",
        writer.val_written,
        writer.train_written,
        parse_none + writer.skipped + dropped
    );
    writer.finish();
}
