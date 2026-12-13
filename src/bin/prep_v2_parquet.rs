//! LiNN v3 Stage-0 prep (parquet front-end): HuggingFace
//! `Lichess/chess-position-evaluations` -> 160-byte `REC_DT_V2` records
//! via `linn::prep_v2`.
//!
//! Usage:
//!   prep_v2_parquet FILE.parquet [FILE.parquet ...] OUT_DIR
//!                   [--puzzles puzzles.csv[,puzzles2.csv]] [--exclude-epd a.epd,b.epd]
//!                   [--exclude-bag test_action_value.bag]
//!                   [--max-pos 10000000] [--val-pos 200000] [--val-stride 0]
//!                   [--shard-pos 2000000] [--min-depth 16] [--min-pvs 2]
//!                   [--max-lines 0]

use arrow::array::{
    Array, Int16Array, Int32Array, Int64Array, Int8Array, StringArray, UInt32Array, UInt64Array,
    UInt8Array,
};
use linn::prep_v2::{
    arg_flag, build_record_v2, exclusion_from_bag, exclusion_from_epd, exclusion_from_epd_canonical,
    exclusion_from_puzzles_canonical, exclusion_from_puzzles_list, exclusion_from_v2_boards,
    PrepOpts, PvIn, RecordWriterV2, REC_V2,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::time::Instant;

fn get_i64(arr: &dyn Array, r: usize) -> Option<i64> {
    if arr.is_null(r) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(r) as i64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() {
        return Some(a.value(r) as i64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() {
        return Some(a.value(r) as i64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() {
        return Some(a.value(r) as i64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(r));
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
        return Some(a.value(r) as i64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(r) as i64);
    }
    None
}

#[derive(Default)]
struct FenAcc {
    fen: String,
    groups: Vec<(i64, i64, Vec<PvIn>)>,
}

impl FenAcc {
    fn take(&mut self, min_depth: i64, min_pvs: usize) -> Option<(String, i64, Vec<PvIn>)> {
        if self.groups.is_empty() {
            return None;
        }
        let groups = std::mem::take(&mut self.groups);
        let fen = std::mem::take(&mut self.fen);
        // Prefer MultiPV groups meeting `min_pvs` before deep single-PV entries;
        // `build_record_v2` enforces `min_pvs || forced_max_legal || low_pv_keep`.
        // Among equal PV counts prefer MORE KNODES over nominal depth (a
        // depth-30/1k-node line is weaker than depth-28/100M-nodes).
        let want_pvs = min_pvs.max(1);
        let (depth, _, pvs) = groups
            .into_iter()
            .filter(|(d, _, pvs)| *d >= min_depth && !pvs.is_empty())
            .max_by_key(|(d, k, pvs)| (pvs.len() >= want_pvs, pvs.len().min(8), *k, *d))?;
        Some((fen, depth, pvs))
    }

    fn push(
        &mut self,
        fen: &str,
        depth: i64,
        knodes: i64,
        pv: PvIn,
        min_depth: i64,
        min_pvs: usize,
    ) -> Option<(String, i64, Vec<PvIn>)> {
        if fen != self.fen {
            let done = self.take(min_depth, min_pvs);
            self.fen = fen.to_string();
            self.groups.push((depth, knodes, vec![pv]));
            return done;
        }
        match self
            .groups
            .iter_mut()
            .find(|(d, k, _)| *d == depth && *k == knodes)
        {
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
        eprintln!("usage: prep_v2_parquet FILE.parquet [...] OUT_DIR [--flags]");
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
    let min_pvs: usize = get("--min-pvs", "0").parse().unwrap_or(0);
    let prep_opts = PrepOpts {
        min_depth,
        min_pvs,
        min_knodes: get("--min-knodes", "0").parse().unwrap_or(0),
        decided_drop: get("--decided-drop", "0").parse().unwrap_or(0.0),
        opening_drop: get("--opening-drop", "0").parse().unwrap_or(0.0),
        low_pv_keep: get("--low-pv-keep", "0").parse().unwrap_or(0.0),
        forced_max_legal: get("--forced-max-legal", "0").parse().unwrap_or(0),
        source_id: 0,
    };
    let max_lines: u64 = get("--max-lines", "0").parse().unwrap_or(0);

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
    println!("prep_v2_parquet: exclusion keys = {}", exclude.len());

    let mut writer = RecordWriterV2::with_val_stride(
        &out_dir,
        val_pos,
        shard_pos,
        max_pos,
        exclude,
        val_stride,
    );
    {
        // Board-key exclusions (canonical boards+castle+ep): legacy v2 boards,
        // eval puzzle lines and EPD positions — canonical form, so color-swap
        // twins of eval positions are excluded too.
        let mut bk: HashSet<[u8; 66]> = HashSet::new();
        if let Some(v2p) = arg_flag(&args, "--exclude-v2") {
            for p in v2p.split(',') {
                if !p.trim().is_empty() {
                    bk.extend(exclusion_from_v2_boards(p.trim()));
                }
            }
        }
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
            println!("prep_v2_parquet: board-key exclusions = {}", bk.len());
            writer.set_exclude_boards(bk);
        }
    }
    let t0 = Instant::now();
    let mut rows_read = 0u64;
    let mut parse_none = 0u64;
    let mut done = false;
    let mut acc = FenAcc::default();

    macro_rules! process {
        ($cands:expr) => {
            if !$cands.is_empty() {
                let results: Vec<Option<(String, [u8; REC_V2])>> = $cands
                    .par_iter()
                    .map(|(fen, depth, pvs)| build_record_v2(fen, *depth, pvs, &prep_opts))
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
            let fen_col = batch
                .column_by_name("fen")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let line_col = batch
                .column_by_name("line")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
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
                let mut toks = line_col.value(r).split_whitespace();
                let first = toks.next().unwrap_or("").to_string();
                let second = toks.next().unwrap_or("").to_string();
                let pv = PvIn {
                    knodes: get_i64(knodes_col, r).unwrap_or(0),
                    cp: get_i64(cp_col, r),
                    mate: get_i64(mate_col, r),
                    first,
                    second,
                };
                if let Some(cand) = acc.push(
                    fen_col.value(r),
                    get_i64(depth_col, r).unwrap_or(0),
                    get_i64(knodes_col, r).unwrap_or(0),
                    pv,
                    min_depth,
                    min_pvs,
                ) {
                    candidates.push(cand);
                }
            }
            drop(batch);
            process!(candidates);
            let el = t0.elapsed().as_secs_f64();
            eprintln!(
                "prep_v2_parquet: rows={rows_read} val={} train={} skipped={} elapsed={el:.0}s rate={:.0} rows/s",
                writer.val_written,
                writer.train_written,
                parse_none + writer.skipped,
                rows_read as f64 / el.max(1e-9)
            );
            if done || (max_lines > 0 && rows_read >= max_lines) {
                break 'files;
            }
        }
    }
    if !done {
        let last = acc.take(min_depth, min_pvs);
        let cands: Vec<(String, i64, Vec<PvIn>)> = last.into_iter().collect();
        process!(cands);
    }
    println!(
        "prep_v2_parquet DONE val={} train={} skipped={} rows={rows_read}",
        writer.val_written,
        writer.train_written,
        parse_none + writer.skipped
    );
    writer.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pv() -> PvIn {
        PvIn {
            knodes: 0,
            cp: Some(10),
            mate: None,
            first: "e2e4".to_string(),
            second: String::new(),
        }
    }

    #[test]
    fn take_prefers_knodes_over_depth() {
        let mut acc = FenAcc::default();
        acc.fen = "FEN".to_string();
        acc.groups = vec![
            (30, 1_000, (0..8).map(|_| pv()).collect()),
            (28, 100_000_000, (0..8).map(|_| pv()).collect()),
        ];
        let (fen, depth, pvs) = acc.take(16, 3).unwrap();
        assert_eq!(fen, "FEN");
        assert_eq!(depth, 28);
        assert_eq!(pvs.len(), 8);
    }

    #[test]
    fn take_prefers_meeting_min_pvs() {
        let mut acc = FenAcc::default();
        acc.fen = "FEN".to_string();
        acc.groups = vec![
            (40, 999_999_999, (0..5).map(|_| pv()).collect()),
            (16, 1_000, (0..8).map(|_| pv()).collect()),
        ];
        let (_, depth, _) = acc.take(16, 8).unwrap();
        assert_eq!(depth, 16);
    }
}
