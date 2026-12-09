//! Track B prep (jsonl front-end): lichess_db_eval.jsonl(.zst) -> 121-byte
//! records via `linn::prep_common` (record format, mask semantics, writer).
//!
//! Usage:
//!   prep_pawn INPUT.jsonl.zst OUT_DIR [--puzzles puzzles.csv]
//!             [--exclude-epd wac.epd,blindspots.epd,mini.epd]
//!             [--max-pos 60000000] [--val-pos 200000] [--val-stride 0]
//!             [--shard-pos 2000000] [--min-depth 16] [--max-lines 0]
//!   INPUT "-" reads stdin (e.g. `curl -s ... | zstd -dc | prep_pawn - OUT`).
//!   For the HuggingFace parquet dump use `prep_pawn_parquet` instead.

use linn::prep_common::{arg_flag, build_record, exclusion_from_epd,
                        exclusion_from_puzzles, PrepOpts, PvIn, RecordWriter};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read};
use std::time::Instant;

fn parse_json_line(line: &str) -> Option<(String, i64, Vec<PvIn>)> {
    let d: Value = serde_json::from_str(line).ok()?;
    let fen = d.get("fen")?.as_str()?.to_string();
    let evals = d.get("evals")?.as_array()?;
    if evals.is_empty() {
        return None;
    }
    let ev = evals
        .iter()
        .max_by_key(|e| {
            (
                e.get("depth").and_then(Value::as_i64).unwrap_or(0),
                e.get("pvs").and_then(Value::as_array).map_or(0, |p| p.len()),
            )
        })?;
    let depth = ev.get("depth").and_then(Value::as_i64).unwrap_or(0);
    let knodes = ev.get("knodes").and_then(Value::as_i64).unwrap_or(0);
    let pvs_arr = ev.get("pvs")?.as_array()?;
    let pvs = pvs_arr
        .iter()
        .map(|pv| PvIn {
            knodes,
            cp: pv.get("cp").and_then(Value::as_i64),
            mate: pv.get("mate").and_then(Value::as_i64),
            first: pv
                .get("line")
                .and_then(Value::as_str)
                .unwrap_or("")
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_string(),
        })
        .collect();
    Some((fen, depth, pvs))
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
    let input = positional.first().cloned().unwrap_or_else(|| "-".into());
    let out_dir = positional.get(1).cloned().unwrap_or_else(|| "data/evals".into());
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
    println!("prep_pawn: exclusion keys = {} (pos_key placement+stm+castle)", exclude.len());

    let reader: Box<dyn Read + Send> = if input == "-" {
        Box::new(std::io::stdin())
    } else if input.ends_with(".zst") {
        Box::new(zstd::Decoder::new(std::fs::File::open(&input).unwrap()).unwrap())
    } else {
        Box::new(std::fs::File::open(&input).unwrap())
    };

    let mut writer = RecordWriter::with_val_stride(
        &out_dir, val_pos, shard_pos, max_pos, exclude, val_stride);
    let t0 = Instant::now();
    let mut lines_read = 0u64;
    let mut parse_none = 0u64;
    let mut done = false;
    let mut input_lines = BufReader::new(reader).lines();
    while !done {
        let mut chunk: Vec<String> = Vec::with_capacity(20_000);
        for _ in 0..20_000 {
            match input_lines.next() {
                Some(Ok(l)) => {
                    chunk.push(l);
                    if max_lines > 0 && (lines_read + chunk.len() as u64) >= max_lines {
                        break;
                    }
                }
                _ => break,
            }
        }
        if chunk.is_empty() {
            break;
        }
        lines_read += chunk.len() as u64;
        let results: Vec<Option<(String, [u8; linn::prep_common::REC])>> = chunk
            .par_iter()
            .map(|l| {
                let (fen, depth, pvs) = parse_json_line(l)?;
                build_record(&fen, depth, &pvs, &prep_opts)
            })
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
        println!(
            "prep_pawn: lines={lines_read} val={} train={} skipped={} elapsed={el:.0}s rate={:.0} lines/s",
            writer.val_written, writer.train_written,
            parse_none + writer.skipped,
            lines_read as f64 / el.max(1e-9)
        );
        if max_lines > 0 && lines_read >= max_lines {
            break;
        }
    }
    println!(
        "prep_pawn DONE val={} train={} skipped={} lines={lines_read}",
        writer.val_written, writer.train_written,
        parse_none + writer.skipped
    );
    writer.finish();
}
