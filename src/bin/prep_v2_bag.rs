//! Convert DeepMind `searchless_chess` `action_value*.bag` shards into
//! 160-byte `REC_DT_V2` shards (`linn::prep_v2`), decontaminated against
//! `test/action_value_data.bag`, `puzzles.csv`, and EPD suites.
//!
//! Usage:
//!   prep_v2_bag FILE.bag [FILE.bag ...] OUT_DIR
//!               [--exclude-bag test_action_value.bag]
//!               [--puzzles puzzles.csv] [--exclude-epd a.epd,b.epd]
//!               [--max-pos 20000000] [--val-pos 0] [--shard-pos 2000000]

use linn::prep_v2::{
    arg_flag, bag_record_ranges, build_chessbench_record_v2, decode_bag_action_value,
    exclusion_from_bag, exclusion_from_epd, exclusion_from_puzzles, RecordWriterV2, REC_V2,
};
use rayon::prelude::*;
use std::collections::HashSet;
use std::time::Instant;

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
        eprintln!("usage: prep_v2_bag FILE.bag [...] OUT_DIR [--flags]");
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
    if let Some(list) = arg_flag(&args, "--exclude-bag") {
        for p in list.split(',') {
            if !p.is_empty() {
                exclude.extend(exclusion_from_bag(p.trim()));
            }
        }
    }
    println!("prep_v2_bag: exclusion keys = {}", exclude.len());

    let mut writer = RecordWriterV2::with_val_stride(&out_dir, val_pos, shard_pos, max_pos, exclude, 0);
    let t0 = Instant::now();
    let mut total_read = 0u64;
    let mut parse_none = 0u64;
    let mut done = false;

    for input in &inputs {
        if done {
            break;
        }
        let bytes = std::fs::read(input).unwrap_or_else(|e| panic!("read {input}: {e}"));
        let ranges = bag_record_ranges(&bytes).unwrap_or_else(|e| panic!("bag {input}: {e}"));
        let chunk_sz = 131_072usize;
        for chunk in ranges.chunks(chunk_sz) {
            total_read += chunk.len() as u64;
            let recs: Vec<Option<(String, [u8; REC_V2])>> = chunk
                .par_iter()
                .map(|&(s, e)| {
                    let (fen, mv, wp) = decode_bag_action_value(&bytes[s..e])?;
                    build_chessbench_record_v2(fen, &[(mv.to_string(), wp)])
                })
                .collect();
            for r in recs {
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
                "prep_v2_bag: read={total_read} train={} skipped={} elapsed={el:.0}s rate={:.0} rec/s",
                writer.train_written,
                parse_none + writer.skipped,
                total_read as f64 / el.max(1e-9),
            );
            if done {
                break;
            }
        }
    }
    println!(
        "prep_v2_bag DONE val={} train={} skipped={} read={total_read}",
        writer.val_written,
        writer.train_written,
        parse_none + writer.skipped
    );
    writer.finish();
}
