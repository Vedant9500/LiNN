//! Convert DeepMind `searchless_chess` `action_value*.bag` shards into
//! 160-byte `REC_DT_V2` shards (`linn::prep_v2`), decontaminated against
//! `test/action_value_data.bag`, `puzzles.csv`, and EPD suites.
//!
//! Records in a train `.bag` shard are shuffled `(fen, move, win_prob)`
//! samples (mostly one move per FEN), so rows MUST be grouped by FEN before
//! calling `build_chessbench_record_v2` — emitting one record per line was
//! the v3 bug that silently produced 100% `num_pvs=0` / `v_cp=CP_PAD` rows.
//! Grouping is sort-based over all inputs held in memory (~3.5 GB transient
//! for one 16.7M-record shard; use one input file at a time).
//! Groups with `< --min-moves` scored moves (default 2) are skipped: a
//! singleton row carries no policy/value supervision in `REC_DT_V2`.
//!
//! Usage:
//!   prep_v2_bag FILE.bag [FILE.bag ...] OUT_DIR
//!               [--exclude-bag test_action_value.bag]
//!               [--puzzles puzzles.csv[,puzzles2.csv]] [--exclude-epd a.epd,b.epd]
//!               [--max-pos 20000000] [--val-pos 0] [--shard-pos 2000000] [--min-moves 2]

use linn::prep_v2::{
    arg_flag, bag_record_ranges, build_chessbench_record_v2, decode_bag_action_value,
    exclusion_from_bag, exclusion_from_epd, exclusion_from_puzzles_list, RecordWriterV2,
};
use std::collections::HashSet;
use std::time::Instant;

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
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
    println!("prep_v2_bag: exclusion keys = {}", exclude.len());

    let t0 = Instant::now();
    // Decode every record as (fnv(fen), fen, move, win_prob), then sort-group.
    let mut records: Vec<(u64, String, String, f64)> = Vec::new();
    let mut parse_none = 0u64;
    for input in &inputs {
        let bytes = std::fs::read(input).unwrap_or_else(|e| panic!("read {input}: {e}"));
        let ranges = bag_record_ranges(&bytes).unwrap_or_else(|e| panic!("bag {input}: {e}"));
        records.reserve(ranges.len());
        for &(s, e) in &ranges {
            match decode_bag_action_value(&bytes[s..e]) {
                Some((fen, mv, wp)) => records.push((fnv1a(fen), fen.to_string(), mv.to_string(), wp)),
                None => parse_none += 1,
            }
        }
        eprintln!(
            "prep_v2_bag: decoded {} records from {input} (parse_none={parse_none}) in {:.0}s",
            records.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    records.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    println!(
        "prep_v2_bag: sorted {} records in {:.0}s; grouping...",
        records.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut writer = RecordWriterV2::with_val_stride(&out_dir, val_pos, shard_pos, max_pos, exclude, 0);
    let mut groups_total = 0u64;
    let mut groups_emitted = 0u64;
    let mut groups_skipped_small = 0u64;
    let mut done = false;
    let mut i = 0usize;
    while i < records.len() && !done {
        let mut j = i + 1;
        while j < records.len() && records[j].0 == records[i].0 && records[j].1 == records[i].1 {
            j += 1;
        }
        groups_total += 1;
        let group = &records[i..j];
        if group.len() >= min_moves {
            let moves: Vec<(String, f64)> =
                group.iter().map(|r| (r.2.clone(), r.3)).collect();
            if let Some((key, rec)) = build_chessbench_record_v2(&group[0].1, &moves) {
                groups_emitted += 1;
                done = writer.write(&key, &rec);
            } else {
                parse_none += 1;
            }
        } else {
            groups_skipped_small += 1;
        }
        i = j;
    }
    println!(
        "prep_v2_bag DONE val={} train={} skipped={} groups={groups_total} emitted={groups_emitted} small<{min_moves}={groups_skipped_small} parse_none={parse_none} elapsed={:.0}s",
        writer.val_written,
        writer.train_written,
        parse_none + writer.skipped,
        t0.elapsed().as_secs_f64()
    );
    writer.finish();
}
