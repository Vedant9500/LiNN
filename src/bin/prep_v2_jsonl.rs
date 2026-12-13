//! Convert history-aware engine self-play / blunder-mined JSONL records into
//! 160-byte `REC_DT_V2` shards via `linn::prep_v2::build_game_record_v2`.
//!
//! Input JSONL line schema:
//!   {"fen": "...", "pvs": [{"first": "e2e4", "second": "e7e5", "cp": 25, "mate": null}],
//!    "hard_negs": [["g2g4", -300]], "wdl_game": 2, "plies_left": 44,
//!    "rep_state": 0, "source_id": 2}
//! Note: `pvs[].cp` / `mate` are White-relative (matching Lichess/SF UCI);
//!       `hard_negs[][1]` is STM-relative cp_i16.

use linn::prep_v2::{
    arg_flag, build_game_record_v2, exclusion_from_bag, exclusion_from_epd,
    exclusion_from_epd_canonical, exclusion_from_puzzles_canonical, exclusion_from_puzzles_list,
    PvIn, RecordWriterV2,
};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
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
        eprintln!("usage: prep_v2_jsonl IN.jsonl [...] OUT_DIR [--flags]");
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
            println!("prep_v2_jsonl: board-key exclusions = {}", bk.len());
            writer.set_exclude_boards(bk);
        }
    }
    let t0 = Instant::now();
    let mut read = 0u64;
    let mut bad = 0u64;

    'files: for inp in &inputs {
        let f = File::open(inp).unwrap_or_else(|e| panic!("open {inp}: {e}"));
        for line in BufReader::new(f).lines().flatten() {
            if line.trim().is_empty() {
                continue;
            }
            read += 1;
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                bad += 1;
                continue;
            };
            let Some(fen) = v.get("fen").and_then(|x| x.as_str()) else {
                bad += 1;
                continue;
            };
            let mut pvs = Vec::new();
            if let Some(arr) = v.get("pvs").and_then(|x| x.as_array()) {
                for p in arr {
                    let first = p.get("first").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let second = p.get("second").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let cp = p.get("cp").and_then(|x| x.as_i64());
                    let mate = p.get("mate").and_then(|x| x.as_i64());
                    pvs.push(PvIn { knodes: 0, cp, mate, first, second });
                }
            }
            let mut negs: Vec<(String, i16)> = Vec::new();
            if let Some(arr) = v.get("hard_negs").and_then(|x| x.as_array()) {
                for n in arr {
                    if let Some(pair) = n.as_array() {
                        if pair.len() >= 2 {
                            if let (Some(u), Some(c)) = (pair[0].as_str(), pair[1].as_i64()) {
                                negs.push((u.to_string(), c.clamp(-30000, 30000) as i16));
                            }
                        }
                    }
                }
            }
            let wdl_game = v.get("wdl_game").and_then(|x| x.as_u64()).unwrap_or(255).min(255) as u8;
            let plies_left = v.get("plies_left").and_then(|x| x.as_u64()).unwrap_or(255).min(255) as u8;
            let rep_state = v.get("rep_state").and_then(|x| x.as_u64()).unwrap_or(0).min(255) as u8;
            let source_id = v.get("source_id").and_then(|x| x.as_u64()).unwrap_or(2).min(255) as u8;

            match build_game_record_v2(fen, &pvs, &negs, wdl_game, plies_left, rep_state, source_id) {
                Some((key, rec)) => {
                    if writer.write(&key, &rec) {
                        break 'files;
                    }
                }
                None => bad += 1,
            }
        }
    }
    println!(
        "prep_v2_jsonl DONE val={} train={} skipped={} bad={bad} read={read} elapsed={:.1}s",
        writer.val_written, writer.train_written, writer.skipped, t0.elapsed().as_secs_f64()
    );
    writer.finish();
}
