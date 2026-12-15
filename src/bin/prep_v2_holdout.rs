//! Build a sparse exclusion index for an existing mix of REC_V2 shards.
//! See docs/v5-tactical-geometry-2026-12-15.md for the v5 invocation.
use linn::prep_v2::{
    arg_flag, exclusion_from_bag_canonical, exclusion_from_epd_canonical,
    exclusion_from_puzzles_canonical, exclusion_from_v2_boards, include_mirrors, record_key,
    REC_V2,
};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

fn signature(path: &Path) -> Value {
    let m = fs::metadata(path).unwrap();
    let ts = m.modified().unwrap().duration_since(UNIX_EPOCH).unwrap();
    json!([m.len(), ts.as_nanos() as u64])
}

fn excluded_rows(path: &Path, keys: &HashSet<[u8; 66]>) -> Value {
    let stamp = signature(path);
    let size = stamp[0].as_u64().unwrap();
    assert!(size > 0 && size % REC_V2 as u64 == 0, "bad shard {path:?}");
    let mut file = BufReader::with_capacity(1 << 20, File::open(path).unwrap());
    let mut drop_rows = Vec::new();
    let mut row = [0u8; REC_V2];
    for i in 0..size / REC_V2 as u64 {
        file.read_exact(&mut row).unwrap();
        if keys.contains(&record_key(&row)) {
            drop_rows.push(i);
        }
    }
    assert_eq!(stamp, signature(path), "shard changed during scan {path:?}");
    json!({"signature": stamp, "exclude": drop_rows})
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let required = |flag| {
        arg_flag(&args, flag)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| panic!("missing {flag}"))
    };
    let out = PathBuf::from(required("--out"));
    assert!(!out.exists(), "choose a new index path: {out:?}");
    let mut inputs = json!({});
    let mut keys = HashSet::new();
    let mut dirs = Vec::new();
    let mut add = |path: &Path, read: fn(&str) -> HashSet<[u8; 66]>| {
        let path = path
            .canonicalize()
            .unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let name = path.to_str().unwrap();
        let stamp = signature(&path);
        let records = read(name);
        assert!(!records.is_empty(), "empty holdout {name}");
        assert_eq!(
            stamp,
            signature(&path),
            "holdout changed during scan {name}"
        );
        println!("{} keys from {name}", records.len());
        inputs[name] = stamp;
        keys.extend(records);
    };
    for path in required("--puzzles").split(',') {
        add(Path::new(path), exclusion_from_puzzles_canonical);
    }
    add(Path::new(&required("--epd")), exclusion_from_epd_canonical);
    add(Path::new(&required("--bag")), exclusion_from_bag_canonical);
    // Collect *all* validation keys before reading the first training row.
    for spec in required("--data").split(',') {
        let dir = Path::new(spec.split('*').next().unwrap())
            .canonicalize()
            .unwrap();
        add(&dir.join("val.bin"), exclusion_from_v2_boards);
        dirs.push(dir);
    }
    include_mirrors(&mut keys);
    println!(
        "{} distinct holdout keys including eligible mirrors",
        keys.len()
    );
    let mut shards = json!({});
    for dir in dirs {
        let mut rows = 0;
        let mut removed = 0;
        for entry in fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let name = name.to_str().unwrap();
            if !name.starts_with("train_") || !name.ends_with(".bin") {
                continue;
            }
            let path = entry.path().canonicalize().unwrap();
            let info = excluded_rows(&path, &keys);
            rows += info["signature"][0].as_u64().unwrap() / REC_V2 as u64;
            removed += info["exclude"].as_array().unwrap().len();
            shards[path.to_str().unwrap()] = info;
        }
        assert!(rows > 0, "no shards in {dir:?}");
        println!("{dir:?}: excluding {removed} / {rows} rows");
    }
    let index = json!({"version": 1, "holdouts": inputs, "shards": shards});
    let mut file = File::create_new(&out).unwrap();
    file.write_all(index.to_string().as_bytes()).unwrap();
    file.sync_all().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use linn::prep_v2::{exclusion_from_puzzles, mirror_key};

    #[test]
    fn scan_excludes_start_and_solution_mirrors_but_respects_rights() {
        let tmp = std::env::temp_dir().join(format!("linn-holdout-{}", std::process::id()));
        fs::create_dir(&tmp).unwrap();
        let csv = tmp.join("puzzles.csv");
        fs::write(
            &csv,
            "PuzzleId,Rating,PGN,Solution,FEN,Moves\n\
             x,1000,\"a,b\",-,8/8/2p5/p1k5/Pp2K3/1P6/2P5/8 w - - 0 63,e4d3\n",
        )
        .unwrap();
        let path = csv.to_str().unwrap();
        let mut keys = exclusion_from_puzzles_canonical(path);
        assert_eq!(keys.len(), 2);
        assert_eq!(exclusion_from_puzzles(path).len(), 2);
        let shard = tmp.join("train_00000.bin");
        let mut file = File::create_new(&shard).unwrap();
        for &key in &keys {
            for k in [key, mirror_key(key).unwrap()] {
                let mut row = [0; REC_V2];
                row[..64].copy_from_slice(&k[..64]);
                file.write_all(&row).unwrap();
                row[150] = 1;
                file.write_all(&row).unwrap();
            }
        }
        drop(file);
        include_mirrors(&mut keys);
        let scan = excluded_rows(&shard, &keys);
        assert_eq!(scan["exclude"], json!([0, 2, 4, 6]));
        fs::remove_dir_all(tmp).unwrap();
    }
}
