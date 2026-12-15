//! Build shared decontaminated boards or dump Mode-C root-visit/Q distillation
//! shards (`DISTILL_REC_V1`, 640 bytes/row) from `REC_DT_V2` shards.
//!
//! Usage:
//!   dump_distill --mode boards --data <dir1,dir2> --holdout-index <idx.json> --out <base.bin> [--max-rows N]
//!   dump_distill --mode modec --net <teacher.bin> --data <dir1,dir2> --holdout-index <idx.json> \
//!                --out <modec.bin> [--nodes 64] [--workers 4] [--max-rows N] \
//!                [--min-err 0.0] [--only-disagree]
use cozy_chess::Board;
use linn::fast_search::{search_c, EvalCtx, SearchCOptions};
use linn::pawn_net::{Model, PawnNet};
use linn::prep_v2::{arg_flag, compute_aux_masks, move_to_q_idx, IDX_PAD, REC_V2};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::str::FromStr;
use std::time::{Instant, UNIX_EPOCH};

const K_DISTILL: usize = 64;
const DISTILL_REC: usize = 640;
const CP_PAD: i16 = -32768;

const FLAG_HAS_SF_HARD: u8 = 1 << 0;
const FLAG_HAS_SEARCH_Q: u8 = 1 << 1;
const FLAG_HAS_SEARCH_VISITS: u8 = 1 << 2;

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7E00;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    let round = ((mant >> 12) & 1) as u16;
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16).saturating_add(round)
}

fn board_from_canonical_rec(rec: &[u8; REC_V2]) -> Option<Board> {
    const TOK_CHARS: [char; 13] = ['.', 'P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
    let mut fen = String::with_capacity(96);
    for r in (0..8).rev() {
        let mut empty = 0u8;
        for f in 0..8 {
            let tk = rec[r * 8 + f] as usize;
            if tk >= TOK_CHARS.len() {
                return None;
            }
            if tk == 0 {
                empty += 1;
            } else {
                if empty > 0 {
                    fen.push((b'0' + empty) as char);
                    empty = 0;
                }
                fen.push(TOK_CHARS[tk]);
            }
        }
        if empty > 0 {
            fen.push((b'0' + empty) as char);
        }
        if r > 0 {
            fen.push('/');
        }
    }
    fen.push_str(" w ");
    let c = rec[150];
    let mut cs = String::new();
    if c & 1 != 0 { cs.push('K'); }
    if c & 2 != 0 { cs.push('Q'); }
    if c & 4 != 0 { cs.push('k'); }
    if c & 8 != 0 { cs.push('q'); }
    if cs.is_empty() { cs.push('-'); }
    fen.push_str(&cs);
    fen.push(' ');
    let ep = rec[151];
    if (1..=8).contains(&ep) {
        fen.push((b'a' + (ep - 1)) as char);
        fen.push('6');
    } else {
        fen.push('-');
    }
    fen.push_str(" 0 1");
    Board::from_str(&fen).ok()
}

fn load_holdout_exclusions(index_path: &str, train_files: &[String]) -> HashMap<String, HashSet<usize>> {
    let raw = fs::read_to_string(index_path)
        .unwrap_or_else(|e| panic!("read holdout index {index_path}: {e}"));
    let idx: Value = serde_json::from_str(&raw).expect("parse holdout JSON");
    assert_eq!(idx["version"].as_u64(), Some(1), "holdout index version != 1");
    let shards = idx["shards"].as_object().expect("shards map");
    let mut out = HashMap::new();
    for p in train_files {
        let canon = fs::canonicalize(p).unwrap().to_string_lossy().into_owned();
        let entry = shards.get(&canon)
            .unwrap_or_else(|| panic!("holdout index missing shard {canon}"));
        let meta = fs::metadata(p).unwrap();
        let ts = meta.modified().unwrap().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
        let sig = entry["signature"].as_array().unwrap();
        assert_eq!(sig[0].as_u64(), Some(meta.len()), "stale size for {p}");
        assert_eq!(sig[1].as_u64(), Some(ts), "stale mtime for {p}");
        let excl: HashSet<usize> = entry["exclude"].as_array().unwrap()
            .iter().map(|v| v.as_u64().unwrap() as usize).collect();
        out.insert(p.clone(), excl);
    }
    out
}

fn collect_train_files(data_spec: &str) -> Vec<String> {
    let mut files = Vec::new();
    for spec in data_spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let dir = spec.split('*').next().unwrap();
        let mut sub: Vec<String> = fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read dir {dir}: {e}"))
            .filter_map(|ent| {
                let ent = ent.ok()?;
                let name = ent.file_name().to_string_lossy().into_owned();
                if name.starts_with("train_") && name.ends_with(".bin") {
                    Some(ent.path().to_string_lossy().into_owned())
                } else {
                    None
                }
            })
            .collect();
        sub.sort();
        files.extend(sub);
    }
    assert!(!files.is_empty(), "no train_*.bin shards found in {data_spec}");
    files
}

fn write_distill_rec(
    out: &mut [u8; DISTILL_REC],
    rec_v2: &[u8; REC_V2],
    masks: [u64; 4],
    n_legal: usize,
    n_stored: usize,
    n_visited: usize,
    flags: u8,
    move_idx: &[u16; K_DISTILL],
    teacher_prob: &[f32; K_DISTILL],
    teacher_q_wp: &[f32; K_DISTILL],
    visit_count: &[u16; K_DISTILL],
    teacher_wdl: [f32; 3],
    teacher_wp_sf: f32,
    retained_mass: f32,
) {
    out.fill(0);
    out[0..64].copy_from_slice(&rec_v2[0..64]);
    for (i, m) in masks.iter().enumerate() {
        out[64 + 8 * i..72 + 8 * i].copy_from_slice(&m.to_le_bytes());
    }
    out[96..100].copy_from_slice(&rec_v2[150..154]);
    out[100] = n_legal.min(255) as u8;
    out[101] = n_stored as u8;
    out[102] = n_visited as u8;
    out[103] = flags;
    for i in 0..K_DISTILL {
        out[104 + 2 * i..106 + 2 * i].copy_from_slice(&move_idx[i].to_le_bytes());
        out[232 + 2 * i..234 + 2 * i].copy_from_slice(&f32_to_f16_bits(teacher_prob[i]).to_le_bytes());
        out[360 + 2 * i..362 + 2 * i].copy_from_slice(&f32_to_f16_bits(teacher_q_wp[i]).to_le_bytes());
        out[488 + 2 * i..490 + 2 * i].copy_from_slice(&visit_count[i].to_le_bytes());
    }
    for i in 0..3 {
        out[616 + 4 * i..620 + 4 * i].copy_from_slice(&teacher_wdl[i].to_le_bytes());
    }
    out[628..632].copy_from_slice(&teacher_wp_sf.to_le_bytes());
    out[632..636].copy_from_slice(&retained_mass.to_le_bytes());
    let v_cp = i16::from_le_bytes(rec_v2[144..146].try_into().unwrap());
    let num_pvs = rec_v2[156];
    let best_idx = if num_pvs >= 1 {
        u16::from_le_bytes(rec_v2[96..98].try_into().unwrap())
    } else {
        IDX_PAD
    };
    out[636..638].copy_from_slice(&v_cp.to_le_bytes());
    out[638..640].copy_from_slice(&best_idx.to_le_bytes());
}

fn softmax_probs(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for v in &mut exps {
        *v /= sum;
    }
    exps
}

fn entropy(probs: &[f32]) -> f32 {
    let mut h = 0.0f32;
    for &p in probs {
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    h
}

fn process_modec_row(
    rec: &[u8; REC_V2],
    pn: &PawnNet,
    ctx: &mut EvalCtx,
    opts: &SearchCOptions,
    min_err: f32,
    only_disagree: bool,
    q_temp: f32,
) -> Option<([u8; DISTILL_REC], usize, f32, f32, f32)> {
    let board = board_from_canonical_rec(rec)?;
    let mut legal = Vec::with_capacity(48);
    board.generate_moves(|ms| {
        legal.extend(ms);
        false
    });
    if legal.len() < 2 {
        return None;
    }

    let fwd = pn.forward_raw(&board);
    if min_err > 0.0 && fwd.err_hat < min_err {
        return None;
    }
    let logits = pn.legal_logits(&fwd, &board, &legal);
    let fwd_probs = softmax_probs(&logits);
    if only_disagree {
        let num_pvs = rec[156];
        if num_pvs >= 1 {
            let sf_best = u16::from_le_bytes(rec[96..98].try_into().unwrap());
            let top_i = fwd_probs.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
            if move_to_q_idx(&legal[top_i], &board, false) == sf_best {
                return None;
            }
        }
    }

    ctx.c_tree = None;
    ctx.hist_snapshot = None;
    let (_chosen, _st) = search_c(ctx, None, &board, opts);
    let Some(tree) = ctx.c_tree.take() else {
        return None;
    };
    let (root_wp, edges) = tree.root_edge_dump(opts);
    assert!((0.0..=1.0).contains(&root_wp), "root_wp={root_wp} out of [0,1]");

    let mut edge_map: HashMap<u16, (u32, f32)> = HashMap::with_capacity(edges.len());
    for (mv, visits, q, _prior) in edges {
        if visits > 0 {
            assert!((0.0..=1.0).contains(&q) && q.is_finite(), "visited q={q} out of [0,1]");
        }
        edge_map.insert(move_to_q_idx(&mv, &board, false), (visits, q));
    }

    let fwd_q_wps = pn.legal_q_wps(&fwd, &board, &legal);
    struct RowItem {
        idx: u16,
        f_prob: f32,
        q_wp: f32,
        visits: u16,
    }
    let mut items: Vec<RowItem> = legal.iter().enumerate().map(|(i, mv)| {
        let qi = move_to_q_idx(mv, &board, false);
        let (v, q) = edge_map.get(&qi).copied().unwrap_or((0, f32::NAN));
        let q_out = if v > 0 {
            q
        } else {
            let _ = &fwd_q_wps;
            f32::NAN // unvisited edge has no search-backed Q sample (v5 §16.2)
        };
        RowItem {
            idx: qi,
            f_prob: fwd_probs[i],
            q_wp: q_out,
            visits: v.min(u16::MAX as u32) as u16,
        }
    }).collect();
    // Keep visited moves first (sorted by visits desc, then forward prob desc) so truncation never drops visited moves.
    items.sort_by(|a, b| {
        b.visits.cmp(&a.visits).then_with(|| b.f_prob.total_cmp(&a.f_prob))
    });
    let n_legal = items.len();
    let n_stored = n_legal.min(K_DISTILL);

    let mut move_idx = [IDX_PAD; K_DISTILL];
    let mut teacher_prob = [0.0f32; K_DISTILL];
    let mut teacher_q_wp = [f32::NAN; K_DISTILL];
    let mut visit_count = [0u16; K_DISTILL];
    let mut retained = 0.0f32;
    let mut n_visited = 0usize;
    let mut vis_v = Vec::new();
    let mut vis_q = Vec::new();
    let mut vis_fwd = Vec::new();
    for (k, it) in items.iter().take(n_stored).enumerate() {
        move_idx[k] = it.idx;
        teacher_prob[k] = it.f_prob;
        teacher_q_wp[k] = it.q_wp;
        visit_count[k] = it.visits;
        retained += it.f_prob;
        if it.visits > 0 {
            n_visited += 1;
            vis_v.push(it.visits as f32);
            vis_q.push(it.q_wp / q_temp);
            vis_fwd.push(it.f_prob);
        }
    }
    let (h_vis, h_sq, h_fwd) = if n_visited >= 2 {
        let v_sum: f32 = vis_v.iter().sum();
        let vp: Vec<f32> = vis_v.iter().map(|&x| x / v_sum).collect();
        let sqp = softmax_probs(&vis_q);
        let f_sum: f32 = vis_fwd.iter().sum::<f32>().max(1e-12);
        let fp: Vec<f32> = vis_fwd.iter().map(|&x| x / f_sum).collect();
        (entropy(&vp), entropy(&sqp), entropy(&fp))
    } else {
        (0.0, 0.0, 0.0)
    };

    let masks = compute_aux_masks(&board, false);
    let mut flags = FLAG_HAS_SEARCH_Q | FLAG_HAS_SEARCH_VISITS;
    let sf_v_cp = i16::from_le_bytes(rec[144..146].try_into().unwrap());
    if sf_v_cp > CP_PAD {
        flags |= FLAG_HAS_SF_HARD;
    }
    let teacher_wdl = [root_wp, 0.0, 1.0 - root_wp];
    let mut out = [0u8; DISTILL_REC];
    write_distill_rec(
        &mut out, rec, masks, n_legal, n_stored, n_visited, flags,
        &move_idx, &teacher_prob, &teacher_q_wp, &visit_count,
        teacher_wdl, root_wp, retained.min(1.0),
    );
    Some((out, n_visited, h_vis, h_sq, h_fwd))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = arg_flag(&args, "--mode").unwrap_or_else(|| "modec".to_string());
    let data = arg_flag(&args, "--data").expect("missing --data");
    let out_path = arg_flag(&args, "--out").expect("missing --out");
    let holdout_idx = arg_flag(&args, "--holdout-index");
    let max_rows: usize = arg_flag(&args, "--max-rows").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let workers: usize = arg_flag(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(4);
    let nodes: usize = arg_flag(&args, "--nodes").and_then(|s| s.parse().ok()).unwrap_or(64);
    let min_err: f32 = arg_flag(&args, "--min-err").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let q_temp: f32 = arg_flag(&args, "--q-temp").and_then(|s| s.parse().ok()).unwrap_or(0.05);
    let only_disagree = args.iter().any(|a| a == "--only-disagree");

    let train_files = collect_train_files(&data);
    let excluded = holdout_idx
        .as_deref()
        .map(|p| load_holdout_exclusions(p, &train_files))
        .unwrap_or_default();

    let mut rows: Vec<[u8; REC_V2]> = Vec::new();
    for path in &train_files {
        let excl = excluded.get(path);
        let len = fs::metadata(path).unwrap().len() as usize;
        assert_eq!(len % REC_V2, 0, "bad shard size {path}");
        let n = len / REC_V2;
        let mut rdr = BufReader::with_capacity(1 << 20, File::open(path).unwrap());
        let mut buf = [0u8; REC_V2];
        for i in 0..n {
            rdr.read_exact(&mut buf).unwrap();
            if excl.map_or(false, |s| s.contains(&i)) {
                continue;
            }
            rows.push(buf);
            if rows.len() >= max_rows {
                break;
            }
        }
        if rows.len() >= max_rows {
            break;
        }
    }
    eprintln!("loaded {} retained rows from {} shards", rows.len(), train_files.len());

    let t0 = Instant::now();
    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).unwrap();
        }
    }
    let mut writer = BufWriter::with_capacity(1 << 20, File::create(&out_path).unwrap());

    if mode == "boards" {
        let mut written = 0usize;
        for rec in &rows {
            let Some(board) = board_from_canonical_rec(rec) else { continue };
            let mut legal = Vec::with_capacity(48);
            board.generate_moves(|ms| {
                legal.extend(ms);
                false
            });
            if legal.is_empty() {
                continue;
            }
            let n_legal = legal.len();
            let n_stored = n_legal.min(K_DISTILL);
            let mut move_idx = [IDX_PAD; K_DISTILL];
            for (k, mv) in legal.iter().take(n_stored).enumerate() {
                move_idx[k] = move_to_q_idx(mv, &board, false);
            }
            let masks = compute_aux_masks(&board, false);
            let sf_v_cp = i16::from_le_bytes(rec[144..146].try_into().unwrap());
            let flags = if sf_v_cp > CP_PAD { FLAG_HAS_SF_HARD } else { 0 };
            let mut out = [0u8; DISTILL_REC];
            write_distill_rec(
                &mut out, rec, masks, n_legal, n_stored, 0, flags,
                &move_idx, &[0.0; K_DISTILL], &[f32::NAN; K_DISTILL], &[0; K_DISTILL],
                [0.0; 3], 0.5, 1.0,
            );
            writer.write_all(&out).unwrap();
            written += 1;
        }
        writer.flush().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("boards mode: wrote {written} rows in {dt:.2}s ({:.0} pos/s)", written as f64 / dt.max(1e-6));
        return;
    }

    assert_eq!(mode, "modec", "unknown --mode {mode} (want boards|modec)");
    let net_path = arg_flag(&args, "--net").expect("missing --net for modec");
    let Model::Pawn(pn) = Model::load(&net_path).expect("load teacher net") else {
        panic!("expected PAWN teacher net");
    };
    let mut opts = SearchCOptions::default();
    opts.budget_nn = nodes;
    opts.use_reuse = true;
    opts.smooth_tm = false;

    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let chunk_sz = 256usize;
    let mut written = 0usize;
    let mut ge2_vis = 0usize;
    let mut sum_vis = 0usize;
    let (mut sum_hv, mut sum_hq, mut sum_hf) = (0.0f64, 0.0f64, 0.0f64);

    for chunk in rows.chunks(chunk_sz * workers) {
        let res: Vec<Option<([u8; DISTILL_REC], usize, f32, f32, f32)>> = pool.install(|| {
            chunk.par_chunks(chunk_sz).flat_map(|sub| {
                let mut ctx = EvalCtx::new(&pn, 1 << 14);
                sub.iter().map(|rec| {
                    process_modec_row(rec, &pn, &mut ctx, &opts, min_err, only_disagree, q_temp)
                }).collect::<Vec<_>>()
            }).collect()
        });
        for item in res.into_iter().flatten() {
            let (buf, n_vis, hv, hq, hf) = item;
            writer.write_all(&buf).unwrap();
            written += 1;
            sum_vis += n_vis;
            if n_vis >= 2 {
                ge2_vis += 1;
                sum_hv += hv as f64;
                sum_hq += hq as f64;
                sum_hf += hf as f64;
            }
        }
    }
    writer.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let n_ge2 = ge2_vis.max(1) as f64;
    let meta = json!({
        "mode": "modec",
        "net": fs::canonicalize(&net_path).unwrap().to_string_lossy(),
        "nodes": nodes,
        "q_temp": q_temp,
        "min_err": min_err,
        "only_disagree": only_disagree,
        "holdout_index": holdout_idx,
        "scanned": rows.len(),
        "written": written,
        "ge2_visited": ge2_vis,
        "mean_visited_moves": sum_vis as f64 / written.max(1) as f64,
        "mean_entropy_visit_prop": sum_hv / n_ge2,
        "mean_entropy_search_q": sum_hq / n_ge2,
        "mean_entropy_forward_same_support": sum_hf / n_ge2,
        "elapsed_s": dt,
        "pos_per_s": written as f64 / dt.max(1e-6),
    });
    fs::write(format!("{out_path}.meta.json"), meta.to_string()).unwrap();
    eprintln!(
        "modec dump: wrote {written}/{} rows in {dt:.1}s ({:.1} pos/s), >=2vis={ge2_vis} ({:.1}%), \
         mean_vis={:.2}, H(vis)={:.3} H(q@{q_temp})={:.3} H(fwd)={:.3}",
        rows.len(),
        written as f64 / dt.max(1e-6),
        100.0 * ge2_vis as f64 / written.max(1) as f64,
        sum_vis as f64 / written.max(1) as f64,
        sum_hv / n_ge2,
        sum_hq / n_ge2,
        sum_hf / n_ge2,
    );
}
