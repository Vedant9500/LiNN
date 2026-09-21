//! P2d node-parity calibration: which P2 config matches P1-parity(d3) nodes?
//!
//! Fixed position set: 5 hand openings (same FENs as `sparring.rs`) + 10
//! seeded 6-ply book positions (same LCG, default seed 12648430). For each
//! position, one search per config (fresh TT per P2 search, no TT for P1),
//! all at the same depth (default 3). Candidates in order:
//!   (a) `full` = P2-full(d3),
//!   (b) `lmr-plus1` = P2-full(d3) with LMR reduction +1,
//!   (c) `nmp-off` = P2 with NMP off.
//! The recommendation is the first candidate whose mean nodes/move is within
//! +/-10% of the P1-parity baseline (deterministic: fixed seed, fresh TT per
//! search, no time control). Prints the table, ratios, and a
//! `RECOMMENDATION: <name>` line (mirrored by `--p2-config` in `sparring.rs`).

use std::collections::HashSet;
use std::str::FromStr;

use cozy_chess::{Board, Color, Piece};

use ab_proto::search::{SearchFlags, node_count, search_p2};
use ab_proto::tt::TranspositionTable;

const HAND_OPENINGS: [(&str, &str); 5] = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("sicilian", "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"),
    ("ruy", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("french", "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6 0 3"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, modulo: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % modulo
    }
}

fn legal_moves(board: &Board) -> Vec<cozy_chess::Move> {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    legal
}

fn insufficient_material(b: &Board) -> bool {
    for c in [Color::White, Color::Black] {
        for p in [Piece::Pawn, Piece::Rook, Piece::Queen] {
            if !b.colored_pieces(c, p).is_empty() {
                return false;
            }
        }
    }
    [Color::White, Color::Black]
        .iter()
        .map(|&c| b.colored_pieces(c, Piece::Knight).len() + b.colored_pieces(c, Piece::Bishop).len())
        .sum::<u32>()
        <= 1
}

/// Same seeded book as `sparring.rs`: `count` unique non-terminal positions
/// after `plies` pseudo-random legal plies from startpos.
fn gen_openings(seed: u64, count: usize, plies: u32) -> Vec<(String, Board)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut rng = Lcg(seed);
    let mut guard = 0u64;
    while out.len() < count && guard < 100_000 {
        guard += 1;
        let mut b = Board::default();
        let mut ok = true;
        for _ in 0..plies {
            let legal = legal_moves(&b);
            if legal.is_empty() {
                ok = false;
                break;
            }
            let m = legal[rng.next(legal.len())];
            b.play_unchecked(m);
        }
        if !ok || legal_moves(&b).is_empty() || insufficient_material(&b) {
            continue;
        }
        if seen.insert(b.hash()) {
            let n = out.len();
            out.push((format!("book-{n}"), b));
        }
    }
    assert_eq!(out.len(), count, "book generation failed to converge");
    out
}

fn positions(seed: u64, book_count: usize, book_plies: u32) -> Vec<(String, Board)> {
    let mut pos: Vec<(String, Board)> = HAND_OPENINGS
        .iter()
        .map(|(n, f)| (n.to_string(), Board::from_str(f).unwrap()))
        .collect();
    pos.extend(gen_openings(seed, book_count, book_plies));
    pos
}

/// Nodes for one search at `depth` under `flags` (fresh TT iff `use_tt`;
/// P1-parity passes None). Deterministic: no clock, fixed ordering.
fn measure(board: &Board, depth: u32, flags: SearchFlags) -> u64 {
    if flags.use_tt {
        let mut tt = TranspositionTable::with_default_size();
        let _ = search_p2(board, depth, flags, Some(&mut tt));
    } else {
        let _ = search_p2(board, depth, flags, None);
    }
    node_count()
}

fn candidates() -> Vec<(&'static str, SearchFlags)> {
    vec![
        ("full", SearchFlags::p2_full()),
        ("lmr-plus1", SearchFlags::p2_full_lmr_plus1()),
        ("nmp-off", SearchFlags::p2_nmp_off()),
        ("no-tt", SearchFlags::p2_no_tt()),
    ]
}

/// Mean nodes per candidate over `pos` + ratios vs the P1 baseline mean.
/// Returns `(baseline_mean, [(name, mean, ratio)])` in candidate order.
/// Used by the determinism test; `main` recomputes the same summary inline
/// (it also prints the per-position table).
#[allow(dead_code)]
fn calibrate_on(pos: &[(String, Board)], depth: u32) -> (f64, Vec<(&'static str, f64, f64)>) {
    let base: Vec<u64> = pos
        .iter()
        .map(|(_, b)| measure(b, depth, SearchFlags::p1_parity()))
        .collect();
    let base_mean = base.iter().sum::<u64>() as f64 / base.len() as f64;
    let mut rows = Vec::new();
    for (name, flags) in candidates() {
        let ns: Vec<u64> = pos.iter().map(|(_, b)| measure(b, depth, flags)).collect();
        let mean = ns.iter().sum::<u64>() as f64 / ns.len() as f64;
        rows.push((name, mean, mean / base_mean));
    }
    (base_mean, rows)
}

/// First candidate within +/-10% of parity (ratio in [0.9, 1.1]); `None` if
/// none qualifies. Caller falls back to reporting the closest.
fn pick_winner(rows: &[(&'static str, f64, f64)]) -> Option<&'static str> {
    rows.iter().find(|(_, _, r)| (r - 1.0).abs() <= 0.10).map(|(n, _, _)| *n)
}

fn arg_val(args: &[String], name: &str, default: &str) -> String {
    let flag = format!("--{name}");
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = arg_val(&args, "seed", "12648430").parse().expect("--seed S");
    let book_count: usize = arg_val(&args, "book-count", "10").parse().expect("--book-count N");
    let book_plies: u32 = arg_val(&args, "book-plies", "6").parse().expect("--book-plies K");
    let depth: u32 = arg_val(&args, "depth", "3").parse().expect("--depth D");

    let pos = positions(seed, book_count, book_plies);
    println!(
        "calibrate: P1-parity(d{depth}) baseline vs P2 candidates, {} positions (5 hand + {book_count} book-6ply), seed {seed}",
        pos.len()
    );
    // Per-position table (baseline + each candidate).
    let mut base_sum = 0u64;
    let mut cand_sums = vec![0u64; candidates().len()];
    for (name, b) in &pos {
        let base = measure(b, depth, SearchFlags::p1_parity());
        base_sum += base;
        let mut line = format!("pos {name:<9} P1 {base:<8}");
        for (i, (cname, flags)) in candidates().iter().enumerate() {
            let n = measure(b, depth, *flags);
            cand_sums[i] += n;
            line += &format!(" {cname} {n:<8}({:.2})", n as f64 / base as f64);
        }
        println!("{line}");
    }
    let n = pos.len() as f64;
    let base_mean = base_sum as f64 / n;
    let rows: Vec<(&str, f64, f64)> = candidates()
        .iter()
        .enumerate()
        .map(|(i, (cname, _))| {
            let mean = cand_sums[i] as f64 / n;
            (*cname, mean, mean / base_mean)
        })
        .collect();
    println!("---");
    println!("baseline P1-parity(d{depth}) mean nodes/move: {base_mean:.0}");
    for (cname, mean, ratio) in &rows {
        println!(
            "candidate {cname:<9} mean {mean:.0} ratio {ratio:.3} {}",
            if (ratio - 1.0).abs() <= 0.10 {
                "WITHIN +/-10%"
            } else {
                "outside +/-10%"
            }
        );
    }
    match pick_winner(&rows) {
        Some(w) => {
            let r = rows.iter().find(|(cn, _, _)| *cn == w).unwrap().2;
            println!("RECOMMENDATION: {w} ratio={r:.3}");
        }
        None => {
            let (cn, _, r) = rows
                .iter()
                .min_by(|a, b| {
                    (a.2 - 1.0)
                        .abs()
                        .partial_cmp(&(b.2 - 1.0).abs())
                        .unwrap()
                })
                .unwrap();
            println!("RECOMMENDATION: NONE-within-band closest={cn} ratio={r:.3}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_picks_same_winner_twice() {
        // Determinism pin: 2 positions, shallow depth (fast), full pipeline
        // run twice must agree on winner and ratios bit-for-bit.
        let pos = vec![
            ("startpos".to_string(), Board::default()),
            (
                "sicilian".to_string(),
                Board::from_str(HAND_OPENINGS[1].1).unwrap(),
            ),
        ];
        let (base1, rows1) = calibrate_on(&pos, 2);
        let (base2, rows2) = calibrate_on(&pos, 2);
        assert_eq!(base1, base2, "baseline must be deterministic");
        assert_eq!(rows1, rows2, "candidate means/ratios must be deterministic");
        assert!(base1 > 0.0);
        for (cn, mean, ratio) in &rows1 {
            assert!(*mean > 0.0, "{cn} must visit nodes");
            assert!(ratio.is_finite(), "{cn} ratio must be finite");
        }
        assert_eq!(pick_winner(&rows1), pick_winner(&rows2));
    }
}
