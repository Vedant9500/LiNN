//! Tactics gates: run search on EPD suites at league sims (08_SELFPLAY R9).
//!
//! Supports `bm` (solve: top-visit move must be listed) and `am` (avoid:
//! top-visit move must NOT be listed — Lily blindspots semantics).
//! Misses append to --misses-out (FEN per line) for the R5 puzzle-miss
//! rescore flag. Solved AT CURRENT sims is what counts: a net that needs
//! 200 sims to hold what the champ holds at 50 FAILS (R9.2).
//!
//! Usage: `tactics <net.bin> <suite.epd> [--sims=50] [--server=..]`
//!   `[--top-k=16] [--n-min=20] [--c-puct=1.5] [--max=0] [--misses-out=path]`

use linn::{net, search};

/// Parsed EPD row: FEN, expected UCI moves, avoid-mode, id tag.
#[derive(Debug, PartialEq)]
struct Row {
    fen: String,
    want: Vec<String>,
    avoid: bool,
    id: String,
}

fn parse_epd(line: &str) -> Option<Row> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let (fen, rest, avoid) = match line.split_once(" bm ") {
        Some((f, r)) => (f, r, false),
        None => match line.split_once(" am ") {
            Some((f, r)) => (f, r, true),
            None => return None,
        },
    };
    let moves = rest.split(';').next().unwrap_or("").trim();
    let want: Vec<String> = moves
        .split(|c| c == ',' || c == ' ')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if want.is_empty() {
        return None;
    }
    let id = rest
        .split_once("id \"")
        .and_then(|(_, r)| r.split_once('"'))
        .map(|(i, _)| i.to_string())
        .unwrap_or_default();
    Some(Row { fen: fen.trim().to_string(), want, avoid, id })
}

/// Resolve a bm/am token to a legal move: UCI first, then SAN (exact, then
/// trailing +/# stripped — WAC solutions are UCI, Lily-minis may be either).
fn resolve(board: &cozy_chess::Board, token: &str) -> Option<cozy_chess::Move> {
    let mut legal = Vec::new();
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    if let Ok(mv) = token.parse() {
        if legal.contains(&mv) {
            return Some(mv);
        }
    }
    for &mv in &legal {
        let san = cozy_chess::util::display_san_move(board, mv).to_string();
        if san == token || san.trim_end_matches(['+', '#']) == token.trim_end_matches(['+', '#']) {
            return Some(mv);
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: tactics <net.bin> <suite.epd> [--sims=50] [--server=127.0.0.1:9876] [--top-k=16] [--n-min=20] [--c-puct=1.5] [--max=0] [--misses-out=path]");
        std::process::exit(2);
    }
    let (netp, epdp) = (args[1].clone(), args[2].clone());
    let (mut sims, mut server, mut top_k, mut n_min, mut c_puct, mut max, mut miss_out) =
        (50usize, "127.0.0.1:9876".to_string(), 16usize, 20usize, 1.5f32, 0usize, None);
    let mut qdepth = 0usize;
    let mut qweight = 0.5f32;
    let mut local = false;
    let mut value_head = search::ValueHead::Wdl;
    for a in &args[3..] {
        if let Some(v) = a.strip_prefix("--sims=") {
            sims = v.parse().expect("bad sims");
        } else if let Some(v) = a.strip_prefix("--server=") {
            server = v.to_string();
        } else if let Some(v) = a.strip_prefix("--top-k=") {
            top_k = v.parse().expect("bad top-k");
        } else if let Some(v) = a.strip_prefix("--n-min=") {
            n_min = v.parse().expect("bad n-min");
        } else if let Some(v) = a.strip_prefix("--c-puct=") {
            c_puct = v.parse().expect("bad c-puct");
        } else if let Some(v) = a.strip_prefix("--max=") {
            max = v.parse().expect("bad max");
        } else if let Some(v) = a.strip_prefix("--misses-out=") {
            miss_out = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--qdepth=") {
            qdepth = v.parse().expect("bad qdepth");
        } else if let Some(v) = a.strip_prefix("--qweight=") {
            qweight = v.parse().expect("bad qweight");
        } else if a == "--local" {
            local = true;
        } else if let Some(v) = a.strip_prefix("--value-head=") {
            value_head = match v {
                "cptanh" => search::ValueHead::CpTanh,
                "wdl" => search::ValueHead::Wdl,
                x => panic!("bad --value-head {x} (want wdl|cptanh)"),
            };
        }
    }
    let text = std::fs::read_to_string(&epdp).expect("read epd");
    let rows: Vec<Row> = text.lines().filter_map(parse_epd).collect();
    let rows = if max > 0 { &rows[..rows.len().min(max)] } else { &rows[..] };
    let nn = net::Nano::load(&netp).expect("load net");
    // --local serves the FiLM deepest head + cond gather on this net
    // (required for distill nets: the GPU server loads plain archs only).
    // Remote keeps the factorized protocol.
    let eval = if local {
        search::AnyEval::Local(search::ScalarEval { net: &nn })
    } else {
        let _ = &nn; // eval runs server-side; loader validates the artifact
        search::AnyEval::Remote(search::ServerEval::connect(&server).expect("eval server"))
    };
    let mut searcher = search::Searcher::new(
        eval,
        search::SearchOptions {
            sims,
            c_puct,
            dirichlet_alpha: 0.0,
            dirichlet_eps: 0.0,
            seed: 42,
            top_k,
            n_min,
            entropy_thresh: 1.5,
            contempt: 0.0,
            qdepth,
            qweight,
            value_head,
        },
    );
    let (mut solved, mut sims_total, mut early) = (0usize, 0u64, 0u64);
    let mut misses: Vec<String> = Vec::new();
    for row in rows {
        let board: cozy_chess::Board = row.fen.parse().expect("bad fen");
        let (dist, stats) = searcher.run_with_stats(&board, sims);
        sims_total += stats.sims_used as u64;
        early += (stats.stop_reason == "early-stop") as u64;
        let best = dist.iter().max_by_key(|&&(_, n)| n).map(|&(m, _)| m);
        let want: Vec<cozy_chess::Move> =
            row.want.iter().filter_map(|t| resolve(&board, t)).collect();
        let ok = match best {
            Some(b) if !want.is_empty() => {
                if row.avoid {
                    !want.contains(&b)
                } else {
                    want.contains(&b)
                }
            }
            _ => false,
        };
        if ok {
            solved += 1;
        } else {
            misses.push(row.fen.clone());
        }
    }
    if let Some(p) = miss_out {
        std::fs::write(&p, misses.join("\n") + if misses.is_empty() { "" } else { "\n" })
            .expect("write misses");
    }
    let n = rows.len();
    let avg = if n > 0 { sims_total as f64 / n as f64 } else { 0.0 };
    println!("tactics {epdp}: solved={solved}/{n} ({}%) @sims={sims} avg_sims={avg:.1} early={early}", 100 * solved / n.max(1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_chess::Board;

    #[test]
    fn parses_bm_with_id() {
        let r = parse_epd("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1 bm a1a8; id \"M1\";").unwrap();
        assert_eq!(r.want, vec!["a1a8"]);
        assert!(!r.avoid);
        assert_eq!(r.id, "M1");
    }

    #[test]
    fn parses_am_and_multimove_bm() {
        let r = parse_epd("8/8/8/8/8/8/8/K6k w - - 0 1 am a1a2;").unwrap();
        assert!(r.avoid);
        let r = parse_epd("fen bm e2e4, d2d4;").unwrap();
        assert_eq!(r.want, vec!["e2e4", "d2d4"]);
        assert!(parse_epd("# comment").is_none());
        assert!(parse_epd("fen c0 foo;").is_none());
    }

    #[test]
    fn resolves_uci_and_san() {
        let b: cozy_chess::Board = Board::default();
        // UCI path.
        let u = resolve(&b, "e2e4").unwrap();
        // SAN path (exact + suffix-stripped compare both land here).
        let s = resolve(&b, "e4").unwrap();
        assert_eq!(u, s);
        assert!(resolve(&b, "Qh9").is_none());
    }
}
