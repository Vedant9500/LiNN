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
//!   `[--fast=a|b] [--fast-budget=16]` — docs/09 §10.5 fast searches (PAWN nets only)

use linn::{audit, fast_search, net, pawn_net, search, HistoryBoard};

/// Frame-coords UCI string (rank-flipped when black is stm), matching the
/// Python gate's sort keys (`wac0.py` ranks mirrored UCI strings).
fn frame_uci(m: &cozy_chess::Move, black_stm: bool) -> String {
    let s = m.to_string();
    if !black_stm {
        return s;
    }
    s.bytes()
        .map(|c| {
            if (b'1'..=b'8').contains(&c) {
                b'1' + b'8' - c
            } else {
                c
            }
        })
        .map(char::from)
        .collect()
}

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
    let mut s1_only = false;
    let mut audit_thr = 0i32;
    let mut fast_mode: Option<String> = None;
    let mut fast_budget = 16usize;
    let mut fast_lambda = 0.03f32;
    let mut guard = false;
    let mut dump_picks: Option<String> = None;
    let mut threat_planes = false;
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
        } else if a == "--s1" {
            s1_only = true; // searchless S1 argmax gate (no search, no audit)
        } else if let Some(v) = a.strip_prefix("--fast=") {
            fast_mode = Some(v.to_string()); // a | b | off
        } else if let Some(v) = a.strip_prefix("--fast-budget=") {
            fast_budget = v.parse().expect("bad fast-budget");
        } else if let Some(v) = a.strip_prefix("--fast-lambda=") {
            fast_lambda = v.parse().expect("bad fast-lambda");
        } else if let Some(v) = a.strip_prefix("--audit=") {
            audit_thr = v.parse().expect("bad audit"); // veto threshold cp (300=ship)
        } else if a == "--guard" {
            guard = true; // skip material veto when candidate gives check
        } else if a == "--threat" {
            // Threat-trained nets (planes 12-17 live at train time). Zero-trained
            // nets MUST stay false: their weights on those planes are frozen
            // kaiming noise, and live planes flip ~17% of top-1 picks.
            threat_planes = true;
        } else if let Some(v) = a.strip_prefix("--dump-picks=") {
            dump_picks = Some(v.to_string());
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
    let nn = pawn_net::Model::load(&netp).expect("load net");
    if s1_only || audit_thr > 0 {
        // S1 searchless gate (+ optional forced-evidence audit): one net
        // forward per row, zero search. Parity target: `wac0.py` (0.2x promo
        // gather, frame-coords tiebreak, top-8 audit window).
        use std::time::Instant;
        let (mut s1_ok, mut au_ok, mut ovr) = (0usize, 0usize, 0usize);
        let mut fwd_ms: Vec<f64> = Vec::new();
        let mut au_us: Vec<f64> = Vec::new();
        let mut dump = dump_picks.map(|p| std::fs::File::create(p).expect("dump"));
        for row in rows {
            let board: cozy_chess::Board = row.fen.parse().expect("bad fen");
            let mut legal = Vec::new();
            board.generate_moves(|pm| {
                legal.extend(pm);
                false
            });
            let want: Vec<cozy_chess::Move> =
                row.want.iter().filter_map(|t| resolve(&board, t)).collect();
            if legal.is_empty() {
                continue; // stalemate/mate position: no pick (counts as miss)
            }
            let black_stm = board.side_to_move() == cozy_chess::Color::Black;
            let t = Instant::now();
            let logits = match &nn {
                pawn_net::Model::Nano(nano) => {
                    let x = net::encode_planes_threat(&board, threat_planes);
                    let out = nano.forward(&x);
                    net::legal_logits_scaled(&out, black_stm, &board, &legal, 0.2)
                }
                pawn_net::Model::Pawn(pn) => pn.eval_legal(&board, &legal).0,
            };
            fwd_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            let mut idx: Vec<usize> = (0..legal.len()).collect();
            idx.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap()
                    .then(frame_uci(&legal[b], black_stm).cmp(&frame_uci(&legal[a], black_stm)))
            });
            let s1pick = legal[idx[0]];
            let aupick = if audit_thr > 0 {
                let cands: Vec<cozy_chess::Move> =
                    idx.iter().take(8).map(|&i| legal[i]).collect();
                let t = Instant::now();
                let (p, _) = audit::audit_pick(&board, &cands, audit_thr, guard);
                au_us.push(t.elapsed().as_secs_f64() * 1e6);
                p
            } else {
                s1pick
            };
            if want.contains(&s1pick) {
                s1_ok += 1;
            }
            if audit_thr > 0 {
                if aupick != s1pick {
                    ovr += 1;
                }
                if want.contains(&aupick) {
                    au_ok += 1;
                }
            }
            if let Some(f) = dump.as_mut() {
                use std::io::Write;
                writeln!(f, "{}\t{}\t{}", row.fen, s1pick,
                    if audit_thr > 0 { aupick.to_string() } else { "-".to_string() })
                    .expect("dump write");
            }
        }
        let n = rows.len();
        fwd_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = |v: &[f64]| v[v.len() / 2];
        println!("s1 {epdp}: top1={s1_ok}/{n} ({}%)", 100 * s1_ok / n.max(1));
        if audit_thr > 0 {
            println!("audit@{audit_thr}{}: top1={au_ok}/{n} ({}%) override={ovr}/{n} ({}%)",
                if guard { "+guard" } else { "" },
                100 * au_ok / n.max(1), 100 * ovr / n.max(1));
            au_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("audit latency: median={:.1}us p95={:.1}us ({} audits)",
                med(&au_us), au_us[(au_us.len() * 95 / 100).min(au_us.len() - 1)], au_us.len());
        }
        println!("fwd latency: median={:.2}ms p95={:.2}ms ({} fwd, cpu)",
            med(&fwd_ms), fwd_ms[(fwd_ms.len() * 95 / 100).min(fwd_ms.len() - 1)], fwd_ms.len());
        return;
    }
    if let Some(mode) = fast_mode.as_deref().filter(|m| *m != "off") {
        // Fast hybrid searches (docs/09 §10.5): PAWN nets only, fresh NN
        // cache per row so avg_nn/move is an honest per-move cost.
        let pn = match &nn {
            pawn_net::Model::Pawn(pn) => pn,
            pawn_net::Model::Nano(_) => panic!("--fast needs a PAWN net (PAWN1/PAWN2)"),
        };
        use std::time::Instant;
        let (mut solved, mut nn_total, mut vetoed_total, mut mate_total) = (0usize, 0usize, 0usize, 0usize);
        let mut times_ms: Vec<f64> = Vec::new();
        let mut misses: Vec<String> = Vec::new();
        for row in rows {
            let board: cozy_chess::Board = row.fen.parse().expect("bad fen");
            let hist = HistoryBoard::from_board(board.clone());
            let mut ctx = fast_search::EvalCtx::new(pn, fast_search::DEFAULT_CACHE_CAP);
            let t = Instant::now();
            let (pick, st) = match mode {
                "a" => fast_search::search_a(&mut ctx, Some(&hist), &board, &fast_search::SearchAOptions::default()),
                "b" => {
                    let mut o = fast_search::SearchBOptions::default();
                    o.budget_nn = fast_budget;
                    fast_search::search_b(&mut ctx, Some(&hist), &board, &o)
                }
                "ab" => {
                    let mut o = fast_search::SearchABOptions::default();
                    o.budget_nn = fast_budget;
                    o.lambda = fast_lambda;
                    fast_search::search_ab(&mut ctx, Some(&hist), &board, &o)
                }
                "ab2" => {
                    let mut o = fast_search::SearchABOptions::default();
                    o.budget_nn = fast_budget;
                    o.lambda = fast_lambda;
                    o.tight_gate = true;
                    fast_search::search_ab(&mut ctx, Some(&hist), &board, &o)
                }
                other => panic!("bad --fast={other} (want a|b|ab|ab2|off)"),
            };
            times_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            nn_total += st.nn_evals;
            vetoed_total += st.vetoed;
            mate_total += st.mate_move as usize;
            let want: Vec<cozy_chess::Move> =
                row.want.iter().filter_map(|tok| resolve(&board, tok)).collect();
            let ok = match pick {
                Some(b) if !want.is_empty() => {
                    if row.avoid { !want.contains(&b) } else { want.contains(&b) }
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
        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if n > 0 { times_ms[n / 2] } else { 0.0 };
        let p95 = if n > 0 { times_ms[(n * 95 / 100).min(n - 1)] } else { 0.0 };
        println!("fast-{mode} {epdp}: solved={solved}/{n} ({}%) avg_nn={:.2} median_ms={med:.2} p95_ms={p95:.2} mate_moves={mate_total} vetoed={vetoed_total}",
            100 * solved / n.max(1), nn_total as f64 / n.max(1) as f64);
        return;
    }
    // --local serves the FiLM deepest head + cond gather on this net
    // (required for distill nets: the GPU server loads plain archs only).
    // Remote keeps the factorized protocol.
    let eval = if local || nn.is_pawn() {
        search::local_eval(&nn)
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
