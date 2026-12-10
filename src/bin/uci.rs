//! Minimal UCI engine over the Track B pawn net + AB / Mode-C search
//! (src/fast_search.rs). Default search is Mode C (persistent PUCT,
//! robust-Q root) — it beat AB head-to-head at equal blitz clock by
//! ~+120 Elo (SPRT, 76g) and scores 65% vs Blunder 8.5.5 at 10+0.1;
//! set the `Search` option to `ab` for the previous AB search.
//!
//! Usage: `linn-uci` (net path: `--net=<path>` arg, `LINN_NET` env, or the
//! UCI `Net` string option; default `nets/trackb2-s2.bin` relative to cwd).
//! Single-threaded search. Time controls convert to a node budget at a
//! rolling measured ms/eval (EMA, init 2.6ms) guarded by a hard deadline
//! in the search, so `go wtime/btime` plays near the requested clock share
//! (remaining/22 + 3/4 increment, capped at remaining/3).
//! Options: `Net` (string), `Hash` (spin, cache slots ~= MB*1024, clamped).

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use cozy_chess::{Board, Color};
use linn::board::HistoryBoard;
use linn::fast_search::{search_ab, search_c, EvalCtx, SearchABOptions, SearchCOptions};
use linn::pawn_net::PawnNet;

fn uci_of(board: &Board, mv: cozy_chess::Move) -> String {
    cozy_chess::util::display_uci_move(board, mv).to_string()
}

/// Rebuild game history from a UCI `position` command tail.
fn rebuild_position(tokens: &[&str]) -> HistoryBoard {
    let mut hist = HistoryBoard::startpos();
    let mut i = 0usize;
    if tokens.first() == Some(&"startpos") {
        i = 1;
    } else if tokens.first() == Some(&"fen") {
        i = 1;
        let mut fen: Vec<&str> = Vec::new();
        while i < tokens.len() && tokens[i] != "moves" && fen.len() < 6 {
            fen.push(tokens[i]);
            i += 1;
        }
        if let Ok(b) = fen.join(" ").parse::<Board>() {
            hist = HistoryBoard::from_board(b);
        }
    }
    if tokens.get(i) == Some(&"moves") {
        i += 1;
    }
    while i < tokens.len() {
        let tok = tokens[i];
        i += 1;
        let board = hist.board().clone();
        match hist.legal_moves().into_iter().find(|&m| uci_of(&board, m) == tok) {
            Some(mv) => hist.play(mv),
            None => break, // stop replay at first unrecognized move
        }
    }
    hist
}

struct GoParams {
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: u64,
    binc: u64,
    movestogo: Option<u64>,
    movetime: Option<u64>,
    nodes: Option<usize>,
}

fn parse_go(tokens: &[&str]) -> GoParams {
    let mut p = GoParams { wtime: None, btime: None, winc: 0, binc: 0, movestogo: None, movetime: None, nodes: None };
    let v = |i: usize| -> u64 { tokens.get(i).and_then(|s| s.parse().ok()).unwrap_or(0) };
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "wtime" => p.wtime = Some(v(i + 1)),
            "btime" => p.btime = Some(v(i + 1)),
            "winc" => p.winc = v(i + 1),
            "binc" => p.binc = v(i + 1),
            "movestogo" => p.movestogo = Some(v(i + 1)),
            "movetime" => p.movetime = Some(v(i + 1)),
            "nodes" => p.nodes = Some(v(i + 1) as usize),
            _ => {}
        }
        i += 2;
    }
    p
}

/// (node_budget, deadline) from clock params at the rolling measured
/// ms/eval rate; the deadline is the hard guard, the node budget the
/// soft target (searches also exit early on quiet positions).
fn budget_for(p: &GoParams, stm_white: bool, ms_per_eval: f64) -> (usize, Option<Instant>) {
    if let Some(n) = p.nodes {
        return (n.max(1), None);
    }
    let (remaining, inc) = match (p.wtime, p.btime) {
        (Some(w), _) if stm_white => (w, p.winc),
        (_, Some(b)) if !stm_white => (b, p.binc),
        (Some(w), _) => (w, p.winc),
        (_, Some(b)) => (b, p.binc),
        _ => (0, 0),
    };
    let budget_ms = if let Some(mt) = p.movetime {
        mt
    } else if remaining > 0 {
        let base = match p.movestogo {
            Some(mtg) if mtg > 0 => remaining / mtg,
            _ => remaining / 22,
        };
        let want = base + inc * 3 / 4;
        // Never spend more than a third of the remaining clock (min 10ms).
        want.min((remaining / 3).max(10))
    } else {
        100
    };
    let budget_ms = budget_ms.max(5);
    let nodes = ((budget_ms as f64 / ms_per_eval) as usize).clamp(8, 1024);
    let deadline = Instant::now() + Duration::from_millis((budget_ms as f64 * 0.92) as u64).max(Duration::from_millis(5));
    (nodes, Some(deadline))
}

fn main() {
    let mut net_path = std::env::var("LINN_NET").unwrap_or_else(|_| "nets/trackb2-s2.bin".to_string());
    for a in std::env::args().skip(1) {
        if let Some(v) = a.strip_prefix("--net=") {
            net_path = v.to_string();
        }
    }
    let mut cache_cap: usize = linn::fast_search::DEFAULT_CACHE_CAP;
    let mut always_esc_opt: Option<bool> = None;
    let mut search_mode: String = std::env::var("LINN_SEARCH").unwrap_or_else(|_| "c".to_string());
    let mut ms_per_eval: f64 = 2.6;
    let stats_on = std::env::var_os("LINN_UCI_STATS").is_some();
    let mut net_ref: Option<&'static PawnNet> = None;
    let mut ctx: Option<EvalCtx<'static>> = None;
    let mut hist = HistoryBoard::startpos();

    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        match it.next().unwrap_or("") {
            "uci" => {
                let _ = writeln!(out, "id name LiNN");
                let _ = writeln!(out, "id author LiNN");
                let _ = writeln!(out, "option name Net type string default {net_path}");
                let _ = writeln!(out, "option name Hash type spin default 8 min 1 max 1024");
                let _ = writeln!(out, "option name AlwaysEscalate type check default true");
                let _ = writeln!(out, "option name Search type string default c");
                let _ = writeln!(out, "uciok");
                let _ = out.flush();
            }
            "isready" => {
                ensure_ctx(&mut net_ref, &mut ctx, &net_path, cache_cap);
                let _ = writeln!(out, "readyok");
                let _ = out.flush();
            }
            "setoption" => {
                // setoption name <X> value <Y>
                let toks: Vec<&str> = line.split_whitespace().collect();
                if let Some(pos) = toks.iter().position(|t| *t == "name") {
                    let name = toks.get(pos + 1).copied().unwrap_or("");
                    let val_pos = toks.iter().position(|t| *t == "value");
                    let val = val_pos.and_then(|v| toks.get(v + 1)).copied().unwrap_or("");
                    match (name, val) {
                        ("Net", v) if !v.is_empty() => {
                            net_path = v.to_string();
                            net_ref = None;
                            ctx = None;
                        }
                        ("AlwaysEscalate", v) => {
                            always_esc_opt = Some(v == "true");
                        }
                        ("Search", v) if !v.is_empty() => {
                            search_mode = v.to_string();
                        }
                        ("Hash", v) => {
                            if let Ok(mb) = v.parse::<usize>() {
                                cache_cap = (mb * 1024).clamp(1024, 1 << 20);
                                ctx = None;
                            }
                        }
                        _ => {}
                    }
                }
            }
            "ucinewgame" => {
                ctx = None;
                hist = HistoryBoard::startpos();
            }
            "position" => {
                let toks: Vec<&str> = line.split_whitespace().collect();
                hist = rebuild_position(&toks[1..]);
            }
            "go" => {
                let toks: Vec<&str> = line.split_whitespace().collect();
                let params = parse_go(&toks[1..]);
                let board = hist.board().clone();
                let legal = hist.legal_moves();
                let mv = if legal.is_empty() {
                    None
                } else if legal.len() == 1 {
                    Some(legal[0])
                } else if ensure_ctx(&mut net_ref, &mut ctx, &net_path, cache_cap) {
                    let c = ctx.as_mut().unwrap();
                    let (nodes, deadline) = budget_for(&params, board.side_to_move() == Color::White, ms_per_eval);
                    c.deadline = deadline;
                    let mut opts = SearchABOptions { budget_nn: nodes, ..Default::default() };
                    // Clock play: spend the allocation (always escalate)
                    // unless the user forced the quiet exits off via option.
                    opts.always_escalate = always_esc_opt.unwrap_or(deadline.is_some());
                    let t0 = Instant::now();
                    let ev0 = c.nn_evals;
                    let (mv, stats) = if search_mode.eq_ignore_ascii_case("c") {
                        let o = SearchCOptions { budget_nn: nodes, ..Default::default() };
                        search_c(c, Some(&hist), &board, &o)
                    } else {
                        search_ab(c, Some(&hist), &board, &opts)
                    };
                    c.deadline = None;
                    if stats_on {
                        let (tn, trv) = c.c_tree.as_ref().map(|t| t.telemetry()).unwrap_or((0, 0));
                        eprintln!("stats nn={} expansions={} hits={} ms={:.0} budget_nodes={} rate={:.2} ctree_nodes={} root_visits={}",
                            stats.nn_evals, stats.expansions, stats.cache_hits,
                            t0.elapsed().as_secs_f64() * 1000.0, nodes, ms_per_eval, tn, trv);
                    }
                    // Rolling effective ms/eval (misses only) for next move.
                    let dn = c.nn_evals - ev0;
                    if dn > 0 {
                        let inst = t0.elapsed().as_secs_f64() * 1000.0 / dn as f64;
                        ms_per_eval = (0.7 * ms_per_eval + 0.3 * inst).clamp(0.6, 12.0);
                    }
                    mv.or(Some(legal[0]))
                } else {
                    Some(legal[0]) // net failed to load: legal fallback, never hang
                };
                match mv {
                    Some(m) => {
                        let _ = writeln!(out, "info string depth search done");
                        let _ = writeln!(out, "bestmove {}", uci_of(&board, m));
                    }
                    None => {
                        let _ = writeln!(out, "bestmove (none)");
                    }
                }
                let _ = out.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}

/// Lazily load net + context. Returns false (with an info string) on
/// failure. The net is leaked once per `Net` option change so the
/// context can hold a plain `&'static` reference; recreating the
/// context (new game / Hash change) reuses it without leaking again.
fn ensure_ctx(net_ref: &mut Option<&'static PawnNet>, ctx: &mut Option<EvalCtx<'static>>, path: &str, cache_cap: usize) -> bool {
    if ctx.is_some() {
        return true;
    }
    if net_ref.is_none() {
        match linn::pawn_net::Model::load(path) {
            Ok(linn::pawn_net::Model::Pawn(pn)) => *net_ref = Some(Box::leak(Box::new(pn))),
            Ok(_) => {
                eprintln!("info string net is not a PAWN net: {path}");
                return false;
            }
            Err(e) => {
                eprintln!("info string failed to load net {path}: {e}");
                return false;
            }
        }
    }
    *ctx = Some(EvalCtx::new(net_ref.unwrap(), cache_cap));
    true
}
