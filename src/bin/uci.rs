//! Minimal UCI engine over the Track B pawn net + AB / Mode-C search
//! (src/fast_search.rs). Default search is Mode C (persistent PUCT,
//! robust-Q root) — it beat AB head-to-head at equal blitz clock by
//! ~+120 Elo (SPRT, 76g) and scores 65% vs Blunder 8.5.5 at 10+0.1;
//! set the `Search` option to `ab` for the previous AB search.
//!
//! Usage: `linn-uci` (net path: `--net=<path>` arg, `LINN_NET` env, or the
//! UCI `Net` string option; default `nets/lily_v2.bin` relative to cwd).
//! Search runs on its own thread; the input loop stays responsive so
//! `stop`, `ponderhit`, and `isready` work during a search (including
//! `go infinite`). Time controls convert to a node budget at a rolling
//! measured ms/eval (EMA, init 2.6ms) guarded by a hard deadline in the
//! search, so `go wtime/btime` plays near the requested clock share
//! (remaining/22 + 3/4 increment, capped at remaining/3). There is no
//! eval-count cap: at long clocks the deadline is the binding guard.
//! Options: `Net` (string), `Hash` (spin, cache slots ~= MB*1024, clamped),
//! `AlwaysEscalate` (check, default false; clock play escalates anyway),
//! `Search` (string, `c` default / `ab` / `d` = Mode D student AB,
//! brainstorm §3; env `LINN_D_NODES` sets its student node cap).

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use cozy_chess::{Board, Color};
use linn::board::HistoryBoard;
use linn::fast_search::{search_ab, search_c, search_d, EvalCtx, FastStats, SearchABOptions, SearchCOptions, SearchDOptions};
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
        match fen.join(" ").parse::<Board>() {
            Ok(b) => hist = HistoryBoard::from_board(b),
            Err(e) => eprintln!("info string warning: unparseable FEN ({e}); keeping startpos"),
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
            None => {
                eprintln!("info string warning: unrecognized move {tok} in position; truncating history");
                break;
            }
        }
    }
    hist
}

#[derive(Default)]
struct GoParams {
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: u64,
    binc: u64,
    movestogo: Option<u64>,
    movetime: Option<u64>,
    nodes: Option<usize>,
    depth: Option<usize>,
    mate: Option<usize>,
    infinite: bool,
    ponder: bool,
    searchmoves: Vec<String>,
}

fn is_go_keyword(t: &str) -> bool {
    matches!(t, "wtime" | "btime" | "winc" | "binc" | "movestogo" | "movetime" | "nodes" | "depth" | "mate" | "infinite" | "ponder" | "searchmoves" | "perft")
}

/// Single-step token scan (the old `i += 2` parity scan misaligned on
/// `ponder`/odd-length `searchmoves` lists and ignored most keywords).
fn parse_go(tokens: &[&str]) -> GoParams {
    let mut p = GoParams::default();
    let v = |i: usize| -> u64 { tokens.get(i).and_then(|s| s.parse().ok()).unwrap_or(0) };
    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i] {
            "wtime" => { p.wtime = Some(v(i + 1)); i += 1; }
            "btime" => { p.btime = Some(v(i + 1)); i += 1; }
            "winc" => { p.winc = v(i + 1); i += 1; }
            "binc" => { p.binc = v(i + 1); i += 1; }
            "movestogo" => { p.movestogo = Some(v(i + 1)); i += 1; }
            "movetime" => { p.movetime = Some(v(i + 1)); i += 1; }
            "nodes" => { p.nodes = Some(v(i + 1) as usize); i += 1; }
            "depth" => { p.depth = Some(v(i + 1) as usize); i += 1; }
            "mate" => { p.mate = Some(v(i + 1) as usize); i += 1; }
            "perft" => { i += 1; } // accepted and ignored (no perft mode)
            "infinite" => p.infinite = true,
            "ponder" => p.ponder = true,
            "searchmoves" => {
                i += 1;
                while i < tokens.len() && !is_go_keyword(tokens[i]) {
                    p.searchmoves.push(tokens[i].to_string());
                    i += 1;
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    p
}

/// Budget for `go depth d`: 8·2^d evals, capped at 2^20.
fn depth_budget(depth: usize) -> usize {
    (8usize << depth.min(17)).min(1 << 20)
}

/// Clock allocation in ms for one move (side-to-move clock only, no
/// opponent-clock fallback). `100` when no clock info was sent.
fn clock_budget_ms(p: &GoParams, stm_white: bool) -> u64 {
    let (remaining, inc) = if stm_white {
        (p.wtime.unwrap_or(0), p.winc)
    } else {
        (p.btime.unwrap_or(0), p.binc)
    };
    if let Some(mt) = p.movetime {
        return mt;
    }
    if remaining > 0 {
        let base = match p.movestogo {
            Some(mtg) if mtg > 0 => remaining / mtg,
            _ => remaining / 22,
        };
        let want = base + inc * 3 / 4;
        // Never spend more than a third of the remaining clock (min 10ms).
        return want.min((remaining / 3).max(10));
    }
    100
}

/// (node_budget, deadline) from go params at the rolling measured
/// ms/eval rate. Node budgets are NOT clamped: `nodes`/`depth`/
/// `infinite` run unbounded until completion or UCI `stop` (cooperative
/// flag checked between sims); clock play is bounded by the deadline
/// (92% of the allocation) with the node count as its soft estimate.
/// `mate` searches get the same clock deadline when clock info is
/// present (else the 1M-eval cap) instead of running ~1M evals open-ended.
fn budget_for(p: &GoParams, stm_white: bool, ms_per_eval: f64) -> (usize, Option<Instant>) {
    if let Some(n) = p.nodes {
        return (n.max(1), None);
    }
    if let Some(d) = p.depth {
        return (depth_budget(d), None);
    }
    if p.mate.is_some() {
        let remaining = if stm_white { p.wtime.unwrap_or(0) } else { p.btime.unwrap_or(0) };
        if p.movetime.is_some() || remaining > 0 {
            let budget_ms = clock_budget_ms(p, stm_white).max(5);
            let nodes = ((((budget_ms as f64 / ms_per_eval) * 4.0) as usize).max(8)).min(1 << 20);
            let deadline = Instant::now() + Duration::from_millis((budget_ms as f64 * 0.92) as u64).max(Duration::from_millis(5));
            return (nodes, Some(deadline));
        }
        return (1 << 20, None);
    }
    if p.infinite {
        return (1usize << 62, None);
    }
    let budget_ms = clock_budget_ms(p, stm_white).max(5);
    // Node budget is a soft estimate only — keep it generous so the
    // deadline (92% of the allocation) is the binding stop. A tight
    // budget silently undershoots the intended think time whenever
    // the rolling ms/eval estimate lags reality (fast net and/or
    // Threads>1: Flash T=4 runs ~0.14ms/eval, far below the initial
    // 1.0ms/eval guess — `go movetime 1000` stopped at ~0.25s on
    // budget alone instead of thinking ~0.92s).
    let nodes = (((budget_ms as f64 / ms_per_eval) * 4.0) as usize).max(8);
    let deadline = Instant::now() + Duration::from_millis((budget_ms as f64 * 0.92) as u64).max(Duration::from_millis(5));
    (nodes, Some(deadline))
}

struct SearchOutcome {
    ctx: EvalCtx<'static>,
    mv: Option<cozy_chess::Move>,
    stats: FastStats,
    elapsed_ms: f64,
    evals_delta: usize,
    budget_nodes: usize,
}

fn main() {
    let mut net_path = std::env::var("LINN_NET").unwrap_or_else(|_| "nets/lily_v2.bin".to_string());
    for a in std::env::args().skip(1) {
        if let Some(v) = a.strip_prefix("--net=") {
            net_path = v.to_string();
        }
    }
    let mut cache_cap: usize = linn::fast_search::DEFAULT_CACHE_CAP;
    let mut always_esc_opt: Option<bool> = None;
    let mut search_mode: String = std::env::var("LINN_SEARCH").unwrap_or_else(|_| "c".to_string());
    let mut threads: usize = std::env::var("LINN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut ms_per_eval: f64 = 1.0; // initial guess; EMA below converges fast, deadline caps clock play regardless
    let stats_on = std::env::var_os("LINN_UCI_STATS").is_some();
    let mut net_ref: Option<&'static PawnNet> = None;
    let mut ctx: Option<EvalCtx<'static>> = None;
    let mut hist = HistoryBoard::startpos();

    // Input thread -> channel: the main loop stays responsive during search.
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    let mut deferred: VecDeque<String> = VecDeque::new();
    // Ponder hold: `(board the move was searched from, move)` awaiting ponderhit/stop.
    let mut held: Option<(Board, cozy_chess::Move)> = None;

    let mut out = std::io::BufWriter::new(std::io::stdout());
    'outer: loop {
        let line_owned = if let Some(l) = deferred.pop_front() {
            l
        } else {
            match rx.recv() {
                Ok(l) => l,
                Err(_) => break, // stdin closed
            }
        };
        let line = line_owned.trim();
        if line.is_empty() {
            continue;
        }
        // A held ponder move goes out before anything that supersedes it.
        let cmd = line.split_whitespace().next().unwrap_or("");
        if let Some((hb, hm)) = held.take() {
            if cmd != "ponderhit" && cmd != "stop" && cmd != "quit" && cmd != "isready" {
                let _ = writeln!(out, "bestmove {}", uci_of(&hb, hm));
                let _ = out.flush();
            } else {
                held = Some((hb, hm));
            }
        }
        match cmd {
            "uci" => {
                let _ = writeln!(out, "id name LiNN");
                let _ = writeln!(out, "id author LiNN");
                let _ = writeln!(out, "option name Net type string default {net_path}");
                let _ = writeln!(out, "option name Hash type spin default 8 min 1 max 1024");
                // Code default is `deadline.is_some()` (clock play escalates);
                // advertised default matches the no-deadline default.
                let _ = writeln!(out, "option name AlwaysEscalate type check default false");
                let _ = writeln!(out, "option name Search type string default c");
                let _ = writeln!(out, "option name Threads type spin default {threads} min 1 max 64");
                let _ = writeln!(out, "uciok");
                let _ = out.flush();
            }
            "isready" => {
                ensure_ctx(&mut net_ref, &mut ctx, &net_path, cache_cap);
                let _ = writeln!(out, "readyok");
                let _ = out.flush();
            }
            "setoption" => {
                // setoption name <X> value <Y...> (value = rest of line)
                let toks: Vec<&str> = line.split_whitespace().collect();
                if let Some(pos) = toks.iter().position(|t| *t == "name") {
                    let name = toks.get(pos + 1).copied().unwrap_or("");
                    let val_pos = toks.iter().position(|t| *t == "value");
                    let val = val_pos.map(|vp| toks[vp + 1..].join(" ")).unwrap_or_default();
                    match name {
                        "Net" if !val.is_empty() => {
                            net_path = val;
                            net_ref = None;
                            ctx = None;
                        }
                        "AlwaysEscalate" => {
                            always_esc_opt = Some(val == "true");
                        }
                        "Search" if !val.is_empty() => {
                            search_mode = val;
                        }
                        "Threads" => {
                            if let Ok(t) = val.parse::<usize>() {
                                threads = t.clamp(1, 64);
                            }
                        }
                        "Hash" => {
                            if let Ok(mb) = val.parse::<usize>() {
                                cache_cap = mb.saturating_mul(1024).clamp(1024, 1 << 20);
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
            "ponderhit" => {
                if let Some((hb, hm)) = held.take() {
                    let _ = writeln!(out, "bestmove {}", uci_of(&hb, hm));
                    let _ = out.flush();
                }
                // (While a ponder search is running, ponderhit is handled in
                // the go wait-loop below.)
            }
            "stop" => {
                if let Some((hb, hm)) = held.take() {
                    let _ = writeln!(out, "bestmove {}", uci_of(&hb, hm));
                    let _ = out.flush();
                }
                // (A bare `stop` with no search running is a no-op.)
            }
            "go" => {
                let toks: Vec<&str> = line.split_whitespace().collect();
                let params = parse_go(&toks[1..]);
                let board = hist.board().clone();
                let legal = hist.legal_moves();
                if legal.is_empty() {
                    let _ = writeln!(out, "bestmove (none)");
                    let _ = out.flush();
                    continue 'outer;
                }
                // UCI searchmoves restriction (intersection with legal).
                let root_allow: Option<Vec<cozy_chess::Move>> = if params.searchmoves.is_empty() {
                    None
                } else {
                    let f: Vec<_> = legal.iter().copied()
                        .filter(|m| params.searchmoves.iter().any(|s| s == &uci_of(&board, *m)))
                        .collect();
                    if f.is_empty() { None } else { Some(f) }
                };
                if legal.len() == 1 && root_allow.is_none() {
                    let _ = writeln!(out, "bestmove {}", uci_of(&board, legal[0]));
                    let _ = out.flush();
                    continue 'outer;
                }
                if !ensure_ctx(&mut net_ref, &mut ctx, &net_path, cache_cap) {
                    let m = root_allow.as_ref().and_then(|a| a.first().copied()).unwrap_or(legal[0]);
                    let _ = writeln!(out, "bestmove {}", uci_of(&board, m));
                    let _ = out.flush();
                    continue 'outer;
                }
                let mut c = ctx.take().unwrap();
                let smooth_env = std::env::var("LINN_C_SMOOTH_TM").ok();
                let smart_clock_env = std::env::var("LINN_C_SMART_CLOCK").map_or(false, |v| v != "0");
                let smooth_tm = match smooth_env.as_deref() {
                    Some(v) => v != "0",
                    None => !smart_clock_env,
                };
                let smart_clock = !smooth_tm && smart_clock_env;
                let stm_white = board.side_to_move() == Color::White;
                let is_clock_go = params.nodes.is_none() && params.depth.is_none()
                    && params.mate.is_none() && !params.infinite && params.movetime.is_none()
                    && (if stm_white { params.wtime } else { params.btime }).unwrap_or(0) > 0;
                let mode_c_clk = search_mode.eq_ignore_ascii_case("c");
                let (nodes, deadline) = if smooth_tm && mode_c_clk && is_clock_go {
                    let (remaining, inc_ms) = if stm_white {
                        (params.wtime.unwrap_or(0), params.winc)
                    } else {
                        (params.btime.unwrap_or(0), params.binc)
                    };
                    c.soft_deadline = None;
                    c.clock_budget_ms = None;
                    c.clock_go = Some(linn::fast_search::ClockGoParams {
                        remaining_ms: remaining,
                        inc_ms,
                        movestogo: params.movestogo,
                        fullmove_number: board.fullmove_number(),
                    });
                    let max_ms = ((remaining as f64 * 0.30) as u64).max(1).min(remaining.saturating_sub(10).max(1));
                    let n = (((max_ms as f64 / ms_per_eval) * 8.0) as usize).max(8);
                    (n, Some(Instant::now() + Duration::from_millis(max_ms)))
                } else if smart_clock && mode_c_clk && is_clock_go {
                    let remaining = if stm_white { params.wtime.unwrap_or(0) } else { params.btime.unwrap_or(0) };
                    let nominal_ms = clock_budget_ms(&params, stm_white).max(5);
                    let soft_ms = ((nominal_ms as f64 * 0.92) as u64).max(5);
                    let hard_ms = (nominal_ms * 9 / 5).min(remaining / 6).max(soft_ms).max(5);
                    let now = Instant::now();
                    c.soft_deadline = Some(now + Duration::from_millis(soft_ms));
                    c.clock_budget_ms = Some(nominal_ms);
                    c.clock_go = None;
                    let n = (((hard_ms as f64 / ms_per_eval) * 4.0) as usize).max(8);
                    (n, Some(now + Duration::from_millis(hard_ms)))
                } else {
                    c.soft_deadline = None;
                    c.clock_budget_ms = None;
                    c.clock_go = None;
                    budget_for(&params, stm_white, ms_per_eval)
                };
                c.deadline = deadline;
                c.uci_info = true; // live `info depth ... pv ...` lines during search
                let stop_flag = Arc::new(AtomicBool::new(false));
                c.stop_flag = Some(stop_flag.clone());
                let hist_clone = hist.clone();
                let board_clone = board.clone();
                let mode_c = search_mode.eq_ignore_ascii_case("c");
                let mode_d = search_mode.eq_ignore_ascii_case("d");
                let always_esc = always_esc_opt.unwrap_or(deadline.is_some());
                let fallback_move = root_allow.as_ref().and_then(|a| a.first().copied()).unwrap_or(legal[0]);
                let handle = std::thread::spawn(move || {
                    let t0 = Instant::now();
                    let ev0 = c.nn_evals;
                    // Bug 8: a panic in search (e.g. malformed net producing
                    // NaN/inf indexing) must degrade to the fallback move,
                    // not kill the engine process.
                    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if mode_c {
                            let o = SearchCOptions { budget_nn: nodes, root_allow: root_allow.clone(),
                                root_floor_topk: std::env::var("LINN_C_ROOT_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                                root_floor_div: std::env::var("LINN_C_ROOT_FLOOR_DIV").ok().and_then(|v| v.parse().ok()).unwrap_or(20),
                                cheap_veto: std::env::var_os("LINN_CHEAP_VETO").is_some(),
                                cheap_veto_cp: std::env::var("LINN_CHEAP_VETO_CP").ok().and_then(|v| v.parse().ok()).unwrap_or(100),
                                cheap_ab_nodes: std::env::var("LINN_CHEAP_AB_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000),
                                root_mode: std::env::var("LINN_C_ROOTQ").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
                                lcb_z: std::env::var("LINN_C_LCB_Z").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                                lcb_sigma0: std::env::var("LINN_C_LCB_SIGMA0").ok().and_then(|v| v.parse().ok()).unwrap_or(0.20),
                                recursive_backup: std::env::var("LINN_C_RECURSIVE_BACKUP").map_or(true, |v| v != "0")
                                    || std::env::var_os("LINN_C_BACKUP_BETA").is_some()
                                    || std::env::var_os("LINN_C_BACKUP_RAMP").is_some(),
                                backup_beta: std::env::var("LINN_C_BACKUP_BETA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                backup_beta_ramp: std::env::var("LINN_C_BACKUP_RAMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                backup_conf_k: std::env::var("LINN_C_BACKUP_CONF_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
                                q_init_weight: std::env::var("LINN_C_Q_INIT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                raw_err_gamma: std::env::var("LINN_C_RAW_ERR_GAMMA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                use_mate2: std::env::var("LINN_C_MATE2").map_or(false, |v| v != "0"),
                                mate2_cap: std::env::var("LINN_C_MATE2_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(256),
                                gumbel_k: std::env::var("LINN_C_GUMBEL_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                                gumbel_cscale: std::env::var("LINN_C_GUMBEL_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
                                smart_clock,
                                smooth_tm,
                                smart_pruning_factor: std::env::var("LINN_C_SMART_PRUNE_FACTOR").ok().and_then(|v| v.parse().ok()).unwrap_or(1.6),
                                pv_inject: std::env::var("LINN_C_PV_INJECT").map_or(false, |v| v != "0"),
                                pv_inject_cp: std::env::var("LINN_C_PV_INJECT_CP").ok().and_then(|v| v.parse().ok()).unwrap_or(100),
                                pv_inject_ab_nodes: std::env::var("LINN_C_PV_INJECT_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000),
                                pv_inject_pst_pct: std::env::var("LINN_C_PV_INJECT_PST").ok().and_then(|v| v.parse().ok()).unwrap_or(25),
                                q_fpu_alpha: std::env::var("LINN_C_Q_ALPHA").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                                policy_temp: std::env::var("LINN_C_POLICY_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                                cpuct_log_factor: std::env::var("LINN_C_CPUCT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                opp_tact_floor_k: std::env::var("LINN_C_OPP_TACT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                                opp_tact_min_node_visits: std::env::var("LINN_C_OPP_TACT_MINV").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
                                opp_tact_min_depth: std::env::var("LINN_C_OPP_TACT_MINDEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
                                sibling_refute_floor: std::env::var("LINN_C_SIBLING_REFUTE_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                                threads,
                                vl_mode: linn::fast_search::vl_from_env().0,
                                vl_value: linn::fast_search::vl_from_env().1,
                                subtree_decay: std::env::var("LINN_C_SUBTREE_DECAY").map_or(false, |v| v != "0"),
                                ..Default::default() };
                            search_c(&mut c, Some(&hist_clone), &board_clone, &o)
                        } else if mode_d {
                            // Mode D: student-AB node cap is decoupled from
                            // the PAWN-eval budget `nodes` (clock play binds
                            // via deadline instead): default 500 student
                            // nodes per PAWN-eval-equivalent, env LINN_D_NODES
                            // overrides outright.
                            let node_cap: u64 = std::env::var("LINN_D_NODES")
                                .ok().and_then(|v| v.parse().ok())
                                .unwrap_or_else(|| (nodes as u64).saturating_mul(500).clamp(50_000, 5_000_000));
                            let o = SearchDOptions { node_cap, root_allow: root_allow.clone(),
                                use_ctx_net_as_student: std::env::var("LINN_D_STUDENT").map_or(false, |v| v != "0"),
                                ..Default::default() };
                            search_d(&mut c, Some(&hist_clone), &board_clone, &o)
                        } else {
                            let mut o = SearchABOptions { budget_nn: nodes, root_allow: root_allow.clone(), ..Default::default() };
                            o.always_escalate = always_esc;
                            search_ab(&mut c, Some(&hist_clone), &board_clone, &o)
                        }
                    }));
                    let (mv, stats) = match caught {
                        Ok(r) => r,
                        Err(_) => {
                            eprintln!("info string warning: search panicked; playing fallback move");
                            c.c_tree = None; // tree may be mid-take; drop it
                            (None, FastStats::default())
                        }
                    };
                    let evals_delta = c.nn_evals - ev0;
                    c.deadline = None;
                    c.soft_deadline = None;
                    c.clock_budget_ms = None;
                    c.clock_go = None;
                    c.stop_flag = None;
                    SearchOutcome { ctx: c, mv: mv.or(Some(fallback_move)), stats, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, evals_delta, budget_nodes: nodes }
                });

                // Wait-loop: collect the result while staying responsive to
                // stop / ponderhit / isready / quit. Other commands are
                // deferred until after the bestmove is dealt with.
                let mut ponder_hit = false;
                let mut stop_requested = false;
                let mut quit_after = false;
                let outcome = loop {
                    if handle.is_finished() {
                        break handle.join().ok();
                    }
                    match rx.recv_timeout(Duration::from_millis(5)) {
                        Ok(l) => {
                            let l = l.trim().to_string();
                            let c0 = l.split_whitespace().next().unwrap_or("");
                            match c0 {
                                "stop" => {
                                    stop_flag.store(true, Ordering::Relaxed);
                                    stop_requested = true;
                                }
                                "ponderhit" => ponder_hit = true,
                                "isready" => {
                                    let _ = writeln!(out, "readyok");
                                    let _ = out.flush();
                                }
                                "quit" if params.infinite => {
                                    // Unbounded search: quit means stop+emit+exit.
                                    stop_flag.store(true, Ordering::Relaxed);
                                    stop_requested = true;
                                    quit_after = true;
                                }
                                // Finite search: defer quit until the search
                                // finishes naturally (piped command streams
                                // send quit immediately after go; GUIs send it
                                // after bestmove). Processed by the outer loop.
                                "quit" => deferred.push_back(l),
                                _ => deferred.push_back(l),
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            if params.infinite {
                                stop_flag.store(true, Ordering::Relaxed);
                                stop_requested = true;
                                quit_after = true;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                            continue;
                        }
                    }
                };
                let outcome = match outcome {
                    Some(o) => o,
                    None => {
                        // Search thread died outside the catch (ctx lost):
                        // drop it (ensure_ctx rebuilds next go) and still
                        // answer with a legal fallback move.
                        ctx = None;
                        let _ = writeln!(out, "bestmove {}", uci_of(&board, fallback_move));
                        let _ = out.flush();
                        continue 'outer;
                    }
                };
                if outcome.evals_delta > 0 {
                    let inst = outcome.elapsed_ms / outcome.evals_delta as f64;
                    // Floor must stay below fast-net/threaded rates
                    // (Flash T=4 ~0.14ms/eval) or budgets undershoot.
                    ms_per_eval = (0.7 * ms_per_eval + 0.3 * inst).clamp(0.05, 12.0);
                }
                if stats_on {
                    let (tn, trv, pvd) = outcome.ctx.c_tree.as_ref()
                        .map(|t| { let (n, r) = t.telemetry(); (n, r, t.pv_depth()) })
                        .unwrap_or((0, 0, 0));
                    eprintln!("stats nn={} expansions={} hits={} ms={:.0} budget_nodes={} rate={:.2} ctree_nodes={} root_visits={} pvdepth={}",
                        outcome.stats.nn_evals, outcome.stats.expansions, outcome.stats.cache_hits,
                        outcome.elapsed_ms, outcome.budget_nodes, ms_per_eval, tn, trv, pvd);
                }
                // Final rich info line (depth/score/PV + Lily extras) before
                // bestmove; live lines were already streamed during search.
                let final_info = outcome.ctx.c_tree.as_ref().map(|t| {
                    let (_, root_visits) = t.telemetry();
                    t.info_string(outcome.mv, outcome.stats.nn_evals, outcome.elapsed_ms,
                        outcome.stats.cache_hits, root_visits as usize)
                });
                ctx = Some(outcome.ctx);
                match outcome.mv {
                    Some(m) => {
                        if params.ponder && !ponder_hit && !stop_requested {
                            held = Some((board.clone(), m));
                        } else {
                            match &final_info {
                                Some(line) => { let _ = writeln!(out, "{line}"); }
                                None => { let _ = writeln!(out, "info string depth search done"); }
                            }
                            let _ = writeln!(out, "bestmove {}", uci_of(&board, m));
                            let _ = out.flush();
                        }
                    }
                    None => {
                        let _ = writeln!(out, "bestmove (none)");
                        let _ = out.flush();
                    }
                }
                if quit_after {
                    return;
                }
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
        // Belt and braces (Bug 8): a malformed net must never panic the
        // engine process — load failure degrades to legal-move fallback.
        let loaded = std::panic::catch_unwind(|| linn::pawn_net::Model::load(path));
        match loaded {
            Ok(Ok(linn::pawn_net::Model::Pawn(pn))) => *net_ref = Some(Box::leak(Box::new(pn))),
            Ok(Ok(_)) => {
                eprintln!("info string net is not a PAWN net: {path}");
                return false;
            }
            Ok(Err(e)) => {
                eprintln!("info string failed to load net {path}: {e}");
                return false;
            }
            Err(_) => {
                eprintln!("info string failed to load net {path}: panicked during load");
                return false;
            }
        }
    }
    *ctx = Some(EvalCtx::new(net_ref.unwrap(), cache_cap));
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Re-audit L3: `go mate` with clocks present must be deadline-capped
    /// (not a 1M-eval open-ended search); without clocks it keeps the cap.
    #[test]
    fn mate_budget_deadline_capped_with_clock() {
        let p = parse_go(&["mate", "3", "wtime", "60000", "btime", "60000"]);
        let (nodes, deadline) = budget_for(&p, true, 2.0);
        assert!(deadline.is_some(), "mate+clock must carry a deadline");
        assert!(nodes >= 4000 && nodes <= 1 << 20, "mate+clock nodes generous overestimate (deadline binds), got {nodes}");

        let p2 = parse_go(&["mate", "3"]);
        let (nodes2, deadline2) = budget_for(&p2, true, 2.0);
        assert_eq!(nodes2, 1 << 20);
        assert!(deadline2.is_none());
    }

    #[test]
    fn depth_budget_caps_without_overflow() {
        assert_eq!(depth_budget(0), 8);
        assert_eq!(depth_budget(17), 1 << 20);
        assert_eq!(depth_budget(1000), 1 << 20);
    }

    #[test]
    fn parse_go_searchmoves_then_clock_stays_aligned() {
        let p = parse_go(&["ponder", "searchmoves", "a2a3", "e2e4", "wtime", "1000", "btime", "2000"]);
        assert!(p.ponder);
        assert_eq!(p.searchmoves, vec!["a2a3".to_string(), "e2e4".to_string()]);
        assert_eq!(p.wtime, Some(1000));
        assert_eq!(p.btime, Some(2000));
    }

    #[test]
    fn movetime_budget_is_deadline_bound() {
        // `go movetime 1000` at the old 0.6ms/eval learning floor gave
        // 1666 evals (~0.25s of Flash T=4 search). The node budget must
        // be a generous overestimate so the 92% deadline binds instead.
        let p = parse_go(&["movetime", "1000"]);
        let (nodes, deadline) = budget_for(&p, true, 0.6);
        assert!(nodes >= 6000, "nodes={nodes}");
        let d = deadline.expect("movetime must set a deadline");
        let remain = d.duration_since(std::time::Instant::now());
        assert!(remain <= std::time::Duration::from_millis(920)
            && remain > std::time::Duration::from_millis(800),
            "deadline ~920ms out, got {remain:?}");
    }
}
