//! DeepMind 10k-puzzle evaluator with fast-search modes (docs/09 §9.2 protocol).
//!
//! Exact-sequence scoring: Moves[0] is the opponent's move, the model plays
//! every odd ply and must match the solution exactly, except any checkmating
//! move also counts as solved. Modes: `s1` (searchless argmax), `a`, `ab`,
//! `ab2` (fast_search), `mcts` (search::Searcher, --sims/--qdepth/--qweight).
//! Puzzles are independent: evaluated in parallel across workers, each with
//! its own HistoryBoard + NN cache (cache persists across plies of a puzzle).
//!
//! Usage: `puzzles_fast <net.bin> <puzzles.csv> --mode=ab [--limit=0] [--workers=8]`
//!   `[--fast-lambda=0.03] [--sims=50] [--qdepth=3] [--qweight=0.7]`

use cozy_chess::{Board, Color, Move};
use linn::{fast_search, pawn_net, policy, search, HistoryBoard};
use rayon::prelude::*;
use std::sync::Arc;

fn parse_uci(board: &Board, tok: &str) -> Move {
    cozy_chess::util::parse_uci_move(board, tok)
        .unwrap_or_else(|_| panic!("bad uci {tok} at {board}"))
}

struct Puzzle {
    rating: i32,
    fen: String,
    moves: Vec<String>,
}

fn load_puzzles(path: &str, limit: usize) -> Vec<Puzzle> {
    let text = std::fs::read_to_string(path).expect("read puzzles csv");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 6 {
            continue;
        }
        // Header: PuzzleId,Rating,PGN,Solution,FEN,Moves — extra commas can
        // only appear in PGN/Solution (before FEN), so index from the end.
        let n = parts.len();
        let fen = parts[n - 2].trim().to_string();
        let moves: Vec<String> = parts[n - 1].split_whitespace().map(str::to_string).collect();
        let rating: i32 = parts[1].trim().parse().unwrap_or(0);
        if moves.is_empty() {
            continue;
        }
        out.push(Puzzle { rating, fen, moves });
        if limit > 0 && out.len() >= limit {
            break;
        }
    }
    out
}

fn solve_one(
    net: &Arc<pawn_net::PawnNet>, pz: &Puzzle, mode: &str,
    fast_lambda: f32, fast_budget: usize, fast_cpuct: f32, fast_fpu: f32, sims: usize, qdepth: usize, qweight: f32,
) -> bool {
    let board0: Board = pz.fen.parse().expect("bad puzzle fen");
    let mut hist = HistoryBoard::from_board(board0);
    let mut ctx = fast_search::EvalCtx::new(net, fast_search::DEFAULT_CACHE_CAP);
    let model = pawn_net::Model::Pawn(net.as_ref().clone());
    let mut searcher = if mode == "mcts" {
        Some(search::Searcher::new(
            search::local_eval(&model),
            search::SearchOptions {
                sims, c_puct: 1.5, dirichlet_alpha: 0.0, dirichlet_eps: 0.0,
                seed: 42, top_k: 16, n_min: 20, entropy_thresh: 1.5,
                contempt: 0.0, qdepth, qweight, value_head: search::ValueHead::Wdl,
            },
        ))
    } else {
        None
    };
    let opts_a = fast_search::SearchAOptions::default();
    let mut opts_ab = fast_search::SearchABOptions::default();
    opts_ab.lambda = fast_lambda;
    opts_ab.budget_nn = fast_budget;
    opts_ab.tight_gate = mode == "ab2";
    let mut opts_c = fast_search::SearchCOptions::default();
    opts_c.budget_nn = fast_budget;
    opts_c.c_puct = fast_cpuct;
    opts_c.fpu_reduction = fast_fpu;
    // Screening toggles (env): LINN_C_MATE1/SOLVER/REUSE=0 disables,
    // LINN_C_WIDEN=n sets widen_base, LINN_C_ROOTQ=1 robust-Q root.
    let env_on = |k: &str| std::env::var(k).map_or(true, |v| v != "0");
    opts_c.use_mate1 = env_on("LINN_C_MATE1");
    opts_c.use_solver = env_on("LINN_C_SOLVER");
    opts_c.use_reuse = env_on("LINN_C_REUSE");
    opts_c.widen_base = std::env::var("LINN_C_WIDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    opts_c.root_mode = std::env::var("LINN_C_ROOTQ").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.root_mode);
    opts_c.use_q_fpu = env_on("LINN_C_Q_FPU");
    opts_c.q_fpu_offset = std::env::var("LINN_C_Q_OFFSET").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.q_fpu_offset);
    opts_c.q_fpu_alpha = std::env::var("LINN_C_Q_ALPHA").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.q_fpu_alpha);
    opts_c.err_cpuct_scale = std::env::var("LINN_C_ERR_CPUCT").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.err_cpuct_scale);
    opts_c.root_floor_topk = std::env::var("LINN_C_ROOT_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.root_floor_topk);
    opts_c.root_floor_div = std::env::var("LINN_C_ROOT_FLOOR_DIV").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.root_floor_div);
    opts_c.cheap_veto = std::env::var_os("LINN_CHEAP_VETO").is_some();
    opts_c.cheap_veto_cp = std::env::var("LINN_CHEAP_VETO_CP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.cheap_veto_cp);
    opts_c.cheap_ab_nodes = std::env::var("LINN_CHEAP_AB_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.cheap_ab_nodes);
    opts_c.lcb_z = std::env::var("LINN_C_LCB_Z").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.lcb_z);
    opts_c.lcb_sigma0 = std::env::var("LINN_C_LCB_SIGMA0").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.lcb_sigma0);
    if let Ok(v) = std::env::var("LINN_C_RECURSIVE_BACKUP") { opts_c.recursive_backup = v != "0"; }
    if std::env::var_os("LINN_C_BACKUP_BETA").is_some() { opts_c.recursive_backup = true; }
    opts_c.backup_beta = std::env::var("LINN_C_BACKUP_BETA").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.backup_beta);
    if std::env::var_os("LINN_C_BACKUP_RAMP").is_some() { opts_c.recursive_backup = true; }
    opts_c.backup_beta_ramp = std::env::var("LINN_C_BACKUP_RAMP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.backup_beta_ramp);
    opts_c.backup_conf_k = std::env::var("LINN_C_BACKUP_CONF_K").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.backup_conf_k);
    opts_c.q_init_weight = std::env::var("LINN_C_Q_INIT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.q_init_weight);
    opts_c.raw_err_gamma = std::env::var("LINN_C_RAW_ERR_GAMMA").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.raw_err_gamma);
    if let Ok(v) = std::env::var("LINN_C_MATE2") { opts_c.use_mate2 = v != "0"; }
    opts_c.mate2_cap = std::env::var("LINN_C_MATE2_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.mate2_cap);
    opts_c.gumbel_k = std::env::var("LINN_C_GUMBEL_K").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.gumbel_k);
    opts_c.gumbel_cscale = std::env::var("LINN_C_GUMBEL_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.gumbel_cscale);
    opts_c.pv_inject = std::env::var("LINN_C_PV_INJECT").map_or(false, |v| v != "0");
    opts_c.pv_inject_cp = std::env::var("LINN_C_PV_INJECT_CP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.pv_inject_cp);
    opts_c.pv_inject_ab_nodes = std::env::var("LINN_C_PV_INJECT_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.pv_inject_ab_nodes);
    opts_c.pv_inject_pst_pct = std::env::var("LINN_C_PV_INJECT_PST").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.pv_inject_pst_pct);
    opts_c.policy_temp = std::env::var("LINN_C_POLICY_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.policy_temp);
    opts_c.cpuct_log_factor = std::env::var("LINN_C_CPUCT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.cpuct_log_factor);
    opts_c.opp_tact_floor_k = std::env::var("LINN_C_OPP_TACT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.opp_tact_floor_k);
    opts_c.opp_tact_min_node_visits = std::env::var("LINN_C_OPP_TACT_MINV").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.opp_tact_min_node_visits);
    opts_c.opp_tact_min_depth = std::env::var("LINN_C_OPP_TACT_MINDEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.opp_tact_min_depth);
    opts_c.sibling_refute_floor = std::env::var("LINN_C_SIBLING_REFUTE_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.sibling_refute_floor);
    if let Ok(v) = std::env::var("LINN_C_SUBTREE_DECAY") { opts_c.subtree_decay = v != "0"; }
    opts_c.threads = std::env::var("LINN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.threads);
    let (vlm, vlv) = fast_search::vl_from_env();
    opts_c.vl_mode = vlm;
    opts_c.vl_value = vlv;
    // Mode D (brainstorm §3): student-node cap decoupled from the PAWN
    // budget; LINN_D_NODES overrides, else 500 student nodes per eval slot.
    let mut opts_d = fast_search::SearchDOptions::default();
    opts_d.node_cap = std::env::var("LINN_D_NODES").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| (fast_budget as u64).saturating_mul(500).max(1));
    opts_d.use_ctx_net_as_student = std::env::var("LINN_D_STUDENT").map_or(false, |v| v != "0");

    let mut ply = 0usize;
    loop {
        if ply >= pz.moves.len() {
            return true;
        }
        if ply % 2 == 0 {
            let mv = parse_uci(hist.board(), &pz.moves[ply]);
            hist.play(mv);
        } else {
            let board = hist.board().clone();
            let legal = hist.legal_moves();
            if legal.is_empty() {
                return false;
            }
            let pick = match mode {
                "s1" => {
                    let (logits, _) = net.eval_legal(&board, &legal);
                    let best = logits.iter().enumerate()
                        .max_by(|a, b| policy::cmp_f32(*a.1, *b.1)).unwrap().0;
                    legal[best]
                }
                "a" => fast_search::search_a(&mut ctx, Some(&hist), &board, &opts_a).0.unwrap(),
                "ab" | "ab2" => fast_search::search_ab(&mut ctx, Some(&hist), &board, &opts_ab).0.unwrap(),
                "c" => fast_search::search_c(&mut ctx, Some(&hist), &board, &opts_c).0.unwrap(),
                "d" => fast_search::search_d(&mut ctx, Some(&hist), &board, &opts_d).0.unwrap(),
                "mcts" => {
                    let s = searcher.as_mut().unwrap();
                    let (dist, _) = s.run_with_stats(&board, sims);
                    dist.iter().max_by_key(|&&(_, n)| n).map(|&(m, _)| m)
                        .expect("mcts returned no move")
                }
                other => panic!("bad --mode {other} (want s1|a|ab|ab2|c|d|mcts)"),
            };
            let correct = pick == parse_uci(&board, &pz.moves[ply]);
            hist.play(pick);
            if !correct {
                let mate = hist.legal_moves().is_empty() && fast_search::in_check(hist.board());
                return mate;
            }
        }
        ply += 1;
    }
}

fn arg_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name)
        .map(|i| args[i + 1].as_str())
        .or_else(|| args.iter().find_map(|a| a.strip_prefix(&format!("{name}="))))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: puzzles_fast <net.bin> <puzzles.csv> --mode=s1|a|ab|ab2|mcts [--limit=N] [--workers=8] [--fast-lambda=0.03] [--sims=50]");
        std::process::exit(2);
    }
    let net_path = args[1].clone();
    let csv_path = args[2].clone();
    let mode = arg_flag(&args, "--mode").unwrap_or("s1").to_string();
    let limit: usize = arg_flag(&args, "--limit").and_then(|s| s.parse().ok()).unwrap_or(0);
    let workers: usize = arg_flag(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(8);
    let fast_lambda: f32 = arg_flag(&args, "--fast-lambda").and_then(|s| s.parse().ok()).unwrap_or(0.03);
    let fast_budget: usize = arg_flag(&args, "--fast-budget").and_then(|s| s.parse().ok()).unwrap_or(16);
    let fast_cpuct: f32 = arg_flag(&args, "--fast-cpuct").and_then(|s| s.parse().ok()).unwrap_or(1.5);
    let fast_fpu: f32 = arg_flag(&args, "--fast-fpu").and_then(|s| s.parse().ok()).unwrap_or(0.3);
    let sims: usize = arg_flag(&args, "--sims").and_then(|s| s.parse().ok()).unwrap_or(50);
    let qdepth: usize = arg_flag(&args, "--qdepth").and_then(|s| s.parse().ok()).unwrap_or(3);
    let qweight: f32 = arg_flag(&args, "--qweight").and_then(|s| s.parse().ok()).unwrap_or(0.7);

    let net = match pawn_net::Model::load(&net_path).expect("load net") {
        pawn_net::Model::Pawn(pn) => Arc::new(pn),
        pawn_net::Model::Nano(_) => panic!("puzzles_fast needs a PAWN net"),
    };
    let puzzles = load_puzzles(&csv_path, limit);
    println!("puzzles_fast mode={mode} n={} workers={workers}", puzzles.len());
    let t0 = std::time::Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let solved: Vec<bool> = pool.install(|| {
        puzzles.par_iter()
            .map(|pz| solve_one(&net, pz, &mode, fast_lambda, fast_budget, fast_cpuct, fast_fpu, sims, qdepth, qweight))
            .collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    let total: usize = solved.iter().filter(|&&s| s).count();
    println!("puzzles mode={mode}: solved={total}/{} ({:.2}%) in {elapsed:.0}s",
        solved.len(), 100.0 * total as f64 / solved.len().max(1) as f64);
    // Hard-set extraction (§15): write unsolved puzzles back out in the
    // same CSV shape so they can be re-run as a non-saturated gate
    // (--misses-out=misses.csv). PuzzleIds become miss<index>.
    if let Some(mp) = arg_flag(&args, "--misses-out") {
        let mut out = String::from("PuzzleId,Rating,PGN,Solution,FEN,Moves\n");
        for (i, (pz, &s)) in puzzles.iter().zip(solved.iter()).enumerate() {
            if !s {
                out.push_str(&format!("miss{i},{},-,-,{},{}\n", pz.rating, pz.fen, pz.moves.join(" ")));
            }
        }
        std::fs::write(mp, out).expect("write misses-out");
        println!("wrote {} misses to {mp}", solved.iter().filter(|&&s| !s).count());
    }
    for lo in (0..3200).step_by(400) {
        let (mut hit, mut n) = (0usize, 0usize);
        for (pz, &s) in puzzles.iter().zip(solved.iter()) {
            if pz.rating >= lo && pz.rating < lo + 400 {
                n += 1;
                hit += s as usize;
            }
        }
        if n > 0 {
            println!("  band {lo}-{}: {hit}/{n} ({:.1}%)", lo + 399, 100.0 * hit as f64 / n as f64);
        }
    }
    let _ = Color::White; // silence unused-import style lints on some toolchains
}
