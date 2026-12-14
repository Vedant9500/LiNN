//! Parallel Stockfish match runner for fast-search modes (docs/09 §10.5).
//!
//! Plays paired-color games from startpos: model (searchless / Search A /
//! Search B over a loaded PAWN net) vs Stockfish at `UCI_LimitStrength`
//! levels, 50 ms/move. Opening plies are temperature-sampled for variety
//! (pawn `play.py` protocol); midgame moves are the deterministic search
//! choice. Per-game records (JSONL, python-audit compatible) carry W/D/L,
//! termination, final FEN and move list; the summary reports per-level
//! score/perf, threefold-draw %, avg NN evals/move and model ms/move, and
//! an MLE Elo on the SF scale (raw; run `audit_repetitions.py` for the
//! repetition-corrected number).
//!
//! Usage: `match_fast <net.bin> --mode=a|b|searchless [--levels 1600 1900 2200 2500]`
//!   `[--games=100] [--workers=8] [--stockfish=path] [--movetime-ms=50]`
//!   `[--fast-budget=16] [--open-plies=8] [--temp=0.5] [--out=path.jsonl]` (`--games` is per level)

use cozy_chess::{Board, Color};
use linn::fast_search::{self, EvalCtx};
use linn::pawn_net::{self, PawnNet};
use linn::policy::cmp_f32;
use linn::HistoryBoard;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ---------- minimal UCI client ----------

struct Sf {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Sf {
    fn spawn(path: &str, level: i32, sf_nodes: u64) -> Sf {
        let mut child = Command::new(path)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
            .spawn().unwrap_or_else(|e| panic!("spawn stockfish {path}: {e}"));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut sf = Sf { child, stdin, stdout };
        sf.cmd("uci");
        sf.until("uciok");
        if sf_nodes == 0 {
            // Movetime mode: LimitStrength at `level`. Fixed-node mode
            // (sf_nodes > 0) runs full-strength SF with a node cap —
            // deterministic and tunable to a ~50% Lily score, which is
            // where match statistics have maximal discriminating power.
            sf.cmd("setoption name UCI_LimitStrength value true");
            sf.cmd(&format!("setoption name UCI_Elo value {level}"));
        }
        sf.cmd("setoption name Threads value 1");
        sf.cmd("setoption name Hash value 16");
        sf.cmd("isready");
        sf.until("readyok");
        sf
    }

    fn cmd(&mut self, s: &str) {
        writeln!(self.stdin, "{s}").expect("sf write");
        self.stdin.flush().expect("sf flush");
    }

    fn until(&mut self, needle: &str) {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).expect("sf read");
            assert!(n > 0, "stockfish died waiting for {needle}");
            if line.contains(needle) {
                break;
            }
        }
    }

    fn bestmove_token(&mut self, moves_uci: &[String], movetime_ms: u32, sf_nodes: u64) -> String {
        let mut pos = String::from("position startpos");
        if !moves_uci.is_empty() {
            pos.push_str(" moves ");
            pos.push_str(&moves_uci.join(" "));
        }
        self.cmd(&pos);
        if sf_nodes > 0 {
            self.cmd(&format!("go nodes {sf_nodes}"));
        } else {
            self.cmd(&format!("go movetime {movetime_ms}"));
        }
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).expect("sf read");
            assert!(n > 0, "stockfish died during search");
            if let Some(rest) = line.trim().strip_prefix("bestmove ") {
                return rest.split_whitespace().next().unwrap_or("(none)").to_string();
            }
        }
    }

    fn quit(mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

// ---------- tiny deterministic RNG (opening sampling) ----------

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E3779B97F4A7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5BB);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn sample_opening(ctx: &mut EvalCtx, board: &Board, legal: &[cozy_chess::Move], temp: f32, rng: &mut Rng) -> cozy_chess::Move {
    let ev = ctx.eval_one(board, legal);
    if temp <= 0.0 {
        let i = ev.logits.iter().enumerate()
            .max_by(|a, b| cmp_f32(*a.1, *b.1)).unwrap().0;
        return legal[i];
    }
    let w: Vec<f32> = ev.probs.iter().map(|p| p.powf(1.0 / temp)).collect();
    let s: f32 = w.iter().sum();
    let mut r = rng.next_f32() * s;
    for (i, x) in w.iter().enumerate() {
        r -= *x;
        if r <= 0.0 {
            return legal[i];
        }
    }
    legal[w.len() - 1]
}

// ---------- game ----------

#[derive(Clone, Debug)]
struct Task { idx: usize, level: i32, model_white: bool }

#[derive(Debug)]
struct GameOut {
    idx: usize,
    level: i32,
    model_white: bool,
    res: &'static str,        // absolute 1-0 / 0-1 / 1/2-1/2
    termination: &'static str,
    final_fen: String,
    moves: Vec<String>,
    model_moves: usize,
    nn_evals: usize,
    model_ms: f64,
}

fn play_game(
    net: &Arc<PawnNet>, task: &Task, mode: &str, sf_path: &str,
    movetime_ms: u32, sf_nodes: u64, fast_budget: usize, fast_lambda: f32, fast_cpuct: f32, fast_fpu: f32,
    open_plies: usize, temp: f32, seed: u64,
) -> GameOut {
    let mut sf = Sf::spawn(sf_path, task.level, sf_nodes);
    let mut hist = HistoryBoard::startpos();
    let mut ctx = EvalCtx::new(net, fast_search::DEFAULT_CACHE_CAP);
    let mut rng = Rng(seed ^ (task.idx as u64).wrapping_mul(0xD1B54A32D192ED03));
    let mut moves_uci: Vec<String> = Vec::new();
    let (mut nn_total, mut model_moves, mut model_ms) = (0usize, 0usize, 0.0f64);
    let opts_a = fast_search::SearchAOptions::default();
    let mut opts_b = fast_search::SearchBOptions::default();
    opts_b.budget_nn = fast_budget;
    let mut opts_ab = fast_search::SearchABOptions::default();
    opts_ab.budget_nn = fast_budget;
    opts_ab.lambda = fast_lambda;
    opts_ab.tight_gate = mode == "ab2";
    let mut opts_c = fast_search::SearchCOptions::default();
    opts_c.budget_nn = fast_budget;
    opts_c.c_puct = fast_cpuct;
    opts_c.fpu_reduction = fast_fpu;
    // Screening toggles (env), same as puzzles_fast.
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
    opts_c.cheap_veto = std::env::var_os("LINN_CHEAP_VETO").is_some();
    opts_c.cheap_veto_cp = std::env::var("LINN_CHEAP_VETO_CP").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.cheap_veto_cp);
    opts_c.cheap_ab_nodes = std::env::var("LINN_CHEAP_AB_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(opts_c.cheap_ab_nodes);
    let mut opts_d = fast_search::SearchDOptions::default();
    opts_d.node_cap = std::env::var("LINN_D_NODES").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| (fast_budget as u64).saturating_mul(500).max(1));
    opts_d.use_ctx_net_as_student = std::env::var("LINN_D_STUDENT").map_or(false, |v| v != "0");

    while hist.plies() < 400 {
        use linn::board::GameOutcome;
        if hist.outcome() != GameOutcome::Ongoing {
            break;
        }
        let board = hist.board().clone();
        let stm_white = board.side_to_move() == Color::White;
        let mv = if stm_white == task.model_white {
            let legal = hist.legal_moves();
            let t = Instant::now();
            let evals_before = ctx.nn_evals;
            let pick = if (hist.plies() as usize) < open_plies {
                Some(sample_opening(&mut ctx, &board, &legal, temp, &mut rng))
            } else {
                match mode {
                    "a" => fast_search::search_a(&mut ctx, Some(&hist), &board, &opts_a).0,
                    "b" => fast_search::search_b(&mut ctx, Some(&hist), &board, &opts_b).0,
                    "ab" | "ab2" => fast_search::search_ab(&mut ctx, Some(&hist), &board, &opts_ab).0,
                    "c" => fast_search::search_c(&mut ctx, Some(&hist), &board, &opts_c).0,
                    "d" => fast_search::search_d(&mut ctx, Some(&hist), &board, &opts_d).0,
                    _ => fast_search::searchless_move(&mut ctx, Some(&hist), &board).0,
                }
            };
            nn_total += ctx.nn_evals - evals_before;
            model_moves += 1;
            model_ms += t.elapsed().as_secs_f64() * 1000.0;
            pick.expect("model returned no move in a live position")
        } else {
            let tok = sf.bestmove_token(&moves_uci, movetime_ms, sf_nodes);
            cozy_chess::util::parse_uci_move(&board, &tok)
                .unwrap_or_else(|_| panic!("SF bestmove {tok} unparseable at {}", board))
        };
        moves_uci.push(cozy_chess::util::display_uci_move(&board, mv).to_string());
        hist.play(mv);
    }
    sf.quit();

    use linn::board::GameOutcome;
    let (res_static, term_static): (&'static str, &'static str) = match hist.outcome() {
        GameOutcome::WhiteWins => ("1-0", "checkmate"),
        GameOutcome::BlackWins => ("0-1", "checkmate"),
        GameOutcome::Draw("threefold") => ("1/2-1/2", "threefold_repetition"),
        GameOutcome::Draw("fifty-move") => ("1/2-1/2", "fifty_move"),
        GameOutcome::Draw("material") => ("1/2-1/2", "insufficient_material"),
        GameOutcome::Draw(_) => ("1/2-1/2", "stalemate"),
        GameOutcome::Ongoing => ("1/2-1/2", "move_cap"),
    };
    GameOut {
        idx: task.idx, level: task.level, model_white: task.model_white,
        res: res_static, termination: term_static,
        final_fen: hist.board().to_string(), moves: moves_uci,
        model_moves, nn_evals: nn_total, model_ms,
    }
}

/// Live progress: per-level W/D/L updated on each game completion,
/// printed every 10 games with elapsed/ETA (tail -f friendly).
struct Progress {
    done: AtomicUsize,
    total: usize,
    levels: Vec<i32>,
    t0: Instant,
    stats: Mutex<HashMap<i32, (usize, usize, usize, usize, usize, f64)>>, // w,d,l,nn,model_moves,ms
}

fn fmt_dur(secs: f64) -> String {
    let s = secs.round() as u64;
    if s < 3600 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{}h{}m", s / 3600, (s % 3600) / 60)
    }
}

impl Progress {
    fn new(levels: Vec<i32>, total: usize) -> Self {
        Self { done: AtomicUsize::new(0), total, levels, t0: Instant::now(),
               stats: Mutex::new(HashMap::new()) }
    }

    fn on_complete(&self, out: &GameOut) {
        let model_won = (out.model_white && out.res == "1-0")
            || (!out.model_white && out.res == "0-1");
        {
            let mut st = self.stats.lock().unwrap();
            let e = st.entry(out.level).or_insert((0, 0, 0, 0, 0, 0.0));
            if out.res == "1/2-1/2" {
                e.1 += 1;
            } else if model_won {
                e.0 += 1;
            } else {
                e.2 += 1;
            }
            e.3 += out.nn_evals;
            e.4 += out.model_moves;
            e.5 += out.model_ms;
        }
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if done % 10 == 0 || done == self.total {
            let el = self.t0.elapsed().as_secs_f64();
            let eta = if done > 0 { el / done as f64 * (self.total - done) as f64 } else { 0.0 };
            let st = self.stats.lock().unwrap();
            let parts: Vec<String> = self.levels.iter().map(|lvl| {
                let (w, d, l, nn, mm, ms) = st.get(lvl).copied().unwrap_or((0, 0, 0, 0, 0, 0.0));
                let n = w + d + l;
                let score = if n > 0 { (w as f64 + 0.5 * d as f64) / n as f64 } else { 0.0 };
                format!("SF{lvl}: +{w} ={d} -{l} ({score:.3}, nn {:.1}, {:.0}ms)",
                    nn as f64 / mm.max(1) as f64, ms / mm.max(1) as f64)
            }).collect();
            println!("progress {done}/{} ({:.0}%) elapsed {} eta ~{} | {}",
                self.total, 100.0 * done as f64 / self.total.max(1) as f64,
                fmt_dur(el), fmt_dur(eta), parts.join(" | "));
            let _ = std::io::stdout().flush();
        }
    }
}

fn mle_elo(results: &[(i32, f64, usize)]) -> i32 {
    let mut best = 0i32;
    let mut best_ll = f64::NEG_INFINITY;
    for r in 600..3400 {
        let mut ll = 0.0f64;
        for &(opp, s, n) in results {
            let p = 1.0 / (1.0 + 10f64.powf((opp - r) as f64 / 400.0));
            ll += n as f64 * (s * p.ln() + (1.0 - s) * (1.0 - p).ln());
        }
        if ll > best_ll {
            best_ll = ll;
            best = r;
        }
    }
    best
}

fn arg_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name)
        .map(|i| args[i + 1].as_str())
        .or_else(|| args.iter().find_map(|a| a.strip_prefix(&format!("{name}="))))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: match_fast <net.bin> --mode=a|b|searchless [--levels 1600 1900 2200 2500] [--games=100] [--workers=8] [--stockfish=path] [--movetime-ms=50] [--fast-budget=16] [--open-plies=8] [--temp=0.5] [--out=path]");
        std::process::exit(2);
    }
    let net_path = args[1].clone();
    let mode = arg_flag(&args, "--mode").unwrap_or("searchless").to_string();
    assert!(["a", "b", "ab", "ab2", "c", "d", "searchless"].contains(&mode.as_str()), "bad --mode {mode}");
    let levels: Vec<i32> = {
        // --levels takes every following non-flag token (or =1600,1900,...).
        let mut lv: Vec<i32> = Vec::new();
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--levels" {
                let mut j = i + 1;
                while j < args.len() && !args[j].starts_with("--") {
                    lv.push(args[j].parse().expect("bad level"));
                    j += 1;
                }
                break;
            }
            if let Some(v) = args[i].strip_prefix("--levels=") {
                lv = v.split(',').map(|x| x.parse().expect("bad level")).collect();
                break;
            }
            i += 1;
        }
        if lv.is_empty() { vec![1600, 1900, 2200, 2500] } else { lv }
    };
    let games: usize = arg_flag(&args, "--games").and_then(|s| s.parse().ok()).unwrap_or(100);
    let workers: usize = arg_flag(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(8);
    let movetime_ms: u32 = arg_flag(&args, "--movetime-ms").and_then(|s| s.parse().ok()).unwrap_or(50);
    let sf_nodes: u64 = arg_flag(&args, "--sf-nodes").and_then(|s| s.parse().ok()).unwrap_or(0);
    let fast_budget: usize = arg_flag(&args, "--fast-budget").and_then(|s| s.parse().ok()).unwrap_or(16);
    let fast_lambda: f32 = arg_flag(&args, "--fast-lambda").and_then(|s| s.parse().ok()).unwrap_or(0.03);
    let fast_cpuct: f32 = arg_flag(&args, "--fast-cpuct").and_then(|s| s.parse().ok()).unwrap_or(1.5);
    let fast_fpu: f32 = arg_flag(&args, "--fast-fpu").and_then(|s| s.parse().ok()).unwrap_or(0.3);
    let open_plies: usize = arg_flag(&args, "--open-plies").and_then(|s| s.parse().ok()).unwrap_or(8);
    let temp: f32 = arg_flag(&args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let seed: u64 = arg_flag(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(0);
    let sf_path = arg_flag(&args, "--stockfish")
        .unwrap_or("/tmp/opencode/sf19/stockfish/stockfish-linux-x86-64-universal").to_string();
    let out_path = arg_flag(&args, "--out").map(str::to_string);

    let net = match pawn_net::Model::load(&net_path).expect("load net") {
        pawn_net::Model::Pawn(pn) => Arc::new(pn),
        pawn_net::Model::Nano(_) => panic!("match_fast needs a PAWN net"),
    };
    let mut tasks: Vec<Task> = Vec::new();
    let mut idx = 0usize;
    for &level in &levels {
        for g in 0..games {
            tasks.push(Task { idx, level, model_white: g % 2 == 0 });
            idx += 1;
        }
    }
    println!("match_fast mode={mode} budget={fast_budget} lambda={fast_lambda} net={net_path} games/level={games} levels={levels:?} workers={workers} movetime={movetime_ms}ms sf_nodes={sf_nodes} total_games={}", tasks.len());
    let progress = Arc::new(Progress::new(levels.clone(), tasks.len()));
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let results: Vec<GameOut> = pool.install(|| {
        tasks.par_iter().map(|task| {
            let out = play_game(&net, task, &mode, &sf_path, movetime_ms, sf_nodes, fast_budget, fast_lambda, fast_cpuct, fast_fpu, open_plies, temp, seed);
            progress.on_complete(&out);
            out
        }).collect()
    });
    let elapsed = t0.elapsed().as_secs_f64();
    println!("played {} games in {elapsed:.0}s", results.len());

    if let Some(p) = &out_path {
        let mut sorted: Vec<&GameOut> = results.iter().collect();
        sorted.sort_by_key(|r| r.idx);
        let mut f = std::fs::File::create(p).expect("create out");
        for r in &sorted {
            writeln!(f, "{}", serde_json::json!({
                "level": r.level, "model_white": r.model_white, "res": r.res,
                "termination": r.termination, "final_fen": r.final_fen,
                "plies": r.moves.len(), "moves": r.moves,
                "nn_evals": r.nn_evals, "model_ms": r.model_ms,
            })).expect("write out");
        }
        println!("wrote {p}");
    }

    // Summary per level.
    let mut mle_input: Vec<(i32, f64, usize)> = Vec::new();
    let mut tot_rep = 0usize;
    for &level in &levels {
        let sub: Vec<&GameOut> = results.iter().filter(|r| r.level == level).collect();
        let (mut w, mut d, mut l) = (0usize, 0usize, 0usize);
        let mut rep = 0usize;
        let (mut nn, mut mm, mut ms) = (0usize, 0usize, 0.0f64);
        for r in &sub {
            let model_won = (r.model_white && r.res == "1-0") || (!r.model_white && r.res == "0-1");
            if r.res == "1/2-1/2" {
                d += 1;
                if r.termination == "threefold_repetition" { rep += 1; }
            } else if model_won {
                w += 1;
            } else {
                l += 1;
            }
            nn += r.nn_evals;
            mm += r.model_moves;
            ms += r.model_ms;
        }
        tot_rep += rep;
        let n = sub.len().max(1);
        let score = (w as f64 + 0.5 * d as f64) / n as f64;
        let perf = level as f64 + 400.0 * (score.max(1e-3) / (1.0 - score).max(1e-3)).log10();
        println!("vs SF {level}: +{w} ={d} -{l} score {score:.3} perf {perf:.0} threefold {rep}/{n} ({:.0}%) avg_nn/move {:.2} model_ms/move {:.1}",
            100.0 * rep as f64 / n as f64,
            nn as f64 / mm.max(1) as f64, ms / mm.max(1) as f64);
        mle_input.push((level, score, sub.len()));
    }
    println!("total threefold: {tot_rep}/{} ({:.1}%)", results.len(),
        100.0 * tot_rep as f64 / results.len().max(1) as f64);
    let _ = std::io::stdout().flush();
    println!("estimated Elo (SF scale, raw): {}", mle_elo(&mle_input));
}
