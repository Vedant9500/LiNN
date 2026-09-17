//! Self-play and gates: the net plays itself or a mode-matched opponent.
//!
//! Usage: `selfplay <net.bin> [games=1] [out.pgn] [--temp=0.5] [--seed=1]`
//!   `[--sims=50] [--w-sims=50] [--b-sims=50] [--server=127.0.0.1:9876]`
//!   `[--wmode=search|oneply] [--bmode=...] [--workers=8] [--greedy-after=20]`
//!   `[--book=on|off] [--book-frac=1.0] [--book-only=3,12] [--gen=G0-dry]`
//!   `[--log=out.jsonl] [--dir-alpha=0.0] [--dir-eps=0.0] [--c-puct=1.5]`
//!   `[--n-min=20] [--entropy-thresh=1.5]`
//! Modes default from --sims (0 → one-ply, N → search). Mixed modes run a
//! gate with switched sides: games pair up (2k, 2k+1) on the SAME book
//! opening with colors reversed (CCRL/TCEC practice — never grind startpos).
//! `--w-sims/--b-sims` override the per-side cap for R9.3 handicap games
//! (candidate@50 vs champ@200); the sim count travels WITH the player on
//! the swap, so each side gets both colors at each budget.
//! `--opp-net=<bin> [--opp-server=..]` plays cross-net games (R7/R9:
//! H2H tournaments, PFSP archive games, exploiter-vs-main): white uses the
//! opp net on odd (swapped) games, main net on even ones — nets always
//! opposed, colors always alternate. Each net needs its eval server
//! (one server per weight file; share a GPU, separate ports).
//! Book = 26 ECO lines played verbatim from move 1 (full PGN, true history).
//! `--book-file=book.txt` swaps in a bigger pool (ECO\tName\tuci... per
//! line, see training/make_book.py; every line replay-validated at load).
//! `--book-frac` plays only that fraction of pairs from the book (R6: 0.3 in
//! the league; default 1.0 preserves the old gate behavior).
//! `--book-only=3,12` restricts book pairs to those line indices (R7
//! exploiters: 3=Sicilian Dragon, 12=Scotch Game — NNUE E-suite lines).
//! `--prelude=N` (R6a) plays N uniform-random legal moves after the book
//! (or from startpos when no book). Policy-independent by construction:
//! when the supervised policy is near-delta (P~0.99, e.g. micro-g2 1.g3),
//! temp/Dirichlet sampling cannot diversify, so the harness RNG (seeded per
//! game) supplies unique lines instead — occasionally one-sided, which is
//! conversion technique practice, not a bug.
//! `--contempt=X` (R6b) scores search-internal terminal draws as −X for the
//! side that allowed them (mates unchanged). Net evals and PGN labels stay
//! calibrated (R4) — only visit shaping moves. Harness-level: identical for
//! all nets in a generation (R1 fairness).
//! `--qdepth=N` (R3.4) blends material quiescence (captures/checks/promos,
//! MVV-LVA, stand pat) 50/50 into backed-up values. No net calls (free
//! under R1), identical code for all nets. Default 0 = off.
//! `--resign-v=-0.9 --resign-streak=4 --resign-min-ply=16` (R8b AZ
//! resignation): side to move resigns after 4 consecutive searched moves
//! with q_root AND best_q under -0.9 (≈5% winrate). `--resign-streak=0`
//! (default) disables. Every 10th game never resigns (false-positive
//! audit). PGN movetext ends `{White resigns}` / `{Black resigns}`.
//! AZ-style temperature: sample while plies < greedy-after, argmax after.
//! Games run on a scoped thread pool (--workers); the GPU server batches
//! across workers. Every move comes from the legal list: PGN legal by
//! construction.
//!
//! League accounting (08_SELFPLAY R1/R3/R5/R8/R10):
//! - Every search move logs one JSONL row (`--log`): sims_used/entropy/
//!   top1%/stop_reason/uncertain flag. `sims_used <= sims_max` always.
//! - PGN headers carry Gen/SimsUsedAvg/TeacherQuotaUsed/Seed/BookLine.
//!   `TeacherQuotaUsed` is 0.00 until the R5 rescore step exists.
//! - Won adjudication by deep teacher (|cp|>800 x4, R8) is NOT in this
//!   binary yet: games end by mate/stalemate/fifty/threefold/material
//!   (HistoryBoard) or a 600-ply adjudicated draw. Shallow eval never
//!   adjudicates — same rule, narrower implementation.

use cozy_chess::{Color, Move};
use linn::{net, openings, policy, search, GameOutcome, HistoryBoard};
use std::sync::mpsc;

struct Spec {
    no: u64,
    seed: u64,
    wsearch: bool,
    bsearch: bool,
    w_sims: usize,
    b_sims: usize,
    /// Cross-net game: white plays the opp net (odd/swap games), black main.
    /// False always in self-play (single net, both sides).
    w_opp: bool,
    opening: Option<usize>, // None = startpos
    white_name: String,
    black_name: String,
}

struct Cfg {
    temp: f32,
    greedy_after: u32,
    max_plies: u32,
    gen: String,
    c_puct: f32,
    dir_alpha: f32,
    dir_eps: f32,
    top_k: usize,
    n_min: usize,
    entropy_thresh: f32,
    prelude: u32,
    contempt: f32,
    qdepth: usize,
    qweight: f32,
    local: bool,
    value_head: search::ValueHead,
    /// R8b AZ resignation: side to move resigns after this many CONSECUTIVE
    /// searched moves with q_root AND best_q under `resign_v` (both
    /// side-to-move-relative, [-1,1] WDL units; -0.9 ≈ AZ's 5% winrate).
    /// `0` disables (gates/tests, old behavior). Only past `resign_min_ply`
    /// halfmoves; every 10th game never resigns (AZ 10% no-resign audit for
    /// the false-positive rate). Resigned games keep the result label (R4)
    /// — only the unplayed tail is cut.
    resign_v: f32,
    resign_streak: u32,
    resign_min_ply: u32,
}

/// R8b resign streak: +1 per consecutive losing search, reset on a
/// non-losing (or stat-less one-ply) move. Pure for unit tests.
fn resign_update(streak: u32, losing: Option<bool>) -> u32 {
    match losing {
        Some(true) => streak + 1,
        _ => 0,
    }
}

/// One book line: display name + UCI moves from startpos.
struct BookLine {
    name: String,
    moves: Vec<String>,
}

/// Load `--book-file` (ECO\tName\tu1 u2 ... per line, see
/// training/make_book.py) with fail-fast validation: every line replays
/// from startpos and every move must be legal. Panics with line number —
/// a bad book must kill the run at startup, never mid-datagen.
fn load_book(path: &str) -> Vec<BookLine> {
    let text = std::fs::read_to_string(path).expect("read --book-file");
    let mut lines = Vec::new();
    for (ln, row) in text.lines().enumerate() {
        let row = row.trim();
        if row.is_empty() {
            continue;
        }
        let mut parts = row.split('\t');
        let eco = parts.next().unwrap_or("?");
        let name = parts
            .next()
            .unwrap_or_else(|| panic!("book {path}:{}: want ECO\\tName\\tuci...", ln + 1));
        let moves: Vec<String> = parts
            .next()
            .unwrap_or("")
            .split_whitespace()
            .map(str::to_string)
            .collect();
        assert!(!moves.is_empty(), "book {path}:{} ({name}): no moves", ln + 1);
        let mut b = cozy_chess::Board::default();
        for u in &moves {
            let mv = openings::book_move(&b, u);
            let mut legal = Vec::new();
            b.generate_moves(|pm| {
                legal.extend(pm);
                false
            });
            assert!(legal.contains(&mv), "book {path}:{} ({name}): illegal {u}", ln + 1);
            b.play_unchecked(mv);
        }
        lines.push(BookLine { name: format!("{eco} {name}"), moves });
    }
    assert!(!lines.is_empty(), "book {path}: no lines");
    eprintln!("book {path}: {} lines", lines.len());
    lines
}

struct Done {
    no: u64,
    pgn: String,
    res: String,
    wsearch: bool,
    bsearch: bool,
    logs: Vec<String>,
    sims_total: u64,
    search_moves: u64,
    uncertain: u64,
    early_stops: u64,
    resigned: bool,
}

/// One move for the side to move: search (visits) or one-ply (policy).
/// Returns the move plus R3/R5 stats when search was used.
#[allow(clippy::too_many_arguments)]
fn choose_move(
    board: &cozy_chess::Board,
    nn: &net::Nano,
    searcher: Option<&mut search::Searcher<search::AnyEval<'_>>>,
    use_search: bool,
    rng: &mut policy::XorShift64,
    temp: f32,
    greedy_after: u32,
    plies: u32,
    sims: usize,
) -> (Move, Option<search::SearchStats>) {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    // Sample early (variety), greedy after (strength).
    let t = if plies < greedy_after { temp } else { 0.0 };
    if use_search {
        let (dist, stats) = searcher.expect("search side needs server").run_with_stats(board, sims);
        let i = if t <= 0.0 {
            dist.iter().enumerate().max_by_key(|&(_, &(_, n))| n).map(|(i, _)| i).unwrap()
        } else {
            let weights: Vec<f32> =
                dist.iter().map(|&(_, n)| (n as f32).powf(1.0 / t)).collect();
            let sum: f32 = weights.iter().sum();
            let norm: Vec<f32> = weights.iter().map(|&w| w / sum).collect();
            policy::sample_index(&norm, rng)
        };
        return (dist[i].0, Some(stats));
    }
    let black_stm = board.side_to_move() == Color::Black;
    let depth = if nn.n_depths > 0 { Some(nn.deepest_head()) } else { None };
    let full = nn.forward_full(&net::encode_planes(board), depth);
    let mut logits = nn.legal_logits_full(&full, black_stm, board, &legal);
    let i = if t <= 0.0 {
        policy::argmax_index(&logits)
    } else {
        for l in &mut logits {
            *l /= t;
        }
        policy::sample_index(&policy::softmax_over_legal(&logits), rng)
    };
    (legal[i], None)
}

fn result_str(o: &GameOutcome) -> String {
    match o {
        GameOutcome::WhiteWins => "1-0".to_string(),
        GameOutcome::BlackWins => "0-1".to_string(),
        GameOutcome::Draw(_) => "1/2-1/2".to_string(),
        GameOutcome::Ongoing => "*".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn to_pgn(
    game_no: u64,
    white: &str,
    black: &str,
    opening: &str,
    sans: &[String],
    result: &str,
    gen: &str,
    sims_avg: f32,
    seed: u64,
    comment: &str,
) -> String {
    let mut s = String::new();
    s.push_str(&format!("[Event \"LiNN {opening} {game_no}\"]\n"));
    s.push_str("[Site \"Local\"]\n");
    s.push_str("[Date \"2026.09.15\"]\n");
    s.push_str(&format!("[White \"{white}\"]\n"));
    s.push_str(&format!("[Black \"{black}\"]\n"));
    s.push_str(&format!("[Result \"{result}\"]\n"));
    // R8/R10 headers: no header → row excluded from training.
    s.push_str(&format!("[Gen \"{gen}\"]\n"));
    s.push_str(&format!("[SimsUsedAvg \"{sims_avg:.1}\"]\n"));
    s.push_str("[TeacherQuotaUsed \"0.00\"]\n");
    s.push_str(&format!("[Seed \"{seed}\"]\n"));
    s.push_str(&format!("[BookLine \"{opening}\"]\n\n"));
    for (i, san) in sans.iter().enumerate() {
        if i % 2 == 0 {
            s.push_str(&format!("{}. ", i / 2 + 1));
        }
        s.push_str(san);
        s.push(' ');
    }
    if !comment.is_empty() {
        s.push_str(comment);
        s.push(' ');
    }
    s.push_str(result);
    s.push_str("\n\n");
    s
}

fn move_uci(mv: Move) -> String {
    format!("{}{}{}", mv.from, mv.to, mv.promotion.map(|p| match p {
        cozy_chess::Piece::Knight => "n",
        cozy_chess::Piece::Bishop => "b",
        cozy_chess::Piece::Rook => "r",
        cozy_chess::Piece::Queen => "q",
        _ => "",
    }).unwrap_or(""))
}

#[allow(clippy::too_many_arguments)]
fn play_one(
    nn: &net::Nano,
    server: &str,
    opp: Option<(&net::Nano, &str)>,
    spec: &Spec,
    cfg: &Cfg,
    book: &[BookLine],
    max_plies: u32,
) -> Done {
    let mut h = HistoryBoard::startpos();
    let mut rng = policy::XorShift64::new(spec.seed);
    let mut sans: Vec<String> = Vec::new();
    // Book moves verbatim (full movetext, true repetition history).
    let opening_name = match spec.opening {
        Some(oi) => {
            let line = &book[oi % book.len()];
            for u in &line.moves {
                let mv = openings::book_move(h.board(), u);
                sans.push(cozy_chess::util::display_san_move(h.board(), mv).to_string());
                h.play(mv);
            }
            line.name.clone()
        }
        None => "startpos".to_string(),
    };
    // R6a random prelude: uniform-random legal moves after the book (or
    // from startpos). Uses the per-game RNG, so every game opens uniquely
    // even when the policy is a delta function. Searchers are built lazily
    // below, so no tree state predates the prelude.
    for _ in 0..cfg.prelude {
        if !matches!(h.outcome(), GameOutcome::Ongoing) {
            break;
        }
        let mut legal = Vec::with_capacity(32);
        h.board().generate_moves(|pm| {
            legal.extend(pm);
            false
        });
        if legal.is_empty() {
            break;
        }
        let mv = legal[rng.below(legal.len())];
        sans.push(cozy_chess::util::display_san_move(h.board(), mv).to_string());
        h.play(mv);
    }
    // One searcher per NET per game (fresh trees bound the arena); each
    // advances along every played move (tree reuse within the game).
    // Constructed lazily only when that net has a search side, so
    // one-ply-only games never touch the server.
    // Single-capture closures (lifetime elision needs one borrow source):
    // local search borrows its net and serves the FiLM deepest head + cond
    // gather through the same tested path as infer; remote dials the server.
    let sopts = search::SearchOptions {
        sims: spec.w_sims.max(spec.b_sims),
        c_puct: cfg.c_puct,
        dirichlet_alpha: cfg.dir_alpha,
        dirichlet_eps: cfg.dir_eps,
        seed: spec.seed,
        top_k: cfg.top_k,
        n_min: cfg.n_min,
        entropy_thresh: cfg.entropy_thresh,
        contempt: cfg.contempt,
        qdepth: cfg.qdepth,
        qweight: cfg.qweight,
        value_head: cfg.value_head,
    };
    let mk_searcher_main = || {
        let eval = if cfg.local {
            search::AnyEval::Local(search::ScalarEval { net: nn })
        } else {
            search::AnyEval::Remote(search::ServerEval::connect(server).expect("eval server"))
        };
        search::Searcher::new(eval, sopts.clone())
    };
    // White's net: opp on swap games, else main. Black gets the other one
    // when an opp net is set, else main too (self-play).
    let white_opp = spec.w_opp && opp.is_some();
    let black_opp = !spec.w_opp && opp.is_some();
    let mut searcher_main = ((spec.wsearch && !white_opp) || (spec.bsearch && !black_opp))
        .then(mk_searcher_main);
    let mut searcher_opp = opp
        .filter(|_| (spec.wsearch && white_opp) || (spec.bsearch && black_opp))
        .map(|(onn, osrv)| {
            let eval = if cfg.local {
                search::AnyEval::Local(search::ScalarEval { net: onn })
            } else {
                search::AnyEval::Remote(search::ServerEval::connect(osrv).expect("eval server"))
            };
            search::Searcher::new(eval, sopts.clone())
        });
    let mut logs: Vec<String> = Vec::new();
    let (mut sims_total, mut search_moves, mut uncertain, mut early_stops) = (0u64, 0u64, 0u64, 0u64);
    let mut lose_streak = 0u32;
    for _ in sans.len() as u32..max_plies {
        match h.outcome() {
            GameOutcome::Ongoing => {}
            o => {
                let avg = if search_moves > 0 { sims_total as f32 / search_moves as f32 } else { 0.0 };
                return Done {
                    no: spec.no,
                    pgn: to_pgn(
                        spec.no,
                        &spec.white_name,
                        &spec.black_name,
                        &opening_name,
                        &sans,
                        &result_str(&o),
                        &cfg.gen,
                        avg,
                        spec.seed,
                        "",
                    ),
                    res: result_str(&o),
                    wsearch: spec.wsearch,
                    bsearch: spec.bsearch,
                    logs,
                    sims_total,
                    search_moves,
                    uncertain,
                    early_stops,
                    resigned: false,
                };
            }
        }
        let white_stm = h.board().side_to_move() == Color::White;
        let (use_search, sims) = if white_stm {
            (spec.wsearch, spec.w_sims)
        } else {
            (spec.bsearch, spec.b_sims)
        };
        // Side's net: opp net plays white on swap games (black otherwise).
        let side_opp = if white_stm { white_opp } else { black_opp };
        let side_nn = if side_opp { opp.map(|(n, _)| n).unwrap_or(nn) } else { nn };
        // Borrowck: pick the side's searcher mutably for this move only.
        let use_main_searcher = !side_opp;
        let plies = sans.len() as u32;
        let side = if white_stm { "w" } else { "b" };
        // Resolve the searcher first so the borrow ends before tree advance.
        let t_move = std::time::Instant::now();
        let (mv, stats) = {
            let s_ref: Option<&mut search::Searcher<search::AnyEval<'_>>> =
                if use_main_searcher { searcher_main.as_mut() } else { searcher_opp.as_mut() };
            choose_move(
                h.board(),
                side_nn,
                s_ref,
                use_search,
                &mut rng,
                cfg.temp,
                cfg.greedy_after,
                plies,
                sims,
            )
        };
        let ms = t_move.elapsed().as_secs_f32() * 1000.0;
        // R8b losing read for the resign streak (None on one-ply moves →
        // streak resets: only searched evidence may end a game).
        let mut losing: Option<bool> = None;
        if let Some(st) = stats {
            sims_total += st.sims_used as u64;
            search_moves += 1;
            uncertain += st.uncertain as u64;
            early_stops += (st.stop_reason == "early-stop") as u64;
            losing = Some(st.q_root < cfg.resign_v && st.best_q < cfg.resign_v);
            logs.push(format!(
                "{{\"game\":{},\"ply\":{},\"side\":\"{side}\",\"uci\":\"{}\",\"sims_used\":{},\"sims_max\":{},\"entropy\":{:.3},\"top1_pct\":{:.3},\"top2_pct\":{:.3},\"stop\":\"{}\",\"uncertain\":{},\"visits\":\"{}\",\"q\":{:.3},\"best_q\":{:.3},\"seed\":{},\"book\":\"{}\",\"gen\":\"{}\",\"ms\":{:.1}}}",
                spec.no,
                sans.len(),
                move_uci(mv),
                st.sims_used,
                st.sims_max,
                st.entropy,
                st.top1_pct,
                st.top2_pct,
                st.stop_reason,
                st.uncertain,
                st.visits,
                st.q_root,
                st.best_q,
                spec.seed,
                opening_name,
                cfg.gen,
                ms,
            ));
        }
        sans.push(cozy_chess::util::display_san_move(h.board(), mv).to_string());
        h.play(mv);
        // Advance BOTH trees along the real game (each net reuses its own).
        if let Some(s) = searcher_main.as_mut() {
            s.play_move(mv);
        }
        if let Some(s) = searcher_opp.as_mut() {
            s.play_move(mv);
        }
        // R8b AZ resignation: hopelessly-lost streak ends the game now —
        // the tail is all forced moves burning sims for no training signal.
        // Every 10th game is the no-resign audit (false-positive control).
        lose_streak = resign_update(lose_streak, losing);
        let audit = spec.no % 10 == 0;
        if cfg.resign_streak > 0 && !audit && lose_streak >= cfg.resign_streak
            && sans.len() as u32 >= cfg.resign_min_ply
        {
            let white_to_move = h.board().side_to_move() == Color::White;
            // Comment names the RESIGNER (grep "resigns" to audit).
            let (res, comment) = if white_to_move {
                ("0-1".to_string(), "{White resigns}")
            } else {
                ("1-0".to_string(), "{Black resigns}")
            };
            let avg = if search_moves > 0 { sims_total as f32 / search_moves as f32 } else { 0.0 };
            return Done {
                no: spec.no,
                pgn: to_pgn(
                    spec.no,
                    &spec.white_name,
                    &spec.black_name,
                    &opening_name,
                    &sans,
                    &res,
                    &cfg.gen,
                    avg,
                    spec.seed,
                    comment,
                ),
                res,
                wsearch: spec.wsearch,
                bsearch: spec.bsearch,
                logs,
                sims_total,
                search_moves,
                uncertain,
                early_stops,
                resigned: true,
            };
        }
    }
    let avg = if search_moves > 0 { sims_total as f32 / search_moves as f32 } else { 0.0 };
    Done {
        no: spec.no,
        pgn: to_pgn(spec.no, &spec.white_name, &spec.black_name, &opening_name, &sans, "1/2-1/2", &cfg.gen, avg, spec.seed, ""),
        res: "1/2-1/2".to_string(),
        wsearch: spec.wsearch,
        bsearch: spec.bsearch,
        logs,
        sims_total,
        search_moves,
        uncertain,
        early_stops,
        resigned: false,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: selfplay <net.bin> [games] [out.pgn] [--temp=1.0] [--seed=1] [--sims=50] [--w-sims=N] [--b-sims=N] [--server=..] [--opp-net=opp.bin] [--opp-server=..] [--wmode=..] [--bmode=..] [--workers=8] [--greedy-after=20] [--book=on|off] [--book-frac=1.0] [--book-only=3,12] [--book-file=book.txt] [--prelude=0] [--contempt=0.0] [--qdepth=0] [--gen=G0-dry] [--log=out.jsonl] [--dir-alpha=0.0] [--dir-eps=0.0] [--c-puct=1.5] [--top-k=16] [--n-min=20] [--entropy-thresh=1.5] [--resign-v=-0.9] [--resign-streak=0] [--resign-min-ply=16]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let mut temp = 1.0f32;
    let mut seed0 = 1u64;
    let mut sims = 50usize;
    let mut w_sims: Option<usize> = None;
    let mut b_sims: Option<usize> = None;
    let mut server = "127.0.0.1:9876".to_string();
    let mut local = false;
    let mut value_head = search::ValueHead::Wdl;
    let mut opp_net: Option<String> = None;
    let mut opp_server: Option<String> = None;
    let mut wmode = String::new();
    let mut bmode = String::new();
    let mut workers = 0usize;
    let mut greedy_after = 20u32;
    let mut book = true;
    let mut book_frac = 1.0f64;
    let mut book_only: Option<Vec<usize>> = None;
    let mut book_file: Option<String> = None;
    let mut gen = "G0-dry".to_string();
    let mut log_path: Option<String> = None;
    let mut dir_alpha = 0.0f32;
    let mut dir_eps = 0.0f32;
    let mut c_puct = 1.5f32;
    let mut top_k = 16usize;
    let mut n_min = 20usize;
    let mut entropy_thresh = 1.5f32;
    let mut prelude = 0u32;
    let mut contempt = 0.0f32;
    let mut qdepth = 0usize;
    let mut qweight = 0.5f32;
    let mut resign_v = -0.9f32;
    let mut resign_streak = 0u32;
    let mut resign_min_ply = 16u32;
    let mut pos: Vec<String> = Vec::new();
    for a in &args[2..] {
        if let Some(v) = a.strip_prefix("--temp=") {
            temp = v.parse().expect("bad temp");
        } else if let Some(v) = a.strip_prefix("--seed=") {
            seed0 = v.parse().expect("bad seed");
        } else if let Some(v) = a.strip_prefix("--sims=") {
            sims = v.parse().expect("bad sims");
        } else if let Some(v) = a.strip_prefix("--w-sims=") {
            w_sims = Some(v.parse().expect("bad w-sims"));
        } else if let Some(v) = a.strip_prefix("--b-sims=") {
            b_sims = Some(v.parse().expect("bad b-sims"));
        } else if a == "--local" {
            local = true;
        } else if let Some(v) = a.strip_prefix("--value-head=") {
            value_head = match v {
                "cptanh" => search::ValueHead::CpTanh,
                "wdl" => search::ValueHead::Wdl,
                x => panic!("bad --value-head {x} (want wdl|cptanh)"),
            };
        } else if let Some(v) = a.strip_prefix("--server=") {
            server = v.to_string();
        } else if let Some(v) = a.strip_prefix("--opp-net=") {
            opp_net = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--opp-server=") {
            opp_server = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--wmode=") {
            wmode = v.to_string();
        } else if let Some(v) = a.strip_prefix("--bmode=") {
            bmode = v.to_string();
        } else if let Some(v) = a.strip_prefix("--workers=") {
            workers = v.parse().expect("bad workers");
        } else if let Some(v) = a.strip_prefix("--greedy-after=") {
            greedy_after = v.parse().expect("bad greedy-after");
        } else if let Some(v) = a.strip_prefix("--book=") {
            book = v != "off";
        } else if let Some(v) = a.strip_prefix("--book-frac=") {
            book_frac = v.parse().expect("bad book-frac");
        } else if let Some(v) = a.strip_prefix("--book-only=") {
            book_only = Some(v.split(',').map(|s| s.trim().parse().expect("bad book-only")).collect());
        } else if let Some(v) = a.strip_prefix("--book-file=") {
            book_file = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--gen=") {
            gen = v.to_string();
        } else if let Some(v) = a.strip_prefix("--log=") {
            log_path = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--dir-alpha=") {
            dir_alpha = v.parse().expect("bad dir-alpha");
        } else if let Some(v) = a.strip_prefix("--dir-eps=") {
            dir_eps = v.parse().expect("bad dir-eps");
        } else if let Some(v) = a.strip_prefix("--c-puct=") {
            c_puct = v.parse().expect("bad c-puct");
        } else if let Some(v) = a.strip_prefix("--top-k=") {
            top_k = v.parse().expect("bad top-k");
        } else if let Some(v) = a.strip_prefix("--n-min=") {
            n_min = v.parse().expect("bad n-min");
        } else if let Some(v) = a.strip_prefix("--entropy-thresh=") {
            entropy_thresh = v.parse().expect("bad entropy-thresh");
        } else if let Some(v) = a.strip_prefix("--prelude=") {
            prelude = v.parse().expect("bad prelude");
        } else if let Some(v) = a.strip_prefix("--contempt=") {
            contempt = v.parse().expect("bad contempt");
        } else if let Some(v) = a.strip_prefix("--qdepth=") {
            qdepth = v.parse().expect("bad qdepth");
        } else if let Some(v) = a.strip_prefix("--qweight=") {
            qweight = v.parse().expect("bad qweight");
        } else if let Some(v) = a.strip_prefix("--resign-v=") {
            resign_v = v.parse().expect("bad resign-v");
        } else if let Some(v) = a.strip_prefix("--resign-streak=") {
            resign_streak = v.parse().expect("bad resign-streak");
        } else if let Some(v) = a.strip_prefix("--resign-min-ply=") {
            resign_min_ply = v.parse().expect("bad resign-min-ply");
        } else {
            pos.push(a.clone());
        }
    }
    let wsims = w_sims.unwrap_or(sims);
    let bsims = b_sims.unwrap_or(sims);
    let strong = wsims > 0 || bsims > 0;
    if wmode.is_empty() {
        wmode = if wsims > 0 { "search".to_string() } else { "oneply".to_string() };
    }
    if bmode.is_empty() {
        bmode = if bsims > 0 { "search".to_string() } else { "oneply".to_string() };
    }
    for m in [&wmode, &bmode] {
        assert!(m == "search" || m == "oneply", "mode must be search|oneply");
    }
    let _ = strong;
    if workers == 0 {
        workers = std::thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4);
    }
    let games: u64 = pos.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let outp = pos.get(1).cloned().unwrap_or_else(|| "selfplay.pgn".to_string());
    let logp = log_path.unwrap_or_else(|| outp.replace(".pgn", ".jsonl"));
    let net_name = std::path::Path::new(&path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("linn")
        .to_string();
    let opp_name = opp_net.as_ref().map(|p| {
        std::path::Path::new(p)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("opp")
            .to_string()
    });
    let tag = |search_side: bool, side_sims: usize, name: &str| {
        if search_side {
            format!("{name}+s{side_sims}")
        } else {
            name.to_string()
        }
    };
    // Specs: pairs share an opening, colors alternate (switched sides).
    // Sims travel WITH the player: on swap games the budgets swap sides too.
    // Book fraction: only book_frac of pairs use the book (R6 30% in league).
    // --book-only restricts WHICH lines (R7 exploiters force E-suite lines).
    // Active pool: builtin 26 ECO lines, or --book-file (validated at
    // load). Indices below always refer to THIS pool.
    let pool: Vec<BookLine> = match &book_file {
        Some(p) => load_book(p),
        None => openings::OPENINGS
            .iter()
            .map(|(n, m)| BookLine { name: n.to_string(), moves: m.iter().map(|s| s.to_string()).collect() })
            .collect(),
    };
    let book_pool: Vec<usize> = match &book_only {
        Some(idxs) => {
            assert!(!idxs.is_empty(), "--book-only needs at least one index");
            for &i in idxs {
                assert!(i < pool.len(), "book index {i} out of range (pool {})", pool.len());
            }
            idxs.clone()
        }
        None => (0..pool.len()).collect(),
    };
    let n_open = if book { book_pool.len() as u64 } else { 0 };
    let frac_n = (book_frac.clamp(0.0, 1.0) * 10.0).round() as u64;
    let specs: Vec<Spec> = (0..games)
        .map(|g| {
            let swap = g % 2 == 1;
            let (wm, bm) = if swap { (&bmode, &wmode) } else { (&wmode, &bmode) };
            let (ws, bs) = if swap { (bsims, wsims) } else { (wsims, bsims) };
            let (wsearch, bsearch) = (wm == "search", bm == "search");
            // Cross-net: nets opposed AND alternating — white plays opp on
            // swap games (same swap that exchanges modes/sims).
            let w_opp = swap && opp_name.is_some();
            let wname = if w_opp { opp_name.as_deref().unwrap_or(&net_name) } else { &net_name };
            let bname = if w_opp { &net_name } else { opp_name.as_deref().unwrap_or(&net_name) };
            let use_book = n_open > 0 && ((g / 2) % 10) < frac_n;
            Spec {
                no: g + 1,
                seed: seed0 + g * 0x9E3779B9,
                wsearch,
                bsearch,
                w_sims: ws,
                b_sims: bs,
                w_opp,
                opening: if use_book { Some(book_pool[((g / 2) % n_open) as usize]) } else { None },
                white_name: tag(wsearch, ws, wname),
                black_name: tag(bsearch, bs, bname),
            }
        })
        .collect();
    let cfg = Cfg {
        temp,
        greedy_after,
        max_plies: 600,
        gen: gen.clone(),
        c_puct,
        dir_alpha,
        dir_eps,
        top_k,
        n_min,
        entropy_thresh,
        prelude,
        contempt,
        qdepth,
        qweight,
        local,
        value_head,
        resign_v,
        resign_streak,
        resign_min_ply,
    };
    let nn = net::Nano::load(&path).expect("load net");
    let opp_nn = opp_net.as_ref().map(|p| net::Nano::load(p).expect("load opp net"));
    let opp_srv = opp_server.unwrap_or_else(|| server.clone());
    // Stream progress: consume results INSIDE the scope (as games finish)
    // so long runs print every game instead of going silent for hours.
    // (2026-09-15: silent 1250-game datagen runs caused needless anxiety.)
    let (tx, rx) = mpsc::channel::<Done>();
    let t0 = std::time::Instant::now();
    let (mut sw, mut sl, mut dr) = (0u64, 0u64, 0u64);
    let (mut w, mut b, mut dd) = (0u64, 0u64, 0u64);
    let (mut tot_sims, mut tot_moves, mut tot_unc, mut tot_early) = (0u64, 0u64, 0u64, 0u64);
    let mut tot_resigned = 0u64;
    let mut pgn = String::new();
    let mut jsonl = String::new();
    std::thread::scope(|scope| {
        let chunk = (games.max(1) as usize / workers.max(1) + 1).max(1);
        for chunk_specs in specs.chunks(chunk) {
            let tx = tx.clone();
            let (nn, opp_nn, server, opp_srv, cfg, pool) = (&nn, &opp_nn, server.clone(), opp_srv.clone(), &cfg, &pool);
            scope.spawn(move || {
                for spec in chunk_specs {
                    let opp = opp_nn.as_ref().map(|n| (n, opp_srv.as_str()));
                    let done = play_one(nn, &server, opp, spec, cfg, pool, cfg.max_plies);
                    tx.send(done).unwrap();
                }
            });
        }
        drop(tx);
        // Main thread consumes while workers run: live per-game lines.
        let mut ngames = 0u64;
        for done in rx {
            ngames += 1;
            tot_sims += done.sims_total;
            tot_moves += done.search_moves;
            tot_unc += done.uncertain;
            tot_early += done.early_stops;
            tot_resigned += done.resigned as u64;
            for line in &done.logs {
                jsonl.push_str(line);
                jsonl.push('\n');
            }
            if done.wsearch != done.bsearch {
                let search_white = done.wsearch;
                match done.res.as_str() {
                    "1-0" if search_white => sw += 1,
                    "0-1" if !search_white => sw += 1,
                    "1-0" | "0-1" => sl += 1,
                    _ => dr += 1,
                }
                println!("[{ngames}/{games}] game {}: {} S{} O{} D{} R{} ({:?})", done.no, done.res, sw, sl, dr, tot_resigned, t0.elapsed());
            } else {
                match done.res.as_str() {
                    "1-0" => w += 1,
                    "0-1" => b += 1,
                    _ => dd += 1,
                }
                println!("[{ngames}/{games}] game {}: {} W{} B{} D{} R{} ({:?})", done.no, done.res, w, b, dd, tot_resigned, t0.elapsed());
            }
            use std::io::Write as _IoWrite;
            let _ = std::io::stdout().flush();
            pgn.push_str(&done.pgn);
        }
    });
    std::fs::write(&outp, &pgn).expect("write pgn");
    std::fs::write(&logp, &jsonl).expect("write jsonl");
    let avg = if tot_moves > 0 { tot_sims as f64 / tot_moves as f64 } else { 0.0 };
    let unc_rate = if tot_moves > 0 { 100.0 * tot_unc as f64 / tot_moves as f64 } else { 0.0 };
    println!("wrote {outp} ({games} games, {:?}) + {logp}", t0.elapsed());
    println!("sims: avg {avg:.1}/move over {tot_moves} search moves (cap {sims}, w {wsims} b {bsims}); uncertain {tot_unc} ({unc_rate:.1}% for R5 rescore); early-stops {tot_early}; resigned {tot_resigned}");
}

#[cfg(test)]
mod tests {
    use super::resign_update;

    #[test]
    fn resign_streak_counts_consecutive_losses() {
        // [loss, loss, win, loss x4] with streak gate 4: fires only on the
        // final run; one-ply (None) moves reset like non-losing ones.
        let mut s = 0;
        for losing in [true, true, false, true, true, true] {
            s = resign_update(s, Some(losing));
        }
        assert_eq!(s, 3);
        s = resign_update(s, None);
        assert_eq!(s, 0);
        for losing in [true, true, true, true] {
            s = resign_update(s, Some(losing));
        }
        assert_eq!(s, 4);
    }
}
