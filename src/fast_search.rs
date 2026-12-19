//! Fast non-MCTS hybrid search over the Track B pawn net (docs/09 §10.4–10.5).
//!
//! Shared primitives (zero false positives, all exact):
//! 1. Iterative-deepening mate oracle over checks/evasions only, hard node cap.
//! 2. Winning threefold-repetition guard (`wp_root > 0.65`).
//! 3. Bounded direct-mapped NN cache keyed by `board.hash()` storing only raw
//!    net outputs (value logit/wp + per-legal-move logits) — never search Q.
//! 4. Zero-cost forced-node fast-forward (single legal move or terminal).
//!
//! Searches (both race in `tactics --fast=`, `match_fast`):
//! - **A**: tight batched 1→2-ply surprise-gated beam (`forward_batch_seq`).
//! - **B**: tiny batched best-first PUCT (≤16 NN evals) + exact minimax backup.
//!
//! All values are win probabilities. `wp` is always from the perspective of
//! the side to move at that node unless named `_root` (root side to move).

use cozy_chess::{Board, Move, Piece};
use crate::board::HistoryBoard;
use crate::pawn_net::PawnNet;
use crate::policy::cmp_f32;

pub const DEFAULT_MATE_NODE_CAP: u64 = 2000;
pub const DEFAULT_CACHE_CAP: usize = 8192;
pub const WINNING_REP_WP: f32 = 0.65;

pub fn legal_moves(board: &Board) -> Vec<Move> {
    let mut v = Vec::with_capacity(40);
    board.generate_moves(|pm| { v.extend(pm); false });
    v
}

pub fn play(board: &Board, mv: Move) -> Board {
    let mut b = board.clone();
    b.play_unchecked(mv);
    b
}

pub fn in_check(board: &Board) -> bool {
    board.checkers().0 != 0
}

pub fn tactical(board: &Board, mv: Move) -> bool {
    in_check(&play(board, mv))
}

/// Win prob in [0,1] for the side to move if the position is terminal,
/// else None. Mate = 0.0 (stm lost), stalemate / fifty-move /
/// insufficient material = 0.5. (Was [-1,1]-style mate=-1/draw=0, which
/// A/B/AB misread as win probs: draws scored 1.0, mates 2.0.)
pub fn terminal_wp_stm(board: &Board, legal: &[Move]) -> Option<f32> {
    if legal.is_empty() {
        return Some(if in_check(board) { 0.0 } else { 0.5 });
    }
    if board.halfmove_clock() >= 100 || crate::board::insufficient_material(board) {
        return Some(0.5);
    }
    None
}

/// UCI `searchmoves` helper: `mv` is selectable at the root.
pub(crate) fn root_allowed(allow: &Option<Vec<Move>>, mv: Move) -> bool {
    allow.as_ref().map_or(true, |a| a.is_empty() || a.contains(&mv))
}

/// Restrict a legal list to `allow` (kept whole when unset/empty/disjoint).
pub(crate) fn restrict_legal(legal: Vec<Move>, allow: &Option<Vec<Move>>) -> Vec<Move> {
    match allow {
        Some(a) if !a.is_empty() => {
            let f: Vec<Move> = legal.iter().copied().filter(|m| a.contains(m)).collect();
            if f.is_empty() { legal } else { f }
        }
        _ => legal,
    }
}

pub fn is_capture(board: &Board, mv: Move) -> bool {
    // Legal pawn diagonals are always captures (incl. en passant).
    let moved = board.piece_on(mv.from);
    if moved == Some(Piece::Pawn) && mv.from.file() != mv.to.file() {
        return true;
    }
    matches!((board.piece_on(mv.to), board.color_on(mv.to)),
             (Some(_), c) if c != Some(board.side_to_move()))
}

pub fn piece_value_cp(piece: Piece) -> i32 {
    match piece {
        Piece::Pawn => 100, Piece::Knight => 300, Piece::Bishop => 320,
        Piece::Rook => 500, Piece::Queen => 900, Piece::King => 20000,
    }
}

/// One-ply static-exchange approximation: victim value minus our moving
/// piece's value when any legal recapture exists on the target square.
/// Negative = losing swap. (Deeper swaps ignored; used only to rank the
/// sharpest non-policy reply in Search A.)
pub fn see_approx_cp(board: &Board, mv: Move) -> i32 {
    if !is_capture(board, mv) {
        return i32::MIN / 2;
    }
    let victim = if board.piece_on(mv.to).is_some() {
        piece_value_cp(board.piece_on(mv.to).unwrap())
    } else { 100 }; // en passant pawn
    let mover_val = match mv.promotion {
        Some(p) => piece_value_cp(p),
        None => board.piece_on(mv.from).map(piece_value_cp).unwrap_or(0),
    };
    let after = play(board, mv);
    let recaptured = legal_moves(&after).iter()
        .any(|r| r.to == mv.to && is_capture(&after, *r));
    if recaptured { victim - mover_val } else { victim }
}

// ---------- 1. mate oracle ----------

fn mate_in(board: &Board, n: u8, nodes: &mut u64, cap: u64) -> Option<Move> {
    if n == 0 || *nodes >= cap {
        return None;
    }
    for mv in legal_moves(board) {
        if *nodes >= cap {
            return None;
        }
        let child = play(board, mv);
        if !in_check(&child) {
            continue;
        }
        *nodes += 1;
        let replies = legal_moves(&child);
        if replies.is_empty() {
            return Some(mv); // checkmate
        }
        if n == 1 {
            continue;
        }
        // Every evasion must still allow mate within n-1.
        let mut all = true;
        for r in replies {
            if mate_in(&play(&child, r), n - 1, nodes, cap).is_none() {
                all = false;
                break;
            }
        }
        if all {
            return Some(mv);
        }
    }
    None
}

/// Iterative deepening mate-in-1, then 2, then 3 (checks/evasions only).
/// Returns (move, oracle nodes used). Hard cap bounds worst-case latency.
pub fn find_forced_mate_nodes(board: &Board, max_mate_in: u8, cap: u64) -> (Option<Move>, u64) {
    let mut nodes = 0u64;
    for n in 1..=max_mate_in.min(3) {
        if let Some(m) = mate_in(board, n, &mut nodes, cap) {
            return (Some(m), nodes);
        }
        if nodes >= cap {
            break;
        }
    }
    (None, nodes)
}

pub fn find_forced_mate(board: &Board, max_mate_in: u8, cap: u64) -> Option<Move> {
    find_forced_mate_nodes(board, max_mate_in, cap).0
}

/// True when the side to move on `board_after` (the opponent) has a forced
/// mate within `max_mate_in` — used as a hard root-move veto.
pub fn allows_forced_mate(board_after: &Board, max_mate_in: u8, cap: u64) -> bool {
    find_forced_mate(board_after, max_mate_in, cap).is_some()
}

// ---------- 3. NN cache (raw outputs only) ----------

pub struct CachedEval {
    pub val_logit: f32,
    pub wp: f32,
    pub err_hat: f32,
    pub logits: Vec<(Move, f32)>, // all legal moves of the cached board
    pub q_wps: Option<Vec<(Move, f32)>>,
}

pub struct NnCache {
    slots: Vec<Option<(u64, CachedEval)>>,
    mask: usize,
}

impl NnCache {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(16).next_power_of_two();
        Self { slots: (0..cap).map(|_| None).collect(), mask: cap - 1 }
    }
    pub fn get(&self, hash: u64) -> Option<&CachedEval> {
        match &self.slots[(hash as usize) & self.mask] {
            Some((h, e)) if *h == hash => Some(e),
            _ => None,
        }
    }
    pub fn put(&mut self, hash: u64, eval: CachedEval) {
        self.slots[(hash as usize) & self.mask] = Some((hash, eval));
    }
}

#[derive(Clone, Debug)]
pub struct EvalOut {
    pub wp: f32,          // stm win prob
    pub val_logit: f32,
    pub err_hat: f32,
    pub logits: Vec<f32>, // aligned with the caller's legal list
    pub probs: Vec<f32>,
    pub q_wps: Option<Vec<f32>>,
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
    let s: f32 = exps.iter().sum();
    exps.iter().map(|e| e / s).collect()
}

/// Evaluation context: pawn net + bounded raw-output cache + counters.
/// One context per game/search-move tree-burst; `nn_evals` counts only
/// true forwards (cache misses), so budgets are honest eval counts.
pub struct EvalCtx<'a> {
    pub net: &'a PawnNet,
    pub cache: NnCache,
    pub nn_evals: usize,
    pub cache_hits: usize,
    /// Optional wall-clock deadline (UCI time management): searches check
    /// it between batches and return their current best move when passed.
    pub deadline: Option<std::time::Instant>,
    /// UCI binary only: periodically print `info depth ... pv ...` lines to
    /// stdout during Mode-C search (GUIs/watchers stream them live). Off by
    /// default so bench/match tools keep stdout clean.
    pub uci_info: bool,
    /// Cooperative stop flag (UCI `stop` during `go infinite`/long searches):
    /// checked together with the deadline between sims/batches.
    pub stop_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Persistent Mode-C tree (subtree reuse across moves of a game).
    /// Taken out for the duration of each `search_c` call (see there).
    pub c_tree: Option<CTree>,
    /// Snapshot of the last game-history repetition counts seen by
    /// `search_c` (Bug 7): repetition-derived solver proofs are valid
    /// only while history is append-only relative to this snapshot.
    pub hist_snapshot: Option<std::collections::HashMap<u64, u8>>,
    /// Persistent Mode-D student-AB transposition table (across moves,
    /// like `c_tree`); taken out for the duration of each `search_d`.
    pub d_tt: std::collections::HashMap<u64, CheapTt>,
    /// Stability-aware clock fields (experiment #6, set by UCI when
    /// `LINN_C_SMART_CLOCK=1`): nominal soft deadline, nominal move
    /// budget in ms (for the 45% early-stop checkpoint), and previous
    /// move's chosen Q (for `fallingEval` extension).
    pub soft_deadline: Option<std::time::Instant>,
    pub clock_budget_ms: Option<u64>,
    pub last_root_q: Option<f32>,
    /// Lc0-style reuse-aware smooth time management (`LINN_C_SMOOTH_TM=1`):
    /// per-game smoothed speed/reuse/timeuse state and current clock-go params
    /// (set by UCI only on real `wtime`/`btime` searches).
    pub tm: SmoothTmState,
    pub clock_go: Option<ClockGoParams>,
}

/// Clock-go parameters passed by UCI only on real `wtime`/`btime` clock searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockGoParams {
    pub remaining_ms: u64,
    pub inc_ms: u64,
    pub movestogo: Option<u64>,
    pub fullmove_number: u16,
}

/// Persistent per-game smooth time-manager statistics on `EvalCtx`.
#[derive(Clone, Debug)]
pub struct SmoothTmState {
    /// Smoothed root visits gained per ms (includes cache/transposition hits).
    pub sims_per_ms: f64,
    /// Smoothed post-decay tree reuse fraction (`reused_v / prev_root_visits`).
    pub tree_reuse_factor: f64,
    /// Smoothed fraction of budgeted time actually used before smart pruning stops.
    pub timeuse_factor: f64,
    /// Root visits at the end of the previous `search_c` move (for reuse ratio).
    pub prev_root_visits: Option<u32>,
}

impl Default for SmoothTmState {
    fn default() -> Self {
        Self {
            sims_per_ms: 1.5,
            tree_reuse_factor: 0.25,
            timeuse_factor: 0.70,
            prev_root_visits: None,
        }
    }
}

impl<'a> EvalCtx<'a> {
    pub fn new(net: &'a PawnNet, cache_cap: usize) -> Self {
        Self { net, cache: NnCache::new(cache_cap), nn_evals: 0, cache_hits: 0, deadline: None, uci_info: false, stop_flag: None, c_tree: None, hist_snapshot: None, d_tt: std::collections::HashMap::new(), soft_deadline: None, clock_budget_ms: None, last_root_q: None, tm: SmoothTmState::default(), clock_go: None }
    }

    pub fn deadline_exceeded(&self) -> bool {
        if self.stop_flag.as_ref().map_or(false, |f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return true;
        }
        self.deadline.map_or(false, |d| std::time::Instant::now() >= d)
    }

    fn align(cached: &CachedEval, legal: &[Move]) -> Option<Vec<f32>> {
        let mut out = Vec::with_capacity(legal.len());
        for m in legal {
            let l = cached.logits.iter().find(|(cm, _)| cm == m).map(|(_, l)| *l)?;
            out.push(l);
        }
        Some(out)
    }

    fn align_q(cached_q: Option<&Vec<(Move, f32)>>, legal: &[Move]) -> Option<Vec<f32>> {
        let cq = cached_q?;
        let mut out = Vec::with_capacity(legal.len());
        for m in legal {
            let q = cq.iter().find(|(cm, _)| cm == m).map(|(_, q)| *q)?;
            out.push(q);
        }
        Some(out)
    }

    /// Evaluate boards (batched sequential forwards for cache misses only).
    pub fn eval_batch(&mut self, boards: &[Board], legals: &[Vec<Move>]) -> Vec<EvalOut> {
        assert_eq!(boards.len(), legals.len());
        let mut out: Vec<Option<EvalOut>> = Vec::with_capacity(boards.len());
        let mut miss_idx: Vec<usize> = Vec::new();
        for (i, (b, legal)) in boards.iter().zip(legals.iter()).enumerate() {
            match self.cache.get(b.hash()) {
                Some(c) => match Self::align(c, legal) {
                    Some(logits) => {
                        self.cache_hits += 1;
                        let probs = softmax(&logits);
                        let q_wps = Self::align_q(c.q_wps.as_ref(), legal);
                        out.push(Some(EvalOut { wp: c.wp, val_logit: c.val_logit, err_hat: c.err_hat, logits, probs, q_wps }));
                    }
                    None => { out.push(None); miss_idx.push(i); }
                },
                None => { out.push(None); miss_idx.push(i); }
            }
        }
        if !miss_idx.is_empty() {
            let miss_boards: Vec<Board> = miss_idx.iter().map(|&i| boards[i].clone()).collect();
            let fwds = self.net.forward_batch_seq(&miss_boards);
            self.nn_evals += miss_idx.len();
            for (k, &i) in miss_idx.iter().enumerate() {
                let fwd = &fwds[k];
                let logits = self.net.legal_logits(fwd, &boards[i], &legals[i]);
                let probs = softmax(&logits);
                let q_wps = self.net.legal_q_wps(fwd, &boards[i], &legals[i]);
                let cached_q = q_wps.as_ref().map(|qs| legals[i].iter().cloned().zip(qs.iter().cloned()).collect());
                self.cache.put(boards[i].hash(), CachedEval {
                    val_logit: fwd.val_logit, wp: fwd.wp, err_hat: fwd.err_hat,
                    logits: legals[i].iter().cloned().zip(logits.iter().cloned()).collect(),
                    q_wps: cached_q,
                });
                out[i] = Some(EvalOut { wp: fwd.wp, val_logit: fwd.val_logit, err_hat: fwd.err_hat, logits, probs, q_wps });
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    pub fn eval_one(&mut self, board: &Board, legal: &[Move]) -> EvalOut {
        self.eval_batch(std::slice::from_ref(board), std::slice::from_ref(&legal.to_vec()))
            .pop().unwrap()
    }
}

// ---------- shared stats / guards ----------

#[derive(Clone, Debug, Default)]
pub struct FastStats {
    pub nn_evals: usize,
    pub cache_hits: usize,
    pub mate_oracle_nodes: u64,
    pub mate_move: bool,
    pub vetoed: usize,
    pub repetition_guard: bool,
    pub cheap_veto: bool,
    pub pv_injected: bool,
    pub pv_inject_nn: usize,
    pub d_depth: i32,
    pub d_nodes: u64,
    pub early_exit: bool,
    pub forced_nodes: usize,
    pub expansions: usize,
}

impl FastStats {
    fn from_ctx(ctx: &EvalCtx, start_evals: usize, start_hits: usize) -> Self {
        Self { nn_evals: ctx.nn_evals - start_evals, cache_hits: ctx.cache_hits - start_hits, ..Default::default() }
    }
}

/// Winning-repetition guard: pick argmax, but when winning (wp_root > 0.65)
/// prefer the best non-repeating move over a repeating argmax (unless every
/// non-repeating alternative is mate-losing). Returns (index, applied).
///
/// `mate_losing` is aligned with `scored` and supplied only by callers
/// whose scores are win-prob-scale values (0.0 = mated); logit-scale
/// callers (A early-exit, searchless) pass `None` — a logit ≤ 0 is a
/// perfectly viable move, not a mate-loser, and filtering on it (the
/// pre-fix `s > 0.0` rule) silently disables the guard there.
fn guard_pick(
    history: Option<&HistoryBoard>, board: &Board, wp_root: f32, rep_wp: f32,
    scored: &[(Move, f32)], mate_losing: Option<&[bool]>,
) -> (usize, bool) {
    let best = scored.iter().enumerate()
        .max_by(|a, b| cmp_f32(a.1 .1, b.1 .1))
        .map(|(i, _)| i).unwrap_or(0);
    let Some(h) = history else { return (best, false) };
    if wp_root <= rep_wp {
        return (best, false);
    }
    let repeats: Vec<bool> = scored.iter().map(|(m, _)| h.repetition_count(&play(board, *m)) >= 1).collect();
    if !repeats[best] {
        return (best, false);
    }
    let nonrep_best = scored.iter().enumerate()
        .filter(|(i, _)| !repeats[*i])
        .filter(|(i, _)| mate_losing.map_or(true, |m| !m[*i]))
        .max_by(|a, b| cmp_f32(a.1 .1, b.1 .1))
        .map(|(i, _)| i);
    match nonrep_best {
        Some(i) => (i, true),
        None => (best, false),
    }
}

/// Mate-losing mask for win-prob-scale scored lists: value 0.0 = mated
/// (terminal mate now encodes as 0.0; Bug 1).
fn wp_mate_losing(scored: &[(Move, f32)]) -> Vec<bool> {
    scored.iter().map(|(_, s)| *s <= 0.0).collect()
}

/// Result of advancing single-legal-move forced nodes without NN evals.
pub struct Resolved {
    pub board: Board,
    pub plies: u32,
    pub terminal_wp: Option<f32>,
}

pub fn resolve_forced(mut board: Board) -> Resolved {
    let mut plies = 0u32;
    loop {
        let legal = legal_moves(&board);
        if let Some(wp) = terminal_wp_stm(&board, &legal) {
            return Resolved { board, plies, terminal_wp: Some(wp) };
        }
        if legal.len() == 1 {
            board = play(&board, legal[0]);
            plies += 1;
            continue;
        }
        return Resolved { board, plies, terminal_wp: None };
    }
}

/// Convert a leaf wp (stm at leaf) to root-stm perspective by ply parity.
fn root_persp(wp_stm_at_node: f32, plies_from_root: u32) -> f32 {
    if plies_from_root % 2 == 0 { wp_stm_at_node } else { 1.0 - wp_stm_at_node }
}

fn sorted_order(logits: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| cmp_f32(logits[b], logits[a]));
    idx
}

// ---------- Search A: batched 1->2 ply surprise-gated beam ----------

#[derive(Clone, Debug)]
pub struct SearchAOptions {
    pub top_k: usize,
    pub finalists: usize,
    pub surprise_margin: f32,
    pub clean_margin: f32,
    pub early_p1: f32,
    pub mate_node_cap: u64,
    pub rep_wp: f32,
    /// UCI `searchmoves`: if set, the root legal list is restricted to
    /// these moves (intersection with legal; empty intersection = unset).
    pub root_allow: Option<Vec<Move>>,
}

impl Default for SearchAOptions {
    fn default() -> Self {
        Self { top_k: 3, finalists: 2, surprise_margin: 0.15, clean_margin: 0.05,
               early_p1: 0.85, mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               root_allow: None }
    }
}

struct CandA {
    mv: Move,
    child: Board,
    child_legal: Vec<Move>,
    child_term: Option<f32>,
    child_wp: f32,
    child_eval: Option<EvalOut>,
    value_us: f32,
    vetoed: bool,
}

pub fn search_a(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchAOptions,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);

    let (mate_mv, nodes) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
    stats.mate_oracle_nodes += nodes;
    if let Some(m) = mate_mv {
        if root_allowed(&opts.root_allow, m) {
            stats.mate_move = true;
            return (Some(m), stats);
        }
    }
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(legal[0]), stats);
    }
    let legal = restrict_legal(legal, &opts.root_allow);

    let root_eval = ctx.eval_one(board, &legal);
    let wp_root = root_eval.wp;
    let order = sorted_order(&root_eval.logits);
    let p1 = root_eval.probs[order[0]];

    // Early exit: confident prior and no tactical triggers at the root.
    let quiet = !in_check(board)
        && !legal.iter().any(|&m| tactical(board, m))
        && !legal.iter().any(|&m| is_capture(board, m));
    if p1 >= opts.early_p1 && quiet {
        stats.early_exit = true;
        let scored: Vec<(Move, f32)> = order[..2.min(order.len())].iter().map(|&i| (legal[i], root_eval.logits[i])).collect();
        let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored, None);
        stats.repetition_guard = applied;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(scored[pick].0), stats);
    }

    // Pass 1 candidates: top-K priors, minus mate-vetoed.
    let mut cands: Vec<CandA> = Vec::new();
    for &i in order.iter().take(opts.top_k.max(1)) {
        let mv = legal[i];
        let child = play(board, mv);
        let child_legal = legal_moves(&child);
        let child_term = terminal_wp_stm(&child, &child_legal);
        let vetoed = child_term.is_none() && allows_forced_mate(&child, 3, opts.mate_node_cap);
        if vetoed {
            stats.vetoed += 1;
        }
        cands.push(CandA { mv, child, child_legal,
                           child_term, child_wp: 0.0, child_eval: None,
                           value_us: 0.0, vetoed });
    }
    if cands.iter().all(|c| c.vetoed) {
        for c in &mut cands { c.vetoed = false; } // all mated: no veto applies
    }
    let surv: Vec<usize> = (0..cands.len()).filter(|&i| !cands[i].vetoed).collect();

    // Pass 1: batch-evaluate surviving children.
    let (b_boards, b_legals, b_pos): (Vec<Board>, Vec<Vec<Move>>, Vec<usize>) = surv.iter()
        .enumerate()
        .filter_map(|(k, &ci)| {
            if cands[ci].child_term.is_some() { None }
            else { Some((cands[ci].child.clone(), cands[ci].child_legal.clone(), k)) }
        })
        .fold((Vec::new(), Vec::new(), Vec::new()), |(mut bs, mut ls, mut ps), (b, l, p)| {
            bs.push(b); ls.push(l); ps.push(p); (bs, ls, ps)
        });
    // b_pos indexes into surv positions; map back via surv.
    let evals = if b_boards.is_empty() { Vec::new() } else { ctx.eval_batch(&b_boards, &b_legals) };
    for (ev, &pk) in evals.iter().zip(b_pos.iter()) {
        let ci = surv[pk];
        cands[ci].child_wp = ev.wp;
        cands[ci].child_eval = Some(ev.clone());
    }
    for &ci in &surv {
        let c = &mut cands[ci];
        c.value_us = match c.child_term {
            Some(wp_child_stm) => 1.0 - wp_child_stm,
            None => 1.0 - c.child_wp,
        };
    }

    // Early stop after pass 1: prior #1 holds a clean margin, no surprise.
    // A passed deadline also stops here (pass-1 values are the fallback).
    let top_surv = surv[0];
    let surprise = cands[top_surv].value_us < wp_root - opts.surprise_margin;
    let clean = surv.iter().skip(1).all(|&ci| cands[top_surv].value_us >= cands[ci].value_us + opts.clean_margin);
    if ctx.deadline_exceeded() || (!surprise && clean) {
        stats.early_exit = true;
        let scored: Vec<(Move, f32)> = surv.iter().map(|&ci| (cands[ci].mv, cands[ci].value_us)).collect();
        let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored, Some(&wp_mate_losing(&scored)));
        stats.repetition_guard = applied;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(scored[pick].0), stats);
    }

    // Pass 2 finalists: best pass-1 values (third included if within margin).
    let mut fin: Vec<usize> = surv.clone();
    fin.sort_by(|&a, &b| cmp_f32(cands[b].value_us, cands[a].value_us));
    let take_n = opts.finalists.max(1).min(fin.len());
    let third_close = take_n >= 2 && fin.len() > 2
        && cands[fin[2]].value_us >= cands[fin[1]].value_us - 0.05;
    fin.truncate(if third_close { (take_n + 1).min(fin.len()) } else { take_n });

    // Reply sets per finalist + grandchild leaves.
    struct Leaf { fin_pos: usize, reply_pos: usize, board: Board, plies: u32 }
    let mut reply_scores: Vec<Vec<Option<f32>>> = Vec::with_capacity(fin.len());
    let mut leaves: Vec<Leaf> = Vec::new();
    for (fp, &ci) in fin.iter().enumerate() {
        let c = &cands[ci];
        if let Some(wp_us) = c.child_term.map(|w| 1.0 - w) {
            reply_scores.push(vec![Some(wp_us)]);
            continue;
        }
        let ev = c.child_eval.as_ref().unwrap();
        let opp_order = sorted_order(&ev.logits);
        let mut replies: Vec<Move> = opp_order.iter().take(2).map(|&i| c.child_legal[i]).collect();
        // Sharpest non-policy reply: checking move or positive-SEE capture.
        let mut sharp: Option<(i32, i32, Move)> = None; // (is_check, see, mv)
        for &mv in &c.child_legal {
            if replies.contains(&mv) {
                continue;
            }
            let chk = tactical(&c.child, mv) as i32;
            let see = see_approx_cp(&c.child, mv);
            if chk == 1 || see > 0 {
                let key = (chk, see, mv);
                if sharp.as_ref().map_or(true, |s| (key.0, key.1) > (s.0, s.1)) {
                    sharp = Some(key);
                }
            }
        }
        if let Some((_, _, mv)) = sharp {
            replies.push(mv);
        }
        let mut scores = vec![None; replies.len()];
        for (rp, &rm) in replies.iter().enumerate() {
            let g = play(&c.child, rm);
            let res = resolve_forced(g);
            stats.forced_nodes += res.plies as usize;
            let plies = 2 + res.plies;
            match res.terminal_wp {
                Some(wp_stm) => scores[rp] = Some(root_persp(wp_stm, plies)),
                None => leaves.push(Leaf { fin_pos: fp, reply_pos: rp, board: res.board, plies }),
            }
        }
        reply_scores.push(scores);
    }
    if !leaves.is_empty() {
        let boards: Vec<Board> = leaves.iter().map(|l| l.board.clone()).collect();
        let legals: Vec<Vec<Move>> = boards.iter().map(|b| legal_moves(b)).collect();
        let evals = ctx.eval_batch(&boards, &legals);
        for (leaf, ev) in leaves.iter().zip(evals.iter()) {
            reply_scores[leaf.fin_pos][leaf.reply_pos] = Some(root_persp(ev.wp, leaf.plies));
        }
    }

    let scored: Vec<(Move, f32)> = fin.iter().enumerate().map(|(fp, &ci)| {
        let s = reply_scores[fp].iter().filter_map(|x| *x).fold(f32::INFINITY, f32::min);
        (cands[ci].mv, if s == f32::INFINITY { cands[ci].value_us } else { s })
    }).collect();
    let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored, Some(&wp_mate_losing(&scored)));
    stats.repetition_guard = applied;
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    (Some(scored[pick].0), stats)
}

// ---------- Search B: tiny batched PUCT + exact minimax backup ----------

#[derive(Clone, Debug)]
pub struct SearchBOptions {
    pub budget_nn: usize, // total NN evals incl. root (spec: 12-16)
    pub c_puct: f32,
    pub mate_node_cap: u64,
    pub rep_wp: f32,
    pub batch: usize,
    /// UCI `searchmoves` restriction (see SearchAOptions::root_allow).
    /// Applied at root-move scoring; selection may still expand excluded
    /// subtrees, but the returned move is always allowed.
    pub root_allow: Option<Vec<Move>>,
}

impl Default for SearchBOptions {
    fn default() -> Self {
        Self { budget_nn: 16, c_puct: 1.0, mate_node_cap: DEFAULT_MATE_NODE_CAP,
               rep_wp: WINNING_REP_WP, batch: 3, root_allow: None }
    }
}

struct ChildB {
    mv: Move,
    child: Option<usize>,
    prior: f32,
    visits: u32,
}

struct NodeB {
    board: Board,
    legal: Vec<Move>,
    depth: u32,
    eval_wp: Option<f32>,
    terminal_wp: Option<f32>,
    edges: Vec<ChildB>,
    value_root: Option<f32>,
    visits: u32,
}

impl NodeB {
    fn new(board: Board, depth: u32) -> Self {
        let legal = legal_moves(&board);
        let terminal_wp = terminal_wp_stm(&board, &legal);
        Self { board, legal, depth, eval_wp: None, terminal_wp, edges: Vec::new(),
               value_root: None, visits: 0 }
    }
    fn set_eval(&mut self, ev: &EvalOut) {
        self.eval_wp = Some(ev.wp);
        self.edges = self.legal.iter().zip(ev.probs.iter())
            .map(|(&mv, &p)| ChildB { mv, child: None, prior: p, visits: 0 }).collect();
    }
    fn estimate_root(&self) -> Option<f32> {
        match (self.terminal_wp, self.eval_wp) {
            (Some(w), _) => Some(root_persp(w, self.depth)),
            (None, Some(w)) => Some(root_persp(w, self.depth)),
            _ => self.value_root,
        }
    }
}

/// Select one frontier path by PUCT (in node-stm perspective). Returns the
/// edge path ending at an unexpanded edge (child None).
fn select_path_b(nodes: &[NodeB], root: usize, c_puct: f32) -> Option<Vec<(usize, usize)>> {
    let mut path: Vec<(usize, usize)> = Vec::new();
    let mut cur = root;
    loop {
        let node = &nodes[cur];
        if node.edges.is_empty() {
            return if path.is_empty() { None } else { Some(path) };
        }
        let parent_visits = (node.edges.iter().map(|e| e.visits).sum::<u32>() + 1) as f32;
        let node_est_root = node.estimate_root().unwrap_or(0.5);
        let mut best: Option<(usize, f32)> = None;
        for (ei, e) in node.edges.iter().enumerate() {
            let q_root = e.child.and_then(|ci| nodes[ci].value_root)
                .unwrap_or(node_est_root);
            let q_stm = if node.depth % 2 == 0 { q_root } else { 1.0 - q_root };
            let u = c_puct * e.prior * parent_visits.sqrt() / (1.0 + e.visits as f32);
            let score = q_stm + u;
            if best.map_or(true, |(_, s)| score > s) {
                best = Some((ei, score));
            }
        }
        let (ei, _) = best?;
        path.push((cur, ei));
        match node.edges[ei].child {
            None => return Some(path),
            Some(ci) => {
                if nodes[ci].terminal_wp.is_some() {
                    // Already-known terminal child: batch is done selecting.
                    return Some(path);
                }
                cur = ci;
            }
        }
    }
}

/// Create the child node for an edge, fast-forwarding forced chains.
/// Returns the final (effective leaf) node index.
fn create_child_chain_b(nodes: &mut Vec<NodeB>, parent: usize, edge_idx: usize) -> usize {
    let mv = nodes[parent].edges[edge_idx].mv;
    let depth = nodes[parent].depth + 1;
    let board = play(&nodes[parent].board, mv);
    let child_idx = nodes.len();
    nodes.push(NodeB::new(board, depth));
    nodes[parent].edges[edge_idx].child = Some(child_idx);
    let mut cur = child_idx;
    while nodes[cur].terminal_wp.is_none() && nodes[cur].legal.len() == 1 {
        let sole = nodes[cur].legal[0];
        let gboard = play(&nodes[cur].board, sole);
        let gdepth = nodes[cur].depth + 1;
        let gidx = nodes.len();
        nodes.push(NodeB::new(gboard, gdepth));
        nodes[cur].edges = vec![ChildB { mv: sole, child: Some(gidx), prior: 1.0, visits: 0 }];
        cur = gidx;
    }
    cur
}

/// Minimax backup over the arena (children always have higher indices).
/// With `confirm_drop = Some(d)` (Search AB), a non-terminal node whose
/// hard extremum swings > d from its own NN value via a single-visit edge
/// is damped: 0.35*V_self + 0.65*V_hard (verify-before-poisoning; exact
/// hard min/max retained for terminals and multi-visit lines).
fn backup_b(nodes: &mut Vec<NodeB>, confirm_drop: Option<f32>) {
    for idx in (0..nodes.len()).rev() {
        let (term, depth, eval_wp) = {
            let n = &nodes[idx];
            (n.terminal_wp, n.depth, n.eval_wp)
        };
        let value = if let Some(w) = term {
            Some(root_persp(w, depth))
        } else {
            let maximizing = depth % 2 == 0;
            let mut hard: Option<f32> = None;
            let mut extremum_visits = 0u32;
            for e in &nodes[idx].edges {
                if let Some(ci) = e.child {
                    if let Some(v) = nodes[ci].value_root {
                        let better = match hard {
                            None => true,
                            Some(h) => if maximizing { v > h } else { v < h },
                        };
                        if better {
                            hard = Some(v);
                            extremum_visits = e.visits;
                        }
                    }
                }
            }
            match hard {
                Some(h) => {
                    let own = eval_wp.map(|w| root_persp(w, depth));
                    match (own, confirm_drop) {
                        (Some(o), Some(d))
                            if extremum_visits <= 1 && (h - o).abs() > d =>
                        {
                            Some(0.35 * o + 0.65 * h)
                        }
                        _ => Some(h),
                    }
                }
                None => eval_wp.map(|w| root_persp(w, depth)),
            }
        };
        nodes[idx].value_root = value;
    }
}

pub fn search_b(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchBOptions,
) -> (Option<Move>, FastStats) {
    search_b_impl(ctx, history, board, opts, 0.0, None)
}

/// Search B core. `anchor_lambda > 0` scores root moves by
/// `V_backup + lambda * log P_root` (Search AB prior anchor);
/// `confirm_drop` enables damped backup (see `backup_b`).
fn search_b_impl(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchBOptions,
    anchor_lambda: f32, confirm_drop: Option<f32>,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);
    let budget = opts.budget_nn.max(1);

    let (mate_mv, nodes_used) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
    stats.mate_oracle_nodes += nodes_used;
    if let Some(m) = mate_mv {
        if root_allowed(&opts.root_allow, m) {
            stats.mate_move = true;
            stats.nn_evals = ctx.nn_evals - s_evals;
            stats.cache_hits = ctx.cache_hits - s_hits;
            return (Some(m), stats);
        }
    }

    let mut nodes: Vec<NodeB> = vec![NodeB::new(board.clone(), 0)];
    if nodes[0].terminal_wp.is_some() || nodes[0].legal.is_empty() {
        return (None, stats);
    }
    if nodes[0].legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(nodes[0].legal[0]), stats);
    }
    let root_legal = nodes[0].legal.clone();
    let root_ev = ctx.eval_one(board, &root_legal);
    let wp_root = root_ev.wp;
    nodes[0].set_eval(&root_ev);
    backup_b(&mut nodes, confirm_drop);

    let max_expansions = budget.saturating_mul(8);
    let mut empty_batches = 0usize;
    while ctx.nn_evals - s_evals < budget && stats.expansions < max_expansions && !ctx.deadline_exceeded() {
        // Select a small batch of frontier edges (visits increment during
        // selection acts as the batch virtual-loss diversification).
        let mut targets: Vec<(usize, usize)> = Vec::new();
        for _ in 0..opts.batch.max(1) {
            if ctx.nn_evals - s_evals + targets.len() >= budget {
                break;
            }
            let Some(path) = select_path_b(&nodes, 0, opts.c_puct) else { break };
            if path.is_empty() {
                break;
            }
            for &(ni, ei) in &path {
                nodes[ni].edges[ei].visits += 1;
                nodes[ni].visits += 1;
            }
            let last = *path.last().unwrap();
            if nodes[last.0].edges[last.1].child.is_none() && !targets.contains(&last) {
                targets.push(last);
            }
        }
        if targets.is_empty() {
            // Selections terminated at already-expanded edges (e.g. mate
            // lines): visits were still incremented (virtual loss), so a
            // few more rounds usually surface a live frontier edge. Only
            // give up after many consecutive empty batches.
            empty_batches += 1;
            if empty_batches >= 16 {
                break;
            }
            continue;
        }
        empty_batches = 0;
        let mut eval_nodes: Vec<usize> = Vec::new();
        for (p, e) in targets {
            let f = create_child_chain_b(&mut nodes, p, e);
            stats.expansions += 1;
            if nodes[f].terminal_wp.is_none() && nodes[f].eval_wp.is_none() {
                eval_nodes.push(f);
            }
        }
        if !eval_nodes.is_empty() {
            let boards: Vec<Board> = eval_nodes.iter().map(|&i| nodes[i].board.clone()).collect();
            let legals: Vec<Vec<Move>> = eval_nodes.iter().map(|&i| nodes[i].legal.clone()).collect();
            let evals = ctx.eval_batch(&boards, &legals);
            for (&i, ev) in eval_nodes.iter().zip(evals.iter()) {
                nodes[i].set_eval(ev);
            }
        }
        backup_b(&mut nodes, confirm_drop);
    }

    // Root choice: best backed-up value among expanded children (prior-
    // anchored when anchor_lambda > 0), with mate vetoes + repetition guard.
    let mut scored: Vec<(Move, f32, f32)> = Vec::new(); // mv, score, prior
    for e in &nodes[0].edges {
        if let Some(ci) = e.child {
            if let Some(v) = nodes[ci].value_root {
                let anchored = v + anchor_lambda * e.prior.max(1e-9).ln();
                if root_allowed(&opts.root_allow, e.mv) {
                    scored.push((e.mv, anchored, e.prior));
                }
            }
        }
    }
    if scored.is_empty() {
        // Budget spent before any expansion (root eval only): prior argmax
        // among allowed moves (fallback: any edge if none allowed expanded).
        let best = nodes[0].edges.iter()
            .filter(|e| root_allowed(&opts.root_allow, e.mv))
            .max_by(|a, b| cmp_f32(a.prior, b.prior))
            .map(|e| e.mv)
            .or_else(|| nodes[0].edges.iter().max_by(|a, b| cmp_f32(a.prior, b.prior)).map(|e| e.mv));
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (best, stats);
    }
    let mut keep: Vec<(Move, f32)> = Vec::new();
    for &(mv, v, _) in &scored {
        let child = play(board, mv);
        if nodes[0].terminal_wp.is_none() && allows_forced_mate(&child, 3, opts.mate_node_cap) {
            stats.vetoed += 1;
        } else {
            keep.push((mv, v));
        }
    }
    if keep.is_empty() {
        keep = scored.iter().map(|&(mv, v, _)| (mv, v)).collect();
    }
    // Entries in keep retain scored order (descending value set); guard_pick
    // argmaxes by score, prior tie-break is already encoded by visit order.
    let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &keep, Some(&wp_mate_losing(&keep)));
    stats.repetition_guard = applied;
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    (Some(keep[pick].0), stats)
}

// ---------- Search AB: A floor + triggered B escalation ----------

#[derive(Clone, Debug)]
pub struct SearchABOptions {
    pub lambda: f32,            // root prior anchor: V + lambda * log P_root
    pub disagree_margin: f32,   // |best pass-1 value - wp_root| trigger
    pub tight_margin: f32,      // top-2 pass-1 gap trigger (with sharp leaf)
    pub confirm_drop: f32,      // damped-backup swing threshold (0.12)
    pub budget_nn: usize,       // B-phase budget (cache hits on pass 1 are free)
    pub mate_node_cap: u64,
    pub rep_wp: f32,
    /// Tightened gate (AB2): escalate only on disagree>0.08, anchored-tight
    /// top-2 (<0.06), or forcing top-3 (check/promo/risky capture); quiet
    /// positions exit after Pass 1 by anchored score (~4 evals).
    pub tight_gate: bool,
    /// Skip the quiet-position exits and always run the B deep dive
    /// (deadline/node budget still bounds it). For clock-based play
    /// (UCI), where unspent time is wasted by definition.
    pub always_escalate: bool,
    /// UCI `searchmoves` restriction, propagated to A/B sub-searches.
    pub root_allow: Option<Vec<Move>>,
}

impl Default for SearchABOptions {
    fn default() -> Self {
        Self { lambda: 0.03, disagree_margin: 0.10, tight_margin: 0.06,
               confirm_drop: 0.12, budget_nn: 16,
               mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               tight_gate: false, always_escalate: false, root_allow: None }
    }
}

/// Fused search: always run A's symmetric Pass 1 over the top-3 priors.
/// Escalate to B's best-first deep dive (prior-anchored root, damped
/// backup) only on tactical triggers — a top-3 check/capture/promotion,
/// a >margin disagreement between Pass-1 value and V(root), or a tight
/// top-2 whose PV leaf is sharp. Quiet positions finish through Search A
/// (delegated; Pass-1 boards are cache hits, so no NN is spent twice).
pub fn search_ab(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchABOptions,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);

    let (mate_mv, nodes_used) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
    stats.mate_oracle_nodes += nodes_used;
    if let Some(m) = mate_mv {
        if root_allowed(&opts.root_allow, m) {
            stats.mate_move = true;
            stats.nn_evals = ctx.nn_evals - s_evals;
            stats.cache_hits = ctx.cache_hits - s_hits;
            return (Some(m), stats);
        }
    }
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(legal[0]), stats);
    }

    // ---- Pass 1: symmetric top-3 evaluation (Search A floor) ----
    let root_eval = ctx.eval_one(board, &legal);
    let wp_root = root_eval.wp;
    let order = sorted_order(&root_eval.logits);
    let mut cands: Vec<CandA> = Vec::new();
    let mut cand_prior: Vec<f32> = Vec::new();
    for &i in order.iter().take(3) {
        cand_prior.push(root_eval.probs[i]);
        let mv = legal[i];
        let child = play(board, mv);
        let child_legal = legal_moves(&child);
        let child_term = terminal_wp_stm(&child, &child_legal);
        let vetoed = child_term.is_none() && allows_forced_mate(&child, 3, opts.mate_node_cap);
        if vetoed {
            stats.vetoed += 1;
        }
        cands.push(CandA { mv, child, child_legal, child_term,
                           child_wp: 0.0, child_eval: None, value_us: 0.0, vetoed });
    }
    if cands.iter().all(|c| c.vetoed) {
        for c in &mut cands { c.vetoed = false; }
    }
    let surv: Vec<usize> = (0..cands.len()).filter(|&i| !cands[i].vetoed).collect();
    let (p_boards, p_legals, p_pos): (Vec<Board>, Vec<Vec<Move>>, Vec<usize>) = {
        let mut bs = Vec::new();
        let mut ls = Vec::new();
        let mut ps = Vec::new();
        for (k, &ci) in surv.iter().enumerate() {
            if cands[ci].child_term.is_none() {
                bs.push(cands[ci].child.clone());
                ls.push(cands[ci].child_legal.clone());
                ps.push(k);
            }
        }
        (bs, ls, ps)
    };
    if !p_boards.is_empty() {
        let evals = ctx.eval_batch(&p_boards, &p_legals);
        for (ev, &pk) in evals.iter().zip(p_pos.iter()) {
            let ci = surv[pk];
            cands[ci].child_wp = ev.wp;
            cands[ci].child_eval = Some(ev.clone());
        }
    }
    for &ci in &surv {
        let c = &mut cands[ci];
        c.value_us = match c.child_term {
            Some(w) => 1.0 - w,
            None => 1.0 - c.child_wp,
        };
    }

    // ---- escalation triggers ----
    let surv_tactical = surv.iter().any(|&ci| {
        let m = cands[ci].mv;
        tactical(board, m) || is_capture(board, m) || m.promotion.is_some()
    });
    let best_pass1 = surv.iter().map(|&ci| cands[ci].value_us)
        .fold(f32::NEG_INFINITY, f32::max);
    let disagree = (best_pass1 - wp_root).abs() > opts.disagree_margin;
    let tight_sharp = {
        let mut vals: Vec<f32> = surv.iter().map(|&ci| cands[ci].value_us).collect();
        vals.sort_by(|a, b| cmp_f32(*b, *a));
        let tight = vals.len() >= 2 && vals[0] - vals[1] < opts.tight_margin;
        if tight {
            let best_ci = *surv.iter().max_by(|&&a, &&b| {
                cmp_f32(cands[a].value_us, cands[b].value_us)
            }).unwrap();
            let child = &cands[best_ci].child;
            legal_moves(child).iter().any(|&m| {
                tactical(child, m) || (is_capture(child, m) && see_approx_cp(child, m) > 0)
            })
        } else {
            false
        }
    };

    let finish = |ctx: &EvalCtx, stats: &mut FastStats, sub: &FastStats| {
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        stats.mate_oracle_nodes += sub.mate_oracle_nodes;
        stats.vetoed += sub.vetoed;
        stats.repetition_guard = sub.repetition_guard;
        stats.early_exit = sub.early_exit;
        stats.forced_nodes += sub.forced_nodes;
        stats.expansions += sub.expansions;
    };

    if opts.tight_gate {
        // AB2 tightened gate: escalate only on a real surprise, a genuinely
        // tied anchored top-2, or a forcing/risky top-3 move. Equal
        // recaptures (SEE ~ 0) do not trigger; quiet positions exit here
        // by anchored Pass-1 score at ~4 evals (root + 3 children).
        let anchored: Vec<f32> = surv.iter()
            .map(|&ci| cands[ci].value_us + opts.lambda * cand_prior[ci].max(1e-9).ln())
            .collect();
        let t_disagree = (best_pass1 - wp_root).abs() > 0.08;
        let t_tight = {
            let mut a = anchored.clone();
            a.sort_by(|x, y| cmp_f32(*y, *x));
            a.len() >= 2 && a[0] - a[1] < 0.06
        };
        let t_forcing = surv.iter().any(|&ci| {
            let m = cands[ci].mv;
            tactical(board, m) || m.promotion.is_some()
                || (is_capture(board, m) && (see_approx_cp(board, m) < 0 || see_approx_cp(board, m) >= 200))
        });
        if !opts.always_escalate && !t_disagree && !t_tight && !t_forcing {
            let scored: Vec<(Move, f32)> = surv.iter().zip(anchored.iter())
                .map(|(&ci, &s)| (cands[ci].mv, s))
                .filter(|(m, _)| root_allowed(&opts.root_allow, *m)).collect();
            if !scored.is_empty() {
                let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored, Some(&wp_mate_losing(&scored)));
                stats.repetition_guard = applied;
                stats.early_exit = true;
                stats.nn_evals = ctx.nn_evals - s_evals;
                stats.cache_hits = ctx.cache_hits - s_hits;
                return (Some(scored[pick].0), stats);
            }
            // No allowed candidate in Pass-1: fall through to B (filtered).
        }
        // Triggered: fall through to the B escalation below.
    } else if !opts.always_escalate && !surv_tactical && !disagree && !tight_sharp {
        // Quiet: finish through the Search A floor (pass-1 evals are hits).
        let a_opts = SearchAOptions { mate_node_cap: opts.mate_node_cap, rep_wp: opts.rep_wp, root_allow: opts.root_allow.clone(), ..Default::default() };
        let (mv, sub) = search_a(ctx, history, board, &a_opts);
        finish(ctx, &mut stats, &sub);
        return (mv, stats);
    }

    // Sharp/contested: B deep dive, prior-anchored, damped backup.
    let b_opts = SearchBOptions { budget_nn: opts.budget_nn, mate_node_cap: opts.mate_node_cap,
                                  rep_wp: opts.rep_wp, root_allow: opts.root_allow.clone(), ..Default::default() };
    let (mv, sub) = search_b_impl(ctx, history, board, &b_opts, opts.lambda, Some(opts.confirm_drop));
    finish(ctx, &mut stats, &sub);
    (mv, stats)
}

// ---------- Search C: persistent B=1 PUCT + FPU + exact solver ----------
//
// Clean single-simulation PUCT (no Pass-1/2 beams, no damped backup, no
// root-prior anchor) designed for budgets of 150-400+ NN evals/move:
// - Selection: Q(parent stm) + c_puct * prior * sqrt(N_parent)/(1+N_child);
//   unvisited children use FPU = Q_parent - fpu_reduction*sqrt(sum of
//   visited priors) instead of an optimistic infinity.
// - Exact solver: terminal / mate-in-1 / history-repetition leaves are
//   proved; win/loss/draw propagate (exists Loss-child => Win; all edges
//   expanded to Win-children => Loss; all Win/Draw => Draw). A proved
//   root stops the search immediately.
// - Mate-in-1 check on every frontier node BEFORE the NN eval (~usec):
//   a node whose stm has mate-in-1 is a proved win at zero NN cost.
// - Transposition table (hash -> node): an edge whose child board was
//   already reached via another move order links to the existing node
//   (DAG); repeating a board already on the current selection path is
//   backed up as a draw for that simulation only (no persistent proof,
//   since the cycle is path-dependent).
// - Subtree reuse: the arena lives in `EvalCtx.c_tree` across moves;
//   re-rooting is a hash-table lookup. Edge W/Q are stored in
//   parent-stm perspective and solver states are stm-relative, so both
//   survive re-rooting (2 plies/move preserves parity) unchanged.
// Values are win probabilities in [0,1] from the stm at the named node.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolverC {
    #[default]
    Unknown,
    // stm at this node forces a win; payload = plies until mate under best
    // play (winner minimises): Win(1) = mate in 1 ply from this node.
    Win(u8),
    // stm at this node is lost under best play; payload = plies until mate
    // (loser maximises): Loss(0) = this node is checkmate.
    Loss(u8),
    Draw, // stm can force at least a draw, opponent can force at least a draw
}

impl SolverC {
    fn wp01(self) -> Option<f32> {
        match self {
            SolverC::Win(_) => Some(1.0),
            SolverC::Loss(_) => Some(0.0),
            SolverC::Draw => Some(0.5),
            SolverC::Unknown => None,
        }
    }
    fn is_win(self) -> bool {
        matches!(self, SolverC::Win(_))
    }
    fn is_loss(self) -> bool {
        matches!(self, SolverC::Loss(_))
    }
    /// Plies to mate for Win/Loss payloads, None otherwise.
    fn mate_dist(self) -> Option<u8> {
        match self {
            SolverC::Win(d) | SolverC::Loss(d) => Some(d),
            _ => None,
        }
    }
}

struct EdgeC {
    mv: Move,
    prior: f32,
    q_init: Option<f32>, // Dueling Q(s, a) estimate in [0, 1] when v3 heads present
    visits: u32,
    w: f64, // summed backed-up values, parent-stm win prob
    w2: f64, // summed squared backed-up values (Welford/LCB, scaled with w on decay)
    child: Option<usize>,
    rank: u16,      // prior rank at expansion (0 = top prior); widening gate
    in_flight: u32, // threaded search: sims currently dispatched through this edge (virtual loss/mean); always 0 single-threaded
    child_hash: u64, // hash of play(parent, mv), computed once at expansion
    tactical: bool, // gives check, or queen lands within Chebyshev 2 of the enemy king (expansion-time)
}

struct NodeC {
    board: Board,
    hash: u64,
    legal: Vec<Move>,
    expanded: bool,
    eval_wp: Option<f32>,
    err_hat: f32,
    terminal_wp01: Option<f32>,
    mate1: bool,
    mate_plies: u8, // 0 = none, 1 = mate1, 3 = mate2 (non-1 reset on history change)
    solver: SolverC,
    visits: u32,
    value_sum: f64, // stm-at-this-node win prob, summed over sims through here
    // Recursive-backup value (stm-at-this-node win prob): recomputed
    // bottom-up along the simulation path from children's *current*
    // q_backed (KataGo-style), alpha-blended with the raw eval. Only
    // valid when `q_backed_valid` (set by expansion/recompute while
    // recursive backup is enabled); otherwise `est_wp01` falls back to
    // the classic visit-mean. See `recompute_q_backed_c`.
    q_backed: f32,
    q_backed_valid: bool,
    /// Two-slot neural killer cache (Stage B0 Sibling Refutation Transfer):
    /// opponent reply moves that refuted a child subtree under this node
    /// (`Q` surge >= 0.12 over raw leaf eval at N >= 8) so newly expanded
    /// sibling children give those legal replies a prior floor immediately.
    refute_mvs: [Option<Move>; 2],
    edges: Vec<EdgeC>,
}

impl NodeC {
    fn new(board: Board) -> Self {
        // Node identity hash uses effective EP (Stage B0 fix): positions
        // link when `same_position` holds (placement/side/castling + legal
        // EP), preventing aliasing and false DAG cycles on legal EP squares.
        let hash = crate::board::effective_ep_hash(&board);
        let legal = legal_moves(&board);
        let mut terminal_wp01 = terminal_wp_stm(&board, &legal);
        // Pure fifty-move is NOT intrinsic to the node: with clock-insensitive
        // identity the same node can be arrived at below or at hm=100.
        // Fifty is handled per-arrival in search_c selection (cur_hm).
        // Mate/stalemate/insufficient remain intrinsic (placement-based).
        if board.halfmove_clock() >= 100 && !legal.is_empty()
            && !crate::board::insufficient_material(&board) {
            terminal_wp01 = None;
        }
        let solver = match terminal_wp01 {
            Some(w) if w == 0.0 && legal.is_empty() && in_check(&board) => SolverC::Loss(0),
            Some(_) => SolverC::Draw,
            None => SolverC::Unknown,
        };
        let q_backed_init = solver.wp01().or(terminal_wp01).unwrap_or(0.5);
        Self { board, hash, legal, expanded: false, eval_wp: None, err_hat: 0.0, terminal_wp01,
               mate1: false, mate_plies: 0, solver, visits: 0, value_sum: 0.0,
               q_backed: q_backed_init, q_backed_valid: false,
               refute_mvs: [None, None], edges: Vec::new() }
    }
    /// Current stm win-prob estimate: backed-up mean if visited, else the
    /// raw NN value (or exact terminal/solver value).
    fn est_wp01(&self) -> f32 {
        if let Some(w) = self.solver.wp01() {
            return w;
        }
        if let Some(w) = self.terminal_wp01 {
            return w;
        }
        if self.q_backed_valid {
            return self.q_backed;
        }
        if self.visits > 0 {
            return (self.value_sum / self.visits as f64) as f32;
        }
        self.eval_wp.unwrap_or(0.5)
    }
}

pub struct CTree {
    nodes: Vec<NodeC>,
    table: std::collections::HashMap<u64, usize>,
    root: usize,
}

impl CTree {
    /// (arena nodes, visits at the current root) for UCI telemetry.
    pub fn telemetry(&self) -> (usize, u32) {
        (self.nodes.len(), self.nodes[self.root].visits)
    }
    /// Principal-variation depth: follow most-visited edges from the root
    /// until an unexpanded/terminal node. Depth probes compare searches by
    /// wall-time depth reached, not just evals spent.
    pub fn pv_depth(&self) -> usize {
        let mut cur = self.root;
        let mut depth = 0usize;
        // Transposition linking can point a most-visited edge back to an
        // ancestor (DAG cycle, e.g. bishop/king shuffles): stop before
        // revisiting a node instead of counting the loop forever.
        let mut seen = vec![self.root];
        loop {
            let node = &self.nodes[cur];
            if !node.expanded || node.edges.is_empty() {
                return depth;
            }
            let Some(e) = node.edges.iter().max_by_key(|e| e.visits) else { return depth };
            let Some(ci) = e.child else { return depth + 1 };
            if seen.contains(&ci) {
                return depth;
            }
            depth += 1;
            if depth > 512 {
                return depth;
            }
            seen.push(ci);
            cur = ci;
        }
    }
    /// Principal variation as UCI strings: follow most-visited edges from
    /// the root (same path as [`Self::pv_depth`], so lengths agree).
    pub fn pv_line(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = self.root;
        let mut seen = vec![self.root]; // DAG cycles: stop before revisiting
        loop {
            if out.len() > 512 {
                break;
            }
            let node = &self.nodes[cur];
            if !node.expanded || node.edges.is_empty() {
                break;
            }
            let Some(e) = node.edges.iter().max_by_key(|e| e.visits) else { break };
            if let Some(ci) = e.child {
                if seen.contains(&ci) {
                    break;
                }
            }
            out.push(cozy_chess::util::display_uci_move(&node.board, e.mv).to_string());
            let Some(ci) = e.child else { break };
            seen.push(ci);
            cur = ci;
        }
        out
    }
    /// `(visits, Q, prior)` for a root edge, if it was expanded.
    pub fn root_edge(&self, mv: Move) -> Option<(u32, f32, f32)> {
        self.nodes[self.root].edges.iter().find(|e| e.mv == mv)
            .map(|e| {
                let q = if e.visits > 0 {
                    match e.child {
                        Some(ci) if self.nodes[ci].q_backed_valid => 1.0 - self.nodes[ci].q_backed,
                        _ => (e.w / e.visits as f64) as f32,
                    }
                } else { 0.0 };
                (e.visits, q, e.prior)
            })
    }
    /// Root `(wp, Vec<(mv, visits, visited_q_or_nan, prior)>)` for S3 distillation dumping.
    pub fn root_edge_dump(&self, opts: &SearchCOptions) -> (f32, Vec<(Move, u32, f32, f32)>) {
        let root = &self.nodes[self.root];
        let root_wp = if root.q_backed_valid { root.q_backed } else { root.est_wp01() };
        let edges = root.edges.iter().map(|e| {
            let q = if e.visits > 0 { edge_q_c(self, e, 0.0, opts) } else { f32::NAN };
            (e.mv, e.visits, q, e.prior)
        }).collect();
        (root_wp, edges)
    }
    /// Win-probability -> centipawns for UCI `score cp` (400 * logit).
    /// Display scale only; the search itself works in win-prob units.
    pub fn wp_to_cp(q: f32) -> i64 {
        let q = (q.clamp(0.001, 0.999)) as f64;
        (400.0 * (q / (1.0 - q)).ln()).round() as i64
    }
    /// One UCI `info` line summarising the current root: PV depth, score
    /// (from `mv`'s root-edge Q, else the root estimate), PV, plus Lily
    /// extras (`lily_sims/lily_tree/lily_hits/lily_q`) for custom GUIs.
    /// `nn`/`hits`/`sims` are this-move counters supplied by the caller.
    pub fn info_string(&self, mv: Option<Move>, nn: usize, time_ms: f64, hits: usize, sims: usize) -> String {
        let depth = self.pv_depth();
        let q = mv.and_then(|m| self.root_edge(m)).map(|(_, q, _)| q)
            .unwrap_or_else(|| self.nodes[self.root].est_wp01());
        let pv = self.pv_line();
        let ms = time_ms.max(1.0);
        let mut s = format!(
            "info depth {depth} seldepth {depth} score cp {} nodes {nn} nps {} time {}",
            Self::wp_to_cp(q),
            (nn as f64 * 1000.0 / ms) as u64,
            ms as u64,
        );
        if !pv.is_empty() {
            s.push_str(&format!(" pv {}", pv.join(" ")));
        }
        s.push_str(&format!(
            " lily_sims {sims} lily_tree {} lily_hits {hits} lily_q {q:.3}",
            self.nodes.len()
        ));
        s
    }
    fn new(root_board: Board) -> Self {
        let node = NodeC::new(root_board);
        let hash = node.hash;
        Self { nodes: vec![node], table: std::collections::HashMap::from([(hash, 0)]), root: 0 }
    }
    /// Minimax-backed root values (experiment): for each root edge, the
    /// value for the root side to move when both sides play minimax over
    /// the *existing* tree (visited edges only), falling back to each
    /// node's backed-up estimate at the depth/visit frontier. Unlike the
    /// mean-Q backup, an opponent refutation that was explored at all
    /// dominates the move's value instead of being diluted across visits
    /// (Stockfish's root scores are minimax scores at a completed depth;
    /// Mode C's mean-Q is not). DAG cycles resolve to the repeated node's
    /// estimate via the path guard.
    pub fn minimax_root_values(&self, max_depth: usize) -> Vec<Option<f32>> {
        struct Mm<'a> {
            tree: &'a CTree,
            memo: std::collections::HashMap<(usize, usize), f32>,
            path: Vec<usize>,
        }
        impl Mm<'_> {
            fn value(&mut self, idx: usize, depth_left: usize) -> f32 {
                let node = &self.tree.nodes[idx];
                if let Some(w) = node.solver.wp01() {
                    return w;
                }
                if depth_left == 0 || !node.expanded || node.edges.is_empty() || self.path.contains(&idx) {
                    return node.est_wp01();
                }
                if let Some(&v) = self.memo.get(&(idx, depth_left)) {
                    return v;
                }
                self.path.push(idx);
                let mut best = f32::NEG_INFINITY;
                let mut any = false;
                for ei in 0..node.edges.len() {
                    let e = &self.tree.nodes[idx].edges[ei];
                    if e.visits == 0 {
                        continue;
                    }
                    let Some(ci) = e.child else { continue };
                    any = true;
                    let v = 1.0 - self.value(ci, depth_left - 1);
                    if v > best {
                        best = v;
                    }
                }
                self.path.pop();
                let result = if any { best } else { node.est_wp01() };
                self.memo.insert((idx, depth_left), result);
                result
            }
        }
        let mut mm = Mm { tree: self, memo: Default::default(), path: Vec::new() };
        let root_node = &self.nodes[self.root];
        let mut out = Vec::with_capacity(root_node.edges.len());
        for ei in 0..root_node.edges.len() {
            let e = &root_node.edges[ei];
            out.push(e.child.map(|ci| 1.0 - mm.value(ci, max_depth.saturating_sub(1))));
        }
        out
    }
}

/// In-flight-edge virtual-loss flavour for threaded Mode C (see
/// `SearchCOptions::vl_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VlMode {
    /// Virtual mean: Q held at its current estimate, in-flight sims only
    /// inflate N (shrinking the UCB bonus). Gentle at low visit counts.
    Mean,
    /// Classic virtual loss: in-flight sims count as visits at
    /// `vl_value` (0.0 = a loss), dragging Q down while dispatched.
    Loss,
}

/// Env-parsed virtual-loss flavour/value (`LINN_C_VL=loss|mean`, default
/// mean; `LINN_C_VL_VALUE`, default 0.0).
pub fn vl_from_env() -> (VlMode, f32) {
    let mode = match std::env::var("LINN_C_VL").ok().as_deref() {
        Some("loss") => VlMode::Loss,
        _ => VlMode::Mean,
    };
    let value = std::env::var("LINN_C_VL_VALUE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    (mode, value)
}

#[derive(Clone, Debug)]
pub struct SearchCOptions {
    pub budget_nn: usize,      // NN evals (misses) allowed this move
    pub c_puct: f32,           // exploration constant (1.2-1.8 sensible)
    pub fpu_reduction: f32,    // FPU = Q_parent - red*sqrt(visited prior sum)
    pub mate_node_cap: u64,    // root mate oracle + per-node mate-in-1 cap
    pub rep_wp: f32,
    pub use_solver: bool,      // proof propagation + solver-aware selection/root
    pub use_mate1: bool,       // exact mate-in-1 check before NN (leaf value)
    pub use_reuse: bool,       // re-root the persistent tree across moves
    /// Progressive widening: 0 = all moves eligible (default). Otherwise an
    /// unvisited, unlinked edge is selectable only if its prior rank is
    /// below max(widen_base, sqrt(parent visits)) — focuses small budgets.
    pub widen_base: usize,
    /// Root choice: 0 = most visits; 1 = robust-Q (best Q among edges with
    /// at least half the max visits; measured default — beats most-visits
    /// at every budget tested, puzzles @64-400 +3..+9, match_fast @200
    /// .885->.940). 2 = Q among edges with visits >= max(32, total/50)
    /// (absolute reliability floor; fixes the half-max gate excluding a
    /// solid #2 move, nf6 regression). 3 = Q among top-3 by visits.
    /// Modes 2/3 are experiments behind LINN_C_ROOTQ until gated.
    pub root_mode: u32,
    /// UCI `searchmoves`: if set, root choice is restricted to these
    /// moves (selection may still explore others; the returned move is
    /// always allowed, and the root mate oracle is ignored if its move
    /// is excluded).
    pub root_allow: Option<Vec<Move>>,
    /// Visit decay applied to the re-rooted node's edges/node counters
    /// when a persistent tree is reused across moves (Bug 4): inherited
    /// visit counts accumulated as a mid-tree frontier otherwise skew
    /// the robust-Q gate and UCB. Q means are preserved (w and visits
    /// scale together). 1.0 = no decay, 0.5 = default halving.
    pub reuse_decay: f32,
    /// Stage 1: pessimistic Dueling-Q FPU blunder brake (`min(fpu, Q_hat - offset)`).
    pub use_q_fpu: bool,
    pub q_fpu_offset: f32,
    pub q_fpu_alpha: f32,
    /// Stage 1: value-error head c_puct modulation (0.0 disables).
    pub err_cpuct_scale: f32,
    /// Root visit floor: the top-`root_floor_topk` root moves by prior are
    /// guaranteed sims up to a budget-scaled visit target before PUCT takes
    /// over at the root (0 = off, the shipped default). Prevents prior/
    /// concentration starvation where plausible alternatives sit at ~100
    /// sims (2026-12-11 b4 game). Gate (full-1000 puzzles + paired matches
    /// vs SF2500) was neutral-to-slightly-negative, so it stays env-opt-in
    /// via LINN_C_ROOT_FLOOR rather than default-on.
    pub root_floor_topk: usize,
    /// Floor visit target = budget_nn / root_floor_div, clamped [8, 4000].
    pub root_floor_div: usize,
    /// Cheap material-AB root veto (experiment): after Mode-C choice, a
    /// µs-eval PVS search scores the position; if its best move beats the
    /// Mode-C choice by more than `cheap_veto_cp` at depth >= 5, override.
    pub cheap_veto: bool,
    pub cheap_veto_cp: i32,
    pub cheap_ab_nodes: u64,
    /// LCB root choice (mode 5): z for Q − z·σ/√N on fresh-visit deltas.
    pub lcb_z: f32,
    /// Prior std-dev floor for the mode-5 LCB variance (2026-12-11 §15):
    /// fresh-visit Welford variance collapses at small N, so the pooled
    /// variance is (SSD + 16·σ0²)/(N+16). 0 disables (pure empirical).
    pub lcb_sigma0: f32,
    /// Recursive (KataGo-style) backup: recompute each path node's
    /// `q_backed` bottom-up from children's current backed values
    /// (fixes stale transposition edge Qs) and read edge Q from the child
    /// instead of the frozen visit-mean. **Default on at β=0** (pure
    /// recursive mean; adopted 2026-12-11 after blindspots 22/35 clean,
    /// full-1000 puzzles 977, hard-set 22/263 default-misses solved, and
    /// calibrated fixed-node matches +5.0/+3.5 pts per 60 — §15). β>0
    /// softmax stays env-experimental (`LINN_C_BACKUP_BETA`).
    pub recursive_backup: bool,
    /// Softmax temperature for the recursive backup: child values are
    /// visit-weighted with weights `N_e·exp(β·(v−v_max))`. β=0 is the
    /// pure recursive visit-mean (ablation for the stale-edge fix alone);
    /// β≈4–6 adds in-search minimax sensitivity. Env `LINN_C_BACKUP_BETA`
    /// (setting it — even to 0 — implies `recursive_backup`).
    pub backup_beta: f32,
    /// Confidence-ramped opponent-only softmax backup (experiment,
    /// 2026-12-13 #2): when >0, at opponent nodes (stm != root stm) the
    /// per-edge temperature ramps as `β_e = β_max·min(1,(N_e−1)/15)`
    /// (0 for N_e<4 handled by the ramp itself near 0) and weights use
    /// the LCB-adjusted value `v − k/√N_e` (`backup_conf_k`), while the
    /// weighted mean still averages raw `v`. At own nodes `backup_beta`
    /// applies unchanged. Rationale: global β>0 was match-negative
    /// because 1-visit optimistic spikes got full softmax leverage;
    /// the ramp gives them none until a refutation has real visits.
    /// Env `LINN_C_BACKUP_RAMP` (setting it implies `recursive_backup`).
    pub backup_beta_ramp: f32,
    /// LCB coefficient `k` for ramp-mode weights (env
    /// `LINN_C_BACKUP_CONF_K`, default 0.5).
    pub backup_conf_k: f32,
    /// Persistent Dueling-Q pseudo-visit weight `k` in `edge_q_c`
    /// (experiment #3a): when `> 0.0` and `e.visits > 0` (non-proven
    /// child), `edge_q_c` returns `(N_e·Q_backed + k·q_init)/(N_e + k)`
    /// so `q_init` smoothly decays over ~2–5 visits instead of vanishing
    /// after visit 1. Env `LINN_C_Q_INIT_K` (0.0 disables, default).
    pub q_init_weight: f32,
    /// Confidence-weighted `v_raw` in `recompute_q_backed_c` (experiment
    /// #3b): scales raw leaf weight `1.0 / (1.0 + γ·err_hat²)` so high-
    /// error leaves yield faster to backed child estimates. Env
    /// `LINN_C_RAW_ERR_GAMMA` (0.0 disables, default).
    pub raw_err_gamma: f32,
    /// Mate-in-2 oracle at leaf expansion (`expand_node_c` and threaded
    /// workers, experiment #4): checks-only forced mate-in-2 (`Win(3)`),
    /// node-capped by `mate2_cap`. Env `LINN_C_MATE2` (off by default).
    pub use_mate2: bool,
    pub mate2_cap: u64,
    /// Gumbel-style deterministic Sequential Halving at root (experiment
    /// #5): when >0, keeps the top `gumbel_k` root moves by prior
    /// (respecting `root_allow`), divides `budget_nn` into `ceil(log2 m)`
    /// rounds allocating fresh root visits evenly among surviving moves,
    /// halves survivors each round by `ln(prior) + (50 + max_n)*c_scale*Q`,
    /// and picks the highest `completedQ` survivor at the end.
    /// Env `LINN_C_GUMBEL_K` (0 = off, default), `LINN_C_GUMBEL_SCALE` (default 0.5).
    pub gumbel_k: usize,
    pub gumbel_cscale: f32,
    /// Stability-aware clock checkpoints (experiment #6, UCI clock play):
    /// stops early at 45% of nominal time when top-1 is stable/dominant,
    /// and extends past `soft_deadline` toward `deadline` on flips,
    /// close margins (<0.03), or falling eval (>0.04 drop).
    /// Env `LINN_C_SMART_CLOCK` (off by default).
    pub smart_clock: bool,
    /// Reuse-aware Lc0-style smooth time manager + `root_mode=1`
    /// visit-impossibility smart pruning (compatible with `threads > 1`).
    /// Env `LINN_C_SMOOTH_TM` (on by default in UCI; `0` opts out).
    pub smooth_tm: bool,
    /// Divisor on remaining simulated visits in `root_mode=1` smart pruning
    /// (`1.0` = strict math, `>1.0` = slightly more aggressive; `<=0.0` disables
    /// smart pruning while keeping smooth TM budgeting). Env `LINN_C_SMART_PRUNE_FACTOR`.
    pub smart_pruning_factor: f32,
    /// PV-injection verifier (experiment): at ~80% of the NN budget run
    /// `cheap_ab` (damped PST, capped nodes); if it flags a ≥`pv_inject_cp`
    /// drop on the interim leader, force-expand its refutation PV into
    /// the tree, back it up, and spend the remaining budget searching —
    /// the NN, not the crude eval, makes the final call (no hard veto).
    pub pv_inject: bool,
    pub pv_inject_cp: i32,
    pub pv_inject_ab_nodes: u64,
    /// PST weight (%) for the injection probe's eval (25 = heavily damped:
    /// material + SEE qsearch dominate, PST only tie-breaks).
    pub pv_inject_pst_pct: i32,
    /// Policy temperature at expansion (experiment, 2026-12-12): priors are
    /// tempered `p^(1/T)` renormalised (softmax(logits/T) equivalently).
    /// T=1.0 (default) is identity; T>1 flattens the over-peaked policy
    /// head so low-prior tactical replies (Qh1 at 0.0018) retain enough
    /// UCB mass to be explored. Env `LINN_C_POLICY_TEMP`.
    pub policy_temp: f32,
    /// Log-scaled c_puct growth (experiment, 2026-12-12, Lc0-style):
    /// effective c = base + factor·ln((visits+base)/base) in selection.
    /// 0.0 (default) disables (flat c_puct as before). Widening mainly
    /// kicks in at high-visit tactical hubs. Env `LINN_C_CPUCT_LOG`.
    pub cpuct_log_factor: f32,
    /// Opponent check floor (experiment, 2026-12-12): at opponent nodes
    /// (stm != root stm) with at least `opp_tact_min_node_visits` visits,
    /// selection forcibly visits tactical replies (checks, queen moves
    /// landing within Chebyshev 2 of our king) until each reaches
    /// `opp_tact_floor_k` visits (0 = off, the default). Rationale: the
    /// Qh1 exhibit — a winning check with prior 0.0018 never enters the
    /// visited set under PUCT, and 1-8 visits are poisoned by the shallow
    /// leaf eval; only a Q-blind floor bootstraps the refutation subtree.
    /// Env `LINN_C_OPP_TACT_K` / `LINN_C_OPP_TACT_MINV`.
    pub opp_tact_floor_k: u32,
    pub opp_tact_min_node_visits: u32,
    /// Minimum sim-path depth for the tactical floor (default 2). Raising
    /// it restricts forcing to deep tactical nodes only (the shallow
    /// principal opponent nodes are where forcing dilutes values most).
    /// Env `LINN_C_OPP_TACT_MINDEPTH`.
    pub opp_tact_min_depth: usize,
    /// Stage B0 Sibling Refutation Transfer ("neural killers"): prior floor
    /// granted on newly expanded sibling children for surprise refutations
    /// discovered under another sibling of the same parent (0.0 disables).
    pub sibling_refute_floor: f32,
    /// Stage B0 subtree-wide BFS visit decay on tree reuse (false = root only).
    pub subtree_decay: bool,
    /// Worker threads for Mode C: 1 (default) = classic single-thread loop,
    /// bit-identical. >1 = shared-tree SMP: `threads` workers dispatch
    /// B=1 leaves concurrently behind one coarse tree lock, NN evals run
    /// outside the lock, in-flight edges are virtual-loss/mean adjusted.
    /// Env `LINN_THREADS` (runners) / UCI `Threads` option. Root-mode 5
    /// (LCB snapshot) and PV-injection fall back to the classic loop.
    pub threads: usize,
    /// In-flight scoring flavour when `threads > 1` (env `LINN_C_VL`).
    pub vl_mode: VlMode,
    /// Virtual-loss target value in [0, 1] (`Loss` mode only; env
    /// `LINN_C_VL_VALUE`, default 0.0).
    pub vl_value: f32,
}

impl Default for SearchCOptions {
    fn default() -> Self {
        Self { budget_nn: 200, c_puct: 1.5, fpu_reduction: 0.3,
               mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               use_solver: true, use_mate1: true, use_reuse: true,
               widen_base: 0, root_mode: 1, root_allow: None, reuse_decay: 0.5,
               use_q_fpu: true, q_fpu_offset: 0.05, q_fpu_alpha: 1.0, err_cpuct_scale: 0.5,
               root_floor_topk: 0, root_floor_div: 20, cheap_veto: false, cheap_veto_cp: 100, cheap_ab_nodes: 200_000,
               lcb_z: 1.0, lcb_sigma0: 0.20,
               recursive_backup: true, backup_beta: 0.0, backup_beta_ramp: 0.0, backup_conf_k: 0.5,
               q_init_weight: 0.0, raw_err_gamma: 0.0,
               use_mate2: false, mate2_cap: 256,
               gumbel_k: 0, gumbel_cscale: 0.5,
               smart_clock: false,
               smooth_tm: true, smart_pruning_factor: 1.6,
               pv_inject: false, pv_inject_cp: 100, pv_inject_ab_nodes: 200_000, pv_inject_pst_pct: 25,
               policy_temp: 1.0, cpuct_log_factor: 0.0,
               opp_tact_floor_k: 0, opp_tact_min_node_visits: 64, opp_tact_min_depth: 2,
               sibling_refute_floor: 0.0, subtree_decay: false,
               threads: 1, vl_mode: VlMode::Mean, vl_value: 0.0 }
    }
}

enum ExpandC {
    Value(f32), // exact or NN leaf value, stm at the node
    Forced,     // single-legal node expanded without NN; keep selecting
}

fn mate_oracle_c(board: &Board, history: Option<&HistoryBoard>, opts: &SearchCOptions) -> (Option<u8>, u64) {
    let mut nodes_used = 0u64;
    if opts.use_mate1 {
        let (m1, u1) = find_forced_mate_nodes(board, 1, opts.mate_node_cap);
        nodes_used += u1;
        if m1.is_some() {
            return (Some(1), nodes_used);
        }
    }
    if opts.use_mate2 && board.halfmove_clock() < 98 {
        let mut n2 = 0u64;
        let m2 = mate_in(board, 2, &mut n2, opts.mate2_cap);
        nodes_used += n2;
        if let Some(mv) = m2 {
            let child = play(board, mv);
            if legal_moves(&child).is_empty() {
                return (Some(1), nodes_used);
            }
            if !history.map_or(false, |h| h.repetition_count(&child) >= 2) {
                return (Some(3), nodes_used);
            }
        }
    }
    (None, nodes_used)
}

/// Expand a frontier node: terminal/history-repetition/mate-in-1 (and
/// optional mate-in-2) exact leaves first (zero NN), then the NN eval
/// (single, B=1). Forced single-move nodes get their sole edge at prior 1 with no eval.
#[allow(clippy::too_many_arguments)]
fn expand_node_c(
    ctx: &mut EvalCtx, tree: &mut CTree, idx: usize,
    history: Option<&HistoryBoard>, opts: &SearchCOptions, stats: &mut FastStats,
) -> ExpandC {
    if tree.nodes[idx].terminal_wp01.is_some() {
        stats.expansions += 1;
        let w = tree.nodes[idx].est_wp01();
        tree.nodes[idx].q_backed = w;
        tree.nodes[idx].q_backed_valid = true;
        return ExpandC::Value(w);
    }
    // Third occurrence in real game history is an exact draw, checked
    // before mate threats (the game would already be drawn).
    let rep_count = history.map_or(0, |h| h.repetition_count(&tree.nodes[idx].board));
    if rep_count >= 2 {
        if opts.use_solver {
            tree.nodes[idx].solver = SolverC::Draw;
        }
        stats.expansions += 1;
        tree.nodes[idx].q_backed = 0.5;
        tree.nodes[idx].q_backed_valid = true;
        return ExpandC::Value(0.5);
    }
    if (opts.use_mate1 || opts.use_mate2) && !ctx.deadline_exceeded() {
        let (mate_plies, nodes_used) = mate_oracle_c(&tree.nodes[idx].board, history, opts);
        stats.mate_oracle_nodes += nodes_used;
        if let Some(plies) = mate_plies {
            tree.nodes[idx].mate1 = plies == 1;
            tree.nodes[idx].mate_plies = plies;
            if opts.use_solver {
                tree.nodes[idx].solver = SolverC::Win(plies);
            }
            stats.expansions += 1;
            tree.nodes[idx].q_backed = 1.0;
            tree.nodes[idx].q_backed_valid = true;
            return ExpandC::Value(1.0);
        }
    }
    if tree.nodes[idx].legal.len() == 1 {
        let mv = tree.nodes[idx].legal[0];
        let ch = crate::board::effective_ep_hash(&play(&tree.nodes[idx].board, mv));
        tree.nodes[idx].edges = vec![EdgeC { in_flight: 0, mv, prior: 1.0, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: None, rank: 0, child_hash: ch, tactical: false }];
        tree.nodes[idx].expanded = true;
        stats.expansions += 1;
        stats.forced_nodes += 1;
        return ExpandC::Forced;
    }
    let board = tree.nodes[idx].board.clone();
    let legal = tree.nodes[idx].legal.clone();
    let ev = ctx.eval_one(&board, &legal);
    apply_nn_expansion_c(tree, idx, &ev, opts);
    stats.expansions += 1;
    ExpandC::Value(ev.wp)
}

/// Apply an NN evaluation to an unexpanded node: store value/err-hat and
/// build edges with priors, ranks, child hashes and tactical flags.
/// Shared by the single-thread expansion and the threaded workers (which
/// evaluate outside the tree lock and apply here). Caller ensures the
/// node is not already expanded.
fn apply_nn_expansion_c(tree: &mut CTree, idx: usize, ev: &EvalOut, opts: &SearchCOptions) {
    let board = tree.nodes[idx].board.clone();
    let legal = tree.nodes[idx].legal.clone();
    let node = &mut tree.nodes[idx];
    node.eval_wp = Some(ev.wp);
    node.q_backed = ev.wp;
    node.q_backed_valid = opts.recursive_backup;
    node.err_hat = ev.err_hat;
    // Prior ranks (for widening) and child hashes (so selection never has
    // to play the move just to test path repetition). Optional policy
    // temperature flattens priors before they are stored on edges.
    let probs = temper_probs(&ev.probs, opts.policy_temp);
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| cmp_f32(probs[b], probs[a]));
    let mut ranks = vec![0u16; legal.len()];
    for (r, &i) in order.iter().enumerate() {
        ranks[i] = r.min(u16::MAX as usize) as u16;
    }
    // Enemy king square (for the tactical queen-adjacency flag): the
    // Qh1 exhibit is not a check — it is a queen landing two squares from
    // the enemy king (h1 vs Kh3), a mate-netting motif the policy head
    // rated 0.0018. Flagging it at expansion costs one king lookup/node.
    let enemy_king_sq: Option<usize> = board.colored_pieces(!board.side_to_move(), Piece::King)
        .into_iter().next().map(|sq| sq as usize);
    node.edges = legal.iter().zip(probs.iter()).enumerate()
        .map(|(i, (&mv, &p))| {
            let cb = play(&board, mv);
            let queen_adj_king = board.piece_on(mv.from) == Some(Piece::Queen)
                && enemy_king_sq.is_some_and(|k| {
                    let (tf, tr) = ((mv.to as usize) % 8, (mv.to as usize) / 8);
                    let (kf, kr) = (k % 8, k / 8);
                    tf.abs_diff(kf) <= 2 && tr.abs_diff(kr) <= 2
                });
            EdgeC { in_flight: 0,
                mv, prior: p,
                q_init: ev.q_wps.as_ref().map(|qs| qs[i]),
                visits: 0, w: 0.0, w2: 0.0, child: None,
                rank: ranks[i], child_hash: crate::board::effective_ep_hash(&cb),
                tactical: in_check(&cb) || queen_adj_king,
            }
        })
        .collect();
    node.expanded = true;
}

/// Temper a policy distribution: `p^(1/T)` renormalised (= softmax(logits/T)).
/// Supports both sharpening (`0 < T < 1`) and flattening (`T > 1`).
/// T=1 (or non-positive/NaN, or all-zero input) is the identity. Monotonic, so
/// prior ranks are unchanged; only UCB mass is redistributed.
fn temper_probs(probs: &[f32], temp: f32) -> Vec<f32> {
    if !(temp > 0.0 && temp.is_finite()) || (temp - 1.0).abs() < 1e-6 {
        return probs.to_vec();
    }
    let p_max = probs.iter().copied().fold(0.0f32, f32::max);
    if !(p_max > 0.0 && p_max.is_finite()) {
        return probs.to_vec();
    }
    let inv = 1.0f64 / temp as f64;
    let inv_max = 1.0f64 / p_max as f64;
    let w: Vec<f64> = probs.iter().map(|&p| {
        if p > 0.0 {
            (p as f64 * inv_max).powf(inv)
        } else {
            0.0
        }
    }).collect();
    let s: f64 = w.iter().sum();
    if s > 0.0 && s.is_finite() {
        w.iter().map(|&x| (x / s) as f32).collect()
    } else {
        probs.to_vec()
    }
}

/// Effective c_puct at a node: flat `base` when `log_factor` is 0, else
/// Lc0-style log growth `base + factor·ln((visits+base)/base)` (equals
/// `base` at 0 visits, grows ~logarithmically at high-visit hubs).
fn cpuct_at(base: f32, parent_visits: u32, log_factor: f32) -> f32 {
    if log_factor <= 0.0 || base <= 0.0 {
        base
    } else {
        base + log_factor * ((parent_visits as f32 + base) / base).ln()
    }
}

/// PUCT selection at an expanded node (all values parent-stm win prob).
/// `parent_visits`/`depth` describe the sim-path arrival at this node
/// (parent node's visit count, edges traversed from the root); used only
/// by the opponent tactical floor to restrict forcing to principal
/// opponent nodes (see below).
fn select_edge_c(tree: &CTree, idx: usize, opts: &SearchCOptions, tabu: &[usize], parent_visits: u32, depth: usize) -> usize {
    let node = &tree.nodes[idx];
    let est = node.est_wp01();
    let visited_prior_sum: f32 = node.edges.iter().filter(|e| e.visits > 0).map(|e| e.prior).sum();
    let fpu = est - opts.fpu_reduction * visited_prior_sum.sqrt();
    let c_puct = if opts.err_cpuct_scale > 0.0 && node.err_hat > 0.0 {
        opts.c_puct * (1.0 + opts.err_cpuct_scale * (node.err_hat - 0.15)).clamp(0.75, 1.5)
    } else {
        opts.c_puct
    };
    let c_puct = cpuct_at(c_puct, node.visits, opts.cpuct_log_factor);
    let sqrt_parent = ((node.visits as f32) + 1.0).sqrt();
    // Progressive widening gate (off when widen_base == 0): fresh edges
    // beyond the current width are not selectable yet.
    let widen_limit = if opts.widen_base == 0 {
        usize::MAX
    } else {
        opts.widen_base.max(sqrt_parent as usize)
    };
    // Solver-picker fix (2026-12-12): never spend sims on a child proven
    // Win for the opponent (a proven loss for the mover) while a selectable
    // unproven sibling exists. Previously such edges kept winning selection
    // (their U bonus beat the negative FPU of untouched siblings), burning
    // 100k+ zero-eval sims into an already-refuted subtree while unknown
    // moves sat at 0 visits — and a zero-visit move was then played.
    // "Selectable" respects the same tabu/widening gates as the loop below,
    // so the loop always retains at least one candidate. Backup safety
    // (Winands' caveat): `recompute_q_backed_c` weights only visited edges
    // and solver propagation still scans every edge, so freezing a proven
    // edge's visits cannot inflate the parent's proof or its backed value
    // once siblings accumulate visits.
    let proven_loss = |e: &EdgeC| -> bool {
        opts.use_solver && e.child.is_some_and(|ci| tree.nodes[ci].solver.is_win())
    };
    let has_unproven_sibling = node.edges.iter().enumerate().any(|(ei, e)| {
        !tabu.contains(&ei)
            && !(e.visits == 0 && e.child.is_none() && (e.rank as usize) >= widen_limit)
            && !proven_loss(e)
    });
    // Opponent tactical floor (experiment, default off): at *principal*
    // opponent nodes — stm != root stm, depth >= 2, and holding at least
    // half of the sim-path parent's visits — force tactical replies
    // (checks / queen near our king) up to the visit floor regardless of
    // Q. PUCT alone never enters a 0.0018-prior tactical reply, and the
    // first visits are poisoned by shallow leaf evals (Qh1 exhibit:
    // 1v→Q0.058, 8v→0.226, ~32v bootstraps). The depth/share restrictions
    // are load-bearing: forcing tactical breadth at *every* opponent node
    // was measured to divert budget from the main line and dilute backed
    // values (the H9 effect — Kg2's Q rose), while the oracle single-node
    // force flipped cleanly. Least-visited tactical reply first; tabu,
    // widening and proven-loss gates respected.
    let principal_opp_node = depth >= opts.opp_tact_min_depth && parent_visits > 0
        && (node.visits as u64) * 2 >= parent_visits as u64;
    if opts.opp_tact_floor_k > 0 && principal_opp_node && node.visits >= opts.opp_tact_min_node_visits {
        let root_stm = tree.nodes[tree.root].board.side_to_move();
        if node.board.side_to_move() != root_stm {
            let mut forced: Option<usize> = None;
            for (ei, e) in node.edges.iter().enumerate() {
                if tabu.contains(&ei) || !e.tactical || e.visits >= opts.opp_tact_floor_k {
                    continue;
                }
                if e.visits == 0 && e.child.is_none() && (e.rank as usize) >= widen_limit {
                    continue;
                }
                if proven_loss(e) {
                    continue;
                }
                match forced {
                    None => forced = Some(ei),
                    Some(b) if e.visits < node.edges[b].visits
                        || (e.visits == node.edges[b].visits && e.prior > node.edges[b].prior) => forced = Some(ei),
                    _ => {}
                }
            }
            if let Some(ei) = forced {
                return ei;
            }
        }
    }
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_prior = f32::NEG_INFINITY;
    for (ei, e) in node.edges.iter().enumerate() {
        if tabu.contains(&ei) {
            continue;
        }
        if e.visits == 0 && e.child.is_none() && (e.rank as usize) >= widen_limit {
            continue;
        }
        if has_unproven_sibling && proven_loss(e) {
            continue;
        }
        let edge_fpu = if opts.use_q_fpu {
            if let Some(q_hat) = e.q_init {
                let q_pess = (q_hat - opts.q_fpu_offset).clamp(0.0, 1.0);
                let blended = (1.0 - opts.q_fpu_alpha) * fpu + opts.q_fpu_alpha * q_pess;
                fpu.min(blended)
            } else {
                fpu
            }
        } else {
            fpu
        };
        let q = match e.child {
            Some(ci) if opts.use_solver => tree.nodes[ci].solver.wp01().map(|w| 1.0 - w)
                .unwrap_or_else(|| edge_q_c(tree, e, edge_fpu, opts)),
            _ => edge_q_c(tree, e, edge_fpu, opts),
        };
        // Threaded in-flight adjustment (in_flight is always 0 on the
        // single-thread path, so the classic scores are unchanged): Mean
        // holds Q and inflates N (shrinks U); Loss pulls Q toward
        // `vl_value` with the in-flight sims counted as visits.
        let infl = e.in_flight as f32;
        let (q, visits_eff) = if infl > 0.0 {
            let nv = e.visits as f32;
            let q_adj = match opts.vl_mode {
                VlMode::Mean => q,
                VlMode::Loss => (q * nv + opts.vl_value * infl) / (nv + infl),
            };
            (q_adj, nv + infl)
        } else {
            (q, e.visits as f32)
        };
        let u = c_puct * e.prior * sqrt_parent / (1.0 + visits_eff);
        let score = q + u;
        if score > best_score + 1e-12 || ((score - best_score).abs() <= 1e-12 && e.prior > best_prior) {
            best = ei;
            best_score = score;
            best_prior = e.prior;
        }
    }
    best
}

/// Stability-aware clock checkpoints (experiment #6, SF timeman analog).
struct SmartClockTracker {
    t0: std::time::Instant,
    nominal_ms: u64,
    soft_deadline: std::time::Instant,
    prev_q: Option<f32>,
    early_leader: Option<Move>,
    mid_leader: Option<Move>,
    flipped_late: bool,
    extended: bool,
}

impl SmartClockTracker {
    fn new(
        t0: std::time::Instant, nominal_ms: u64,
        soft_deadline: std::time::Instant, prev_q: Option<f32>,
    ) -> Self {
        Self {
            t0, nominal_ms: nominal_ms.max(1), soft_deadline, prev_q,
            early_leader: None, mid_leader: None, flipped_late: false, extended: false,
        }
    }

    fn should_stop(
        &mut self, tree: &CTree, root: usize,
        root_snap: Option<&[(Move, u32, f64, f64)]>, opts: &SearchCOptions,
    ) -> bool {
        let now = std::time::Instant::now();
        self.should_stop_at(now, tree, root, root_snap, opts)
    }

    fn should_stop_at(
        &mut self, now: std::time::Instant, tree: &CTree, root: usize,
        root_snap: Option<&[(Move, u32, f64, f64)]>, opts: &SearchCOptions,
    ) -> bool {
        let cands = root_candidates_c(tree, root, opts);
        let allowed: Vec<(Move, u32, f32, f32, Option<SolverC>)> = match &opts.root_allow {
            Some(a) if !a.is_empty() => {
                let f: Vec<_> = cands.iter().copied().filter(|c| a.contains(&c.0)).collect();
                if f.is_empty() { cands } else { f }
            }
            _ => cands,
        };
        let Some(top_idx) = pick_best_c(&allowed, opts.use_solver, opts.root_mode) else {
            return now >= self.soft_deadline;
        };
        let (top1_mv, _, top1_q, _, _) = allowed[top_idx];
        let elapsed_ms = now.saturating_duration_since(self.t0).as_millis() as u64;

        if elapsed_ms.saturating_mul(100) >= self.nominal_ms.saturating_mul(25) && self.early_leader.is_none() {
            self.early_leader = Some(top1_mv);
        }
        if elapsed_ms.saturating_mul(100) >= self.nominal_ms.saturating_mul(50) {
            if self.mid_leader.is_none() {
                self.mid_leader = Some(top1_mv);
            } else if self.mid_leader != Some(top1_mv) {
                self.flipped_late = true;
                self.mid_leader = Some(top1_mv);
            }
        }

        let snap_visits = |mv: Move| -> u32 {
            root_snap.and_then(|s| s.iter().find(|x| x.0 == mv)).map_or(0, |x| x.1)
        };
        let mut tot_fresh: u64 = 0;
        let mut top1_fv: u64 = 0;
        let mut top2_q: Option<f32> = None;
        for (i, &(mv, v, q, _, cs)) in allowed.iter().enumerate() {
            let fv = v.saturating_sub(snap_visits(mv)) as u64;
            tot_fresh += fv;
            if i == top_idx {
                top1_fv = fv;
            } else if v > 0 && !(opts.use_solver && matches!(cs, Some(SolverC::Win(_)))) {
                top2_q = Some(top2_q.map_or(q, |m| m.max(q)));
            }
        }

        // 45% early-stop checkpoint: overwhelming leader (>=85% fresh visits, >0.05 gap, stable).
        if now < self.soft_deadline
            && elapsed_ms.saturating_mul(100) >= self.nominal_ms.saturating_mul(45)
            && tot_fresh >= 32
        {
            if let Some(q2) = top2_q {
                if top1_fv * 100 >= 85 * tot_fresh
                    && top1_q - q2 > 0.05
                    && tree.nodes[root].err_hat < 0.15
                    && self.early_leader == Some(top1_mv)
                {
                    return true;
                }
            }
        }

        // 65% early-stop checkpoint: clear stable leader (>=70% fresh visits, >0.025 gap, not falling).
        if now < self.soft_deadline
            && elapsed_ms.saturating_mul(100) >= self.nominal_ms.saturating_mul(65)
            && tot_fresh >= 48
        {
            let not_falling = !self.prev_q.is_some_and(|pq| top1_q + 0.03 < pq);
            if let Some(q2) = top2_q {
                if top1_fv * 100 >= 70 * tot_fresh
                    && top1_q - q2 > 0.025
                    && not_falling
                    && !self.flipped_late
                    && self.early_leader == Some(top1_mv)
                {
                    return true;
                }
            }
        }

        // Nominal soft-deadline checkpoint: extend ONLY on late best-move flip or falling eval.
        if now >= self.soft_deadline && !self.extended {
            let falling = self.prev_q.is_some_and(|pq| top1_q + 0.04 < pq);
            if self.flipped_late || falling {
                self.extended = true;
                return false;
            }
            return true;
        }
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct SmoothPruneCfg {
    reused_v: u32,
    min_fresh_sims: u32,
    sims_per_ms: f64,
}

fn smooth_tm_max_reuse(reuse_decay: f32) -> f64 {
    if reuse_decay > 0.0 && reuse_decay < 1.0 {
        (reuse_decay as f64).min(0.48)
    } else {
        0.70
    }
}

/// Update `tree_reuse_factor` (4-move half-life) from post-decay `reused_v`.
fn smooth_tm_update_reuse(tm: &mut SmoothTmState, reused_v: u32, reuse_decay: f32) {
    if let Some(prev_rv) = tm.prev_root_visits {
        if prev_rv > 0 {
            let max_reuse = smooth_tm_max_reuse(reuse_decay);
            let obs = (reused_v as f64 / prev_rv as f64).clamp(0.0, max_reuse);
            let alpha_reuse = 1.0 - 0.5_f64.powf(1.0 / 4.0);
            tm.tree_reuse_factor = ((1.0 - alpha_reuse) * tm.tree_reuse_factor + alpha_reuse * obs)
                .clamp(0.0, max_reuse);
        }
    }
}

/// Compute `(budget_ms, min_fresh_sims)` for one move under Lc0-style reuse-aware smooth TM.
/// Both `reused_v` and `tm.tree_reuse_factor` are in post-decay root-visit units.
fn compute_smooth_tm_budget(
    tm: &SmoothTmState, clk: ClockGoParams, reused_v: u32, reuse_decay: f32,
) -> (u64, u32) {
    // Reserve 20 ms move overhead so zero-increment scrambles never overrun UCI IPC/thread latency.
    let usable_ms = clk.remaining_ms.saturating_sub(20) as f64;
    if usable_ms <= 2.0 {
        return (1, 1);
    }
    let inc_ms = clk.inc_ms as f64;
    let moves_left = clk.movestogo.filter(|&m| m > 0).map_or(22.0, |m| m as f64);
    let phase_mul = if clk.movestogo.is_some() {
        1.0
    } else {
        let m = clk.fullmove_number.max(1) as f64;
        if m < 25.0 {
            0.60 + 0.55 * ((m - 1.0) / 24.0)
        } else if m <= 40.0 {
            1.15 - 0.15 * ((m - 25.0) / 15.0)
        } else {
            1.0
        }
    };
    let spm = tm.sims_per_ms.max(0.05);
    let avg_new_sims = ((usable_ms + moves_left * inc_ms) * spm / moves_left) * phase_mul;
    let max_reuse = smooth_tm_max_reuse(reuse_decay);
    let reuse_f = tm.tree_reuse_factor.clamp(0.0, max_reuse);
    let avg_total_sims = avg_new_sims / (1.0 - reuse_f);
    let target_new_sims = (0.20 * avg_new_sims).max(avg_total_sims - reused_v as f64);
    let tu = tm.timeuse_factor.clamp(0.30, 1.0);
    let raw_ms = (target_new_sims / spm) / tu;
    let max_ms = (0.28 * usable_ms).max(1.0);
    let min_ms = if usable_ms < 60.0 { 1.0 } else { 5.0 };
    let budget_ms = raw_ms.min(max_ms).clamp(min_ms, (usable_ms * 0.90).max(1.0)) as u64;
    let min_fresh_sims = (0.20 * avg_new_sims)
        .clamp(8.0, (budget_ms as f64 * spm * 0.35).max(8.0))
        .round() as u32;
    (budget_ms, min_fresh_sims)
}

/// Post-search update of `sims_per_ms` and `timeuse_factor` (10-move half-life)
/// on real clock-bounded MCTS searches only.
fn smooth_tm_update_post(tm: &mut SmoothTmState, fresh_sims: u32, elapsed_ms: f64, eff_budget_ms: u64) {
    if elapsed_ms >= 3.0 && fresh_sims >= 8 {
        let obs_spm = (fresh_sims as f64 / elapsed_ms).clamp(0.05, 500.0);
        tm.sims_per_ms = (0.75 * tm.sims_per_ms + 0.25 * obs_spm).clamp(0.05, 500.0);
    }
    if eff_budget_ms >= 10 && fresh_sims >= 8 && elapsed_ms >= 2.0 {
        let obs_tu = (elapsed_ms / eff_budget_ms as f64).clamp(0.25, 1.0);
        let alpha_tu = 1.0 - 0.5_f64.powf(1.0 / 10.0);
        tm.timeuse_factor = ((1.0 - alpha_tu) * tm.timeuse_factor + alpha_tu * obs_tu).clamp(0.30, 1.0);
    }
}

/// Pure visit-impossibility smart pruning for `root_mode=1` (`2 * v >= max_v`):
/// stops only when `visits_leader == max_v` (no Q-vs-visits conflict) AND
/// `second_max_v + rem_sims + in_flight < ceil(0.5 * max_v)`, so no challenger
/// can even enter the `0.5 * max_v` pool.
fn should_smart_prune_root_mode1(
    tree: &CTree,
    root: usize,
    opts: &SearchCOptions,
    fresh_sims: u32,
    min_fresh_sims: u32,
    rem_ms: f64,
    sims_per_ms: f64,
) -> bool {
    if opts.root_mode != 1 || !(opts.smart_pruning_factor > 0.0) || fresh_sims < min_fresh_sims {
        return false;
    }
    if !tree.nodes[root].expanded || tree.nodes[root].edges.is_empty() {
        return false;
    }
    let all_cands = root_candidates_c(tree, root, opts);
    let cands: Vec<(Move, u32, f32, f32, Option<SolverC>)> = match &opts.root_allow {
        Some(a) if !a.is_empty() => {
            let f: Vec<_> = all_cands.iter().copied().filter(|c| a.contains(&c.0)).collect();
            if f.is_empty() { all_cands } else { f }
        }
        _ => all_cands,
    };
    if cands.len() <= 1 {
        return true;
    }
    if opts.use_solver && cands.iter().any(|c| matches!(c.4, Some(SolverC::Loss(_)))) {
        return true;
    }
    let Some(leader_idx) = pick_best_c(&cands, opts.use_solver, 1) else {
        return false;
    };
    let eligible: Vec<usize> = if opts.use_solver {
        let f: Vec<usize> = cands.iter().enumerate()
            .filter(|(_, c)| !matches!(c.4, Some(SolverC::Win(_))))
            .map(|(i, _)| i)
            .collect();
        if f.is_empty() { (0..cands.len()).collect() } else { f }
    } else {
        (0..cands.len()).collect()
    };
    let max_v = eligible.iter().map(|&i| cands[i].1).max().unwrap_or(0);
    if max_v < 2 || cands[leader_idx].1 != max_v {
        return false;
    }
    let second_max_v = eligible.iter()
        .filter(|&&i| i != leader_idx)
        .map(|&i| cands[i].1)
        .max()
        .unwrap_or(0);
    let in_flight: u64 = tree.nodes[root].edges.iter().map(|e| e.in_flight as u64).sum();
    let rem_sims: u64 = ((rem_ms.max(0.0) * sims_per_ms.max(0.05)) / opts.smart_pruning_factor as f64).ceil() as u64;
    (second_max_v as u64 + rem_sims + in_flight) * 2 < max_v as u64
}

/// Deterministic Gumbel AlphaZero Sequential Halving state at the root
/// (experiment #5). Tracks fresh visits per root edge since search start,
/// splits the NN budget across `R = ceil(log2 m)` rounds, halves
/// candidates by `completedQ` + logit prior, and picks the final winner.
struct GumbelRoot {
    start_visits: Vec<u32>,
    survivors: Vec<usize>,
    rounds: usize,
    round_idx: usize,
}

impl GumbelRoot {
    fn init(tree: &CTree, root: usize, opts: &SearchCOptions) -> Option<Self> {
        let node = &tree.nodes[root];
        if !node.expanded || node.edges.is_empty() || opts.gumbel_k == 0 {
            return None;
        }
        let start_visits: Vec<u32> = node.edges.iter().map(|e| e.visits).collect();
        let allowed: Vec<usize> = (0..node.edges.len())
            .filter(|&i| root_allowed(&opts.root_allow, node.edges[i].mv))
            .collect();
        let non_lost: Vec<usize> = if opts.use_solver {
            let f: Vec<usize> = allowed.iter().copied()
                .filter(|&i| !node.edges[i].child.is_some_and(|ci| tree.nodes[ci].solver.is_win()))
                .collect();
            if f.is_empty() { allowed } else { f }
        } else {
            allowed
        };
        let mut survivors = non_lost;
        survivors.sort_by(|&a, &b| cmp_f32(node.edges[b].prior, node.edges[a].prior));
        survivors.truncate(opts.gumbel_k.max(1));
        if survivors.is_empty() {
            return None;
        }
        let m = survivors.len();
        let rounds = if m <= 1 { 1 } else { (m as f32).log2().ceil().max(1.0) as usize };
        Some(Self { start_visits, survivors, rounds, round_idx: 0 })
    }

    fn score_edge_raw(tree: &CTree, root: usize, ei: usize, max_n: f32, v_mix: f32, opts: &SearchCOptions) -> f32 {
        let e = &tree.nodes[root].edges[ei];
        let q_hat = if e.visits > 0 { edge_q_c(tree, e, 0.0, opts) } else { v_mix };
        let sigma_scale = (50.0 + max_n) * opts.gumbel_cscale;
        e.prior.max(1e-12).ln() + sigma_scale * q_hat
    }

    fn maybe_advance_round(&mut self, tree: &CTree, root: usize, nn_used: usize, budget: usize, opts: &SearchCOptions) {
        while self.round_idx + 1 < self.rounds && self.survivors.len() > 2 {
            let cutoff = ((self.round_idx + 1) * budget) / self.rounds;
            if nn_used < cutoff {
                break;
            }
            self.round_idx += 1;
            // Drop any newly proven-lost moves first (unless all are lost).
            if opts.use_solver {
                let non_lost: Vec<usize> = self.survivors.iter().copied()
                    .filter(|&i| !tree.nodes[root].edges[i].child.is_some_and(|ci| tree.nodes[ci].solver.is_win()))
                    .collect();
                if !non_lost.is_empty() {
                    self.survivors = non_lost;
                }
            }
            if self.survivors.len() <= 2 {
                break;
            }
            let v_mix = tree.nodes[root].est_wp01();
            let max_n = self.survivors.iter()
                .map(|&ei| tree.nodes[root].edges[ei].visits)
                .max().unwrap_or(0) as f32;
            self.survivors.sort_by(|&a, &b| {
                let sa = Self::score_edge_raw(tree, root, a, max_n, v_mix, opts);
                let sb = Self::score_edge_raw(tree, root, b, max_n, v_mix, opts);
                cmp_f32(sb, sa)
                    .then_with(|| cmp_f32(tree.nodes[root].edges[b].prior, tree.nodes[root].edges[a].prior))
            });
            let keep = self.survivors.len().div_ceil(2).max(2);
            self.survivors.truncate(keep);
        }
    }

    fn pick_next_edge(&self, tree: &CTree, root: usize, tabu: &[usize], opts: &SearchCOptions) -> Option<usize> {
        let node = &tree.nodes[root];
        let mut best: Option<usize> = None;
        let mut best_fresh = u32::MAX;
        let mut best_prior = f32::NEG_INFINITY;
        for &ei in &self.survivors {
            if tabu.contains(&ei) {
                continue;
            }
            let e = &node.edges[ei];
            if opts.use_solver && e.child.is_some_and(|ci| tree.nodes[ci].solver != SolverC::Unknown) {
                continue;
            }
            let fresh = e.visits.saturating_sub(self.start_visits[ei]);
            if fresh < best_fresh || (fresh == best_fresh && e.prior > best_prior) {
                best = Some(ei);
                best_fresh = fresh;
                best_prior = e.prior;
            }
        }
        best
    }

    fn pick_final_move(&self, tree: &CTree, root: usize, opts: &SearchCOptions) -> Option<Move> {
        let node = &tree.nodes[root];
        let mut pool: Vec<usize> = if opts.use_solver {
            let f: Vec<usize> = self.survivors.iter().copied()
                .filter(|&i| !node.edges[i].child.is_some_and(|ci| tree.nodes[ci].solver.is_win()))
                .collect();
            if f.is_empty() { self.survivors.clone() } else { f }
        } else {
            self.survivors.clone()
        };
        if pool.is_empty() {
            return None;
        }
        let visited: Vec<usize> = pool.iter().copied().filter(|&i| node.edges[i].visits > 0).collect();
        if !visited.is_empty() {
            pool = visited;
        }
        let v_mix = node.est_wp01();
        let max_n = pool.iter().map(|&ei| node.edges[ei].visits).max().unwrap_or(0) as f32;
        pool.into_iter().max_by(|&a, &b| {
            let sa = Self::score_edge_raw(tree, root, a, max_n, v_mix, opts);
            let sb = Self::score_edge_raw(tree, root, b, max_n, v_mix, opts);
            cmp_f32(sa, sb)
                .then_with(|| node.edges[a].visits.cmp(&node.edges[b].visits))
                .then_with(|| cmp_f32(node.edges[a].prior, node.edges[b].prior))
        }).map(|ei| node.edges[ei].mv)
    }
}

/// Root visit floor: among the top-`topk` root edges by prior (respecting
/// `searchmoves`), return the least-visited one still below the visit
/// target, if any. Target scales with the NN budget: alternates cannot be
/// starved at ~100 sims while the favourite accumulates thousands on
/// shallow, biased leaf values (observed 2026-12-11: h4h5 at 105 sims,
/// Q=0.30, vs Stockfish's best move).
fn forced_root_floor_edge(tree: &CTree, root: usize, opts: &SearchCOptions, target: u32) -> Option<usize> {
    if opts.root_floor_topk == 0 {
        return None;
    }
    let node = &tree.nodes[root];
    let mut idx: Vec<usize> = (0..node.edges.len())
        .filter(|&i| root != tree.root || root_allowed(&opts.root_allow, node.edges[i].mv))
        .collect();
    if idx.is_empty() {
        return None;
    }
    idx.sort_by(|&a, &b| cmp_f32(node.edges[b].prior, node.edges[a].prior));
    idx.truncate(opts.root_floor_topk);
    // Effective visits count in-flight sims (0 on the single-thread path).
    let eff = |i: usize| node.edges[i].visits + node.edges[i].in_flight;
    let mut best: Option<usize> = None;
    for &i in &idx {
        let v = eff(i);
        if v >= target {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if v < eff(b)
                || (v == eff(b) && node.edges[i].prior > node.edges[b].prior) => best = Some(i),
            _ => {}
        }
    }
    best
}

fn edge_q_c(tree: &CTree, e: &EdgeC, fpu: f32, opts: &SearchCOptions) -> f32 {
    if opts.use_solver {
        if let Some(ci) = e.child {
            if let Some(w) = tree.nodes[ci].solver.wp01() {
                return 1.0 - w;
            }
        }
    }
    let q_backed = if opts.recursive_backup {
        // Read the child's *current* backed value, not the value frozen
        // into this edge's mean when the sim last traversed it: a
        // refutation discovered via a transposition sibling propagates
        // to this parent immediately (the §14 stale-edge hole).
        if let Some(ci) = e.child {
            if tree.nodes[ci].q_backed_valid {
                Some(1.0 - tree.nodes[ci].q_backed)
            } else if e.visits == 0 {
                Some(1.0 - tree.nodes[ci].est_wp01())
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let q = q_backed.unwrap_or_else(|| {
        if e.visits > 0 {
            (e.w / e.visits as f64) as f32
        } else if let Some(ci) = e.child {
            1.0 - tree.nodes[ci].est_wp01()
        } else {
            fpu
        }
    });
    if e.visits > 0 && opts.q_init_weight > 0.0 {
        if let Some(qi) = e.q_init {
            let n = e.visits as f32;
            let k = opts.q_init_weight;
            return (n * q + k * qi) / (n + k);
        }
    }
    q
}

/// Parent-stm value of a *visited* edge under recursive backup: the
/// child's current backed value flipped, or the frozen mean for
/// unlinked (cycle/terminal) edges with no child node.
fn child_edge_value_c(tree: &CTree, e: &EdgeC) -> f32 {
    if let Some(ci) = e.child {
        if let Some(w) = tree.nodes[ci].solver.wp01() {
            return 1.0 - w;
        }
        if tree.nodes[ci].q_backed_valid {
            return 1.0 - tree.nodes[ci].q_backed;
        }
    }
    if e.visits > 0 {
        (e.w / e.visits as f64) as f32
    } else if let Some(ci) = e.child {
        1.0 - tree.nodes[ci].est_wp01()
    } else {
        0.5
    }
}

/// One bottom-up recursive-backup recomputation for `idx` (§15):
/// `Q(u) = (v_raw + N_tot·Q_children) / (1 + N_tot)` where Q_children is
/// the visit-weighted softmax (temperature β) mean of child values.
/// β=0 ⇒ pure recursive visit-mean. Only visited edges participate; a
/// child already holds a finite `q_backed`, so DAG cycles/transpositions
/// need no recursion — the caller walks the finite sim path leaf-up.
fn recompute_q_backed_c(tree: &mut CTree, idx: usize, opts: &SearchCOptions) {
    if let Some(w) = tree.nodes[idx].solver.wp01() {
        tree.nodes[idx].q_backed = w;
        tree.nodes[idx].q_backed_valid = true;
        return;
    }
    if let Some(w) = tree.nodes[idx].terminal_wp01 {
        tree.nodes[idx].q_backed = w;
        tree.nodes[idx].q_backed_valid = true;
        return;
    }
    if !tree.nodes[idx].expanded {
        if let Some(ev) = tree.nodes[idx].eval_wp {
            tree.nodes[idx].q_backed = ev;
            tree.nodes[idx].q_backed_valid = true;
        }
        return;
    }
    // Ramp mode (experiment #2): opponent nodes only (stm != root stm).
    let ramp_opp = opts.backup_beta_ramp > 0.0
        && tree.nodes[tree.root].board.side_to_move() != tree.nodes[idx].board.side_to_move();
    let v_conf = |v: f32, n: u32| -> f32 {
        if ramp_opp {
            v - opts.backup_conf_k / (n as f32).sqrt()
        } else {
            v
        }
    };
    let beta_e = |n: u32| -> f32 {
        if ramp_opp {
            if n < 4 {
                0.0
            } else {
                opts.backup_beta_ramp * (((n - 1) as f32) / 15.0).min(1.0)
            }
        } else {
            opts.backup_beta
        }
    };
    let mut vmax = f32::NEG_INFINITY;
    let mut ntot: u32 = 0;
    for e in &tree.nodes[idx].edges {
        if e.visits > 0 {
            let v = child_edge_value_c(tree, e);
            let vc = v_conf(v, e.visits);
            if vc > vmax { vmax = vc; }
            ntot += e.visits;
        }
    }
    if ntot == 0 {
        if let Some(ev) = tree.nodes[idx].eval_wp {
            tree.nodes[idx].q_backed = ev;
            tree.nodes[idx].q_backed_valid = true;
        }
        return;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for e in &tree.nodes[idx].edges {
        if e.visits > 0 {
            let v = child_edge_value_c(tree, e) as f64;
            let vc = v_conf(v as f32, e.visits) as f64;
            let wt = e.visits as f64 * (beta_e(e.visits) as f64 * (vc - vmax as f64)).exp();
            num += wt * v;
            den += wt;
        }
    }
    let q_children = if den > 0.0 { num / den } else { 0.5 };
    // v_raw blends in AFTER the softmax with weight 1/(1+N_tot): an
    // optimistic raw eval can never be amplified by β, and its influence
    // vanishes as the subtree accumulates visits.
    let v_raw = tree.nodes[idx].eval_wp
        .unwrap_or_else(|| tree.nodes[idx].est_wp01()) as f64;
    let w_raw = if opts.raw_err_gamma > 0.0 {
        let err = tree.nodes[idx].err_hat as f64;
        1.0 / (1.0 + (opts.raw_err_gamma as f64) * err * err)
    } else {
        1.0
    };
    let q = ((w_raw * v_raw + ntot as f64 * q_children) / (w_raw + ntot as f64)).clamp(0.0, 1.0) as f32;
    tree.nodes[idx].q_backed = q;
    tree.nodes[idx].q_backed_valid = true;
}

/// One bottom-up solver recomputation for `idx` (path nodes only).
/// Conservative under DAG cycles: an unknown-solver child blocks proof.
fn recompute_solver_c(tree: &mut CTree, idx: usize, opts: &SearchCOptions) {
    if !opts.use_solver || tree.nodes[idx].solver != SolverC::Unknown {
        return;
    }
    let node = &tree.nodes[idx];
    if node.terminal_wp01.is_some() || node.mate1 || node.mate_plies > 0 {
        return; // settled at expansion
    }
    if !node.expanded {
        return;
    }
    let mut all_known = true;
    let mut min_child_loss: Option<u8> = None;
    let mut max_child_win: u8 = 0;
    let mut all_child_win = true;
    for e in &node.edges {
        match e.child {
            None => { all_known = false; all_child_win = false; }
            Some(ci) => match tree.nodes[ci].solver {
                // Winner minimises mate distance: fastest forced mate.
                SolverC::Loss(d) => {
                    min_child_loss = Some(min_child_loss.map_or(d, |m: u8| m.min(d)));
                    all_child_win = false;
                }
                // Loser maximises mate distance (only used if all children win).
                SolverC::Win(d) => { max_child_win = max_child_win.max(d); }
                SolverC::Draw => { all_child_win = false; }
                SolverC::Unknown => { all_known = false; all_child_win = false; }
            },
        }
    }
    let s = if let Some(d) = min_child_loss {
        SolverC::Win(d.saturating_add(1))
    } else if all_known {
        if all_child_win { SolverC::Loss(max_child_win.saturating_add(1)) } else { SolverC::Draw }
    } else {
        SolverC::Unknown
    };
    if s != SolverC::Unknown {
        tree.nodes[idx].solver = s;
    }
}

/// Create (or table-link) the child node for `parent`'s edge `ei`.
/// Returns the child index. Caller checked path-repetition beforehand.
/// Linking uses clock-insensitive identity (Bug 6a): table keyed by
/// `hash_without_ep`, verified with cozy `same_position` (placement,
/// side, castling, and effective EP must match; clocks may differ).
fn create_child_c(tree: &mut CTree, parent: usize, ei: usize) -> usize {
    let mv = tree.nodes[parent].edges[ei].mv;
    let board = play(&tree.nodes[parent].board, mv);
    let hash = crate::board::effective_ep_hash(&board);
    if let Some(&ci) = tree.table.get(&hash) {
        if tree.nodes[ci].board.same_position(&board) {
            tree.nodes[parent].edges[ei].child = Some(ci);
            return ci;
        }
    }
    let ci = tree.nodes.len();
    tree.nodes.push(NodeC::new(board));
    tree.table.insert(hash, ci);
    tree.nodes[parent].edges[ei].child = Some(ci);
    ci
}

/// True when `cur` counts dominate `prev` everywhere (same game, moves
/// appended). Repetition proofs (count>=2 ⇒ Draw) stay valid under
/// append-only growth; a fresh/different history does not.
fn history_is_append_only(
    prev: &std::collections::HashMap<u64, u8>, cur: &std::collections::HashMap<u64, u8>,
) -> bool {
    prev.iter().all(|(k, &v)| cur.get(k).copied().unwrap_or(0) >= v)
}

/// Drop history-dependent solver proofs after a non-append-only history
/// change (Bug 7: new `position` setup / analysis switch). Intrinsic
/// proofs survive: mate-in-1 (board-intrinsic) and intrinsic terminal
/// states (mate/stalemate/insufficient live in `terminal_wp01`). Pure
/// fifty-move is NOT intrinsic (terminal is None post-Bug 6a; it is
/// per-arrival in selection), so fifty-dependent proofs reset here.
fn invalidate_history_proofs(tree: &mut CTree) {
    for node in &mut tree.nodes {
        node.solver = if node.mate1 {
            SolverC::Win(1)
        } else if let Some(w) = node.terminal_wp01 {
            if w == 0.0 && node.legal.is_empty() && in_check(&node.board) {
                SolverC::Loss(0)
            } else {
                SolverC::Draw
            }
        } else {
            node.mate_plies = 0;
            SolverC::Unknown
        };
    }
}

/// Solver-state rank for root tie-breaking (higher is better at equal Q).
fn solver_rank_c(s: Option<SolverC>) -> u8 {
    match s {
        Some(SolverC::Loss(_)) => 3, // child is lost: winning for us
        Some(SolverC::Draw) => 2, // proved at least a draw for us
        Some(SolverC::Win(_)) => 0,  // child is won: losing for us
        _ => 1,                   // Unknown or uncreated child
    }
}

/// Root move choice over `(move, visits, Q, prior, child_solver)` rows.
/// Bug 4 fix: moves to a child *proven Win for the opponent* are excluded
/// from the pool (unless every candidate is one) — previously a stale
/// pre-proof mean-Q could outvote the proof. Proved-Loss children (winning
/// moves) still win on the spot. Robust-Q (root_mode=1) orders by
/// (Q, solver rank, visits, prior); most-visits (0) by
/// (visits, Q, solver rank, prior) — rank is a tie-break only, never ahead
/// of the primary evidence (a proved-draw quiet move at Q=0.5 must not
/// outrank a Q=0.67 capture merely for being proved).
/// Mate-distance rules (2026-12-12, solver-picker fix): among proved-Loss
/// (winning) children take the *fastest* mate (min child Loss distance);
/// if *every* candidate is a proved loss (child Win), take the *longest*
/// mate (max child Win distance) so Lily delays mate instead of walking
/// into mate-in-1 — previously all such moves tied at Q=0 and the picker
/// fell through to visits/prior, including zero-visit moves.
fn pick_best_c(
    cands: &[(Move, u32, f32, f32, Option<SolverC>)], use_solver: bool, root_mode: u32,
) -> Option<usize> {
    if cands.is_empty() {
        return None;
    }
    let dist_of = |i: usize| cands[i].4.and_then(|s| s.mate_dist()).unwrap_or(u8::MAX);
    if use_solver {
        // A move to a proved-loss child wins on the spot: fastest mate first.
        let win: Vec<usize> = cands.iter().enumerate()
            .filter(|(_, c)| c.4.is_some_and(|s| s.is_loss())).map(|(i, _)| i).collect();
        if !win.is_empty() {
            return Some(*win.iter().max_by(|&&a, &&b| {
                dist_of(b).cmp(&dist_of(a))
                    .then_with(|| cands[a].1.cmp(&cands[b].1))
                    .then_with(|| cmp_f32(cands[a].3, cands[b].3))
            }).unwrap());
        }
        // Every move is proven lost: delay mate as long as possible.
        if cands.iter().all(|c| matches!(c.4, Some(SolverC::Win(_)))) {
            return Some(cands.iter().enumerate().max_by(|&(a, _), &(b, _)| {
                dist_of(a).cmp(&dist_of(b))
                    .then_with(|| cands[a].1.cmp(&cands[b].1))
                    .then_with(|| cmp_f32(cands[a].3, cands[b].3))
            }).map(|(i, _)| i).unwrap());
        }
    }
    // Pool: exclude proved-Win-for-opponent children when alternatives exist.
    let pool: Vec<usize> = if use_solver {
        let f: Vec<usize> = cands.iter().enumerate()
            .filter(|(_, c)| !matches!(c.4, Some(SolverC::Win(_)))).map(|(i, _)| i).collect();
        if f.is_empty() { (0..cands.len()).collect() } else { f }
    } else {
        (0..cands.len()).collect()
    };
    if pool.iter().any(|&i| cands[i].1 > 0) {
        if root_mode >= 1 && root_mode <= 3 {
            // Q-ordered choice over a reliability pool, by (Q, solver rank,
            // visits, prior) — rank is a tie-break after Q, never ahead.
            // Pool rules:
            //   1: visits >= half the pool-max (classic robust-Q). Flaw: when
            //      the favourite takes >2/3 of sims, a #2 move with hundreds
            //      of visits (statistically solid Q) is excluded anyway —
            //      regression nf6: Rxe1 1287v Q0.528 vs sac 2669v, needed 1334.
            //   2: visits >= max(32, total/50) — absolute reliability floor.
            //   3: top-3 edges by visits.
            let qpool: Vec<usize> = match root_mode {
                1 => {
                    let maxv = pool.iter().map(|&i| cands[i].1).max().unwrap_or(0);
                    pool.iter().copied().filter(|&i| cands[i].1 * 2 >= maxv).collect()
                }
                2 => {
                    let total: u32 = pool.iter().map(|&i| cands[i].1).sum();
                    let thresh = (total / 50).max(32);
                    let q: Vec<usize> = pool.iter().copied()
                        .filter(|&i| cands[i].1 >= thresh).collect();
                    if q.is_empty() { pool.clone() } else { q }
                }
                _ => {
                    let mut s = pool.clone();
                    s.sort_by(|&a, &b| cands[b].1.cmp(&cands[a].1)
                        .then_with(|| cmp_f32(cands[b].3, cands[a].3)));
                    s.truncate(3);
                    s
                }
            };
            return Some(qpool.iter().copied()
                .max_by(|&a, &b| {
                    cmp_f32(cands[a].2, cands[b].2)
                        .then_with(|| solver_rank_c(cands[a].4).cmp(&solver_rank_c(cands[b].4)))
                        .then_with(|| cands[a].1.cmp(&cands[b].1))
                        .then_with(|| cmp_f32(cands[a].3, cands[b].3))
                }).unwrap());
        }
        return Some(pool.iter().copied()
            .max_by(|&a, &b| {
                cands[a].1.cmp(&cands[b].1)
                    .then_with(|| cmp_f32(cands[a].2, cands[b].2))
                    .then_with(|| solver_rank_c(cands[a].4).cmp(&solver_rank_c(cands[b].4)))
                    .then_with(|| cmp_f32(cands[a].3, cands[b].3))
            }).unwrap());
    }
    Some(pool.iter().copied()
        .max_by(|&a, &b| cmp_f32(cands[a].3, cands[b].3)).unwrap())
}

/// True when playing `mv` on `board` leaves the side to move at the child
/// a mate in 1 (checks/evasions only, node-capped — the same oracle
/// `expand_node_c` uses). Used by the zero-visit finalist audit in
/// `search_c`: an unexamined move must never be played blind into mate
/// when an examined alternative exists (2026-12-12 solver-picker fix).
fn move_allows_mate1(board: &Board, mv: Move, mate_node_cap: u64) -> bool {
    let child = play(board, mv);
    find_forced_mate_nodes(&child, 1, mate_node_cap).0.is_some()
}

/// Scale one (count, summed-value) pair by `decay`, preserving the mean
/// exactly: the sum scales by new/old count (not by `decay`), and a
/// positive count never truncates to 0 (1-visit edges keep their Q).
fn decay_counter(count: &mut u32, sum: &mut f64, decay: f32) {
    let old = *count;
    if old == 0 {
        *sum *= decay as f64;
        return;
    }
    let new = ((old as f32 * decay) as u32).max(1);
    *sum *= new as f64 / old as f64;
    *count = new;
}

const CTREE_COMPACT_TRIGGER: usize = 200_000;
const CTREE_COMPACT_KEEP: usize = 160_000;

/// Scale visit counters across the reachable DAG rooted at `root` by
/// `decay` (means preserved via `decay_counter`, cycle-safe via `seen`).
fn decay_subtree_visits(tree: &mut CTree, root: usize, decay: f32) {
    if !(decay > 0.0 && decay < 1.0) || root >= tree.nodes.len() {
        return;
    }
    let mut seen = vec![false; tree.nodes.len()];
    let mut queue = std::collections::VecDeque::new();
    seen[root] = true;
    queue.push_back(root);
    while let Some(ni) = queue.pop_front() {
        let node = &mut tree.nodes[ni];
        decay_counter(&mut node.visits, &mut node.value_sum, decay);
        for e in &mut node.edges {
            let vb = e.visits;
            decay_counter(&mut e.visits, &mut e.w, decay);
            if vb > 0 {
                e.w2 *= e.visits as f64 / vb as f64;
            }
            if let Some(ci) = e.child {
                if ci < seen.len() && !seen[ci] {
                    seen[ci] = true;
                    queue.push_back(ci);
                }
            }
        }
    }
}

/// Root-only visit decay helper.
fn decay_root_visits(tree: &mut CTree, root: usize, decay: f32) {
    if !(decay > 0.0 && decay < 1.0) || root >= tree.nodes.len() {
        return;
    }
    let node = &mut tree.nodes[root];
    decay_counter(&mut node.visits, &mut node.value_sum, decay);
    for e in &mut node.edges {
        let vb = e.visits;
        decay_counter(&mut e.visits, &mut e.w, decay);
        if vb > 0 {
            e.w2 *= e.visits as f64 / vb as f64;
        }
    }
}

/// BFS-compact `tree` onto nodes reachable from `root`, capped at
/// `max_keep` nodes. Remaps child indices and rebuilds `tree.table`;
/// returns the compacted root index (`0`).
fn compact_ctree(tree: &mut CTree, root: usize, max_keep: usize) -> usize {
    let cap = max_keep.max(1);
    let n = tree.nodes.len();
    if n == 0 || root >= n {
        return 0;
    }
    let mut remap: Vec<Option<usize>> = vec![None; n];
    let mut order: Vec<usize> = Vec::with_capacity(n.min(cap));
    remap[root] = Some(0);
    order.push(root);
    let mut head = 0usize;
    while head < order.len() {
        let ni = order[head];
        head += 1;
        for e in &tree.nodes[ni].edges {
            if order.len() >= cap {
                break;
            }
            if let Some(ci) = e.child {
                if ci < n && remap[ci].is_none() {
                    remap[ci] = Some(order.len());
                    order.push(ci);
                }
            }
        }
    }
    let mut old_nodes: Vec<Option<NodeC>> = std::mem::take(&mut tree.nodes).into_iter().map(Some).collect();
    let mut new_nodes: Vec<NodeC> = Vec::with_capacity(order.len());
    let mut new_table = std::collections::HashMap::with_capacity(order.len());
    for (new_i, &old_i) in order.iter().enumerate() {
        let mut node = old_nodes[old_i].take().expect("bfs unique");
        for e in &mut node.edges {
            e.child = e.child.and_then(|ci| remap.get(ci).copied().flatten());
        }
        new_table.insert(node.hash, new_i);
        new_nodes.push(node);
    }
    tree.nodes = new_nodes;
    tree.table = new_table;
    tree.root = 0;
    0
}

/// Record opponent refutation moves along the backed-up path onto their
/// parent node's neural-killer slots (`refute_mvs`) whenever an expanded
/// child (`visits >= 16`) uncovers a genuine winning/equalizing reply
/// (`v >= 0.55`, `>= +0.20` over raw leaf eval, `>= 6` edge visits).
fn record_parent_refutes(tree: &mut CTree, path: &[(usize, usize)]) {
    for &(ni, ei) in path.iter().rev() {
        let Some(ci) = tree.nodes[ni].edges[ei].child else { continue };
        let cnode = &tree.nodes[ci];
        if !cnode.expanded || cnode.visits < 16 {
            continue;
        }
        let Some(raw_opp) = cnode.eval_wp else { continue };
        let mut best_mv: Option<Move> = None;
        let mut best_v = (raw_opp + 0.20).max(0.55);
        for opp_e in &cnode.edges {
            if opp_e.visits >= 6 {
                let v = child_edge_value_c(tree, opp_e);
                if v >= best_v {
                    best_v = v;
                    best_mv = Some(opp_e.mv);
                }
            }
        }
        if let Some(rmv) = best_mv {
            let slots = &mut tree.nodes[ni].refute_mvs;
            if slots[0] != Some(rmv) {
                slots[1] = slots[0];
                slots[0] = Some(rmv);
            }
        }
    }
}

/// Boost legal killer moves inherited from `parent_idx` onto a freshly
/// expanded `child_idx` node when `floor > 0.0`, renormalizing priors and
/// refreshing `rank` order for progressive widening.
fn apply_sibling_refutes(tree: &mut CTree, child_idx: usize, parent_idx: usize, floor: f32) {
    if !(floor > 0.0) {
        return;
    }
    let refutes = tree.nodes[parent_idx].refute_mvs;
    if refutes[0].is_none() && refutes[1].is_none() {
        return;
    }
    let node = &mut tree.nodes[child_idx];
    if !node.expanded || node.edges.len() <= 1 {
        return;
    }
    let mut boosted = false;
    for e in &mut node.edges {
        if (Some(e.mv) == refutes[0] || Some(e.mv) == refutes[1]) && e.prior < floor {
            e.prior = floor;
            boosted = true;
        }
    }
    if !boosted {
        return;
    }
    let sum: f32 = node.edges.iter().map(|e| e.prior).sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for e in &mut node.edges {
            e.prior *= inv;
        }
    }
    let mut order: Vec<usize> = (0..node.edges.len()).collect();
    order.sort_by(|&a, &b| node.edges[b].prior.total_cmp(&node.edges[a].prior));
    for (r, &i) in order.iter().enumerate() {
        node.edges[i].rank = r.min(u16::MAX as usize) as u16;
    }
}

// ---------- cheap material AB (root veto experiment, opt-in) ----------
//
// PVS alpha-beta + SEE-filtered capture qsearch over a µs material/PST
// eval (port of src/bin/probe_ab.rs, which measured 0.8-3M nps through
// the cozy clone+movegen path). Used ONLY as a root-move veto: if the
// cheap search strongly disagrees with the Mode-C choice, override it.
// It never allocates NN evals (the Draft-B failure mode).

const CHEAP_MATE: i32 = 100_000;

fn cheap_pst(piece: Piece, sq: usize, black: bool) -> i32 {
    let f = (sq % 8) as i32;
    let r0 = (sq / 8) as i32;
    let r = if black { 7 - r0 } else { r0 };
    match piece {
        Piece::Pawn => 10 * r + (if f == 3 || f == 4 { 5 } else { 0 }),
        Piece::Knight => {
            let d = (f - 3).abs().max((r - 3).abs());
            [40, 25, 10, 0][d.min(3) as usize]
        }
        Piece::King => -10 * r,
        _ => 0,
    }
}

/// Material+PST eval in centipawns, side-to-move relative, with the PST
/// scaled by `pct` percent (25 = heavily damped: only
/// a ±10cp tie-break — used by the PV-injection probe so crude PST
/// gradients cannot trigger false tactical alarms).
fn cheap_eval_cp_pct(board: &Board, pct: i32) -> i32 {
    let stm = board.side_to_move();
    let stm_black = stm == cozy_chess::Color::Black;
    let mut s = 0i32;
    for &(pc, vi) in &[(Piece::Pawn, 100), (Piece::Knight, 300), (Piece::Bishop, 320),
                       (Piece::Rook, 500), (Piece::Queen, 900), (Piece::King, 20_000)] {
        for sq in board.colored_pieces(stm, pc) {
            s += vi + cheap_pst(pc, sq as usize, stm_black) * pct / 100;
        }
        for sq in board.colored_pieces(!stm, pc) {
            s -= vi + cheap_pst(pc, sq as usize, !stm_black) * pct / 100;
        }
    }
    s
}

#[derive(Clone, Copy, PartialEq)]
pub enum CheapBound { Exact, Lower, Upper }

pub struct CheapTt { depth: i32, bound: CheapBound, score: i32, mv: Option<Move> }

struct CheapAb {
    tt: std::collections::HashMap<u64, CheapTt>,
    nodes: u64,
    cap: u64,
    stop: bool,
    pst_pct: i32,
    hist: [[[i32; 64]; 64]; 2],
    killers: Vec<[Option<Move>; 2]>,
}

impl CheapAb {
    fn with_pst(cap: u64, pst_pct: i32) -> Self {
        Self { tt: std::collections::HashMap::new(), nodes: 0, cap, stop: false, pst_pct,
               hist: [[[0; 64]; 64]; 2], killers: Vec::new() }
    }

    fn piece_val(pc: Piece) -> i32 {
        match pc { Piece::Pawn => 100, Piece::Knight => 300, Piece::Bishop => 320,
                   Piece::Rook => 500, Piece::Queen => 900, Piece::King => 20_000 }
    }

    fn order(&self, board: &Board, moves: &mut Vec<Move>, tt_mv: Option<Move>, ply: usize) {
        let si = if board.side_to_move() == cozy_chess::Color::White { 0 } else { 1 };
        let score = |m: &Move| -> i32 {
            if Some(*m) == tt_mv { return 10_000_000; }
            if let Some(k) = self.killers.get(ply).and_then(|k| k.iter().find(|x| **x == Some(*m))) { let _ = k; return 5_000_000; }
            let cap_v = board.piece_on(m.to).map(Self::piece_val).unwrap_or(0);
            if cap_v > 0 || is_capture(board, *m) {
                let mv_val = board.piece_on(m.from).map(Self::piece_val).unwrap_or(100);
                return 1_000_000 + 10 * cap_v - mv_val / 10
                    + if see_approx_cp(board, *m) >= 0 { 500_000 } else { 0 };
            }
            self.hist[si][m.from as usize][m.to as usize]
        };
        moves.sort_by_key(|m| std::cmp::Reverse(score(m)));
    }

    fn qsearch(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.nodes & 1023 == 0 && self.nodes >= self.cap { self.stop = true; }
        if self.stop { return alpha; }
        let in_check = board.checkers().0 != 0;
        let stand = if in_check { -CHEAP_MATE } else { cheap_eval_cp_pct(board, self.pst_pct) };
        let mut best = stand;
        if !in_check && stand >= beta { return stand; }
        if !in_check && stand > alpha { alpha = stand; }
        let mut moves = legal_moves(board);
        if moves.is_empty() { return if in_check { -CHEAP_MATE + ply as i32 } else { stand }; }
        moves.retain(|&m| in_check || m.promotion.is_some()
            || (is_capture(board, m) && see_approx_cp(board, m) >= 0));
        self.order(board, &mut moves, None, ply);
        for m in moves {
            let child = play(board, m);
            let sc = -self.qsearch(&child, -beta, -alpha, ply + 1);
            if self.stop { return alpha; }
            if sc > best { best = sc; }
            if sc > alpha { alpha = sc; }
            if alpha >= beta { break; }
        }
        best
    }

    fn ab(&mut self, board: &Board, mut depth: i32, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.nodes & 1023 == 0 && self.nodes >= self.cap { self.stop = true; }
        if self.stop { return alpha; }
        let moves = legal_moves(board);
        let in_check = board.checkers().0 != 0;
        if ply > 0 {
            if let Some(w) = terminal_wp_stm(board, &moves) {
                return match w { 0.0 => -CHEAP_MATE + ply as i32, 0.5 => 0, _ => CHEAP_MATE - ply as i32 };
            }
        }
        if moves.is_empty() { return if in_check { -CHEAP_MATE + ply as i32 } else { 0 }; }
        if depth <= 0 { return self.qsearch(board, alpha, beta, ply); }
        if in_check { depth += 1; }

        let key = board.hash();
        let mut tt_mv = None;
        if let Some(e) = self.tt.get(&key) {
            tt_mv = e.mv;
            if e.depth >= depth {
                match e.bound {
                    CheapBound::Exact => return e.score,
                    CheapBound::Lower if e.score >= beta => return e.score,
                    CheapBound::Upper if e.score <= alpha => return e.score,
                    _ => {}
                }
            }
        }
        let mut moves = moves;
        self.order(board, &mut moves, tt_mv, ply);
        while self.killers.len() <= ply { self.killers.push([None, None]); }

        let mut best = -CHEAP_MATE - 1;
        let mut best_mv = None;
        let old_alpha = alpha;
        for (move_no, &m) in moves.iter().enumerate() {
            let child = play(board, m);
            let score = if move_no == 0 {
                -self.ab(&child, depth - 1, -beta, -alpha, ply + 1)
            } else {
                let r = if depth >= 3 && move_no > 3 && !in_check && !is_capture(board, m)
                    && m.promotion.is_none() { 1 } else { 0 };
                let s = -self.ab(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1);
                if !self.stop && s > alpha && s < beta {
                    -self.ab(&child, depth - 1, -beta, -alpha, ply + 1)
                } else { s }
            };
            if self.stop { return alpha; }
            if score > best {
                best = score; best_mv = Some(m);
                if score > alpha { alpha = score; }
            }
            if alpha >= beta {
                if !is_capture(board, m) {
                    let si = if board.side_to_move() == cozy_chess::Color::White { 0 } else { 1 };
                    let bonus = (depth * depth).min(400);
                    let h = &mut self.hist[si][m.from as usize][m.to as usize];
                    *h += bonus - *h * bonus.abs() / 1024;
                    let k = &mut self.killers[ply];
                    if k[0] != Some(m) { k[1] = k[0]; k[0] = Some(m); }
                }
                break;
            }
        }
        let bound = if best <= old_alpha { CheapBound::Upper }
            else if best >= beta { CheapBound::Lower } else { CheapBound::Exact };
        self.tt.insert(key, CheapTt { depth, bound, score: best, mv: best_mv });
        best
    }
}

/// Walk the cheap-AB transposition table from the position after
/// `first`, following stored best moves — the cheap search's refutation
/// line against `first` (for PV injection; §15).
fn cheap_tt_pv(tt: &std::collections::HashMap<u64, CheapTt>, board: &Board, first: Move, max_plies: usize) -> Vec<Move> {
    let mut pv = vec![first];
    let mut b = play(board, first);
    while pv.len() < max_plies {
        let moves = legal_moves(&b);
        if moves.is_empty() {
            break;
        }
        let Some(e) = tt.get(&b.hash()) else { break };
        let Some(m) = e.mv else { break };
        if !moves.contains(&m) {
            break;
        }
        pv.push(m);
        b = play(&b, m);
    }
    pv
}

/// Cheap-AB verdict for a Mode-C choice: iterative-deepening PVS root
/// search under a node cap, then a full-window score of `chosen` at the
/// deepest completed iteration. Returns
/// `(cheap_best, cheap_best_cp, chosen_cp, completed_depth)`, all cp from
/// the root side-to-move perspective; `None` if no depth completed or the
/// chosen-move scoring ran out of nodes (no verdict).
pub fn cheap_ab_root(board: &Board, chosen: Move, node_cap: u64) -> Option<(Move, i32, i32, i32)> {
    cheap_ab_root_pv(board, chosen, node_cap, 100).map(|(m, b, c, d, _)| (m, b, c, d))
}

/// As [`cheap_ab_root`], plus the cheap PV *against* `chosen` (chosen +
/// the cheap search's best replies, ≤8 plies, TT-walked) and a PST
/// weight in percent. The PV is what PV-injection force-expands.
pub fn cheap_ab_root_pv(board: &Board, chosen: Move, node_cap: u64, pst_pct: i32) -> Option<(Move, i32, i32, i32, Vec<Move>)> {
    let moves = legal_moves(board);
    if moves.len() <= 1 || !moves.contains(&chosen) {
        return None;
    }
    // Phase 1 (ID best-move search) runs under a sub-cap so a partial
    // iteration cannot eat the whole budget; phase 2 rescored both moves
    // with the remainder (a full-window re-search of `chosen` at the
    // deepest iteration otherwise blows the cap and yields no verdict).
    let mut ab = CheapAb::with_pst((node_cap / 3).max(1), pst_pct);
    let mut best_mv: Option<Move> = None;
    let mut best_score = 0i32;
    let mut done_depth = 0i32;
    for depth in 2..=14i32 {
        ab.stop = false;
        let mut ordered = moves.clone();
        ab.order(board, &mut ordered, best_mv, 0);
        let mut alpha = -CHEAP_MATE;
        let mut cur_mv: Option<Move> = None;
        let mut cur_score = -CHEAP_MATE - 1;
        for (i, &m) in ordered.iter().enumerate() {
            let child = play(board, m);
            let s = if i == 0 {
                -ab.ab(&child, depth - 1, -CHEAP_MATE, CHEAP_MATE, 1)
            } else {
                let sc = -ab.ab(&child, depth - 1, -alpha - 1, -alpha, 1);
                if !ab.stop && sc > alpha {
                    -ab.ab(&child, depth - 1, -CHEAP_MATE, -alpha, 1)
                } else { sc }
            };
            if ab.stop { break; }
            if s > cur_score { cur_score = s; cur_mv = Some(m); }
            if s > alpha { alpha = s; }
        }
        if ab.stop || cur_mv.is_none() {
            break;
        }
        done_depth = depth;
        best_score = cur_score;
        best_mv = cur_mv;
    }
    let cheap_best = best_mv?;
    if cheap_best == chosen {
        return Some((cheap_best, best_score, best_score, done_depth, vec![chosen]));
    }
    if ab.nodes >= node_cap {
        return None;
    }
    // Phase 2: rescore both moves full-window at the same depth, each with
    // half the remaining nodes (TT warm from phase 1).
    let remaining = node_cap - ab.nodes;
    ab.cap = ab.nodes + remaining / 2;
    ab.stop = false;
    let best_score2 = -ab.ab(&play(board, cheap_best), done_depth - 1, -CHEAP_MATE, CHEAP_MATE, 1);
    if ab.stop {
        return None;
    }
    ab.cap = node_cap;
    ab.stop = false;
    let chosen_score = -ab.ab(&play(board, chosen), done_depth - 1, -CHEAP_MATE, CHEAP_MATE, 1);
    if ab.stop {
        return None;
    }
    let pv = cheap_tt_pv(&ab.tt, board, chosen, 8);
    Some((cheap_best, best_score2, chosen_score, done_depth, pv))
}

// ---------- Mode D: student AB + PAWN root ordering (v1) ----------
//
// Design: docs/search-depth-brainstorm.md §3 (v1 = student AB + root PAWN
// ordering only; PAWN verification/arbitration is v2, §6). The bulk search
// runs on a µs-cost Tier-1 student eval; full PAWN is spent once at the
// root for move ordering (and the winning-repetition guard). The student
// seam is `student_eval_cp`: v1 ships the material+PST probe eval there;
// the trained mini-PAWN (dim96/L6, runs/mini96-l6) drops in behind the same
// signature (it needs only `&Board` + a `&PawnNet`, no EvalCtx, so the AB
// core does not change).

/// Tier-1 student evaluation (centipawns, stm-relative). v1 placeholder:
/// material + PST (the proven cheap probe). Replace body with the trained
/// student when its Rust inference is wired — callers must not care.
fn student_eval_cp(board: &Board) -> i32 {
    cheap_eval_cp_pct(board, 100)
}

/// Null-move board (side to move passes): EP cleared, the passing side's
/// castling rights revoked. Rebuilt via BoardBuilder (no make/unmake in
/// cozy-chess); `None` if the builder rejects it.
fn null_board(board: &Board) -> Option<Board> {
    use cozy_chess::{BoardBuilder, CastleRights};
    let stm = board.side_to_move();
    let mut b = BoardBuilder::from_board(board);
    b.side_to_move = !stm;
    b.en_passant = None;
    b.castle_rights[stm as usize] = CastleRights::EMPTY;
    b.halfmove_clock = board.halfmove_clock().saturating_add(1).min(255);
    b.build().ok()
}

#[derive(Clone, Debug)]
pub struct SearchDOptions {
    /// Student-AB node cap (bulk-search budget; PAWN evals are separate).
    pub node_cap: u64,
    pub mate_node_cap: u64,
    pub rep_wp: f32,
    /// UCI `searchmoves` restriction (root choice + ordering).
    pub root_allow: Option<Vec<Move>>,
    /// Spend one PAWN eval at the root for ordering (v1 arbitration).
    pub use_pawn_order: bool,
    /// Student seam: when true, the Tier-1 eval is `ctx.net`'s forward
    /// (wp→cp) instead of the material+PST placeholder. Intended use:
    /// load the trained mini-PAWN student as the engine net
    /// (`Net`/net-arg = mini96.bin) + `LINN_D_STUDENT=1` — student-only
    /// AB gate. With the champion net loaded this degenerates to
    /// full-PAWN-leaf AB (depth ~5; ablation only, not competitive).
    pub use_ctx_net_as_student: bool,
}

impl Default for SearchDOptions {
    fn default() -> Self {
        Self { node_cap: 1_000_000, mate_node_cap: DEFAULT_MATE_NODE_CAP,
               rep_wp: WINNING_REP_WP, root_allow: None, use_pawn_order: true,
               use_ctx_net_as_student: false }
    }
}

struct StudentAb<'a> {
    student_net: Option<&'a PawnNet>,
    tt: std::collections::HashMap<u64, CheapTt>,
    nodes: u64,
    cap: u64,
    stop: bool,
    deadline: Option<std::time::Instant>,
    stop_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    hist: [[[i32; 64]; 64]; 2],
    killers: Vec<[Option<Move>; 2]>,
    root_order: Vec<Move>,
    seldepth: usize,
}

impl<'a> StudentAb<'a> {
    fn new(student_net: Option<&'a PawnNet>, tt: std::collections::HashMap<u64, CheapTt>, cap: u64,
           deadline: Option<std::time::Instant>,
           stop_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
           root_order: Vec<Move>) -> Self {
        Self { student_net, tt, nodes: 0, cap, stop: false, deadline, stop_flag,
               hist: [[[0; 64]; 64]; 2], killers: Vec::new(), root_order, seldepth: 0 }
    }

    /// Tier-1 student eval (cp, stm-relative): trained-student forward
    /// when wired, else the material+PST placeholder (`student_eval_cp`).
    fn eval_cp(&self, board: &Board) -> i32 {
        match self.student_net {
            Some(net) => {
                let fwd = &net.forward_batch_seq(std::slice::from_ref(board))[0];
                CTree::wp_to_cp(fwd.wp) as i32
            }
            None => student_eval_cp(board),
        }
    }

    fn poll_stop(&mut self) {
        if self.nodes & 1023 != 0 {
            return;
        }
        if self.nodes >= self.cap
            || self.deadline.map_or(false, |d| std::time::Instant::now() >= d)
            || self.stop_flag.as_ref().map_or(false, |f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            self.stop = true;
        }
    }

    fn order(&self, board: &Board, moves: &mut Vec<Move>, tt_mv: Option<Move>, ply: usize) {
        let si = if board.side_to_move() == cozy_chess::Color::White { 0 } else { 1 };
        let score = |m: &Move| -> i32 {
            if Some(*m) == tt_mv { return 10_000_000; }
            if let Some(k) = self.killers.get(ply).and_then(|k| k.iter().find(|x| **x == Some(*m))) { let _ = k; return 5_000_000; }
            let cap_v = board.piece_on(m.to).map(CheapAb::piece_val).unwrap_or(0);
            if cap_v > 0 || is_capture(board, *m) {
                let mv_val = board.piece_on(m.from).map(CheapAb::piece_val).unwrap_or(100);
                return 1_000_000 + 10 * cap_v - mv_val / 10
                    + if see_approx_cp(board, *m) >= 0 { 500_000 } else { 0 };
            }
            // Root PAWN prior ordering (ply 0 only; below TT/killer/capture
            // tiers, above cold histories).
            let mut s = self.hist[si][m.from as usize][m.to as usize];
            if ply == 0 {
                if let Some(r) = self.root_order.iter().position(|x| x == m) {
                    s += 200_000 - (r as i32) * 1_000;
                }
            }
            s
        };
        moves.sort_by_key(|m| std::cmp::Reverse(score(m)));
    }

    fn qsearch(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.poll_stop();
        if self.stop { return alpha; }
        if ply > self.seldepth { self.seldepth = ply; }
        let in_check = board.checkers().0 != 0;
        let stand = if in_check { -CHEAP_MATE } else { self.eval_cp(board) };
        let mut best = stand;
        if !in_check && stand >= beta { return stand; }
        if !in_check && stand > alpha { alpha = stand; }
        let mut moves = legal_moves(board);
        if moves.is_empty() { return if in_check { -CHEAP_MATE + ply as i32 } else { stand }; }
        moves.retain(|&m| in_check || m.promotion.is_some()
            || (is_capture(board, m) && see_approx_cp(board, m) >= 0));
        self.order(board, &mut moves, None, ply);
        for m in moves {
            let child = play(board, m);
            let sc = -self.qsearch(&child, -beta, -alpha, ply + 1);
            if self.stop { return alpha; }
            if sc > best { best = sc; }
            if sc > alpha { alpha = sc; }
            if alpha >= beta { break; }
        }
        best
    }

    fn ab(&mut self, board: &Board, mut depth: i32, mut alpha: i32, beta: i32, ply: usize, pv_node: bool) -> i32 {
        self.nodes += 1;
        self.poll_stop();
        if self.stop { return alpha; }
        if ply > self.seldepth { self.seldepth = ply; }
        let moves = legal_moves(board);
        let in_check = board.checkers().0 != 0;
        if ply > 0 {
            if let Some(w) = terminal_wp_stm(board, &moves) {
                return match w { 0.0 => -CHEAP_MATE + ply as i32, 0.5 => 0, _ => CHEAP_MATE - ply as i32 };
            }
        }
        if moves.is_empty() { return if in_check { -CHEAP_MATE + ply as i32 } else { 0 }; }
        if depth <= 0 { return self.qsearch(board, alpha, beta, ply); }
        if in_check { depth += 1; } // check extension

        let key = board.hash();
        let mut tt_mv = None;
        if let Some(e) = self.tt.get(&key) {
            tt_mv = e.mv;
            if e.depth >= depth {
                match e.bound {
                    CheapBound::Exact => return e.score,
                    CheapBound::Lower if e.score >= beta => return e.score,
                    CheapBound::Upper if e.score <= alpha => return e.score,
                    _ => {}
                }
            }
        }

        let static_eval = self.eval_cp(board);
        let beta_matey = beta.abs() >= CHEAP_MATE - 1000;
        // Reverse futility (static pruning): shallow non-PV nodes where the
        // static eval already clears beta by a depth-scaled margin.
        if !pv_node && !in_check && !beta_matey && depth <= 4
            && static_eval - 100 * depth >= beta {
            return static_eval;
        }
        // Null-move pruning: pass the move at non-PV nodes; guarded by a
        // non-pawn piece existing (zugzwang guard) and mate-score cap.
        if !pv_node && !in_check && !beta_matey && depth >= 3 && static_eval >= beta {
            let stm = board.side_to_move();
            let has_nonpawn = [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen]
                .iter().any(|&pc| (board.colors(stm) & board.pieces(pc)).0 != 0);
            if has_nonpawn {
                if let Some(nb) = null_board(board) {
                    let r = if depth > 6 { 3 } else { 2 };
                    let sc = -self.ab(&nb, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                    if self.stop { return alpha; }
                    if sc >= beta {
                        return if sc >= CHEAP_MATE - 1000 { beta } else { sc };
                    }
                }
            }
        }

        let mut moves = moves;
        self.order(board, &mut moves, tt_mv, ply);
        while self.killers.len() <= ply { self.killers.push([None, None]); }

        let mut best = -CHEAP_MATE - 1;
        let mut best_mv = None;
        let old_alpha = alpha;
        for (move_no, &m) in moves.iter().enumerate() {
            let child = play(board, m);
            let score = if move_no == 0 {
                -self.ab(&child, depth - 1, -beta, -alpha, ply + 1, pv_node)
            } else {
                let child_in_check = child.checkers().0 != 0;
                let r = if depth >= 3 && move_no > 2 && !in_check && !child_in_check
                    && !is_capture(board, m) && m.promotion.is_none() {
                    1 + (move_no >= 8) as i32
                } else { 0 };
                let mut s = -self.ab(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, false);
                if !self.stop && s > alpha {
                    if r > 0 {
                        s = -self.ab(&child, depth - 1, -alpha - 1, -alpha, ply + 1, false);
                    }
                    if !self.stop && s > alpha && s < beta {
                        s = -self.ab(&child, depth - 1, -beta, -alpha, ply + 1, pv_node);
                    }
                }
                s
            };
            if self.stop { return alpha; }
            if score > best {
                best = score; best_mv = Some(m);
                if score > alpha { alpha = score; }
            }
            if alpha >= beta {
                if !is_capture(board, m) {
                    let si = if board.side_to_move() == cozy_chess::Color::White { 0 } else { 1 };
                    let bonus = (depth * depth).min(400);
                    let h = &mut self.hist[si][m.from as usize][m.to as usize];
                    *h += bonus - *h * bonus.abs() / 1024;
                    let k = &mut self.killers[ply];
                    if k[0] != Some(m) { k[1] = k[0]; k[0] = Some(m); }
                }
                break;
            }
        }
        let bound = if best <= old_alpha { CheapBound::Upper }
            else if best >= beta { CheapBound::Lower } else { CheapBound::Exact };
        // Depth here includes any check extension taken above (same
        // convention as CheapAb).
        self.tt.insert(key, CheapTt { depth, bound, score: best, mv: best_mv });
        best
    }
}

/// Mode D v1 (docs/search-depth-brainstorm.md §3/§6): iterative-deepening
/// PVS alpha-beta over the Tier-1 student eval, one PAWN eval at the root
/// for ordering, TT persisted in `ctx.d_tt`. Returns the student search's
/// best move (mate oracle first, winning-repetition guard applied).
/// PAWN PV-leaf verification/arbitration is v2 — not in this build.
pub fn search_d(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchDOptions,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);
    let t0 = std::time::Instant::now();

    if !ctx.deadline_exceeded() {
        let (mate_mv, nodes_used) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
        stats.mate_oracle_nodes += nodes_used;
        if let Some(m) = mate_mv {
            if root_allowed(&opts.root_allow, m) {
                stats.mate_move = true;
                stats.nn_evals = ctx.nn_evals - s_evals;
                stats.cache_hits = ctx.cache_hits - s_hits;
                return (Some(m), stats);
            }
        }
    }
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(legal[0]), stats);
    }
    let allowed: Vec<Move> = match &opts.root_allow {
        Some(a) if !a.is_empty() => {
            let f: Vec<Move> = legal.iter().copied().filter(|m| a.contains(m)).collect();
            if f.is_empty() { legal.clone() } else { f }
        }
        _ => legal.clone(),
    };

    // Root PAWN ordering (1 eval; may be a cache hit across moves).
    let (root_order, wp_root) = if opts.use_pawn_order && !ctx.deadline_exceeded() {
        let ev = ctx.eval_one(board, &legal);
        let mut idx: Vec<usize> = (0..legal.len()).collect();
        idx.sort_by(|&a, &b| cmp_f32(ev.probs[b], ev.probs[a]));
        (idx.iter().map(|&i| legal[i]).collect::<Vec<Move>>(), ev.wp)
    } else {
        (legal.clone(), 0.5)
    };
    let fallback = root_order.iter().copied().find(|m| allowed.contains(m))
        .unwrap_or(allowed[0]);

    let tt = std::mem::take(&mut ctx.d_tt);
    let deadline = ctx.deadline;
    let stop_flag = ctx.stop_flag.clone();
    let student_net = if opts.use_ctx_net_as_student { Some(ctx.net) } else { None };
    let mut ab = StudentAb::new(student_net, tt, opts.node_cap.max(1), deadline, stop_flag, root_order.clone());
    let total_budget = deadline.map(|d| d.duration_since(t0));
    let tt_root_mv = ab.tt.get(&board.hash()).and_then(|e| e.mv);

    let mut best_mv = fallback;
    let mut best_score: i32 = -CHEAP_MATE - 1;
    let mut completed_depth: i32 = 0;
    let mut root_scores: Vec<(Move, i32)> = Vec::new();

    'id: for depth in 1..=64i32 {
        if ab.stop || ctx.deadline_exceeded() {
            break;
        }
        // Time/node guard: don't start an iteration we cannot finish
        // (the previous completed depth's move stays valid regardless).
        if completed_depth >= 2 {
            if ab.nodes > ab.cap * 2 / 3 {
                break;
            }
            if let Some(total) = total_budget {
                if t0.elapsed() > total / 2 {
                    break;
                }
            }
        }
        // Root move order: previous best, TT move, then PAWN prior order.
        let mut ordered: Vec<Move> = Vec::with_capacity(allowed.len());
        let push_mv = |ordered: &mut Vec<Move>, m: Move| {
            if allowed.contains(&m) && !ordered.contains(&m) {
                ordered.push(m);
            }
        };
        if completed_depth > 0 { push_mv(&mut ordered, best_mv); }
        if let Some(m) = tt_root_mv { push_mv(&mut ordered, m); }
        for &m in &root_order { push_mv(&mut ordered, m); }
        for &m in &allowed { push_mv(&mut ordered, m); }

        let mut alpha = -CHEAP_MATE;
        let mut beta = CHEAP_MATE;
        let mut delta: i32 = 50;
        if depth >= 4 && completed_depth > 0 {
            alpha = best_score - 50;
            beta = best_score + 50;
        }
        let mut widenings = 0u32;
        let iter_score: i32;
        let mut iter_scores: Vec<(Move, i32)> = Vec::with_capacity(ordered.len());
        loop {
            iter_scores.clear();
            let mut cur_alpha = alpha;
            let mut cur_best = -CHEAP_MATE - 1;
            let mut cur_mv: Option<Move> = None;
            for (i, &m) in ordered.iter().enumerate() {
                let child = play(board, m);
                let s = if i == 0 {
                    -ab.ab(&child, depth - 1, -beta, -cur_alpha, 1, true)
                } else {
                    let sc = -ab.ab(&child, depth - 1, -cur_alpha - 1, -cur_alpha, 1, false);
                    if !ab.stop && sc > cur_alpha && sc < beta {
                        -ab.ab(&child, depth - 1, -beta, -cur_alpha, 1, true)
                    } else { sc }
                };
                if ab.stop { break; }
                iter_scores.push((m, s));
                if s > cur_best { cur_best = s; cur_mv = Some(m); }
                if s > cur_alpha { cur_alpha = s; }
                // Root fail-high cutoff is handled by the aspiration
                // widening below; search all moves for stable root scores
                // unless the window already failed high.
                if cur_alpha >= beta { break; }
            }
            if ab.stop {
                break 'id;
            }
            if cur_mv.is_none() {
                break 'id;
            }
            if cur_best <= alpha {
                // Fail low: widen downward and re-search.
                beta = (alpha + beta) / 2;
                alpha -= delta;
                delta *= 2;
                widenings += 1;
                if widenings > 10 || alpha < -CHEAP_MATE + 1000 {
                    alpha = -CHEAP_MATE;
                    beta = CHEAP_MATE;
                }
                continue;
            }
            if cur_best >= beta {
                // Fail high: widen upward and re-search.
                beta += delta;
                delta *= 2;
                widenings += 1;
                if widenings > 10 || beta > CHEAP_MATE - 1000 {
                    alpha = -CHEAP_MATE;
                    beta = CHEAP_MATE;
                }
                continue;
            }
            iter_score = cur_best;
            // Accept: first strict maximum tracked during the loop (NOT
            // max_by_key over scores — that returns the *last* tied move,
            // which let arbitrary quiet ties win the root).
            best_mv = cur_mv.unwrap_or(fallback);
            root_scores = iter_scores;
            break;
        }
        best_score = iter_score;
        completed_depth = depth;
        if ctx.uci_info {
            let pv = cheap_tt_pv(&ab.tt, board, best_mv, 32);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut line = format!("info depth {depth} seldepth {} score cp {} nodes {} nps {} time {}",
                ab.seldepth.max(depth as usize), best_score.clamp(-CHEAP_MATE, CHEAP_MATE),
                ab.nodes, (ab.nodes as f64 * 1000.0 / ms.max(1.0)) as u64, ms as u64);
            if !pv.is_empty() {
                line.push_str(&format!(" pv {}", pv.iter().map(|m| m.to_string()).collect::<Vec<_>>().join(" ")));
            }
            line.push_str(&format!(" lily_dnodes {} lily_nn {}", ab.nodes, ctx.nn_evals - s_evals));
            use std::io::Write;
            let mut so = std::io::stdout().lock();
            let _ = so.write_all(line.as_bytes());
            let _ = so.write_all(b"\n");
            let _ = so.flush();
        }
        if best_score.abs() > CHEAP_MATE - 1000 {
            break; // forced mate found
        }
    }

    stats.d_depth = completed_depth;
    stats.d_nodes = ab.nodes;
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    ctx.d_tt = ab.tt;

    // Winning-repetition guard (same policy as Mode C): never spend a won
    // game on a repetition while a non-repeating alternative exists.
    let mut final_mv = best_mv;
    if let Some(h) = history {
        if wp_root > opts.rep_wp && h.repetition_count(&play(board, best_mv)) >= 1 {
            if let Some(&(m, _)) = root_scores.iter()
                .filter(|(m, _)| h.repetition_count(&play(board, *m)) == 0)
                .max_by_key(|x| x.1) {
                final_mv = m;
                stats.repetition_guard = true;
            }
        }
    }
    (Some(final_mv), stats)
}

/// Root candidate rows for `pick_best_c` (respecting `searchmoves`),
/// with Q read through `edge_q_c` (recursive-aware when enabled).
fn root_candidates_c(tree: &CTree, root: usize, opts: &SearchCOptions) -> Vec<(Move, u32, f32, f32, Option<SolverC>)> {
    let all: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
        .map(|e| {
            let q = if e.visits > 0 { edge_q_c(tree, e, 0.0, opts) } else { 0.0 };
            (e.mv, e.visits, q, e.prior, e.child.map(|ci| tree.nodes[ci].solver))
        }).collect();
    match &opts.root_allow {
        Some(a) if !a.is_empty() => {
            let f: Vec<_> = all.iter().copied().filter(|c| a.contains(&c.0)).collect();
            if f.is_empty() { all } else { f }
        }
        _ => all,
    }
}

/// Force-expand the cheap-AB refutation PV `pv` into the tree and back
/// its leaf evaluation up along the injected path (PV-injection
/// verifier, §15). Costs ~one NN eval per newly-expanded node on the
/// line; already-expanded nodes are re-valued at their current estimate.
/// When recursive backup is on, `q_backed` recomputation propagates the
/// refutation to every transposition parent of the line immediately.
#[allow(clippy::too_many_arguments)]
fn inject_pv_c(
    ctx: &mut EvalCtx, tree: &mut CTree, root: usize,
    history: Option<&HistoryBoard>, opts: &SearchCOptions, stats: &mut FastStats, pv: &[Move],
) {
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(pv.len());
    let mut cur = root;
    let mut leaf_wp = tree.nodes[cur].est_wp01();
    let mut leaf_node: Option<usize> = None;
    let mut finished = false;
    for &mv in pv {
        if !tree.nodes[cur].expanded {
            match expand_node_c(ctx, tree, cur, history, opts, stats) {
                ExpandC::Value(w) => { leaf_wp = w; leaf_node = Some(cur); finished = true; break; }
                ExpandC::Forced => {}
            }
        }
        if tree.nodes[cur].edges.is_empty() {
            leaf_wp = tree.nodes[cur].est_wp01();
            leaf_node = Some(cur);
            finished = true;
            break;
        }
        let Some(ei) = tree.nodes[cur].edges.iter().position(|e| e.mv == mv) else {
            leaf_wp = tree.nodes[cur].est_wp01();
            leaf_node = Some(cur);
            finished = true;
            break;
        };
        path.push((cur, ei));
        let ci = match tree.nodes[cur].edges[ei].child {
            Some(ci) => ci,
            None => create_child_c(tree, cur, ei),
        };
        if ci == root || path.iter().any(|&(ni, _)| ni == ci) {
            leaf_wp = tree.nodes[ci].est_wp01();
            leaf_node = None;
            finished = true;
            break;
        }
        cur = ci;
    }
    if !finished {
        if !tree.nodes[cur].expanded {
            match expand_node_c(ctx, tree, cur, history, opts, stats) {
                ExpandC::Value(w) => { leaf_wp = w; leaf_node = Some(cur); }
                ExpandC::Forced => { leaf_wp = tree.nodes[cur].est_wp01(); leaf_node = Some(cur); }
            }
        } else {
            leaf_wp = tree.nodes[cur].est_wp01();
            leaf_node = Some(cur);
        }
    }
    if let Some(ln) = leaf_node {
        tree.nodes[ln].visits += 1;
        tree.nodes[ln].value_sum += leaf_wp as f64;
    }
    let mut v = leaf_wp;
    for &(ni, ei) in path.iter().rev() {
        v = 1.0 - v;
        tree.nodes[ni].edges[ei].visits += 1;
        tree.nodes[ni].edges[ei].w += v as f64;
        tree.nodes[ni].edges[ei].w2 += (v as f64) * (v as f64);
        tree.nodes[ni].visits += 1;
        tree.nodes[ni].value_sum += v as f64;
    }
    if opts.use_solver {
        if let Some(ln) = leaf_node {
            recompute_solver_c(tree, ln, opts);
        }
        for &(ni, _) in path.iter().rev() {
            recompute_solver_c(tree, ni, opts);
        }
    }
    if opts.recursive_backup {
        if let Some(ln) = leaf_node {
            recompute_q_backed_c(tree, ln, opts);
        }
        for &(ni, _) in path.iter().rev() {
            recompute_q_backed_c(tree, ni, opts);
        }
    }
}


/// Backup one simulation along `path` (alternating perspectives), then
/// solver + recursive recomputation leaf-up. Extracted from `search_c`'s
/// loop body so the single-thread loop and the threaded workers share one
/// implementation.
fn backup_path_c(tree: &mut CTree, path: &[(usize, usize)], leaf_node: Option<usize>, leaf_wp: f32, opts: &SearchCOptions) {
    if let Some(ln) = leaf_node {
        tree.nodes[ln].visits += 1;
        tree.nodes[ln].value_sum += leaf_wp as f64;
    }
    let mut v = leaf_wp;
    for &(ni, ei) in path.iter().rev() {
        v = 1.0 - v;
        tree.nodes[ni].edges[ei].visits += 1;
        tree.nodes[ni].edges[ei].w += v as f64;
        tree.nodes[ni].edges[ei].w2 += (v as f64) * (v as f64);
        tree.nodes[ni].visits += 1;
        tree.nodes[ni].value_sum += v as f64;
    }
    if opts.use_solver {
        if let Some(ln) = leaf_node {
            recompute_solver_c(tree, ln, opts);
        }
        for &(ni, _) in path.iter().rev() {
            recompute_solver_c(tree, ni, opts);
        }
    }
    if opts.recursive_backup {
        if let Some(ln) = leaf_node {
            recompute_q_backed_c(tree, ln, opts);
        }
        for &(ni, _) in path.iter().rev() {
            recompute_q_backed_c(tree, ni, opts);
        }
    }
    if opts.sibling_refute_floor > 0.0 {
        record_parent_refutes(tree, path);
    }
}

// ---------- threaded Mode C: T workers x B=1 leaves, one coarse tree lock ----------

struct ThreadCtl {
    sims_started: std::sync::atomic::AtomicUsize,
    productive: std::sync::atomic::AtomicUsize,
    nn_done: std::sync::atomic::AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
}

impl ThreadCtl {
    fn new() -> Self {
        Self {
            sims_started: std::sync::atomic::AtomicUsize::new(0),
            productive: std::sync::atomic::AtomicUsize::new(0),
            nn_done: std::sync::atomic::AtomicUsize::new(0),
            stop: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

enum ThreadSel {
    /// Leaf resolved exactly under the lock (terminal/solver/fifty/rep/
    /// cycle): back up immediately, no NN, no lock release needed.
    Exact { path: Vec<(usize, usize)>, leaf: Option<usize>, wp: f32 },
    /// Unexpanded leaf needing an NN eval. Path edges are already marked
    /// in-flight; the worker evaluates `board`/`legal` outside the lock.
    NeedsEval { path: Vec<(usize, usize)>, leaf: usize, parent: Option<usize>, board: Board, legal: Vec<Move> },
    /// Leaf already has a sim in flight from another worker: retry the
    /// descent (after a short yield) instead of duplicating the eval.
    BusyRetry,
}

/// Threaded selection descent, mirroring `search_c`'s loop body under the
/// tree lock. Differences: forced single-move expansions happen in-place;
/// an NN leaf is returned as a snapshot (path edges marked in-flight)
/// instead of evaluating here; a busy in-flight leaf yields `BusyRetry`.
#[allow(clippy::too_many_arguments)]
fn threaded_select_c(
    tree: &mut CTree, history: Option<&HistoryBoard>, opts: &SearchCOptions,
    stats: &mut FastStats, root: usize, root_hm: u32, budget: usize, allow_busy: bool,
) -> ThreadSel {
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut cur = root;
    let mut cur_hm = root_hm;
    loop {
        if path.len() > 512 {
            return ThreadSel::Exact { path, leaf: None, wp: 0.5 };
        }
        let node = &tree.nodes[cur];
        if let Some(w) = node.terminal_wp01 {
            return ThreadSel::Exact { path, leaf: Some(cur), wp: w };
        }
        if cur_hm >= 100 {
            return ThreadSel::Exact { path, leaf: Some(cur), wp: 0.5 };
        }
        if opts.use_solver {
            if let Some(w) = node.solver.wp01() {
                return ThreadSel::Exact { path, leaf: Some(cur), wp: w };
            }
        }
        if let Some(h) = history {
            if h.repetition_count(&tree.nodes[cur].board) >= 2 {
                if opts.use_solver {
                    tree.nodes[cur].solver = SolverC::Draw;
                }
                return ThreadSel::Exact { path, leaf: Some(cur), wp: 0.5 };
            }
        }
        if !tree.nodes[cur].expanded {
            if tree.nodes[cur].legal.len() == 1 {
                let mv = tree.nodes[cur].legal[0];
                let ch = crate::board::effective_ep_hash(&play(&tree.nodes[cur].board, mv));
                tree.nodes[cur].edges = vec![EdgeC { in_flight: 0, mv, prior: 1.0, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: None, rank: 0, child_hash: ch, tactical: false }];
                tree.nodes[cur].expanded = true;
                stats.expansions += 1;
                stats.forced_nodes += 1;
            } else {
                if !allow_busy {
                    if let Some(&(p, pe)) = path.last() {
                        if tree.nodes[p].edges[pe].in_flight > 0 {
                            return ThreadSel::BusyRetry;
                        }
                    }
                }
                for &(ni, ei) in &path {
                    tree.nodes[ni].edges[ei].in_flight += 1;
                }
                let parent = path.last().map(|&(ni, _)| ni);
                return ThreadSel::NeedsEval {
                    path,
                    leaf: cur,
                    parent,
                    board: tree.nodes[cur].board.clone(),
                    legal: tree.nodes[cur].legal.clone(),
                };
            }
        }
        if tree.nodes[cur].edges.is_empty() {
            return ThreadSel::Exact { path, leaf: Some(cur), wp: tree.nodes[cur].est_wp01() };
        }
        let mut tabu: Vec<usize> = Vec::new();
        let parent_visits = path.last().map(|&(ni, _)| tree.nodes[ni].visits).unwrap_or(0);
        let depth = path.len();
        let ei = loop {
            let cand = if cur == root {
                let target = ((budget / opts.root_floor_div.max(1)).clamp(8, 4000)) as u32;
                forced_root_floor_edge(tree, root, opts, target)
                    .unwrap_or_else(|| select_edge_c(tree, cur, opts, &tabu, parent_visits, depth))
            } else {
                select_edge_c(tree, cur, opts, &tabu, parent_visits, depth)
            };
            let ch = tree.nodes[cur].edges[cand].child_hash;
            let cyc = tree.nodes[root].hash == ch
                || path.iter().any(|&(ni, _)| tree.nodes[ni].hash == ch)
                || tree.nodes[cur].hash == ch;
            if !cyc || tabu.len() >= 8 {
                break cand;
            }
            tabu.push(cand);
        };
        let child_hash = tree.nodes[cur].edges[ei].child_hash;
        let on_path = tree.nodes[root].hash == child_hash
            || path.iter().any(|&(ni, _)| tree.nodes[ni].hash == child_hash)
            || tree.nodes[cur].hash == child_hash;
        path.push((cur, ei));
        if on_path {
            let rep = if tree.nodes[root].hash == child_hash {
                root
            } else if let Some(&(ni, _)) = path.iter().find(|&&(ni, _)| tree.nodes[ni].hash == child_hash) {
                ni
            } else {
                cur
            };
            return ThreadSel::Exact { path, leaf: None, wp: tree.nodes[rep].est_wp01() };
        }
        let ci = match tree.nodes[cur].edges[ei].child {
            Some(ci) => ci,
            None => create_child_c(tree, cur, ei),
        };
        if path.iter().any(|&(ni, _)| ni == ci) {
            return ThreadSel::Exact { path, leaf: None, wp: tree.nodes[ci].est_wp01() };
        }
        {
            let mv = tree.nodes[cur].edges[ei].mv;
            let pb = &tree.nodes[cur].board;
            let resets = is_capture(pb, mv) || pb.piece_on(mv.from) == Some(Piece::Pawn);
            cur_hm = if resets { 0 } else { cur_hm + 1 };
        }
        cur = ci;
    }
}

/// Periodic live `info` line for threaded search (main worker only,
/// matching the classic loop's pacing) so UCI consumers (web UI) still
/// stream depth/score/PV while workers think.
fn threaded_emit_info(tree: &CTree, opts: &SearchCOptions, root: usize, nn: usize, hits: usize, sims: usize, elapsed_ms: f64) {
    let cands: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
        .map(|e| (e.mv, e.visits, if e.visits > 0 { edge_q_c(tree, e, 0.0, opts) } else { 0.0 },
              e.prior, e.child.map(|ci| tree.nodes[ci].solver)))
        .collect();
    let cur_mv = pick_best_c(&cands, opts.use_solver, opts.root_mode).map(|i| cands[i].0);
    let line = tree.info_string(cur_mv, nn, elapsed_ms, hits, sims);
    use std::io::Write;
    let mut so = std::io::stdout().lock();
    let _ = so.write_all(line.as_bytes());
    let _ = so.write_all(b"\n");
    let _ = so.flush();
}

fn threaded_maybe_emit_and_prune(
    guard: &CTree,
    ctx: &EvalCtx,
    opts: &SearchCOptions,
    ctl: &ThreadCtl,
    root: usize,
    s_hits: usize,
    t_search0: std::time::Instant,
    last_info: &mut std::time::Instant,
    local_sims: u32,
    emit_info: bool,
    is_main: bool,
    smooth_cfg: Option<SmoothPruneCfg>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    if emit_info && local_sims % 128 == 0 && last_info.elapsed() >= std::time::Duration::from_millis(400) {
        *last_info = std::time::Instant::now();
        threaded_emit_info(
            guard, opts, root, ctl.nn_done.load(Relaxed),
            ctx.cache_hits - s_hits, ctl.sims_started.load(Relaxed),
            t_search0.elapsed().as_secs_f64() * 1000.0,
        );
    }
    if is_main && local_sims % 16 == 0 {
        if let Some(scfg) = smooth_cfg {
            let fresh_sims = guard.nodes[root].visits.saturating_sub(scfg.reused_v);
            let rem_ms = ctx.deadline.map_or(0.0, |d| {
                d.saturating_duration_since(std::time::Instant::now()).as_secs_f64() * 1000.0
            });
            if should_smart_prune_root_mode1(
                guard, root, opts, fresh_sims, scfg.min_fresh_sims, rem_ms, scfg.sims_per_ms,
            ) {
                ctl.stop.store(true, Relaxed);
            }
        }
    }
}

/// One threaded-search worker: alternate locked selection/backup with
/// unlocked B=1 NN evaluation on its own `EvalCtx` (own NN cache; the main
/// worker runs on the caller's ctx). Returns this worker's stats delta.
#[allow(clippy::too_many_arguments)]
fn threaded_worker_loop(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, opts: &SearchCOptions,
    cell: &std::sync::Mutex<CTree>, ctl: &ThreadCtl,
    root: usize, root_hm: u32, budget: usize, max_productive: usize, hard_sims: usize,
    emit_info: bool, is_main: bool, smooth_cfg: Option<SmoothPruneCfg>,
) -> FastStats {
    use std::sync::atomic::Ordering::Relaxed;
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::default();
    let mut busy_retries = 0u32;
    let t_search0 = std::time::Instant::now();
    let mut last_info = t_search0;
    let mut local_sims = 0u32;
    'outer: loop {
        if ctl.stop.load(Relaxed) || ctx.deadline_exceeded() {
            break;
        }
        if ctl.nn_done.load(Relaxed) >= budget {
            break;
        }
        if ctl.productive.load(Relaxed) >= max_productive || ctl.sims_started.load(Relaxed) >= hard_sims {
            ctl.stop.store(true, Relaxed);
            break;
        }
        let mut sim_done = false;
        {
            let mut guard = cell.lock().unwrap();
            if opts.use_solver && guard.nodes[root].solver != SolverC::Unknown {
                ctl.stop.store(true, Relaxed);
                break 'outer;
            }
            let nodes_before = guard.nodes.len();
            let allow_busy = busy_retries > 50;
            match threaded_select_c(&mut guard, history, opts, &mut stats, root, root_hm, budget, allow_busy) {
                ThreadSel::BusyRetry => {
                    busy_retries += 1;
                }
                ThreadSel::Exact { path, leaf, wp } => {
                    busy_retries = 0;
                    backup_path_c(&mut guard, &path, leaf, wp, opts);
                    local_sims += 1;
                    threaded_maybe_emit_and_prune(
                        &guard, ctx, opts, ctl, root, s_hits, t_search0, &mut last_info,
                        local_sims, emit_info, is_main, smooth_cfg,
                    );
                    ctl.sims_started.fetch_add(1, Relaxed);
                    if guard.nodes.len() > nodes_before {
                        ctl.productive.fetch_add(1, Relaxed);
                    }
                    sim_done = true;
                }
                ThreadSel::NeedsEval { path, leaf, parent, board, legal } => {
                    busy_retries = 0;
                    ctl.sims_started.fetch_add(1, Relaxed);
                    let grew_selection = guard.nodes.len() > nodes_before;
                    drop(guard);
                    // ---- outside the lock: mate-in-1/2 oracle, else B=1 NN ----
                    let nn_before = ctx.nn_evals;
                    let mut mate_plies: Option<u8> = None;
                    if (opts.use_mate1 || opts.use_mate2) && !ctx.deadline_exceeded() {
                        let (mp, used) = mate_oracle_c(&board, history, opts);
                        stats.mate_oracle_nodes += used;
                        mate_plies = mp;
                    }
                    let leaf_wp = if let Some(plies) = mate_plies {
                        let mut g = cell.lock().unwrap();
                        if !g.nodes[leaf].expanded {
                            g.nodes[leaf].mate1 = plies == 1;
                            g.nodes[leaf].mate_plies = plies;
                            if opts.use_solver {
                                g.nodes[leaf].solver = SolverC::Win(plies);
                            }
                            g.nodes[leaf].q_backed = 1.0;
                            g.nodes[leaf].q_backed_valid = true;
                            stats.expansions += 1;
                        }
                        for &(ni, ei) in &path {
                            let e = &mut g.nodes[ni].edges[ei];
                            e.in_flight = e.in_flight.saturating_sub(1);
                        }
                        backup_path_c(&mut g, &path, Some(leaf), 1.0, opts);
                        1.0
                    } else {
                        let ev = ctx.eval_one(&board, &legal);
                        ctl.nn_done.fetch_add(ctx.nn_evals - nn_before, Relaxed);
                        let mut g = cell.lock().unwrap();
                        if !g.nodes[leaf].expanded {
                            apply_nn_expansion_c(&mut g, leaf, &ev, opts);
                            stats.expansions += 1;
                            if let Some(p) = parent {
                                apply_sibling_refutes(&mut g, leaf, p, opts.sibling_refute_floor);
                            }
                        }
                        for &(ni, ei) in &path {
                            let e = &mut g.nodes[ni].edges[ei];
                            e.in_flight = e.in_flight.saturating_sub(1);
                        }
                        backup_path_c(&mut g, &path, Some(leaf), ev.wp, opts);
                        local_sims += 1;
                        threaded_maybe_emit_and_prune(
                            &g, ctx, opts, ctl, root, s_hits, t_search0, &mut last_info,
                            local_sims, emit_info, is_main, smooth_cfg,
                        );
                        ev.wp
                    };
                    let _ = leaf_wp;
                    if ctx.nn_evals > nn_before || grew_selection {
                        ctl.productive.fetch_add(1, Relaxed);
                    }
                    sim_done = true;
                }
            }
        }
        if !sim_done {
            std::thread::yield_now();
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    stats
}

/// Run `opts.threads` workers (main thread + T-1 spawned) over the shared
/// tree cell until the NN budget / productive caps / deadline stop them.
/// Returns (sims started, productive sims, spawned-worker NN evals,
/// spawned-worker cache hits, total mate-oracle nodes, total expansions,
/// total forced nodes). The main worker's own evals/hits already land in
/// `main_ctx` counters; spawned workers' are returned for the caller to
/// add so UCI ms/eval learning stays honest.
#[allow(clippy::too_many_arguments)]
fn run_search_c_threaded(
    main_ctx: &mut EvalCtx, history: Option<&HistoryBoard>, opts: &SearchCOptions,
    cell: &std::sync::Mutex<CTree>, root: usize, root_hm: u32,
    budget: usize, max_productive: usize, hard_sims: usize,
    smooth_cfg: Option<SmoothPruneCfg>,
) -> (usize, usize, usize, usize, u64, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let ctl = ThreadCtl::new();
    let net = main_ctx.net;
    let deadline = main_ctx.deadline;
    let stop_flag = main_ctx.stop_flag.clone();
    let main_emit_info = main_ctx.uci_info;
    let threads = opts.threads.max(1);
    let (spawned_nn, spawned_hits, mate_nodes, expansions, forced) = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 1..threads {
            let ctl_ref = &ctl;
            let sf = stop_flag.clone();
            handles.push(scope.spawn(move || {
                let mut wctx = EvalCtx::new(net, DEFAULT_CACHE_CAP);
                wctx.deadline = deadline;
                wctx.stop_flag = sf;
                threaded_worker_loop(&mut wctx, history, opts, cell, ctl_ref, root, root_hm, budget, max_productive, hard_sims, false, false, None)
            }));
        }
        let main_stats = threaded_worker_loop(main_ctx, history, opts, cell, &ctl, root, root_hm, budget, max_productive, hard_sims, main_emit_info, true, smooth_cfg);
        let (mut spawned_nn, mut spawned_hits) = (0usize, 0usize);
        let (mut mate_nodes, mut expansions, mut forced) =
            (main_stats.mate_oracle_nodes, main_stats.expansions, main_stats.forced_nodes);
        for h in handles {
            let st = h.join().unwrap();
            spawned_nn += st.nn_evals;
            spawned_hits += st.cache_hits;
            mate_nodes += st.mate_oracle_nodes;
            expansions += st.expansions;
            forced += st.forced_nodes;
        }
        (spawned_nn, spawned_hits, mate_nodes, expansions, forced)
    });
    (
        ctl.sims_started.load(Relaxed),
        ctl.productive.load(Relaxed),
        spawned_nn,
        spawned_hits,
        mate_nodes,
        expansions,
        forced,
    )
}

pub fn search_c(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchCOptions,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);

    if !ctx.deadline_exceeded() {
        let (mate_mv, nodes_used) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
        stats.mate_oracle_nodes += nodes_used;
        if let Some(m) = mate_mv {
            if root_allowed(&opts.root_allow, m) {
                stats.mate_move = true;
                return (Some(m), stats);
            }
        }
    }
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(legal[0]), stats);
    }

    // Take the persistent tree out so node borrows and ctx NN evals can
    // be held simultaneously; it is put back on every exit path below.
    let mut tree_owned = if opts.use_reuse { ctx.c_tree.take() } else { None };
    let root = match &mut tree_owned {
        Some(t) => {
            let bh = crate::board::effective_ep_hash(board);
            match t.table.get(&bh).copied().filter(|&i| t.nodes[i].board.same_position(board)) {
                Some(i) => {
                    let root = if t.nodes.len() > CTREE_COMPACT_TRIGGER {
                        compact_ctree(t, i, CTREE_COMPACT_KEEP)
                    } else {
                        i
                    };
                    if opts.subtree_decay {
                        decay_subtree_visits(t, root, opts.reuse_decay);
                    } else {
                        decay_root_visits(t, root, opts.reuse_decay);
                    }
                    t.root = root;
                    root
                }
                None => { *t = CTree::new(board.clone()); 0 }
            }
        }
        None => {
            tree_owned = Some(CTree::new(board.clone()));
            0
        }
    };
    let tree = tree_owned.as_mut().unwrap();
    tree.root = root;
    if !opts.recursive_backup {
        // A previous move may have run with recursive backup on (same
        // ctx): its q_backed values must not leak into the classic
        // visit-mean estimates of this search.
        for n in &mut tree.nodes {
            n.q_backed_valid = false;
        }
    }

    // Bug 7: repetition-derived solver proofs are only valid for the
    // game history they were derived under. A continuing game appends
    // counts (proofs stay valid); a new position setup does not —
    // invalidate history-dependent proofs and re-snapshot.
    if let Some(h) = history {
        let cur = h.repetition_counts();
        let stale = ctx.hist_snapshot.as_ref()
            .map_or(false, |prev| !history_is_append_only(prev, cur));
        if stale {
            invalidate_history_proofs(tree);
            ctx.last_root_q = None;
            ctx.tm.prev_root_visits = None;
        }
        ctx.hist_snapshot = Some(cur.clone());
    }

    let search_t0 = std::time::Instant::now();
    let reused_v = tree.nodes[root].visits;
    let saved_deadline = ctx.deadline;
    let mut smooth_eff_ms: u64 = 0;
    let mut panic_budget_cap: Option<usize> = None;
    let smooth_cfg = if opts.smooth_tm {
        if let Some(clk) = ctx.clock_go {
            smooth_tm_update_reuse(&mut ctx.tm, reused_v, opts.reuse_decay);
            let (tm_budget_ms, min_fresh_sims) =
                compute_smooth_tm_budget(&ctx.tm, clk, reused_v, opts.reuse_decay);
            let eff_ms = if clk.remaining_ms < 50 {
                panic_budget_cap = Some(4);
                1
            } else {
                ((tm_budget_ms as f64 * 0.92) as u64).max(2)
            };
            smooth_eff_ms = eff_ms;
            let tm_deadline = search_t0 + std::time::Duration::from_millis(eff_ms);
            ctx.deadline = Some(saved_deadline.map_or(tm_deadline, |d| d.min(tm_deadline)));
            Some(SmoothPruneCfg {
                reused_v,
                min_fresh_sims,
                sims_per_ms: ctx.tm.sims_per_ms,
            })
        } else {
            None
        }
    } else {
        None
    };

    let budget = panic_budget_cap.map_or(opts.budget_nn.max(1), |c| opts.budget_nn.max(1).min(c));
    // Productive-sim cap: only sims that spend NN evals or grow the tree
    // count toward max_sims; zero-eval sims (re-traversing expanded/proven
    // subtrees) are bounded by a separate hard cap. Previously zero-eval
    // sims burned the 8*budget cap and inflated visit counts ~8x.
    let max_sims = budget.saturating_mul(8).saturating_add(1024);
    let hard_sims = max_sims.saturating_mul(8);
    let mut sims = 0usize;
    let mut productive_sims = 0usize;
    // Fresh root-visit snapshot for LCB (mode 5): taken lazily once the
    // root is expanded, before any sim traverses a root edge.
    let mut root_snap: Option<Vec<(Move, u32, f64, f64)>> = None;
    let mut gumbel: Option<GumbelRoot> = None;
    // PV-injection verifier (§15): probe once at ~80% of the NN budget.
    let mut pv_inject_checked = !opts.pv_inject;
    let pv_inject_at = (budget * 4 / 5).max(1);
    // Live UCI info pacing (only when ctx.uci_info): first line after ~0.4s,
    // then at most ~2.5/s, so stdout stays readable for GUIs.
    let mut last_info = search_t0;
    // Per-arrival halfmove clock (Bug 6a): node identity ignores clocks,
    // so fifty-move status is tracked along the selection path, starting
    // from the exact root board clock. Root already at hm>=100: no sims
    // (choice falls back to existing edges / legal[0], game is drawn).
    let root_hm = board.halfmove_clock() as u32;

    // Threaded Mode C (opts.threads > 1): workers share the tree behind
    // one coarse lock and evaluate B=1 leaves outside it. Root-mode 5
    // (LCB snapshot), PV-injection, Gumbel root, and smart clock keep the
    // classic loop.
    // Skip thread-pool spawn overhead on <8ms time-scramble budgets.
    let allow_threaded_tm = smooth_cfg.is_none() || smooth_eff_ms >= 8;
    let threaded_ran = opts.threads > 1 && allow_threaded_tm && opts.root_mode != 5 && !opts.pv_inject && opts.gumbel_k == 0 && !opts.smart_clock;
    if threaded_ran {
        let cell = std::sync::Mutex::new(tree_owned.take().unwrap());
        let (ts, tp, spawned_nn, spawned_hits, mate_nodes, expansions, forced) =
            run_search_c_threaded(ctx, history, opts, &cell, root, root_hm, budget, max_sims, hard_sims, smooth_cfg);
        tree_owned = Some(cell.into_inner().unwrap_or_else(|e| e.into_inner()));
        sims = ts;
        productive_sims = tp;
        ctx.nn_evals += spawned_nn;
        ctx.cache_hits += spawned_hits;
        stats.mate_oracle_nodes += mate_nodes;
        stats.expansions += expansions;
        stats.forced_nodes += forced;
    }
    let tree = tree_owned.as_mut().unwrap();

    let mut smart_clk = if opts.smart_clock {
        ctx.soft_deadline.map(|sd| SmartClockTracker::new(search_t0, ctx.clock_budget_ms.unwrap_or(100), sd, ctx.last_root_q))
    } else {
        None
    };

    while !threaded_ran
        && productive_sims < max_sims
        && sims < hard_sims
        && root_hm < 100
        && ctx.nn_evals - s_evals < budget
        && !(opts.use_solver && tree.nodes[root].solver != SolverC::Unknown)
        && !ctx.deadline_exceeded()
    {
        sims += 1;
        let nn_before_sim = ctx.nn_evals;
        let nodes_before_sim = tree.nodes.len();
        if root_snap.is_none() && tree.nodes[root].expanded {
            root_snap = Some(tree.nodes[root].edges.iter()
                .map(|e| (e.mv, e.visits, e.w, e.w2)).collect());
        }
        if opts.gumbel_k > 0 && tree.nodes[root].expanded {
            if gumbel.is_none() {
                gumbel = GumbelRoot::init(tree, root, opts);
            }
            if let Some(g) = gumbel.as_mut() {
                g.maybe_advance_round(tree, root, ctx.nn_evals - s_evals, budget, opts);
            }
        }
        // ---- PV-injection verifier (once, at ~80% of budget) ----
        // Cheap AB only *alarms*: if it strongly disagrees with the
        // interim leader, force-expand its refutation PV into the tree
        // and let NN evals + the remaining ~20% of search adjudicate.
        // No hard override — a false alarm costs a few NN evals and the
        // search keeps its move (cf. hard cheap veto, §7 H7).
        if !pv_inject_checked && ctx.nn_evals - s_evals >= pv_inject_at {
            pv_inject_checked = true;
            if tree.nodes[root].expanded {
                let cands = root_candidates_c(tree, root, opts);
                if let Some(ci) = pick_best_c(&cands, opts.use_solver, opts.root_mode) {
                    let interim = cands[ci].0;
                    if let Some((cb, cbs, ccs, cdepth, pv)) = cheap_ab_root_pv(
                        board, interim, opts.pv_inject_ab_nodes, opts.pv_inject_pst_pct) {
                        if cb != interim && cdepth >= 5 && cbs - ccs > opts.pv_inject_cp
                            && root_allowed(&opts.root_allow, cb) {
                            eprintln!("pvinject alarm interim={interim} cheap_best={cb} scores interim={ccs}cp best={cbs}cp depth={cdepth} pv_len={} pv={:?}",
                                pv.len(),
                                pv.iter().map(|m| m.to_string()).collect::<Vec<_>>());
                            let nn0 = ctx.nn_evals;
                            inject_pv_c(ctx, tree, root, history, opts, &mut stats, &pv);
                            stats.pv_injected = true;
                            stats.pv_inject_nn += ctx.nn_evals - nn0;
                        }
                    }
                }
            }
        }
        // ---- selection + expansion (one simulation, B=1) ----
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(32);
        let mut cur = root;
        let mut cur_hm = root_hm;
        let leaf_node: Option<usize>;
        let leaf_wp: f32;
        loop {
            if path.len() > 512 {
                leaf_wp = 0.5; // depth safety net; drawn backup
                leaf_node = None;
                break;
            }
            let node = &tree.nodes[cur];
            // Intrinsic terminal first: a mate delivered on the 100th
            // halfmove stands (legal-empty), so it trumps fifty below.
            if let Some(w) = node.terminal_wp01 {
                leaf_wp = w;
                leaf_node = Some(cur);
                break;
            }
            // Per-arrival fifty-move (Bug 6a): sim-local draw leaf, no
            // persistent proof (another arrival may be below hm=100).
            // Checked BEFORE solver state: a reused proven-Win/mate1
            // node arriving at hm>=100 is drawn on arrival — the game
            // ends before the proved mate can be played.
            if cur_hm >= 100 {
                leaf_wp = 0.5;
                leaf_node = Some(cur);
                break;
            }
            if opts.use_solver {
                if let Some(w) = node.solver.wp01() {
                    leaf_wp = w;
                    leaf_node = Some(cur);
                    break;
                }
            }
            // Bug 7 recheck: an already-expanded node may have become a
            // repetition under the current (append-only) game history
            // since its expansion — expansion-time checks never rerun.
            if let Some(h) = history {
                if h.repetition_count(&tree.nodes[cur].board) >= 2 {
                    if opts.use_solver {
                        tree.nodes[cur].solver = SolverC::Draw;
                    }
                    leaf_wp = 0.5;
                    leaf_node = Some(cur);
                    break;
                }
            }
            if !node.expanded {
                let res = expand_node_c(ctx, tree, cur, history, opts, &mut stats);
                if let Some(&(parent_idx, _)) = path.last() {
                    apply_sibling_refutes(tree, cur, parent_idx, opts.sibling_refute_floor);
                }
                match res {
                    ExpandC::Value(w) => {
                        leaf_wp = w;
                        leaf_node = Some(cur);
                        break;
                    }
                    ExpandC::Forced => continue, // select its sole edge below
                }
            }
            if tree.nodes[cur].edges.is_empty() {
                // Solved at expansion without solver bookkeeping (ablation
                // mode) or an engine bug: fall back to the NN estimate.
                leaf_wp = tree.nodes[cur].est_wp01();
                leaf_node = Some(cur);
                break;
            }
            // Root visit floor: guarantee top-prior root moves their share
            // of sims before PUCT concentration takes over at the root.
            // (A ply-1 opponent-node floor was tested and reverted: forcing
            // breadth there makes the mean backup more optimistic — the
            // blunder's Q rose — the opposite of minimax.)
            // Tabu re-selection on cycles: if the chosen edge cycles back
            // onto the path, mask it for this sim and pick the next-best
            // edge so the sim reaches a fighting leaf instead of ending on
            // the loop (up to 8 retries, then fall through to cycle leaf).
            let mut tabu: Vec<usize> = Vec::new();
            // Sim-path arrival context for the opponent tactical floor:
            // parent node's visits + depth of `cur` (path = edges so far).
            let parent_visits = path.last().map(|&(ni, _)| tree.nodes[ni].visits).unwrap_or(0);
            let depth = path.len();
            let ei = loop {
                let cand = if cur == root {
                    if let Some(g) = gumbel.as_ref() {
                        g.pick_next_edge(tree, root, &tabu, opts)
                            .unwrap_or_else(|| select_edge_c(tree, cur, opts, &tabu, parent_visits, depth))
                    } else {
                        let target = ((budget / opts.root_floor_div.max(1)).clamp(8, 4000)) as u32;
                        forced_root_floor_edge(tree, root, opts, target)
                            .unwrap_or_else(|| select_edge_c(tree, cur, opts, &tabu, parent_visits, depth))
                    }
                } else {
                    select_edge_c(tree, cur, opts, &tabu, parent_visits, depth)
                };
                let ch = tree.nodes[cur].edges[cand].child_hash;
                let cyc = tree.nodes[root].hash == ch
                    || path.iter().any(|&(ni, _)| tree.nodes[ni].hash == ch)
                    || tree.nodes[cur].hash == ch;
                if !cyc || tabu.len() >= 8 {
                    break cand;
                }
                tabu.push(cand);
            };
            let child_hash = tree.nodes[cur].edges[ei].child_hash;
            let on_path = tree.nodes[root].hash == child_hash
                || path.iter().any(|&(ni, _)| tree.nodes[ni].hash == child_hash)
                || tree.nodes[cur].hash == child_hash;
            path.push((cur, ei));
            if on_path {
                // Cycle back onto the selection path: value this sim at the
                // repeated node's own estimate (stm-at-child perspective),
                // NOT a flat 0.5 draw — a flat draw lets losing lines that
                // can merely loop (bishop/king shuffles) manufacture value
                // and starve the real alternatives. No proof is stored.
                let rep = if tree.nodes[root].hash == child_hash {
                    root
                } else if let Some(&(ni, _)) = path.iter().find(|&&(ni, _)| tree.nodes[ni].hash == child_hash) {
                    ni
                } else {
                    cur
                };
                leaf_wp = tree.nodes[rep].est_wp01();
                leaf_node = None;
                break;
            }
            let ci = match tree.nodes[cur].edges[ei].child {
                Some(ci) => ci,
                None => create_child_c(tree, cur, ei),
            };
            if path.iter().any(|&(ni, _)| ni == ci) {
                // Same cycle rule as the hash check above: repeated node's
                // own estimate, not a flat draw.
                leaf_wp = tree.nodes[ci].est_wp01();
                leaf_node = None;
                break;
            }
            // Advance the per-arrival halfmove clock along this edge.
            // Capture/pawn detection uses the parent node's placement,
            // which identical-position linking guarantees matches the
            // arrival placement even when stored clocks differ.
            {
                let mv = tree.nodes[cur].edges[ei].mv;
                let pb = &tree.nodes[cur].board;
                let resets = is_capture(pb, mv) || pb.piece_on(mv.from) == Some(Piece::Pawn);
                cur_hm = if resets { 0 } else { cur_hm + 1 };
            }
            cur = ci;
        }

        backup_path_c(tree, &path, leaf_node, leaf_wp, opts);
        if ctx.nn_evals > nn_before_sim || tree.nodes.len() > nodes_before_sim {
            productive_sims += 1;
        }
        // Live UCI telemetry: current robust-Q root choice + PV, throttled.
        // Writes straight to stdout (the UCI main thread only writes while
        // no search runs, apart from `readyok` which it flushes). Errors are
        // ignored: a closed pipe must never kill a search.
        if ctx.uci_info && sims % 128 == 0 && last_info.elapsed() >= std::time::Duration::from_millis(400) {
            last_info = std::time::Instant::now();
            let cands: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
                .map(|e| (e.mv, e.visits, if e.visits > 0 { edge_q_c(tree, e, 0.0, opts) } else { 0.0 },
                      e.prior, e.child.map(|ci| tree.nodes[ci].solver)))
                .collect();
            let cur_mv = pick_best_c(&cands, opts.use_solver, opts.root_mode).map(|i| cands[i].0);
            let line = tree.info_string(cur_mv, ctx.nn_evals - s_evals,
                search_t0.elapsed().as_secs_f64() * 1000.0, ctx.cache_hits - s_hits, sims);
            use std::io::Write;
            let mut so = std::io::stdout().lock();
            let _ = so.write_all(line.as_bytes());
            let _ = so.write_all(b"\n");
            let _ = so.flush();
        }
        if let Some(sc) = smart_clk.as_mut() {
            if sims % 16 == 0 && tree.nodes[root].expanded
                && sc.should_stop(tree, root, root_snap.as_deref(), opts)
            {
                break;
            }
        }
        if let Some(scfg) = smooth_cfg {
            if sims % 64 == 0 {
                let fresh_sims = tree.nodes[root].visits.saturating_sub(scfg.reused_v);
                let rem_ms = ctx.deadline.map_or(0.0, |d| {
                    d.saturating_duration_since(std::time::Instant::now()).as_secs_f64() * 1000.0
                });
                if should_smart_prune_root_mode1(
                    tree, root, opts, fresh_sims, scfg.min_fresh_sims, rem_ms, scfg.sims_per_ms,
                ) {
                    break;
                }
            }
        }
    }

    // ---- root choice (Bug 4): proved win > pool by solver rank/Q/visits ----
    let root_moves_all: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
        .map(|e| {
            let q = if e.visits > 0 { edge_q_c(tree, e, 0.0, opts) } else { 0.0 };
            let cs = e.child.map(|ci| tree.nodes[ci].solver);
            (e.mv, e.visits, q, e.prior, cs)
        })
        .collect();
    // UCI searchmoves: restrict the choice pool (selection above may have
    // explored excluded edges; the returned move is always allowed).
    let root_moves: Vec<(Move, u32, f32, f32, Option<SolverC>)> = match &opts.root_allow {
        Some(a) if !a.is_empty() => {
            let f: Vec<_> = root_moves_all.iter().copied().filter(|c| a.contains(&c.0)).collect();
            if f.is_empty() { root_moves_all.clone() } else { f }
        }
        _ => root_moves_all.clone(),
    };
    let mut chosen = pick_best_c(&root_moves, opts.use_solver, opts.root_mode).map(|i| root_moves[i].0);
    if opts.root_mode == 4 {
        // Minimax re-scoring (experiment): opponent's best explored reply
        // dominates via minimax over the tree, instead of visit-mean Q.
        // Pool = mode-2 absolute visit floor; solver rules mirror
        // pick_best_c (proved-Loss on the spot, proved-Win excluded).
        if opts.use_solver {
            // Fastest forced mate, mirroring pick_best_c.
            let win: Vec<usize> = root_moves.iter().enumerate()
                .filter(|(_, c)| c.4.is_some_and(|s| s.is_loss())).map(|(i, _)| i).collect();
            if !win.is_empty() {
                let dist_of = |i: usize| root_moves[i].4.and_then(|s| s.mate_dist()).unwrap_or(u8::MAX);
                chosen = Some(root_moves[*win.iter().max_by(|&&a, &&b| {
                    dist_of(b).cmp(&dist_of(a)).then_with(|| root_moves[a].1.cmp(&root_moves[b].1))
                }).unwrap()].0);
            }
        }
        let any_win = opts.use_solver
            && root_moves.iter().any(|c| matches!(c.4, Some(SolverC::Loss(_))));
        // All proven lost: keep pick_best_c's longest-mate choice; minimax
        // values tie at 0 here and would reintroduce the blind pick.
        let all_lost = opts.use_solver
            && root_moves.iter().all(|c| matches!(c.4, Some(SolverC::Win(_))));
        if chosen.is_none() || (!any_win && !all_lost) {
            let mm_vals = tree.minimax_root_values(16);
            let mm_of: std::collections::HashMap<Move, f32> = tree.nodes[root].edges.iter()
                .zip(mm_vals.iter())
                .filter_map(|(e, v)| v.map(|x| (e.mv, x)))
                .collect();
            let total: u32 = root_moves.iter().map(|c| c.1).sum();
            let thresh = (total / 50).max(32);
            let mut pool: Vec<usize> = root_moves.iter().enumerate()
                .filter(|(_, c)| !(opts.use_solver && matches!(c.4, Some(SolverC::Win(_)))) && c.1 >= thresh)
                .map(|(i, _)| i).collect();
            if pool.is_empty() {
                pool = root_moves.iter().enumerate()
                    .filter(|(_, c)| !(opts.use_solver && matches!(c.4, Some(SolverC::Win(_)))))
                    .map(|(i, _)| i).collect();
            }
            if pool.is_empty() {
                pool = (0..root_moves.len()).collect();
            }
            if let Some(&bi) = pool.iter().max_by(|&&a, &&b| {
                let ma = mm_of.get(&root_moves[a].0).copied().unwrap_or(root_moves[a].2);
                let mb = mm_of.get(&root_moves[b].0).copied().unwrap_or(root_moves[b].2);
                cmp_f32(ma, mb)
                    .then_with(|| cmp_f32(root_moves[a].2, root_moves[b].2))
                    .then_with(|| root_moves[a].1.cmp(&root_moves[b].1))
                    .then_with(|| cmp_f32(root_moves[a].3, root_moves[b].3))
            }) {
                chosen = Some(root_moves[bi].0);
            }
        }
    }

    if opts.root_mode == 5 {
        // LCB root choice (experiment): fresh-visit deltas since search
        // start (snapshot in the sim loop), Welford variance from edge w2.
        // Pool: fresh visits >= 16, proven-Win children excluded; solver
        // proved-Loss still wins on the spot (pick_best_c already chose it).
        let has_win = opts.use_solver && root_moves.iter().any(|c| matches!(c.4, Some(SolverC::Loss(_))));
        if !has_win {
            let snap_of = |mv: Move| -> (u32, f64, f64) {
                root_snap.as_ref()
                    .and_then(|s| s.iter().find(|x| x.0 == mv))
                    .map(|x| (x.1, x.2, x.3)).unwrap_or((0, 0.0, 0.0))
            };
            let mut best_i: Option<usize> = None;
            let mut best_key = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0u32);
            for (i, c) in root_moves.iter().enumerate() {
                if opts.use_solver && matches!(c.4, Some(SolverC::Win(_))) {
                    continue;
                }
                let (sv, sw, sw2) = snap_of(c.0);
                let (ev, ew, ew2) = tree.nodes[root].edges.iter().find(|e| e.mv == c.0)
                    .map(|e| (e.visits, e.w, e.w2)).unwrap_or((0, 0.0, 0.0));
                let n1 = ev.saturating_sub(sv);
                if n1 < 16 {
                    continue;
                }
                let mean1 = ((ew - sw) / n1 as f64) as f32;
                let var1 = (((ew2 - sw2) / n1 as f64) - (mean1 as f64) * (mean1 as f64)).max(0.0) as f32;
                // Variance floor (§15): empirical Welford variance collapses
                // toward 0 at small fresh-N (16 similar leaf values ⇒ σ≈0 ⇒
                // no LCB penalty ⇒ noisy leaders flip). Pool the SSD with a
                // σ0² prior (16 pseudo-observations) so σ_eff stays honest.
                let var_eff = if opts.lcb_sigma0 > 0.0 {
                    (var1 * n1 as f32 + 16.0 * opts.lcb_sigma0 * opts.lcb_sigma0) / (n1 as f32 + 16.0)
                } else {
                    var1
                };
                let lcb = mean1 - opts.lcb_z * var_eff.sqrt() / (n1 as f32).sqrt();
                let key = (lcb, c.2, c.1);
                if best_i.is_none() || key > best_key {
                    best_i = Some(i);
                    best_key = key;
                }
            }
            if let Some(bi) = best_i {
                chosen = Some(root_moves[bi].0);
            }
        }
    }

    if let Some(g) = gumbel.as_ref() {
        let has_win = opts.use_solver && root_moves.iter().any(|c| matches!(c.4, Some(SolverC::Loss(_))));
        let all_lost = opts.use_solver && root_moves.iter().all(|c| matches!(c.4, Some(SolverC::Win(_))));
        if !has_win && !all_lost {
            if let Some(gm) = g.pick_final_move(tree, root, opts) {
                chosen = Some(gm);
            }
        }
    }

    // Optional root-move telemetry (LINN_C_DEBUG_ROOT=1): visits/Q/prior
    // per root edge, visits descending — for diagnosing move-choice bugs.
    if std::env::var_os("LINN_C_DEBUG_ROOT").is_some() {
        let mut rows: Vec<&(Move, u32, f32, f32, Option<SolverC>)> = root_moves.iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("debugroot sims={} nn={} budget={}", sims, ctx.nn_evals - s_evals, budget);
        for (mv, v, q, p, s) in rows.iter().take(12) {
            eprintln!("  {} visits={:>5} Q={:.3} prior={:.4} solver={:?}{}", mv, v, q, p, s,
                if Some(*mv) == chosen { "  <== chosen" } else { "" });
        }
    }

    // Optional subtree dump (LINN_C_DEBUG_SUBTREE="e1e6,f6a1"): walk the
    // comma-separated UCI line from the root and print the target node's
    // edge table (visits / mean-Q / recursive-Q / prior / solver / child
    // values) — for diagnosing ply-2/3 backup dilution (Exhibit B §15).
    if let Ok(spec) = std::env::var("LINN_C_DEBUG_SUBTREE") {
        if !spec.trim().is_empty() {
            let mut cur = root;
            eprintln!("debugsubtree spec={spec}");
            for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let host = tree.nodes[cur].board.clone();
                let Ok(mv) = cozy_chess::util::parse_uci_move(&host, tok) else {
                    eprintln!("  {tok}: unparseable at {}", host);
                    break;
                };
                let Some(ei) = tree.nodes[cur].edges.iter().position(|e| e.mv == mv) else {
                    eprintln!("  {tok}: no such root edge at depth node {cur}");
                    break;
                };
                let e = &tree.nodes[cur].edges[ei];
                let (cv, cq, cqb, cval) = match e.child {
                    Some(ci) => {
                        let cn = &tree.nodes[ci];
                        (cn.visits, cn.est_wp01(), cn.q_backed, cn.eval_wp.unwrap_or(-1.0))
                    }
                    None => (0, 0.0, 0.0, -1.0),
                };
                eprintln!("  path {tok}: edge visits={} meanQ={:.3} recQ={:.3} prior={:.4} child_node={:?} child_visits={} child_est={:.3} child_qbacked={:.3} child_evalraw={:.3} child_solver={:?}",
                    e.visits,
                    if e.visits > 0 { (e.w / e.visits as f64) as f32 } else { 0.0 },
                    edge_q_c(tree, e, 0.0, opts), e.prior, e.child, cv, cq, cqb, cval,
                    e.child.map(|ci| tree.nodes[ci].solver));
                match e.child {
                    Some(ci) => cur = ci,
                    None => break,
                }
            }
            let node = &tree.nodes[cur];
            eprintln!("  target node {cur} visits={} est={:.3} qbacked={:.3} valid={} evalraw={:.3} solver={:?} expanded={}",
                node.visits, node.est_wp01(), node.q_backed, node.q_backed_valid,
                node.eval_wp.unwrap_or(-1.0), node.solver, node.expanded);
            if node.expanded {
                let mut rows: Vec<&EdgeC> = node.edges.iter().collect();
                rows.sort_by(|a, b| b.visits.cmp(&a.visits));
                for e in rows.iter().take(12) {
                    let (cv, cq, cqb) = match e.child {
                        Some(ci) => (tree.nodes[ci].visits, tree.nodes[ci].est_wp01(), tree.nodes[ci].q_backed),
                        None => (0, 0.0, 0.0),
                    };
                    eprintln!("    {} visits={:>5} meanQ={:.3} recQ={:.3} prior={:.4} rank={} child_visits={} child_est={:.3} child_qbacked={:.3} child_solver={:?}",
                        e.mv,
                        e.visits,
                        if e.visits > 0 { (e.w / e.visits as f64) as f32 } else { 0.0 },
                        edge_q_c(tree, e, 0.0, opts), e.prior, e.rank, cv, cq, cqb,
                        e.child.map(|ci| tree.nodes[ci].solver));
                }
            }
        }
    }

    // No-edge fallback (root solver-known / hm>=100 / instant deadline):
    // still respect UCI searchmoves restriction when it has legal moves.
    let result = chosen.or_else(|| {
        legal.iter().copied().find(|m| root_allowed(&opts.root_allow, *m))
            .or_else(|| legal.first().copied())
    });
    // Winning-repetition guard: same policy as AB (never spend a won game
    // on a repetition while a non-repeating alternative exists).
    let wp_root = tree.nodes[root].eval_wp.unwrap_or_else(|| tree.nodes[root].est_wp01());
    let mut final_mv = result;
    if let (Some(mv), Some(h)) = (result, history) {
        if wp_root > opts.rep_wp && h.repetition_count(&play(board, mv)) >= 1 {
            let nonrep: Vec<(Move, u32, f32, f32, Option<SolverC>)> = root_moves.iter()
                .filter(|c| h.repetition_count(&play(board, c.0)) == 0 && c.2 > 0.0)
                .filter(|c| !(opts.use_solver && matches!(c.4, Some(SolverC::Win(_)))))
                .copied().collect();
            if let Some(i) = pick_best_c(&nonrep, opts.use_solver, opts.root_mode) {
                final_mv = Some(nonrep[i].0);
                stats.repetition_guard = true;
            }
        }
    }

    // Zero-visit finalist audit (2026-12-12 solver-picker fix): selection
    // now skips proven-loss edges while unproven siblings exist, so an
    // unexamined finalist should be rare (budget/deadline cut-off). If the
    // game still ends on a 0-visit move, never play it blind into mate in
    // 1: run the mate oracle on the child and fall back to pick_best_c
    // over the moves that don't allow immediate mate (visited moves and
    // longer delays survive this filter; pick_best_c's all-lost rule then
    // keeps the longest mate). If every move allows mate in 1, keep the
    // original choice — there is nothing better known.
    if opts.use_mate1 {
        if let Some(cm) = final_mv {
            let chosen_row = root_moves.iter().find(|c| c.0 == cm);
            if chosen_row.map(|c| c.1) == Some(0)
                && chosen_row.is_some_and(|c| move_allows_mate1(board, c.0, opts.mate_node_cap))
            {
                let alts: Vec<(Move, u32, f32, f32, Option<SolverC>)> = root_moves.iter()
                    .copied()
                    .filter(|c| !(c.1 == 0 && move_allows_mate1(board, c.0, opts.mate_node_cap)))
                    .collect();
                if let Some(i) = pick_best_c(&alts, opts.use_solver, opts.root_mode) {
                    final_mv = Some(alts[i].0);
                }
            }
        }
    }

    // Cheap material-AB root veto (opt-in experiment): a µs-eval search
    // gets one vote, only on strong disagreement. It never allocates NN
    // evals and never ran during selection, so it cannot contaminate
    // Mode-C allocation the way draft values did (Draft B post-mortem).
    if opts.cheap_veto {
        if let Some(cm) = final_mv {
            if let Some((cb, cbs, ccs, cdepth)) = cheap_ab_root(board, cm, opts.cheap_ab_nodes) {
                eprintln!("cheapab verdict chosen={cm} cheap_best={cb} scores chosen={ccs}cp best={cbs}cp depth={cdepth}");
                if cb != cm && cdepth >= 5 && cbs - ccs > opts.cheap_veto_cp
                    && root_allowed(&opts.root_allow, cb) {
                    eprintln!("cheapveto chosen={cm} cheap_best={cb} cheap_scores={ccs}cp..{cbs}cp depth={cdepth} nodes={}",
                        opts.cheap_ab_nodes);
                    final_mv = Some(cb);
                    stats.cheap_veto = true;
                }
            }
        }
    }

    if let Some(mv) = final_mv {
        ctx.last_root_q = root_moves.iter().find(|c| c.0 == mv).map(|c| c.2);
    }
    ctx.deadline = saved_deadline;
    if opts.smooth_tm && ctx.clock_go.is_some() && root_hm < 100 {
        let fresh_sims = tree.nodes[root].visits.saturating_sub(reused_v);
        let elapsed_ms = search_t0.elapsed().as_secs_f64() * 1000.0;
        smooth_tm_update_post(&mut ctx.tm, fresh_sims, elapsed_ms, smooth_eff_ms);
        if opts.use_reuse {
            ctx.tm.prev_root_visits = Some(tree.nodes[root].visits);
        }
    }
    tree.root = root;
    // `tree` (the &mut borrow of tree_owned) is dead here (NLL); move the
    // owned tree back into the context for the next move's reuse.
    ctx.c_tree = tree_owned;
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    (final_mv, stats)
}

// ---------- searchless baseline (for match runner parity) ----------

/// Pure argmax over legal logits (+ winning repetition avoidance mirroring
/// the python harness): no mate oracle, no search.
pub fn searchless_move(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        return (Some(legal[0]), stats);
    }
    let ev = ctx.eval_one(board, &legal);
    let order = sorted_order(&ev.logits);
    let scored: Vec<(Move, f32)> = order.iter().take(2).map(|&i| (legal[i], ev.logits[i])).collect();
    // Python parity: skip repeating moves only while clearly winning.
    let (pick, applied) = if ev.wp > 0.6 {
        guard_pick(history, board, ev.wp, 0.6, &scored, None)
    } else {
        (0, false)
    };
    stats.repetition_guard = applied;
    stats.nn_evals = ctx.nn_evals - s_evals;
    stats.cache_hits = ctx.cache_hits - s_hits;
    (Some(scored[pick].0), stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn mv(s: &str) -> Move { Move::from_str(s).unwrap() }
    fn load_net_if_present() -> Option<PawnNet> {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return None;
        }
        match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => Some(pn),
            _ => panic!("expected PAWN model"),
        }
    }

    #[test]
    fn mate_in_one_found() {
        // Scholar's mate threat: Qxf7#.
        let b: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let (found, nodes) = find_forced_mate_nodes(&b, 3, 2000);
        assert_eq!(found, Some(mv("h5f7")));
        assert!(nodes < 2000);
    }

    #[test]
    fn mate_veto_detects_fools_mate() {
        // After 1.f3 e5, White's g2g4 allows ...Qh4# (mate-in-1 for Black).
        let b: Board = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2".parse().unwrap();
        let child = play(&b, mv("g2g4"));
        assert!(allows_forced_mate(&child, 1, 2000));
        // A blocking move (g2g3) does not allow mate-in-1.
        let child2 = play(&b, mv("g2g3"));
        assert!(!allows_forced_mate(&child2, 1, 2000));
    }

    #[test]
    fn terminal_and_forced_resolution() {
        // Fool's mate final: White to move is mated.
        let b: Board = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3".parse().unwrap();
        let legal = legal_moves(&b);
        assert_eq!(terminal_wp_stm(&b, &legal), Some(0.0));
        let res = resolve_forced(b);
        assert_eq!(res.plies, 0);
        assert_eq!(res.terminal_wp, Some(0.0));
    }

    /// Regression (Bug 1): terminal values must be win probs in [0,1]
    /// (mate=0, draw=0.5). The old [-1,1]-style encoding (mate=-1,
    /// draw=0) made A/B/AB score draws as 1.0 (wins) and mates as 2.0.
    #[test]
    fn terminal_encoding_is_win_prob() {
        // Stalemate: draw = 0.5, not 0.0.
        let b: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        assert_eq!(terminal_wp_stm(&b, &legal_moves(&b)), Some(0.5));
        // Fifty-move with legal moves available: draw = 0.5.
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 1".parse().unwrap();
        assert_eq!(terminal_wp_stm(&b, &legal_moves(&b)), Some(0.5));
        // Mate delivered on the 100th halfmove still counts as mate (0.0):
        // legal-empty is checked before the fifty-move rule.
        let b: Board = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 100 3".parse().unwrap();
        assert_eq!(terminal_wp_stm(&b, &legal_moves(&b)), Some(0.0));
    }

    /// Regression (Bug 1, search level): at halfmove=99 every quiet move
    /// draws on the spot (hm=100) and must score 0.5, never 1.0. The
    /// capture Rxe1 (resets the clock, net value ~0.67 for us) must beat
    /// all quiet moves in every search — pre-fix A/B/AB (and solver-off
    /// Mode C) all played a quiet drawing move scored 1.0.
    #[test]
    fn hm99_searches_prefer_capture_over_drawing_quiet_move() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let b: Board = "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 99 20".parse().unwrap();
        let expect = mv("d1e1"); // Rxe1: capture resets the halfmove clock

        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, _) = search_a(&mut ctx, None, &b, &SearchAOptions::default());
        assert_eq!(m, Some(expect), "search A at hm=99");

        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchBOptions { budget_nn: 128, ..Default::default() };
        let (m, _) = search_b(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(expect), "search B at hm=99");

        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchABOptions { budget_nn: 128, always_escalate: true, ..Default::default() };
        let (m, _) = search_ab(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(expect), "search AB at hm=99");

        for use_solver in [true, false] {
            let mut ctx = EvalCtx::new(&net, 8192);
            let o = SearchCOptions { budget_nn: 128, use_solver, ..Default::default() };
            let (m, _) = search_c(&mut ctx, None, &b, &o);
            assert_eq!(m, Some(expect), "search C (use_solver={use_solver}) at hm=99");
        }
    }

    /// Regression (Bug 4): a root move whose child is proven Win for the
    /// opponent must never be chosen over unproven alternatives, however
    /// good its stale mean-Q/visits look. Proved-Loss (winning) children
    /// still win on the spot; solver rank breaks Q/visits ties only.
    #[test]
    fn pick_best_c_excludes_proven_win_children() {
        let won_child = (mv("e2e4"), 100, 0.95, 0.5, Some(SolverC::Win(2)));
        let unknown = (mv("d2d4"), 100, 0.60, 0.3, Some(SolverC::Unknown));
        let drawn = (mv("g1f3"), 60, 0.55, 0.2, Some(SolverC::Draw));
        let cands = vec![won_child, unknown, drawn];
        // Solver on: proven-Win excluded despite best Q/visits; robust-Q
        // pool is {unknown} (drawn has <half of pool-max? pool max=100,
        // drawn 60*2>=100 is eligible, but Q 0.60 > 0.55) -> index 1.
        assert_eq!(pick_best_c(&cands, true, 1), Some(1));
        // Solver off: no exclusion, robust-Q takes the best Q (index 0).
        assert_eq!(pick_best_c(&cands, false, 1), Some(0));
        // Most-visits: proven-Win excluded too.
        assert_eq!(pick_best_c(&cands, true, 0), Some(1));

        // Proved-Loss (winning move) wins on the spot over everything.
        let cands2 = vec![
            (mv("e2e4"), 10, 0.10, 0.1, Some(SolverC::Loss(0))),
            (mv("d2d4"), 100, 0.90, 0.3, Some(SolverC::Unknown)),
        ];
        assert_eq!(pick_best_c(&cands2, true, 1), Some(0));

        // All proven-Win at equal mate distance: visits break the tie.
        let cands3 = vec![
            (mv("e2e4"), 10, 0.40, 0.1, Some(SolverC::Win(1))),
            (mv("d2d4"), 90, 0.30, 0.3, Some(SolverC::Win(1))),
        ];
        assert_eq!(pick_best_c(&cands3, true, 0), Some(1));
    }

    /// Solver-picker fix (2026-12-12): mate distances decide proven games.
    /// All-lost -> longest mate; winning -> fastest mate. The pre-fix
    /// picker tied every proven loss at Q=0 and fell through to
    /// visits/prior, playing zero-visit moves into mate-in-1.
    #[test]
    fn pick_best_c_mate_distance_rules() {
        let cands = vec![
            (mv("e2e4"), 500, 0.0, 0.9, Some(SolverC::Win(1))),
            (mv("d2d4"), 10, 0.0, 0.1, Some(SolverC::Win(5))),
            (mv("g1f3"), 100, 0.0, 0.5, Some(SolverC::Win(3))),
        ];
        assert_eq!(pick_best_c(&cands, true, 1), Some(1), "all-lost: longest mate (mode1)");
        assert_eq!(pick_best_c(&cands, true, 0), Some(1), "all-lost: longest mate (mode0)");
        // Solver off: distances are ignored, most-visits (mode0) as before.
        assert_eq!(pick_best_c(&cands, false, 0), Some(0));

        // A zero-visit long defense beats a visited mate-in-1 walkover.
        let cands2 = vec![
            (mv("e2e4"), 500, 0.0, 0.9, Some(SolverC::Win(1))),
            (mv("d2d4"), 0, 0.0, 0.1, Some(SolverC::Win(4))),
        ];
        assert_eq!(pick_best_c(&cands2, true, 1), Some(1), "zero-visit longest defense wins");

        // Winning side: fastest mate beats most visits.
        let cands3 = vec![
            (mv("e2e4"), 1000, 1.0, 0.9, Some(SolverC::Loss(5))),
            (mv("d2d4"), 10, 1.0, 0.1, Some(SolverC::Loss(1))),
        ];
        assert_eq!(pick_best_c(&cands3, true, 1), Some(1), "fastest mate wins");
    }

    /// Distance propagation: Win = 1 + min(child Loss), Loss = 1 + max(child Win).
    #[test]
    fn recompute_solver_c_mate_distances() {
        fn tree_with(child_solvers: &[SolverC]) -> CTree {
            let moves = ["e2e4", "d2d4", "g1f3", "b1c3"];
            let mut tree = CTree::new(Board::default());
            let mut edges = Vec::new();
            for (i, s) in child_solvers.iter().enumerate() {
                let ci = tree.nodes.len();
                let mut child = NodeC::new(Board::default());
                child.solver = *s;
                tree.nodes.push(child);
                edges.push(EdgeC { in_flight: 0,
                    mv: mv(moves[i]), prior: 0.25, q_init: None, visits: 1, w: 0.0,
                    w2: 0.0, child: Some(ci), rank: i as u16, child_hash: 0, tactical: false,
                });
            }
            tree.nodes[0].expanded = true;
            tree.nodes[0].edges = edges;
            tree
        }
        let opts = SearchCOptions::default();
        // Unknown sibling blocks the Loss proof; no Loss child -> Unknown.
        let mut t = tree_with(&[SolverC::Win(3), SolverC::Win(7), SolverC::Unknown]);
        recompute_solver_c(&mut t, 0, &opts);
        assert_eq!(t.nodes[0].solver, SolverC::Unknown);
        // Any Loss child proves Win at 1 + min distance.
        let mut t = tree_with(&[SolverC::Win(3), SolverC::Loss(2), SolverC::Win(7)]);
        recompute_solver_c(&mut t, 0, &opts);
        assert_eq!(t.nodes[0].solver, SolverC::Win(3));
        let mut t = tree_with(&[SolverC::Loss(0), SolverC::Loss(4)]);
        recompute_solver_c(&mut t, 0, &opts);
        assert_eq!(t.nodes[0].solver, SolverC::Win(1));
        // All children Win -> Loss at 1 + max distance (loser delays).
        let mut t = tree_with(&[SolverC::Win(3), SolverC::Win(7)]);
        recompute_solver_c(&mut t, 0, &opts);
        assert_eq!(t.nodes[0].solver, SolverC::Loss(8));
        // All known with a Draw -> Draw.
        let mut t = tree_with(&[SolverC::Win(3), SolverC::Draw]);
        recompute_solver_c(&mut t, 0, &opts);
        assert_eq!(t.nodes[0].solver, SolverC::Draw);
    }

    /// Selection must not dump sims into a proven-loss child while an
    /// unproven sibling exists (the 100k-sim heating loop of 2026-12-12).
    #[test]
    fn select_edge_c_skips_proven_losses() {
        fn build(second_solver: SolverC) -> CTree {
            let mut tree = CTree::new(Board::default());
            let mut proven = NodeC::new(Board::default());
            proven.solver = SolverC::Win(2);
            tree.nodes.push(proven);
            let mut second = NodeC::new(Board::default());
            second.solver = second_solver;
            tree.nodes.push(second);
            tree.nodes[0].expanded = true;
            tree.nodes[0].visits = 100;
            tree.nodes[0].value_sum = 50.0;
            tree.nodes[0].edges = vec![
                EdgeC { in_flight: 0, mv: mv("e2e4"), prior: 0.9, q_init: None, visits: 1, w: 0.0, w2: 0.0, child: Some(1), rank: 0, child_hash: 0, tactical: false },
                EdgeC { in_flight: 0, mv: mv("d2d4"), prior: 0.01, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: Some(2), rank: 1, child_hash: 0, tactical: false },
            ];
            tree
        }
        let opts = SearchCOptions::default();
        // Proven-loss edge (index 0) would win on U alone; with an
        // unproven sibling present it must be skipped.
        let t = build(SolverC::Unknown);
        assert_eq!(select_edge_c(&t, 0, &opts, &[], 0, 0), 1, "skip proven loss while unknown sibling exists");
        // All siblings proven: no skip, the proven edges compete normally.
        let t = build(SolverC::Win(3));
        assert_eq!(select_edge_c(&t, 0, &opts, &[], 0, 0), 0, "all proven: selection falls back to scores");
        // Solver off: no skipping (ablation semantics preserved).
        let t = build(SolverC::Unknown);
        let off = SearchCOptions { use_solver: false, ..Default::default() };
        assert_eq!(select_edge_c(&t, 0, &off, &[], 0, 0), 0, "solver off: proven edge not skipped");
    }

    /// Opponent check floor: at opponent nodes with enough visits, the
    /// least-visited checking reply is forced (Q-blind) until it reaches
    /// the floor; off by default and inactive at the root side's nodes.
    #[test]
    fn select_edge_c_opp_tact_floor() {
        fn edges() -> Vec<EdgeC> {
            vec![
                EdgeC { in_flight: 0, mv: mv("a7a6"), prior: 0.0018, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: None, rank: 15, child_hash: 0, tactical: true },
                EdgeC { in_flight: 0, mv: mv("e7e5"), prior: 0.9, q_init: None, visits: 10, w: 9.0, w2: 8.1, child: None, rank: 0, child_hash: 0, tactical: false },
                EdgeC { in_flight: 0, mv: mv("g8f6"), prior: 0.05, q_init: None, visits: 3, w: 1.5, w2: 0.75, child: None, rank: 2, child_hash: 0, tactical: true },
            ]
        }
        let mut tree = CTree::new(Board::default()); // root 0: White stm
        let bb: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1".parse().unwrap();
        let mut opp = NodeC::new(bb);
        opp.expanded = true; opp.visits = 100; opp.value_sum = 50.0; opp.edges = edges();
        tree.nodes.push(opp); // node 1: Black stm (opponent node)
        let mut own = NodeC::new(Board::default());
        own.expanded = true; own.visits = 100; own.value_sum = 50.0; own.edges = edges();
        tree.nodes.push(own); // node 2: White stm (same side as root)

        let on = SearchCOptions { opp_tact_floor_k: 16, opp_tact_min_node_visits: 64, ..Default::default() };
        assert_eq!(select_edge_c(&tree, 1, &on, &[], 100, 5), 0, "least-visited check forced despite tiny prior");
        // Floor on (K=0): normal PUCT picks the high-Q/high-prior edge.
        let off = SearchCOptions::default();
        assert_eq!(select_edge_c(&tree, 1, &off, &[], 100, 5), 1, "floor off: PUCT unchanged");
        // Same-side node: floor inactive even when enabled.
        assert_eq!(select_edge_c(&tree, 2, &on, &[], 100, 5), 1, "root-side node: floor inactive");
        // First check at floor -> second check forced.
        tree.nodes[1].edges[0].visits = 16;
        assert_eq!(select_edge_c(&tree, 1, &on, &[], 100, 5), 2, "next under-floor check forced");
        // Both at floor -> PUCT fallthrough.
        tree.nodes[1].edges[2].visits = 16;
        assert_eq!(select_edge_c(&tree, 1, &on, &[], 100, 5), 1, "all checks at floor: PUCT fallthrough");
        // Node below min-visits threshold: no forcing.
        tree.nodes[1].edges[0].visits = 0;
        tree.nodes[1].visits = 10;
        tree.nodes[1].value_sum = 5.0; // keep est at 0.5
        assert_eq!(select_edge_c(&tree, 1, &on, &[], 100, 5), 1, "below min node visits: no forcing");
    }

    /// Threaded in-flight adjustment: with no sims in flight both VL modes
    /// leave selection untouched; an in-flight edge must lose to its
    /// sibling under both Mean (U shrink) and Loss (Q dragged to vl_value).
    #[test]
    fn vl_inflight_adjusts_selection() {
        fn build(inflight: u32) -> CTree {
            let mut tree = CTree::new(Board::default());
            tree.nodes.push(NodeC::new(Board::default()));
            tree.nodes.push(NodeC::new(Board::default()));
            tree.nodes[0].expanded = true;
            tree.nodes[0].visits = 100;
            tree.nodes[0].value_sum = 50.0;
            tree.nodes[0].edges = vec![
                EdgeC { in_flight: inflight, mv: mv("e2e4"), prior: 0.5, q_init: None, visits: 10, w: 7.0, w2: 4.9, child: Some(1), rank: 0, child_hash: 0, tactical: false },
                EdgeC { in_flight: 0, mv: mv("d2d4"), prior: 0.5, q_init: None, visits: 10, w: 6.0, w2: 3.6, child: Some(2), rank: 1, child_hash: 0, tactical: false },
            ];
            tree
        }
        // No in-flight: higher-Q edge 0 wins under both modes.
        for mode in [VlMode::Mean, VlMode::Loss] {
            let o = SearchCOptions { vl_mode: mode, ..Default::default() };
            assert_eq!(select_edge_c(&build(0), 0, &o, &[], 0, 0), 0, "no in-flight: classic choice");
        }
        // 3 in-flight on edge 0: Mean shrinks its U, Loss also drags Q.
        let t = build(3);
        let mean = SearchCOptions { vl_mode: VlMode::Mean, ..Default::default() };
        assert_eq!(select_edge_c(&t, 0, &mean, &[], 0, 0), 1, "virtual mean: in-flight edge loses on U");
        let loss = SearchCOptions { vl_mode: VlMode::Loss, ..Default::default() };
        assert_eq!(select_edge_c(&t, 0, &loss, &[], 0, 0), 1, "virtual loss: in-flight edge loses on Q and U");
        let soft = SearchCOptions { vl_mode: VlMode::Loss, vl_value: 0.25, ..Default::default() };
        assert_eq!(select_edge_c(&t, 0, &soft, &[], 0, 0), 1, "soft virtual loss still deflects");
    }

    /// Threaded Mode C smoke: T=4 workers return a legal move under both
    /// VL modes, spend NN evals, and leave no in-flight marks on the tree.
    #[test]
    fn search_c_threaded_returns_legal_move() {
        let Some(net) = load_net_if_present() else { return };
        let board: Board = Board::default();
        let legal = legal_moves(&board);
        for mode in [VlMode::Mean, VlMode::Loss] {
            let mut ctx = EvalCtx::new(&net, DEFAULT_CACHE_CAP);
            let opts = SearchCOptions { budget_nn: 128, threads: 4, vl_mode: mode, ..Default::default() };
            let (mv, stats) = search_c(&mut ctx, None, &board, &opts);
            let mv = mv.expect("threaded search must return a move");
            assert!(legal.contains(&mv), "threaded move must be legal");
            assert!(stats.nn_evals > 0, "threaded search must spend NN evals");
            if let Some(t) = &ctx.c_tree {
                assert!(
                    t.nodes.iter().all(|n| n.edges.iter().all(|e| e.in_flight == 0)),
                    "in_flight leaked after threaded search"
                );
            }
        }
    }

    /// The zero-visit audit oracle: detects mate-in-1 replies to a move.
    #[test]
    fn move_allows_mate1_audit_helper() {
        // Fool's-mate pattern (f3, g4 played): Black has Qh4# next ply, so
        // any White move that doesn't address it allows mate in 1.
        let b: Board = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 99 3".parse().unwrap();
        assert!(move_allows_mate1(&b, mv("b1a3"), 2000), "setup: b1a3 allows Qh4#");
        // Same pattern with the g-pawn still home: Qh4+ is not mate (g3 blocks).
        let b2: Board = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPPP1P/RNBQKBNR w KQkq - 0 2".parse().unwrap();
        assert!(!move_allows_mate1(&b2, mv("b1a3"), 2000), "no mate in 1 available");
    }

    /// Opponent-exploration helpers (2026-12-12): temperature flattens (T>1) or
    /// sharpens (0<T<1) priors without changing ranks; log c_puct is flat at
    /// 0 visits / factor 0 and grows with parent visits.
    #[test]
    fn temper_probs_and_cpuct_log_helpers() {
        let p = vec![0.64f32, 0.25, 0.09, 0.0018];
        assert_eq!(temper_probs(&p, 1.0), p, "T=1 identity");
        assert_eq!(temper_probs(&p, 0.0), p, "T=0 identity");
        assert_eq!(temper_probs(&p, -0.5), p, "T<0 identity");
        assert_eq!(temper_probs(&p, f32::NAN), p, "T=NaN identity");
        let s = temper_probs(&p, 0.7);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-6, "sharpened renormalised");
        assert!(s[0] > p[0] && s[3] < p[3], "top mass sharpened: {} vs {}", s[0], p[0]);
        assert!(s[0] > s[1] && s[1] > s[2] && s[2] > s[3], "sharpened order preserved");
        let t = temper_probs(&p, 2.0);
        assert!((t.iter().sum::<f32>() - 1.0).abs() < 1e-6, "renormalised");
        assert!(t[3] > p[3] * 2.0, "tiny prior lifted: {} vs {}", t[3], p[3]);
        assert!(t[0] < p[0] && t[0] > t[1] && t[1] > t[2] && t[2] > t[3], "order preserved");
        assert_eq!(temper_probs(&[0.0, 0.0], 2.0), vec![0.0, 0.0], "all-zero stays (no panic/NaN)");
        assert_eq!(temper_probs(&[0.0, 0.0], 0.5), vec![0.0, 0.0], "all-zero sharpened stays");

        assert_eq!(cpuct_at(1.5, 0, 0.0), 1.5);
        assert_eq!(cpuct_at(1.5, 2919, 0.0), 1.5, "factor 0 disables");
        assert_eq!(cpuct_at(1.5, 0, 0.3), 1.5, "0 visits = base");
        let grew = cpuct_at(1.5, 2919, 0.3);
        assert!(grew > 3.0, "high-visit hub widens: {grew}");
        assert!(cpuct_at(1.5, 2919, 0.3) > cpuct_at(1.5, 100, 0.3), "monotonic in visits");
    }

    #[test]
    fn pick_best_c_mode2_mode3_pool_rules() {
        // nf6 regression numbers (nodes=4000): sac 2669v Q0.513 chosen,
        // correct Rxe1 1287v Q0.528 excluded by mode 1's half-max gate
        // (needed 1334). A 4th noisy low-visit edge (44v, Q0.99) must stay
        // excluded under both new pool rules.
        let cands = vec![
            (mv("d5f6"), 2669, 0.513, 0.6930, None),
            (mv("d1e1"), 1287, 0.528, 0.2228, None),
            (mv("a2a3"), 900, 0.400, 0.0500, None),
            (mv("h2h3"), 44, 0.990, 0.0100, None),
        ];
        assert_eq!(pick_best_c(&cands, true, 1), Some(0), "mode1: half-max gate picks sac");
        assert_eq!(pick_best_c(&cands, true, 2), Some(1), "mode2: absolute floor picks Rxe1 by Q");
        assert_eq!(pick_best_c(&cands, true, 3), Some(1), "mode3: top-3 pool picks Rxe1 by Q");

        // Solver rank breaks a Q/visits tie in favour of the proved draw.
        let cands4 = vec![
            (mv("e2e4"), 50, 0.50, 0.3, Some(SolverC::Unknown)),
            (mv("d2d4"), 50, 0.50, 0.3, Some(SolverC::Draw)),
        ];
        assert_eq!(pick_best_c(&cands4, true, 1), Some(1));
    }

    /// Re-audit L1: logit-scale callers (A early-exit, searchless) pass
    /// no mate-loser mask — a negative-logit non-repeating move is
    /// viable and must still be chosen over a repeating argmax when
    /// winning. Pre-fix `s > 0.0` filtering excluded it.
    #[test]
    fn guard_pick_allows_negative_logit_nonrep() {
        let mut h = HistoryBoard::startpos();
        for s in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            h.play(mv(s));
        }
        let board = h.board().clone();
        // g1f3 revisits a position from the knight cycle (repeats);
        // e2e4 was never played (non-repeating) despite a negative logit.
        assert!(h.repetition_count(&play(&board, mv("g1f3"))) >= 1, "setup");
        assert_eq!(h.repetition_count(&play(&board, mv("e2e4"))), 0, "setup");
        let scored = vec![(mv("g1f3"), 2.0), (mv("e2e4"), -0.5)];
        let (pick, applied) = guard_pick(Some(&h), &board, 0.9, 0.65, &scored, None);
        assert!(applied, "winning-rep guard must switch to the non-repeating move");
        assert_eq!(pick, 1);
        // With an explicit wp-scale mask marking e2e4 mate-losing
        // (value 0.0), the guard must NOT switch.
        let scored_wp = vec![(mv("g1f3"), 0.9), (mv("e2e4"), 0.0)];
        let (pick2, applied2) = guard_pick(Some(&h), &board, 0.9, 0.65, &scored_wp, Some(&wp_mate_losing(&scored_wp)));
        assert!(!applied2 && pick2 == 0, "mate-losing alternative must not be chosen");
    }

    /// Bug 8: NaN policy/Q values (corrupted net) must sort last, never panic.
    #[test]
    fn nan_values_sort_last_never_panic() {
        assert_eq!(sorted_order(&[0.1, f32::NAN, 0.5]), vec![2, 0, 1]);
        let cands = vec![
            (mv("e2e4"), 100, f32::NAN, 0.9, Some(SolverC::Unknown)),
            (mv("d2d4"), 100, 0.4, 0.1, Some(SolverC::Unknown)),
        ];
        assert_eq!(pick_best_c(&cands, true, 1), Some(1));
    }

    /// Bug 4 (reuse): decay halves inherited visit counts at re-root
    /// while preserving Q means; decay=1.0 is a no-op.
    #[test]
    fn decay_root_visits_halves_counts_preserves_q() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let mut ctx = EvalCtx::new(&net, 8192);
        let mut tree = CTree::new(Board::default());
        let opts = SearchCOptions::default();
        let mut stats = FastStats::default();
        expand_node_c(&mut ctx, &mut tree, 0, None, &opts, &mut stats);
        assert!(!tree.nodes[0].edges.is_empty());
        tree.nodes[0].visits = 200;
        tree.nodes[0].value_sum = 110.0;
        for e in &mut tree.nodes[0].edges {
            e.visits = 7;
            e.w = 3.5;
        }
        // One 1-visit edge: truncation to 0 visits must not destroy its Q.
        tree.nodes[0].edges[0].visits = 1;
        tree.nodes[0].edges[0].w = 0.8;
        decay_root_visits(&mut tree, 0, 0.5);
        assert_eq!(tree.nodes[0].visits, 100);
        assert!((tree.nodes[0].value_sum - 55.0).abs() < 1e-9);
        for (i, e) in tree.nodes[0].edges.iter().enumerate() {
            if i == 0 {
                assert_eq!(e.visits, 1, "1-visit edge keeps 1 visit");
                assert!((e.w - 0.8).abs() < 1e-9, "Q preserved exactly: w={}", e.w);
            } else {
                assert_eq!(e.visits, 3); // 7 * 0.5 truncated
                assert!((e.w - 1.5).abs() < 1e-9, "Q preserved: w={} (3.5*3/7)", e.w);
                assert!(((e.w / e.visits as f64) - 0.5).abs() < 1e-12);
            }
        }
        decay_root_visits(&mut tree, 0, 1.0);
        assert_eq!(tree.nodes[0].visits, 100);
    }

    /// UCI `searchmoves` (Bug 3): restricted searches must return an
    /// allowed move even when it is the net's last choice.
    #[test]
    fn root_allow_restricts_search_choice() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let b = Board::default();
        let only = vec![mv("a2a3")];

        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 64, root_allow: Some(only.clone()), ..Default::default() };
        let (m, _) = search_c(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("a2a3")), "search C with searchmoves=[a3]");

        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchABOptions { budget_nn: 64, always_escalate: true, root_allow: Some(only), ..Default::default() };
        let (m, _) = search_ab(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("a2a3")), "search AB with searchmoves=[a3]");
    }

    /// Bug 7: append-only detection for repetition-count snapshots.
    #[test]
    fn history_append_only_detection() {
        let prev: std::collections::HashMap<u64, u8> =
            [(1, 1), (2, 2)].into_iter().collect();
        let grown: std::collections::HashMap<u64, u8> =
            [(1, 1), (2, 3), (3, 1)].into_iter().collect();
        assert!(history_is_append_only(&prev, &grown));
        assert!(history_is_append_only(&prev, &prev));
        let shrunk: std::collections::HashMap<u64, u8> = [(1, 1)].into_iter().collect();
        assert!(!history_is_append_only(&prev, &shrunk));
        let emptied: std::collections::HashMap<u64, u8> = std::collections::HashMap::new();
        assert!(!history_is_append_only(&prev, &emptied));
        assert!(history_is_append_only(&emptied, &prev));
    }

    /// Bug 7: invalidation drops history-dependent proofs but keeps
    /// board-intrinsic ones (mate-in-1, terminal mate/stalemate).
    #[test]
    fn invalidate_history_proofs_keeps_intrinsic() {
        let mut tree = CTree::new(Board::default());
        tree.nodes[0].solver = SolverC::Draw; // e.g. a repetition proof
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Unknown);

        tree.nodes[0].mate1 = true;
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Win(1));

        // Stalemate terminal stays Draw.
        let stale: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        let mut tree = CTree::new(stale);
        assert_eq!(tree.nodes[0].solver, SolverC::Draw);
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Draw);

        // Mated terminal stays Loss.
        let mated: Board = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3".parse().unwrap();
        let mut tree = CTree::new(mated);
        assert_eq!(tree.nodes[0].solver, SolverC::Loss(0));
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Loss(0));
    }

    fn load_lily_v2() -> Option<crate::pawn_net::PawnNet> {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return None;
        }
        match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => Some(pn),
            _ => panic!("expected PAWN model"),
        }
    }

    /// Bug 7 (stale proof): a root proven Draw by game-history repetition
    /// under history A must not short-circuit a later search under an
    /// unrelated history B (fresh analysis setup of the same board).
    #[test]
    fn bug7_stale_rep_proof_invalidated_on_new_history() {
        let Some(net) = load_lily_v2() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 32, ..Default::default() };

        // History A: two knight cycles -> startpos placement seen 3x.
        let mut ha = HistoryBoard::startpos();
        for _ in 0..2 {
            for s in ["g1f3", "g8f6", "f3g1", "f6g8"] {
                ha.play(mv(s));
            }
        }
        let board_a = ha.board().clone();
        assert!(ha.repetition_count(&board_a) >= 2);
        let (m1, st1) = search_c(&mut ctx, Some(&ha), &board_a, &o);
        assert!(m1.is_some());
        assert_eq!(st1.nn_evals, 0, "setup: rep-proved root needs no NN evals");
        {
            let t = ctx.c_tree.as_ref().unwrap();
            assert_eq!(t.nodes[t.root].solver, SolverC::Draw, "setup: root proven Draw by repetition");
        }

        // History B: the identical board (same halfmove/fullmove, so the
        // tree node is reused) as a fresh setup with count 1.
        let bb: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5".parse().unwrap();
        assert_eq!(bb, board_a, "setup: boards must be identical for tree reuse");
        let hb = HistoryBoard::from_board(bb.clone());
        assert_eq!(hb.repetition_count(&bb), 1);
        let (m2, st2) = search_c(&mut ctx, Some(&hb), &bb, &o);
        assert!(m2.is_some());
        assert!(st2.nn_evals > 0,
            "stale rep-Draw proof must be invalidated: fresh history must actually search");
    }

    /// Bug 7 (recheck): an expanded node whose board becomes a repetition
    /// later in the same (append-only) game must be treated as an exact
    /// draw on the next search, without spending NN evals.
    #[test]
    fn bug7_expanded_node_rechecked_for_repetition() {
        let Some(net) = load_lily_v2() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 32, ..Default::default() };

        // History 1: same final board as history 2 below, but startpos
        // seen only once (fresh FEN setup, halfmove=4/fullmove=3 to match
        // the post-cycle board exactly for tree reuse).
        let b1: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3".parse().unwrap();
        let h1 = HistoryBoard::from_board(b1.clone());
        let (m1, st1) = search_c(&mut ctx, Some(&h1), &b1, &o);
        assert!(m1.is_some() && st1.nn_evals > 0, "setup: first search expands and evaluates");
        {
            let t = ctx.c_tree.as_ref().unwrap();
            assert_eq!(t.nodes[t.root].solver, SolverC::Unknown, "setup: root unproven");
            assert!(t.nodes[t.root].expanded);
        }

        // History 2: one knight cycle from startpos (append-only growth:
        // startpos count 1 -> 2), ending on the identical board.
        let mut h2 = HistoryBoard::startpos();
        for s in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            h2.play(mv(s));
        }
        assert_eq!(*h2.board(), b1, "setup: post-cycle board must equal FEN board");
        assert_eq!(h2.repetition_count(&b1), 2);
        let (m2, st2) = search_c(&mut ctx, Some(&h2), &b1, &o);
        assert!(m2.is_some());
        assert_eq!(st2.nn_evals, 0,
            "expanded root now a repetition: exact draw without NN evals");
    }

    /// Bug 6a: pure fifty-move is not intrinsic to a clock-insensitively
    /// linked node (handled per-arrival in selection); mate remains so.
    #[test]
    fn node_terminal_excludes_pure_fifty() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 1".parse().unwrap();
        let n = NodeC::new(b);
        assert_eq!(n.terminal_wp01, None);
        assert_eq!(n.solver, SolverC::Unknown);
        // Mate at hm=100 stays intrinsic (legal-empty checked first).
        let b: Board = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 100 3".parse().unwrap();
        let n = NodeC::new(b);
        assert_eq!(n.terminal_wp01, Some(0.0));
        assert_eq!(n.solver, SolverC::Loss(0));
    }

    /// Re-audit M2: per-arrival fifty-move must trump a *reused* solver
    /// proof. A child previously proven Win (mate-in-1 for its stm),
    /// arrived at via a quiet move on halfmove 99→100, is a fifty draw
    /// on arrival — the game ends before the mate can be played.
    /// Pre-fix this scored the quiet move 0.0 (child Win backed up).
    #[test]
    fn fifty_arrival_trumps_reused_mate1_solver() {
        let Some(net) = load_lily_v2() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        // Fool's-mate pattern (f3, g4 played): Black mates with Qh4#.
        // White to move at hm=99; Nb1-a3 is quiet (no pawn/capture), so
        // the child arrives at hm=100 with Black to move holding mate-in-1.
        let b: Board = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 99 3".parse().unwrap();
        let quiet = mv("b1a3");
        let child = play(&b, quiet);
        assert_eq!(child.halfmove_clock(), 100, "setup: quiet move reaches hm=100");
        assert_eq!(find_forced_mate_nodes(&child, 1, 2000).0, Some(mv("d8h4")), "setup: child stm has mate-in-1");

        let mut tree = CTree::new(b.clone());
        let opts = SearchCOptions::default();
        let mut stats = FastStats::default();
        expand_node_c(&mut ctx, &mut tree, 0, None, &opts, &mut stats);
        let ei = tree.nodes[0].edges.iter().position(|e| e.mv == quiet).expect("setup: quiet edge exists");
        let ci = create_child_c(&mut tree, 0, ei);
        // Simulate a prior search that proved the child: mate-in-1 Win.
        tree.nodes[ci].mate1 = true;
        tree.nodes[ci].solver = SolverC::Win(1);
        // Prove every sibling too: selection now skips proven-loss edges
        // while an unproven sibling exists (2026-12-12), so with all
        // siblings proven the quiet edge is selectable again and the
        // fifty-arrival path below is exercised as originally intended.
        let sibling_eis: Vec<usize> = tree.nodes[0].edges.iter().enumerate()
            .filter(|(_, e)| e.mv != quiet).map(|(i, _)| i).collect();
        for sei in sibling_eis {
            let sci = create_child_c(&mut tree, 0, sei);
            tree.nodes[sci].solver = SolverC::Win(2);
        }
        // Force selection onto the quiet edge (prior 1, unvisited; all
        // others prior 0 with established Q=0.5).
        tree.nodes[0].visits = 100;
        tree.nodes[0].value_sum = 50.0;
        for e in &mut tree.nodes[0].edges {
            if e.mv == quiet {
                e.prior = 1.0; e.visits = 0; e.w = 0.0;
            } else {
                e.prior = 0.0; e.visits = 100; e.w = 50.0;
            }
        }
        ctx.c_tree = Some(tree);

        let o = SearchCOptions { budget_nn: 1, ..Default::default() };
        let (m, _) = search_c(&mut ctx, None, &b, &o);
        assert!(m.is_some(), "setup: search must return a move");
        let t = ctx.c_tree.as_ref().unwrap();
        let e = &t.nodes[t.root].edges[ei];
        assert!(e.visits > 0, "setup: quiet edge must be selected");
        let q = e.w / e.visits as f64;
        assert!((q - 0.5).abs() < 1e-9,
            "fifty arrival must score the draw (Q=0.5), got Q={q} — reused mate-1 proof trumped the 50-move rule");
    }

    /// Solver-picker regression (2026-12-12): in both recorded mate endings
    /// Lily previously played a zero-visit move (Qa8 / Qd4) into mate-in-1
    /// after burning the hard sim cap (136,192 sims / 39 NN evals). With
    /// proven-loss skipping + mate distances, search proves every root
    /// move lost, terminates early, and picks the longest defense
    /// (Kh4 / Qe1, SF mate-in-3). Requires the local-only v3 net.
    #[test]
    fn solver_endings_pick_longest_mate_not_zero_visit_move() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v3.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        // Game 1 (…175849) before move 45: pre-fix c8a8 (Qa8), 0 visits.
        let mut ctx = EvalCtx::new(&net, 8192);
        let b: Board = "2Q5/p5p1/P1Pb4/7p/4p3/3k1p1K/5P2/2q5 w - - 0 45".parse().unwrap();
        let o = SearchCOptions { budget_nn: 2000, ..Default::default() };
        let (m, st) = search_c(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("h3h4")), "game1 ending must delay mate (Kh4), not play Qa8 blind");
        assert!(st.nn_evals < 200, "root proves early, no sim-cap burn; got nn={}", st.nn_evals);

        // Game 2 (…181949) before move 47: pre-fix c3d4 (Qd4), 0 visits.
        let mut ctx = EvalCtx::new(&net, 8192);
        let b2: Board = "6k1/1p3r2/p1p4p/8/1PP2p2/P1Q2P1K/5q2/8 w - - 0 47".parse().unwrap();
        let o2 = SearchCOptions { budget_nn: 400, ..Default::default() };
        let (m2, st2) = search_c(&mut ctx, None, &b2, &o2);
        assert_eq!(m2, Some(mv("c3e1")), "game2 ending must delay mate (Qe1), not play Qd4 blind");
        assert!(st2.nn_evals < 200, "root proves early, no sim-cap burn; got nn={}", st2.nn_evals);
    }

    /// Bug 6a: the persistent tree is reused when only the clocks differ
    /// (same placement/side/castling/effective EP) — pre-fix `Board==`
    /// discarded and rebuilt it.
    #[test]
    fn search_c_reuses_tree_across_clock_difference() {
        let Some(net) = load_lily_v2() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        let b0 = Board::default();
        let o = SearchCOptions { budget_nn: 200, ..Default::default() };
        let (m1, _) = search_c(&mut ctx, None, &b0, &o);
        assert!(m1.is_some());
        let nodes1 = ctx.c_tree.as_ref().unwrap().nodes.len();
        assert!(nodes1 > 20, "setup: first search should build a real tree, got {nodes1}");

        // Identical position, halfmove clock 0 -> 7 (fullmove differs too).
        let b1: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 7 9".parse().unwrap();
        assert!(b0.same_position(&b1));
        assert_ne!(b0, b1); // pre-fix identity would miss the reuse
        let o2 = SearchCOptions { budget_nn: 8, ..Default::default() };
        let (m2, _) = search_c(&mut ctx, None, &b1, &o2);
        assert!(m2.is_some());
        let nodes2 = ctx.c_tree.as_ref().unwrap().nodes.len();
        assert!(nodes2 >= nodes1,
            "tree must be reused across clock-only difference: {nodes1} -> {nodes2}");
    }

    /// Bug 6a (direct linking): `create_child_c` must link to an existing
    /// node for the same position reached with different clocks, instead
    /// of duplicating it (pre-fix `Board==` check).
    #[test]
    fn create_child_links_across_clock_difference() {
        let Some(net) = load_lily_v2() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        let b0 = Board::default();
        let mut tree = CTree::new(b0.clone());
        let opts = SearchCOptions::default();
        let mut stats = FastStats::default();
        expand_node_c(&mut ctx, &mut tree, 0, None, &opts, &mut stats);
        assert!(!tree.nodes[0].edges.is_empty(), "setup: root expanded");

        // Pre-insert a node for the first edge's child position, but with
        // different halfmove/fullmove clocks (played from an hm=7 start).
        let ei = 0usize;
        let mv = tree.nodes[0].edges[ei].mv;
        let b7: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 7 9".parse().unwrap();
        let variant = play(&b7, mv);
        let child_plain = play(&b0, mv);
        assert!(variant.same_position(&child_plain), "setup: same position, different clocks");
        assert_ne!(variant, child_plain, "setup: clocks must actually differ");
        let preset = tree.nodes.len();
        tree.nodes.push(NodeC::new(variant.clone()));
        tree.table.insert(crate::board::effective_ep_hash(&variant), preset);
        let len_before = tree.nodes.len();

        let ci = create_child_c(&mut tree, 0, ei);
        assert_eq!(ci, preset, "child must link to the pre-existing same-position node");
        assert_eq!(tree.nodes.len(), len_before, "linking must not duplicate the node");
    }

    #[test]
    fn see_signs() {
        // Free queen: Nxe5 wins the queen with no recapture available on e5
        // in this sparse test position.
        let b: Board = "4k3/8/8/4q3/8/5N2/8/4K3 w - - 0 1".parse().unwrap();
        assert!(is_capture(&b, mv("f3e5")));
        assert_eq!(see_approx_cp(&b, mv("f3e5")), 900);
        // Knight takes pawn defended by the d6 pawn: loses knight for pawn (-200).
        let b2: Board = "4k3/8/3p4/4p3/8/5N2/8/4K3 w - - 0 1".parse().unwrap();
        assert_eq!(see_approx_cp(&b2, mv("f3e5")), 100 - 300);
    }

    #[test]
    fn cache_hit_skips_forward() {
        let Some(net) = load_net_if_present() else { return };
        let mut ctx = EvalCtx::new(&net, 8192);
        let b = Board::default();
        let legal = legal_moves(&b);
        let e1 = ctx.eval_one(&b, &legal);
        assert_eq!(ctx.nn_evals, 1);
        let e2 = ctx.eval_one(&b, &legal);
        assert_eq!(ctx.nn_evals, 1, "second eval must be a cache hit");
        assert_eq!(ctx.cache_hits, 1);
        assert!((e1.wp - e2.wp).abs() < 1e-6);
        assert_eq!(e1.logits, e2.logits);
    }

    #[test]
    fn searches_return_legal_within_budget() {
        let Some(net) = load_net_if_present() else { return };
        let b = Board::default();
        let legal = legal_moves(&b);
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_a(&mut ctx, None, &b, &SearchAOptions::default());
        assert!(legal.contains(&m.unwrap()), "search A illegal move");
        assert!(st.nn_evals <= 1 + 3 + 9, "search A evals {}", st.nn_evals);
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_b(&mut ctx, None, &b, &SearchBOptions::default());
        assert!(legal.contains(&m.unwrap()), "search B illegal move");
        assert!(st.nn_evals <= 16, "search B evals {}", st.nn_evals);
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = searchless_move(&mut ctx, None, &b);
        assert!(legal.contains(&m.unwrap()));
        assert_eq!(st.nn_evals, 1);
    }

    #[test]
    fn searches_find_mate_with_zero_evals() {
        let Some(net) = load_net_if_present() else { return };
        let b: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_a(&mut ctx, None, &b, &SearchAOptions::default());
        assert_eq!(m, Some(mv("h5f7")));
        assert_eq!(st.nn_evals, 0);
        assert!(st.mate_move);
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_b(&mut ctx, None, &b, &SearchBOptions::default());
        assert_eq!(m, Some(mv("h5f7")));
        assert_eq!(st.nn_evals, 0);
    }

    #[test]
    fn search_ab_legal_and_mate() {
        let Some(net) = load_net_if_present() else { return };
        let b = Board::default();
        let legal = legal_moves(&b);
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_ab(&mut ctx, None, &b, &SearchABOptions::default());
        assert!(legal.contains(&m.unwrap()), "search AB illegal move");
        assert!(st.nn_evals <= 24, "search AB evals {}", st.nn_evals);
        // Mate-in-1 short-circuits before any NN eval.
        let b2: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m, st) = search_ab(&mut ctx, None, &b2, &SearchABOptions::default());
        assert_eq!(m, Some(mv("h5f7")));
        assert_eq!(st.nn_evals, 0);
    }

    #[test]
    fn search_ab2_legal_within_budget() {
        let Some(net) = load_net_if_present() else { return };
        // Startpos has a tight anchored top-2 (e4/d4/Nf3), so escalation is
        // legitimate there; assert legality + budget only. Gate efficacy
        // (avg NN/move) is measured on tactics/matches, not here.
        let b = Board::default();
        let legal = legal_moves(&b);
        let mut ctx = EvalCtx::new(&net, 8192);
        let mut o = SearchABOptions::default();
        o.tight_gate = true;
        let (m, st) = search_ab(&mut ctx, None, &b, &o);
        assert!(legal.contains(&m.unwrap()));
        assert!(st.nn_evals <= 24, "ab2 startpos evals {}", st.nn_evals);
    }

    #[test]
    fn search_c_legal_budget_mate_and_reuse() {
        let Some(net) = load_net_if_present() else { return };
        let b = Board::default();
        let legal = legal_moves(&b);
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 32, ..Default::default() };
        let (m, st) = search_c(&mut ctx, None, &b, &o);
        let m = m.unwrap();
        assert!(legal.contains(&m), "search C illegal move");
        assert!(st.nn_evals <= 32, "search C evals {}", st.nn_evals);
        assert!(st.expansions > 0);
        let nodes_after_first = ctx.c_tree.as_ref().unwrap().nodes.len();
        assert!(nodes_after_first > 1);

        // Subtree reuse: play our move + a reply, search again. The tree
        // must be re-rooted (not rebuilt): the arena only grows, and the
        // stored root hash matches the new board.
        let b1 = play(&b, m);
        let reply = legal_moves(&b1)[0];
        let b2 = play(&b1, reply);
        let legal2 = legal_moves(&b2);
        let ev_before = ctx.nn_evals;
        let (m2, st2) = search_c(&mut ctx, None, &b2, &o);
        assert!(legal2.contains(&m2.unwrap()), "search C reuse illegal move");
        assert!(ctx.nn_evals - ev_before <= 32);
        let tree = ctx.c_tree.as_ref().unwrap();
        assert!(tree.nodes.len() >= nodes_after_first, "tree was rebuilt, not reused");
        assert_eq!(tree.nodes[tree.root].hash, crate::board::effective_ep_hash(&b2));

        // Mate-in-1 short-circuits at the root before any NN eval.
        let b3: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m3, st3) = search_c(&mut ctx, None, &b3, &o);
        assert_eq!(m3, Some(mv("h5f7")));
        assert_eq!(st3.nn_evals, 0);
    }

    #[test]
    fn ctree_pv_line_and_info_string() {
        let Some(net) = load_net_if_present() else { return };
        let b = Board::default();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 200, ..Default::default() };
        let (m, _st) = search_c(&mut ctx, None, &b, &o);
        let tree = ctx.c_tree.as_ref().unwrap();
        let pv = tree.pv_line();
        assert!(!pv.is_empty(), "expanded tree should have a PV");
        assert_eq!(pv.len(), tree.pv_depth(), "pv_line/pv_depth disagree: {pv:?}");
        assert!(tree.root_edge(m.unwrap()).is_some());
        let line = tree.info_string(m, 200, 500.0, 7, 150);
        assert!(line.starts_with("info depth "), "{line}");
        assert!(line.contains(" score cp ") && line.contains(" pv "), "{line}");
        assert!(line.contains("lily_sims 150") && line.contains("lily_q "), "{line}");
        assert_eq!(CTree::wp_to_cp(0.5), 0);
        assert!(CTree::wp_to_cp(0.9) > 800);
        assert!(CTree::wp_to_cp(0.1) < -800);
    }

    #[test]
    fn pv_traversal_stops_at_dag_cycle() {
        // Knight-shuffle cycle 0->1->2->3->0 via transposition linking:
        // pv_depth/pv_line must stop before revisiting the root instead of
        // looping to the 512 cap (observed live: depth 513, PV repeating
        // Bf8+/Bh6 shuffles, 2026-12-11 game vs Stockfish).
        let b0 = Board::default();
        let b1 = play(&b0, mv("g1f3"));
        let b2 = play(&b1, mv("g8f6"));
        let b3 = play(&b2, mv("f3g1"));
        let mk_edge = |parent: &Board, m: Move, child: usize, visits: u32| EdgeC { in_flight: 0,
            mv: m, prior: 1.0, q_init: None, visits, w: 0.0, w2: 0.0,
            child: Some(child), rank: 0,
            child_hash: crate::board::effective_ep_hash(&play(parent, m)), tactical: false,
        };
        let mut nodes: Vec<NodeC> = [b0.clone(), b1.clone(), b2.clone(), b3]
            .iter().cloned().map(NodeC::new).collect();
        nodes[0].expanded = true;
        nodes[0].edges = vec![mk_edge(&b0, mv("g1f3"), 1, 10)];
        nodes[1].expanded = true;
        nodes[1].edges = vec![mk_edge(&b1, mv("g8f6"), 2, 10)];
        nodes[2].expanded = true;
        // b3 is the position after f3g1; play() back to startpos-equivalent
        // is f6g8 from b3, linking to node 0.
        let b3b = play(&b2, mv("f3g1"));
        nodes[2].edges = vec![mk_edge(&b2, mv("f3g1"), 3, 10)];
        nodes[3].expanded = true;
        nodes[3].edges = vec![mk_edge(&b3b, mv("f6g8"), 0, 10)];
        let tree = CTree { nodes, table: Default::default(), root: 0 };
        assert_eq!(tree.pv_line(), vec!["g1f3", "g8f6", "f3g1"]);
        assert_eq!(tree.pv_depth(), 3);
    }

    #[test]
    fn recursive_backup_softmax_promotes_best_child() {
        // Synthetic: root (White) with two visited edges to children whose
        // current backed values (Black stm) are 0.9 (good for Black ⇒ bad
        // for White) and 0.4. β=0 (recursive visit-mean) ⇒ Q ≈ (0.5 +
        // 20·mean(0.1, 0.6))/21 ≈ 0.357. β=6 weights the better-for-White
        // child ~e³ higher per visit ⇒ Q rises toward its 0.6. Also checks
        // edge_q_c reads the child's current q_backed, not the frozen mean.
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&b);
        let b_child = b.clone();
        let mk_child = |q: f32| {
            let mut n = NodeC::new(b_child.clone());
            n.eval_wp = Some(q);
            n.q_backed = q;
            n.q_backed_valid = true;
            n
        };
        let mut root = NodeC::new(b.clone());
        root.expanded = true;
        root.eval_wp = Some(0.5);
        root.edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.5, q_init: None, visits: 10, w: 9.0, w2: 8.1, child: Some(1), rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.5, q_init: None, visits: 10, w: 4.0, w2: 1.6, child: Some(2), rank: 1, child_hash: 2, tactical: false },
        ];
        let mut tree = CTree::new(b);
        tree.nodes[0] = root;
        tree.nodes.push(mk_child(0.9));
        tree.nodes.push(mk_child(0.4));
        let opts0 = SearchCOptions { recursive_backup: true, backup_beta: 0.0, ..Default::default() };
        recompute_q_backed_c(&mut tree, 0, &opts0);
        let q0 = tree.nodes[0].q_backed;
        assert!((q0 - 0.357).abs() < 0.01, "beta0 q={q0}");
        // Frozen-mean edge Q for edge0 would be 0.9; recursive reads child.
        let e0 = &tree.nodes[0].edges[0];
        let eq = edge_q_c(&tree, e0, 0.0, &opts0);
        assert!((eq - 0.1).abs() < 1e-6, "edge_q recursive={eq}");
        let opts6 = SearchCOptions { recursive_backup: true, backup_beta: 6.0, ..Default::default() };
        recompute_q_backed_c(&mut tree, 0, &opts6);
        let q6 = tree.nodes[0].q_backed;
        assert!(q6 > q0 + 0.1, "beta6 q={q6} should exceed beta0 {q0}");
        assert!(q6 < 0.6, "beta6 q={q6} still blended with raw 0.5");
        // With recursive off (explicit; the shipped default is now on),
        // edge_q falls back to the frozen mean.
        let off = SearchCOptions { recursive_backup: false, ..Default::default() };
        let e0 = &tree.nodes[0].edges[0];
        assert!((edge_q_c(&tree, e0, 0.0, &off) - 0.9).abs() < 1e-6);
    }

    #[test]
    fn recursive_backup_ramp_gates_low_visit_spikes_at_opp_nodes() {
        // Ramp mode (#2): opponent node (White stm under a Black-stm root)
        // with a 1-visit best-for-mover edge (v=0.9) and a 20-visit edge
        // (v=0.4). Global beta6 lets the 1-visit spike dominate
        // (q≈0.64); the ramp gives it beta_e=0 and LCB-shrinks the
        // 20-visit edge ⇒ q≈0.45. At an own-stm node the ramp must not
        // apply at all (beta0 mean unchanged).
        let bw: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let bb: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&bw);
        let mk_child = |q: f32| {
            let mut n = NodeC::new(bw.clone());
            n.eval_wp = Some(q);
            n.q_backed = q;
            n.q_backed_valid = true;
            n
        };
        let mk_opp_tree = || {
            let mut opp = NodeC::new(bw.clone());
            opp.expanded = true;
            opp.eval_wp = Some(0.5);
            opp.edges = vec![
                EdgeC { in_flight: 0, mv: legal[0], prior: 0.5, q_init: None, visits: 1, w: 0.9, w2: 0.81, child: Some(2), rank: 0, child_hash: 2, tactical: false },
                EdgeC { in_flight: 0, mv: legal[1], prior: 0.5, q_init: None, visits: 20, w: 8.0, w2: 3.2, child: Some(3), rank: 1, child_hash: 3, tactical: false },
            ];
            let mut tree = CTree::new(bb.clone());
            tree.nodes[0] = NodeC::new(bb.clone());
            tree.nodes.push(opp);
            tree.nodes.push(mk_child(0.1)); // edge value for opp stm: 1-0.1 = 0.9
            tree.nodes.push(mk_child(0.6)); // 1-0.6 = 0.4
            tree
        };
        let mut tree = mk_opp_tree();
        let opts6 = SearchCOptions { recursive_backup: true, backup_beta: 6.0, ..Default::default() };
        recompute_q_backed_c(&mut tree, 1, &opts6);
        let q6 = tree.nodes[1].q_backed;
        assert!(q6 > 0.58, "global beta6 spike leverage: q={q6}");
        let mut tree = mk_opp_tree();
        let ramp = SearchCOptions { recursive_backup: true, backup_beta: 0.0, backup_beta_ramp: 6.0, backup_conf_k: 0.5, ..Default::default() };
        recompute_q_backed_c(&mut tree, 1, &ramp);
        let qr = tree.nodes[1].q_backed;
        assert!(qr < q6 - 0.1, "ramp must deny the 1-visit spike: ramp={qr} beta6={q6}");
        assert!(qr > 0.40, "ramp still visit-means: q={qr}");
        // Own-stm node (root stm == node stm): ramp inert, beta0 result.
        let mut tree2 = CTree::new(bw.clone());
        let mut root = NodeC::new(bw.clone());
        root.expanded = true;
        root.eval_wp = Some(0.5);
        root.edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.5, q_init: None, visits: 10, w: 9.0, w2: 8.1, child: Some(1), rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.5, q_init: None, visits: 10, w: 4.0, w2: 1.6, child: Some(2), rank: 1, child_hash: 2, tactical: false },
        ];
        tree2.nodes[0] = root;
        tree2.nodes.push(mk_child(0.9));
        tree2.nodes.push(mk_child(0.4));
        recompute_q_backed_c(&mut tree2, 0, &ramp);
        let qo = tree2.nodes[0].q_backed;
        assert!((qo - 0.357).abs() < 0.01, "ramp inert at own node: q={qo}");
    }

    #[test]
    fn persistent_q_init_and_err_raw_weight() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&b);
        let mut tree = CTree::new(b.clone());
        let mut child = NodeC::new(b.clone());
        child.eval_wp = Some(0.9); // parent-stm backed = 0.1
        child.q_backed = 0.9;
        child.q_backed_valid = true;
        let mut root = NodeC::new(b);
        root.expanded = true;
        root.eval_wp = Some(0.8);
        root.err_hat = 0.5;
        root.edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.5, q_init: Some(0.7), visits: 1, w: 0.1, w2: 0.01, child: Some(1), rank: 0, child_hash: 1, tactical: false },
        ];
        tree.nodes[0] = root;
        tree.nodes.push(child);
        let base = SearchCOptions::default();
        assert!((edge_q_c(&tree, &tree.nodes[0].edges[0], 0.0, &base) - 0.1).abs() < 1e-6);
        let pers = SearchCOptions { q_init_weight: 2.0, ..Default::default() };
        // (1*0.1 + 2*0.7) / 3 = 0.5
        assert!((edge_q_c(&tree, &tree.nodes[0].edges[0], 0.0, &pers) - 0.5).abs() < 1e-6);
        // Solver proof must override q_init pseudo-visits.
        tree.nodes[1].solver = SolverC::Win(1);
        assert!((edge_q_c(&tree, &tree.nodes[0].edges[0], 0.0, &pers) - 0.0).abs() < 1e-6);
        tree.nodes[1].solver = SolverC::Unknown;
        // err_hat raw weighting: v_raw=0.8, err=0.5, gamma=12 => w_raw = 1/(1+12*0.25) = 0.25
        // q = (0.25*0.8 + 1*0.1) / 1.25 = 0.3/1.25 = 0.24 vs base (0.8+0.1)/2 = 0.45
        recompute_q_backed_c(&mut tree, 0, &base);
        let q_base = tree.nodes[0].q_backed;
        let err_opt = SearchCOptions { raw_err_gamma: 12.0, ..Default::default() };
        recompute_q_backed_c(&mut tree, 0, &err_opt);
        let q_err = tree.nodes[0].q_backed;
        assert!((q_base - 0.45).abs() < 1e-6, "base={q_base}");
        assert!((q_err - 0.24).abs() < 1e-6, "err={q_err}");
    }

    #[test]
    fn mate_oracle_c_detects_mate2_and_respects_hm_guard() {
        // Forced mate-in-2 (checks only, quiet first check): 1.Ra8+ Kh7 2.Rh1#
        let b2: Board = "7k/5p2/5K2/8/8/8/R7/5R2 w - - 0 1".parse().unwrap();
        let off = SearchCOptions { use_mate2: false, ..Default::default() };
        assert_eq!(mate_oracle_c(&b2, None, &off).0, None);
        let on = SearchCOptions { use_mate2: true, mate2_cap: 256, ..Default::default() };
        assert_eq!(mate_oracle_c(&b2, None, &on).0, Some(3));
        // Halfmove clock 98: intervening quiet check reaches 99, evasion reaches 100 (draw) -> must not claim mate2.
        let b98: Board = "7k/5p2/5K2/8/8/8/R7/5R2 w - - 98 1".parse().unwrap();
        assert_eq!(mate_oracle_c(&b98, None, &on).0, None);
        // Mate-in-1 still detected as 1 ply even with use_mate2 on.
        let b1: Board = "6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1".parse().unwrap();
        assert_eq!(mate_oracle_c(&b1, None, &on).0, Some(1));
    }

    #[test]
    fn gumbel_root_halving_promotes_higher_q_candidate() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&b);
        let mut tree = CTree::new(b);
        tree.nodes[0].expanded = true;
        tree.nodes[0].eval_wp = Some(0.5);
        // 4 root edges with descending priors, but edge 2 has much better backed Q (0.75 vs 0.45).
        tree.nodes[0].edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.40, q_init: None, visits: 10, w: 4.5, w2: 2.0, child: None, rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.30, q_init: None, visits: 10, w: 4.6, w2: 2.1, child: None, rank: 1, child_hash: 2, tactical: false },
            EdgeC { in_flight: 0, mv: legal[2], prior: 0.20, q_init: None, visits: 10, w: 7.5, w2: 5.6, child: None, rank: 2, child_hash: 3, tactical: false },
            EdgeC { in_flight: 0, mv: legal[3], prior: 0.10, q_init: None, visits: 10, w: 4.0, w2: 1.6, child: None, rank: 3, child_hash: 4, tactical: false },
        ];
        let opts = SearchCOptions { gumbel_k: 4, gumbel_cscale: 0.5, ..Default::default() };
        let mut g = GumbelRoot::init(&tree, 0, &opts).unwrap();
        assert_eq!(g.rounds, 2);
        // At 50% of budget (200/400), round advances and halves 4 -> 2, keeping legal[2] (highest Q) and legal[1].
        g.maybe_advance_round(&tree, 0, 200, 400, &opts);
        assert_eq!(g.survivors.len(), 2);
        assert!(g.survivors.contains(&2));
        assert_eq!(g.pick_final_move(&tree, 0, &opts), Some(legal[2]));
    }

    #[test]
    fn smart_clock_early_stop_and_extensions() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&b);
        let mut tree = CTree::new(b);
        tree.nodes[0].expanded = true;
        tree.nodes[0].eval_wp = Some(0.5);
        tree.nodes[0].err_hat = 0.05;
        // Edge 0 dominates (90/100 visits, Q=0.65 vs 0.45).
        tree.nodes[0].edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.7, q_init: None, visits: 90, w: 58.5, w2: 38.0, child: None, rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.3, q_init: None, visits: 10, w: 4.5, w2: 2.0, child: None, rank: 1, child_hash: 2, tactical: false },
        ];
        let opts = SearchCOptions { recursive_backup: false, ..Default::default() };
        let t0 = std::time::Instant::now();
        let soft = t0 + std::time::Duration::from_millis(920);
        let mut sc = SmartClockTracker::new(t0, 1000, soft, Some(0.64));
        // At 25%, records early_leader and does not stop.
        assert!(!sc.should_stop_at(t0 + std::time::Duration::from_millis(260), &tree, 0, None, &opts));
        assert_eq!(sc.early_leader, Some(legal[0]));
        // At 46%, dominant & stable & low err -> stops early.
        assert!(sc.should_stop_at(t0 + std::time::Duration::from_millis(460), &tree, 0, None, &opts));

        // Close race (<0.03 margin) alone should NOT extend at soft deadline (no flip, no falling eval).
        tree.nodes[0].edges[1].w = 6.3; // Q=0.63 vs 0.65 (diff 0.02 < 0.03)
        let mut sc2 = SmartClockTracker::new(t0, 1000, soft, Some(0.64));
        assert!(sc2.should_stop_at(soft + std::time::Duration::from_millis(5), &tree, 0, None, &opts));
        assert!(!sc2.extended);

        // Late flip after 50% checkpoint -> extends at soft deadline.
        let mut sc2b = SmartClockTracker::new(t0, 1000, soft, Some(0.64));
        assert!(!sc2b.should_stop_at(t0 + std::time::Duration::from_millis(520), &tree, 0, None, &opts));
        tree.nodes[0].edges[1].w = 75.0; tree.nodes[0].edges[1].visits = 100; // Q=0.75, legal[1] takes over
        assert!(!sc2b.should_stop_at(t0 + std::time::Duration::from_millis(600), &tree, 0, None, &opts));
        assert!(sc2b.flipped_late);
        assert!(!sc2b.should_stop_at(soft + std::time::Duration::from_millis(5), &tree, 0, None, &opts));
        assert!(sc2b.extended);

        // Wide margin (0.20) + stable + no eval drop at soft deadline -> stops.
        tree.nodes[0].edges[1].w = 4.5;
        let mut sc3 = SmartClockTracker::new(t0, 1000, soft, Some(0.64));
        assert!(sc3.should_stop_at(soft + std::time::Duration::from_millis(5), &tree, 0, None, &opts));

        // Falling eval (>0.04 drop from prev_q=0.72 to 0.65) -> extends.
        let mut sc4 = SmartClockTracker::new(t0, 1000, soft, Some(0.72));
        assert!(!sc4.should_stop_at(soft + std::time::Duration::from_millis(5), &tree, 0, None, &opts));
        assert!(sc4.extended);
    }

    #[test]
    fn cheap_pv_flags_exhibits_b_and_c() {
        // Damped-PST probe at injection cap: B margin >100cp vs Re6 with
        // Be6 best; C margin >150cp with the SF refutation as PV prefix.
        let bb: Board = "5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31".parse().unwrap();
        let (best, bcp, ccp, depth, pv) = cheap_ab_root_pv(&bb, mv("e1e6"), 200_000, 25).unwrap();
        assert_eq!(best, mv("d5e6"));
        assert!(bcp - ccp > 100, "B margin {}cp", bcp - ccp);
        assert!(depth >= 5);
        assert_eq!(pv[0], mv("e1e6"));
        assert!(pv.len() >= 4);
        let bc: Board = "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20".parse().unwrap();
        let (best, bcp, ccp, depth, pv) = cheap_ab_root_pv(&bc, mv("d5f6"), 200_000, 25).unwrap();
        assert_eq!(best, mv("d1e1"));
        assert!(bcp - ccp > 150, "C margin {}cp", bcp - ccp);
        assert!(depth >= 5);
        assert_eq!(pv[..4], [mv("d5f6"), mv("g7f6"), mv("g5f6"), mv("d7g4")]);
    }

    #[test]
    fn cheap_pv_diagnostic() {
        // Margin/PV probe for the PV-injection verifier (§15): damped-PST
        // cheap AB on Exhibits A/B/C at injection-sized caps.
        let cases: [(&str, &str, &str); 3] = [
            ("A_b4", "8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30", "b2b4"),
            ("B_Re6", "5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31", "e1e6"),
            ("C_nf6", "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20", "d5f6"),
        ];
        for (label, fen, chosen) in cases {
            let b: Board = fen.parse().unwrap();
            for (cap, pst) in [(100_000u64, 25i32), (200_000, 25), (100_000, 100), (200_000, 100), (1_000_000, 25)] {
                let t0 = std::time::Instant::now();
                let r = cheap_ab_root_pv(&b, mv(chosen), cap, pst);
                match r {
                    Some((best, bcp, ccp, depth, pv)) => eprintln!(
                        "{label} cap={cap} pst={pst}: best={best} best_cp={bcp} chosen_cp={ccp} margin={} depth={depth} pv={:?} in {:.2}s",
                        bcp - ccp, pv, t0.elapsed().as_secs_f64()),
                    None => eprintln!("{label} cap={cap} pst={pst}: NO VERDICT in {:.2}s", t0.elapsed().as_secs_f64()),
                }
            }
        }
    }

    #[test]
    fn mode_d_avoids_exhibit_blunders() {
        // Mode D v1 (student AB + root PAWN ordering): on the three
        // 2026-12-11 exhibits the student search must not pick the game
        // blunder. A: cheap best is h5 (b4 margin small but positive at
        // every depth probed). B: Re6 is heavily punished by the student
        // search (Be6/Be4 both avoid it; SF ranks Be6 first, Be4 third).
        // C (v3 net here; the v2 regression is covered by construction of
        // the same search): Rxe1 over the Nf6+ sac.
        let Some(net) = load_net_if_present() else { return };
        let cases: [(&str, &[&str]); 3] = [
            ("8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30", &["h4h5"]),
            ("5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31", &["d5e6", "d5e4"]),
            ("r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20", &["d1e1"]),
        ];
        for (fen, ok_moves) in cases {
            let b: Board = fen.parse().unwrap();
            let mut ctx = EvalCtx::new(&net, 8192);
            let o = SearchDOptions { node_cap: 300_000, ..Default::default() };
            let (m, st) = search_d(&mut ctx, None, &b, &o);
            let m = m.expect("mode d returns a move");
            assert!(ok_moves.iter().any(|&s| mv(s) == m),
                "fen {fen}: mode d picked {m}, expected one of {ok_moves:?} (depth {}, nodes {})",
                st.d_depth, st.d_nodes);
            assert!(st.d_depth >= 5, "mode d depth {} < 5 on {fen}", st.d_depth);
        }
    }

    #[test]
    fn mode_d_student_net_path() {
        // Student seam: ctx net as Tier-1 eval (the mini-PAWN drop-in
        // path). With a full PAWN net as student the search is node-capped
        // tiny (each node is a real forward), but must still find the
        // hanging queen from value alone.
        let Some(net) = load_net_if_present() else { return };
        let b: Board = "4q2k/8/8/8/8/8/8/4Q2K w - - 0 1".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchDOptions { node_cap: 300, use_ctx_net_as_student: true, ..Default::default() };
        let (m, _) = search_d(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("e1e8")));
    }

    #[test]
    fn mode_d_respects_root_allow_and_tiny_cap() {
        let Some(net) = load_net_if_present() else { return };
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchDOptions { node_cap: 50_000, root_allow: Some(vec![mv("e2e4")]), ..Default::default() };
        let (m, _) = search_d(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("e2e4")));
        // Tiny cap: no iteration completes -> fallback (root PAWN order)
        // must still be a legal move.
        let o = SearchDOptions { node_cap: 10, ..Default::default() };
        let (m, _) = search_d(&mut ctx, None, &b, &o);
        assert!(legal_moves(&b).contains(&m.expect("fallback move")));
    }

    #[test]
    fn mode_d_wins_hanging_queen() {
        let Some(net) = load_net_if_present() else { return };
        // White Qe1 can capture the undefended black queen on e8.
        let b: Board = "4q2k/8/8/8/8/8/8/4Q2K w - - 0 1".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchDOptions { node_cap: 50_000, ..Default::default() };
        let (m, _) = search_d(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("e1e8")));
    }

    #[test]
    fn cheap_ab_root_picks_h5_over_b4() {
        // 2026-12-11 SF-game position before 59.b4 (White to move): the
        // cheap material AB's best move is h5, and it scores the game's
        // blunder b4 lower — but only by ~10-20cp even at depth 12
        // (measured: the pawn fall is beyond its horizon), so the veto
        // margin (200cp) correctly does NOT fire here.
        let b: Board = "8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30".parse().unwrap();
        let (best, best_cp, chosen_cp, depth) = cheap_ab_root(&b, mv("b2b4"), 200_000).unwrap();
        assert_eq!(best, mv("h4h5"));
        assert!(best_cp > chosen_cp, "cheap scores: best {best_cp} chosen {chosen_cp}");
        assert!(depth >= 6, "cheap depth {depth}");
    }

    #[test]
    fn root_floor_guarantees_top_prior_visits() {
        let Some(net) = load_net_if_present() else { return };
        let b: Board = "8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 2000, root_floor_topk: 6, ..Default::default() };
        let _ = search_c(&mut ctx, None, &b, &o);
        let tree = ctx.c_tree.as_ref().unwrap();
        let root_node = &tree.nodes[tree.root];
        let mut idx: Vec<usize> = (0..root_node.edges.len()).collect();
        idx.sort_by(|&a, &bb| cmp_f32(root_node.edges[bb].prior, root_node.edges[a].prior));
        let target = ((2000usize / 20).clamp(8, 4000)) as u32;
        for &i in idx.iter().take(6) {
            assert!(root_node.edges[i].visits >= target,
                "top-prior root edge {} visits {} < floor {target}",
                root_node.edges[i].mv, root_node.edges[i].visits);
        }
    }

    #[test]
    fn sfhead_signal_diagnostic() {
        // Does the v3 SF-bins head (v_anchor, trained on SF values) rank the
        // correct root moves above the blunders where wp (WDL head) does not?
        let net = match crate::pawn_net::Model::load("nets/lily_v3.bin") {
            Ok(crate::pawn_net::Model::Pawn(pn)) => pn,
            _ => return,
        };
        let cases: [(&str, &str, &[&str]); 3] = [
            ("b4-pos", "8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30",
             &["b2b4", "h4h5", "g3g4", "d2e3", "g1h2"]),
            ("Re6-pos", "5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31",
             &["e1e6", "d5e6", "d5e4", "c4c5"]),
            ("nf6-pos", "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20",
             &["d5f6", "d1e1"]),
        ];
        for (label, fen, cands) in cases {
            let board: Board = fen.parse().unwrap();
            let legal = legal_moves(&board);
            let root_fwd = &net.forward_batch_seq(std::slice::from_ref(&board))[0];
            let q_wps = net.legal_q_wps(root_fwd, &board, &legal);
            eprintln!("== {label} root: wp={:.3} v_anchor={:.3} err={:.3}", root_fwd.wp, root_fwd.v_anchor, root_fwd.err_hat);
            for u in cands {
                let m = mv(u);
                let child = play(&board, m);
                let f = &net.forward_batch_seq(std::slice::from_ref(&child))[0];
                let q = q_wps.as_ref()
                    .and_then(|qs| legal.iter().position(|&lm| lm == m).map(|i| qs[i]));
                // child stm is Black: flip to White perspective
                eprintln!("  {u:6} child_wp_white={:.3} child_sf_logit_white={:+.3} err={:.3} dueling_q={:?}",
                    1.0 - f.wp, -f.v_anchor, f.err_hat, q.map(|x| format!("{x:.3}")));
            }
        }
    }

    #[test]
    fn exhibit_b_probe_diagnostic() {
        // Exhibit B line probe: static wp/SF-logit/dueling + cheap AB verdict
        // on the pre-Re6 position (game 2, 2026-12-11).
        let net = match crate::pawn_net::Model::load("nets/lily_v3.bin") {
            Ok(crate::pawn_net::Model::Pawn(pn)) => pn,
            _ => return,
        };
        let line = ["e1e6", "a6a1", "g1g2", "g8f5"];
        // SANs: Re6 Qa1+ Kg2 Nf5 — UCI: e1e6, f6a1 (queen f6->a1), g1g2, g8f5? knight from g8? use parsed below
        let mut board: Board = "5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31".parse().unwrap();
        let show = |board: &Board, label: &str, net: &PawnNet| {
            let legal = legal_moves(board);
            let fwd = &net.forward_batch_seq(std::slice::from_ref(board))[0];
            let logits = net.legal_logits(fwd, board, &legal);
            let probs = softmax(&logits);
            let mut rows: Vec<(usize, f32)> = (0..legal.len()).map(|i| (i, probs[i])).collect();
            rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let top: Vec<String> = rows.iter().take(4)
                .map(|&(i, p)| format!("{}:{p:.3}", cozy_chess::util::display_uci_move(board, legal[i]))).collect();
            eprintln!("{label}: stm_wp={:.3} sf_logit={:+.3} err={:.3} top_policy={}", fwd.wp, fwd.v_anchor, fwd.err_hat, top.join(" "));
        };
        show(&board, "before Re6 (W)", &net);
        // Re6
        board = play(&board, mv("e1e6"));
        show(&board, "after Re6 (B)", &net);
        // Qa1+ : queen f6 -> a1
        let qmv = legal_moves(&board).into_iter()
            .find(|&m| cozy_chess::util::display_uci_move(&board, m).to_string() == "f6a1").unwrap();
        board = play(&board, qmv);
        show(&board, "after Qa1+ (W)", &net);
        // Kg2
        board = play(&board, mv("g1g2"));
        show(&board, "after Kg2 (B)", &net);
        // Nf5: knight from d6? black knight d6->f5 (g8 is rook f8? board: rook f8, king g8, knight d6)
        let nmv = legal_moves(&board).into_iter()
            .find(|&m| cozy_chess::util::display_uci_move(&board, m).to_string() == "d6f5").unwrap();
        board = play(&board, nmv);
        show(&board, "after Nf5 (W)", &net);
        let _ = line;
        // Cheap AB verdict on the pre-Re6 position, chosen = Re6
        let b0: Board = "5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31".parse().unwrap();
        for cap in [200_000u64, 1_000_000, 3_000_000] {
            let t0 = std::time::Instant::now();
            let r = cheap_ab_root(&b0, mv("e1e6"), cap);
            eprintln!("cheap_ab_root(Re6, cap={cap}) = {r:?} in {:.2}s", t0.elapsed().as_secs_f64());
        }
    }

    /// Regression marker (KNOWN FAILURE as of 2026-12-10): lily_v2 +
    /// Mode C picks the losing knight sac d5f6 (20.Nf6+) instead of
    /// Rxe1 — policy prior 0.69 on the sac, leaf values blind to the
    /// ...Bg4 interposition refutation. Stockfish plays d1e1 (+116cp).
    /// See regression/nf6-sac-blindness.md. Un-ignore when fixed.
    #[test]
    #[ignore = "known blindness: 20.Nf6+ sac chosen over Rxe1 (see regression/nf6-sac-blindness.md)"]
    fn regression_nf6_sac_blindness() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let b: Board = "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let o = SearchCOptions { budget_nn: 400, ..Default::default() };
        let (m, _st) = search_c(&mut ctx, None, &b, &o);
        assert_eq!(m, Some(mv("d1e1")), "expected Rxe1 recapture, not the Nf6+ sac");
    }

    #[test]
    fn pessimistic_q_fpu_penalizes_blunder_edges() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let mut tree = CTree::new(b.clone());
        let legal = legal_moves(&b);
        let mut node = NodeC::new(b);
        node.expanded = true;
        node.eval_wp = Some(0.55);
        node.visits = 10;
        node.value_sum = 5.5;
        node.edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.40, q_init: Some(0.55), visits: 9, w: 4.95, w2: 2.7225, child: None, rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.30, q_init: Some(0.05), visits: 0, w: 0.0, w2: 0.0, child: None, rank: 1, child_hash: 2, tactical: false },
            EdgeC { in_flight: 0, mv: legal[2], prior: 0.25, q_init: Some(0.54), visits: 0, w: 0.0, w2: 0.0, child: None, rank: 2, child_hash: 3, tactical: false },
        ];
        tree.nodes[0] = node;
        let opts_on = SearchCOptions { use_q_fpu: true, ..Default::default() };
        // Edge 1 has higher prior (0.30 vs 0.25) but terrible q_init=0.05 -> pessimistic Q-FPU picks edge 2.
        assert_eq!(select_edge_c(&tree, 0, &opts_on, &[], 0, 0), 2);
        // With use_q_fpu=false, uniform FPU picks higher-prior edge 1.
        let opts_off = SearchCOptions { use_q_fpu: false, ..Default::default() };
        assert_eq!(select_edge_c(&tree, 0, &opts_off, &[], 0, 0), 1);
    }

    #[test]
    fn ctree_effective_ep_prevents_aliasing_and_false_cycle() {
        // Position after 1.e4 e6 2.e5 d5: White has a legal EP capture e5xd6.
        // Same placement/side/castling with no EP square must NOT alias it in CTree.
        let ep_board: Board = "rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3".parse().unwrap();
        let no_ep: Board = "rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3".parse().unwrap();
        assert!(!ep_board.same_position(&no_ep));
        assert_ne!(
            crate::board::effective_ep_hash(&ep_board),
            crate::board::effective_ep_hash(&no_ep),
            "legal EP capture position must get distinct CTree hash"
        );
        // Double push with no adjacent enemy pawn (1.e4): uncapturable EP still links.
        let e4_ep: Board = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1".parse().unwrap();
        let e4_no: Board = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".parse().unwrap();
        assert!(e4_ep.same_position(&e4_no));
        assert_eq!(
            crate::board::effective_ep_hash(&e4_ep),
            crate::board::effective_ep_hash(&e4_no),
        );
    }

    #[test]
    fn decay_subtree_visits_decays_dag_and_handles_cycle() {
        let b0 = Board::default();
        let b1 = play(&b0, mv("e2e4"));
        let b2 = play(&b1, mv("e7e5"));
        let mut tree = CTree::new(b0.clone());
        let e0 = EdgeC { in_flight: 0,
            mv: mv("e2e4"), prior: 0.5, q_init: None, visits: 20, w: 12.0, w2: 7.2,
            child: Some(1), rank: 0, child_hash: crate::board::effective_ep_hash(&b1), tactical: false,
        };
        let e1 = EdgeC { in_flight: 0,
            mv: mv("e7e5"), prior: 0.5, q_init: None, visits: 12, w: 4.8, w2: 1.92,
            child: Some(2), rank: 0, child_hash: crate::board::effective_ep_hash(&b2), tactical: false,
        };
        // Cyclic edge back to node 0 to ensure BFS never infinite-loops.
        let e2 = EdgeC { in_flight: 0,
            mv: mv("b1c3"), prior: 0.5, q_init: None, visits: 8, w: 4.0, w2: 2.0,
            child: Some(0), rank: 0, child_hash: crate::board::effective_ep_hash(&b0), tactical: false,
        };
        let mut n1 = NodeC::new(b1);
        n1.visits = 12;
        n1.value_sum = 4.8;
        n1.edges = vec![e1];
        let mut n2 = NodeC::new(b2);
        n2.visits = 8;
        n2.value_sum = 4.0;
        n2.edges = vec![e2];
        tree.nodes[0].visits = 20;
        tree.nodes[0].value_sum = 12.0;
        tree.nodes[0].edges = vec![e0];
        tree.nodes.push(n1);
        tree.nodes.push(n2);
        decay_subtree_visits(&mut tree, 0, 0.5);
        assert_eq!(tree.nodes[0].visits, 10);
        assert_eq!(tree.nodes[1].visits, 6);
        assert_eq!(tree.nodes[2].visits, 4);
        assert_eq!(tree.nodes[1].edges[0].visits, 6);
        assert!((tree.nodes[1].edges[0].w - 2.4).abs() < 1e-9);
    }

    #[test]
    fn compact_ctree_preserves_reachable_and_remaps_table() {
        let b0 = Board::default();
        let b_dead = play(&b0, mv("a2a3"));
        let b1 = play(&b0, mv("e2e4"));
        let b2 = play(&b1, mv("e7e5"));
        let mut tree = CTree::new(b0);
        let mut n_dead = NodeC::new(b_dead.clone());
        n_dead.visits = 5;
        let mut n1 = NodeC::new(b1.clone());
        n1.visits = 10;
        n1.edges = vec![EdgeC { in_flight: 0,
            mv: mv("e7e5"), prior: 0.8, q_init: None, visits: 10, w: 5.0, w2: 2.5,
            child: Some(3), rank: 0, child_hash: crate::board::effective_ep_hash(&b2), tactical: false,
        }];
        let mut n2 = NodeC::new(b2.clone());
        n2.visits = 10;
        tree.nodes.push(n_dead); // idx 1 (unreachable from idx 2)
        tree.nodes.push(n1);     // idx 2 (new root)
        tree.nodes.push(n2);     // idx 3
        let new_root = compact_ctree(&mut tree, 2, 100);
        assert_eq!(new_root, 0);
        assert_eq!(tree.nodes.len(), 2);
        assert_eq!(tree.nodes[0].hash, crate::board::effective_ep_hash(&b1));
        assert_eq!(tree.nodes[0].edges[0].child, Some(1));
        assert_eq!(tree.table.get(&crate::board::effective_ep_hash(&b1)), Some(&0));
        assert_eq!(tree.table.get(&crate::board::effective_ep_hash(&b2)), Some(&1));
        assert!(tree.table.get(&crate::board::effective_ep_hash(&b_dead)).is_none());
    }

    #[test]
    fn sibling_refute_transfer_boosts_killer_prior() {
        let b0 = Board::default();
        let b1 = play(&b0, mv("e2e4"));
        let b2 = play(&b0, mv("d2d4"));
        let killer = mv("g8f6");
        let mut tree = CTree::new(b0);
        tree.nodes[0].expanded = true;
        tree.nodes[0].edges = vec![
            EdgeC { in_flight: 0,
                mv: mv("e2e4"), prior: 0.5, q_init: None, visits: 10, w: 3.0, w2: 0.9,
                child: Some(1), rank: 0, child_hash: crate::board::effective_ep_hash(&b1), tactical: false,
            },
            EdgeC { in_flight: 0,
                mv: mv("d2d4"), prior: 0.5, q_init: None, visits: 0, w: 0.0, w2: 0.0,
                child: Some(2), rank: 1, child_hash: crate::board::effective_ep_hash(&b2), tactical: false,
            },
        ];
        // Child 1 discovers `g8f6` jumps opp WP from eval 0.40 to 0.70 (+0.30 >= 0.20, >= 0.55).
        let mut c1 = NodeC::new(b1);
        c1.expanded = true;
        c1.visits = 16;
        c1.eval_wp = Some(0.40);
        c1.edges = vec![EdgeC { in_flight: 0,
            mv: killer, prior: 0.01, q_init: None, visits: 6, w: 4.2, w2: 2.94,
            child: None, rank: 0, child_hash: 1, tactical: false,
        }];
        let mut c2 = NodeC::new(b2);
        c2.expanded = true;
        c2.edges = vec![
            EdgeC { in_flight: 0, mv: mv("d7d5"), prior: 0.995, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: None, rank: 0, child_hash: 2, tactical: false },
            EdgeC { in_flight: 0, mv: killer, prior: 0.005, q_init: None, visits: 0, w: 0.0, w2: 0.0, child: None, rank: 1, child_hash: 3, tactical: false },
        ];
        tree.nodes.push(c1);
        tree.nodes.push(c2);
        record_parent_refutes(&mut tree, &[(0, 0)]);
        assert_eq!(tree.nodes[0].refute_mvs[0], Some(killer));
        apply_sibling_refutes(&mut tree, 2, 0, 0.08);
        let k_edge = tree.nodes[2].edges.iter().find(|e| e.mv == killer).unwrap();
        assert!(k_edge.prior >= 0.07, "boosted normalized prior should reflect 0.08 floor, got {}", k_edge.prior);
    }

    #[test]
    fn smooth_tm_budget_reuse_curve_and_emas() {
        let mut tm = SmoothTmState::default();
        assert!((tm.tree_reuse_factor - 0.25).abs() < 1e-9);
        assert!((tm.timeuse_factor - 0.70).abs() < 1e-9);

        // Opening curve: move 1 gets less budget than move 25 at equal clock & zero reuse.
        let clk_m1 = ClockGoParams { remaining_ms: 60_000, inc_ms: 100, movestogo: None, fullmove_number: 1 };
        let clk_m25 = ClockGoParams { remaining_ms: 60_000, inc_ms: 100, movestogo: None, fullmove_number: 25 };
        let (b_m1, _) = compute_smooth_tm_budget(&tm, clk_m1, 0, 0.5);
        let (b_m25, _) = compute_smooth_tm_budget(&tm, clk_m25, 0, 0.5);
        assert!(b_m1 < b_m25, "opening budget {b_m1}ms should be smaller than move-25 {b_m25}ms");

        // High post-decay reuse cuts budget down toward the 20% fresh floor.
        let (b_high_reuse, _) = compute_smooth_tm_budget(&tm, clk_m25, 50_000, 0.5);
        assert!(b_high_reuse < b_m25 / 2, "high reuse {b_high_reuse}ms should shrink budget vs {b_m25}ms");

        // Low-clock scramble (<20ms overhead reserve) returns 1ms without overrunning.
        let clk_panic = ClockGoParams { remaining_ms: 12, inc_ms: 0, movestogo: None, fullmove_number: 105 };
        let (b_panic, _) = compute_smooth_tm_budget(&tm, clk_panic, 0, 0.5);
        assert_eq!(b_panic, 1);

        // Post-decay reuse EMA caps at 0.48 when reuse_decay = 0.5 (4-move half-life).
        tm.prev_root_visits = Some(1000);
        for _ in 0..40 {
            smooth_tm_update_reuse(&mut tm, 900, 0.5);
        }
        assert!((tm.tree_reuse_factor - 0.48).abs() < 1e-3, "reuse capped at 0.48, got {}", tm.tree_reuse_factor);

        // timeuse_factor EMA (10-move half-life) floors at 0.30 and stays slow-moving.
        let before_tu = tm.timeuse_factor;
        smooth_tm_update_post(&mut tm, 200, 20.0, 200);
        assert!(before_tu - tm.timeuse_factor < 0.05, "timeuse_factor should move slowly: {before_tu} -> {}", tm.timeuse_factor);
        for _ in 0..100 {
            smooth_tm_update_post(&mut tm, 200, 10.0, 200);
        }
        assert!((tm.timeuse_factor - 0.30).abs() < 1e-3, "timeuse floored at 0.30, got {}", tm.timeuse_factor);
    }

    #[test]
    fn smart_prune_root_mode1_exact_rules() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let legal = legal_moves(&b);
        let mut tree = CTree::new(b);
        tree.nodes[0].expanded = true;
        tree.nodes[0].eval_wp = Some(0.5);
        // Case 1: leader has max_v=100, #2 has 20 visits. ceil(0.5*100)=50 -> needs 30 more to reach gate.
        tree.nodes[0].edges = vec![
            EdgeC { in_flight: 0, mv: legal[0], prior: 0.6, q_init: None, visits: 100, w: 60.0, w2: 36.0, child: None, rank: 0, child_hash: 1, tactical: false },
            EdgeC { in_flight: 0, mv: legal[1], prior: 0.3, q_init: None, visits: 20,  w: 11.0, w2: 6.0,  child: None, rank: 1, child_hash: 2, tactical: false },
            EdgeC { in_flight: 0, mv: legal[2], prior: 0.1, q_init: None, visits: 5,   w: 2.0,  w2: 0.8,  child: None, rank: 2, child_hash: 3, tactical: false },
        ];
        let opts = SearchCOptions { recursive_backup: false, smooth_tm: true, smart_pruning_factor: 1.0, ..Default::default() };

        // Below min_fresh_sims: never prune.
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts, 10, 20, 5.0, 1.0));
        // rem_sims = ceil(29 * 1.0) = 29 -> 20 + 29 = 49 < 50 -> prune!
        assert!(should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 29.0, 1.0));
        // rem_sims = ceil(30 * 1.0) = 30 -> 20 + 30 = 50 >= 50 -> cannot prune!
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 30.0, 1.0));
        // With smart_pruning_factor=1.3: ceil(30 / 1.3) = 24 -> 20 + 24 = 44 < 50 -> prunes!
        let opts_aggr = SearchCOptions { smart_pruning_factor: 1.3, ..opts.clone() };
        assert!(should_smart_prune_root_mode1(&tree, 0, &opts_aggr, 50, 20, 30.0, 1.0));
        // Disabled with smart_pruning_factor <= 0.
        let opts_off = SearchCOptions { smart_pruning_factor: 0.0, ..opts.clone() };
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts_off, 50, 20, 1.0, 1.0));

        // Odd max_v = 11: ceil(0.5*11) = 6 -> 2 + 3 = 5 < 6 (prune), 2 + 4 = 6 (keep).
        tree.nodes[0].edges[0].visits = 11;
        tree.nodes[0].edges[0].w = 6.6;
        tree.nodes[0].edges[1].visits = 2;
        tree.nodes[0].edges[1].w = 1.0;
        tree.nodes[0].edges[2].visits = 1;
        tree.nodes[0].edges[2].w = 0.4;
        assert!(should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 3.0, 1.0));
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 4.0, 1.0));

        // In-flight worker sims count toward reaching the gate.
        tree.nodes[0].edges[1].in_flight = 1;
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 3.0, 1.0));
        tree.nodes[0].edges[1].in_flight = 0;

        // Q-leader vs visit-leader conflict: edge 1 has 55 visits (in pool) and higher Q=0.70 > 0.60,
        // so visits_leader (55) != max_v (100) -> must NOT prune even if #3 can't catch 50.
        tree.nodes[0].edges[0].visits = 100;
        tree.nodes[0].edges[0].w = 60.0; // Q = 0.60
        tree.nodes[0].edges[1].visits = 55;
        tree.nodes[0].edges[1].w = 38.5; // Q = 0.70 (leader, but != max_v)
        assert!(!should_smart_prune_root_mode1(&tree, 0, &opts, 50, 20, 1.0, 1.0));
    }

    #[test]
    fn smooth_tm_threaded_updates_only_on_clock_go() {
        let p = if std::path::Path::new("nets/lily_v4_flash.bin").exists() {
            "nets/lily_v4_flash.bin"
        } else if std::path::Path::new("nets/lily_v2.bin").exists() {
            "nets/lily_v2.bin"
        } else {
            return;
        };
        let net = match crate::pawn_net::Model::load(p).unwrap() {
            crate::pawn_net::Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let mut ctx = EvalCtx::new(&net, 8192);
        let b0 = Board::default();
        let o = SearchCOptions {
            budget_nn: 4000,
            threads: 4,
            smooth_tm: true,
            smart_pruning_factor: 1.0,
            ..Default::default()
        };

        // Non-clock call (`clock_go = None`) must NOT mutate `ctx.tm`.
        let tm_before = ctx.tm.clone();
        let o_fixed = SearchCOptions { budget_nn: 64, ..o.clone() };
        let (m0, _) = search_c(&mut ctx, None, &b0, &o_fixed);
        assert!(m0.is_some());
        assert_eq!(ctx.tm.prev_root_visits, tm_before.prev_root_visits);
        assert!((ctx.tm.sims_per_ms - tm_before.sims_per_ms).abs() < 1e-12);
        assert!((ctx.tm.tree_reuse_factor - tm_before.tree_reuse_factor).abs() < 1e-12);
        assert!((ctx.tm.timeuse_factor - tm_before.timeuse_factor).abs() < 1e-12);

        // Real clock-go call updates `prev_root_visits` and runs threaded search cleanly.
        ctx.c_tree = None;
        ctx.clock_go = Some(ClockGoParams {
            remaining_ms: 400,
            inc_ms: 0,
            movestogo: None,
            fullmove_number: 10,
        });
        let (m1, _) = search_c(&mut ctx, None, &b0, &o);
        assert!(m1.is_some());
        assert!(ctx.tm.prev_root_visits.unwrap_or(0) > 0);
        // Simulate opponent reply and second clock move -> reuse updates.
        let b1 = play(&b0, m1.unwrap());
        let leg1 = legal_moves(&b1);
        let b2 = play(&b1, leg1[0]);
        ctx.clock_go = Some(ClockGoParams {
            remaining_ms: 380,
            inc_ms: 0,
            movestogo: None,
            fullmove_number: 11,
        });
        let (m2, _) = search_c(&mut ctx, None, &b2, &o);
        assert!(m2.is_some());
    }
}
