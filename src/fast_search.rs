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

pub fn gives_check(board: &Board, mv: Move) -> bool {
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
}

impl<'a> EvalCtx<'a> {
    pub fn new(net: &'a PawnNet, cache_cap: usize) -> Self {
        Self { net, cache: NnCache::new(cache_cap), nn_evals: 0, cache_hits: 0, deadline: None, stop_flag: None, c_tree: None, hist_snapshot: None }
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
        && !legal.iter().any(|&m| gives_check(board, m))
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
            let chk = gives_check(&c.child, mv) as i32;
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
    let tactical = surv.iter().any(|&ci| {
        let m = cands[ci].mv;
        gives_check(board, m) || is_capture(board, m) || m.promotion.is_some()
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
                gives_check(child, m) || (is_capture(child, m) && see_approx_cp(child, m) > 0)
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
            gives_check(board, m) || m.promotion.is_some()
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
    } else if !opts.always_escalate && !tactical && !disagree && !tight_sharp {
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
    Win,  // stm at this node forces a win
    Loss, // stm at this node is lost under best play
    Draw, // stm can force at least a draw, opponent can force at least a draw
}

impl SolverC {
    fn wp01(self) -> Option<f32> {
        match self {
            SolverC::Win => Some(1.0),
            SolverC::Loss => Some(0.0),
            SolverC::Draw => Some(0.5),
            SolverC::Unknown => None,
        }
    }
}

struct EdgeC {
    mv: Move,
    prior: f32,
    q_init: Option<f32>, // Dueling Q(s, a) estimate in [0, 1] when v3 heads present
    visits: u32,
    w: f64, // summed backed-up values, parent-stm win prob
    child: Option<usize>,
    rank: u16,      // prior rank at expansion (0 = top prior); widening gate
    child_hash: u64, // hash of play(parent, mv), computed once at expansion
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
    solver: SolverC,
    visits: u32,
    value_sum: f64, // stm-at-this-node win prob, summed over sims through here
    edges: Vec<EdgeC>,
}

impl NodeC {
    fn new(board: Board) -> Self {
        // Node identity hash ignores the EP file (Bug 6a): positions link
        // when `same_position` holds (placement/side/castling + effective
        // EP), regardless of halfmove/fullmove clocks or uncapturable EP.
        let hash = board.hash_without_ep();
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
            Some(w) if w == 0.0 && legal.is_empty() && in_check(&board) => SolverC::Loss,
            Some(_) => SolverC::Draw,
            None => SolverC::Unknown,
        };
        Self { board, hash, legal, expanded: false, eval_wp: None, err_hat: 0.0, terminal_wp01,
               mate1: false, solver, visits: 0, value_sum: 0.0, edges: Vec::new() }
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
        loop {
            let node = &self.nodes[cur];
            if !node.expanded || node.edges.is_empty() {
                return depth;
            }
            let Some(e) = node.edges.iter().max_by_key(|e| e.visits) else { return depth };
            let Some(ci) = e.child else { return depth + 1 };
            depth += 1;
            if depth > 512 {
                return depth;
            }
            cur = ci;
        }
    }
    fn new(root_board: Board) -> Self {
        let node = NodeC::new(root_board);
        let hash = node.hash;
        Self { nodes: vec![node], table: std::collections::HashMap::from([(hash, 0)]), root: 0 }
    }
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
    /// at least half the max visits). 1 is the measured default: it beats
    /// most-visits at every budget tested (puzzles @64-400 +3..+9,
    /// match_fast @200 score .885->.940, @100 .855->.880, @400 no
    /// regression) — at low visit counts the mean-Q of a well-visited
    /// edge is a better move selector than the visit argmax.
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
}

impl Default for SearchCOptions {
    fn default() -> Self {
        Self { budget_nn: 200, c_puct: 1.5, fpu_reduction: 0.3,
               mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               use_solver: true, use_mate1: true, use_reuse: true,
               widen_base: 0, root_mode: 1, root_allow: None, reuse_decay: 0.5,
               use_q_fpu: true, q_fpu_offset: 0.05, q_fpu_alpha: 1.0, err_cpuct_scale: 0.5 }
    }
}

enum ExpandC {
    Value(f32), // exact or NN leaf value, stm at the node
    Forced,     // single-legal node expanded without NN; keep selecting
}

/// Expand a frontier node: terminal/history-repetition/mate-in-1 exact
/// leaves first (zero NN), then the NN eval (single, B=1). Forced
/// single-move nodes get their sole edge at prior 1 with no eval.
#[allow(clippy::too_many_arguments)]
fn expand_node_c(
    ctx: &mut EvalCtx, tree: &mut CTree, idx: usize,
    history: Option<&HistoryBoard>, opts: &SearchCOptions, stats: &mut FastStats,
) -> ExpandC {
    if tree.nodes[idx].terminal_wp01.is_some() {
        stats.expansions += 1;
        return ExpandC::Value(tree.nodes[idx].est_wp01());
    }
    // Third occurrence in real game history is an exact draw, checked
    // before mate threats (the game would already be drawn).
    let rep_count = history.map_or(0, |h| h.repetition_count(&tree.nodes[idx].board));
    if rep_count >= 2 {
        if opts.use_solver {
            tree.nodes[idx].solver = SolverC::Draw;
        }
        stats.expansions += 1;
        return ExpandC::Value(0.5);
    }
    if opts.use_mate1 && !ctx.deadline_exceeded() {
        let (mate_mv, nodes_used) = find_forced_mate_nodes(&tree.nodes[idx].board, 1, opts.mate_node_cap);
        stats.mate_oracle_nodes += nodes_used;
        if mate_mv.is_some() {
            tree.nodes[idx].mate1 = true;
            if opts.use_solver {
                tree.nodes[idx].solver = SolverC::Win;
            }
            stats.expansions += 1;
            return ExpandC::Value(1.0);
        }
    }
    if tree.nodes[idx].legal.len() == 1 {
        let mv = tree.nodes[idx].legal[0];
        let ch = play(&tree.nodes[idx].board, mv).hash_without_ep();
        tree.nodes[idx].edges = vec![EdgeC { mv, prior: 1.0, q_init: None, visits: 0, w: 0.0, child: None, rank: 0, child_hash: ch }];
        tree.nodes[idx].expanded = true;
        stats.expansions += 1;
        stats.forced_nodes += 1;
        return ExpandC::Forced;
    }
    let board = tree.nodes[idx].board.clone();
    let legal = tree.nodes[idx].legal.clone();
    let ev = ctx.eval_one(&board, &legal);
    let node = &mut tree.nodes[idx];
    node.eval_wp = Some(ev.wp);
    node.err_hat = ev.err_hat;
    // Prior ranks (for widening) and child hashes (so selection never has
    // to play the move just to test path repetition).
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| cmp_f32(ev.probs[b], ev.probs[a]));
    let mut ranks = vec![0u16; legal.len()];
    for (r, &i) in order.iter().enumerate() {
        ranks[i] = r.min(u16::MAX as usize) as u16;
    }
    node.edges = legal.iter().zip(ev.probs.iter()).enumerate()
        .map(|(i, (&mv, &p))| EdgeC {
            mv, prior: p,
            q_init: ev.q_wps.as_ref().map(|qs| qs[i]),
            visits: 0, w: 0.0, child: None,
            rank: ranks[i], child_hash: play(&board, mv).hash_without_ep(),
        })
        .collect();
    node.expanded = true;
    stats.expansions += 1;
    ExpandC::Value(ev.wp)
}

/// PUCT selection at an expanded node (all values parent-stm win prob).
fn select_edge_c(tree: &CTree, idx: usize, opts: &SearchCOptions) -> usize {
    let node = &tree.nodes[idx];
    let est = node.est_wp01();
    let visited_prior_sum: f32 = node.edges.iter().filter(|e| e.visits > 0).map(|e| e.prior).sum();
    let fpu = est - opts.fpu_reduction * visited_prior_sum.sqrt();
    let c_puct = if opts.err_cpuct_scale > 0.0 && node.err_hat > 0.0 {
        opts.c_puct * (1.0 + opts.err_cpuct_scale * (node.err_hat - 0.15)).clamp(0.75, 1.5)
    } else {
        opts.c_puct
    };
    let sqrt_parent = ((node.visits as f32) + 1.0).sqrt();
    // Progressive widening gate (off when widen_base == 0): fresh edges
    // beyond the current width are not selectable yet.
    let widen_limit = if opts.widen_base == 0 {
        usize::MAX
    } else {
        opts.widen_base.max(sqrt_parent as usize)
    };
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_prior = f32::NEG_INFINITY;
    for (ei, e) in node.edges.iter().enumerate() {
        if e.visits == 0 && e.child.is_none() && (e.rank as usize) >= widen_limit {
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
                .unwrap_or_else(|| edge_q_c(tree, e, edge_fpu)),
            _ => edge_q_c(tree, e, edge_fpu),
        };
        let u = c_puct * e.prior * sqrt_parent / (1.0 + e.visits as f32);
        let score = q + u;
        if score > best_score + 1e-12 || ((score - best_score).abs() <= 1e-12 && e.prior > best_prior) {
            best = ei;
            best_score = score;
            best_prior = e.prior;
        }
    }
    best
}

fn edge_q_c(tree: &CTree, e: &EdgeC, fpu: f32) -> f32 {
    if e.visits > 0 {
        (e.w / e.visits as f64) as f32
    } else if let Some(ci) = e.child {
        1.0 - tree.nodes[ci].est_wp01()
    } else {
        fpu
    }
}

/// One bottom-up solver recomputation for `idx` (path nodes only).
/// Conservative under DAG cycles: an unknown-solver child blocks proof.
fn recompute_solver_c(tree: &mut CTree, idx: usize, opts: &SearchCOptions) {
    if !opts.use_solver || tree.nodes[idx].solver != SolverC::Unknown {
        return;
    }
    let node = &tree.nodes[idx];
    if node.terminal_wp01.is_some() || node.mate1 {
        return; // settled at expansion
    }
    if !node.expanded {
        return;
    }
    let mut all_known = true;
    let mut any_child_loss = false;
    let mut all_child_win = true;
    for e in &node.edges {
        match e.child {
            None => { all_known = false; all_child_win = false; }
            Some(ci) => match tree.nodes[ci].solver {
                SolverC::Loss => { any_child_loss = true; all_child_win = false; }
                SolverC::Win => {}
                SolverC::Draw => { all_child_win = false; }
                SolverC::Unknown => { all_known = false; all_child_win = false; }
            },
        }
    }
    let s = if any_child_loss {
        SolverC::Win
    } else if all_known {
        if all_child_win { SolverC::Loss } else { SolverC::Draw }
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
    if let Some(&ci) = tree.table.get(&board.hash_without_ep()) {
        if tree.nodes[ci].board.same_position(&board) {
            tree.nodes[parent].edges[ei].child = Some(ci);
            return ci;
        }
    }
    let ci = tree.nodes.len();
    let hash = board.hash_without_ep();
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
            SolverC::Win
        } else if let Some(w) = node.terminal_wp01 {
            if w == 0.0 && node.legal.is_empty() && in_check(&node.board) {
                SolverC::Loss
            } else {
                SolverC::Draw
            }
        } else {
            SolverC::Unknown
        };
    }
}

/// Solver-state rank for root tie-breaking (higher is better at equal Q).
fn solver_rank_c(s: Option<SolverC>) -> u8 {
    match s {
        Some(SolverC::Loss) => 3, // child is lost: winning for us
        Some(SolverC::Draw) => 2, // proved at least a draw for us
        Some(SolverC::Win) => 0,  // child is won: losing for us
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
fn pick_best_c(
    cands: &[(Move, u32, f32, f32, Option<SolverC>)], use_solver: bool, root_mode: u32,
) -> Option<usize> {
    if cands.is_empty() {
        return None;
    }
    if use_solver {
        // A move to a proved-loss child wins on the spot.
        let win: Vec<usize> = cands.iter().enumerate()
            .filter(|(_, c)| c.4 == Some(SolverC::Loss)).map(|(i, _)| i).collect();
        if !win.is_empty() {
            return Some(*win.iter().max_by_key(|&&i| cands[i].1).unwrap());
        }
    }
    // Pool: exclude proved-Win-for-opponent children when alternatives exist.
    let pool: Vec<usize> = if use_solver {
        let f: Vec<usize> = cands.iter().enumerate()
            .filter(|(_, c)| c.4 != Some(SolverC::Win)).map(|(i, _)| i).collect();
        if f.is_empty() { (0..cands.len()).collect() } else { f }
    } else {
        (0..cands.len()).collect()
    };
    if pool.iter().any(|&i| cands[i].1 > 0) {
        if root_mode == 1 {
            // Robust-Q: among pool edges with >= half the pool-max visits,
            // take the best by (Q, solver rank, visits, prior) — rank
            // is a tie-break after Q, never ahead of it (see pick_best_c docs).
            let maxv = pool.iter().map(|&i| cands[i].1).max().unwrap_or(0);
            return Some(pool.iter().copied()
                .filter(|&i| cands[i].1 * 2 >= maxv)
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

/// Scale a re-rooted node's visit counters by `decay` (means preserved
/// via `decay_counter`). Inherited counts from when the node was a
/// mid-tree frontier otherwise skew the robust-Q gate and UCB at the
/// new root.
fn decay_root_visits(tree: &mut CTree, root: usize, decay: f32) {
    if !(decay > 0.0 && decay < 1.0) {
        return;
    }
    let node = &mut tree.nodes[root];
    decay_counter(&mut node.visits, &mut node.value_sum, decay);
    for e in &mut node.edges {
        decay_counter(&mut e.visits, &mut e.w, decay);
    }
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
    let mut tree_owned = if opts.use_reuse {
        ctx.c_tree.take().filter(|t| t.nodes.len() <= 200_000)
    } else {
        None
    };
    let root = match &mut tree_owned {
        Some(t) => {
            let bh = board.hash_without_ep();
            match t.table.get(&bh).copied().filter(|&i| t.nodes[i].board.same_position(board)) {
                Some(i) => {
                    decay_root_visits(t, i, opts.reuse_decay);
                    t.root = i;
                    i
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
        }
        ctx.hist_snapshot = Some(cur.clone());
    }

    let budget = opts.budget_nn.max(1);
    let max_sims = budget.saturating_mul(8).saturating_add(1024);
    let mut sims = 0usize;
    // Per-arrival halfmove clock (Bug 6a): node identity ignores clocks,
    // so fifty-move status is tracked along the selection path, starting
    // from the exact root board clock. Root already at hm>=100: no sims
    // (choice falls back to existing edges / legal[0], game is drawn).
    let root_hm = board.halfmove_clock() as u32;

    while sims < max_sims
        && root_hm < 100
        && ctx.nn_evals - s_evals < budget
        && !(opts.use_solver && tree.nodes[root].solver != SolverC::Unknown)
        && !ctx.deadline_exceeded()
    {
        sims += 1;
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
                match expand_node_c(ctx, tree, cur, history, opts, &mut stats) {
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
            let ei = select_edge_c(tree, cur, opts);
            let child_hash = tree.nodes[cur].edges[ei].child_hash;
            let on_path = tree.nodes[root].hash == child_hash
                || path.iter().any(|&(ni, _)| tree.nodes[ni].hash == child_hash)
                || tree.nodes[cur].hash == child_hash;
            path.push((cur, ei));
            if on_path {
                // Cycle back onto the selection path: draw for this sim
                // only; no node is created/linked and no proof is stored.
                leaf_wp = 0.5;
                leaf_node = None;
                break;
            }
            let ci = match tree.nodes[cur].edges[ei].child {
                Some(ci) => ci,
                None => create_child_c(tree, cur, ei),
            };
            if path.iter().any(|&(ni, _)| ni == ci) {
                leaf_wp = 0.5;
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

        // ---- backup (alternating perspectives along the path) ----
        if let Some(ln) = leaf_node {
            tree.nodes[ln].visits += 1;
            tree.nodes[ln].value_sum += leaf_wp as f64;
        }
        let mut v = leaf_wp;
        for &(ni, ei) in path.iter().rev() {
            v = 1.0 - v;
            tree.nodes[ni].edges[ei].visits += 1;
            tree.nodes[ni].edges[ei].w += v as f64;
            tree.nodes[ni].visits += 1;
            tree.nodes[ni].value_sum += v as f64;
        }
        // ---- solver propagation along the path, leaf-up ----
        if opts.use_solver {
            if let Some(ln) = leaf_node {
                recompute_solver_c(tree, ln, opts);
            }
            for &(ni, _) in path.iter().rev() {
                recompute_solver_c(tree, ni, opts);
            }
        }
    }

    // ---- root choice (Bug 4): proved win > pool by solver rank/Q/visits ----
    let root_moves_all: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
        .map(|e| {
            let q = if e.visits > 0 { (e.w / e.visits as f64) as f32 } else { 0.0 };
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
    let chosen = pick_best_c(&root_moves, opts.use_solver, opts.root_mode).map(|i| root_moves[i].0);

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
                .filter(|c| !(opts.use_solver && c.4 == Some(SolverC::Win)))
                .copied().collect();
            if let Some(i) = pick_best_c(&nonrep, opts.use_solver, opts.root_mode) {
                final_mv = Some(nonrep[i].0);
                stats.repetition_guard = true;
            }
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
        let won_child = (mv("e2e4"), 100, 0.95, 0.5, Some(SolverC::Win));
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
            (mv("e2e4"), 10, 0.10, 0.1, Some(SolverC::Loss)),
            (mv("d2d4"), 100, 0.90, 0.3, Some(SolverC::Unknown)),
        ];
        assert_eq!(pick_best_c(&cands2, true, 1), Some(0));

        // All proven-Win: pool falls back to all candidates.
        let cands3 = vec![
            (mv("e2e4"), 10, 0.40, 0.1, Some(SolverC::Win)),
            (mv("d2d4"), 90, 0.30, 0.3, Some(SolverC::Win)),
        ];
        assert_eq!(pick_best_c(&cands3, true, 0), Some(1));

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
        assert_eq!(tree.nodes[0].solver, SolverC::Win);

        // Stalemate terminal stays Draw.
        let stale: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        let mut tree = CTree::new(stale);
        assert_eq!(tree.nodes[0].solver, SolverC::Draw);
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Draw);

        // Mated terminal stays Loss.
        let mated: Board = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3".parse().unwrap();
        let mut tree = CTree::new(mated);
        assert_eq!(tree.nodes[0].solver, SolverC::Loss);
        invalidate_history_proofs(&mut tree);
        assert_eq!(tree.nodes[0].solver, SolverC::Loss);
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
        assert_eq!(n.solver, SolverC::Loss);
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
        tree.nodes[ci].solver = SolverC::Win;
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
        tree.table.insert(variant.hash_without_ep(), preset);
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
        assert_eq!(tree.nodes[tree.root].hash, b2.hash_without_ep());

        // Mate-in-1 short-circuits at the root before any NN eval.
        let b3: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m3, st3) = search_c(&mut ctx, None, &b3, &o);
        assert_eq!(m3, Some(mv("h5f7")));
        assert_eq!(st3.nn_evals, 0);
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
            EdgeC { mv: legal[0], prior: 0.40, q_init: Some(0.55), visits: 9, w: 4.95, child: None, rank: 0, child_hash: 1 },
            EdgeC { mv: legal[1], prior: 0.30, q_init: Some(0.05), visits: 0, w: 0.0, child: None, rank: 1, child_hash: 2 },
            EdgeC { mv: legal[2], prior: 0.25, q_init: Some(0.54), visits: 0, w: 0.0, child: None, rank: 2, child_hash: 3 },
        ];
        tree.nodes[0] = node;
        let opts_on = SearchCOptions { use_q_fpu: true, ..Default::default() };
        // Edge 1 has higher prior (0.30 vs 0.25) but terrible q_init=0.05 -> pessimistic Q-FPU picks edge 2.
        assert_eq!(select_edge_c(&tree, 0, &opts_on), 2);
        // With use_q_fpu=false, uniform FPU picks higher-prior edge 1.
        let opts_off = SearchCOptions { use_q_fpu: false, ..Default::default() };
        assert_eq!(select_edge_c(&tree, 0, &opts_off), 1);
    }
}
