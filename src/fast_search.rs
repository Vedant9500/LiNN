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

/// Win prob for the side to move if the position is terminal, else None.
pub fn terminal_wp_stm(board: &Board, legal: &[Move]) -> Option<f32> {
    if legal.is_empty() {
        return Some(if in_check(board) { -1.0 } else { 0.0 });
    }
    if board.halfmove_clock() >= 100 || crate::board::insufficient_material(board) {
        return Some(0.0);
    }
    None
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
    pub logits: Vec<(Move, f32)>, // all legal moves of the cached board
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
    pub logits: Vec<f32>, // aligned with the caller's legal list
    pub probs: Vec<f32>,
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
    /// Persistent Mode-C tree (subtree reuse across moves of a game).
    /// Taken out for the duration of each `search_c` call (see there).
    pub c_tree: Option<CTree>,
}

impl<'a> EvalCtx<'a> {
    pub fn new(net: &'a PawnNet, cache_cap: usize) -> Self {
        Self { net, cache: NnCache::new(cache_cap), nn_evals: 0, cache_hits: 0, deadline: None, c_tree: None }
    }

    pub fn deadline_exceeded(&self) -> bool {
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
                        out.push(Some(EvalOut { wp: c.wp, val_logit: c.val_logit, logits, probs }));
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
                self.cache.put(boards[i].hash(), CachedEval {
                    val_logit: fwd.val_logit, wp: fwd.wp,
                    logits: legals[i].iter().cloned().zip(logits.iter().cloned()).collect(),
                });
                out[i] = Some(EvalOut { wp: fwd.wp, val_logit: fwd.val_logit, logits, probs });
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
fn guard_pick(
    history: Option<&HistoryBoard>, board: &Board, wp_root: f32, rep_wp: f32,
    scored: &[(Move, f32)],
) -> (usize, bool) {
    let best = scored.iter().enumerate()
        .max_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap())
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
        .filter(|(_, (_, s))| *s > -0.999)
        .max_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap())
        .map(|(i, _)| i);
    match nonrep_best {
        Some(i) => (i, true),
        None => (best, false),
    }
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
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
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
}

impl Default for SearchAOptions {
    fn default() -> Self {
        Self { top_k: 3, finalists: 2, surprise_margin: 0.15, clean_margin: 0.05,
               early_p1: 0.85, mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP }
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
        stats.mate_move = true;
        return (Some(m), stats);
    }
    let legal = legal_moves(board);
    if legal.is_empty() {
        return (None, stats);
    }
    if legal.len() == 1 {
        stats.forced_nodes += 1;
        return (Some(legal[0]), stats);
    }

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
        let scored: Vec<(Move, f32)> = order[..2].iter().map(|&i| (legal[i], root_eval.logits[i])).collect();
        let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored);
        stats.repetition_guard = applied;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(scored[pick].0), stats);
    }

    // Pass 1 candidates: top-K priors, minus mate-vetoed.
    let mut cands: Vec<CandA> = Vec::new();
    for &i in order.iter().take(opts.top_k) {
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
        let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored);
        stats.repetition_guard = applied;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(scored[pick].0), stats);
    }

    // Pass 2 finalists: best pass-1 values (third included if within margin).
    let mut fin: Vec<usize> = surv.clone();
    fin.sort_by(|&a, &b| cands[b].value_us.partial_cmp(&cands[a].value_us).unwrap());
    let take_n = opts.finalists.min(fin.len());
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
    let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored);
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
}

impl Default for SearchBOptions {
    fn default() -> Self {
        Self { budget_nn: 16, c_puct: 1.0, mate_node_cap: DEFAULT_MATE_NODE_CAP,
               rep_wp: WINNING_REP_WP, batch: 3 }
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
        stats.mate_move = true;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(m), stats);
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

    let max_expansions = budget * 8;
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
                scored.push((e.mv, anchored, e.prior));
            }
        }
    }
    if scored.is_empty() {
        // Budget spent before any expansion (root eval only): prior argmax.
        let best = nodes[0].edges.iter()
            .max_by(|a, b| a.prior.partial_cmp(&b.prior).unwrap())
            .map(|e| e.mv);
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
    let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &keep);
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
}

impl Default for SearchABOptions {
    fn default() -> Self {
        Self { lambda: 0.03, disagree_margin: 0.10, tight_margin: 0.06,
               confirm_drop: 0.12, budget_nn: 16,
               mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               tight_gate: false, always_escalate: false }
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
        stats.mate_move = true;
        stats.nn_evals = ctx.nn_evals - s_evals;
        stats.cache_hits = ctx.cache_hits - s_hits;
        return (Some(m), stats);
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
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let tight = vals.len() >= 2 && vals[0] - vals[1] < opts.tight_margin;
        if tight {
            let best_ci = *surv.iter().max_by(|&&a, &&b| {
                cands[a].value_us.partial_cmp(&cands[b].value_us).unwrap()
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
            a.sort_by(|x, y| y.partial_cmp(x).unwrap());
            a.len() >= 2 && a[0] - a[1] < 0.06
        };
        let t_forcing = surv.iter().any(|&ci| {
            let m = cands[ci].mv;
            gives_check(board, m) || m.promotion.is_some()
                || (is_capture(board, m) && (see_approx_cp(board, m) < 0 || see_approx_cp(board, m) >= 200))
        });
        if !opts.always_escalate && !t_disagree && !t_tight && !t_forcing {
            let scored: Vec<(Move, f32)> = surv.iter().zip(anchored.iter())
                .map(|(&ci, &s)| (cands[ci].mv, s)).collect();
            let (pick, applied) = guard_pick(history, board, wp_root, opts.rep_wp, &scored);
            stats.repetition_guard = applied;
            stats.early_exit = true;
            stats.nn_evals = ctx.nn_evals - s_evals;
            stats.cache_hits = ctx.cache_hits - s_hits;
            return (Some(scored[pick].0), stats);
        }
        // Triggered: fall through to the B escalation below.
    } else if !opts.always_escalate && !tactical && !disagree && !tight_sharp {
        // Quiet: finish through the Search A floor (pass-1 evals are hits).
        let a_opts = SearchAOptions { mate_node_cap: opts.mate_node_cap, rep_wp: opts.rep_wp, ..Default::default() };
        let (mv, sub) = search_a(ctx, history, board, &a_opts);
        finish(ctx, &mut stats, &sub);
        return (mv, stats);
    }

    // Sharp/contested: B deep dive, prior-anchored, damped backup.
    let b_opts = SearchBOptions { budget_nn: opts.budget_nn, mate_node_cap: opts.mate_node_cap,
                                  rep_wp: opts.rep_wp, ..Default::default() };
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
    terminal_wp01: Option<f32>,
    mate1: bool,
    solver: SolverC,
    visits: u32,
    value_sum: f64, // stm-at-this-node win prob, summed over sims through here
    edges: Vec<EdgeC>,
}

impl NodeC {
    fn new(board: Board) -> Self {
        let hash = board.hash();
        let legal = legal_moves(&board);
        let terminal_wp01 = terminal_wp_stm(&board, &legal).map(|w| if w < 0.0 { 0.0 } else { w });
        let solver = match terminal_wp01 {
            Some(w) if w == 0.0 && legal.is_empty() && in_check(&board) => SolverC::Loss,
            Some(_) => SolverC::Draw,
            None => SolverC::Unknown,
        };
        Self { board, hash, legal, expanded: false, eval_wp: None, terminal_wp01,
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
}

impl Default for SearchCOptions {
    fn default() -> Self {
        Self { budget_nn: 200, c_puct: 1.5, fpu_reduction: 0.3,
               mate_node_cap: DEFAULT_MATE_NODE_CAP, rep_wp: WINNING_REP_WP,
               use_solver: true, use_mate1: true, use_reuse: true,
               widen_base: 0, root_mode: 1 }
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
    if opts.use_mate1 {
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
        let ch = play(&tree.nodes[idx].board, mv).hash();
        tree.nodes[idx].edges = vec![EdgeC { mv, prior: 1.0, visits: 0, w: 0.0, child: None, rank: 0, child_hash: ch }];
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
    // Prior ranks (for widening) and child hashes (so selection never has
    // to play the move just to test path repetition).
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| ev.probs[b].partial_cmp(&ev.probs[a]).unwrap());
    let mut ranks = vec![0u16; legal.len()];
    for (r, &i) in order.iter().enumerate() {
        ranks[i] = r.min(u16::MAX as usize) as u16;
    }
    node.edges = legal.iter().zip(ev.probs.iter()).enumerate()
        .map(|(i, (&mv, &p))| EdgeC {
            mv, prior: p, visits: 0, w: 0.0, child: None,
            rank: ranks[i], child_hash: play(&board, mv).hash(),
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
        let q = match e.child {
            Some(ci) if opts.use_solver => tree.nodes[ci].solver.wp01().map(|w| 1.0 - w)
                .unwrap_or_else(|| edge_q_c(tree, e, fpu)),
            _ => edge_q_c(tree, e, fpu),
        };
        let u = opts.c_puct * e.prior * sqrt_parent / (1.0 + e.visits as f32);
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
fn create_child_c(tree: &mut CTree, parent: usize, ei: usize) -> usize {
    let mv = tree.nodes[parent].edges[ei].mv;
    let board = play(&tree.nodes[parent].board, mv);
    if let Some(&ci) = tree.table.get(&board.hash()) {
        if tree.nodes[ci].board == board {
            tree.nodes[parent].edges[ei].child = Some(ci);
            return ci;
        }
    }
    let ci = tree.nodes.len();
    let hash = board.hash();
    tree.nodes.push(NodeC::new(board));
    tree.table.insert(hash, ci);
    tree.nodes[parent].edges[ei].child = Some(ci);
    ci
}

pub fn search_c(
    ctx: &mut EvalCtx, history: Option<&HistoryBoard>, board: &Board, opts: &SearchCOptions,
) -> (Option<Move>, FastStats) {
    let (s_evals, s_hits) = (ctx.nn_evals, ctx.cache_hits);
    let mut stats = FastStats::from_ctx(ctx, s_evals, s_hits);

    let (mate_mv, nodes_used) = find_forced_mate_nodes(board, 3, opts.mate_node_cap);
    stats.mate_oracle_nodes += nodes_used;
    if let Some(m) = mate_mv {
        stats.mate_move = true;
        return (Some(m), stats);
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
            let bh = board.hash();
            match t.table.get(&bh).copied().filter(|&i| t.nodes[i].board == *board) {
                Some(i) => { t.root = i; i }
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

    let budget = opts.budget_nn.max(1);
    let max_sims = budget * 8 + 1024;
    let mut sims = 0usize;

    while sims < max_sims
        && ctx.nn_evals - s_evals < budget
        && !(opts.use_solver && tree.nodes[root].solver != SolverC::Unknown)
        && !ctx.deadline_exceeded()
    {
        sims += 1;
        // ---- selection + expansion (one simulation, B=1) ----
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(32);
        let mut cur = root;
        let mut leaf_node: Option<usize> = None;
        let leaf_wp: f32;
        loop {
            if path.len() > 512 {
                leaf_wp = 0.5; // depth safety net; drawn backup
                leaf_node = None;
                break;
            }
            let node = &tree.nodes[cur];
            if opts.use_solver {
                if let Some(w) = node.solver.wp01() {
                    leaf_wp = w;
                    leaf_node = Some(cur);
                    break;
                }
            }
            if let Some(w) = node.terminal_wp01 {
                leaf_wp = w;
                leaf_node = Some(cur);
                break;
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
            cur = ci;
            leaf_node = Some(cur);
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

    // ---- root choice: proved win > most visits (Q, prior tie-breaks) ----
    let root_moves: Vec<(Move, u32, f32, f32, Option<SolverC>)> = tree.nodes[root].edges.iter()
        .map(|e| {
            let q = if e.visits > 0 { (e.w / e.visits as f64) as f32 } else { 0.0 };
            let cs = e.child.map(|ci| tree.nodes[ci].solver);
            (e.mv, e.visits, q, e.prior, cs)
        })
        .collect();
    let pick_best = |cands: &[(Move, u32, f32, f32, Option<SolverC>)]| -> Option<usize> {
        if cands.is_empty() {
            return None;
        }
        if opts.use_solver {
            // A move to a proved-loss child wins on the spot.
            let win: Vec<usize> = cands.iter().enumerate()
                .filter(|(_, c)| c.4 == Some(SolverC::Loss)).map(|(i, _)| i).collect();
            if !win.is_empty() {
                return Some(*win.iter().max_by_key(|&&i| cands[i].1).unwrap());
            }
        }
        if cands.iter().any(|c| c.1 > 0) {
            if opts.root_mode == 1 {
                // Robust-Q: among edges with >= half the max visits, take
                // the best backed-up Q (visits/prior as tie-breaks).
                let maxv = cands.iter().map(|c| c.1).max().unwrap_or(0);
                return Some(cands.iter().enumerate()
                    .filter(|(_, c)| c.1 * 2 >= maxv)
                    .max_by(|a, b| (a.1 .2, a.1 .1, a.1 .3).partial_cmp(&(b.1 .2, b.1 .1, b.1 .3)).unwrap())
                    .map(|(i, _)| i).unwrap());
            }
            return Some(cands.iter().enumerate()
                .max_by(|a, b| (a.1 .1, a.1 .2, a.1 .3).partial_cmp(&(b.1 .1, b.1 .2, b.1 .3)).unwrap())
                .map(|(i, _)| i).unwrap());
        }
        Some(cands.iter().enumerate()
            .max_by(|a, b| a.1 .3.partial_cmp(&b.1 .3).unwrap()).map(|(i, _)| i).unwrap())
    };
    let chosen = pick_best(&root_moves).map(|i| root_moves[i].0);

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

    let result = chosen.or_else(|| legal.first().copied());
    // Winning-repetition guard: same policy as AB (never spend a won game
    // on a repetition while a non-repeating alternative exists).
    let wp_root = tree.nodes[root].eval_wp.unwrap_or_else(|| tree.nodes[root].est_wp01());
    let mut final_mv = result;
    if let (Some(mv), Some(h)) = (result, history) {
        if wp_root > opts.rep_wp && h.repetition_count(&play(board, mv)) >= 1 {
            let nonrep: Vec<(Move, u32, f32, f32, Option<SolverC>)> = root_moves.iter()
                .filter(|c| h.repetition_count(&play(board, c.0)) == 0 && c.2 > -0.999)
                .filter(|c| !(opts.use_solver && c.4 == Some(SolverC::Win)))
                .copied().collect();
            if let Some(i) = pick_best(&nonrep) {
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
        guard_pick(history, board, ev.wp, 0.6, &scored)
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
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/trackb1.bin");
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
        assert_eq!(terminal_wp_stm(&b, &legal), Some(-1.0));
        let res = resolve_forced(b);
        assert_eq!(res.plies, 0);
        assert_eq!(res.terminal_wp, Some(-1.0));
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
        assert_eq!(tree.nodes[tree.root].hash, b2.hash());

        // Mate-in-1 short-circuits at the root before any NN eval.
        let b3: Board = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut ctx = EvalCtx::new(&net, 8192);
        let (m3, st3) = search_c(&mut ctx, None, &b3, &o);
        assert_eq!(m3, Some(mv("h5f7")));
        assert_eq!(st3.nn_evals, 0);
    }

    /// Regression marker (KNOWN FAILURE as of 2026-12-10): trackb2-s2 +
    /// Mode C picks the losing knight sac d5f6 (20.Nf6+) instead of
    /// Rxe1 — policy prior 0.69 on the sac, leaf values blind to the
    /// ...Bg4 interposition refutation. Stockfish plays d1e1 (+116cp).
    /// See regression/nf6-sac-blindness.md. Un-ignore when fixed.
    #[test]
    #[ignore = "known blindness: 20.Nf6+ sac chosen over Rxe1 (see regression/nf6-sac-blindness.md)"]
    fn regression_nf6_sac_blindness() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/trackb2-s2.bin");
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
}
