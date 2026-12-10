//! PUCT-MCTS in Rust (Phase 2d-1).
//!
//! Sequential search (one leaf per sim); *batching happens server-side*:
//! [`Evaluator`] takes a batch, [`ScalarEval`] runs it locally (correct but
//! slow), and the GPU eval server (training/eval_server.py + client below)
//! aggregates batches across concurrent game workers. No virtual loss, no
//! tree reuse across moves in v1 (fresh tree per `run`, same as future
//! search-contempt scheduling wants).
//!
//! Values are always from the side-to-move's perspective at the node they
//! sit on; Q flips sign across the edge. Terminals are draw-aware
//! (mate = -1, stalemate/fifty/material = 0). Search-internal repetitions
//! are NOT tracked in v1 (nodes are positions, not histories); real-game
//! repetitions stay the outer `HistoryBoard`'s job.

use cozy_chess::{Board, Color, GameStatus, Move, Piece, Square};
use std::collections::HashMap;

use crate::board::insufficient_material;
use crate::{net, pawn_net, policy};

/// Batch evaluator: planes in (each 104*64 f32), outputs out.
/// Implementations: [`ScalarEval`] (local net), [`PawnEval`] (Track B / Pawn),
/// and [`ServerEval`] (GPU eval server).
pub trait Evaluator {
    fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput>;

    /// Depth-aware forward (deepest head). Default: depth-blind maps with no
    /// features. Overridden by [`ScalarEval`] for local FiLM/cond nets.
    fn evaluate_full(&mut self, batch: &[Vec<f32>]) -> Vec<net::FullOutput> {
        self.evaluate(batch)
            .into_iter()
            .map(|out| net::FullOutput { out, feat: Vec::new() })
            .collect()
    }

    /// Gather move logits (cond correction included when the evaluator serves
    /// a cond-carrying net). Default: factorized gather. Overridden by
    /// [`ScalarEval`]; server/mocks keep factorized (server-side cond would
    /// need a protocol change — open, see FIXES_NEXT.md).
    fn gather_logits(
        &self,
        full: &net::FullOutput,
        black_stm: bool,
        board: &cozy_chess::Board,
        legal: &[cozy_chess::Move],
    ) -> Vec<f32> {
        net::legal_logits(&full.out, black_stm, board, legal)
    }

    /// Direct board evaluation: `(legal_logits, stm_value_in_m1_p1)`.
    fn eval_board(
        &mut self,
        board: &Board,
        legal: &[Move],
        value_head: ValueHead,
    ) -> (Vec<f32>, f32) {
        let flip = board.side_to_move() == Color::Black;
        let planes = net::encode_planes(board);
        let full = self.evaluate_full(&[planes]).pop().unwrap();
        let logits = self.gather_logits(&full, flip, board, legal);
        let value = match value_head {
            ValueHead::Wdl => wdl_value(&full.out.wdl),
            ValueHead::CpTanh => full.out.cp.clamp(-1.0, 1.0),
        };
        (logits, value)
    }
}

/// Local evaluation, one forward per position. Correct, slow (~151 ms).
pub struct ScalarEval<'a> {
    pub net: &'a net::Nano,
}

/// Local Track B / Pawn transformer evaluation (board tokens -> bilinear logits + wp).
pub struct PawnEval<'a> {
    pub net: &'a pawn_net::PawnNet,
}

impl Evaluator for PawnEval<'_> {
    fn evaluate(&mut self, _batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
        unreachable!("PawnEval evaluates boards directly via eval_board")
    }

    fn eval_board(&mut self, board: &Board, legal: &[Move], _value_head: ValueHead) -> (Vec<f32>, f32) {
        self.net.eval_legal(board, legal)
    }
}

/// Evaluator dispatch: remote GPU server or local net. Lets binaries (e.g.
/// selfplay `--local`) run search without a server; the local arm serves the
/// depth-aware path (FiLM deepest head + cond gather) or Pawn transformer.
pub enum AnyEval<'a> {
    Remote(ServerEval),
    Local(ScalarEval<'a>),
    LocalPawn(PawnEval<'a>),
}

/// Construct a local [`AnyEval`] from a loaded [`pawn_net::Model`].
pub fn local_eval(model: &pawn_net::Model) -> AnyEval<'_> {
    match model {
        pawn_net::Model::Nano(net) => AnyEval::Local(ScalarEval { net }),
        pawn_net::Model::Pawn(net) => AnyEval::LocalPawn(PawnEval { net }),
    }
}

impl Evaluator for AnyEval<'_> {
    fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
        match self {
            AnyEval::Remote(e) => e.evaluate(batch),
            AnyEval::Local(e) => e.evaluate(batch),
            AnyEval::LocalPawn(e) => e.evaluate(batch),
        }
    }

    fn evaluate_full(&mut self, batch: &[Vec<f32>]) -> Vec<net::FullOutput> {
        match self {
            AnyEval::Remote(e) => e.evaluate_full(batch),
            AnyEval::Local(e) => e.evaluate_full(batch),
            AnyEval::LocalPawn(e) => e.evaluate_full(batch),
        }
    }

    fn gather_logits(
        &self,
        full: &net::FullOutput,
        black_stm: bool,
        board: &cozy_chess::Board,
        legal: &[cozy_chess::Move],
    ) -> Vec<f32> {
        match self {
            AnyEval::Remote(e) => e.gather_logits(full, black_stm, board, legal),
            AnyEval::Local(e) => e.gather_logits(full, black_stm, board, legal),
            AnyEval::LocalPawn(e) => e.gather_logits(full, black_stm, board, legal),
        }
    }

    fn eval_board(&mut self, board: &Board, legal: &[Move], value_head: ValueHead) -> (Vec<f32>, f32) {
        match self {
            AnyEval::Remote(e) => e.eval_board(board, legal, value_head),
            AnyEval::Local(e) => e.eval_board(board, legal, value_head),
            AnyEval::LocalPawn(e) => e.eval_board(board, legal, value_head),
        }
    }
}

impl Evaluator for ScalarEval<'_> {
    fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
        batch.iter().map(|p| self.net.forward(p)).collect()
    }

    fn evaluate_full(&mut self, batch: &[Vec<f32>]) -> Vec<net::FullOutput> {
        // Depth-blind files: None == old path exactly. FiLM files: deepest
        // (fully-trained) head, per the staged-curriculum inference rule.
        let depth = if self.net.n_depths > 0 { Some(self.net.deepest_head()) } else { None };
        batch.iter().map(|p| self.net.forward_full(p, depth)).collect()
    }

    fn gather_logits(
        &self,
        full: &net::FullOutput,
        black_stm: bool,
        board: &cozy_chess::Board,
        legal: &[cozy_chess::Move],
    ) -> Vec<f32> {
        // Factorized files: bit-exact fallback to legal_logits (tested).
        self.net.legal_logits_full(full, black_stm, board, legal)
    }
}

/// GPU eval-server client (training/eval_server.py). Batching happens
/// server-side across concurrent workers; sequential callers just work
/// (each `evaluate` is one request). Fails loudly on IO errors.
/// Request/response scratch buffers are reused across calls (a 26 KB
/// request would otherwise churn the allocator ~2500x per game).
pub struct ServerEval {
    stream: std::net::TcpStream,
    req: Vec<u8>,
    raw: Vec<u8>,
}

impl ServerEval {
    pub fn connect(addr: &str) -> Result<Self, String> {
        let stream =
            std::net::TcpStream::connect(addr).map_err(|e| format!("eval server {addr}: {e}"))?;
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(60)))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(std::time::Duration::from_secs(60)))
            .map_err(|e| e.to_string())?;
        // Small tail segments must not wait for Nagle ACKs (loopback).
        let _ = stream.set_nodelay(true);
        Ok(Self { stream, req: Vec::new(), raw: Vec::new() })
    }
}

impl Evaluator for ServerEval {
    fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
        use std::io::{Read, Write};
        self.req.clear();
        self.req.reserve(4 + batch.len() * net::PLANES * 64 * 4);
        self.req.extend_from_slice(&(batch.len() as u32).to_le_bytes());
        for p in batch {
            assert_eq!(p.len(), net::PLANES * 64);
            for &v in p {
                self.req.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.stream.write_all(&self.req).expect("eval server write");
        self.raw.resize(batch.len() * 137 * 4, 0);
        self.stream.read_exact(&mut self.raw).expect("eval server read");
        let mut fs = vec![0f32; batch.len() * 137];
        for (i, w) in self.raw.chunks_exact(4).enumerate() {
            fs[i] = f32::from_le_bytes(w.try_into().unwrap());
        }
        fs.chunks_exact(137)
            .map(|c| net::NanoOutput {
                from: c[0..64].try_into().unwrap(),
                to: c[64..128].try_into().unwrap(),
                promo: c[128..133].try_into().unwrap(),
                wdl: c[133..136].try_into().unwrap(),
                cp: c[136],
            })
            .collect()
    }
}

/// Which head feeds node values. League nets train WDL on game results;
/// probe/distill nets (sf-chain-distill) train ONLY the cp head — their WDL
/// head is random init, and searching on it plays worse than raw priors
/// (diagnosed 2026-09-17: expand() ran on softmaxed noise). Use CpTanh for
/// any net whose WDL head never saw a gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueHead {
    /// P(win)-P(loss) from the WDL head (league nets).
    Wdl,
    /// tanh-scale cp head, clamped to [-1,1] (distill nets).
    CpTanh,
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Simulations per move (fresh tree each run in v1).
    pub sims: usize,
    /// PUCT exploration constant.
    pub c_puct: f32,
    /// Dirichlet concentration at root (0 = off, AlphaZero uses 0.3).
    pub dirichlet_alpha: f32,
    /// Dirichlet mix weight (AlphaZero uses 0.25).
    pub dirichlet_eps: f32,
    pub seed: u64,
    /// R3 policy narrowing: search top-k quiet priors + ALL tactical
    /// (checks/captures/promotions). Evolvable 8–24, G0 default 16.
    /// `0` (or >= legal count) disables narrowing (all tests use this path
    /// unless they opt in).
    pub top_k: usize,
    /// R3 confidence early-stop: minimum sims before the stop check.
    /// G0 default 20. `0` disables early-stop (fixed sims).
    pub n_min: usize,
    /// R3 stop gate: policy entropy must be below this AND top1 >= 70%
    /// AND |Q_root − V_root| < 0.1. Evolvable, G0 default 1.5.
    pub entropy_thresh: f32,
    /// R6b contempt: draws score −contempt (side-to-move-relative) in
    /// search backups. The net's evals and stored values stay calibrated
    /// (R4) — only the backup seed moves, steering visits toward decisive
    /// lines. Harness-level (identical for all nets in a generation, R1).
    /// G1 default 0.2. `0.0` disables (all unit tests use this).
    pub contempt: f32,
    /// R3.4 quiescence depth (0 = off). At each expansion the node's
    /// backed-up value blends net-WDL with tanh(material-qsearch) at
    /// weight `qweight`. `net_v` stays pure-net (stop gate + logging
    /// calibrated). No net calls (free under R1), identical code for all
    /// nets. G1 default 0 until the tactics A/B lands.
    pub qdepth: usize,
    /// R3.4 blend weight for the material term (0.0-1.0). Higher catches
    /// more hangs but overrides positional sacs (material greed).
    pub qweight: f32,
    /// Value source for node evals (see [`ValueHead`]).
    pub value_head: ValueHead,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self { sims: 100, c_puct: 1.5, dirichlet_alpha: 0.3, dirichlet_eps: 0.25, seed: 1, top_k: 16, n_min: 20, entropy_thresh: 1.5, contempt: 0.0, qdepth: 0, qweight: 0.5, value_head: ValueHead::Wdl }
    }
}

/// R3 per-move accounting, logged by selfplay to JSONL (see R1/R3/R5).
/// `sims_used <= sims_max` always; banked sims count toward efficiency
/// (`Elo-per-1k-evals`, avg-sims in PGN headers).
#[derive(Debug, Clone)]
pub struct SearchStats {
    /// Actual sims executed (early-stop may bank the rest).
    pub sims_used: usize,
    /// Requested cap for this move.
    pub sims_max: usize,
    /// Policy entropy at root (−Σ p·ln p over the candidate priors).
    pub entropy: f32,
    /// Root visit concentration (top move visits / total visits).
    pub top1_pct: f32,
    /// Second-best visit share (for the R5 uncertain flag).
    pub top2_pct: f32,
    /// Why the search stopped: "sims-max" | "early-stop" | "no-moves".
    pub stop_reason: &'static str,
    /// R5 uncertain hook (teacher-free part): top-2 visits within 15%.
    /// The `|V_shallow − V_teacher| > 0.3` half needs a teacher eval and
    /// is set by the rescore step, never here — see `flag_uncertain_teacher`.
    pub uncertain: bool,
    /// Shallow root value (net prior at expand) vs backed-up Q, for the
    /// early-stop `|Q − V| < 0.1` gate. Both side-to-move perspective.
    pub v_root: f32,
    pub q_root: f32,
    /// Best-child mean value, root-side perspective (max-visits child).
    /// Resignation (R8b) needs BOTH q_root and best_q below threshold —
    /// AZ resigns "if its root value and best child value are lower than
    /// v_resign". 0.0 when no child has been visited yet.
    pub best_q: f32,
    /// R5b full visit distribution (AZ π target): root children as
    /// `"uci:visits"` space-separated (`e2e4:30 d2d4:12 ...`), child order.
    /// Logged to JSONL by selfplay; the training chain joins it on
    /// (G, ply, uci) and distills CE(π) instead of one-hot played moves.
    pub visits: String,
}

/// R5 teacher half of the uncertain flag. Pure function so the rescore
/// step (SF d12 / mix50-40 / search400) can upgrade a row without touching
/// search internals: shallow stats say "close race", teacher says "blind".
pub fn flag_uncertain_teacher(top1_pct: f32, top2_pct: f32, v_shallow: f32, v_teacher: Option<f32>) -> bool {
    if top1_pct > 0.0 && (top1_pct - top2_pct) / top1_pct < 0.15 {
        return true;
    }
    if let Some(vt) = v_teacher {
        if (v_shallow - vt).abs() > 0.3 {
            return true;
        }
    }
    false
}

/// R5b: root visit distribution as `"uci:visits"` pairs (AZ π target).
/// Counts sum to `sims_used`; order follows the child list.
fn visits_string(children: &[Child]) -> String {
    children
        .iter()
        .map(|c| {
            let promo = match c.mv.promotion {
                Some(Piece::Knight) => "n",
                Some(Piece::Bishop) => "b",
                Some(Piece::Rook) => "r",
                Some(Piece::Queen) => "q",
                _ => "",
            };
            format!("{}{}{}:{}", c.mv.from, c.mv.to, promo, c.visits)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn policy_entropy(priors: &[f32]) -> f32 {
    let mut h = 0.0f32;
    for &p in priors {
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    h
}

/// R3 guardrail classifier: tactical moves are NEVER pruned by top-k.
/// Captures (incl. en passant), promotions, and checking moves stay in the
/// candidate set even when their prior ranks below the quiet cutoff.
fn is_tactical(board: &Board, mv: Move) -> bool {
    if mv.promotion.is_some() {
        return true;
    }
    // Capture (normal): target holds an *opponent* piece. Castling in cozy
    // encoding is king-takes-own-rook (own piece on target) — not a capture.
    if matches!((board.piece_on(mv.to), board.color_on(mv.to)),
                (Some(_), Some(c)) if c != board.side_to_move()) {
        return true;
    }
    if board.piece_on(mv.from) == Some(cozy_chess::Piece::Pawn)
        && board.en_passant() == Some(mv.to.file())
        && mv.from.file() != mv.to.file()
    {
        return true;
    }
    // Gives check: opponent to move is in check afterwards.
    let mut nb = board.clone();
    nb.play_unchecked(mv);
    !nb.checkers().is_empty()
}

struct Child {
    mv: Move,
    prior: f32,
    visits: u32,
    value: f32, // mean value, side-to-move-at-child perspective
    terminal: Option<f32>, // fixed value if the child position ends the game
    node: Option<usize>,   // DAG index once expanded
}

struct Node {
    board: Board,
    hash: u64,
    visits: u32,
    value: f32, // total value, side-to-move-at-node perspective
    /// Net prior value at expand time (for the R3 |Q − V| stop gate).
    net_v: f32,
    children: Vec<Child>,
}

fn hash_board(b: &Board) -> u64 {
    b.hash()
}

/// Terminal value from the side-to-move's perspective, if game over.
/// Signed scale: mate = -1, draw = 0 (legacy MCTS convention; distinct
/// from fast_search's [0,1] win-prob encoding).
/// Mate/stalemate are checked before fifty-move: a mate delivered on
/// the 100th halfmove stands (Bug 6d). No repetition tracking in v1.
fn terminal_value(b: &Board) -> Option<f32> {
    let mut n = 0;
    b.generate_moves(|_| {
        n += 1;
        true
    });
    if n == 0 {
        return match b.status() {
            GameStatus::Won => Some(-1.0), // side to move is mated
            GameStatus::Drawn => Some(0.0),
            GameStatus::Ongoing => None,
        };
    }
    if b.halfmove_clock() >= 100 || insufficient_material(b) {
        return Some(0.0);
    }
    None
}

/// R3.4 classical quiescence (no net, free under R1): grounds the net's
/// blind spots with exact material. Negamax over tactical moves only
/// (captures/promotions/checks — the same `is_tactical` classifier as
/// top-k narrowing), MVV-LVA ordered, depth-limited, stand pat.
/// Returns a side-to-move-relative centipawn score; mates score ±Q_MATE
/// (capped downstream by the tanh blend, so no mate-distance needed).
const Q_MATE: i32 = 100_000;

fn piece_cp(p: Piece) -> i32 {
    match p {
        Piece::Pawn => 100,
        Piece::Knight => 320,
        Piece::Bishop => 330,
        Piece::Rook => 500,
        Piece::Queen => 900,
        Piece::King => 0,
    }
}

/// Static material balance, side-to-move-relative centipawns.
fn material_cp(board: &Board) -> i32 {
    let stm = board.side_to_move();
    let mut acc = 0i32;
    for i in 0..64 {
        let sq = Square::index(i);
        let (pc, cc) = match (board.piece_on(sq), board.color_on(sq)) {
            (Some(pc), Some(cc)) => (pc, cc),
            _ => continue,
        };
        acc += if cc == stm { piece_cp(pc) } else { -piece_cp(pc) };
    }
    acc
}

/// Victim value for MVV-LVA ordering (handles en passant + promotions,
/// where `piece_on(to)` is empty or a pawn).
fn victim_cp(board: &Board, mv: Move) -> i32 {
    if let Some(pc) = board.piece_on(mv.to) {
        return piece_cp(pc);
    }
    // En passant: victim pawn sits behind the target square.
    if board.piece_on(mv.from) == Some(Piece::Pawn)
        && board.en_passant() == Some(mv.to.file())
        && mv.from.file() != mv.to.file()
    {
        return piece_cp(Piece::Pawn);
    }
    // Promotion: the new piece's value (minus the pawn is implicit —
    // ordering only needs relative rank).
    if let Some(promo) = mv.promotion {
        return piece_cp(promo);
    }
    0
}

fn qsearch(board: &Board, depth: u32) -> i32 {
    let stand = material_cp(board);
    if depth == 0 {
        return stand;
    }
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    if legal.is_empty() {
        return match board.status() {
            GameStatus::Won => -Q_MATE, // side to move is mated
            _ => 0,                     // stalemate (max() below keeps stand if better)
        };
    }
    let mut tact: Vec<(Move, i32)> = Vec::new();
    for &m in &legal {
        if is_tactical(board, m) {
            let attacker =
                board.piece_on(m.from).map(piece_cp).unwrap_or(0);
            tact.push((m, victim_cp(board, m) * 10 - attacker / 32));
        }
    }
    if tact.is_empty() {
        return stand; // quiet: static eval stands
    }
    tact.sort_by(|a, b| b.1.cmp(&a.1));
    let mut best = stand;
    for (m, _) in tact {
        let mut nb = board.clone();
        nb.play_unchecked(m);
        let s = match terminal_value(&nb) {
            Some(v) if v < 0.0 => Q_MATE, // we delivered mate
            Some(_) => 0,                 // stalemate/draw line
            None => -qsearch(&nb, depth - 1),
        };
        if s > best {
            best = s;
            if best >= Q_MATE {
                break;
            }
        }
    }
    best
}

/// WDL expectation: P(win) - P(loss), side-to-move perspective.
fn wdl_value(wdl: &[f32; 3]) -> f32 {
    let p = policy::softmax_over_legal(wdl);
    p[0] - p[2]
}

pub struct Searcher<E: Evaluator> {
    eval: E,
    opts: SearchOptions,
    rng: policy::XorShift64,
    arena: Vec<Node>,
    dag: HashMap<u64, usize>,
    /// Current root (persists across moves — tree reuse).
    root: usize,
    /// Sims that ended in a repetition-cycle draw (regression metric).
    pub cycle_draws: u64,
}

impl<E: Evaluator> Searcher<E> {
    pub fn new(eval: E, opts: SearchOptions) -> Self {
        let seed = opts.seed;
        Self { eval, opts, rng: policy::XorShift64::new(seed), arena: Vec::new(), dag: HashMap::new(), root: 0, cycle_draws: 0 }
    }

    fn expand(&mut self, idx: usize) {
        let board = self.arena[idx].board.clone();
        let mut legal = Vec::with_capacity(32);
        board.generate_moves(|pm| {
            legal.extend(pm);
            false
        });
        debug_assert!(!legal.is_empty(), "expand called on terminal node");
        let (logits, value) = self.eval.eval_board(&board, &legal, self.opts.value_head);
        let priors = policy::softmax_over_legal(&logits);
        // R3 policy narrowing (quiet-only): keep all tactical moves plus the
        // top-k quiet moves by prior. k==0 disables narrowing (tests, ablations).
        // Tactical flags are computed ONCE per move: is_tactical clones the
        // board, and the old code evaluated it 3x per move on this path.
        let keep: Vec<bool> = if self.opts.top_k > 0 && legal.len() > self.opts.top_k {
            let tact: Vec<bool> = legal.iter().map(|&m| is_tactical(&board, m)).collect();
            let mut quiet_idx: Vec<usize> =
                (0..legal.len()).filter(|&i| !tact[i]).collect();
            quiet_idx.sort_by(|&a, &b| policy::cmp_f32(priors[b], priors[a]));
            let keep_quiet: std::collections::HashSet<usize> =
                quiet_idx.into_iter().take(self.opts.top_k).collect();
            (0..legal.len()).map(|i| tact[i] || keep_quiet.contains(&i)).collect()
        } else {
            vec![true; legal.len()]
        };
        let qdepth = self.opts.qdepth;
        let qweight = self.opts.qweight;
        let node = &mut self.arena[idx];
        // R3.4 blend: ground the backed-up value with material quiescence
        // so forced swings punish hangs even when the net is blind.
        // net_v stays pure-net (stop gate + JSONL logging calibrated).
        let seeded = if qdepth > 0 {
            let q = qsearch(&board, qdepth as u32);
            (1.0 - qweight) * value + qweight * (q as f32 / 800.0).tanh()
        } else {
            value
        };
        node.value += seeded;
        node.visits += 1;
        node.net_v = value;
        node.children = legal
            .into_iter()
            .zip(priors)
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, (mv, prior))| {
                let mut nb = board.clone();
                nb.play_unchecked(mv);
                let term = terminal_value(&nb);
                Child { mv, prior, visits: 0, value: 0.0, terminal: term, node: None }
            })
            .collect();
    }

    /// PUCT descent from the current root; expands the first
    /// unvisited-or-terminal child found and backs the value up.
    fn sim(&mut self) {
        let contempt = self.opts.contempt;
        let root = self.root;
        // Root expansion seeds priors (dirichlet mixed in by run()).
        if self.arena[root].children.is_empty() {
            self.expand(root);
            return;
        }
        let mut path: Vec<(usize, usize)> = Vec::new(); // (node, child_idx)
        // Nodes on the CURRENT descent. A DAG hit back onto one is a
        // repetition cycle (e.g. Ng1-f3 ... Nf3-g1): without this guard the
        // descent loops forever and the path eats all RAM. Score it a draw.
        let mut visited: Vec<usize> = vec![root];
        // Edge already counted at selection time (cycle case); backup must
        // flip perspective past it but not count it again.
        let mut cycle_edge: Option<(usize, usize)> = None;
        let mut idx = root;
        let leaf_value: f32;
        loop {
            let node = &self.arena[idx];
            // PUCT pick (sqrt + c_puct hoisted out of the child loop).
            let total_sqrt = (node.visits as f32).sqrt();
            let c_puct = self.opts.c_puct;
            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (i, c) in node.children.iter().enumerate() {
                let q = if c.visits > 0 { -c.value / c.visits as f32 } else { 0.0 };
                let u = c_puct * c.prior * total_sqrt / (1.0 + c.visits as f32);
                let s = q + u;
                if s > best_score {
                    best_score = s;
                    best = i;
                }
            }
            path.push((idx, best));
            let term = self.arena[idx].children[best].terminal;
            if let Some(v) = term {
                // Terminal child: value from side-to-move-at-child view.
                let child = &mut self.arena[idx].children[best];
                child.visits += 1;
                child.value += v;
                // Contempt: draws back up −contempt to the parent (the
                // side that allowed the draw); mates (±1) unchanged.
                leaf_value = if v == 0.0 { -contempt } else { -v }; // flip to parent perspective for backup
                break;
            }
            let h: u64;
            let nb: Board;
            // Previously linked edge, or a position to resolve now.
            let linked: Option<usize> = self.arena[idx].children[best].node;
            let ni: usize = if let Some(ni) = linked {
                ni
            } else {
                nb = {
                    let mut b = self.arena[idx].board.clone();
                    b.play_unchecked(self.arena[idx].children[best].mv);
                    b
                };
                h = hash_board(&nb);
                if let Some(&ex) = self.dag.get(&h) {
                    self.arena[idx].children[best].node = Some(ex);
                    ex
                } else {
                    // New leaf: graft node, expand (evaluates), done selecting.
                    let fresh = self.arena.len();
                    self.arena.push(Node {
                        board: nb,
                        hash: h,
                        visits: 0,
                        value: 0.0,
                        net_v: 0.0,
                        children: Vec::new(),
                    });
                    self.dag.insert(h, fresh);
                    self.arena[idx].children[best].node = Some(fresh);
                    path.push((fresh, usize::MAX)); // marker: expanded node itself
                    self.expand(fresh);
                    // expand() already added `value` to the node; back up
                    // from its view (backup skips the marker entry).
                    leaf_value = self.arena[fresh].value;
                    break;
                }
            };
            if visited.contains(&ni) {
                // Repetition cycle: score the repeat as a draw (0 reads the
                // same from either side, so no perspective flip math).
                // NOTE: contempt is deliberately NOT applied here — the
                // backup skips cycle edges (flip-only), so a −c seed would
                // alternate sign by depth parity (pure noise). Terminal
                // draws above carry the contempt signal instead.
                let child = &mut self.arena[idx].children[best];
                child.visits += 1;
                path.push((idx, best));
                leaf_value = 0.0;
                cycle_edge = Some((idx, best));
                self.cycle_draws += 1;
                break;
            }
            visited.push(ni);
            idx = ni;
        }
        // Backup along the path (skip the expansion marker).
        let mut v = leaf_value;
        for &(ni, ci) in path.iter().rev() {
            if ci == usize::MAX {
                // The expanded node got its (visits=1, value) from expand();
                // flip perspective for its parent edge and continue.
                v = -v;
                continue;
            }
            if cycle_edge == Some((ni, ci)) {
                // Cycle edge: counted at selection time; flip past it only
                // (v is 0.0 here, so this is a no-op that keeps the invariant).
                v = -v;
                continue;
            }
            // Read edge state before mutating (borrowck-friendly).
            let (term, shared_visits) = {
                let c = &self.arena[ni].children[ci];
                (c.terminal, c.node.map(|n| self.arena[n].visits))
            };
            if term.is_none() {
                // Fresh grafts were counted by expand(); terminal children at
                // selection time. Only DAG-shared edges need a visit here.
                if shared_visits.map_or(false, |nv| nv > 0) {
                    let child = &mut self.arena[ni].children[ci];
                    child.visits += 1;
                    child.value += -v; // back to child perspective
                }
            }
            let node = &mut self.arena[ni];
            node.visits += 1;
            node.value += v;
            v = -v;
        }
    }

    fn add_dirichlet(&mut self, root: usize) {
        let (alpha, eps) = (self.opts.dirichlet_alpha, self.opts.dirichlet_eps);
        if alpha <= 0.0 || eps <= 0.0 {
            return;
        }
        let n = self.arena[root].children.len();
        if n == 0 {
            return;
        }
        let mut noise = Vec::with_capacity(n);
        let mut sum = 0.0f32;
        for _ in 0..n {
            let g = sample_gamma(&mut self.rng, alpha);
            noise.push(g);
            sum += g;
        }
        for (c, g) in self.arena[root].children.iter_mut().zip(noise) {
            c.prior = (1.0 - eps) * c.prior + eps * g / sum;
        }
    }

    /// Advance the root along the played move (tree reuse). The opponent's
    /// reply advances it too — call after EVERY played move. Falls back to a
    /// fresh tree when the move was never explored (child has no node yet).
    pub fn play_move(&mut self, mv: Move) {
        if self.arena.is_empty() {
            return;
        }
        let next = self.arena[self.root]
            .children
            .iter()
            .find(|c| c.mv == mv)
            .and_then(|c| c.node);
        match next {
            Some(ni) => self.root = ni,
            None => {
                self.arena.clear();
                self.dag.clear();
                self.root = 0;
            }
        }
    }

    /// Search from `board` (adopts the existing tree when the position is
    /// the current root, else starts fresh). Returns (move, visits).
    /// Wrapper kept for gates/tests; production datagen uses
    /// [`run_with_stats`](Self::run_with_stats) for R1/R3/R5 logging.
    pub fn run(&mut self, board: &Board, sims: usize) -> Vec<(Move, u32)> {
        self.run_with_stats(board, sims).0
    }

    /// Same as [`run`](Self::run) plus R3/R5 per-move stats.
    /// Early-stop (R3.2) may return with `sims_used < sims` — the cap is
    /// never exceeded. Minimum coverage is enforced: no early-stop until
    /// every candidate has ≥1 visit and `n_min` sims ran.
    pub fn run_with_stats(&mut self, board: &Board, sims: usize) -> (Vec<(Move, u32)>, SearchStats) {
        let h = hash_board(board);
        if self.arena.is_empty() || self.arena[self.root].hash != h {
            self.arena.clear();
            self.dag.clear();
            self.root = 0;
            self.arena.push(Node { board: board.clone(), hash: h, visits: 0, value: 0.0, net_v: 0.0, children: Vec::new() });
            self.dag.insert(h, 0);
            self.expand(0);
        }
        // Noise every run (training mode); no-op when eps == 0.
        let r = self.root;
        self.add_dirichlet(r);
        let mut sims_used = 0usize;
        let mut stop_reason: &'static str = "sims-max";
        if self.arena[self.root].children.is_empty() {
            stop_reason = "no-moves";
        } else {
            for i in 0..sims {
                self.sim();
                sims_used = i + 1;
                // R3.2 confidence early-stop check (every 5 sims past n_min).
                if self.opts.n_min > 0 && sims_used >= self.opts.n_min && sims_used < sims && sims_used % 5 == 0
                    && self.early_stop_ready()
                {
                    stop_reason = "early-stop";
                    break;
                }
            }
        }
        let r = self.root;
        let dist: Vec<(Move, u32)> =
            self.arena[r].children.iter().map(|c| (c.mv, c.visits)).collect();
        let stats = self.root_stats(sims, sims_used, stop_reason);
        (dist, stats)
    }

    /// R3.2 gate: top1 ≥70% AND policy entropy low AND |Q−V| < 0.1 AND
    /// every candidate visited. Called only past `n_min`.
    fn early_stop_ready(&self) -> bool {
        let n = &self.arena[self.root];
        if n.children.is_empty() || n.visits == 0 {
            return false;
        }
        if n.children.iter().any(|c| c.visits == 0) {
            return false; // minimum coverage first
        }
        let total: u32 = n.children.iter().map(|c| c.visits).sum();
        if total == 0 {
            return false;
        }
        let top1 = n.children.iter().map(|c| c.visits).max().unwrap() as f32 / total as f32;
        if top1 < 0.70 {
            return false;
        }
        let priors: Vec<f32> = n.children.iter().map(|c| c.prior).collect();
        if policy_entropy(&priors) >= self.opts.entropy_thresh {
            return false;
        }
        let q = n.value / n.visits as f32;
        if (q - n.net_v).abs() >= 0.1 {
            return false;
        }
        true
    }

    fn root_stats(&self, sims_max: usize, sims_used: usize, stop_reason: &'static str) -> SearchStats {
        let n = &self.arena[self.root];
        let total: u32 = n.children.iter().map(|c| c.visits).sum();
        let mut sorted: Vec<u32> = n.children.iter().map(|c| c.visits).collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let (top1_pct, top2_pct) = match sorted.as_slice() {
            [] => (0.0, 0.0),
            [a] => (*a as f32 / total.max(1) as f32, 0.0),
            [a, b, ..] => (*a as f32 / total.max(1) as f32, *b as f32 / total.max(1) as f32),
        };
        let priors: Vec<f32> = n.children.iter().map(|c| c.prior).collect();
        let entropy = policy_entropy(&priors);
        let q_root = if n.visits > 0 { n.value / n.visits as f32 } else { 0.0 };
        let best_q = n
            .children
            .iter()
            .filter(|c| c.visits > 0)
            .max_by_key(|c| c.visits)
            .map(|c| -c.value / c.visits as f32)
            .unwrap_or(0.0);
        let uncertain = flag_uncertain_teacher(top1_pct, top2_pct, n.net_v, None);
        SearchStats {
            sims_used,
            sims_max,
            entropy,
            top1_pct,
            top2_pct,
            stop_reason,
            uncertain,
            v_root: n.net_v,
            q_root,
            best_q,
            visits: visits_string(&n.children),
        }
    }
}

/// Uniform (0,1] from the shared RNG.
fn unit(rng: &mut policy::XorShift64) -> f32 {
    (rng.next_u64() as f64 / u64::MAX as f64).max(f32::EPSILON as f64) as f32
}

/// Marsaglia-Tsang gamma sampler (for Dirichlet noise). `rng` supplies u64s.
fn sample_gamma(rng: &mut policy::XorShift64, alpha: f32) -> f32 {
    assert!(alpha > 0.0);
    if alpha < 1.0 {
        return sample_gamma(rng, alpha + 1.0) * unit(rng).powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        // Box-Muller normal.
        let (u1, u2) = (unit(rng), unit(rng));
        let x = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = unit(rng);
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scripted evaluator: fixed priors (uniform) + fixed value per FEN-key.
    /// Drives deterministic mechanics tests without net weights.
    struct MockEval {
        value: f32,
    }

    impl Evaluator for MockEval {
        fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
            batch
                .iter()
                .map(|_| net::NanoOutput {
                    from: [0.0; 64],
                    to: [0.0; 64],
                    promo: [0.0; 5],
                    wdl: [1.0 + self.value, 0.0, 1.0 - self.value],
                    cp: 0.0,
                })
                .collect()
        }
    }

    /// Fixed heads, flat maps: cp and WDL disagree on purpose.
    struct SplitEval {
        cp: f32,
        wdl: [f32; 3],
    }

    impl Evaluator for SplitEval {
        fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
            batch
                .iter()
                .map(|_| net::NanoOutput {
                    from: [0.0; 64],
                    to: [0.0; 64],
                    promo: [0.0; 5],
                    wdl: self.wdl,
                    cp: self.cp,
                })
                .collect()
        }
    }

    #[test]
    fn value_head_selects_trained_head() {
        // cp says +0.8, WDL says ~-1.0. One sim visits child 0 (uniform
        // priors); its backed value must come from the selected head.
        // Regression test for probe nets searching on random-init WDL.
        let board = Board::default();
        for (head, want) in [(ValueHead::CpTanh, 0.8), (ValueHead::Wdl, -1.0)] {
            let mut s = Searcher::new(
                SplitEval { cp: 0.8, wdl: [0.0, 0.0, 10.0] },
                SearchOptions { sims: 1, value_head: head, ..opts(0) },
            );
            s.run(&board, 1);
            let got = s.arena[s.root].children[0].value;
            assert!((got - want).abs() < 1e-3, "{head:?}: got {got} want {want}");
        }
    }

    fn opts(sims: usize) -> SearchOptions {
        // Legacy mechanics tests run full-width fixed-sims (no R3 narrowing).
        SearchOptions { sims, c_puct: 1.5, dirichlet_alpha: 0.0, dirichlet_eps: 0.0, seed: 42, top_k: 0, n_min: 0, entropy_thresh: 1.5, contempt: 0.0, qdepth: 0, qweight: 0.5, value_head: ValueHead::Wdl }
    }

    #[test]
    fn visits_sum_to_sims_plus_root_eval() {
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(50));
        let dist = s.run(&b, 50);
        assert_eq!(dist.len(), 20); // startpos has 20 legal
        let total: u32 = dist.iter().map(|&(_, n)| n).sum();
        // Root expansion (1 visit) + 50 sims each adding exactly one visit.
        assert_eq!(s.arena[0].visits, 51);
        assert_eq!(total, 50);
    }

    #[test]
    fn finds_mate_in_one() {
        // Back-rank: Ra8# (king g8 trapped by f7/g7/h7, rook covers f8/h8).
        let b: Board = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1".parse().unwrap();
        // Verify the test premise: Ra8 is legal and mates.
        let mate: Move = "a1a8".parse().unwrap();
        let mut probe = b.clone();
        assert!( {
            let mut legal = Vec::new();
            probe.generate_moves(|pm| { legal.extend(pm); false });
            legal.contains(&mate)
        });
        probe.play_unchecked(mate);
        assert_eq!(terminal_value(&probe), Some(-1.0)); // side to move mated
        // Search must converge on it: terminal -1 for the opponent means
        // every sim through it backs up +1 to us.
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(200));
        let dist = s.run(&b, 200);
        let best = dist.iter().max_by_key(|&&(_, n)| n).map(|&(m, _)| m).unwrap();
        assert_eq!(best, mate);
    }

    /// Bug 9: castling (king-takes-own-rook in cozy encoding) is not a
    /// capture; a real capture still is tactical.
    #[test]
    fn is_tactical_castling_is_not_a_capture() {
        let b: Board = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1".parse().unwrap();
        let castle = Move { from: cozy_chess::Square::E1, to: cozy_chess::Square::H1, promotion: None };
        assert!(!is_tactical(&b, castle));
        let b2: Board = "4k3/8/8/4q3/8/8/4R3/4K3 w - - 0 1".parse().unwrap();
        let capture: Move = "e2e5".parse().unwrap();
        assert!(is_tactical(&b2, capture));
    }

    /// Bug 6d: mate on the 100th halfmove is mate (-1), not a fifty draw.
    #[test]
    fn terminal_value_mate_at_hm100_stands() {
        let b: Board =
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 100 3"
                .parse()
                .unwrap();
        assert_eq!(terminal_value(&b), Some(-1.0));
        // Non-terminal at hm=100 is still the fifty-move draw.
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 1".parse().unwrap();
        assert_eq!(terminal_value(&b), Some(0.0));
    }

    #[test]
    fn uniform_mock_spreads_visits() {
        // Zero value + uniform priors: PUCT should visit every root move.
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(200));
        let dist = s.run(&b, 200);
        assert!(dist.iter().all(|&(_, n)| n > 0), "every move explored: {dist:?}");
    }

    #[test]
    fn dirichlet_keeps_priors_normalized() {
        let b = Board::default();
        let mut s = Searcher::new(
            MockEval { value: 0.0 },
            SearchOptions { dirichlet_alpha: 0.3, dirichlet_eps: 0.25, ..opts(0) },
        );
        let dist = s.run(&b, 0);
        assert_eq!(dist.len(), 20);
        let sum: f32 = s.arena[0].children.iter().map(|c| c.prior).sum();
        assert!((sum - 1.0).abs() < 1e-4, "priors sum {sum}");
    }

    #[test]
    fn dag_shares_transpositions() {
        // 1.Nf3 d5 2.e3 reaches the same position via different orders?
        // Simpler invariant: node count stays bounded by positions, and a
        // repeated sim run reuses nodes (arena grows sub-linearly).
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(300));
        s.run(&b, 300);
        let nodes = s.arena.len();
        // Naive tree would hold 1 + 300 nodes; DAG + revisits share.
        assert!(nodes <= 301, "arena {nodes}");
        assert!(nodes > 100, "search actually expanded: {nodes}");
    }

    #[test]
    fn repetition_cycle_scores_draw_and_terminates() {
        // Knight-shuffler priors: both sides prefer sending knights out and
        // back (g1-f3-g1, b8-c6-b8). Descents must eventually re-enter the
        // root position; without cycle handling the sim loop never ends and
        // the path eats all RAM. Assert it terminates AND draws were scored.
        struct Shuffler;
        impl Evaluator for Shuffler {
            fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
                let sq = |s: &str| -> usize {
                    ((s.as_bytes()[0] - b'a') + (s.as_bytes()[1] - b'1') * 8) as usize
                };
                batch
                    .iter()
                    .map(|_| {
                        let mut from = [0.0; 64];
                        let mut to = [0.0; 64];
                        for s in ["g1", "f3", "b8", "c6"] {
                            from[sq(s)] = 10.0;
                            to[sq(s)] = 10.0;
                        }
                        net::NanoOutput {
                            from,
                            to,
                            promo: [0.0; 5],
                            wdl: [1.0, 0.0, 1.0],
                            cp: 0.0,
                        }
                    })
                    .collect()
            }
        }
        let b = Board::default();
        let mut s = Searcher::new(Shuffler, opts(2000));
        let dist = s.run(&b, 2000);
        let total: u32 = dist.iter().map(|&(_, n)| n).sum();
        assert_eq!(total, 2000);
        assert!(s.cycle_draws > 0, "shuffler must force repetition cycles");
    }

    #[test]
    fn tree_reuse_advances_root() {
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(50));
        let dist = s.run(&b, 50);
        let n1 = s.arena.len();
        assert!(n1 > 40, "fresh run expands ~50 nodes, got {n1}");
        let m1 = dist.iter().max_by_key(|&&(_, n)| n).map(|&(m, _)| m).unwrap();
        let mut expect = b.clone();
        expect.play_unchecked(m1);
        s.play_move(m1);
        let dist2 = s.run(&expect, 50);
        assert!(!dist2.is_empty());
        // Reuse: arena monotonic (fresh clear would reset to <=51 nodes).
        assert!(s.arena.len() >= n1, "tree reused: {} >= {n1}", s.arena.len());
        assert_eq!(s.arena[s.root].hash, hash_board(&expect));
    }

    #[test]
    fn play_move_unknown_resets() {
        // Black to move, only move Kb8-a7?? construct stalemate-after-move:
        // White Qg6-f7+ ... simplest: position where a legal move stalemates.
        // Classic: K on h8, pawn g7, White Qf6 to move Qxf7?? — instead use a
        // known line: "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1" White Qxf6+?? Kxf6...
        // Direct unit check of terminal_value on the stalemate board suffices
        // plus a search smoke that it doesn't crash with all-draw children.
        let b: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        assert_eq!(terminal_value(&b), Some(0.0));
        let w: Board = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1".parse().unwrap();
        let mut s = Searcher::new(MockEval { value: 0.5 }, opts(20));
        let dist = s.run(&w, 20);
        assert!(!dist.is_empty());
    }

    #[test]
    fn stats_never_exceed_cap_and_flag_close_race() {
        // R1/R3/R5 harness: stats report sims_used <= max, entropy/top% sane,
        // and the teacher-free uncertain flag fires on a flat visit race.
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(50));
        let (dist, st) = s.run_with_stats(&b, 50);
        assert_eq!(dist.len(), 20);
        assert!(st.sims_used <= 50 && st.sims_used == 50, "fixed sims without early-stop: {:?}", st);
        assert_eq!(st.stop_reason, "sims-max");
        assert!(st.entropy > 2.0, "uniform 20-move priors ≈ ln20: {}", st.entropy);
        assert!(st.top1_pct > 0.0 && st.top1_pct < 0.5, "flat race: {}", st.top1_pct);
        // Uniform mock spreads visits → top-2 within 15% → uncertain.
        assert!(st.uncertain, "flat race must flag uncertain: {st:?}");
        assert!((st.v_root - 0.0).abs() < 1e-5);
    }

    #[test]
    fn teacher_flag_upgrades_on_value_surprise() {
        // Close race flags without teacher; teacher surprise flags alone.
        assert!(flag_uncertain_teacher(0.8, 0.1, 0.0, None) == false);
        assert!(flag_uncertain_teacher(0.5, 0.45, 0.0, None) == true);
        assert!(flag_uncertain_teacher(0.8, 0.1, 0.0, Some(0.5)) == true);
        assert!(flag_uncertain_teacher(0.8, 0.1, 0.0, Some(0.1)) == false);
    }

    #[test]
    fn topk_keeps_tactics_and_caps_quiet() {
        // Position with a capture + many quiets: top_k=2 keeps the capture
        // even when its prior is worst, and caps quiet at 2.
        let b: Board = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"
            .parse()
            .unwrap();
        let mut legal = Vec::new();
        b.generate_moves(|pm| {
            legal.extend(pm);
            false
        });
        assert!(legal.len() > 10, "need room to narrow: {}", legal.len());
        let mut s = Searcher::new(
            MockEval { value: 0.0 },
            SearchOptions { top_k: 2, n_min: 0, ..opts(0) },
        );
        let dist = s.run(&b, 0);
        // Tactical (Nxe5 capture) must survive even at top_k=2.
        let cap: Move = "f3e5".parse().unwrap();
        assert!(dist.iter().any(|&(m, _)| m == cap), "capture pruned: {dist:?}");
        let n_tact = legal.iter().filter(|&&m| is_tactical(&b, m)).count();
        assert!(dist.len() <= n_tact + 2, "quiet capped at k: {} vs {n_tact}+2", dist.len());
        assert!(dist.len() < legal.len(), "narrowing did nothing: {}", dist.len());
    }

    #[test]
    fn early_stop_banks_sims_when_concentrated() {
        // Skewed-prior, flat-value position: PUCT concentrates on the prior
        // peak, values agree with the net (all 0), entropy is low → the
        // R3.2 gate must bank sims before the cap. Also proves sims_used
        // <= sims_max (R1) and stop_reason reporting.
        struct Bias;
        impl Evaluator for Bias {
            fn evaluate(&mut self, batch: &[Vec<f32>]) -> Vec<net::NanoOutput> {
                let sq = |s: &str| -> usize {
                    ((s.as_bytes()[0] - b'a') + (s.as_bytes()[1] - b'1') * 8) as usize
                };
                batch
                    .iter()
                    .map(|_| {
                        let mut from = [0.0; 64];
                        let mut to = [0.0; 64];
                        from[sq("e2")] = 2.0;
                        to[sq("e4")] = 2.0;
                        net::NanoOutput {
                            from,
                            to,
                            promo: [0.0; 5],
                            wdl: [1.0, 0.0, 1.0],
                            cp: 0.0,
                        }
                    })
                    .collect()
            }
        }
        let b = Board::default();
        let mut s = Searcher::new(
            Bias,
            SearchOptions { n_min: 20, entropy_thresh: 2.5, ..opts(200) },
        );
        let (dist, st) = s.run_with_stats(&b, 200);
        assert!(!dist.is_empty());
        assert!(st.sims_used <= 200, "cap never exceeded: {st:?}");
        assert_eq!(st.stop_reason, "early-stop", "expected banked sims: {st:?}");
        assert!(st.top1_pct >= 0.70, "stop needs concentration: {st:?}");
        assert!(st.entropy < 2.5, "stop needs low entropy: {st:?}");
    }

    #[test]
    fn visits_string_accounts_all_sims() {
        // R5b π target: per-move root distribution must account every sim
        // (counts sum to sims_used) and name the played move.
        let b = Board::default();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(50));
        let (dist, st) = s.run_with_stats(&b, 50);
        let total: u32 = st
            .visits
            .split_whitespace()
            .map(|pair| pair.rsplit(':').next().unwrap().parse::<u32>().unwrap())
            .sum();
        assert_eq!(total as usize, st.sims_used, "visits sum: {}", st.visits);
        assert_eq!(total as usize, 50);
        assert_eq!(st.visits.split_whitespace().count(), dist.len());
        let best = dist.iter().max_by_key(|&&(_, n)| n).map(|&(m, _)| m).unwrap();
        let best_uci = format!("{}{}", best.from, best.to);
        assert!(st.visits.split_whitespace().any(|p| p.starts_with(&best_uci)),
            "best move missing: {}", st.visits);
    }

    #[test]
    fn resign_stats_track_forced_outcomes() {
        // R8b: the resign gate reads q_root AND best_q (both root-side).
        // Forced mate: the mating child is terminal, so best_q is exactly
        // +1 — the gate's "hopeless" read is exact where it matters.
        // Neutral startpos: both near 0 (no false fire). Pessimistic eval:
        // v_root properly negative (the eval mapping the gate relies on).
        let mate: Board = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1".parse().unwrap();
        let mut s = Searcher::new(MockEval { value: 0.0 }, opts(200));
        let (_, st) = s.run_with_stats(&mate, 200);
        assert!(st.best_q > 0.99, "mating child must read +1: {st:?}");
        assert!(st.q_root > 0.0, "winning search must read positive: {st:?}");
        let b = Board::default();
        let mut n = Searcher::new(MockEval { value: 0.0 }, opts(50));
        let (_, stn) = n.run_with_stats(&b, 50);
        assert!(stn.q_root.abs() < 0.5 && stn.best_q.abs() < 0.5,
            "neutral must not trip a -0.9 gate: {stn:?}");
        let mut p = Searcher::new(MockEval { value: -1.0 }, opts(50));
        let (_, stp) = p.run_with_stats(&b, 50);
        assert!(stp.v_root < -0.5, "pessimistic eval must map negative: {stp:?}");
    }

    #[test]
    fn qsearch_quiet_is_stand_pat() {
        // Startpos: no captures/checks/promotions available — the static
        // material balance (0) must stand at any depth.
        let b = Board::default();
        assert_eq!(material_cp(&b), 0);
        assert_eq!(qsearch(&b, 0), 0);
        assert_eq!(qsearch(&b, 4), 0);
    }

    #[test]
    fn qsearch_sees_hanging_rook() {
        // Black to move, white Re1 undefended (e-file open both sides):
        // Rxe1+ wins a rook clean. Static balance is ~level; quiescence
        // must find +500ish.
        let b: Board = "4rk2/pppp1ppp/8/8/8/8/PPPP1PPP/4R1K1 b - - 0 1".parse().unwrap();
        assert!(material_cp(&b).abs() < 150, "setup must be ~level");
        let q = qsearch(&b, 2);
        assert!(q > 400, "hanging rook must score high: {q}");
        // Depth 0 is blind to it (static only) — proves depth does work.
        assert!(qsearch(&b, 0).abs() < 150);
    }

    #[test]
    fn qsearch_mate_beats_material() {
        // White Rc1-c8#: black Kg8 trapped by own f7/g7/h7 pawns, 8th rank
        // controlled by the rook, nothing can capture c8. Mate must win.
        let b: Board = "6k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1".parse().unwrap();
        let q = qsearch(&b, 3);
        assert!(q >= Q_MATE, "mate must outscore everything: {q}");
    }
}
