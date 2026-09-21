//! Lightweight tapered eval, side-to-move-relative centipawns.
//! Material P=100 N=325 B=325 R=500 Q=975, king=20000 guard (cancels in
//! practice; keeps victim/attacker math from ever dividing by zero and flags
//! king-capture bugs), Michniewski-style MG tables + EG rows, tempo +12 MG,
//! bishop-pair +50 MG. Phase = 4*(N+B) + 2*R + Q capped at 24.
//!
//! P2a additions (report `01_eval_params.md` Phase-B/C):
//! - Pawn structure: isolated -20 MG, doubled -15 MG (each afflicted pawn),
//!   passed-pawn ramp by own-relative rank 2..8 MG {0,2,15,22,64,166,284} /
//!   EG {0,38,36,50,81,184,269} (report 01 values, pinned below).
//! - Pawn-hash cache: direct-mapped 1024-entry table keyed by a pawn-only
//!   hash (wrapping-multiply mix of the two pawn bitboards). cozy-chess
//!   `Board::hash()` covers ALL pieces so it is NOT used; the cached value
//!   is the white-minus-black differential (side-independent), so stm is
//!   deliberately excluded from the key (applied as a sign outside) which
//!   doubles the hit rate across plies. Thread-local table (proto is
//!   single-threaded); global atomic hit/miss counters for tests.
//! - Mobility: per-piece safe-attack counts (pseudo-attacks minus own
//!   occupancy minus squares attacked by enemy pawns) times compact linear
//!   slopes N/B/R/Q = 6/5/4/2 cp per square, MG and EG alike
//!   (taper-neutral). Shape follows Stockfish classical MobilityBonus
//!   (diminishing positive returns, N steepest / Q flattest over the usual
//!   2..8-count operating range); SF's curve is nonlinear and
//!   version-dependent, so we pin its first-order slopes here for speed.
//!   Plus knight-defended-by-own-pawn micro-bonus +8 and exposed-minor
//!   (N/B on an enemy-pawn-attacked square with no own-pawn cover) -12.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_chess::{
    BitBoard, Board, Color, Piece, Square, get_bishop_moves, get_knight_moves,
    get_pawn_attacks, get_rook_moves,
};

pub const PAWN_CP: i32 = 100;
pub const KNIGHT_CP: i32 = 325;
pub const BISHOP_CP: i32 = 325;
pub const ROOK_CP: i32 = 500;
pub const QUEEN_CP: i32 = 975;
/// Guard value: never realized on the board (king can't be captured).
pub const KING_CP: i32 = 20_000;

pub const TEMPO_MG: i32 = 12;
pub const BISHOP_PAIR_MG: i32 = 50;

/// P2a pawn-structure weights (report 01 values, pinned).
/// Isolated/doubled hit every afflicted pawn (a doubled pair = 2 x -15).
pub const ISOLATED_PAWN_MG: i32 = -20;
pub const DOUBLED_PAWN_MG: i32 = -15;
/// Passed-pawn ramp indexed by own-relative rank 2..8 (index 0 = rank 2).
pub const PASSED_PAWN_MG: [i32; 7] = [0, 2, 15, 22, 64, 166, 284];
pub const PASSED_PAWN_EG: [i32; 7] = [0, 38, 36, 50, 81, 184, 269];

/// P2a mobility slopes: cp per safe attack square (linearised SF
/// MobilityBonus shape: N steepest, Q flattest). MG == EG (taper-neutral).
pub const MOB_N_MG: i32 = 6;
pub const MOB_N_EG: i32 = 6;
pub const MOB_B_MG: i32 = 5;
pub const MOB_B_EG: i32 = 5;
pub const MOB_R_MG: i32 = 4;
pub const MOB_R_EG: i32 = 4;
pub const MOB_Q_MG: i32 = 2;
pub const MOB_Q_EG: i32 = 2;
/// Knight defended by its own pawn (micro-bonus) / N-B on an
/// enemy-pawn-attacked square with no own-pawn cover (exposed penalty).
pub const KNIGHT_PAWN_DEF_MG: i32 = 8;
pub const KNIGHT_PAWN_DEF_EG: i32 = 8;
pub const MINOR_EXPOSED_MG: i32 = -12;
pub const MINOR_EXPOSED_EG: i32 = -12;

// ================= P3a: tunable parameter vector =================
// Report 02 §5: 30 params (values mg+eg, tempo, bishop-pair, rook terms,
// passer additive, mobility slopes, king terms, PST anchors, pawn structure).
// DEFAULTS are pinned to the legacy constants above so
// `evaluate_with_params(board, &EvalParams::DEFAULT) == evaluate(board)`
// bit-for-bit (new terms default to 0 / 0%). Covered by
// `params_default_matches_legacy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalParams {
    pub pawn_mg: i32,
    pub pawn_eg: i32,
    pub knight_mg: i32,
    pub knight_eg: i32,
    pub bishop_mg: i32,
    pub bishop_eg: i32,
    pub rook_mg: i32,
    pub rook_eg: i32,
    pub queen_mg: i32,
    pub queen_eg: i32,
    pub tempo_mg: i32,
    pub bishop_pair_mg: i32,
    pub rook_open_mg: i32,
    pub rook_half_mg: i32,
    pub passer_add_mg: i32,
    pub passer_add_eg: i32,
    pub mob_n: i32,
    pub mob_b: i32,
    pub mob_r: i32,
    pub mob_q: i32,
    pub king_shield_mg: i32,
    pub king_center_eg: i32,
    pub pst_pawn_mg: i32,
    pub pst_knight_mg: i32,
    pub pst_bishop_mg: i32,
    pub pst_rook_mg: i32,
    pub pst_queen_mg: i32,
    pub pst_king_eg: i32,
    pub isolated_mg: i32,
    pub doubled_mg: i32,
}

impl EvalParams {
    pub const DEFAULT: EvalParams = EvalParams {
        pawn_mg: PAWN_CP,
        pawn_eg: PAWN_CP,
        knight_mg: KNIGHT_CP,
        knight_eg: KNIGHT_CP,
        bishop_mg: BISHOP_CP,
        bishop_eg: BISHOP_CP,
        rook_mg: ROOK_CP,
        rook_eg: ROOK_CP,
        queen_mg: QUEEN_CP,
        queen_eg: QUEEN_CP,
        tempo_mg: TEMPO_MG,
        bishop_pair_mg: BISHOP_PAIR_MG,
        rook_open_mg: 0,
        rook_half_mg: 0,
        passer_add_mg: 0,
        passer_add_eg: 0,
        mob_n: MOB_N_MG,
        mob_b: MOB_B_MG,
        mob_r: MOB_R_MG,
        mob_q: MOB_Q_MG,
        king_shield_mg: 0,
        king_center_eg: 0,
        pst_pawn_mg: 0,
        pst_knight_mg: 0,
        pst_bishop_mg: 0,
        pst_rook_mg: 0,
        pst_queen_mg: 0,
        pst_king_eg: 0,
        isolated_mg: ISOLATED_PAWN_MG,
        doubled_mg: DOUBLED_PAWN_MG,
    };

    pub const LEN: usize = 30;

    /// Fixed tuner order (index-aligned with `PARAM_NAMES`/`PARAM_BOUNDS`).
    pub fn to_vec(&self) -> [i32; 30] {
        [
            self.pawn_mg, self.pawn_eg, self.knight_mg, self.knight_eg,
            self.bishop_mg, self.bishop_eg, self.rook_mg, self.rook_eg,
            self.queen_mg, self.queen_eg, self.tempo_mg, self.bishop_pair_mg,
            self.rook_open_mg, self.rook_half_mg, self.passer_add_mg,
            self.passer_add_eg, self.mob_n, self.mob_b, self.mob_r, self.mob_q,
            self.king_shield_mg, self.king_center_eg, self.pst_pawn_mg,
            self.pst_knight_mg, self.pst_bishop_mg, self.pst_rook_mg,
            self.pst_queen_mg, self.pst_king_eg, self.isolated_mg,
            self.doubled_mg,
        ]
    }

    pub fn from_vec(v: &[i32; 30]) -> EvalParams {
        EvalParams {
            pawn_mg: v[0], pawn_eg: v[1], knight_mg: v[2], knight_eg: v[3],
            bishop_mg: v[4], bishop_eg: v[5], rook_mg: v[6], rook_eg: v[7],
            queen_mg: v[8], queen_eg: v[9], tempo_mg: v[10],
            bishop_pair_mg: v[11], rook_open_mg: v[12], rook_half_mg: v[13],
            passer_add_mg: v[14], passer_add_eg: v[15], mob_n: v[16],
            mob_b: v[17], mob_r: v[18], mob_q: v[19], king_shield_mg: v[20],
            king_center_eg: v[21], pst_pawn_mg: v[22], pst_knight_mg: v[23],
            pst_bishop_mg: v[24], pst_rook_mg: v[25], pst_queen_mg: v[26],
            pst_king_eg: v[27], isolated_mg: v[28], doubled_mg: v[29],
        }
    }
}

/// Tuner index names (aligned with `EvalParams::to_vec`).
pub const PARAM_NAMES: [&str; 30] = [
    "pawn_mg", "pawn_eg", "knight_mg", "knight_eg", "bishop_mg",
    "bishop_eg", "rook_mg", "rook_eg", "queen_mg", "queen_eg", "tempo_mg",
    "bishop_pair_mg", "rook_open_mg", "rook_half_mg", "passer_add_mg",
    "passer_add_eg", "mob_n", "mob_b", "mob_r", "mob_q", "king_shield_mg",
    "king_center_eg", "pst_pawn_mg", "pst_knight_mg", "pst_bishop_mg",
    "pst_rook_mg", "pst_queen_mg", "pst_king_eg", "isolated_mg",
    "doubled_mg",
];

/// (lo, hi) clamp per tuner index. Piece values from report 02 §5
/// (P 80-130, N/B 280-360, R 450-550, Q 900-1050); PST scales ±50%.
pub const PARAM_BOUNDS: [(i32, i32); 30] = [
    (80, 130), (80, 130), (280, 360), (280, 360), (280, 360),
    (280, 360), (450, 550), (450, 550), (900, 1050), (900, 1050),
    (0, 30), (0, 100), (0, 60), (0, 60), (-30, 60),
    (-30, 60), (0, 12), (0, 12), (0, 12), (0, 12), (0, 30),
    (0, 6), (-50, 50), (-50, 50), (-50, 50),
    (-50, 50), (-50, 50), (-50, 50), (-50, 0),
    (-40, 0),
];

/// Tables are white-perspective, rank 8 first (a8..h1).
const MG_PAWN: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
];
const EG_PAWN: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    20, 20, 20, 20, 20, 20, 20, 20,
    10, 10, 10, 10, 10, 10, 10, 10,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
];
const MG_KNIGHT: [i32; 64] = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
];
const MG_BISHOP: [i32; 64] = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
];
const MG_ROOK: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
];
const MG_QUEEN: [i32; 64] = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
];
const MG_KING: [i32; 64] = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
];
const EG_KING: [i32; 64] = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
];

fn tables(p: Piece) -> (i32, &'static [i32; 64], &'static [i32; 64]) {
    match p {
        // Non-king endgame shape ~= middlegame except pawns (run) and king.
        Piece::Pawn => (PAWN_CP, &MG_PAWN, &EG_PAWN),
        Piece::Knight => (KNIGHT_CP, &MG_KNIGHT, &MG_KNIGHT),
        Piece::Bishop => (BISHOP_CP, &MG_BISHOP, &MG_BISHOP),
        Piece::Rook => (ROOK_CP, &MG_ROOK, &MG_ROOK),
        Piece::Queen => (QUEEN_CP, &MG_QUEEN, &MG_QUEEN),
        Piece::King => (KING_CP, &MG_KING, &EG_KING),
    }
}

/// Tunable piece values (mg, eg) from `prm`. King stays a fixed guard.
fn param_values(p: Piece, prm: &EvalParams) -> (i32, i32) {
    match p {
        Piece::Pawn => (prm.pawn_mg, prm.pawn_eg),
        Piece::Knight => (prm.knight_mg, prm.knight_eg),
        Piece::Bishop => (prm.bishop_mg, prm.bishop_eg),
        Piece::Rook => (prm.rook_mg, prm.rook_eg),
        Piece::Queen => (prm.queen_mg, prm.queen_eg),
        Piece::King => (KING_CP, KING_CP),
    }
}

/// PST amplitude knob (percent delta, 0 = unchanged) for the MG table.
fn pst_scale_mg(p: Piece, prm: &EvalParams) -> i32 {
    match p {
        Piece::Pawn => prm.pst_pawn_mg,
        Piece::Knight => prm.pst_knight_mg,
        Piece::Bishop => prm.pst_bishop_mg,
        Piece::Rook => prm.pst_rook_mg,
        Piece::Queen => prm.pst_queen_mg,
        Piece::King => 0,
    }
}

/// PST amplitude knob for the EG table (only the king EG shape is tuned).
fn pst_scale_eg(p: Piece, prm: &EvalParams) -> i32 {
    match p {
        Piece::King => prm.pst_king_eg,
        _ => 0,
    }
}

/// White-perspective table index for `Square::index(i)` (i = rank*8+file,
/// rank 0 = rank 1). Black mirrors vertically.
fn pst_index(color: Color, i: usize) -> usize {
    let rank = i / 8;
    let file = i % 8;
    let r = if color == Color::White { 7 - rank } else { rank };
    r * 8 + file
}

/// Taper phase: 4*(N+B) + 2*R + Q, capped at 24. Exposed for tests/bench.
pub fn game_phase(board: &Board) -> i32 {
    let mut phase = 0i32;
    for i in 0..64usize {
        let sq = Square::index(i);
        match board.piece_on(sq) {
            Some(Piece::Knight) | Some(Piece::Bishop) => phase += 4,
            Some(Piece::Rook) => phase += 2,
            Some(Piece::Queen) => phase += 1,
            _ => {}
        }
    }
    phase.min(24)
}

/// Tapered eval, side-to-move-relative centipawns. Pure function of `&Board`
/// (plus the pawn-hash cache, which is observationally transparent).
/// Bit-identical to [`evaluate_with_params`] at [`EvalParams::DEFAULT`]
/// unless a P3b scoped override is active (see [`with_eval_params`]).
pub fn evaluate(board: &Board) -> i32 {
    if let Some(p) = PARAM_OVERRIDE.with(|o| *o.borrow()) {
        return evaluate_with_params(board, &p);
    }
    evaluate_with_params(board, &EvalParams::DEFAULT)
}

thread_local! {
    static PARAM_OVERRIDE: RefCell<Option<EvalParams>> = const { RefCell::new(None) };
}

/// P3b search-neutral gate: run `f` with every `evaluate()` call inside
/// (including qsearch/negamax leaves) using `p` instead of DEFAULT. Scoped
/// (cleared on return or unwind); unset by default so all existing callers
/// and node-count pins are unaffected. Non-DEFAULT params bypass the pawn
/// cache (see `pawn_structure`), so tuner perturbations never read stale
/// cached values.
pub fn with_eval_params<R>(p: &EvalParams, f: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            PARAM_OVERRIDE.with(|o| *o.borrow_mut() = None);
        }
    }
    PARAM_OVERRIDE.with(|o| *o.borrow_mut() = Some(*p));
    let _g = Guard;
    f()
}

/// P3a: tapered eval with an explicit parameter vector. At DEFAULT this
/// follows the legacy code path exactly (new terms scale by 0, PST factors
/// are `t*100/100 == t`, so output is bit-identical to legacy `evaluate`).
pub fn evaluate_with_params(board: &Board, prm: &EvalParams) -> i32 {
    let stm = board.side_to_move();
    let mut mg = 0i32;
    let mut eg = 0i32;
    let mut stm_bishops = 0i32;
    for i in 0..64usize {
        let sq = Square::index(i);
        let (pc, cc) = match (board.piece_on(sq), board.color_on(sq)) {
            (Some(pc), Some(cc)) => (pc, cc),
            _ => continue,
        };
        let (vmg, veg) = param_values(pc, prm);
        let (_, tmg, teg) = tables(pc);
        let t = pst_index(cc, i);
        let smg = 100 + pst_scale_mg(pc, prm);
        let seg = 100 + pst_scale_eg(pc, prm);
        let sign = if cc == stm { 1 } else { -1 };
        mg += sign * (vmg + tmg[t] * smg / 100);
        eg += sign * (veg + teg[t] * seg / 100);
        if pc == Piece::Bishop && cc == stm {
            stm_bishops += 1;
        }
    }
    // P2a terms are white-minus-black differentials; sign them to stm.
    let (pawn_mg, pawn_eg, pass_wb) = pawn_structure(board, prm);
    let (mob_mg, mob_eg) = mobility(board, prm);
    let (rook_open_wb, rook_half_wb, shield_wb, center_wb) = rook_king_terms(board);
    let s = if stm == Color::White { 1 } else { -1 };
    mg += s * (pawn_mg
        + pass_wb * prm.passer_add_mg
        + mob_mg
        + rook_open_wb * prm.rook_open_mg
        + rook_half_wb * prm.rook_half_mg
        + shield_wb * prm.king_shield_mg);
    eg += s * (pawn_eg
        + pass_wb * prm.passer_add_eg
        + mob_eg
        + center_wb * prm.king_center_eg);
    let phase = game_phase(board);
    mg += prm.tempo_mg;
    if stm_bishops >= 2 {
        mg += prm.bishop_pair_mg;
    }
    (mg * phase + eg * (24 - phase)) / 24
}

/// P3a raw differentials (white-minus-black): rooks on open files (no pawns
/// of either color), rooks on half-open files (no own pawns, enemy pawns
/// present), own-pawn king shield (pawns one rank ahead of the king on the
/// king file ± 1), king centralization `14 - (|2f-7| + |2r-7|)`.
fn rook_king_terms(board: &Board) -> (i32, i32, i32, i32) {
    let mut w_file = [false; 8];
    let mut b_file = [false; 8];
    for sq in board.colored_pieces(Color::White, Piece::Pawn) {
        w_file[sq as usize & 7] = true;
    }
    for sq in board.colored_pieces(Color::Black, Piece::Pawn) {
        b_file[sq as usize & 7] = true;
    }
    let mut open = 0i32;
    let mut half = 0i32;
    for (c, sign) in [(Color::White, 1i32), (Color::Black, -1i32)] {
        let (own_file, enemy_file) = if c == Color::White {
            (w_file, b_file)
        } else {
            (b_file, w_file)
        };
        for sq in board.colored_pieces(c, Piece::Rook) {
            let f = sq as usize & 7;
            if !own_file[f] && !enemy_file[f] {
                open += sign;
            } else if !own_file[f] {
                half += sign;
            }
        }
    }
    let mut shield = 0i32;
    let mut center = 0i32;
    for (c, sign) in [(Color::White, 1i32), (Color::Black, -1i32)] {
        let mut king_sq = 0usize;
        for sq in board.colored_pieces(c, Piece::King) {
            king_sq = sq as usize;
        }
        let kf = (king_sq & 7) as i32;
        let kr = (king_sq >> 3) as i32;
        let ahead = if c == Color::White { kr + 1 } else { kr - 1 };
        if (0..8).contains(&ahead) {
            let pawns = board.colored_pieces(c, Piece::Pawn);
            for df in [-1, 0, 1] {
                let f = kf + df;
                if (0..8).contains(&f)
                    && pawns.has(Square::index((ahead as usize) * 8 + f as usize))
                {
                    shield += sign;
                }
            }
        }
        center += sign * (14 - ((2 * kf - 7).abs() + (2 * kr - 7).abs()));
    }
    (open, half, shield, center)
}

// ================= P2a: pawn structure + pawn-hash cache =================

const PAWN_CACHE_SIZE: usize = 1024;
const PAWN_CACHE_EMPTY: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct PawnEntry {
    key: u64,
    mg: i32,
    eg: i32,
    /// White-minus-black passed-pawn count (param-independent; the ramps
    /// are fixed, only `passer_add_*` scales this and it defaults to 0, so
    /// the cached triple is valid for DEFAULT callers only — see below).
    passed: i32,
}

thread_local! {
    static PAWN_CACHE: RefCell<Vec<PawnEntry>> = RefCell::new(vec![
        PawnEntry {
            key: PAWN_CACHE_EMPTY,
            mg: 0,
            eg: 0,
            passed: 0,
        };
        PAWN_CACHE_SIZE
    ]);
}

static PAWN_HITS: AtomicU64 = AtomicU64::new(0);
static PAWN_MISSES: AtomicU64 = AtomicU64::new(0);

/// Cache (hits, misses) since start / last [`pawn_cache_reset_stats`].
pub fn pawn_cache_stats() -> (u64, u64) {
    (
        PAWN_HITS.load(Ordering::Relaxed),
        PAWN_MISSES.load(Ordering::Relaxed),
    )
}

/// Clear the calling thread's pawn table (test/single-thread use).
pub fn pawn_cache_clear() {
    PAWN_CACHE.with(|c| {
        for e in c.borrow_mut().iter_mut() {
            e.key = PAWN_CACHE_EMPTY;
        }
    });
}

/// Zero the global hit/miss counters (deltas are race-free under parallel
/// test threads; absolute values are not, so tests assert deltas).
pub fn pawn_cache_reset_stats() {
    PAWN_HITS.store(0, Ordering::Relaxed);
    PAWN_MISSES.store(0, Ordering::Relaxed);
}

/// Pawn-only hash: mix of the two pawn bitboards (see header for why stm
/// is excluded and why `Board::hash()` is not used).
fn pawn_key(w: BitBoard, b: BitBoard) -> u64 {
    let mut k = w
        .0
        .wrapping_mul(0x9E3779B97F4A7C15)
        ^ b.0.rotate_left(13).wrapping_mul(0xBF58476D1CE4E5B9);
    k ^= k >> 29;
    k = k.wrapping_mul(0x165667B19E3779F9);
    k ^= k >> 32;
    k
}

/// Cached white-minus-black pawn-structure differential (mg, eg) plus the
/// white-minus-black passed-pawn count. The cache is only valid for DEFAULT
/// params (isolated/doubled weights are tunable); non-DEFAULT callers use
/// the uncached path so tuner perturbations can never read stale values.
fn pawn_structure(board: &Board, prm: &EvalParams) -> (i32, i32, i32) {
    let w = board.colored_pieces(Color::White, Piece::Pawn);
    let b = board.colored_pieces(Color::Black, Piece::Pawn);
    let key = pawn_key(w, b);
    if *prm == EvalParams::DEFAULT {
        let slot = (key as usize) & (PAWN_CACHE_SIZE - 1);
        if let Some(hit) = PAWN_CACHE.with(|c| {
            let t = c.borrow();
            if t[slot].key == key {
                Some((t[slot].mg, t[slot].eg, t[slot].passed))
            } else {
                None
            }
        }) {
            PAWN_HITS.fetch_add(1, Ordering::Relaxed);
            return hit;
        }
        PAWN_MISSES.fetch_add(1, Ordering::Relaxed);
        let val = pawn_structure_uncached(
            w,
            b,
            ISOLATED_PAWN_MG,
            DOUBLED_PAWN_MG,
        );
        PAWN_CACHE.with(|c| {
            c.borrow_mut()[slot] = PawnEntry {
                key,
                mg: val.0,
                eg: val.1,
                passed: val.2,
            };
        });
        return val;
    }
    PAWN_MISSES.fetch_add(1, Ordering::Relaxed);
    pawn_structure_uncached(w, b, prm.isolated_mg, prm.doubled_mg)
}

/// Uncached differential. Isolated: no friendly pawn on adjacent files.
/// Doubled: shares its file with another friendly pawn. Passed: no enemy
/// pawn ahead on the same or adjacent files; bonus by own-relative rank.
/// Returns (mg, eg, white-minus-black passed count).
fn pawn_structure_uncached(
    w: BitBoard,
    b: BitBoard,
    isolated_mg: i32,
    doubled_mg: i32,
) -> (i32, i32, i32) {
    let mut mg = 0i32;
    let mut eg = 0i32;
    let mut passed = 0i32;
    // (own pawns, enemy pawns, white-side?, sign to white-minus-black)
    for (own, enemy, white, sign) in [(w, b, true, 1i32), (b, w, false, -1i32)] {
        let mut count = [0u8; 8];
        let mut mask = [0u8; 8];
        for sq in own {
            let i = sq as usize;
            let f = i & 7;
            let r = i >> 3;
            count[f] += 1;
            mask[f] |= 1 << r;
        }
        let mut emask = [0u8; 8];
        for sq in enemy {
            let i = sq as usize;
            emask[i & 7] |= 1 << (i >> 3);
        }
        for f in 0..8 {
            let mut m = mask[f];
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut sub_mg = 0i32;
                let mut sub_eg = 0i32;
                if (f == 0 || count[f - 1] == 0) && (f == 7 || count[f + 1] == 0) {
                    sub_mg += isolated_mg;
                }
                if count[f] > 1 {
                    sub_mg += doubled_mg;
                }
                // Enemy ahead: higher ranks (white) / lower ranks (black).
                let mut ahead = 0u8;
                for df in [f.wrapping_sub(1), f, f + 1] {
                    if df < 8 {
                        ahead |= emask[df];
                    }
                }
                let blocked = if white {
                    let above = !(((1u16 << (r + 1)) - 1) as u8);
                    (ahead & above) != 0
                } else {
                    let below = ((1u16 << r) - 1) as u8;
                    (ahead & below) != 0
                };
                if !blocked {
                    // Own-relative rank 2..8 -> index 0..6.
                    let idx = if white {
                        (r as i32 - 1).clamp(0, 6)
                    } else {
                        (6 - r as i32).clamp(0, 6)
                    } as usize;
                    sub_mg += PASSED_PAWN_MG[idx];
                    sub_eg += PASSED_PAWN_EG[idx];
                    passed += sign;
                }
                mg += sign * sub_mg;
                eg += sign * sub_eg;
            }
        }
    }
    (mg, eg, passed)
}

// ================= P2a: mobility =================

/// Union of `color`'s pawn attacks (table lookups, one pass over pawns).
fn pawn_attack_map(board: &Board, color: Color) -> BitBoard {
    let mut bb = BitBoard::EMPTY;
    for sq in board.colored_pieces(color, Piece::Pawn) {
        bb |= get_pawn_attacks(sq, color);
    }
    bb
}

/// White-minus-black mobility differential (mg, eg). Safe attacks exclude
/// own-occupied and enemy-pawn-attacked squares; includes knight-by-pawn
/// micro-bonus and exposed-minor penalty (see header). Slopes come from
/// `prm` (tunable, taper-neutral).
fn mobility(board: &Board, prm: &EvalParams) -> (i32, i32) {
    let occupied = board.occupied();
    let w_att = pawn_attack_map(board, Color::White);
    let b_att = pawn_attack_map(board, Color::Black);
    let mut mg = 0i32;
    let mut eg = 0i32;
    for (c, sign) in [(Color::White, 1i32), (Color::Black, -1i32)] {
        let own = board.colors(c);
        let (enemy_att, own_att) = if c == Color::White {
            (b_att, w_att)
        } else {
            (w_att, b_att)
        };
        for sq in board.colored_pieces(c, Piece::Knight) {
            let n = (get_knight_moves(sq) & !own & !enemy_att).len() as i32;
            mg += sign * n * prm.mob_n;
            eg += sign * n * prm.mob_n;
            if own_att.has(sq) {
                mg += sign * KNIGHT_PAWN_DEF_MG;
                eg += sign * KNIGHT_PAWN_DEF_EG;
            }
            if enemy_att.has(sq) && !own_att.has(sq) {
                mg += sign * MINOR_EXPOSED_MG;
                eg += sign * MINOR_EXPOSED_EG;
            }
        }
        for sq in board.colored_pieces(c, Piece::Bishop) {
            let n = (get_bishop_moves(sq, occupied) & !own & !enemy_att).len() as i32;
            mg += sign * n * prm.mob_b;
            eg += sign * n * prm.mob_b;
            if enemy_att.has(sq) && !own_att.has(sq) {
                mg += sign * MINOR_EXPOSED_MG;
                eg += sign * MINOR_EXPOSED_EG;
            }
        }
        for sq in board.colored_pieces(c, Piece::Rook) {
            let n = (get_rook_moves(sq, occupied) & !own & !enemy_att).len() as i32;
            mg += sign * n * prm.mob_r;
            eg += sign * n * prm.mob_r;
        }
        for sq in board.colored_pieces(c, Piece::Queen) {
            let n = ((get_rook_moves(sq, occupied) | get_bishop_moves(sq, occupied))
                & !own
                & !enemy_att)
                .len() as i32;
            mg += sign * n * prm.mob_q;
            eg += sign * n * prm.mob_q;
        }
    }
    (mg, eg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn startpos() -> Board {
        Board::default()
    }

    /// Tempo (+12) and bishop-pair (+50) are side-to-move-relative, so exact
    /// negation only holds when a single flip is applied:
    ///   1. side-to-move flip (same pieces): eval(w) + eval(b) == 2*TEMPO +
    ///      50*[white pair] + 50*[black pair] (material+PST negate).
    ///   2. color+rank mirror, stm kept: same identity (validates that the
    ///      PST rank-flip preserves table values; kings stay home so KQkq
    ///      survives, ep rank flips).
    fn bishop_pair_bonus(board: &Board) -> i32 {
        let mut w = 0;
        let mut b = 0;
        for i in 0..64usize {
            let sq = Square::index(i);
            if board.piece_on(sq) == Some(Piece::Bishop) {
                match board.color_on(sq) {
                    Some(Color::White) => w += 1,
                    Some(Color::Black) => b += 1,
                    None => {}
                }
            }
        }
        50 * ((w >= 2) as i32 + (b >= 2) as i32)
    }

    fn flip_stm(fen: &str) -> String {
        let mut parts: Vec<String> = fen.split(' ').map(|s| s.to_string()).collect();
        parts[1] = if parts[1] == "w" { "b".into() } else { "w".into() };
        parts.join(" ")
    }

    fn mirror_colors_keep_stm(fen: &str) -> String {
        let mut parts: Vec<String> = fen.split(' ').map(|s| s.to_string()).collect();
        let ranks: Vec<String> = parts[0]
            .rsplit('/')
            .map(|r| {
                r.chars()
                    .map(|c| {
                        if c.is_ascii_uppercase() {
                            c.to_ascii_lowercase()
                        } else if c.is_ascii_lowercase() {
                            c.to_ascii_uppercase()
                        } else {
                            c
                        }
                    })
                    .collect()
            })
            .collect();
        parts[0] = ranks.join("/");
        // Castling rights unchanged: kings/rooks stay home after rank flip.
        // En passant square: file unchanged, rank flips (r -> 9-r).
        if parts[3] != "-" {
            let sq: Vec<char> = parts[3].chars().collect();
            let rank = sq[1].to_digit(10).unwrap();
            parts[3] = format!("{}{}", sq[0], 9 - rank);
        }
        parts.join(" ")
    }

    #[test]
    fn startpos_is_tempo_only() {
        // Symmetric material + PSTs cancel; MG keeps tempo + bishop pair
        // (both sides' bishops on back rank, stm-relative +50). Phase 24
        // means the taper takes the MG side fully.
        // P2a: unchanged — startpos has no isolated/doubled/passed pawns,
        // and mobility cancels exactly (each side: 2 knights x 2 safe
        // squares x 6cp = 24; sliders all blocked).
        assert_eq!(evaluate(&startpos()), TEMPO_MG + BISHOP_PAIR_MG);
    }

    /// Tempo (+12) and bishop-pair (+50) are side-to-move-relative bonuses,
    /// so a color-mirror does not negate exactly. What must hold exactly:
    /// the material+PST part negates, i.e.
    /// eval(A) + eval(B) == 2*TEMPO + 50*[white pair in A] + 50*[black pair in A].
    fn bishop_pair_flags(board: &Board) -> (bool, bool) {
        let mut w = 0;
        let mut b = 0;
        for i in 0..64usize {
            let sq = Square::index(i);
            if board.piece_on(sq) == Some(Piece::Bishop) {
                match board.color_on(sq) {
                    Some(Color::White) => w += 1,
                    Some(Color::Black) => b += 1,
                    None => {}
                }
            }
        }
        (w >= 2, b >= 2)
    }

    #[test]
    fn eval_symmetry_color_mirror_negates() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r2qk2r/ppp1bppp/2n2n2/3pp3/3PP3/2N2N2/PPP1BPPP/R2QK2R w KQkq - 0 1",
        ] {
            let a = Board::from_str(fen).unwrap();
            assert_eq!(game_phase(&a), 24, "test pos must be full-phase");
            let expected = 2 * TEMPO_MG + bishop_pair_bonus(&a);
            let flipped = Board::from_str(&flip_stm(fen)).unwrap();
            assert_eq!(
                evaluate(&a) + evaluate(&flipped),
                expected,
                "stm-flip asymmetry for {fen}"
            );
            let mirrored = Board::from_str(&mirror_colors_keep_stm(fen)).unwrap();
            assert_eq!(
                evaluate(&a) + evaluate(&mirrored),
                expected,
                "color-mirror asymmetry for {fen}"
            );
        }
    }

    #[test]
    fn eval_symmetry_endgame_tapered_tempo() {
        // Below phase 24 the MG tempo tapers: contribution ~= 12*phase/24
        // (=2 here), plus integer-division slop of at most ~2cp.
        // P2a: this pos has no pawn-structure terms (g2/h2 connected rank-2
        // pawns) and symmetric knight mobility, so the bound still holds.
        let fen = "4k3/8/8/8/8/8/5NPP/5K2 w - - 0 1";
        let a = Board::from_str(fen).unwrap();
        assert_eq!(game_phase(&a), 4);
        let b = Board::from_str(&flip_stm(fen)).unwrap();
        let tapered_tempo = 2 * (TEMPO_MG * game_phase(&a) / 24);
        assert!(
            (evaluate(&a) + evaluate(&b) - tapered_tempo).abs() <= 2,
            "endgame symmetry off: {} + {}",
            evaluate(&a),
            evaluate(&b)
        );
    }

    // ================= P2a tests =================

    fn pawn_terms(fen: &str) -> (i32, i32) {
        let (mg, eg, _) =
            pawn_structure(&Board::from_str(fen).unwrap(), &EvalParams::DEFAULT);
        (mg, eg)
    }

    /// P3a: params-struct refactor must not change defaults — DEFAULT must
    /// reproduce the legacy scores bit-for-bit on 6 pinned FENs (scores
    /// captured pre-refactor via `pinscore` bin: 62/83/12/231/-310/183).
    #[test]
    fn params_default_matches_legacy() {
        for (fen, pinned) in [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                62,
            ),
            (
                "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                83,
            ),
            (
                "r2qk2r/ppp1bppp/2n2n2/3pp3/3PP3/2N2N2/PPP1BPPP/R2QK2R w KQkq - 0 1",
                12,
            ),
            ("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1", 231),
            ("4k3/8/8/3N4/8/8/2p1p3/4K3 w - - 0 1", -310),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                183,
            ),
        ] {
            let b = Board::from_str(fen).unwrap();
            assert_eq!(evaluate(&b), pinned, "legacy drift for {fen}");
            assert_eq!(
                evaluate_with_params(&b, &EvalParams::DEFAULT),
                pinned,
                "DEFAULT != legacy for {fen}"
            );
        }
        // to_vec/from_vec round-trip + DEFAULT inside bounds.
        let v = EvalParams::DEFAULT.to_vec();
        assert_eq!(EvalParams::from_vec(&v), EvalParams::DEFAULT);
        for (i, &x) in v.iter().enumerate() {
            let (lo, hi) = PARAM_BOUNDS[i];
            assert!(
                (lo..=hi).contains(&x),
                "{}={x} outside [{lo},{hi}]",
                PARAM_NAMES[i]
            );
        }
    }

    #[test]
    fn pawn_isolated_scores_exact() {
        // Lone white a2: isolated (-20 MG); rank-2 passer is worth 0/0.
        assert_eq!(pawn_terms("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"), (-20, 0));
        // Connected a2+b2: no isolated/doubled/passed terms at all.
        assert_eq!(pawn_terms("4k3/8/8/8/8/8/PP6/4K3 w - - 0 1"), (0, 0));
    }

    #[test]
    fn pawn_doubled_scores_exact() {
        // b2+b3: both isolated (2 x -20) and doubled (2 x -15); b3 is a
        // rank-3 passer (+2 MG / +38 EG), b2 is worth 0/0. Total (-68, 38).
        assert_eq!(
            pawn_terms("4k3/8/8/8/8/1P6/1P6/4K3 w - - 0 1"),
            (-68, 38)
        );
    }

    #[test]
    fn pawn_passed_ramp_scores_exact() {
        // Lone white e6: isolated (-20) + rank-6 passer (+64/+81).
        assert_eq!(
            pawn_terms("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1"),
            (44, 81)
        );
        // Lone white e7: isolated (-20) + rank-7 passer (+166/+184).
        assert_eq!(
            pawn_terms("4k3/4P3/8/8/8/8/8/4K3 w - - 0 1"),
            (146, 184)
        );
        // Black mirror (lone black e3 == white e6): differential negates.
        assert_eq!(
            pawn_terms("4k3/8/8/8/8/4p3/8/4K3 w - - 0 1"),
            (-44, -81)
        );
        // Mutually blocked passers (white e6 / black e7): neither passed,
        // both isolated, differential cancels exactly.
        assert_eq!(
            pawn_terms("4k3/4p3/4P3/8/8/8/8/4K3 w - - 0 1"),
            (0, 0)
        );
    }

    /// Phase-12 (N+R+R+B) companions: MG and EG both count at half weight,
    /// so deltas must be even. Kingside pieces never touch the queenside
    /// pawn squares (Ng1: e2/f3/h3; Rh1: h-file; Ra1: a-file + b1-d1;
    /// Bf1: g2/h3/e2/d3/c4/b5/a6), and with no black pieces there is no
    /// pawn-attack exclusion, pawn defense, or exposure either way — so
    /// mobility is IDENTICAL in each pair and cancels in the delta.
    fn eval_delta(fen_a: &str, fen_b: &str) -> i32 {
        evaluate(&Board::from_str(fen_a).unwrap())
            - evaluate(&Board::from_str(fen_b).unwrap())
    }

    #[test]
    fn eval_isolated_delta_exact() {
        // A: a2+c2 both isolated (-40 MG). B: a2+b2 connected (0).
        // PST MG c2==b2 (10), EG/material/mobility all equal in the pair:
        // delta = -40*12/24 = -20.
        assert_eq!(
            eval_delta(
                "4k3/8/8/8/8/8/P1P5/R3KBNR w - - 0 1",
                "4k3/8/8/8/8/8/PP6/R3KBNR w - - 0 1",
            ),
            -20
        );
    }

    #[test]
    fn eval_doubled_delta_exact() {
        // A: b2+b3 -> isolated+doubled+rank-3 passer = (-68, +38).
        // B: b3+c2 -> connected, b3 passer = (+2, +38).
        // PST MG/EG both 5/10 in A and B (b2+b3 = 10-5 / 0+10;
        // b3+c2 = -5+10 / 10+0); mobility equal: MG delta = -70, EG 0,
        // delta = -70*12/24 = -35.
        assert_eq!(
            eval_delta(
                "4k3/8/8/8/8/1P6/1P6/R3KBNR w - - 0 1",
                "4k3/8/8/8/8/1P6/2P5/R3KBNR w - - 0 1",
            ),
            -35
        );
    }

    #[test]
    fn eval_passed_eg_delta_exact() {
        // Phase 0: score == EG only. e6: 100 + PST 50 + passer 81 = 231.
        // e4: 100 + PST 20 + passer 36 = 156. Delta = 75.
        assert_eq!(
            eval_delta(
                "4k3/8/4P3/8/8/8/8/4K3 w - - 0 1",
                "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
            ),
            75
        );
    }

    #[test]
    fn mobility_open_knight_scores_exact() {
        // Nd5: 8 safe targets x 6cp = 48 MG/EG. PST 20/20, tempo +12 MG,
        // phase 4: (405*4 + 393*20)/24 = 395.
        let b = Board::from_str("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(mobility(&b, &EvalParams::DEFAULT), (48, 48));
        assert_eq!(evaluate(&b), 395);
    }

    #[test]
    fn mobility_excludes_enemy_pawn_attacks() {
        // Black pawns c7/e7/c3/e3: b6+f6 excluded (2 squares), the other 6
        // targets still count (enemy-occupied c7/e7/c3/e3 are captures).
        let b = Board::from_str("4k3/2p1p3/8/3N4/8/8/2p1p3/4K3 w - - 0 1").unwrap();
        assert_eq!(mobility(&b, &EvalParams::DEFAULT), (36, 36));
    }

    #[test]
    fn mobility_knight_pawn_terms() {
        // White e4 defends Nd5 (+8); e4 is not a knight target, knights
        // jump, so the attack count stays 8: 48+8 = 56.
        let def = Board::from_str("4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(mobility(&def, &EvalParams::DEFAULT), (56, 56));
        // Black e6 hits Nd5 with no own-pawn cover (-12); the knight's own
        // targets are untouched (e6 attacks d5/f5), so the count stays 8:
        // 48-12 = 36.
        let exp = Board::from_str("4k3/8/4p3/3N4/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(mobility(&exp, &EvalParams::DEFAULT), (36, 36));
    }

    #[test]
    fn mobility_open_beats_blocked() {
        let open = Board::from_str("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1").unwrap();
        let closed = Board::from_str("4k3/2p1p3/8/3N4/8/8/2p1p3/4K3 w - - 0 1").unwrap();
        assert!(mobility(&open, &EvalParams::DEFAULT).0 > mobility(&closed, &EvalParams::DEFAULT).0);
        assert!(mobility(&open, &EvalParams::DEFAULT).1 > mobility(&closed, &EvalParams::DEFAULT).1);
    }

    #[test]
    fn pawn_cache_hit_returns_identical_score() {
        let b = Board::from_str(
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        )
        .unwrap();
        pawn_cache_clear();
        pawn_cache_reset_stats();
        let (h0, m0) = pawn_cache_stats();
        let s1 = evaluate(&b);
        let s2 = evaluate(&b);
        assert_eq!(s1, s2, "cache hit must score identically");
        let (h1, m1) = pawn_cache_stats();
        // Deltas only (absolute counters are shared with parallel tests):
        // our first eval misses, the repeat hits.
        assert!(m1 - m0 >= 1, "first eval must miss");
        assert!(h1 - h0 >= 1, "second eval must hit");
    }
}
