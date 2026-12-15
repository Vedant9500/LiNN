//! Shared v2.2 data prep core for LiNN (`REC_DT_V2`, 160 bytes/row).
//!
//! Record layout (little-endian, 32-byte aligned, every multi-byte field
//! naturally aligned; matches `docs/action-value-and-data-roadmap.md` §6):
//!   0..64    boards:     [u8; 64]   STM-canonical piece tokens (0..12)
//!   64..96   masks:      [u64; 4]   aux bitboards (gives_check, pinned, escape, unsafe_check)
//!   96..120  q_idx:      [u16; 12]  (from*64 + to) | (promo_code << 12); 65535=pad
//!   120..144 q_cp:       [i16; 12]  STM cp/mate, -32767=hinge-only legal, -32768=pad
//!   144..146 v_cp:       i16        root SF cp/mate (STM-relative)
//!   146..148 q_mask:     u16        bit m=1 iff slot m is a sampled hard-negative
//!   148..150 reply_idx:  u16        opponent best reply (f*64+t in current STM), 65535=none
//!   150..154 aux:        [u8; 4]    [castle(0..15), ep(0..8), hm_bucket, rep_state]
//!   154..155 wdl_game:   u8         0=L, 1=D, 2=W, 255=unavailable
//!   155..156 flags:      u8         is_check | (opp_has_check_reply<<1) | (best_gives_check<<2)
//!   156..157 num_pvs:    u8         0=value-only, 1=single-PV, >=2=complete MultiPV-K
//!   157..158 num_scored: u8         0..num_scored have SF cp; num_scored..12 are hinge/pad
//!   158..159 source_id:  u8         0=lichess, 1=chessbench, 2=selfplay, 3=blunder, 4=syzygy
//!   159..160 plies_left: u8         clamped plies to end/mate (0..254), 255=unavailable

use cozy_chess::{Board, CastleRights, Color, Move, Piece, Square};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::str::FromStr;
use std::sync::OnceLock;

pub const REC_V2: usize = 160;
pub const MAX_SLOTS: usize = 12;
pub const MAX_PV_SLOTS: usize = 8;
pub const UNSCORED_NON_PV: i16 = -32767;
pub const CP_PAD: i16 = -32768;
pub const IDX_PAD: u16 = u16::MAX;

const CASTLE_KING_TAKES_ROOK: [(&str, &str); 4] = [
    ("e1h1", "e1g1"),
    ("e1a1", "e1c1"),
    ("e8h8", "e8g8"),
    ("e8a8", "e8c8"),
];

#[derive(Clone, Debug)]
pub struct PvIn {
    pub knodes: i64,
    pub cp: Option<i64>,
    pub mate: Option<i64>,
    pub first: String,
    pub second: String,
}

#[derive(Clone, Debug)]
pub struct PrepOpts {
    pub min_depth: i64,
    pub min_pvs: usize,
    pub min_knodes: i64,
    pub decided_drop: f64,
    pub opening_drop: f64,
    pub low_pv_keep: f64,
    pub forced_max_legal: usize,
    pub source_id: u8,
}

impl Default for PrepOpts {
    fn default() -> Self {
        Self {
            min_depth: 0,
            min_pvs: 0,
            min_knodes: 0,
            decided_drop: 0.0,
            opening_drop: 0.0,
            low_pv_keep: 0.0,
            forced_max_legal: 0,
            source_id: 0,
        }
    }
}

fn sq_idx(sq: Square) -> usize {
    sq as u8 as usize
}

pub fn parse_board(fen: &str) -> Option<Board> {
    let mut f: Vec<&str> = fen.split_whitespace().collect();
    if f.len() < 4 {
        return None;
    }
    while f.len() < 6 {
        f.push(if f.len() == 4 { "0" } else { "1" });
    }
    f[..6].join(" ").parse::<Board>().ok()
}

/// Decontamination key: placement + stm + castling (ep/clocks ignored).
pub fn pos_key(b: &Board) -> String {
    let mut s = String::with_capacity(80);
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let sq = Square::index(rank * 8 + file);
            match b.piece_on(sq) {
                Some(p) => {
                    if empty > 0 {
                        s.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let ch = match p {
                        Piece::Pawn => 'P',
                        Piece::Knight => 'N',
                        Piece::Bishop => 'B',
                        Piece::Rook => 'R',
                        Piece::Queen => 'Q',
                        Piece::King => 'K',
                    };
                    s.push(if b.color_on(sq) == Some(Color::White) {
                        ch
                    } else {
                        ch.to_ascii_lowercase()
                    });
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            s.push_str(&empty.to_string());
        }
        if rank > 0 {
            s.push('/');
        }
    }
    s.push(' ');
    s.push(if b.side_to_move() == Color::White { 'w' } else { 'b' });
    s.push(' ');
    let castle = |c: Color, short: bool| -> Option<char> {
        let r: &CastleRights = b.castle_rights(c);
        let has = if short { r.short.is_some() } else { r.long.is_some() };
        if !has {
            return None;
        }
        Some(match (c, short) {
            (Color::White, true) => 'K',
            (Color::White, false) => 'Q',
            (Color::Black, true) => 'k',
            (Color::Black, false) => 'q',
        })
    };
    let cstr: String = [
        castle(Color::White, true),
        castle(Color::White, false),
        castle(Color::Black, true),
        castle(Color::Black, false),
    ]
    .iter()
    .filter_map(|c| *c)
    .collect();
    s.push_str(if cstr.is_empty() { "-" } else { &cstr });
    s
}

pub fn normalize_castle(uci: &str, b: &Board) -> String {
    for (from, to) in CASTLE_KING_TAKES_ROOK {
        if uci == from {
            let from_sq = Square::from_str(&from[..2]).unwrap();
            if b.piece_on(from_sq) == Some(Piece::King)
                && b.color_on(from_sq) == Some(b.side_to_move())
            {
                return to.to_string();
            }
        }
    }
    uci.to_string()
}

pub fn uci_to_cozy_move(uci: &str, board: &Board) -> Option<Move> {
    let cozy_form = match uci {
        "e1g1" | "e1c1" | "e8g8" | "e8c8" => {
            let from_sq = Square::from_str(&uci[..2]).ok()?;
            if board.piece_on(from_sq) == Some(Piece::King)
                && board.color_on(from_sq) == Some(board.side_to_move())
            {
                CASTLE_KING_TAKES_ROOK
                    .iter()
                    .find(|(_, std)| *std == uci)
                    .map(|(kt, _)| *kt)
                    .unwrap_or(uci)
                    .to_string()
            } else {
                uci.to_string()
            }
        }
        other => other.to_string(),
    };
    Move::from_str(&cozy_form).ok()
}

fn parse_sq_str(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return None;
    }
    Some((b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize)
}

pub fn uci_to_q_idx(uci: &str, flip: bool) -> Option<u16> {
    if uci.len() < 4 {
        return None;
    }
    let mut fi = parse_sq_str(&uci[..2])?;
    let mut ti = parse_sq_str(&uci[2..4])?;
    if flip {
        fi ^= 56;
        ti ^= 56;
    }
    let promo_code: u16 = match uci.as_bytes().get(4) {
        Some(b'n') | Some(b'N') => 1,
        Some(b'b') | Some(b'B') => 2,
        Some(b'r') | Some(b'R') => 3,
        Some(b'q') | Some(b'Q') | None => 0,
        _ => return None,
    };
    Some(((fi * 64 + ti) as u16) | (promo_code << 12))
}

/// King destination square for a cozy move: castling moves encode `to` as the
/// rook square (king-takes-rook); normalize to the g/c-file destination.
pub fn castle_dest_sq(mv: &Move, board: &Board) -> Square {
    if board.piece_on(mv.from) == Some(Piece::King)
        && board.piece_on(mv.to) == Some(Piece::Rook)
        && board.color_on(mv.to) == Some(board.side_to_move())
    {
        let dest_file = if (mv.to as u8) % 8 > (mv.from as u8) % 8 { 6 } else { 2 };
        Square::index((((mv.from as u8) / 8) * 8 + dest_file) as usize)
    } else {
        mv.to
    }
}

pub fn move_to_q_idx(mv: &Move, board: &Board, flip: bool) -> u16 {
    let mut fi = sq_idx(mv.from);
    let mut ti = sq_idx(castle_dest_sq(mv, board));
    if flip {
        fi ^= 56;
        ti ^= 56;
    }
    let promo_code: u16 = match mv.promotion {
        Some(Piece::Knight) => 1,
        Some(Piece::Bishop) => 2,
        Some(Piece::Rook) => 3,
        Some(Piece::Queen) | None | Some(_) => 0,
    };
    ((fi * 64 + ti) as u16) | (promo_code << 12)
}

pub fn mirror_u64(bb: u64) -> u64 {
    bb.swap_bytes()
}

pub fn cp_to_wp(cp: f64) -> f64 {
    1.0 / (1.0 + (-0.00368208 * cp).exp())
}

/// Encode White-relative cp/mate into STM-relative i16 per REC_DT_V2 §6:
/// - `[-29000, +29000]`: STM centipawns
/// - `+29002..+30000`: STM mates in `+(30000 - val)` plies (M1 = +29999)
/// - `-30000..-29002`: STM mated in `-(30000 + val)` plies (-M1 = -29998)
pub fn encode_stm_score(cp: Option<i64>, mate: Option<i64>, flip: bool) -> Option<(i16, f64, Option<u8>)> {
    if let Some(m_white) = mate {
        if m_white == 0 {
            return None;
        }
        let m_stm = if flip { -m_white } else { m_white };
        if m_stm > 0 {
            let ply = (2 * m_stm - 1).clamp(1, 98) as i32;
            let code = (30000 - ply) as i16;
            let sort_key = 100_000.0 - ply as f64;
            return Some((code, sort_key, Some(ply.min(254) as u8)));
        } else {
            let ply = (2 * (-m_stm)).clamp(2, 98) as i32;
            let code = -(30000 - ply) as i16;
            let sort_key = -100_000.0 + ply as f64;
            return Some((code, sort_key, Some(ply.min(254) as u8)));
        }
    }
    let cp_white = cp?;
    let cp_stm = if flip { -cp_white } else { cp_white };
    let clamped = cp_stm.clamp(-29000, 29000) as i16;
    Some((clamped, cp_stm as f64, None))
}

fn fnv1a_bytes(data: &[u8], mut h: u64) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
}

fn fnv1a(s: &str) -> u64 {
    fnv1a_bytes(s.as_bytes(), 0xCBF29CE484222325)
}

// ---------- attack tables / bitboard geometry (on raw u64 boards) ----------

fn leaper_tables() -> &'static ([u64; 64], [u64; 64]) {
    static TABLES: OnceLock<([u64; 64], [u64; 64])> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        for sq in 0..64usize {
            let (f, r) = (sq % 8, sq / 8);
            for (df, dr) in [
                (1i32, 2i32), (2, 1), (2, -1), (1, -2),
                (-1, -2), (-2, -1), (-2, 1), (-1, 2),
            ] {
                let (nf, nr) = (f as i32 + df, r as i32 + dr);
                if (0..8).contains(&nf) && (0..8).contains(&nr) {
                    knight[sq] |= 1u64 << ((nr as usize) * 8 + nf as usize);
                }
            }
            for df in -1i32..=1 {
                for dr in -1i32..=1 {
                    if df == 0 && dr == 0 {
                        continue;
                    }
                    let (nf, nr) = (f as i32 + df, r as i32 + dr);
                    if (0..8).contains(&nf) && (0..8).contains(&nr) {
                        king[sq] |= 1u64 << ((nr as usize) * 8 + nf as usize);
                    }
                }
            }
        }
        (knight, king)
    })
}

fn board_pieces(b: &Board) -> [[u64; 6]; 2] {
    let piece_i = |p: Piece| -> usize {
        match p {
            Piece::Pawn => 0,
            Piece::Knight => 1,
            Piece::Bishop => 2,
            Piece::Rook => 3,
            Piece::Queen => 4,
            Piece::King => 5,
        }
    };
    let mut out = [[0u64; 6]; 2];
    for (ci, c) in [Color::White, Color::Black].iter().enumerate() {
        for p in [
            Piece::Pawn, Piece::Knight, Piece::Bishop,
            Piece::Rook, Piece::Queen, Piece::King,
        ] {
            out[ci][piece_i(p)] = b.colored_pieces(*c, p).0;
        }
    }
    out
}

const NOT_A: u64 = 0xFEFEFEFEFEFEFEFE;
const NOT_H: u64 = 0x7F7F7F7F7F7F7F7F;

fn attack_map(pieces: &[[u64; 6]; 2], color: usize) -> u64 {
    let (knight_t, king_t) = leaper_tables();
    let own = pieces[color];
    let occupied: u64 = pieces.iter().flatten().sum();
    let mut att = 0u64;
    att |= if color == 0 {
        ((own[0] & NOT_A) << 7) | ((own[0] & NOT_H) << 9)
    } else {
        ((own[0] & NOT_A) >> 9) | ((own[0] & NOT_H) >> 7)
    };
    let mut bb = own[1];
    while bb != 0 {
        att |= knight_t[bb.trailing_zeros() as usize];
        bb &= bb - 1;
    }
    let mut kbb = own[5];
    while kbb != 0 {
        att |= king_t[kbb.trailing_zeros() as usize];
        kbb &= kbb - 1;
    }
    let rays = |sq: usize, dirs: &[(i32, i32)]| -> u64 {
        let mut r = 0u64;
        let (f0, r0) = ((sq % 8) as i32, (sq / 8) as i32);
        for &(df, dr) in dirs {
            let (mut f, mut rk) = (f0 + df, r0 + dr);
            while (0..8).contains(&f) && (0..8).contains(&rk) {
                let b = 1u64 << (rk as usize * 8 + f as usize);
                r |= b;
                if occupied & b != 0 {
                    break;
                }
                f += df;
                rk += dr;
            }
        }
        r
    };
    const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut bq = own[2] | own[4];
    while bq != 0 {
        att |= rays(bq.trailing_zeros() as usize, &DIAG);
        bq &= bq - 1;
    }
    let mut rq = own[3] | own[4];
    while rq != 0 {
        att |= rays(rq.trailing_zeros() as usize, &ORTH);
        rq &= rq - 1;
    }
    att
}

fn pinned_both(pieces: &[[u64; 6]; 2]) -> u64 {
    let occupied: u64 = pieces.iter().flatten().sum();
    let mut pinned = 0u64;
    const DIRS: [(i32, i32, bool); 8] = [
        (1, 1, true), (1, -1, true), (-1, 1, true), (-1, -1, true),
        (1, 0, false), (-1, 0, false), (0, 1, false), (0, -1, false),
    ];
    for color in 0..2 {
        let kbb = pieces[color][5];
        if kbb == 0 {
            continue;
        }
        let ksq = kbb.trailing_zeros() as usize;
        let (kf, kr) = ((ksq % 8) as i32, (ksq / 8) as i32);
        let own_all: u64 = pieces[color].iter().sum();
        let opp_diag = pieces[1 - color][2] | pieces[1 - color][4];
        let opp_orth = pieces[1 - color][3] | pieces[1 - color][4];
        for &(df, dr, is_diag) in &DIRS {
            let mut f = kf + df;
            let mut r = kr + dr;
            let mut blocker: Option<u64> = None;
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let bit = 1u64 << (r as usize * 8 + f as usize);
                if occupied & bit != 0 {
                    if blocker.is_none() {
                        if own_all & bit != 0 {
                            blocker = Some(bit);
                        } else {
                            break;
                        }
                    } else {
                        let sliders = if is_diag { opp_diag } else { opp_orth };
                        if sliders & bit != 0 {
                            pinned |= blocker.unwrap();
                        }
                        break;
                    }
                }
                f += df;
                r += dr;
            }
        }
    }
    pinned
}

fn king_zone_escape(pieces: &[[u64; 6]; 2]) -> u64 {
    let (_, king_t) = leaper_tables();
    let att0 = attack_map(pieces, 0);
    let att1 = attack_map(pieces, 1);
    let occ0: u64 = pieces[0].iter().sum();
    let occ1: u64 = pieces[1].iter().sum();
    let mut esc = 0u64;
    if pieces[0][5] != 0 {
        esc |= king_t[pieces[0][5].trailing_zeros() as usize] & !occ0 & !att1;
    }
    if pieces[1][5] != 0 {
        esc |= king_t[pieces[1][5].trailing_zeros() as usize] & !occ1 & !att0;
    }
    esc
}

fn legal_moves(board: &Board) -> Vec<Move> {
    let mut out = Vec::with_capacity(48);
    board.generate_moves(|ms| {
        out.extend(ms);
        false
    });
    out
}

/// Compute STM-canonical `[pinned, escape]` bitboards without legal-move playback.
pub fn compute_pinned_escape(board: &Board, flip: bool) -> [u64; 2] {
    let pieces = board_pieces(board);
    let pinned = pinned_both(&pieces);
    let escape = king_zone_escape(&pieces);
    if flip {
        [mirror_u64(pinned), mirror_u64(escape)]
    } else {
        [pinned, escape]
    }
}

/// Compute STM-canonical `[gives_check, pinned, escape, unsafe_check]` bitboards
/// and checking moves using a pre-generated `all_legal` move slice.
pub fn compute_aux_masks_with_legal(
    board: &Board,
    all_legal: &[Move],
    flip: bool,
) -> ([u64; 4], Vec<Move>) {
    let pieces = board_pieces(board);
    let stm = if flip { 1usize } else { 0usize };
    let opp_color = 1 - stm;
    let mut gives_check = 0u64;
    let mut unsafe_check = 0u64;
    let mut checking_moves: Vec<Move> = Vec::new();
    for &mv in all_legal {
        let mut after = board.clone();
        after.play_unchecked(mv);
        if after.checkers().0 != 0 {
            gives_check |= 1u64 << sq_idx(mv.from);
            checking_moves.push(mv);
            let after_pieces = board_pieces(&after);
            if attack_map(&after_pieces, opp_color) >> sq_idx(castle_dest_sq(&mv, board)) & 1 == 1 {
                unsafe_check |= 1u64 << sq_idx(mv.from);
            }
        }
    }
    let pinned = pinned_both(&pieces);
    let escape = king_zone_escape(&pieces);
    let masks = [gives_check, pinned, escape, unsafe_check].map(|m| {
        if flip { mirror_u64(m) } else { m }
    });
    (masks, checking_moves)
}

/// Compute STM-canonical `[gives_check, pinned, escape, unsafe_check]` bitboards.
pub fn compute_aux_masks(board: &Board, flip: bool) -> [u64; 4] {
    let all_legal = legal_moves(board);
    compute_aux_masks_with_legal(board, &all_legal, flip).0
}

/// Canonical q_idx set of all legal moves on `board` (STM-flipped if `flip`).
/// Used to drop illegal PV/label moves instead of storing phantom targets
/// (e.g. Chess960 king-takes-rook castling lines in the Lichess dump).
fn legal_qidx_set(board: &Board, flip: bool) -> HashSet<u16> {
    legal_moves(board)
        .iter()
        .map(|mv| move_to_q_idx(mv, board, flip))
        .collect()
}

/// Build one 160-byte `REC_DT_V2` record from a FEN + its MultiPV list.
pub fn build_record_v2(
    fen: &str,
    depth: i64,
    pvs: &[PvIn],
    opts: &PrepOpts,
) -> Option<(String, [u8; REC_V2])> {
    if depth < opts.min_depth {
        return None;
    }
    if opts.min_knodes > 0 && pvs.first().map_or(0, |p| p.knodes) < opts.min_knodes {
        return None;
    }
    let board = parse_board(fen)?;
    let flip = board.side_to_move() == Color::Black;
    let stm = if flip { 1usize } else { 0usize };

    struct Cand<'a> {
        q_idx: u16,
        cp_i16: i16,
        sort_key: f64,
        raw_first: &'a str,
        raw_second: &'a str,
        mate_ply: Option<u8>,
    }
    let mut cands: Vec<Cand<'_>> = Vec::with_capacity(pvs.len().min(MAX_SLOTS));
    let mut seen_qidx: Vec<u16> = Vec::with_capacity(MAX_SLOTS);
    for pv in pvs.iter() {
        if pv.first.is_empty() {
            continue;
        }
        let Some((cp_i16, sort_key, mate_ply)) = encode_stm_score(pv.cp, pv.mate, flip) else {
            continue;
        };
        let mv_norm = normalize_castle(&pv.first, &board);
        let Some(q_idx) = uci_to_q_idx(&mv_norm, flip) else {
            continue;
        };
        cands.push(Cand {
            q_idx,
            cp_i16,
            sort_key,
            raw_first: pv.first.as_str(),
            raw_second: pv.second.as_str(),
            mate_ply,
        });
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by(|a, b| b.sort_key.total_cmp(&a.sort_key));
    // Deduplicate same q_idx (keep highest sort_key).
    cands.retain(|c| {
        if seen_qidx.contains(&c.q_idx) {
            false
        } else {
            seen_qidx.push(c.q_idx);
            true
        }
    });
    // Drop PV moves that are not legal here (corrupt lines, Chess960 castle
    // encodings). Phantom targets silently poison policy/Q losses.
    {
        let legal_q = legal_qidx_set(&board, flip);
        cands.retain(|c| legal_q.contains(&c.q_idx));
        if cands.is_empty() {
            return None;
        }
    }
    cands.truncate(MAX_PV_SLOTS);
    let num_pvs = cands.len();
    let all_legal = legal_moves(&board);
    let is_forced = opts.forced_max_legal > 0 && all_legal.len() <= opts.forced_max_legal;
    if num_pvs < opts.min_pvs && !is_forced {
        let keep_low = opts.low_pv_keep > 0.0
            && (fnv1a(fen) ^ 0xA5A5_5A5A_1234_5678) % 1000 < (opts.low_pv_keep * 1000.0) as u64;
        if !keep_low {
            return None;
        }
    }

    let best_cp = cands[0].cp_i16;
    let best_first = cands[0].raw_first;
    let best_second = cands[0].raw_second;
    let best_mate = cands[0].mate_ply;

    // Optional stratification downsampling matching Track B semantics.
    let best_wp_approx = if best_cp.abs() > 29000 {
        if best_cp > 0 { 1.0 } else { 0.0 }
    } else {
        cp_to_wp(best_cp as f64)
    };
    if opts.decided_drop > 0.0 && best_mate.is_none() && (best_wp_approx > 0.98 || best_wp_approx < 0.02) {
        if fnv1a(fen) % 1000 < (opts.decided_drop * 1000.0) as u64 {
            return None;
        }
    }

    let pieces = board_pieces(&board);
    let mut rec = [0u8; REC_V2];
    let piece_token = |color: usize, piece: usize| -> u8 {
        (piece + 1 + if color == stm { 0 } else { 6 }) as u8
    };
    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = pieces[color][piece];
            while bb != 0 {
                let s = bb.trailing_zeros() as usize;
                rec[s ^ if flip { 56 } else { 0 }] = piece_token(color, piece);
                bb &= bb - 1;
            }
        }
    }
    if opts.opening_drop > 0.0 {
        let piece_count = rec[..64].iter().filter(|&&t| t != 0).count();
        if piece_count >= 31
            && (fnv1a(fen) ^ 0x9E3779B97F4A7C15) % 1000 < (opts.opening_drop * 1000.0) as u64
        {
            return None;
        }
    }

    // Aux masks (STM-mirrored if flip).
    let (masks, checking_moves) = compute_aux_masks_with_legal(&board, &all_legal, flip);

    let best_mv = uci_to_cozy_move(best_first, &board);
    let best_is_check = best_mv.map_or(false, |bm| {
        checking_moves.iter().any(|m| {
            m.from == bm.from && m.to == bm.to && m.promotion == bm.promotion
        })
    });
    let mut opp_reply_check = false;
    let mut reply_idx: u16 = IDX_PAD;
    if let Some(bm) = best_mv {
        if all_legal.contains(&bm) {
            let mut after = board.clone();
            after.play_unchecked(bm);
            for om in legal_moves(&after) {
                let mut after2 = after.clone();
                after2.play_unchecked(om);
                if after2.checkers().0 != 0 {
                    opp_reply_check = true;
                    break;
                }
            }
            // Extract opponent's best reply (ply 2) in CURRENT board's STM coords,
            // plain 4096-way (promo bits masked off per v2.2 §3.3).
            if !best_second.is_empty() {
                let sec_norm = normalize_castle(best_second, &after);
                if let Some(rmv) = uci_to_cozy_move(&sec_norm, &after) {
                    if legal_moves(&after).contains(&rmv) {
                        if let Some(ri) = uci_to_q_idx(&sec_norm, flip) {
                            reply_idx = ri & 0x0FFF;
                        }
                    }
                }
            }
        }
    }

    for (i, m) in masks.iter().enumerate() {
        rec[64 + 8 * i..72 + 8 * i].copy_from_slice(&m.to_le_bytes());
    }

    // Fill q_idx[0..12] and q_cp[0..12]:
    // Slots 0..num_pvs are scored MultiPV moves; remaining slots (if num_pvs >= 2)
    // are filled with deterministically sampled unscored legal non-PV moves for hinge loss.
    let mut q_idx = [IDX_PAD; MAX_SLOTS];
    let mut q_cp = [CP_PAD; MAX_SLOTS];
    for (i, c) in cands.iter().enumerate() {
        q_idx[i] = c.q_idx;
        q_cp[i] = c.cp_i16;
    }
    let mut slot = num_pvs;
    if num_pvs >= 2 && slot < MAX_SLOTS {
        let mut non_pv: Vec<u16> = Vec::with_capacity(all_legal.len());
        for &mv in &all_legal {
            let qi = move_to_q_idx(&mv, &board, flip);
            if !seen_qidx.contains(&qi) && !non_pv.contains(&qi) {
                non_pv.push(qi);
            }
        }
        if !non_pv.is_empty() {
            // Deterministic Fisher-Yates prefix using FNV-1a seed from FEN.
            let mut rng = fnv1a(fen) | 1;
            let take = (MAX_SLOTS - slot).min(non_pv.len());
            for i in 0..take {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = i + (rng as usize % (non_pv.len() - i));
                non_pv.swap(i, j);
                q_idx[slot] = non_pv[i];
                q_cp[slot] = UNSCORED_NON_PV;
                slot += 1;
            }
        }
    }
    for i in 0..MAX_SLOTS {
        rec[96 + 2 * i..98 + 2 * i].copy_from_slice(&q_idx[i].to_le_bytes());
        rec[120 + 2 * i..122 + 2 * i].copy_from_slice(&q_cp[i].to_le_bytes());
    }
    rec[144..146].copy_from_slice(&best_cp.to_le_bytes());
    rec[146..148].copy_from_slice(&0u16.to_le_bytes()); // q_mask = 0 for MultiPV
    rec[148..150].copy_from_slice(&reply_idx.to_le_bytes());

    let rights = |c: Color, short: bool| -> bool {
        let r = board.castle_rights(c);
        if short { r.short.is_some() } else { r.long.is_some() }
    };
    let opp = if flip { Color::White } else { Color::Black };
    let castle_bits: u8 = (rights(board.side_to_move(), true) as u8)
        | ((rights(board.side_to_move(), false) as u8) << 1)
        | ((rights(opp, true) as u8) << 2)
        | ((rights(opp, false) as u8) << 3);
    let ep_bits: u8 = board.en_passant().map(|f| f as u8 + 1).unwrap_or(0);
    let hm_bucket: u8 = (board.halfmove_clock() / 10).min(10);
    rec[150] = castle_bits;
    rec[151] = ep_bits;
    rec[152] = hm_bucket;
    rec[153] = 0; // rep_state = 0 for static position dumps

    let flags: u8 = ((board.checkers().0 != 0) as u8)
        | ((opp_reply_check as u8) << 1)
        | ((best_is_check as u8) << 2);

    rec[154] = 255; // wdl_game unavailable
    rec[155] = flags;
    rec[156] = num_pvs as u8;
    rec[157] = num_pvs as u8; // num_scored == num_pvs for HF
    rec[158] = opts.source_id;
    rec[159] = best_mate.unwrap_or(255);

    Some((pos_key(&board), rec))
}

/// Invert ChessBench static Lichess win probability (`1 / (1 + exp(-0.00368208 * cp))`)
/// back to STM-relative `i16` centipawns, mapping exact `1.0`/`0.0` to `±29001`.
pub fn invert_lichess_wp_to_cp(wp: f64) -> Option<i16> {
    if !wp.is_finite() {
        return None;
    }
    if wp >= 1.0 - 1e-7 {
        return Some(29001);
    }
    if wp <= 1e-7 {
        return Some(-29001);
    }
    let logit = (wp / (1.0 - wp)).ln();
    let cp = (logit / 0.00368208).round().clamp(-29000.0, 29000.0) as i16;
    Some(cp)
}

fn fill_board_aux_and_masks(
    board: &Board,
    best_mv: Option<Move>,
    best_second: &str,
    rep_state: u8,
    rec: &mut [u8; REC_V2],
) -> (Vec<Move>, bool, u16) {
    let flip = board.side_to_move() == Color::Black;
    let stm = if flip { 1usize } else { 0usize };
    let pieces = board_pieces(board);
    let piece_token = |color: usize, piece: usize| -> u8 {
        (piece + 1 + if color == stm { 0 } else { 6 }) as u8
    };
    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = pieces[color][piece];
            while bb != 0 {
                let s = bb.trailing_zeros() as usize;
                rec[s ^ if flip { 56 } else { 0 }] = piece_token(color, piece);
                bb &= bb - 1;
            }
        }
    }

    let all_legal = legal_moves(board);
    let (masks, checking_moves) = compute_aux_masks_with_legal(board, &all_legal, flip);
    for (i, m) in masks.iter().enumerate() {
        rec[64 + 8 * i..72 + 8 * i].copy_from_slice(&m.to_le_bytes());
    }

    let best_is_check = best_mv.map_or(false, |bm| {
        checking_moves.iter().any(|m| {
            m.from == bm.from && m.to == bm.to && m.promotion == bm.promotion
        })
    });
    let mut opp_reply_check = false;
    let mut reply_idx: u16 = IDX_PAD;
    if let Some(bm) = best_mv {
        if all_legal.contains(&bm) {
            let mut after = board.clone();
            after.play_unchecked(bm);
            for om in legal_moves(&after) {
                let mut after2 = after.clone();
                after2.play_unchecked(om);
                if after2.checkers().0 != 0 {
                    opp_reply_check = true;
                    break;
                }
            }
            if !best_second.is_empty() {
                let sec_norm = normalize_castle(best_second, &after);
                if let Some(rmv) = uci_to_cozy_move(&sec_norm, &after) {
                    if legal_moves(&after).contains(&rmv) {
                        if let Some(ri) = uci_to_q_idx(&sec_norm, flip) {
                            reply_idx = ri & 0x0FFF;
                        }
                    }
                }
            }
        }
    }

    let rights = |c: Color, short: bool| -> bool {
        let r = board.castle_rights(c);
        if short { r.short.is_some() } else { r.long.is_some() }
    };
    let opp = if flip { Color::White } else { Color::Black };
    let castle_bits: u8 = (rights(board.side_to_move(), true) as u8)
        | ((rights(board.side_to_move(), false) as u8) << 1)
        | ((rights(opp, true) as u8) << 2)
        | ((rights(opp, false) as u8) << 3);
    let ep_bits: u8 = board.en_passant().map(|f| f as u8 + 1).unwrap_or(0);
    let hm_bucket: u8 = (board.halfmove_clock() / 10).min(10);
    rec[150] = castle_bits;
    rec[151] = ep_bits;
    rec[152] = hm_bucket;
    rec[153] = rep_state.min(2);

    let flags: u8 = ((board.checkers().0 != 0) as u8)
        | ((opp_reply_check as u8) << 1)
        | ((best_is_check as u8) << 2);
    rec[155] = flags;
    (all_legal, flip, reply_idx)
}

/// Build a `REC_DT_V2` record from ChessBench `(uci, win_prob)` pairs.
/// Illegal moves are dropped; fewer than 2 distinct legal moves yields `None`
/// (singleton rows carry no policy/value supervision — the v3 dead-row class).
/// Otherwise packs top-8 PVs (`0..num_pvs`) plus up to 4 worst/losing moves
/// into `8..12` (`q_mask` bits set).
pub fn build_chessbench_record_v2(
    fen: &str,
    moves_wps: &[(String, f64)],
) -> Option<(String, [u8; REC_V2])> {
    if moves_wps.is_empty() {
        return None;
    }
    let board = parse_board(fen)?;
    let flip = board.side_to_move() == Color::Black;
    let mut parsed: Vec<(u16, i16, f64, String)> = Vec::with_capacity(moves_wps.len());
    for (uci, wp) in moves_wps {
        let Some(cp_i16) = invert_lichess_wp_to_cp(*wp) else { continue };
        let mv_norm = normalize_castle(uci, &board);
        let Some(qi) = uci_to_q_idx(&mv_norm, flip) else { continue };
        parsed.push((qi, cp_i16, *wp, mv_norm));
    }
    if parsed.is_empty() {
        return None;
    }
    parsed.sort_by(|a, b| b.2.total_cmp(&a.2));
    // Deduplicate same-move entries (keep highest win prob, first after sort).
    // Reorganized per-position sources (e.g. chess-av-mates) can repeat a move.
    {
        let mut seen_qi: Vec<u16> = Vec::with_capacity(parsed.len());
        parsed.retain(|p| {
            if seen_qi.contains(&p.0) {
                false
            } else {
                seen_qi.push(p.0);
                true
            }
        });
    }
    // Drop illegal moves (never store phantom targets), then require >= 2
    // distinct legal moves: a singleton row carries no policy/value
    // supervision (the v3 dead-row class) and must not be emitted.
    {
        let legal_q = legal_qidx_set(&board, flip);
        parsed.retain(|p| legal_q.contains(&p.0));
    }
    if parsed.len() < 2 {
        return None;
    }

    let mut rec = [0u8; REC_V2];
    let mut q_idx = [IDX_PAD; MAX_SLOTS];
    let mut q_cp = [CP_PAD; MAX_SLOTS];
    let mut q_mask: u16 = 0;

    let best_mv = uci_to_cozy_move(&parsed[0].3, &board);
    let (_, _, reply_idx) = fill_board_aux_and_masks(&board, best_mv, "", 0, &mut rec);
    let num_pvs = parsed.len().min(MAX_PV_SLOTS);
    for i in 0..num_pvs {
        q_idx[i] = parsed[i].0;
        q_cp[i] = parsed[i].1;
    }
    let mut num_scored = num_pvs;
    if parsed.len() > num_pvs {
        // Pack worst/losing moves from the tail into 8..12 (`q_mask` bits set).
        let tail_start = num_pvs.max(parsed.len().saturating_sub(MAX_SLOTS - num_pvs));
        for item in parsed[tail_start..].iter().rev() {
            if num_scored >= MAX_SLOTS {
                break;
            }
            q_idx[num_scored] = item.0;
            q_cp[num_scored] = item.1;
            q_mask |= 1u16 << num_scored;
            num_scored += 1;
        }
    }
    for i in 0..MAX_SLOTS {
        rec[96 + 2 * i..98 + 2 * i].copy_from_slice(&q_idx[i].to_le_bytes());
        rec[120 + 2 * i..122 + 2 * i].copy_from_slice(&q_cp[i].to_le_bytes());
    }
    rec[144..146].copy_from_slice(&parsed[0].1.to_le_bytes());
    rec[146..148].copy_from_slice(&q_mask.to_le_bytes());
    rec[148..150].copy_from_slice(&reply_idx.to_le_bytes());
    rec[154] = 255;
    rec[156] = num_pvs as u8;
    rec[157] = num_scored as u8;
    rec[158] = 1;
    rec[159] = 255;
    Some((pos_key(&board), rec))
}

/// Build a `REC_DT_V2` record from an engine self-play / blunder-mined position.
/// `pvs`: STM-sorted MultiPV lines; `hard_negs`: `(uci, stm_cp_i16)` for blunder/sampled moves.
pub fn build_game_record_v2(
    fen: &str,
    pvs: &[PvIn],
    hard_negs: &[(String, i16)],
    wdl_game: u8,
    plies_left: u8,
    rep_state: u8,
    source_id: u8,
) -> Option<(String, [u8; REC_V2])> {
    let board = parse_board(fen)?;
    let flip = board.side_to_move() == Color::Black;

    struct Cand<'a> {
        q_idx: u16,
        cp_i16: i16,
        sort_key: f64,
        raw_first: &'a str,
        raw_second: &'a str,
        mate_ply: Option<u8>,
    }
    let mut cands: Vec<Cand<'_>> = Vec::with_capacity(pvs.len());
    let mut seen_qidx: Vec<u16> = Vec::with_capacity(MAX_SLOTS);
    for pv in pvs {
        if pv.first.is_empty() {
            continue;
        }
        let Some((cp_i16, sort_key, mate_ply)) = encode_stm_score(pv.cp, pv.mate, flip) else {
            continue;
        };
        let mv_norm = normalize_castle(&pv.first, &board);
        let Some(q_idx) = uci_to_q_idx(&mv_norm, flip) else {
            continue;
        };
        cands.push(Cand {
            q_idx, cp_i16, sort_key,
            raw_first: pv.first.as_str(),
            raw_second: pv.second.as_str(),
            mate_ply,
        });
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by(|a, b| b.sort_key.total_cmp(&a.sort_key));
    cands.retain(|c| {
        if seen_qidx.contains(&c.q_idx) { false } else { seen_qidx.push(c.q_idx); true }
    });
    // Drop illegal PV moves (phantom targets); legal set reused for hard_negs below.
    let legal_q = legal_qidx_set(&board, flip);
    cands.retain(|c| legal_q.contains(&c.q_idx));
    if cands.is_empty() {
        return None;
    }
    // seen_qidx must only contain kept PVs for the neg/hinge exclusion checks.
    seen_qidx.retain(|q| legal_q.contains(q));
    cands.truncate(MAX_PV_SLOTS);
    let num_pvs = cands.len();

    let mut rec = [0u8; REC_V2];
    let best_mv = uci_to_cozy_move(cands[0].raw_first, &board);
    let (all_legal, _, reply_idx) = fill_board_aux_and_masks(
        &board, best_mv, cands[0].raw_second, rep_state, &mut rec,
    );

    let mut q_idx = [IDX_PAD; MAX_SLOTS];
    let mut q_cp = [CP_PAD; MAX_SLOTS];
    let mut q_mask: u16 = 0;
    for (i, c) in cands.iter().enumerate() {
        q_idx[i] = c.q_idx;
        q_cp[i] = c.cp_i16;
    }
    let mut slot = num_pvs;
    for (uci, neg_cp) in hard_negs {
        if slot >= MAX_SLOTS {
            break;
        }
        let mv_norm = normalize_castle(uci, &board);
        if let Some(qi) = uci_to_q_idx(&mv_norm, flip) {
            if legal_q.contains(&qi) && !seen_qidx.contains(&qi) {
                seen_qidx.push(qi);
                q_idx[slot] = qi;
                q_cp[slot] = *neg_cp;
                q_mask |= 1u16 << slot;
                slot += 1;
            }
        }
    }
    let num_scored = slot;
    if num_pvs >= 2 && slot < MAX_SLOTS {
        // Deterministic Fisher-Yates over legal non-PV moves (same sampler as
        // build_record_v2) — movegen-order fill biases hinge slots to early
        // from-squares.
        let mut non_pv: Vec<u16> = Vec::with_capacity(all_legal.len());
        for &mv in &all_legal {
            let qi = move_to_q_idx(&mv, &board, flip);
            if !seen_qidx.contains(&qi) && !non_pv.contains(&qi) {
                non_pv.push(qi);
            }
        }
        let mut rng = fnv1a(fen) | 1;
        let take = (MAX_SLOTS - slot).min(non_pv.len());
        for i in 0..take {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = i + (rng as usize % (non_pv.len() - i));
            non_pv.swap(i, j);
            q_idx[slot] = non_pv[i];
            q_cp[slot] = UNSCORED_NON_PV;
            slot += 1;
        }
    }
    for i in 0..MAX_SLOTS {
        rec[96 + 2 * i..98 + 2 * i].copy_from_slice(&q_idx[i].to_le_bytes());
        rec[120 + 2 * i..122 + 2 * i].copy_from_slice(&q_cp[i].to_le_bytes());
    }
    rec[144..146].copy_from_slice(&cands[0].cp_i16.to_le_bytes());
    rec[146..148].copy_from_slice(&q_mask.to_le_bytes());
    rec[148..150].copy_from_slice(&reply_idx.to_le_bytes());
    rec[154] = wdl_game;
    rec[156] = num_pvs as u8;
    rec[157] = num_scored as u8;
    rec[158] = source_id;
    rec[159] = cands[0].mate_ply.map_or(plies_left, |mp| mp.min(plies_left));
    Some((pos_key(&board), rec))
}

fn read_varint(buf: &[u8], mut pos: usize) -> Option<(usize, usize)> {
    let mut shift = 0u32;
    let mut val = 0usize;
    while pos < buf.len() {
        let b = buf[pos];
        pos += 1;
        val |= ((b & 0x7F) as usize) << shift;
        if b & 0x80 == 0 {
            return Some((val, pos));
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
    None
}

/// Decode one DeepMind `TupleCoder((StrUtf8Coder, StrUtf8Coder, FloatCoder))` record.
pub fn decode_bag_action_value(rec: &[u8]) -> Option<(&str, &str, f64)> {
    let (n1, p1) = read_varint(rec, 0)?;
    let fen = std::str::from_utf8(rec.get(p1..p1 + n1)?).ok()?;
    let (n2, p2) = read_varint(rec, p1 + n1)?;
    let mv = std::str::from_utf8(rec.get(p2..p2 + n2)?).ok()?;
    let fp = rec.get(p2 + n2..p2 + n2 + 8)?;
    let wp = f64::from_be_bytes(fp.try_into().ok()?);
    Some((fen, mv, wp))
}

/// Iterate record slices inside a DeepMind uncompressed `.bag` file.
pub fn bag_record_ranges(bytes: &[u8]) -> Result<Vec<(usize, usize)>, String> {
    if bytes.len() < 8 {
        return Err("bag file smaller than 8-byte footer".to_string());
    }
    let idx_start = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap()) as usize;
    if idx_start > bytes.len() || (bytes.len() - idx_start) % 8 != 0 {
        return Err("invalid bag index footer".to_string());
    }
    let n = (bytes.len() - idx_start) / 8;
    let mut out = Vec::with_capacity(n);
    let mut prev = 0usize;
    for i in 0..n {
        let off = idx_start + i * 8;
        let end = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
        if end < prev || end > idx_start {
            return Err("corrupt bag record offset".to_string());
        }
        out.push((prev, end));
        prev = end;
    }
    Ok(out)
}

pub fn exclusion_from_bag(path: &str) -> HashSet<String> {
    bag_keys(path, pos_key)
}

pub fn exclusion_from_bag_canonical(path: &str) -> HashSet<[u8; 66]> {
    bag_keys(path, canonical_key)
}

fn bag_keys<K: Eq + std::hash::Hash>(path: &str, key: fn(&Board) -> K) -> HashSet<K> {
    // Fail closed: a typo'd exclusion path must abort, never silently train
    // on the eval set (the exact v3 contamination class).
    let mut set = HashSet::new();
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("prep_v2: cannot read bag {path}: {e}"));
    let ranges = bag_record_ranges(&bytes).unwrap_or_else(|e| panic!("prep_v2: bad bag index {path}: {e}"));
    for (s, e) in ranges {
        let (fen, _, _) = decode_bag_action_value(&bytes[s..e])
            .unwrap_or_else(|| panic!("prep_v2: bad record in {path} at {s}"));
        let b = parse_board(fen).unwrap_or_else(|| panic!("prep_v2: bad FEN in {path} at {s}"));
        set.insert(key(&b));
    }
    set
}

fn uci_play(b: &mut Board, uci: &str) -> bool {
    let norm = normalize_castle(uci, b);
    match uci_to_cozy_move(&norm, b) {
        Some(mv) => b.try_play(mv).is_ok(),
        None => false,
    }
}

pub fn exclusion_from_puzzles(path: &str) -> HashSet<String> {
    puzzle_keys(path, pos_key)
}

/// Comma-separated list of puzzle CSVs (each with FEN/Moves columns).
pub fn exclusion_from_puzzles_list(list: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for p in list.split(',') {
        let p = p.trim();
        if !p.is_empty() {
            set.extend(exclusion_from_puzzles(p));
        }
    }
    set
}

/// Canonical 66-byte model-input key (boards + castle byte + ep byte) exactly
/// as builders pack it into a record. Two absolute positions that differ only
/// by color-swap + rank flip (canonical twins) share this key while their
/// `pos_key`s differ — exclusion by canonical key closes that leak, which
/// matters because the model only ever sees the canonical form.
/// Duplicates builder logic on purpose; guarded by unit test
/// `canonical_key_matches_builder_key`.
pub fn canonical_key(b: &Board) -> [u8; 66] {
    let flip = b.side_to_move() == Color::Black;
    let stm = if flip { 1usize } else { 0usize };
    let pieces = board_pieces(b);
    let mut k = [0u8; 66];
    for color in 0..2usize {
        for piece in 0..6usize {
            let token = (piece + 1 + if color == stm { 0 } else { 6 }) as u8;
            let mut bb = pieces[color][piece];
            while bb != 0 {
                let s = bb.trailing_zeros() as usize;
                k[s ^ if flip { 56 } else { 0 }] = token;
                bb &= bb - 1;
            }
        }
    }
    let rights = |c: Color, short: bool| -> bool {
        let r = b.castle_rights(c);
        if short { r.short.is_some() } else { r.long.is_some() }
    };
    let opp = if flip { Color::White } else { Color::Black };
    k[64] = (rights(b.side_to_move(), true) as u8)
        | ((rights(b.side_to_move(), false) as u8) << 1)
        | ((rights(opp, true) as u8) << 2)
        | ((rights(opp, false) as u8) << 3);
    k[65] = b.en_passant().map(|f| f as u8 + 1).unwrap_or(0);
    k
}

pub fn record_key(rec: &[u8; REC_V2]) -> [u8; 66] {
    let mut k = [0u8; 66];
    k[..64].copy_from_slice(&rec[..64]);
    k[64..].copy_from_slice(&rec[150..152]);
    k
}

/// Match training/loss.py::apply_horizontal_mirror, including its eligibility guard.
pub fn mirror_key(mut key: [u8; 66]) -> Option<[u8; 66]> {
    if key[64] != 0 || key[65] != 0 {
        return None;
    }
    for rank in key[..64].chunks_exact_mut(8) {
        rank.reverse();
    }
    Some(key)
}

pub fn include_mirrors(keys: &mut HashSet<[u8; 66]>) {
    let mirrors: Vec<_> = keys.iter().copied().filter_map(mirror_key).collect();
    keys.extend(mirrors);
}

/// Canonical-key exclusion set from a puzzles CSV (FEN + every solution ply).
pub fn exclusion_from_puzzles_canonical(path: &str) -> HashSet<[u8; 66]> {
    puzzle_keys(path, canonical_key)
}

fn puzzle_keys<K: Eq + std::hash::Hash>(path: &str, key: fn(&Board) -> K) -> HashSet<K> {
    let mut set = HashSet::new();
    let f = File::open(path).unwrap_or_else(|e| panic!("prep_v2: cannot open puzzles {path}: {e}"));
    let mut lines = BufReader::new(f).lines();
    let header = lines
        .next()
        .and_then(|r| r.ok())
        .unwrap_or_else(|| panic!("prep_v2: puzzles csv {path} has no readable header"));
    let cols: Vec<&str> = header.trim().split(',').collect();
    let fen_i = cols.iter().position(|c| *c == "FEN");
    let mv_i = cols.iter().position(|c| *c == "Moves");
    let (Some(fi), Some(mi)) = (fen_i, mv_i) else {
        panic!("prep_v2: puzzles csv {path} lacks FEN/Moves columns (header: {header})");
    };
    for line in lines {
        let line = line.unwrap_or_else(|e| panic!("prep_v2: reading {path}: {e}"));
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        // PGN and Solution may contain commas. In the DeepMind layout
        // FEN and Moves are the final two fields, as in puzzles_fast.
        assert!(parts.len() >= cols.len(), "short puzzle row in {path}");
        let offset = if fi + 2 == cols.len() && mi == fi + 1 { parts.len() - cols.len() } else { 0 };
        let mut b = parse_board(parts[fi + offset]).unwrap_or_else(|| panic!("bad FEN in {path}: {line}"));
        set.insert(key(&b));
        for mv in parts[mi + offset].split_whitespace() {
            assert!(uci_play(&mut b, mv), "bad move {mv} in {path}: {line}");
            set.insert(key(&b));
        }
    }
    set
}

/// Canonical-key exclusion set from an EPD file (first 4 fields per line).
pub fn exclusion_from_epd_canonical(path: &str) -> HashSet<[u8; 66]> {
    epd_keys(path, canonical_key)
}

fn epd_keys<K: Eq + std::hash::Hash>(path: &str, key: fn(&Board) -> K) -> HashSet<K> {
    let mut set = HashSet::new();
    let f = File::open(path).unwrap_or_else(|e| panic!("prep_v2: cannot open epd {path}: {e}"));
    for line in BufReader::new(f).lines() {
        let line = line.unwrap_or_else(|e| panic!("prep_v2: reading {path}: {e}"));
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        assert!(t.len() >= 4, "short EPD row in {path}: {line}");
        let b = parse_board(&t[..4].join(" ")).unwrap_or_else(|| panic!("bad EPD in {path}: {line}"));
        set.insert(key(&b));
    }
    set
}

pub fn exclusion_from_epd(path: &str) -> HashSet<String> {
    epd_keys(path, pos_key)
}

pub fn arg_flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
        .or_else(|| {
            args.iter()
                .find(|a| a.starts_with(&format!("{name}=")))
                .map(|a| a[name.len() + 1..].to_string())
        })
}

pub fn exclusion_from_v2_boards(path: &str) -> HashSet<[u8; 66]> {
    use std::io::Read;
    let mut set = HashSet::new();
    let mut f = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("prep_v2: cannot open v2 bin {path}: {e}")));
    let mut buf = [0u8; REC_V2];
    while !f.fill_buf().unwrap().is_empty() {
        f.read_exact(&mut buf).unwrap_or_else(|e| panic!("prep_v2: reading {path}: {e}"));
        set.insert(record_key(&buf));
    }
    set
}

pub struct RecordWriterV2 {
    out_dir: String,
    val_pos: u64,
    val_stride: u64,
    shard_pos: u64,
    max_pos: u64,
    exclude: HashSet<String>,
    exclude_boards: HashSet<[u8; 66]>,
    val_keys: HashSet<String>,
    train_hashes: HashSet<u64>,
    val_writer: Option<BufWriter<File>>,
    train_writer: Option<BufWriter<File>>,
    shard_idx: u64,
    in_shard: u64,
    pub val_written: u64,
    pub train_written: u64,
    pub skipped: u64,
}

impl RecordWriterV2 {
    pub fn with_val_stride(
        out_dir: &str,
        val_pos: u64,
        shard_pos: u64,
        max_pos: u64,
        exclude: HashSet<String>,
        val_stride: u64,
    ) -> Self {
        std::fs::create_dir_all(out_dir).unwrap();
        let effective_stride = if val_pos == 0 {
            1
        } else if val_stride > 0 {
            val_stride
        } else if max_pos > 0 {
            ((max_pos + val_pos) / val_pos).max(1)
        } else {
            200
        };
        // Legacy --puzzles / --exclude-epd / --exclude-bag keys are three
        // FEN fields (EP omitted). Keep their original broad match and
        // also protect the canonical, mirror-eligible form.
        let mut exclude_boards: HashSet<_> = exclude.iter()
            .filter_map(|key| parse_board(&format!("{key} -")))
            .map(|board| canonical_key(&board))
            .collect();
        include_mirrors(&mut exclude_boards);
        Self {
            out_dir: out_dir.to_string(),
            val_pos,
            val_stride: effective_stride,
            shard_pos,
            max_pos,
            exclude,
            exclude_boards,
            val_keys: HashSet::new(),
            train_hashes: HashSet::new(),
            val_writer: None,
            train_writer: None,
            shard_idx: 0,
            in_shard: 0,
            val_written: 0,
            train_written: 0,
            skipped: 0,
        }
    }

    pub fn set_exclude_boards(&mut self, mut boards: HashSet<[u8; 66]>) {
        include_mirrors(&mut boards);
        self.exclude_boards.extend(boards);
    }

    pub fn write(&mut self, key: &str, rec: &[u8; REC_V2]) -> bool {
        if self.exclude.contains(key) || self.val_keys.contains(key) {
            self.skipped += 1;
            return false;
        }
        if !self.exclude_boards.is_empty() && self.exclude_boards.contains(&record_key(rec)) {
            self.skipped += 1;
            return false;
        }
        // Dedup on the canonical hash (boards, castle, ep), checked BEFORE
        // val routing and inserted for BOTH branches: a canonical twin of a
        // val row (color-swap + rank flip, different pos_key) must not land
        // in train, and vice versa. Same pos_key always routes identically
        // (fnv stride is per-key; the val quota only fills).
        let th = fnv1a_bytes(&rec[150..152], fnv1a_bytes(&rec[..64], 0xCBF29CE484222325));
        if self.train_hashes.contains(&th) {
            self.skipped += 1;
            return false;
        }
        if self.val_written < self.val_pos && (fnv1a(key) % self.val_stride == 0) {
            // Protect the split in either arrival order. Training-only
            // mirror pairs remain distinct unless one goes to validation.
            if let Some(m) = mirror_key(record_key(rec)) {
                let mh = fnv1a_bytes(&m[64..], fnv1a_bytes(&m[..64], 0xCBF29CE484222325));
                if !self.train_hashes.insert(mh) {
                    self.skipped += 1;
                    return false;
                }
            }
            if self.val_writer.is_none() {
                self.val_writer = Some(BufWriter::with_capacity(
                    1 << 20,
                    File::create(format!("{}/val.bin", self.out_dir)).unwrap(),
                ));
            }
            self.val_writer.as_mut().unwrap().write_all(rec).unwrap();
            self.val_keys.insert(key.to_string());
            self.train_hashes.insert(th);
            self.val_written += 1;
            return false;
        }
        self.train_hashes.insert(th);
        if self.train_writer.is_none() || self.in_shard >= self.shard_pos {
            self.train_writer = Some(BufWriter::with_capacity(
                1 << 20,
                File::create(format!("{}/train_{:05}.bin", self.out_dir, self.shard_idx)).unwrap(),
            ));
            self.shard_idx += 1;
            self.in_shard = 0;
        }
        self.train_writer.as_mut().unwrap().write_all(rec).unwrap();
        self.train_written += 1;
        self.in_shard += 1;
        self.max_pos > 0 && self.train_written >= self.max_pos
    }

    pub fn finish(mut self) {
        drop(self.val_writer.take());
        drop(self.train_writer.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pv(cp: Option<i64>, mate: Option<i64>, first: &str, second: &str) -> PvIn {
        PvIn {
            knodes: 100,
            cp,
            mate,
            first: first.to_string(),
            second: second.to_string(),
        }
    }

    fn rd_u16(rec: &[u8; REC_V2], off: usize) -> u16 {
        u16::from_le_bytes(rec[off..off + 2].try_into().unwrap())
    }

    fn rd_i16(rec: &[u8; REC_V2], off: usize) -> i16 {
        i16::from_le_bytes(rec[off..off + 2].try_into().unwrap())
    }

    #[test]
    fn mate_ply_encoding_stm_relative() {
        // White STM: +1 -> +29999 (1 ply), +2 -> +29997 (3 plies), -1 -> -29998 (2 plies)
        assert_eq!(encode_stm_score(None, Some(1), false).unwrap().0, 29999);
        assert_eq!(encode_stm_score(None, Some(2), false).unwrap().0, 29997);
        assert_eq!(encode_stm_score(None, Some(-1), false).unwrap().0, -29998);
        // Black STM (flip=true): white-relative -1 means Black mates in 1 ply -> +29999
        assert_eq!(encode_stm_score(None, Some(-1), true).unwrap().0, 29999);
        assert_eq!(encode_stm_score(None, Some(1), true).unwrap().0, -29998);
    }

    #[test]
    fn underpromo_and_hinge_slots() {
        // Pawn on a7 can promote to Q/R/B/N; 2 PVs given -> non-PV hinge moves sampled.
        let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        let pvs = vec![
            pv(Some(900), None, "a7a8q", "e8d7"),
            pv(Some(350), None, "a7a8n", "e8d7"),
        ];
        let (_, rec) = build_record_v2(fen, 20, &pvs, &PrepOpts::default()).unwrap();
        assert_eq!(rec[156], 2); // num_pvs
        assert_eq!(rec[157], 2); // num_scored
        assert_eq!(rd_i16(&rec, 144), 900); // v_cp
        assert_eq!(rd_u16(&rec, 96), 48 * 64 + 56); // a7a8q -> promo_code=0
        assert_eq!(rd_u16(&rec, 98), (48 * 64 + 56) | (1 << 12)); // a7a8n -> promo_code=1
        assert_eq!(rd_i16(&rec, 120), 900);
        assert_eq!(rd_i16(&rec, 122), 350);
        // Remaining slots up to 12 carry UNSCORED_NON_PV (-32767)
        assert_eq!(rd_i16(&rec, 124), UNSCORED_NON_PV);
        assert_ne!(rd_u16(&rec, 96 + 4), IDX_PAD);
        // reply_idx: e8d7 -> e8(60)->d7(51) in White STM
        assert_eq!(rd_u16(&rec, 148), 60 * 64 + 51);
        assert_eq!(rec[159], 255); // plies_left unavailable
    }

    #[test]
    fn black_stm_castling_and_reply_coords() {
        let fen = "r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1";
        let pvs = vec![pv(Some(-200), None, "e8h8", "e1d1")];
        let (_, rec) = build_record_v2(fen, 20, &pvs, &PrepOpts::default()).unwrap();
        // Black STM mirrored: e8(60^56=4)->g8(62^56=6)
        assert_eq!(rd_u16(&rec, 96), 4 * 64 + 6);
        assert_eq!(rd_i16(&rec, 144), 200);
        // Reply e1(4^56=60)->d1(3^56=59)
        assert_eq!(rd_u16(&rec, 148), 60 * 64 + 59);
    }

    #[test]
    fn chessbench_single_and_grouped_records() {
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        // Single distinct legal move -> None (dead-row class must not be emitted,
        // including when dedup collapses a 2-identical-move group to one).
        assert!(build_chessbench_record_v2(fen, &[("e2e4".to_string(), 0.54)]).is_none());
        assert!(build_chessbench_record_v2(
            fen,
            &[("e2e4".to_string(), 0.54), ("e2e4".to_string(), 0.54)]
        )
        .is_none());

        // Grouped 10-move position -> top-8 PVs + 2 worst blunders in slots 8..10
        let moves: Vec<(String, f64)> = [
            ("e2e4", 0.55), ("d2d4", 0.54), ("c2c4", 0.53), ("g1f3", 0.52),
            ("b1c3", 0.51), ("e2e3", 0.50), ("d2d3", 0.49), ("g2g3", 0.48),
            ("f2f3", 0.30), ("g2g4", 0.20),
        ]
        .iter()
        .map(|(m, w)| (m.to_string(), *w))
        .collect();
        let (_, rg) = build_chessbench_record_v2(fen, &moves).unwrap();
        assert_eq!(rg[156], 8); // num_pvs = 8
        assert_eq!(rg[157], 10); // num_scored = 10
        assert_eq!(rd_u16(&rg, 146), (1 << 8) | (1 << 9)); // q_mask bits 8..9
        assert!(rd_i16(&rg, 120 + 16) < -200); // g2g4 worst blunder packed first in tail
    }

    #[test]
    fn game_record_wdl_and_plies_left() {
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let pvs = vec![pv(Some(20), None, "e7e5", "g1f3")];
        let (_, rec) = build_game_record_v2(
            fen, &pvs, &[("g7g5".to_string(), -250)], 2, 42, 1, 2,
        ).unwrap();
        assert_eq!(rec[153], 1); // rep_state
        assert_eq!(rec[154], 2); // wdl_game = Win
        assert_eq!(rec[156], 1); // num_pvs
        assert_eq!(rec[157], 2); // num_scored = 1 PV + 1 hard_neg
        assert_eq!(rd_u16(&rec, 146), 1 << 1); // q_mask bit 1
        assert_eq!(rec[158], 2); // source_id = selfplay
        assert_eq!(rec[159], 42); // plies_left
    }

    #[test]
    fn forced_moves_bypass_min_pvs_guardrail() {
        // Position where White has only 2 legal moves (king moves g1h1 or g1f1)
        let fen = "6k1/8/8/8/8/8/5r2/6K1 w - - 0 1";
        let pvs = vec![pv(Some(-900), None, "g1h1", "f2g2")];
        let mut opts = PrepOpts::default();
        opts.min_pvs = 3;
        opts.forced_max_legal = 0;
        assert!(build_record_v2(fen, 20, &pvs, &opts).is_none());
        opts.forced_max_legal = 2;
        let (_, rec) = build_record_v2(fen, 20, &pvs, &opts).unwrap();
        assert_eq!(rec[156], 1);
    }

    #[test]
    fn chessbench_duplicate_moves_deduped() {
        // Per-position reorganized sources can repeat a move with identical wp.
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let moves: Vec<(String, f64)> = [
            ("e2e4", 0.55), ("e2e4", 0.55), ("d2d4", 0.54), ("d2d4", 0.40),
        ]
        .iter()
        .map(|(m, w)| (m.to_string(), *w))
        .collect();
        let (_, rec) = build_chessbench_record_v2(fen, &moves).unwrap();
        assert_eq!(rec[156], 2); // num_pvs: e2e4 + d2d4 only
        assert_eq!(rec[157], 2); // num_scored
        assert_eq!(rd_i16(&rec, 120), rd_i16(&rec, 144)); // best cp == v_cp
        assert!(rd_i16(&rec, 122) < rd_i16(&rec, 120));
    }

    #[test]
    fn illegal_pv_moves_filtered() {
        // e1h1 is not legal here (king e1, rook a1, no h1 rook): must be dropped,
        // not stored as a phantom policy/Q target. (Chess960 castle lines in the
        // Lichess dump hit exactly this path.)
        let fen = "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1";
        let pvs = vec![
            pv(Some(900), None, "e1h1", "e8d7"),
            pv(Some(100), None, "a1a2", "e8d7"),
            pv(Some(50), None, "e1e2", "e8d7"),
        ];
        let (_, rec) = build_record_v2(fen, 20, &pvs, &PrepOpts::default()).unwrap();
        assert_eq!(rec[156], 2); // num_pvs after filtering
        assert_eq!(rd_i16(&rec, 144), 100); // v_cp = best LEGAL move
        assert_eq!(rd_u16(&rec, 96), 0 * 64 + 8); // a1a2 in slot 0
    }

    #[test]
    fn canonical_key_matches_builder_key() {
        for (fen, first, second) in [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4", "e7e5"),
            ("r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1", "e8h8", "e1d1"),
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e5d6", "e8e7"),
        ] {
            let board = parse_board(fen).unwrap();
            let key = canonical_key(&board);
            let pvs = vec![pv(Some(100), None, first, second)];
            let (_, rec) = build_record_v2(fen, 20, &pvs, &PrepOpts::default()).unwrap();
            assert_eq!(&rec[..64], &key[..64], "tokens differ for {fen}");
            assert_eq!(rec[150], key[64], "castle differs for {fen}");
            assert_eq!(rec[151], key[65], "ep differs for {fen}");
        }
    }

    #[test]
    fn canonical_twins_share_key() {
        // Color-swap + rank-flip twins: different absolute positions, identical
        // canonical model input. Canonical exclusion must catch both.
        let a = parse_board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let b = parse_board("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(canonical_key(&a), canonical_key(&b));
        assert_ne!(pos_key(&a), pos_key(&b)); // absolute keys differ: pos_key exclusion misses the twin
    }

    #[test]
    fn mirror_exclusion_matches_augmentation_rules() {
        let mut k = [0u8; 66];
        k[8] = 1;
        k[60] = 12;
        let m = mirror_key(k).unwrap();
        assert_eq!((m[15], m[59]), (1, 12));
        assert_eq!(mirror_key(m), Some(k));
        for field in [64, 65] {
            let mut rights = k;
            rights[field] = 1;
            assert!(mirror_key(rights).is_none());
        }
    }

    #[test]
    fn writer_excludes_mirrors_from_external_and_internal_holdouts() {
        let dir = std::env::temp_dir().join(format!("linn-writer-mirror-{}", std::process::id()));
        let fen = "8/8/2p5/p1k5/Pp2K3/1P6/2P5/8 w - - 0 63";
        let board = parse_board(fen).unwrap();
        let key = canonical_key(&board);
        let mut a = [0u8; REC_V2];
        a[..64].copy_from_slice(&key[..64]);
        let mut b = a;
        b[..64].copy_from_slice(&mirror_key(key).unwrap()[..64]);
        for legacy in [false, true] {
            let exclude = if legacy { HashSet::from([pos_key(&board)]) } else { HashSet::new() };
            let mut w = RecordWriterV2::with_val_stride(dir.to_str().unwrap(), 0, 10, 0, exclude, 0);
            w.set_exclude_boards(if legacy { HashSet::new() } else { HashSet::from([key]) });
            w.write("mirror", &b);
            assert_eq!((w.skipped, w.train_written), (1, 0));
        }
        for val_first in [true, false] {
            let mut w = RecordWriterV2::with_val_stride(dir.to_str().unwrap(), 1, 10, 0, HashSet::new(), 2);
            let (val, train) = if fnv1a("a") % 2 == 0 { ("a", "b") } else { ("b", "a") };
            if val_first {
                w.write(val, &a);
                w.write(train, &b);
                assert_eq!((w.val_written, w.train_written), (1, 0));
            } else {
                w.write(train, &b);
                w.write(val, &a);
                assert_eq!((w.val_written, w.train_written), (0, 1));
            }
            assert_eq!(w.skipped, 1);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn writer_dedups_train_rows() {
        let dir = std::env::temp_dir().join(format!("linn-writer-dedup-test-{}", std::process::id()));
        let dir_s = dir.to_string_lossy().to_string();
        let mut w = RecordWriterV2::with_val_stride(&dir_s, 0, 1000, 0, HashSet::new(), 0);
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let pvs = vec![pv(Some(20), None, "e7e5", "g1f3")];
        let (key, rec) = build_record_v2(fen, 20, &pvs, &PrepOpts::default()).unwrap();
        w.write(&key, &rec);
        w.write(&key, &rec);
        assert_eq!(w.train_written, 1);
        assert_eq!(w.skipped, 1);
        w.finish();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
