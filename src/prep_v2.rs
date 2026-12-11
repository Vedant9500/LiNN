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

pub fn move_to_q_idx(mv: &Move, board: &Board, flip: bool) -> u16 {
    let mut fi = sq_idx(mv.from);
    let mut ti = sq_idx(mv.to);
    if board.piece_on(mv.from) == Some(Piece::King)
        && board.piece_on(mv.to) == Some(Piece::Rook)
        && board.color_on(mv.to) == Some(board.side_to_move())
    {
        let dest = if ti % 8 > fi % 8 { 6 } else { 2 };
        ti = (fi / 8) * 8 + dest;
    }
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

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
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
    cands.truncate(MAX_PV_SLOTS);
    let num_pvs = cands.len();
    if num_pvs < opts.min_pvs {
        return None;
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

    // Aux masks (original coords, mirrored below if flip).
    let mut gives_check = 0u64;
    let mut unsafe_check = 0u64;
    let mut checking_moves: Vec<Move> = Vec::new();
    let opp_color = 1 - stm;
    let all_legal = legal_moves(&board);
    for &mv in &all_legal {
        let mut after = board.clone();
        after.play_unchecked(mv);
        if after.checkers().0 != 0 {
            gives_check |= 1u64 << sq_idx(mv.from);
            checking_moves.push(mv);
            let after_pieces = board_pieces(&after);
            if attack_map(&after_pieces, opp_color) >> sq_idx(mv.to) & 1 == 1 {
                unsafe_check |= 1u64 << sq_idx(mv.from);
            }
        }
    }
    let pinned = pinned_both(&pieces);
    let escape = king_zone_escape(&pieces);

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

    let masks = [gives_check, pinned, escape, unsafe_check].map(|m| {
        if flip { mirror_u64(m) } else { m }
    });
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

fn uci_play(b: &mut Board, uci: &str) -> bool {
    let norm = normalize_castle(uci, b);
    match uci_to_cozy_move(&norm, b) {
        Some(mv) => b.try_play(mv).is_ok(),
        None => false,
    }
}

pub fn exclusion_from_puzzles(path: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(f) = File::open(path) else {
        eprintln!("prep_v2: cannot open puzzles {path}");
        return set;
    };
    let mut lines = BufReader::new(f).lines();
    let Some(Ok(header)) = lines.next() else { return set };
    let cols: Vec<&str> = header.trim().split(',').collect();
    let fen_i = cols.iter().position(|c| *c == "FEN");
    let mv_i = cols.iter().position(|c| *c == "Moves");
    let (Some(fi), Some(mi)) = (fen_i, mv_i) else {
        eprintln!("prep_v2: puzzles csv lacks FEN/Moves columns");
        return set;
    };
    for line in lines.flatten() {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() <= fi.max(mi) {
            continue;
        }
        let Some(mut b) = parse_board(parts[fi]) else { continue };
        set.insert(pos_key(&b));
        for mv in parts[mi].split_whitespace() {
            if !uci_play(&mut b, mv) {
                break;
            }
            set.insert(pos_key(&b));
        }
    }
    set
}

pub fn exclusion_from_epd(path: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(f) = File::open(path) else {
        eprintln!("prep_v2: cannot open epd {path}");
        return set;
    };
    for line in BufReader::new(f).lines().flatten() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 4 {
            continue;
        }
        if let Some(b) = parse_board(&t[..4].join(" ")) {
            set.insert(pos_key(&b));
        }
    }
    set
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

pub struct RecordWriterV2 {
    out_dir: String,
    val_pos: u64,
    val_stride: u64,
    shard_pos: u64,
    max_pos: u64,
    exclude: HashSet<String>,
    val_keys: HashSet<String>,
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
        Self {
            out_dir: out_dir.to_string(),
            val_pos,
            val_stride: effective_stride,
            shard_pos,
            max_pos,
            exclude,
            val_keys: HashSet::new(),
            val_writer: None,
            train_writer: None,
            shard_idx: 0,
            in_shard: 0,
            val_written: 0,
            train_written: 0,
            skipped: 0,
        }
    }

    pub fn write(&mut self, key: &str, rec: &[u8; REC_V2]) -> bool {
        if self.exclude.contains(key) || self.val_keys.contains(key) {
            self.skipped += 1;
            return false;
        }
        if self.val_written < self.val_pos && (fnv1a(key) % self.val_stride == 0) {
            if self.val_writer.is_none() {
                self.val_writer = Some(BufWriter::with_capacity(
                    1 << 20,
                    File::create(format!("{}/val.bin", self.out_dir)).unwrap(),
                ));
            }
            self.val_writer.as_mut().unwrap().write_all(rec).unwrap();
            self.val_keys.insert(key.to_string());
            self.val_written += 1;
            return false;
        }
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
}
