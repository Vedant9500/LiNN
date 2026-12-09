//! Shared core for Track B prep bins (`prep_pawn`, `prep_pawn_parquet`):
//! 121-byte record format, STM-canonical board encoding, aux check/pin
//! bitboards, decontamination sets, and the val/train shard writer.
//! Record layout + mask semantics: see docs/10_TRACK_B.md and the
//! `build_record` docstring. Format (docs/09 §7.3), little-endian:
//!   boards u8[64] (0..64), aux u8[2] (64..66), pol_idx u16[5] (66..76),
//!   pol_p f16[5] (76..86), value f16 (86..88), aux_masks u64[4] (88..120),
//!   aux_flags u8 (120).

use cozy_chess::{Board, CastleRights, Color, Move, Piece, Square};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::str::FromStr;
use std::sync::OnceLock;

pub const REC: usize = 121;
pub const K: usize = 5;
pub const TAU: f64 = 0.02;
const CASTLE_KING_TAKES_ROOK: [(&str, &str); 4] = [
    ("e1h1", "e1g1"),
    ("e1a1", "e1c1"),
    ("e8h8", "e8g8"),
    ("e8a8", "e8c8"),
];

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

/// placement + stm + castling from a parsed board (ep/clocks ignored).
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

pub fn uci_idx(uci: &str, flip: bool) -> u16 {
    let f = &uci[..2];
    let t = &uci[2..4];
    let vals = |s: &str| -> usize {
        let b = s.as_bytes();
        (b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize
    };
    let (mut fi, mut ti) = (vals(f), vals(t));
    if flip {
        fi ^= 56;
        ti ^= 56;
    }
    (fi * 64 + ti) as u16
}

pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7fff_ff;
    if exp >= 16 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        if exp < -24 {
            return sign;
        }
        let m = mant | 0x8000_00;
        // f16 subnormal step is 2^-24: half = m24 << (exp+1) (exp <= -15).
        let shift = (-exp - 1) as u32;
        let mut half = m >> shift;
        let dropped = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if dropped > halfway || (dropped == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    let mut e = (exp + 15) as u16;
    let mut m = (mant >> 13) as u16;
    let dropped = mant & 0x1fff;
    if dropped > 0x1000 || (dropped == 0x1000 && m & 1 == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
        }
    }
    sign | (e << 10) | m
}

pub fn mirror_u64(bb: u64) -> u64 {
    // sq ^ 56 swaps ranks, preserves files: reverse the 8 rank bytes.
    bb.swap_bytes()
}

pub fn cp_to_wp(cp: f64) -> f64 {
    1.0 / (1.0 + (-0.00368208 * cp).exp())
}

// ---------- attack tables / bitboard geometry (on raw u64 boards) ----------

fn leaper_tables() -> &'static ([u64; 64], [u64; 64]) {
    static TABLES: OnceLock<([u64; 64], [u64; 64])> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        for sq in 0..64usize {
            let (f, r) = (sq % 8, sq / 8);
            for (df, dr) in [(1i32, 2i32), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)] {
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

/// pieces[color][piece] with color White=0/Black=1, piece Pawn=0..King=5.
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
        for p in [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King] {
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
    // Pawns (color 0 = White attacks upward/+rank).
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
    bb = own[5];
    while bb != 0 {
        att |= king_t[bb.trailing_zeros() as usize];
        bb &= bb - 1;
    }
    // Sliders: ray-walk each bishop/rook/queen.
    let ray = |sq: usize, df: i32, dr: i32, occ: u64, att: &mut u64| {
        let (mut f, mut r) = (sq % 8, sq / 8);
        loop {
            f = (f as i32 + df) as usize;
            r = (r as i32 + dr) as usize;
            if f > 7 || r > 7 {
                break;
            }
            let s = r * 8 + f;
            *att |= 1u64 << s;
            if occ >> s & 1 == 1 {
                break;
            }
        }
    };
    for (piece_set, dirs) in [
        (own[2] | own[4], [(1, 1), (1, -1), (-1, 1), (-1, -1)]),
        (own[3] | own[4], [(1, 0), (-1, 0), (0, 1), (0, -1)]),
    ] {
        let mut bb = piece_set;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            for &(df, dr) in &dirs {
                ray(sq, df, dr, occupied, &mut att);
            }
            bb &= bb - 1;
        }
    }
    att
}

/// Absolute pins against either king.
fn pinned_both(pieces: &[[u64; 6]; 2]) -> u64 {
    let occupied: u64 = pieces.iter().flatten().sum();
    let mut pinned = 0u64;
    for color in 0..2usize {
        let king_sq = pieces[color][5].trailing_zeros() as usize;
        let (kf, kr) = (king_sq % 8, king_sq / 8);
        let own_color: u64 = pieces[color].iter().sum();
        for &(df, dr, diag) in &[
            (1, 1, true), (1, -1, true), (-1, 1, true), (-1, -1, true),
            (1, 0, false), (-1, 0, false), (0, 1, false), (0, -1, false),
        ] {
            let enemy_slider: u64 = if diag {
                pieces[1 - color][2] | pieces[1 - color][4]
            } else {
                pieces[1 - color][3] | pieces[1 - color][4]
            };
            let (mut f, mut r) = (kf, kr);
            let mut first_own: Option<usize> = None;
            loop {
                f = (f as i32 + df) as usize;
                r = (r as i32 + dr) as usize;
                if f > 7 || r > 7 {
                    break;
                }
                let s = r * 8 + f;
                if occupied >> s & 1 == 0 {
                    continue;
                }
                if first_own.is_none() && own_color >> s & 1 == 1 {
                    first_own = Some(s);
                    continue;
                }
                if first_own.is_some() && enemy_slider >> s & 1 == 1 {
                    pinned |= 1u64 << first_own.unwrap();
                }
                break;
            }
        }
    }
    pinned
}

fn king_zone_escape(pieces: &[[u64; 6]; 2]) -> u64 {
    let (_, king_t) = leaper_tables();
    let mut out = 0u64;
    for color in 0..2usize {
        let king_sq = pieces[color][5].trailing_zeros() as usize;
        let own: u64 = pieces[color].iter().sum();
        out |= king_t[king_sq] & !attack_map(pieces, 1 - color) & !own;
    }
    out
}

fn legal_moves(b: &Board) -> Vec<Move> {
    let mut v = Vec::with_capacity(40);
    b.generate_moves(|pm| {
        v.extend(pm);
        false
    });
    v
}


// ---------- one position -> record ----------

/// One PV candidate: eval (cp xor mate, white-relative) + first move UCI.
#[derive(Clone, Debug)]
pub struct PvIn {
    pub cp: Option<i64>,
    pub mate: Option<i64>,
    pub first: String,
    pub knodes: i64,
}

/// Data-quality filters for the trackb2+ prep runs (all default-off so the
/// jsonl path and parity fixtures keep their original behavior).
#[derive(Clone, Debug)]
pub struct PrepOpts {
    pub min_depth: i64,
    pub min_pvs: usize,
    pub min_knodes: i64,
    /// Probability of dropping decided non-mate positions (wp_best outside
    /// [0.02, 0.98]), deterministic by FEN hash. 0 = keep all.
    pub decided_drop: f32,
    /// Probability of dropping full-material opening positions (piece
    /// count >= 31), deterministic by FEN hash. 0 = keep all.
    pub opening_drop: f32,
}

impl Default for PrepOpts {
    fn default() -> Self {
        Self { min_depth: 0, min_pvs: 0, min_knodes: 0, decided_drop: 0.0, opening_drop: 0.0 }
    }
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
}

/// Build one 121-byte record from a FEN + its PV list (best first).
/// Returns (pos_key, record). Depth filter applied here (`depth < min_depth`
/// -> None). Mask semantics are on the original board, mirrored to
/// STM-canonical coordinates when black is to move.
pub fn build_record(fen: &str, depth: i64, pvs: &[PvIn], opts: &PrepOpts) -> Option<(String, [u8; REC])> {
    if depth < opts.min_depth {
        return None;
    }
    if opts.min_knodes > 0 && pvs.first().map_or(0, |p| p.knodes) < opts.min_knodes {
        return None;
    }
    let board = parse_board(fen)?;
    let flip = board.side_to_move() == Color::Black;
    let stm = if flip { 1usize } else { 0usize };

    // MultiPV targets: collect valid PVs, sort descending by STM win probability,
    // and keep the top K so cands[0] is always the true best move.
    struct Cand<'a> {
        mv: String,
        raw_first: &'a str,
        wp: f64,
        mate: bool,
    }
    let mut cands: Vec<Cand<'_>> = Vec::with_capacity(pvs.len().min(8));
    for pv in pvs.iter() {
        if pv.first.is_empty() {
            continue;
        }
        let wp_white = if let Some(m) = pv.mate {
            if m > 0 { 1.0 } else { 0.0 }
        } else {
            match pv.cp {
                Some(cp) => cp_to_wp(cp as f64),
                None => continue,
            }
        };
        let mv = normalize_castle(&pv.first, &board);
        cands.push(Cand {
            mv,
            raw_first: pv.first.as_str(),
            wp: if flip { 1.0 - wp_white } else { wp_white },
            mate: pv.mate.is_some(),
        });
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by(|a, b| b.wp.total_cmp(&a.wp));
    cands.truncate(K);
    if cands.len() < opts.min_pvs {
        return None;
    }
    let best_first = Some(cands[0].raw_first);
    let best_wp = cands[0].wp;
    let weights: Vec<f64> = cands.iter().map(|c| ((c.wp - best_wp) / TAU).exp()).collect();
    let wsum: f64 = weights.iter().sum();
    if !(wsum > 0.0) {
        return None;
    }

    // Board tokens + aux in STM-canonical form.
    let pieces = board_pieces(&board);
    let mut rec = [0u8; REC];
    let piece_token = |color: usize, piece: usize| -> u8 {
        // own = STM color; tokens own 1..6, opp 7..12 in PNBRQK order.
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
    let rights = |c: Color, short: bool| -> bool {
        let r = board.castle_rights(c);
        if short { r.short.is_some() } else { r.long.is_some() }
    };
    let opp = if flip { Color::White } else { Color::Black };
    let castle_bits: u8 = (rights(board.side_to_move(), true) as u8)
        | ((rights(board.side_to_move(), false) as u8) << 1)
        | ((rights(opp, true) as u8) << 2)
        | ((rights(opp, false) as u8) << 3);
    let ep_bits: u8 = board
        .en_passant()
        .map(|f| f as u8 + 1)
        .unwrap_or(0);
    rec[64] = castle_bits;
    rec[65] = ep_bits;
    for i in 0..K {
        let (idx, p) = if i < cands.len() {
            (uci_idx(&cands[i].mv, flip), (weights[i] / wsum) as f32)
        } else {
            (u16::MAX, 0.0f32)
        };
        rec[66 + 2 * i..68 + 2 * i].copy_from_slice(&idx.to_le_bytes());
        rec[76 + 2 * i..78 + 2 * i].copy_from_slice(&f32_to_f16_bits(p).to_le_bytes());
    }
    rec[86..88].copy_from_slice(&f32_to_f16_bits(best_wp as f32).to_le_bytes());

    // Stratification downsampling (deterministic by FEN hash, opt-in):
    // decided non-mate positions carry diffuse targets; full-material
    // openings are massively over-represented in natural frequencies.
    if opts.decided_drop > 0.0 && !cands[0].mate && (best_wp > 0.98 || best_wp < 0.02) {
        if fnv1a(fen) % 1000 < (opts.decided_drop * 1000.0) as u64 {
            return None;
        }
    }
    if opts.opening_drop > 0.0 {
        let piece_count = rec[..64].iter().filter(|&&t| t != 0).count();
        if piece_count >= 31 && (fnv1a(fen) ^ 0x9E3779B97F4A7C15) % 1000 < (opts.opening_drop * 1000.0) as u64 {
            return None;
        }
    }

    // Aux masks/flags (original coordinates, mirrored below if flip).
    let mut gives_check = 0u64;
    let mut unsafe_check = 0u64;
    let mut checking_moves: Vec<Move> = Vec::new();
    let opp_color = 1 - stm;
    for mv in legal_moves(&board) {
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

    // Cozy castling moves are king-takes-rook internally; maps the best PV
    // (either input form) to cozy's encoding for flag checks. pol_idx above
    // keeps the standard square-pair form pawn uses.
    let best_mv = best_first.and_then(|first| {
        let cozy_form = match first {
            "e1g1" | "e1c1" | "e8g8" | "e8c8" => {
                let from_sq = Square::from_str(&first[..2]).ok()?;
                if board.piece_on(from_sq) == Some(Piece::King)
                    && board.color_on(from_sq) == Some(board.side_to_move())
                {
                    CASTLE_KING_TAKES_ROOK
                        .iter()
                        .find(|(_, std)| *std == first)
                        .map(|(kt, _)| *kt)
                        .unwrap_or(first)
                        .to_string()
                } else {
                    first.to_string()
                }
            }
            other => other.to_string(),
        };
        Move::from_str(&cozy_form).ok()
    });
    let best_is_check = best_mv.map_or(false, |bm| {
        checking_moves.iter().any(|m| m.from == bm.from && m.to == bm.to
            && m.promotion == bm.promotion)
    });
    let mut opp_reply = false;
    if let Some(bm) = best_mv {
        if legal_moves(&board).contains(&bm) {
            let mut after = board.clone();
            after.play_unchecked(bm);
            for om in legal_moves(&after) {
                let mut after2 = after.clone();
                after2.play_unchecked(om);
                if after2.checkers().0 != 0 {
                    opp_reply = true;
                    break;
                }
            }
        }
    }
    let flags: u8 = ((board.checkers().0 != 0) as u8)
        | ((opp_reply as u8) << 1)
        | ((best_is_check as u8) << 2);

    let masks = [gives_check, pinned, escape, unsafe_check].map(|m| {
        if flip { mirror_u64(m) } else { m }
    });
    for (i, m) in masks.iter().enumerate() {
        rec[88 + 8 * i..96 + 8 * i].copy_from_slice(&m.to_le_bytes());
    }
    rec[120] = flags;
    Some((pos_key(&board), rec))
}
fn uci_play(b: &mut Board, uci: &str) -> bool {
    let norm = normalize_castle(uci, b);
    match Move::from_str(&norm) {
        Ok(mv) => {
            if b.try_play(mv).is_ok() {
                true
            } else {
                false
            }
        }
        Err(_) => false,
    }
}

pub fn exclusion_from_puzzles(path: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(f) = std::fs::File::open(path) else {
        eprintln!("prep_pawn: cannot open puzzles {path}");
        return set;
    };
    let mut lines = BufReader::new(f).lines();
    let Some(Ok(header)) = lines.next() else { return set };
    let cols: Vec<&str> = header.trim().split(',').collect();
    let fen_i = cols.iter().position(|c| *c == "FEN");
    let mv_i = cols.iter().position(|c| *c == "Moves");
    let (Some(fi), Some(mi)) = (fen_i, mv_i) else {
        eprintln!("prep_pawn: puzzles csv lacks FEN/Moves columns");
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
    let Ok(f) = std::fs::File::open(path) else {
        eprintln!("prep_pawn: cannot open epd {path}");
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
    args.iter().position(|a| a == name)
        .map(|i| args[i + 1].clone())
        .or_else(|| {
            args.iter()
                .find(|a| a.starts_with(&format!("{name}=")))
                .map(|a| a[name.len() + 1..].to_string())
        })
}

// ---------- shard writer (val first, then rolling train shards) ----------

fn fnv1a_key(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub struct RecordWriter {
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

impl RecordWriter {
    /// Create a shard writer. `val_stride == 0` selects an automatic stride
    /// across the expected stream length so `val.bin` is uniformly stratified
    /// rather than biased to the start of the dump (`val_stride == 1` restores
    /// sequential first-N behavior).
    pub fn new(out_dir: &str, val_pos: u64, shard_pos: u64, max_pos: u64,
               exclude: HashSet<String>) -> Self {
        Self::with_val_stride(out_dir, val_pos, shard_pos, max_pos, exclude, 0)
    }

    pub fn with_val_stride(out_dir: &str, val_pos: u64, shard_pos: u64, max_pos: u64,
                           exclude: HashSet<String>, val_stride: u64) -> Self {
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
            shard_pos, max_pos, exclude,
            val_keys: HashSet::new(),
            val_writer: None, train_writer: None,
            shard_idx: 0, in_shard: 0,
            val_written: 0, train_written: 0, skipped: 0,
        }
    }

    /// Write one record. Returns true once --max-pos train rows are written.
    pub fn write(&mut self, key: &str, rec: &[u8; REC]) -> bool {
        if self.exclude.contains(key) || self.val_keys.contains(key) {
            self.skipped += 1;
            return false;
        }
        // Hash-strided val assignment keeps all occurrences of a pos_key
        // consistently routed to val (zero train/val overlap by construction).
        if self.val_written < self.val_pos && (fnv1a_key(key) % self.val_stride == 0) {
            if self.val_writer.is_none() {
                self.val_writer = Some(BufWriter::with_capacity(1 << 20,
                    File::create(format!("{}/val.bin", self.out_dir)).unwrap()));
            }
            self.val_writer.as_mut().unwrap().write_all(rec).unwrap();
            self.val_keys.insert(key.to_string());
            self.val_written += 1;
            return false;
        }
        if self.train_writer.is_none() || self.in_shard >= self.shard_pos {
            self.train_writer = Some(BufWriter::with_capacity(1 << 20,
                File::create(format!("{}/train_{:05}.bin", self.out_dir, self.shard_idx)).unwrap()));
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

    fn masks_of(fen: &str) -> ([u8; REC], Board) {
        let pvs = vec![PvIn { knodes: 0, cp: Some(10), mate: None, first: "e2e4".to_string() }];
        let (_, rec) = build_record(fen, 20, &pvs, &PrepOpts::default()).unwrap();
        (rec, parse_board(fen).unwrap())
    }

    fn mask(rec: &[u8; REC], i: usize) -> u64 {
        u64::from_le_bytes(rec[88 + 8 * i..96 + 8 * i].try_into().unwrap())
    }

    fn bit(sq: &str) -> u64 {
        1u64 << sq_idx(Square::from_str(sq).unwrap())
    }

    #[test]
    fn startpos_quiet() {
        let (rec, _) = masks_of("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert_eq!(mask(&rec, 0), 0);
        assert_eq!(mask(&rec, 1), 0);
        assert_eq!(mask(&rec, 2), 0);
        assert_eq!(rec[120] & 1, 0);
        assert_eq!(rec[64], 15);
    }

    #[test]
    fn mate_in_one_origin_square() {
        // 1.f3 e5 2.g4 -> Qh4# available: origin d8 gives check.
        let (rec, _) = masks_of("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2");
        // Black to move -> canonical mirror: d8 queen origin lands on d1.
        assert!((mask(&rec, 3) | mask(&rec, 0)) & bit("d1") != 0);
        assert_ne!(mask(&rec, 0), 0);
    }

    #[test]
    fn pinned_piece_detected() {
        let (rec, _) = masks_of("4k3/4r3/8/8/8/8/8/4R2K w - - 0 1");
        assert_ne!(mask(&rec, 1) & bit("e7"), 0);
    }

    #[test]
    fn castling_best_move_flags() {
        // Best move is O-O; after it Black has Bxf2+ (c5 bishop, empty diagonal).
        // Both lichess king-takes-rook and standard spellings must flag it.
        let fen = "r1bqk2r/ppp2ppp/2n2n2/2bpp3/8/3P1NP1/PPP1PPBP/RNBQK2R w KQkq - 0 1";
        for first in ["e1h1", "e1g1"] {
            let pvs = vec![PvIn { knodes: 0, cp: Some(10), mate: None, first: first.to_string() }];
            let (_, rec) = build_record(fen, 20, &pvs, &PrepOpts::default()).unwrap();
            assert_ne!(rec[120] & 2, 0, "opp_has_check_reply after O-O via {first}");
            // pol_idx keeps the standard pawn form e1g1 = 4*64+6.
            assert_eq!(u16::from_le_bytes(rec[66..68].try_into().unwrap()), 4 * 64 + 6);
        }
    }

    #[test]
    fn fool_mate_side_in_check() {
        let (rec, _) = masks_of("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
        assert_eq!(rec[120] & 1, 1);
    }

    #[test]
    fn unsorted_pvs_sorted_by_stm_wp() {
        // First PV is a weak quiet move (cp=-100); second PV is a strong check (cp=+400).
        // For Black to move, cp=+400 is bad and cp=-100 is good! Verify both sides.
        let fen_w = "4k3/8/8/8/8/8/8/3Q3K w - - 0 1";
        let pvs = vec![
            PvIn { knodes: 0, cp: Some(-100), mate: None, first: "d1d2".to_string() },
            PvIn { knodes: 0, cp: Some(400), mate: None, first: "d1d8".to_string() },
        ];
        let (_, rec_w) = build_record(fen_w, 20, &pvs, &PrepOpts::default()).unwrap();
        // White picks d1d8 (3*64 + 59) as pol_idx[0], and best_is_check (bit 2) = 1.
        assert_eq!(u16::from_le_bytes(rec_w[66..68].try_into().unwrap()), 3 * 64 + 59);
        assert_ne!(rec_w[120] & 4, 0);

        // With Black to move, wp_black = 1 - wp_white, so cp=-100 is BEST for Black.
        let fen_b = "4k3/8/8/8/8/8/3q4/7K b - - 0 1";
        let pvs_b = vec![
            PvIn { knodes: 0, cp: Some(400), mate: None, first: "d2d3".to_string() },
            PvIn { knodes: 0, cp: Some(-100), mate: None, first: "d2d7".to_string() },
        ];
        let (_, rec_b) = build_record(fen_b, 20, &pvs_b, &PrepOpts::default()).unwrap();
        // Black mirrored: d2 (11^56 = 51) -> d7 (51^56 = 11) => 51*64 + 11.
        assert_eq!(u16::from_le_bytes(rec_b[66..68].try_into().unwrap()), 51 * 64 + 11);
    }

    #[test]
    fn stratified_writer_disjoint_val_train() {
        let dir = std::env::temp_dir().join("linn_test_stratified_writer");
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = RecordWriter::with_val_stride(dir.to_str().unwrap(), 20, 100, 200, HashSet::new(), 0);
        let rec = [0u8; REC];
        for i in 0..250u64 {
            let key = format!("pos_{i}");
            if w.write(&key, &rec) {
                break;
            }
        }
        assert!(w.val_written > 0 && w.val_written <= 20, "val={}", w.val_written);
        assert!(w.train_written > 0);
        w.finish();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f16_roundtrip_values() {
        for v in [0.0f32, 1.0, 0.5, 0.25, 0.1, 0.999999, 1e-5, 0.70710678] {
            let b = f32_to_f16_bits(v);
            let back = half_to_f32(b);
            assert!((back - v).abs() < 2e-3, "{v} -> {back}");
        }
    }

    fn half_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x3ff) as u32;
        if exp == 0 {
            return (mant as f32 / 1024.0) * f32::powi(2.0, -14) * if sign == 1 { -1.0 } else { 1.0 };
        }
        if exp == 31 {
            return if sign == 1 { f32::NEG_INFINITY } else { f32::INFINITY };
        }
        let e = exp - 15;
        let v = (1.0 + mant as f32 / 1024.0) * f32::powi(2.0, e);
        if sign == 1 { -v } else { v }
    }
}
