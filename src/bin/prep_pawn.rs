//! Track B prep: lichess_db_eval.jsonl(.zst) -> packed 121-byte records.
//!
//! Canonical training format (docs/09 §7.3). One record per position,
//! little-endian, STM-canonical (black-to-move mirrored sq^56, colors swapped):
//!   boards    u8[64]   0 empty, 1..6 own PNBRQK, 7..12 opp PNBRQK   (0..64)
//!   aux       u8[2]    [castle ownK|ownQ<<1|oppK<<2|oppQ<<3, ep_file+1] (64..66)
//!   pol_idx   u16[5]   from*64+to over the top-5 PVs, 65535 pad    (66..76)
//!   pol_p     f16[5]   exp((wp-wp_best)/0.02) normalized           (76..86)
//!   value     f16      wp of PV[0] for side to move                (86..88)
//!   aux_masks u64[4]   gives_check_sq, is_pinned_sq,
//!                      king_zone_escape_sq, unsafe_check_sq        (88..120)
//!   aux_flags u8       side_in_check | opp_has_check_reply<<1
//!                      | best_move_is_check<<2                     (120)
//!
//! Mask semantics (computed on the original board, then mirrored if black
//! to move; gives/unsafe are ORIGIN squares of side-to-move pieces):
//! - gives_check_sq: from-squares with a legal move after which the opponent
//!   king is in check (includes discovered checks).
//! - unsafe_check_sq: subset of gives_check whose checking move leaves the
//!   moved piece attacked by the opponent in the resulting position.
//! - is_pinned_sq: pieces pinned to either king (absolute pin: removing the
//!   piece would expose its king to a matching enemy slider on the ray).
//! - king_zone_escape_sq: squares adjacent to either king that the opposing
//!   side does not attack and that are not occupied by the king's own color.
//! - opp_has_check_reply: after the best PV move, opponent has a checking
//!   legal move.
//!
//! Filtering/decontamination (docs/09 §7.2): deepest eval chosen by
//! (depth, len(pvs)); evals shallower than --min-depth dropped; single-PV
//! rows kept; exclusion by pos_key (placement+stm+castling — ep ignored,
//! over-excludes safely) over all puzzle solution lines + EPD suites; the
//! first --val-pos surviving rows form val.bin and are excluded from train.
//!
//! Usage:
//!   prep_pawn INPUT.jsonl.zst OUT_DIR [--puzzles puzzles.csv]
//!             [--exclude-epd wac.epd,blindspots.epd,mini.epd]
//!             [--max-pos 60000000] [--val-pos 200000] [--shard-pos 2000000]
//!             [--min-depth 16] [--max-lines 0]
//!   INPUT "-" reads stdin (e.g. `curl -s ... | zstd -dc | prep_pawn - OUT`).

use cozy_chess::{Board, CastleRights, Color, Move, Piece, Square};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashSet;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::Instant;

const REC: usize = 121;
const K: usize = 5;
const TAU: f64 = 0.02;
const CASTLE_KING_TAKES_ROOK: [(&str, &str); 4] = [
    ("e1h1", "e1g1"),
    ("e1a1", "e1c1"),
    ("e8h8", "e8g8"),
    ("e8a8", "e8c8"),
];

// ---------- small helpers ----------

fn sq_idx(sq: Square) -> usize {
    sq as u8 as usize
}

fn parse_board(fen: &str) -> Option<Board> {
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
fn pos_key(b: &Board) -> String {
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

fn normalize_castle(uci: &str, b: &Board) -> String {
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

fn uci_idx(uci: &str, flip: bool) -> u16 {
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

fn f32_to_f16_bits(x: f32) -> u16 {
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

fn mirror_u64(bb: u64) -> u64 {
    // sq ^ 56 swaps ranks, preserves files: reverse the 8 rank bytes.
    bb.swap_bytes()
}

fn cp_to_wp(cp: f64) -> f64 {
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

// ---------- one eval line -> record ----------

struct Opts {
    min_depth: i64,
}

fn parse_line(line: &str, opts: &Opts) -> Option<(String, [u8; REC])> {
    let d: Value = serde_json::from_str(line).ok()?;
    let fen = d.get("fen")?.as_str()?;
    let evals = d.get("evals")?.as_array()?;
    if evals.is_empty() {
        return None;
    }
    let ev = evals
        .iter()
        .max_by_key(|e| {
            (
                e.get("depth").and_then(Value::as_i64).unwrap_or(0),
                e.get("pvs").and_then(Value::as_array).map_or(0, |p| p.len()),
            )
        })?;
    let depth = ev.get("depth").and_then(Value::as_i64).unwrap_or(0);
    if depth < opts.min_depth {
        return None;
    }
    let board = parse_board(fen)?;
    let flip = board.side_to_move() == Color::Black;
    let stm = if flip { 1usize } else { 0usize };

    // MultiPV targets (upstream slice-then-skip, K=5).
    let pvs = ev.get("pvs")?.as_array()?;
    let mut moves: Vec<String> = Vec::new();
    let mut wps: Vec<f64> = Vec::new();
    for pv in pvs.iter().take(K) {
        let line_s = pv.get("line").and_then(Value::as_str).unwrap_or("");
        let Some(first) = line_s.split_whitespace().next() else {
            continue;
        };
        let wp_white = if let Some(m) = pv.get("mate").and_then(Value::as_i64) {
            if m > 0 { 1.0 } else { 0.0 }
        } else {
            cp_to_wp(pv.get("cp")?.as_f64()?)
        };
        let mv = normalize_castle(first, &board);
        wps.push(if flip { 1.0 - wp_white } else { wp_white });
        moves.push(mv);
    }
    if moves.is_empty() {
        return None;
    }
    let best_wp = wps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = wps.iter().map(|w| ((w - best_wp) / TAU).exp()).collect();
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
        let (idx, p) = if i < moves.len() {
            (uci_idx(&moves[i], flip), (weights[i] / wsum) as f32)
        } else {
            (u16::MAX, 0.0f32)
        };
        rec[66 + 2 * i..68 + 2 * i].copy_from_slice(&idx.to_le_bytes());
        rec[76 + 2 * i..78 + 2 * i].copy_from_slice(&f32_to_f16_bits(p).to_le_bytes());
    }
    rec[86..88].copy_from_slice(&f32_to_f16_bits(wps[0] as f32).to_le_bytes());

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

    let best_mv = Move::from_str(&moves[0]).ok();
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

// ---------- exclusion sets ----------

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

fn exclusion_from_puzzles(path: &str) -> HashSet<String> {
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

fn exclusion_from_epd(path: &str) -> HashSet<String> {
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

// ---------- main ----------

fn arg_flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name)
        .map(|i| args[i + 1].clone())
        .or_else(|| {
            args.iter()
                .find(|a| a.starts_with(&format!("{name}=")))
                .map(|a| a[name.len() + 1..].to_string())
        })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut positional: Vec<String> = Vec::new();
    let mut expect_value = false;
    for a in &args[1..] {
        if expect_value {
            expect_value = false;
            continue;
        }
        if a.starts_with("--") {
            expect_value = !a.contains('=');
            continue;
        }
        positional.push(a.clone());
    }
    let positional: Vec<&String> = positional.iter().collect();
    let input = positional.first().map(|s| s.to_string()).unwrap_or_else(|| "-".into());
    let out_dir = positional.get(1).map(|s| s.to_string())
        .unwrap_or_else(|| "data/evals".into());
    let get = |name: &str, default: &str| -> String {
        arg_flag(&args, name).unwrap_or_else(|| default.to_string())
    };
    let max_pos: u64 = get("--max-pos", "0").parse().unwrap_or(0);
    let val_pos: u64 = get("--val-pos", "200000").parse().unwrap_or(200000);
    let shard_pos: u64 = get("--shard-pos", "2000000").parse().unwrap_or(2000000);
    let min_depth: i64 = get("--min-depth", "16").parse().unwrap_or(16);
    let max_lines: u64 = get("--max-lines", "0").parse().unwrap_or(0);
    let opts = Opts { min_depth };

    let mut exclude = HashSet::new();
    if let Some(p) = arg_flag(&args, "--puzzles") {
        exclude.extend(exclusion_from_puzzles(&p));
    }
    if let Some(list) = arg_flag(&args, "--exclude-epd") {
        for p in list.split(',') {
            if !p.is_empty() {
                exclude.extend(exclusion_from_epd(p.trim()));
            }
        }
    }
    println!("prep_pawn: exclusion keys = {} (pos_key placement+stm+castle)", exclude.len());

    std::fs::create_dir_all(&out_dir).unwrap();
    let reader: Box<dyn Read + Send> = if input == "-" {
        Box::new(std::io::stdin())
    } else if input.ends_with(".zst") {
        Box::new(zstd::Decoder::new(std::fs::File::open(&input).unwrap()).unwrap())
    } else {
        Box::new(std::fs::File::open(&input).unwrap())
    };

    let t0 = Instant::now();
    let mut lines_read = 0u64;
    let mut val_written = 0u64;
    let mut train_written = 0u64;
    let mut skipped = 0u64;
    let mut val_keys: HashSet<String> = HashSet::new();
    let mut val_writer: Option<BufWriter<std::fs::File>> = None;
    let mut train_writer: Option<BufWriter<std::fs::File>> = None;
    let mut shard_idx = 0u64;
    let mut in_shard = 0u64;
    let mut done = false;

    let mut input_lines = BufReader::new(reader).lines();
    while !done {
        let mut chunk: Vec<String> = Vec::with_capacity(20_000);
        for _ in 0..20_000 {
            match input_lines.next() {
                Some(Ok(l)) => {
                    chunk.push(l);
                    if max_lines > 0 && (lines_read + chunk.len() as u64) >= max_lines {
                        break;
                    }
                }
                _ => break,
            }
        }
        if chunk.is_empty() {
            break;
        }
        lines_read += chunk.len() as u64;
        let results: Vec<Option<(String, [u8; REC])>> =
            chunk.par_iter().map(|l| parse_line(l, &opts)).collect();
        for r in results {
            let Some((key, rec)) = r else {
                skipped += 1;
                continue;
            };
            if val_written < val_pos {
                if exclude.contains(&key) {
                    skipped += 1;
                    continue;
                }
                if val_writer.is_none() {
                    val_writer = Some(BufWriter::with_capacity(1 << 20,
                        std::fs::File::create(format!("{out_dir}/val.bin")).unwrap()));
                }
                val_writer.as_mut().unwrap().write_all(&rec).unwrap();
                val_keys.insert(key);
                val_written += 1;
                continue;
            }
            if exclude.contains(&key) || val_keys.contains(&key) {
                skipped += 1;
                continue;
            }
            if train_writer.is_none() || in_shard >= shard_pos {
                train_writer = Some(BufWriter::with_capacity(1 << 20,
                    std::fs::File::create(format!("{out_dir}/train_{shard_idx:05}.bin")).unwrap()));
                shard_idx += 1;
                in_shard = 0;
            }
            train_writer.as_mut().unwrap().write_all(&rec).unwrap();
            train_written += 1;
            in_shard += 1;
            if max_pos > 0 && train_written >= max_pos {
                done = true;
                break;
            }
        }
        let el = t0.elapsed().as_secs_f64();
        println!(
            "prep_pawn: lines={lines_read} val={val_written} train={train_written} \
             skipped={skipped} elapsed={el:.0}s rate={:.0} lines/s",
            lines_read as f64 / el.max(1e-9)
        );
        if max_lines > 0 && lines_read >= max_lines {
            break;
        }
    }
    drop(val_writer);
    drop(train_writer);
    println!(
        "prep_pawn DONE val={val_written} train={train_written} skipped={skipped} \
         lines={lines_read} shards={shard_idx} in {:.0}s",
        t0.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masks_of(fen: &str) -> ([u8; REC], Board) {
        let line = serde_json::json!({
            "fen": fen,
            "evals": [{"depth": 20, "pvs": [{"cp": 10, "line": "e2e4 e7e5"}]}]
        })
        .to_string();
        let (_, rec) = parse_line(&line, &Opts { min_depth: 0 }).unwrap();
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
        assert_eq!(mask(&rec, 0), 0); // gives_check
        assert_eq!(mask(&rec, 1), 0); // pinned
        assert_eq!(mask(&rec, 2), 0); // escape: all neighbors own/attacked
        assert_eq!(rec[120] & 1, 0); // side_in_check
        assert_eq!(rec[64], 15); // all castling rights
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
        // Black rook e7 pinned to black king e8 by white rook e1.
        let (rec, _) = masks_of("4k3/4r3/8/8/8/8/8/4R2K w - - 0 1");
        assert_ne!(mask(&rec, 1) & bit("e7"), 0);
    }

    #[test]
    fn fool_mate_side_in_check() {
        let (rec, _) = masks_of("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
        assert_eq!(rec[120] & 1, 1);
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
