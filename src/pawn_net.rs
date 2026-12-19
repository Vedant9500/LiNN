//! Pure-Rust inference for Track B / Pawn chess transformers (`PAWN1` fp32, `PAWN2` int8).
//!
//! Port of `training/model_pawn.py` (`PawnTransformer` with `strip_aux_heads()`),
//! sharing the guarded `cozy_chess` movegen and [`net::move_slots`] castling normalization.
//! Includes an explicit AVX2+FMA 4x4-tiled `matmul_nt` micro-kernel with scalar fallback.
//! Transformer-block Linears (`qkv`/`proj`/`up`/`down`) additionally run on an
//! AVX512-VNNI INT8 kernel (per-output-channel weights, per-token dynamic
//! activations) when the CPU supports it; embeddings, GAB, and the `pq`/`pk`/
//! value heads always stay fp32. Set `LINN_NO_INT8=1` to force the fp32 path.

use cozy_chess::{Board, Color, Move, Piece};
use rayon::prelude::*;
use std::collections::HashMap;

use crate::net::{self, Nano, Tensor};

const SQ: usize = 64;
const REL_GAB_SIZE: usize = 225;
const EPS: f32 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeoChannel {
    LosOrth0,
    LosDiag0,
    LosOrth1,
    LosDiag1,
    LosOrth2,
    LosDiag2,
    Att,
    AttT,
    KingRayOwn,
    KingRayOpp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeoMode {
    None,
    Decoupled,
    Coupled,
    Static,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputMaskMode {
    None,
    Pe2,
    Full,
}

fn parse_geo_pack(tag: &str) -> Result<Vec<GeoChannel>, String> {
    match tag {
        "los4" => Ok(vec![
            GeoChannel::LosOrth0, GeoChannel::LosDiag0,
            GeoChannel::LosOrth1, GeoChannel::LosDiag1,
        ]),
        "los6" => Ok(vec![
            GeoChannel::LosOrth0, GeoChannel::LosDiag0,
            GeoChannel::LosOrth1, GeoChannel::LosDiag1,
            GeoChannel::LosOrth2, GeoChannel::LosDiag2,
        ]),
        "los4_att2" => Ok(vec![
            GeoChannel::LosOrth0, GeoChannel::LosDiag0,
            GeoChannel::LosOrth1, GeoChannel::LosDiag1,
            GeoChannel::Att, GeoChannel::AttT,
        ]),
        "los6_att2" => Ok(vec![
            GeoChannel::LosOrth0, GeoChannel::LosDiag0,
            GeoChannel::LosOrth1, GeoChannel::LosDiag1,
            GeoChannel::LosOrth2, GeoChannel::LosDiag2,
            GeoChannel::Att, GeoChannel::AttT,
        ]),
        "los4_att2_kray2" => Ok(vec![
            GeoChannel::LosOrth0, GeoChannel::LosDiag0,
            GeoChannel::LosOrth1, GeoChannel::LosDiag1,
            GeoChannel::Att, GeoChannel::AttT,
            GeoChannel::KingRayOwn, GeoChannel::KingRayOpp,
        ]),
        _ => Err(format!("PAWN net: unknown geo pack {tag:?}")),
    }
}

/// Compute STM-canonical `[len(channels), 64, 64]` tactical geometry maps from board tokens.
/// Writes directly into `out` slices (caller supplies zero-initialized `out`) to avoid
/// intermediate 4096-float allocations and copies on hot `los4_att2` paths.
fn compute_geo_maps_board(toks: &[usize; SQ], channels: &[GeoChannel], out: &mut [f32]) {
    let plane = SQ * SQ;
    let find = |target: GeoChannel| channels.iter().position(|&c| c == target);
    let idx_o0 = find(GeoChannel::LosOrth0);
    let idx_d0 = find(GeoChannel::LosDiag0);
    let idx_o1 = find(GeoChannel::LosOrth1);
    let idx_d1 = find(GeoChannel::LosDiag1);
    let idx_o2 = find(GeoChannel::LosOrth2);
    let idx_d2 = find(GeoChannel::LosDiag2);
    let idx_att = find(GeoChannel::Att);
    let idx_attt = find(GeoChannel::AttT);
    let idx_kro = find(GeoChannel::KingRayOwn);
    let idx_kre = find(GeoChannel::KingRayOpp);

    let need_n2 = idx_o2.is_some() || idx_d2.is_some();
    let need_att = idx_att.is_some() || idx_attt.is_some();
    let need_kray = idx_kro.is_some() || idx_kre.is_some();
    let need_xray1 = idx_o1.is_some() || idx_d1.is_some() || need_kray;

    let mut tmp_o0 = if idx_o0.is_none() && need_att { vec![0.0f32; plane] } else { Vec::new() };
    let mut tmp_d0 = if idx_d0.is_none() && need_att { vec![0.0f32; plane] } else { Vec::new() };
    let mut tmp_o1 = if idx_o1.is_none() && need_kray { vec![0.0f32; plane] } else { Vec::new() };
    let mut tmp_d1 = if idx_d1.is_none() && need_kray { vec![0.0f32; plane] } else { Vec::new() };
    let mut tmp_att = if idx_att.is_none() && idx_attt.is_some() { vec![0.0f32; plane] } else { Vec::new() };

    let out_ptr = out.as_mut_ptr();
    let ptr_or = |idx: Option<usize>, tmp: &mut Vec<f32>| -> *mut f32 {
        match idx {
            Some(ci) => unsafe { out_ptr.add(ci * plane) },
            None if !tmp.is_empty() => tmp.as_mut_ptr(),
            None => std::ptr::null_mut(),
        }
    };
    let p_o0 = ptr_or(idx_o0, &mut tmp_o0);
    let p_d0 = ptr_or(idx_d0, &mut tmp_d0);
    let p_o1 = ptr_or(idx_o1, &mut tmp_o1);
    let p_d1 = ptr_or(idx_d1, &mut tmp_d1);
    let p_o2 = idx_o2.map_or(std::ptr::null_mut(), |ci| unsafe { out_ptr.add(ci * plane) });
    let p_d2 = idx_d2.map_or(std::ptr::null_mut(), |ci| unsafe { out_ptr.add(ci * plane) });

    const DIRS: [(i32, i32, bool); 8] = [
        (0, 1, false), (0, -1, false), (1, 0, false), (-1, 0, false),
        (1, 1, true), (1, -1, true), (-1, 1, true), (-1, -1, true),
    ];
    for sq in 0..SQ {
        let (r0, c0) = ((sq / 8) as i32, (sq % 8) as i32);
        let base = sq * SQ;
        for &(dr, dc, is_diag) in &DIRS {
            let mut blockers = 0usize;
            for step in 1..8i32 {
                let (rr, cc) = (r0 + dr * step, c0 + dc * step);
                if !(0..8).contains(&rr) || !(0..8).contains(&cc) {
                    break;
                }
                let dst = rr as usize * 8 + cc as usize;
                let pair = base + dst;
                if blockers == 0 {
                    let p = if is_diag { p_d0 } else { p_o0 };
                    if !p.is_null() {
                        unsafe { *p.add(pair) = 1.0 };
                    }
                } else if blockers == 1 {
                    if need_xray1 {
                        let p = if is_diag { p_d1 } else { p_o1 };
                        if !p.is_null() {
                            unsafe { *p.add(pair) = 1.0 };
                        }
                    }
                } else if need_n2 {
                    let p = if is_diag { p_d2 } else { p_o2 };
                    if !p.is_null() {
                        unsafe { *p.add(pair) = 1.0 };
                    }
                }
                if toks[dst] != 0 {
                    blockers += 1;
                    if blockers >= 2 && !need_n2 {
                        break;
                    }
                }
            }
        }
    }

    if need_att {
        let p_att = ptr_or(idx_att, &mut tmp_att);
        let p_attt = idx_attt.map_or(std::ptr::null_mut(), |ci| unsafe { out_ptr.add(ci * plane) });
        const KNIGHT: [(i32, i32); 8] = [
            (1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1),
        ];
        const KING: [(i32, i32); 8] = [
            (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
        ];
        let set_att = |i: usize, j: usize| {
            if !p_att.is_null() {
                unsafe { *p_att.add(i * SQ + j) = 1.0 };
            }
            if !p_attt.is_null() {
                unsafe { *p_attt.add(j * SQ + i) = 1.0 };
            }
        };
        for sq in 0..SQ {
            let tk = toks[sq];
            if tk == 0 {
                continue;
            }
            let (r, c) = ((sq / 8) as i32, (sq % 8) as i32);
            match (tk - 1) % 6 {
                0 => {
                    let dr = if tk == 1 { 1 } else { -1 };
                    for dc in [-1i32, 1] {
                        let (rr, cc) = (r + dr, c + dc);
                        if (0..8).contains(&rr) && (0..8).contains(&cc) {
                            set_att(sq, rr as usize * 8 + cc as usize);
                        }
                    }
                }
                1 => {
                    for &(dr, dc) in &KNIGHT {
                        let (rr, cc) = (r + dr, c + dc);
                        if (0..8).contains(&rr) && (0..8).contains(&cc) {
                            set_att(sq, rr as usize * 8 + cc as usize);
                        }
                    }
                }
                2 | 3 | 4 => {
                    let typ = (tk - 1) % 6;
                    let row = sq * SQ;
                    for j in 0..SQ {
                        let hit = match typ {
                            2 => unsafe { *p_d0.add(row + j) != 0.0 },
                            3 => unsafe { *p_o0.add(row + j) != 0.0 },
                            _ => unsafe { *p_o0.add(row + j) != 0.0 || *p_d0.add(row + j) != 0.0 },
                        };
                        if hit {
                            set_att(sq, j);
                        }
                    }
                }
                _ => {
                    for &(dr, dc) in &KING {
                        let (rr, cc) = (r + dr, c + dc);
                        if (0..8).contains(&rr) && (0..8).contains(&cc) {
                            set_att(sq, rr as usize * 8 + cc as usize);
                        }
                    }
                }
            }
        }
    }

    if need_kray {
        for (idx_kr, target_tok) in [(idx_kro, 6usize), (idx_kre, 12usize)] {
            if let Some(ci) = idx_kr {
                let p_kr = unsafe { out_ptr.add(ci * plane) };
                for i in 0..SQ {
                    let i_k = toks[i] == target_tok;
                    for j in 0..SQ {
                        if i_k || toks[j] == target_tok {
                            let p = i * SQ + j;
                            let v = unsafe { *p_o1.add(p) + *p_d1.add(p) };
                            if v != 0.0 {
                                unsafe { *p_kr.add(p) = v };
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Compute STM-canonical `(own_passed, opp_passed, own_iso, opp_iso)` flags per square,
/// matching `training/geometry.py::{compute_passed_pawns,compute_isolated_pawns}` bit-for-bit.
fn compute_pawn_struct(toks: &[usize; SQ]) -> ([u8; SQ], [u8; SQ], [u8; SQ], [u8; SQ]) {
    let mut own_file = [false; 8];
    let mut opp_file = [false; 8];
    let mut opp_max_r = [-1i32; 8];
    let mut own_min_r = [8i32; 8];
    for sq in 0..SQ {
        let r = (sq / 8) as i32;
        let f = sq % 8;
        match toks[sq] {
            1 => {
                own_file[f] = true;
                if r < own_min_r[f] { own_min_r[f] = r; }
            }
            7 => {
                opp_file[f] = true;
                if r > opp_max_r[f] { opp_max_r[f] = r; }
            }
            _ => {}
        }
    }
    let mut own_p = [0u8; SQ];
    let mut opp_p = [0u8; SQ];
    let mut own_i = [0u8; SQ];
    let mut opp_i = [0u8; SQ];
    for sq in 0..SQ {
        let r = (sq / 8) as i32;
        let f = sq % 8;
        match toks[sq] {
            1 => {
                let mut blocked = false;
                for ff in f.saturating_sub(1)..=(f + 1).min(7) {
                    if opp_max_r[ff] > r {
                        blocked = true;
                        break;
                    }
                }
                if !blocked { own_p[sq] = 1; }
                let adj = (f > 0 && own_file[f - 1]) || (f < 7 && own_file[f + 1]);
                if !adj { own_i[sq] = 1; }
            }
            7 => {
                let mut blocked = false;
                for ff in f.saturating_sub(1)..=(f + 1).min(7) {
                    if own_min_r[ff] < r {
                        blocked = true;
                        break;
                    }
                }
                if !blocked { opp_p[sq] = 1; }
                let adj = (f > 0 && opp_file[f - 1]) || (f < 7 && opp_file[f + 1]);
                if !adj { opp_i[sq] = 1; }
            }
            _ => {}
        }
    }
    (own_p, opp_p, own_i, opp_i)
}

/// Count geometric attackers per target square `(n_own, n_opp)`, clamped to `[0..7]`.
/// Matches `training/geometry.py::compute_attack_counts` bit-for-bit.
fn compute_attack_counts_from_att(toks: &[usize; SQ], att: &[f32]) -> ([u8; SQ], [u8; SQ]) {
    let mut n_own = [0u8; SQ];
    let mut n_opp = [0u8; SQ];
    for i in 0..SQ {
        let t = toks[i];
        if t == 0 {
            continue;
        }
        let row = &att[i * SQ..(i + 1) * SQ];
        let dst = if t <= 6 { &mut n_own } else { &mut n_opp };
        for j in 0..SQ {
            if row[j] > 0.0 && dst[j] < 7 {
                dst[j] += 1;
            }
        }
    }
    (n_own, n_opp)
}

struct AttnSkipTap<'a> {
    w_pol_fwd: f32,
    w_pol_rev: f32,
    w_q_fwd: f32,
    w_q_rev: f32,
    skip_pol: Option<&'a mut [f32]>,
    skip_q: Option<&'a mut [f32]>,
}

/// Center pre-softmax square scores over square keys `0..64` BEFORE transpose (v5 §16.1).
#[inline]
fn accumulate_attn_skip_row(row_scores: &[f32], ti: usize, tap: &mut AttnSkipTap<'_>) {
    if ti >= SQ {
        return;
    }
    let mut sum = 0.0f32;
    for &v in &row_scores[..SQ] {
        sum += v;
    }
    let mean = sum * (1.0 / SQ as f32);
    if let Some(sp) = tap.skip_pol.as_deref_mut() {
        let row_off = ti * SQ;
        for tj in 0..SQ {
            let c = row_scores[tj] - mean;
            sp[row_off + tj] += tap.w_pol_fwd * c;
            sp[tj * SQ + ti] += tap.w_pol_rev * c;
        }
    }
    if let Some(sq_buf) = tap.skip_q.as_deref_mut() {
        let row_off = ti * SQ;
        for tj in 0..SQ {
            let c = row_scores[tj] - mean;
            sq_buf[row_off + tj] += tap.w_q_fwd * c;
            sq_buf[tj * SQ + ti] += tap.w_q_rev * c;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn add_scaled_slice512(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let wv = _mm512_set1_ps(w);
    let mut i = 0usize;
    while i + 16 <= dst.len() {
        let d = _mm512_loadu_ps(dst.as_ptr().add(i));
        let s = _mm512_loadu_ps(src.as_ptr().add(i));
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_fmadd_ps(wv, s, d));
        i += 16;
    }
    for j in i..dst.len() {
        dst[j] += w * src[j];
    }
}

fn add_scaled_slice(dst: &mut [f32], src: &[f32], w: f32, use512: bool) {
    #[cfg(target_arch = "x86_64")]
    if use512 {
        unsafe { add_scaled_slice512(dst, src, w) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

/// Unified model loader: dispatches `LINN1`/`LINN2` to [`Nano`] and `PAWN1`/`PAWN2` to [`PawnNet`].
#[derive(Debug, Clone)]
pub enum Model {
    Nano(Nano),
    Pawn(PawnNet),
}

impl Model {
    pub fn load(path: &str) -> Result<Self, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut magic = [0u8; 5];
        use std::io::Read;
        f.read_exact(&mut magic).map_err(|e| format!("read magic {path}: {e}"))?;
        match &magic {
            b"LINN1" | b"LINN2" => Ok(Model::Nano(Nano::load(path)?)),
            b"PAWN1" | b"PAWN2" => Ok(Model::Pawn(PawnNet::load(path)?)),
            _ => Err(format!("{path}: unknown magic (want LINN1/LINN2/PAWN1/PAWN2)")),
        }
    }

    pub fn is_pawn(&self) -> bool {
        matches!(self, Model::Pawn(_))
    }

    /// Evaluate a board directly, returning `(legal_logits, stm_value_in_m1_p1)`.
    pub fn eval_legal(&self, board: &Board, legal: &[Move], threat_planes: bool) -> (Vec<f32>, f32) {
        match self {
            Model::Nano(nn) => {
                let black_stm = board.side_to_move() == Color::Black;
                let depth = if nn.n_depths > 0 { Some(nn.deepest_head()) } else { None };
                let full = nn.forward_full(&net::encode_planes_threat(board, threat_planes), depth);
                let logits = nn.legal_logits_full(&full, black_stm, board, legal);
                let val = full.out.cp.clamp(-1.0, 1.0);
                (logits, val)
            }
            Model::Pawn(pn) => pn.eval_legal(board, legal),
        }
    }
}

#[derive(Debug, Clone)]
struct GabWeights {
    compress_w: Vec<f32>,
    /// INT8-packed compress matrix; when present `compress_w` is freed
    /// (the fp32 compress weight is the largest remaining fp32 resident
    /// chunk: gab_hidden × gab_pool×64 per layer).
    compress_q: Option<QuantLinear>,
    compress_b: Vec<f32>,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    mix_w: Vec<f32>,
    mix_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    geo_w: Vec<f32>, // decoupled [H*n_geo, gab_hidden] or static [H*n_geo]
    geo_b: Vec<f32>, // decoupled [H*n_geo]
}

#[derive(Debug, Clone)]
struct BlockWeights {
    n1_w: Vec<f32>,
    qkv_w: Vec<f32>,
    qkv_q: QuantLinear,
    qn_w: Vec<f32>,
    kn_w: Vec<f32>,
    proj_w: Vec<f32>,
    proj_q: QuantLinear,
    gab: Option<GabWeights>,
    n2_w: Vec<f32>,
    up_w: Vec<f32>,
    up_q: QuantLinear,
    down_w: Vec<f32>,
    down_q: QuantLinear,
    vr_logit: Option<f32>,
    skip_pol_fwd: Option<Vec<f32>>,
    skip_pol_rev: Option<Vec<f32>>,
    skip_q_fwd: Option<Vec<f32>>,
    skip_q_rev: Option<Vec<f32>>,
}

/// Per-output-channel symmetric INT8 weight for one block Linear, packed for
/// the AVX512-VNNI kernel: groups of 16 output channels, each holding
/// `k_pad/4` 64-byte chunks whose dword lane `j` is the 4 packed bytes of
/// channel `group*16+j` for that k-chunk. `corr` is `128 * sum_k qw` per
/// (padded) channel, fused into the epilogue to cancel the +128 activation
/// offset. `scales`/`corr` are padded to a multiple of 16 channels.
#[derive(Debug, Clone)]
struct QuantLinear {
    packed: Vec<i8>,
    scales: Vec<f32>,
    corr: Vec<i32>,
    n: usize,
    k: usize,
    k_pad: usize,
}

impl QuantLinear {
    fn from_fp32(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(w.len(), n * k, "QuantLinear shape mismatch");
        let n_pad = n.next_multiple_of(16);
        let k_pad = k.next_multiple_of(4);
        let kc = k_pad / 4;
        let mut packed = vec![0i8; (n_pad / 16) * kc * 64];
        let mut scales = vec![0.0f32; n_pad];
        let mut corr = vec![0i32; n_pad];
        for ni in 0..n {
            let row = &w[ni * k..(ni + 1) * k];
            let absmax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let (scale, inv) = if absmax > 0.0 {
                let s = absmax / 127.0;
                (s, 1.0 / s)
            } else {
                (0.0, 0.0)
            };
            scales[ni] = scale;
            let base = (ni / 16) * kc * 64 + (ni % 16) * 4;
            let mut sum = 0i32;
            for (ki, &v) in row.iter().enumerate() {
                let qw = (v * inv).round().clamp(-127.0, 127.0) as i32;
                packed[base + (ki / 4) * 64 + ki % 4] = qw as i8;
                sum += qw;
            }
            corr[ni] = 128 * sum;
        }
        Self { packed, scales, corr, n, k, k_pad }
    }
}

#[derive(Debug, Clone)]
enum ValueHeadWeights {
    Think {
        v1_w: Vec<f32>,
        v1_b: Vec<f32>,
        v2_w: Vec<f32>,
        v2_b: Vec<f32>,
    },
    Flatten {
        value_dim: usize,
        v1_w: Vec<f32>,
        v1_b: Vec<f32>,
        v2_w: Vec<f32>,
        v2_b: Vec<f32>,
        v3_w: Vec<f32>,
        v3_b: Vec<f32>,
    },
}

#[derive(Debug, Clone)]
struct V3Heads {
    pk_under_w: Option<Vec<f32>>, // [3 * policy_dim, dim]
    pk_under_b: Option<Vec<f32>>, // [3 * policy_dim]
    n_hl_bins: usize,
    v_sf_bins_w: Vec<f32>,        // [n_hl_bins, 64]
    v_sf_bins_b: Vec<f32>,        // [n_hl_bins]
    v_wdl_in_w: Option<Vec<f32>>, // [64, dim] (Stage A split_vh)
    v_wdl_in_b: Option<Vec<f32>>, // [64]
    v_wdl_w: Option<Vec<f32>>,    // [3, 64]
    v_wdl_b: Option<Vec<f32>>,    // [3]
    v_err_in_w: Option<Vec<f32>>, // [64, dim] (Stage A split_vh)
    v_err_in_b: Option<Vec<f32>>, // [64]
    err_w: Option<Vec<f32>>,      // [64]
    err_b: f32,
    q_dim: usize,
    aq_w: Vec<f32>,               // [q_dim, dim]
    aq_b: Vec<f32>,               // [q_dim]
    ak_w: Vec<f32>,               // [q_dim, dim]
    ak_b: Vec<f32>,               // [q_dim]
    promo_q: Vec<f32>,            // [4 * q_dim]
    // INT8-packed action heads; fp32 copies freed when present (see pq_q).
    aq_q: Option<QuantLinear>,
    ak_q: Option<QuantLinear>,
    pk_under_q: Option<QuantLinear>,
}

const EPS_ADV_V3: f32 = 0.05;

/// Loaded Track B / Pawn transformer weights (aux heads stripped).
#[derive(Debug, Clone)]
pub struct PawnNet {
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub hid: usize,
    pub n_think: usize,
    pub policy_dim: usize,
    pub gab_pool: usize,
    pub gab_hidden: usize,
    pub gab_templates: usize,
    piece: Vec<f32>,
    square: Option<Vec<f32>>,
    kr_own_r: Option<Vec<f32>>,
    kr_own_f: Option<Vec<f32>>,
    kr_opp_r: Option<Vec<f32>>,
    kr_opp_f: Option<Vec<f32>>,
    ps_own_passed: Option<Vec<f32>>,
    ps_opp_passed: Option<Vec<f32>>,
    ps_own_iso: Option<Vec<f32>>,
    ps_opp_iso: Option<Vec<f32>>,
    ac_own: Option<Vec<f32>>,
    ac_opp: Option<Vec<f32>>,
    input_mask_mode: InputMaskMode,
    mask_gives_check: Option<Vec<f32>>,
    mask_pinned: Option<Vec<f32>>,
    mask_escape: Option<Vec<f32>>,
    mask_unsafe_check: Option<Vec<f32>>,
    castle: Vec<f32>,
    ep: Vec<f32>,
    think: Vec<f32>,
    rel_gab: bool,
    geo_mode: GeoMode,
    geo_channels: Vec<GeoChannel>,
    think_concat: bool,
    loop_block: Option<usize>,
    loop_step: Option<Vec<f32>>,
    templates_w: Option<Vec<f32>>,
    /// Transposed templates (`[gab_templates, SQ*SQ]`) for the AVX512
    /// lanes-over-n GAB kernel; built at load from `templates_w`.
    templates_t: Option<Vec<f32>>,
    /// Row stride of `templates_t` (SQ*SQ + 64 padding: a power-of-two
    /// stride makes all k-rows collide in the same L1 cache sets).
    templates_t_stride: usize,
    /// INT8-packed GAB templates ([SQ*SQ, gab_templates], per-channel
    /// scales) for the VNNI templates matmul. When present, `templates_w`
    /// and `templates_t` are dropped (fp32 copies freed at load); the
    /// GAB branch then quantizes its fp32 activations per row instead.
    templates_q: Option<QuantLinear>,
    templates_b: Option<Vec<f32>>,
    blocks: Vec<BlockWeights>,
    norm_w: Vec<f32>,
    pq_w: Vec<f32>,
    pq_b: Vec<f32>,
    pk_w: Vec<f32>,
    pk_b: Vec<f32>,
    /// INT8-packed policy heads (pq/pk); present only when the VNNI path
    /// will be taken, in which case the fp32 `pq_w`/`pk_w` are freed.
    pq_q: Option<QuantLinear>,
    pk_q: Option<QuantLinear>,
    value_head: ValueHeadWeights,
    v3: Option<V3Heads>,
    /// Whether block Linears may use the INT8 VNNI kernel (CPU + env gate;
    /// the per-call path additionally requires runtime VNNI detection).
    use_int8: bool,
}

/// Intermediate output of one forward pass (sufficient for legal move gathering + value).
#[derive(Debug, Clone)]
pub struct PawnForward {
    pub pq: Vec<f32>,              // [64 * policy_dim]
    pub pk: Vec<f32>,              // [64 * policy_dim]
    pub pk_under: Option<Vec<f32>>, // [8 * 3 * policy_dim] for rank-8 targets 56..63
    pub aq: Option<Vec<f32>>,      // [64 * q_dim]
    pub ak: Option<Vec<f32>>,      // [64 * q_dim]
    pub val_logit: f32,            // raw win-probability logit
    pub wp: f32,                   // win probability in [0, 1]
    pub v_anchor: f32,             // logit(clamp(wp_sf, 1e-4, 1-1e-4)) for Dueling Q
    pub err_hat: f32,              // detached value-error estimate in [0, 1] (0.0 if absent)
    pub flip: bool,                // true when Black is to move
    pub skip_pol: Option<Vec<f32>>, // [SQ * SQ] T2 centered attention-to-policy skip
    pub skip_q: Option<Vec<f32>>,   // [SQ * SQ] T2 centered attention-to-Q skip
}

fn take_tensor(map: &mut HashMap<String, Tensor>, k: &str) -> Result<Tensor, String> {
    map.remove(k).ok_or_else(|| format!("PAWN net: missing tensor {k}"))
}

impl PawnNet {
    /// Load a `PAWN1` (fp32) or `PAWN2` (per-row int8 dequantized at load) file.
    pub fn load(path: &str) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = off.checked_add(n)
                .ok_or_else(|| "PAWN file offset overflow".to_string())?;
            if end > b.len() {
                return Err("truncated PAWN file".to_string());
            }
            let s = &b[*off..end];
            *off = end;
            Ok(s)
        };
        let magic = take(&mut off, 5)?;
        let v2 = match magic {
            b"PAWN2" => true,
            b"PAWN1" => false,
            _ => return Err("bad magic (want PAWN1/PAWN2)".to_string()),
        };
        let n = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
        let mut map = HashMap::with_capacity(n);
        for _ in 0..n {
            let nl = take(&mut off, 1)?[0] as usize;
            let name = String::from_utf8(take(&mut off, nl)?.to_vec())
                .map_err(|_| "bad tensor name".to_string())?;
            let nd = take(&mut off, 1)?[0] as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize);
            }
            let num: usize = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| format!("PAWN tensor {name} dims overflow"))?;
            let num4 = num.checked_mul(4)
                .ok_or_else(|| format!("PAWN tensor {name} size overflow"))?;
            let data = if v2 {
                let tag = take(&mut off, 1)?[0];
                match tag {
                    0 => {
                        let raw = take(&mut off, num4)?;
                        let mut data = Vec::with_capacity(num);
                        for w in raw.chunks_exact(4) {
                            data.push(f32::from_le_bytes(w.try_into().unwrap()));
                        }
                        data
                    }
                    1 => {
                        let raw = take(&mut off, num)?;
                        let n_sc = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
                        if n_sc == 0 || num % n_sc != 0 {
                            return Err(format!("PAWN2 tensor {name}: scale count {n_sc} does not divide {num} elements"));
                        }
                        let sbytes = n_sc.checked_mul(4)
                            .ok_or_else(|| format!("PAWN tensor {name} size overflow"))?;
                        let sraw = take(&mut off, sbytes)?;
                        let mut scales = Vec::with_capacity(n_sc);
                        for w in sraw.chunks_exact(4) {
                            scales.push(f32::from_le_bytes(w.try_into().unwrap()));
                        }
                        let ch_sz = num / n_sc;
                        let mut data = Vec::with_capacity(num);
                        for (i, &q) in raw.iter().enumerate() {
                            data.push((q as i8 as f32) * scales[i / ch_sz]);
                        }
                        data
                    }
                    2 => {
                        // BF16 payload (u16 LE per element), converted to fp32:
                        // compute paths are unchanged, only storage/rounding differ.
                        let nbytes = num.checked_mul(2)
                            .ok_or_else(|| format!("PAWN tensor {name} size overflow"))?;
                        let raw = take(&mut off, nbytes)?;
                        let mut data = Vec::with_capacity(num);
                        for w in raw.chunks_exact(2) {
                            let bits = u16::from_le_bytes(w.try_into().unwrap());
                            data.push(f32::from_bits((bits as u32) << 16));
                        }
                        data
                    }
                    other => return Err(format!("unknown PAWN2 tensor tag {other}")),
                }
            } else {
                let raw = take(&mut off, num4)?;
                let mut data = Vec::with_capacity(num);
                for w in raw.chunks_exact(4) {
                    data.push(f32::from_le_bytes(w.try_into().unwrap()));
                }
                data
            };
            map.insert(name, Tensor { dims, data });
        }
        if off != b.len() {
            return Err("trailing bytes in PAWN file".to_string());
        }

        // ---- shape validation (Bug 8): every tensor the loader/forwarder
        // indexes blindly gets its dims checked against the architecture
        // derived from piece.weight, so malformed files return Err here
        // instead of panicking in load or forward.
        {
            let dims_of = |map: &HashMap<String, Tensor>, key: &str| -> Result<Vec<usize>, String> {
                map.get(key).map(|t| t.dims.clone())
                    .ok_or_else(|| format!("PAWN net: missing tensor {key}"))
            };
            let expect_dims = |map: &HashMap<String, Tensor>, key: &str, want: &[usize]| -> Result<(), String> {
                let got = dims_of(map, key)?;
                if got.as_slice() != want {
                    return Err(format!("PAWN net: tensor {key} dims {got:?}, want {want:?}"));
                }
                Ok(())
            };
            let pd = dims_of(&map, "piece.weight")?;
            if pd.len() != 2 || pd[0] != 13 || pd[1] == 0 {
                return Err(format!("bad piece.weight dims {pd:?}"));
            }
            let vdim = pd[1];
            let has_square = map.contains_key("square");
            if has_square {
                expect_dims(&map, "square", &[SQ, vdim])?;
            }
            let kr_keys = ["kr_own_r.weight", "kr_own_f.weight", "kr_opp_r.weight", "kr_opp_f.weight"];
            let kr_present: Vec<bool> = kr_keys.iter().map(|k| map.contains_key(*k)).collect();
            let has_king_rel = kr_present.iter().any(|&b| b);
            if has_king_rel {
                if !kr_present.iter().all(|&b| b) {
                    return Err("PAWN net: incomplete king-relative embeddings".to_string());
                }
                for k in &kr_keys {
                    expect_dims(&map, k, &[15, vdim])?;
                }
            }
            if !has_square && !has_king_rel {
                return Err("PAWN net: missing both square and king-relative embeddings".to_string());
            }
            let has_gc = map.contains_key("mask_gives_check.weight");
            let has_pin = map.contains_key("mask_pinned.weight");
            let has_esc = map.contains_key("mask_escape.weight");
            let has_uc = map.contains_key("mask_unsafe_check.weight");
            for (present, k) in [
                (has_gc, "mask_gives_check.weight"),
                (has_pin, "mask_pinned.weight"),
                (has_esc, "mask_escape.weight"),
                (has_uc, "mask_unsafe_check.weight"),
            ] {
                if present {
                    expect_dims(&map, k, &[2, vdim])?;
                }
            }
            match (has_gc, has_pin, has_esc, has_uc) {
                (false, false, false, false) | (false, true, true, false) | (true, true, true, true) => {}
                _ => return Err("PAWN net: unsupported input mask combination".to_string()),
            }
            let ps_keys = [
                "ps_own_passed.weight",
                "ps_opp_passed.weight",
                "ps_own_iso.weight",
                "ps_opp_iso.weight",
            ];
            let ps_present: Vec<bool> = ps_keys.iter().map(|k| map.contains_key(*k)).collect();
            if ps_present.iter().any(|&b| b) {
                if !ps_present.iter().all(|&b| b) {
                    return Err("PAWN net: incomplete pawn-structure embeddings".to_string());
                }
                for k in &ps_keys {
                    expect_dims(&map, k, &[2, vdim])?;
                }
            }
            let ac_keys = ["ac_own.weight", "ac_opp.weight"];
            let ac_present: Vec<bool> = ac_keys.iter().map(|k| map.contains_key(*k)).collect();
            if ac_present.iter().any(|&b| b) {
                if !ac_present.iter().all(|&b| b) {
                    return Err("PAWN net: incomplete attack-count embeddings".to_string());
                }
                for k in &ac_keys {
                    expect_dims(&map, k, &[8, vdim])?;
                }
            }
            expect_dims(&map, "castle.weight", &[16, vdim])?;
            expect_dims(&map, "ep.weight", &[9, vdim])?;
            let v_think = match map.get("think") {
                Some(t) => {
                    if t.dims.len() != 2 || t.dims[1] != vdim {
                        return Err(format!("bad think dims {:?}", t.dims));
                    }
                    t.dims[0]
                }
                None => 0,
            };
            let mut vlayers = 0usize;
            while map.contains_key(&format!("blocks.{vlayers}.n1.weight")) {
                vlayers += 1;
            }
            if vlayers == 0 {
                return Err("PAWN net has 0 blocks".to_string());
            }
            let qnd = dims_of(&map, "blocks.0.qn.weight")?;
            if qnd.len() != 1 || qnd[0] == 0 || vdim % qnd[0] != 0 {
                return Err(format!("bad blocks.0.qn.weight dims {qnd:?} (dim {vdim})"));
            }
            let v_hd = qnd[0];
            let v_heads = vdim / v_hd;
            expect_dims(&map, "blocks.0.kn.weight", &[v_hd])?;
            let down0 = dims_of(&map, "blocks.0.down.weight")?;
            if down0.len() != 2 || down0[0] != vdim || down0[1] == 0 {
                return Err(format!("bad blocks.0.down.weight dims {down0:?}"));
            }
            let v_hid = down0[1];
            let (v_gt, v_gab_hidden, v_gab_pool, v_tpl_out) = if map.contains_key("templates.weight") {
                let td = dims_of(&map, "templates.weight")?;
                if td.len() != 2 || (td[0] != SQ * SQ && td[0] != REL_GAB_SIZE) || td[1] == 0 {
                    return Err(format!("bad templates.weight dims {td:?}"));
                }
                expect_dims(&map, "templates.bias", &[td[0]])?;
                let comp = dims_of(&map, "blocks.0.gab.compress.weight")?;
                if comp.len() != 2 || comp[0] == 0 || comp[1] == 0 || comp[1] % SQ != 0 {
                    return Err(format!("bad blocks.0.gab.compress.weight dims {comp:?}"));
                }
                (td[1], comp[0], comp[1] / SQ, td[0])
            } else {
                (0, 0, 0, 0)
            };
            // Detect optional v5 geometry mode & pack tag from block 0 GAB keys.
            let (v_geo_mode, v_geo_tag, v_n_geo) = if v_gt > 0 {
                let mut found: Option<(GeoMode, String, usize)> = None;
                for key in map.keys() {
                    if let Some(rest) = key.strip_prefix("blocks.0.gab.") {
                        if let Some(tag) = rest.strip_prefix("geo_static_") {
                            if found.is_some() {
                                return Err("PAWN net: multiple geo modes in block 0".to_string());
                            }
                            let n_geo = parse_geo_pack(tag)?.len();
                            found = Some((GeoMode::Static, tag.to_string(), n_geo));
                        } else if let Some(tag_rest) = rest.strip_prefix("geo_") {
                            if let Some(tag) = tag_rest.strip_suffix(".weight") {
                                if found.is_some() {
                                    return Err("PAWN net: multiple geo modes in block 0".to_string());
                                }
                                let n_geo = parse_geo_pack(tag)?.len();
                                found = Some((GeoMode::Decoupled, tag.to_string(), n_geo));
                            }
                        } else if let Some(tag_rest) = rest.strip_prefix("mix_geo_") {
                            if let Some(tag) = tag_rest.strip_suffix(".weight") {
                                if found.is_some() {
                                    return Err("PAWN net: multiple geo modes in block 0".to_string());
                                }
                                let n_geo = parse_geo_pack(tag)?.len();
                                found = Some((GeoMode::Coupled, tag.to_string(), n_geo));
                            }
                        }
                    }
                }
                found.unwrap_or((GeoMode::None, String::new(), 0))
            } else {
                if map.keys().any(|k| k.contains(".gab.geo") || k.contains(".gab.mix_geo_")) {
                    return Err("PAWN net: geometry GAB tensors present without templates".to_string());
                }
                (GeoMode::None, String::new(), 0)
            };
            let v_mix_tpl = if v_geo_mode == GeoMode::Coupled { v_gt + v_n_geo } else { v_gt };
            let v_mix_out = v_heads.checked_mul(v_mix_tpl)
                .ok_or_else(|| "PAWN gab mix dims overflow".to_string())?;
            let _ = v_tpl_out;
            for i in 0..vlayers {
                let p = format!("blocks.{i}");
                expect_dims(&map, &format!("{p}.n1.weight"), &[vdim])?;
                expect_dims(&map, &format!("{p}.n2.weight"), &[vdim])?;
                expect_dims(&map, &format!("{p}.qn.weight"), &[v_hd])?;
                expect_dims(&map, &format!("{p}.kn.weight"), &[v_hd])?;
                expect_dims(&map, &format!("{p}.qkv.weight"), &[3 * vdim, vdim])?;
                expect_dims(&map, &format!("{p}.proj.weight"), &[vdim, vdim])?;
                expect_dims(&map, &format!("{p}.up.weight"), &[2 * v_hid, vdim])?;
                expect_dims(&map, &format!("{p}.down.weight"), &[vdim, v_hid])?;
                if let Some(vr) = map.get(&format!("{p}.vr_logit")) {
                    if vr.data.is_empty() {
                        return Err(format!("PAWN net: tensor {p}.vr_logit is empty"));
                    }
                }
                let has_pf = map.contains_key(&format!("{p}.skip_pol_fwd"));
                let has_pr = map.contains_key(&format!("{p}.skip_pol_rev"));
                if has_pf != has_pr {
                    return Err(format!("PAWN net: mismatched skip_pol_fwd/rev in {p}"));
                }
                if has_pf {
                    expect_dims(&map, &format!("{p}.skip_pol_fwd"), &[v_heads])?;
                    expect_dims(&map, &format!("{p}.skip_pol_rev"), &[v_heads])?;
                }
                let has_qf = map.contains_key(&format!("{p}.skip_q_fwd"));
                let has_qr = map.contains_key(&format!("{p}.skip_q_rev"));
                if has_qf != has_qr {
                    return Err(format!("PAWN net: mismatched skip_q_fwd/rev in {p}"));
                }
                if has_qf {
                    if !has_pf {
                        return Err(format!("PAWN net: skip_q without skip_pol in {p}"));
                    }
                    expect_dims(&map, &format!("{p}.skip_q_fwd"), &[v_heads])?;
                    expect_dims(&map, &format!("{p}.skip_q_rev"), &[v_heads])?;
                }
                if v_gt > 0 {
                    expect_dims(&map, &format!("{p}.gab.compress.weight"), &[v_gab_hidden, v_gab_pool * SQ])?;
                    expect_dims(&map, &format!("{p}.gab.compress.bias"), &[v_gab_hidden])?;
                    expect_dims(&map, &format!("{p}.gab.norm1.weight"), &[v_gab_hidden])?;
                    expect_dims(&map, &format!("{p}.gab.norm1.bias"), &[v_gab_hidden])?;
                    match v_geo_mode {
                        GeoMode::None => {
                            expect_dims(&map, &format!("{p}.gab.mix.weight"), &[v_mix_out, v_gab_hidden])?;
                            expect_dims(&map, &format!("{p}.gab.mix.bias"), &[v_mix_out])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.weight"), &[v_gt])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.bias"), &[v_gt])?;
                        }
                        GeoMode::Decoupled => {
                            expect_dims(&map, &format!("{p}.gab.mix.weight"), &[v_mix_out, v_gab_hidden])?;
                            expect_dims(&map, &format!("{p}.gab.mix.bias"), &[v_mix_out])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.weight"), &[v_gt])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.bias"), &[v_gt])?;
                            let go = v_heads.checked_mul(v_n_geo)
                                .ok_or_else(|| "PAWN geo mix dims overflow".to_string())?;
                            expect_dims(&map, &format!("{p}.gab.geo_{v_geo_tag}.weight"), &[go, v_gab_hidden])?;
                            expect_dims(&map, &format!("{p}.gab.geo_{v_geo_tag}.bias"), &[go])?;
                        }
                        GeoMode::Coupled => {
                            expect_dims(&map, &format!("{p}.gab.mix_geo_{v_geo_tag}.weight"), &[v_mix_out, v_gab_hidden])?;
                            expect_dims(&map, &format!("{p}.gab.mix_geo_{v_geo_tag}.bias"), &[v_mix_out])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.weight"), &[v_mix_tpl])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.bias"), &[v_mix_tpl])?;
                        }
                        GeoMode::Static => {
                            expect_dims(&map, &format!("{p}.gab.mix.weight"), &[v_mix_out, v_gab_hidden])?;
                            expect_dims(&map, &format!("{p}.gab.mix.bias"), &[v_mix_out])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.weight"), &[v_gt])?;
                            expect_dims(&map, &format!("{p}.gab.norm2.bias"), &[v_gt])?;
                            expect_dims(&map, &format!("{p}.gab.geo_static_{v_geo_tag}"), &[v_heads, v_n_geo])?;
                        }
                    }
                }
            }
            let mut n_loop_keys = 0usize;
            for key in map.keys() {
                if let Some(rest) = key.strip_prefix("loop_step.") {
                    let li: usize = rest.parse()
                        .map_err(|_| format!("PAWN net: bad loop_step key {key}"))?;
                    if li >= vlayers {
                        return Err(format!("PAWN net: loop_step block {li} >= layers {vlayers}"));
                    }
                    expect_dims(&map, key, &[2, vdim])?;
                    n_loop_keys += 1;
                }
            }
            if n_loop_keys > 1 {
                return Err("PAWN net: multiple loop_step tensors".to_string());
            }
            expect_dims(&map, "norm.weight", &[vdim])?;
            let pqd = dims_of(&map, "pq.weight")?;
            if pqd.len() != 2 || pqd[1] != vdim || pqd[0] == 0 {
                return Err(format!("bad pq.weight dims {pqd:?}"));
            }
            let v_pd = pqd[0];
            expect_dims(&map, "pq.bias", &[v_pd])?;
            expect_dims(&map, "pk.weight", &[v_pd, vdim])?;
            expect_dims(&map, "pk.bias", &[v_pd])?;
            let mut v_val_in = vdim;
            if v_think > 0 {
                let v1d = dims_of(&map, "v1.weight")?;
                if v1d.len() != 2 || v1d[0] != 64 || (v1d[1] != vdim && v1d[1] != v_think * vdim) {
                    return Err(format!("bad v1.weight dims {v1d:?} (want [64, {vdim}] or [64, {}])", v_think * vdim));
                }
                v_val_in = v1d[1];
                expect_dims(&map, "v1.bias", &[64])?;
                expect_dims(&map, "v2.weight", &[1, 64])?;
                expect_dims(&map, "v2.bias", &[1])?;
            } else {
                let v1d = dims_of(&map, "v1.weight")?;
                if v1d.len() != 2 || v1d[1] != vdim || v1d[0] == 0 {
                    return Err(format!("bad v1.weight dims {v1d:?}"));
                }
                let vd = v1d[0];
                expect_dims(&map, "v1.bias", &[vd])?;
                expect_dims(&map, "v2.weight", &[64, SQ * vd])?;
                expect_dims(&map, "v2.bias", &[64])?;
                expect_dims(&map, "v3.weight", &[1, 64])?;
                expect_dims(&map, "v3.bias", &[1])?;
            }
            if map.contains_key("pk_under.weight") {
                let pku_out = 3usize.checked_mul(v_pd)
                    .ok_or_else(|| "PAWN pk_under dims overflow".to_string())?;
                expect_dims(&map, "pk_under.weight", &[pku_out, vdim])?;
                expect_dims(&map, "pk_under.bias", &[pku_out])?;
            }
            if map.contains_key("aq.weight") || map.contains_key("v_sf_bins.weight") {
                if v_think == 0 {
                    return Err("PAWN v3 heads require n_think > 0".to_string());
                }
                let vsfd = dims_of(&map, "v_sf_bins.weight")?;
                if vsfd.len() != 2 || vsfd[0] == 0 || vsfd[1] != 64 {
                    return Err(format!("bad v_sf_bins.weight dims {vsfd:?}"));
                }
                expect_dims(&map, "v_sf_bins.bias", &[vsfd[0]])?;
                if map.contains_key("v_wdl_in.weight") {
                    expect_dims(&map, "v_wdl_in.weight", &[64, v_val_in])?;
                    expect_dims(&map, "v_wdl_in.bias", &[64])?;
                }
                if map.contains_key("v_wdl.weight") {
                    expect_dims(&map, "v_wdl.weight", &[3, 64])?;
                    expect_dims(&map, "v_wdl.bias", &[3])?;
                }
                if map.contains_key("v_err_in.weight") {
                    expect_dims(&map, "v_err_in.weight", &[64, v_val_in])?;
                    expect_dims(&map, "v_err_in.bias", &[64])?;
                }
                if map.contains_key("err_head.weight") {
                    expect_dims(&map, "err_head.weight", &[1, 64])?;
                    expect_dims(&map, "err_head.bias", &[1])?;
                }
                let aqd = dims_of(&map, "aq.weight")?;
                if aqd.len() != 2 || aqd[0] == 0 || aqd[1] != vdim {
                    return Err(format!("bad aq.weight dims {aqd:?}"));
                }
                let v_qd = aqd[0];
                expect_dims(&map, "aq.bias", &[v_qd])?;
                expect_dims(&map, "ak.weight", &[v_qd, vdim])?;
                expect_dims(&map, "ak.bias", &[v_qd])?;
                expect_dims(&map, "promo_q", &[4, v_qd])?;
            }
        }

        let piece = take_tensor(&mut map, "piece.weight")?;
        if piece.dims.len() != 2 || piece.dims[0] != 13 {
            return Err(format!("bad piece.weight dims {:?}", piece.dims));
        }
        let dim = piece.dims[1];
        let square = map.remove("square").map(|t| t.data);
        let kr_own_r = map.remove("kr_own_r.weight").map(|t| t.data);
        let kr_own_f = map.remove("kr_own_f.weight").map(|t| t.data);
        let kr_opp_r = map.remove("kr_opp_r.weight").map(|t| t.data);
        let kr_opp_f = map.remove("kr_opp_f.weight").map(|t| t.data);
        let ps_own_passed = map.remove("ps_own_passed.weight").map(|t| t.data);
        let ps_opp_passed = map.remove("ps_opp_passed.weight").map(|t| t.data);
        let ps_own_iso = map.remove("ps_own_iso.weight").map(|t| t.data);
        let ps_opp_iso = map.remove("ps_opp_iso.weight").map(|t| t.data);
        let ac_own = map.remove("ac_own.weight").map(|t| t.data);
        let ac_opp = map.remove("ac_opp.weight").map(|t| t.data);
        let mask_gives_check = map.remove("mask_gives_check.weight").map(|t| t.data);
        let mask_pinned = map.remove("mask_pinned.weight").map(|t| t.data);
        let mask_escape = map.remove("mask_escape.weight").map(|t| t.data);
        let mask_unsafe_check = map.remove("mask_unsafe_check.weight").map(|t| t.data);
        let input_mask_mode = match (mask_gives_check.is_some(), mask_pinned.is_some()) {
            (true, true) => InputMaskMode::Full,
            (false, true) => InputMaskMode::Pe2,
            _ => InputMaskMode::None,
        };
        let castle = take_tensor(&mut map, "castle.weight")?.data;
        let ep = take_tensor(&mut map, "ep.weight")?.data;
        let (n_think, think) = match map.remove("think") {
            Some(t) => (t.dims[0], t.data),
            None => (0, Vec::new()),
        };

        let mut layers = 0usize;
        while map.contains_key(&format!("blocks.{layers}.n1.weight")) {
            layers += 1;
        }
        if layers == 0 {
            return Err("PAWN net has 0 blocks".to_string());
        }
        let qn0 = &map.get("blocks.0.qn.weight").ok_or("missing blocks.0.qn.weight")?.dims;
        let head_dim = qn0[0];
        let heads = dim / head_dim;
        let hid = map.get("blocks.0.down.weight").ok_or("missing blocks.0.down.weight")?.dims[1];

        let (mut templates_w, mut templates_t, templates_b, gab_templates, gab_hidden, gab_pool, rel_gab, tpl_out) =
            if let Some(tw) = map.remove("templates.weight") {
                let gt = tw.dims[1];
                let nn = tw.dims[0];
                let tstride = nn + 64;
                let mut tt = vec![0.0f32; gt * tstride];
                for ni in 0..nn {
                    for ki in 0..gt {
                        tt[ki * tstride + ni] = tw.data[ni * gt + ki];
                    }
                }
                let tb = take_tensor(&mut map, "templates.bias")?.data;
                let comp0 = &map.get("blocks.0.gab.compress.weight")
                    .ok_or("missing blocks.0.gab.compress.weight")?.dims;
                (Some(tw.data), Some(tt), Some(tb), gt, comp0[0], comp0[1] / SQ, nn == REL_GAB_SIZE, nn)
            } else {
                (None, None, None, 0, 0, 0, false, 0)
            };
        let has_templates = templates_w.is_some();
        let (geo_mode, geo_tag, geo_channels) = if has_templates {
            let mut found: Option<(GeoMode, String, Vec<GeoChannel>)> = None;
            for key in map.keys() {
                if let Some(rest) = key.strip_prefix("blocks.0.gab.") {
                    if let Some(tag) = rest.strip_prefix("geo_static_") {
                        found = Some((GeoMode::Static, tag.to_string(), parse_geo_pack(tag)?));
                        break;
                    } else if let Some(tag_rest) = rest.strip_prefix("geo_") {
                        if let Some(tag) = tag_rest.strip_suffix(".weight") {
                            found = Some((GeoMode::Decoupled, tag.to_string(), parse_geo_pack(tag)?));
                            break;
                        }
                    } else if let Some(tag_rest) = rest.strip_prefix("mix_geo_") {
                        if let Some(tag) = tag_rest.strip_suffix(".weight") {
                            found = Some((GeoMode::Coupled, tag.to_string(), parse_geo_pack(tag)?));
                            break;
                        }
                    }
                }
            }
            found.unwrap_or((GeoMode::None, String::new(), Vec::new()))
        } else {
            (GeoMode::None, String::new(), Vec::new())
        };
        let use_int8 = std::env::var_os("LINN_NO_INT8").is_none();
        // INT8 templates when the VNNI path will be taken: pack once at
        // load and drop both fp32 copies (templates_w + transposed).
        let mut templates_q: Option<QuantLinear> = None;
        if use_int8 && vnni_available() {
            if let Some(tw) = &templates_w {
                templates_q = Some(QuantLinear::from_fp32(tw, tpl_out, gab_templates));
                templates_w = None;
                templates_t = None;
            }
        }

        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("blocks.{i}");
            let gab = if has_templates {
                let compress_t = take_tensor(&mut map, &format!("{p}.gab.compress.weight"))?;
                let (compress_w, compress_q) = if use_int8 && vnni_available() {
                    let q = QuantLinear::from_fp32(&compress_t.data, compress_t.dims[0], compress_t.dims[1]);
                    (Vec::new(), Some(q))
                } else {
                    (compress_t.data, None)
                };
                let (mix_w, mix_b, geo_w, geo_b) = match geo_mode {
                    GeoMode::None => (
                        take_tensor(&mut map, &format!("{p}.gab.mix.weight"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.mix.bias"))?.data,
                        Vec::new(),
                        Vec::new(),
                    ),
                    GeoMode::Decoupled => (
                        take_tensor(&mut map, &format!("{p}.gab.mix.weight"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.mix.bias"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.geo_{geo_tag}.weight"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.geo_{geo_tag}.bias"))?.data,
                    ),
                    GeoMode::Coupled => (
                        take_tensor(&mut map, &format!("{p}.gab.mix_geo_{geo_tag}.weight"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.mix_geo_{geo_tag}.bias"))?.data,
                        Vec::new(),
                        Vec::new(),
                    ),
                    GeoMode::Static => (
                        take_tensor(&mut map, &format!("{p}.gab.mix.weight"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.mix.bias"))?.data,
                        take_tensor(&mut map, &format!("{p}.gab.geo_static_{geo_tag}"))?.data,
                        Vec::new(),
                    ),
                };
                Some(GabWeights {
                    compress_w,
                    compress_q,
                    compress_b: take_tensor(&mut map, &format!("{p}.gab.compress.bias"))?.data,
                    norm1_w: take_tensor(&mut map, &format!("{p}.gab.norm1.weight"))?.data,
                    norm1_b: take_tensor(&mut map, &format!("{p}.gab.norm1.bias"))?.data,
                    mix_w,
                    mix_b,
                    norm2_w: take_tensor(&mut map, &format!("{p}.gab.norm2.weight"))?.data,
                    norm2_b: take_tensor(&mut map, &format!("{p}.gab.norm2.bias"))?.data,
                    geo_w,
                    geo_b,
                })
            } else {
                None
            };
            let vr_logit = map.remove(&format!("{p}.vr_logit")).map(|t| t.data[0]);
            let skip_pol_fwd = map.remove(&format!("{p}.skip_pol_fwd")).map(|t| t.data);
            let skip_pol_rev = map.remove(&format!("{p}.skip_pol_rev")).map(|t| t.data);
            let skip_q_fwd = map.remove(&format!("{p}.skip_q_fwd")).map(|t| t.data);
            let skip_q_rev = map.remove(&format!("{p}.skip_q_rev")).map(|t| t.data);
            let quant_of = |map: &mut HashMap<String, Tensor>,
                            key: &str|
             -> Result<(Vec<f32>, QuantLinear), String> {
                let t = take_tensor(map, key)?;
                let data = t.data;
                let q = QuantLinear::from_fp32(&data, t.dims[0], t.dims[1]);
                Ok((data, q))
            };
            let (qkv_w, qkv_q) = quant_of(&mut map, &format!("{p}.qkv.weight"))?;
            let (proj_w, proj_q) = quant_of(&mut map, &format!("{p}.proj.weight"))?;
            let (up_w, up_q) = quant_of(&mut map, &format!("{p}.up.weight"))?;
            let (down_w, down_q) = quant_of(&mut map, &format!("{p}.down.weight"))?;
            blocks.push(BlockWeights {
                n1_w: take_tensor(&mut map, &format!("{p}.n1.weight"))?.data,
                qkv_w,
                qkv_q,
                qn_w: take_tensor(&mut map, &format!("{p}.qn.weight"))?.data,
                kn_w: take_tensor(&mut map, &format!("{p}.kn.weight"))?.data,
                proj_w,
                proj_q,
                gab,
                n2_w: take_tensor(&mut map, &format!("{p}.n2.weight"))?.data,
                up_w,
                up_q,
                down_w,
                down_q,
                vr_logit,
                skip_pol_fwd,
                skip_pol_rev,
                skip_q_fwd,
                skip_q_rev,
            });
        }
        let mut loop_block: Option<usize> = None;
        let mut loop_step: Option<Vec<f32>> = None;
        for i in 0..layers {
            if let Some(t) = map.remove(&format!("loop_step.{i}")) {
                loop_block = Some(i);
                loop_step = Some(t.data);
                break;
            }
        }

        let norm_w = take_tensor(&mut map, "norm.weight")?.data;
        let pq_w_t = take_tensor(&mut map, "pq.weight")?;
        let policy_dim = pq_w_t.dims[0];
        let pq_b = take_tensor(&mut map, "pq.bias")?.data;
        let pk_w = take_tensor(&mut map, "pk.weight")?.data;
        let pk_b = take_tensor(&mut map, "pk.bias")?.data;

        let value_head = if n_think > 0 {
            ValueHeadWeights::Think {
                v1_w: take_tensor(&mut map, "v1.weight")?.data,
                v1_b: take_tensor(&mut map, "v1.bias")?.data,
                v2_w: take_tensor(&mut map, "v2.weight")?.data,
                v2_b: take_tensor(&mut map, "v2.bias")?.data,
            }
        } else {
            let v1_t = take_tensor(&mut map, "v1.weight")?;
            ValueHeadWeights::Flatten {
                value_dim: v1_t.dims[0],
                v1_w: v1_t.data,
                v1_b: take_tensor(&mut map, "v1.bias")?.data,
                v2_w: take_tensor(&mut map, "v2.weight")?.data,
                v2_b: take_tensor(&mut map, "v2.bias")?.data,
                v3_w: take_tensor(&mut map, "v3.weight")?.data,
                v3_b: take_tensor(&mut map, "v3.bias")?.data,
            }
        };

        let v3 = if map.contains_key("aq.weight") || map.contains_key("v_sf_bins.weight") {
            let (pk_under_w, pk_under_b) = if map.contains_key("pk_under.weight") {
                (
                    Some(take_tensor(&mut map, "pk_under.weight")?.data),
                    Some(take_tensor(&mut map, "pk_under.bias")?.data),
                )
            } else {
                (None, None)
            };
            let v_sf_t = take_tensor(&mut map, "v_sf_bins.weight")?;
            let n_hl_bins = v_sf_t.dims[0];
            let v_sf_bins_b = take_tensor(&mut map, "v_sf_bins.bias")?.data;
            let (v_wdl_in_w, v_wdl_in_b) = if map.contains_key("v_wdl_in.weight") {
                (
                    Some(take_tensor(&mut map, "v_wdl_in.weight")?.data),
                    Some(take_tensor(&mut map, "v_wdl_in.bias")?.data),
                )
            } else {
                (None, None)
            };
            let (v_wdl_w, v_wdl_b) = if map.contains_key("v_wdl.weight") {
                (
                    Some(take_tensor(&mut map, "v_wdl.weight")?.data),
                    Some(take_tensor(&mut map, "v_wdl.bias")?.data),
                )
            } else {
                (None, None)
            };
            let (v_err_in_w, v_err_in_b) = if map.contains_key("v_err_in.weight") {
                (
                    Some(take_tensor(&mut map, "v_err_in.weight")?.data),
                    Some(take_tensor(&mut map, "v_err_in.bias")?.data),
                )
            } else {
                (None, None)
            };
            let (err_w, err_b) = if map.contains_key("err_head.weight") {
                (
                    Some(take_tensor(&mut map, "err_head.weight")?.data),
                    take_tensor(&mut map, "err_head.bias")?.data[0],
                )
            } else {
                (None, 0.0)
            };
            let aq_t = take_tensor(&mut map, "aq.weight")?;
            let q_dim = aq_t.dims[0];
            let aq_b = take_tensor(&mut map, "aq.bias")?.data;
            let ak_w = take_tensor(&mut map, "ak.weight")?.data;
            let ak_b = take_tensor(&mut map, "ak.bias")?.data;
            let promo_q = take_tensor(&mut map, "promo_q")?.data;
            Some(V3Heads {
                pk_under_w,
                pk_under_b,
                n_hl_bins,
                v_sf_bins_w: v_sf_t.data,
                v_sf_bins_b,
                v_wdl_in_w,
                v_wdl_in_b,
                v_wdl_w,
                v_wdl_b,
                v_err_in_w,
                v_err_in_b,
                err_w,
                err_b,
                q_dim,
                aq_w: aq_t.data,
                aq_b,
                ak_w,
                ak_b,
                promo_q,
                aq_q: None,
                ak_q: None,
                pk_under_q: None,
            })
        } else {
            None
        };

        let think_concat = match &value_head {
            ValueHeadWeights::Think { v1_w, .. } => n_think > 0 && v1_w.len() == 64 * n_think * dim,
            ValueHeadWeights::Flatten { .. } => false,
        };
        let templates_t_stride = if templates_t.is_some() { tpl_out + 64 } else { 0 };
        let mut pq_w = pq_w_t.data;
        let mut pk_w = pk_w;
        let mut pq_q: Option<QuantLinear> = None;
        let mut pk_q: Option<QuantLinear> = None;
        let mut v3 = v3;
        if use_int8 && vnni_available() {
            pq_q = Some(QuantLinear::from_fp32(&pq_w, policy_dim, dim));
            pk_q = Some(QuantLinear::from_fp32(&pk_w, policy_dim, dim));
            pq_w = Vec::new();
            pk_w = Vec::new();
            if let Some(v3h) = &mut v3 {
                v3h.aq_q = Some(QuantLinear::from_fp32(&v3h.aq_w, v3h.q_dim, dim));
                v3h.ak_q = Some(QuantLinear::from_fp32(&v3h.ak_w, v3h.q_dim, dim));
                v3h.aq_w = Vec::new();
                v3h.ak_w = Vec::new();
                if let Some(w) = &v3h.pk_under_w {
                    let rows = w.len() / dim;
                    v3h.pk_under_q = Some(QuantLinear::from_fp32(w, rows, dim));
                    v3h.pk_under_w = None;
                }
            }
        }
        Ok(Self {
            dim, layers, heads, head_dim, hid, n_think, policy_dim,
            gab_pool, gab_hidden, gab_templates,
            piece: piece.data, square,
            kr_own_r, kr_own_f, kr_opp_r, kr_opp_f,
            ps_own_passed, ps_opp_passed, ps_own_iso, ps_opp_iso,
            ac_own, ac_opp,
            input_mask_mode, mask_gives_check, mask_pinned, mask_escape, mask_unsafe_check,
            castle, ep, think,
            rel_gab, geo_mode, geo_channels, think_concat, loop_block, loop_step,
            templates_w, templates_t, templates_q, templates_b, templates_t_stride, blocks, norm_w,
            pq_w, pq_b, pk_w, pk_b, pq_q, pk_q, value_head, v3,
            use_int8,
        })
    }

    /// Forward pass returning `pq`, `pk`, and value (STM-canonical).
    pub fn forward_raw(&self, board: &Board) -> PawnForward {
        self.forward_batch(std::slice::from_ref(board)).pop().unwrap()
    }

    /// Batched forward pass using `rayon` only when the active pool has >1 thread.
    pub fn forward_batch(&self, boards: &[Board]) -> Vec<PawnForward> {
        self.forward_batch_impl(boards, rayon::current_num_threads() > 1, None)
    }

    /// Zero-rayon sequential batched forward pass (for 1-thread-per-worker callers).
    pub fn forward_batch_seq(&self, boards: &[Board]) -> Vec<PawnForward> {
        self.forward_batch_impl(boards, false, None)
    }

    /// Parallel-enabled batched forward pass (for multi-thread callers/benchmarks);
    /// batches below 4 boards always run sequentially (dispatch overhead).
    pub fn forward_batch_par(&self, boards: &[Board]) -> Vec<PawnForward> {
        self.forward_batch_impl(boards, true, None)
    }

    /// Sequential forward running only the listed block indices (in order),
    /// then the usual final norm + heads ("logit lens" at an early exit, or
    /// uniform layer skipping). Cost scales ~linearly with `layers.len()`.
    /// Layer 0 must be included for ValueResidual semantics; the probe bin
    /// (`probe_layers`) measures wp/policy agreement vs the full forward.
    pub fn forward_batch_seq_layers(&self, boards: &[Board], layers: &[usize]) -> Vec<PawnForward> {
        self.forward_batch_impl(boards, false, Some(layers))
    }

    fn forward_batch_impl(&self, boards: &[Board], parallel: bool, layers: Option<&[usize]>) -> Vec<PawnForward> {
        let bs = boards.len();
        // Below 4 boards the sequential path wins: rayon dispatch over
        // 4 matmuls x layers costs more than the parallelizable work.
        let parallel = parallel && bs >= 4;
        if bs == 0 {
            return Vec::new();
        }
        let d = self.dim;
        let t_len = SQ + self.n_think;
        let total_t = bs * t_len;
        // Section timers (LINN_SECTIONS=1): accumulate wall ns per forward
        // section, print one line per call. Zero-cost when disabled.
        struct SecProf { on: bool, last: std::time::Instant, acc: [u64; 12] }
        impl SecProf {
            fn beat(&mut self, idx: usize) {
                if self.on {
                    let now = std::time::Instant::now();
                    self.acc[idx] += now.duration_since(self.last).as_nanos() as u64;
                    self.last = now;
                }
            }
        }
        let mut prof = SecProf {
            on: std::env::var_os("LINN_SECTIONS").is_some(),
            last: std::time::Instant::now(),
            acc: [0; 12],
        };
        let mut x = vec![0.0f32; total_t * d];
        let mut flips = Vec::with_capacity(bs);
        let n_geo = self.geo_channels.len();
        let mut geo_maps = if n_geo > 0 { vec![0.0f32; bs * n_geo * SQ * SQ] } else { Vec::new() };
        let has_kr = self.kr_own_r.is_some();
        let has_ps = self.ps_own_passed.is_some();
        let has_ac = self.ac_own.is_some();
        let att_geo_idx = self.geo_channels.iter().position(|&c| c == GeoChannel::Att);
        let mut att_tmp = if has_ac && att_geo_idx.is_none() { vec![0.0f32; SQ * SQ] } else { Vec::new() };

        for (bi, board) in boards.iter().enumerate() {
            let (toks, castle, ep, flip) = encode_board(board);
            flips.push(flip);
            if n_geo > 0 {
                compute_geo_maps_board(&toks, &self.geo_channels, &mut geo_maps[bi * n_geo * SQ * SQ..(bi + 1) * n_geo * SQ * SQ]);
            }
            let (own_p, opp_p, own_i, opp_i) = if has_ps {
                compute_pawn_struct(&toks)
            } else {
                ([0u8; SQ], [0u8; SQ], [0u8; SQ], [0u8; SQ])
            };
            let (n_att_own, n_att_opp) = if has_ac {
                let att_slice = if let Some(ci) = att_geo_idx {
                    let off = (bi * n_geo + ci) * SQ * SQ;
                    &geo_maps[off..off + SQ * SQ]
                } else {
                    compute_geo_maps_board(&toks, &[GeoChannel::Att], &mut att_tmp);
                    &att_tmp[..]
                };
                compute_attack_counts_from_att(&toks, att_slice)
            } else {
                ([0u8; SQ], [0u8; SQ])
            };
            let (own_kr, own_kf, opp_kr, opp_kf) = if has_kr {
                let own_ksq = toks.iter().position(|&t| t == 6).unwrap_or(0);
                let opp_ksq = toks.iter().position(|&t| t == 12).unwrap_or(0);
                (own_ksq / 8, own_ksq % 8, opp_ksq / 8, opp_ksq % 8)
            } else {
                (0, 0, 0, 0)
            };
            let masks: [u64; 4] = match self.input_mask_mode {
                InputMaskMode::None => [0; 4],
                InputMaskMode::Pe2 => {
                    let [pin, esc] = crate::prep_v2::compute_pinned_escape(board, flip);
                    [0, pin, esc, 0]
                }
                InputMaskMode::Full => crate::prep_v2::compute_aux_masks(board, flip),
            };
            let c_emb = &self.castle[castle * d..(castle + 1) * d];
            let e_emb = &self.ep[ep * d..(ep + 1) * d];
            let x_b = &mut x[bi * t_len * d..(bi + 1) * t_len * d];
            for sq in 0..SQ {
                let p_emb = &self.piece[toks[sq] * d..(toks[sq] + 1) * d];
                let row = &mut x_b[sq * d..(sq + 1) * d];
                if let Some(square) = &self.square {
                    let s_emb = &square[sq * d..(sq + 1) * d];
                    for k in 0..d {
                        row[k] = p_emb[k] + s_emb[k] + c_emb[k] + e_emb[k];
                    }
                } else {
                    for k in 0..d {
                        row[k] = p_emb[k] + c_emb[k] + e_emb[k];
                    }
                }
                if has_kr {
                    let (r, f) = (sq / 8, sq % 8);
                    let e_or = &self.kr_own_r.as_ref().unwrap()[(r + 7 - own_kr) * d..];
                    let e_of = &self.kr_own_f.as_ref().unwrap()[(f + 7 - own_kf) * d..];
                    let e_er = &self.kr_opp_r.as_ref().unwrap()[(r + 7 - opp_kr) * d..];
                    let e_ef = &self.kr_opp_f.as_ref().unwrap()[(f + 7 - opp_kf) * d..];
                    for k in 0..d {
                        row[k] += e_or[k] + e_of[k] + e_er[k] + e_ef[k];
                    }
                }
                if has_ps {
                    let e_op = &self.ps_own_passed.as_ref().unwrap()[own_p[sq] as usize * d..];
                    let e_ep = &self.ps_opp_passed.as_ref().unwrap()[opp_p[sq] as usize * d..];
                    let e_oi = &self.ps_own_iso.as_ref().unwrap()[own_i[sq] as usize * d..];
                    let e_ei = &self.ps_opp_iso.as_ref().unwrap()[opp_i[sq] as usize * d..];
                    for k in 0..d {
                        row[k] += e_op[k] + e_ep[k] + e_oi[k] + e_ei[k];
                    }
                }
                if has_ac {
                    let e_ao = &self.ac_own.as_ref().unwrap()[n_att_own[sq] as usize * d..];
                    let e_ae = &self.ac_opp.as_ref().unwrap()[n_att_opp[sq] as usize * d..];
                    for k in 0..d {
                        row[k] += e_ao[k] + e_ae[k];
                    }
                }
                match self.input_mask_mode {
                    InputMaskMode::None => {}
                    InputMaskMode::Pe2 => {
                        let b_pin = ((masks[1] >> sq) & 1) as usize;
                        let b_esc = ((masks[2] >> sq) & 1) as usize;
                        let ep_w = &self.mask_pinned.as_ref().unwrap()[b_pin * d..];
                        let ee_w = &self.mask_escape.as_ref().unwrap()[b_esc * d..];
                        for k in 0..d {
                            row[k] += ep_w[k] + ee_w[k];
                        }
                    }
                    InputMaskMode::Full => {
                        let b_gc = ((masks[0] >> sq) & 1) as usize;
                        let b_pin = ((masks[1] >> sq) & 1) as usize;
                        let b_esc = ((masks[2] >> sq) & 1) as usize;
                        let b_uc = ((masks[3] >> sq) & 1) as usize;
                        let egc = &self.mask_gives_check.as_ref().unwrap()[b_gc * d..];
                        let epn = &self.mask_pinned.as_ref().unwrap()[b_pin * d..];
                        let ees = &self.mask_escape.as_ref().unwrap()[b_esc * d..];
                        let euc = &self.mask_unsafe_check.as_ref().unwrap()[b_uc * d..];
                        for k in 0..d {
                            row[k] += egc[k] + epn[k] + ees[k] + euc[k];
                        }
                    }
                }
            }
            if self.n_think > 0 {
                x_b[SQ * d..].copy_from_slice(&self.think);
            }
        }

        prof.beat(0);
        let h = self.heads;
        let hd = self.head_dim;
        let scale = (hd as f32).powf(-0.5);
        let bh_tot = bs * h;

        let mut y = vec![0.0f32; total_t * d];
        let mut qkv = vec![0.0f32; total_t * 3 * d];
        let mut q = vec![0.0f32; bh_tot * t_len * hd];
        let mut k = vec![0.0f32; bh_tot * t_len * hd];
        let mut v = vec![0.0f32; bh_tot * t_len * hd];
        let mut v0: Vec<f32> = Vec::new();
        let mut attn_cat = vec![0.0f32; total_t * d];
        let mut proj_out = vec![0.0f32; total_t * d];
        let mut gu = vec![0.0f32; total_t * 2 * self.hid];
        let mut swiglu = vec![0.0f32; total_t * self.hid];
        let mut down_out = vec![0.0f32; total_t * d];
        let mut scores = vec![0.0f32; 8 * t_len];
        let mut kpack = vec![0.0f32; t_len.next_multiple_of(16) * hd];
        // BF16 QK word-pair scratch (rebuilt per head inside attn_head).
        let mut qwords = vec![0u32; t_len * (hd / 2).max(1)];
        let mut kwords = vec![0u32; (hd / 2).max(1) * t_len.next_multiple_of(16)];
        let mut vwords = vec![0u32; (t_len / 2).max(1) * hd];
        let mut swords = vec![0u32; 8 * (t_len / 2).max(1)];
        // INT8 activation scratch (offset u8, row stride = k padded to 4).
        let aq_stride = d.max(self.hid).next_multiple_of(4);
        let mut aq = vec![128u8; total_t * aq_stride];
        let mut ascales = vec![0.0f32; total_t];

        // Scratch for GAB
        let mut z_pool = vec![0.0f32; bs * SQ * self.gab_pool.max(1)];
        let mut z1 = vec![0.0f32; bs * self.gab_hidden.max(1)];
        let mut z2 = vec![0.0f32; bs * (h * self.gab_templates).max(1)];
        let mut z2_coupled = if self.geo_mode == GeoMode::Coupled {
            vec![0.0f32; bs * h * (self.gab_templates + n_geo)]
        } else {
            Vec::new()
        };
        let mut z_geo = if n_geo > 0 && self.geo_mode != GeoMode::Static {
            vec![0.0f32; bs * h * n_geo]
        } else {
            Vec::new()
        };
        let has_templates = self.templates_w.is_some() || self.templates_q.is_some();
        let tpl_out = if self.rel_gab { REL_GAB_SIZE } else { SQ * SQ };
        let mut bias_tpl = if has_templates && self.rel_gab {
            vec![0.0f32; bh_tot * REL_GAB_SIZE]
        } else {
            Vec::new()
        };
        let mut bias_64 = if has_templates {
            vec![0.0f32; bh_tot * SQ * SQ]
        } else {
            Vec::new()
        };
        let has_pol_skip = self.blocks.iter().any(|b| b.skip_pol_fwd.is_some());
        let has_q_skip = self.blocks.iter().any(|b| b.skip_q_fwd.is_some());
        let mut skip_pol = if has_pol_skip { vec![0.0f32; bs * SQ * SQ] } else { Vec::new() };
        let mut skip_q = if has_q_skip { vec![0.0f32; bs * SQ * SQ] } else { Vec::new() };
        // INT8 activation scratch for the GAB templates matmul (rows = bh_tot).
        let aq2_len = bh_tot * self.templates_q.as_ref().map_or(1, |q| q.k_pad);
        let mut aq2 = vec![128u8; aq2_len];
        let mut ascales2 = vec![0.0f32; bh_tot];

        let has_vr = self.blocks.iter().any(|b| b.vr_logit.is_some());
        // Hoisted once: per-row feature checks inside rms_norm_row cost
        // measurably across ~7k norm rows per forward.
        let use512 = avx512f_available();
        for (li, blk) in self.blocks.iter().enumerate() {
            if let Some(run) = layers {
                if !run.contains(&li) {
                    continue;
                }
            }
            let is_loop = self.loop_block == Some(li);
            let n_passes = if is_loop { 2 } else { 1 };
            for pass_idx in 0..n_passes {
                if is_loop {
                    if let Some(ls) = &self.loop_step {
                        let step_emb = &ls[pass_idx * d..(pass_idx + 1) * d];
                        for ti in 0..total_t {
                            let row = &mut x[ti * d..(ti + 1) * d];
                            for k in 0..d {
                                row[k] += step_emb[k];
                            }
                        }
                    }
                }
                rms_norm_rows(&x, &blk.n1_w, &mut y, total_t, d, use512);
                prof.beat(1);
                matmul_block(&y, &blk.qkv_w, &blk.qkv_q, &mut qkv, total_t, 3 * d, d, parallel,
                             self.use_int8, &mut aq, &mut ascales);
                prof.beat(2);

                // Split qkv [B, T, 3, H, hd] -> q, k, v [B, H, T, hd], applying QK-RMSNorm.
                split_qkv(&qkv, &blk.qn_w, &blk.kn_w, &mut q, &mut k, &mut v,
                          bs, t_len, h, hd, d, use512);

                prof.beat(3);
                // ValueResidual: store layer-0 V, blend on subsequent layers.
                if li == 0 && pass_idx == 0 && has_vr {
                    v0 = v.clone();
                } else if let Some(vr_logit) = blk.vr_logit {
                    let lam = 1.0 / (1.0 + (-vr_logit).exp());
                    vr_blend(&mut v, &v0, lam, use512);
                }

                // GAB bias over the 64 square tokens per board.
                if let (Some(gab), Some(tb)) = (&blk.gab, &self.templates_b) {
                    let stride = d / self.gab_pool;
                    let inv_stride = 1.0 / stride as f32;
                    let zp_stride = SQ * self.gab_pool;
                    if avx512f_available() {
                        #[cfg(target_arch = "x86_64")]
                        unsafe { pool512(&y, &mut z_pool, bs, t_len, d, self.gab_pool, stride) };
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!("pool512 is x86_64-only; avx512f_available() is false elsewhere");
                    } else {
                    for bi in 0..bs {
                        let y_b = &y[bi * t_len * d..];
                        let zp_b = &mut z_pool[bi * zp_stride..(bi + 1) * zp_stride];
                        for sq in 0..SQ {
                            let row = &y_b[sq * d..(sq + 1) * d];
                            for gp in 0..self.gab_pool {
                                let mut sum = 0.0f32;
                                for c in 0..stride {
                                    sum += row[gp * stride + c];
                                }
                                zp_b[sq * self.gab_pool + gp] = sum * inv_stride;
                            }
                        }
                    }
                    }
                    if let Some(cq) = &gab.compress_q {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            quantize_rows_avx512(&z_pool, bs, zp_stride, cq.k_pad, &mut aq, &mut ascales);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!("compress_q only built when VNNI is available (x86_64)");
                        matmul_quant_ex(&aq, &ascales, cq, &mut z1, bs, self.gab_hidden, zp_stride, parallel, Some(&gab.compress_b));
                    } else {
                        matmul_nt_ex(&z_pool, &gab.compress_w, Some(&gab.compress_b), &mut z1,
                                     bs, self.gab_hidden, zp_stride, parallel);
                    }
                    for v in &mut z1 {
                        *v = gelu(*v);
                    }
                    for bi in 0..bs {
                        layer_norm_inplace(
                            &mut z1[bi * self.gab_hidden..(bi + 1) * self.gab_hidden],
                            &gab.norm1_w,
                            &gab.norm1_b,
                        );
                    }
                    if self.geo_mode == GeoMode::Coupled {
                        let gt_all = self.gab_templates + n_geo;
                        matmul_nt_ex(&z1, &gab.mix_w, Some(&gab.mix_b), &mut z2_coupled,
                                     bs, h * gt_all, self.gab_hidden, parallel);
                        for v in &mut z2_coupled {
                            *v = gelu(*v);
                        }
                        for bhi in 0..bh_tot {
                            let sl = &mut z2_coupled[bhi * gt_all..(bhi + 1) * gt_all];
                            layer_norm_inplace(sl, &gab.norm2_w, &gab.norm2_b);
                            z2[bhi * self.gab_templates..(bhi + 1) * self.gab_templates]
                                .copy_from_slice(&sl[..self.gab_templates]);
                            z_geo[bhi * n_geo..(bhi + 1) * n_geo]
                                .copy_from_slice(&sl[self.gab_templates..]);
                        }
                    } else {
                        matmul_nt_ex(&z1, &gab.mix_w, Some(&gab.mix_b), &mut z2,
                                     bs, h * self.gab_templates, self.gab_hidden, parallel);
                        for v in &mut z2 {
                            *v = gelu(*v);
                        }
                        for bhi in 0..bh_tot {
                            let sl = &mut z2[bhi * self.gab_templates..(bhi + 1) * self.gab_templates];
                            layer_norm_inplace(sl, &gab.norm2_w, &gab.norm2_b);
                        }
                        if self.geo_mode == GeoMode::Decoupled {
                            matmul_nt_ex(&z1, &gab.geo_w, Some(&gab.geo_b), &mut z_geo,
                                         bs, h * n_geo, self.gab_hidden, parallel);
                        }
                    }
                    let bias_dst = if self.rel_gab { &mut bias_tpl } else { &mut bias_64 };
                    if let Some(tq) = &self.templates_q {
                        // INT8 VNNI templates matmul (templates packed at load;
                        // per-row dynamic activation quantize, bias in epilogue).
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            quantize_rows_avx512(&z2, bh_tot, self.gab_templates, tq.k_pad, &mut aq2, &mut ascales2);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!("templates_q only built when VNNI is available (x86_64)");
                        matmul_quant_ex(&aq2, &ascales2, tq, bias_dst, bh_tot, tpl_out, self.gab_templates, parallel, Some(tb));
                    } else if avx512f_available() {
                        // SAFETY: tt is templates_w transposed ([k, n]); see matmul_tn512.
                        let tt = self.templates_t.as_ref().expect("fp32 templates_t present when templates_q absent");
                        #[cfg(target_arch = "x86_64")]
                        unsafe { matmul_tn512(&z2, tt, self.templates_t_stride, Some(tb), bias_dst, bh_tot, tpl_out, self.gab_templates, parallel) };
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!("matmul_tn512 is x86_64-only; avx512f_available() is false elsewhere");
                    } else {
                        let tw = self.templates_w.as_ref().expect("fp32 templates_w present when templates_q absent");
                        matmul_nt_ex(&z2, tw, Some(tb), bias_dst, bh_tot, tpl_out, self.gab_templates, parallel);
                    }
                    if self.rel_gab {
                        for bhi in 0..bh_tot {
                            let src = &bias_tpl[bhi * REL_GAB_SIZE..(bhi + 1) * REL_GAB_SIZE];
                            let dst = &mut bias_64[bhi * SQ * SQ..(bhi + 1) * SQ * SQ];
                            for i in 0..SQ {
                                let (ri, ci) = (i / 8, i % 8);
                                let d_row = i * SQ;
                                for rj in 0..8 {
                                    let off = (rj + 7 - ri) * 15 + (7 - ci);
                                    dst[d_row + rj * 8..d_row + rj * 8 + 8]
                                        .copy_from_slice(&src[off..off + 8]);
                                }
                            }
                        }
                    }
                    if n_geo > 0 {
                        let coeffs: &[f32] = if self.geo_mode == GeoMode::Static { &gab.geo_w } else { &z_geo };
                        for bi in 0..bs {
                            let gm_b = &geo_maps[bi * n_geo * SQ * SQ..(bi + 1) * n_geo * SQ * SQ];
                            for hi in 0..h {
                                let bhi = bi * h + hi;
                                let c_base = if self.geo_mode == GeoMode::Static { hi * n_geo } else { bhi * n_geo };
                                let dst = &mut bias_64[bhi * SQ * SQ..(bhi + 1) * SQ * SQ];
                                for ci in 0..n_geo {
                                    let w = coeffs[c_base + ci];
                                    let src = &gm_b[ci * SQ * SQ..(ci + 1) * SQ * SQ];
                                    add_scaled_slice(dst, src, w, use512);
                                }
                            }
                        }
                    }
                }

                prof.beat(4);
                // Multi-head attention across [0..T] per board.
                let has_bias = !bias_64.is_empty();
                let do_tap = blk.skip_pol_fwd.is_some() && (pass_idx == n_passes - 1);
                if avx512f_available() {
                    #[cfg(target_arch = "x86_64")]
                    for bi in 0..bs {
                        let sp_b = if do_tap && has_pol_skip {
                            Some(&mut skip_pol[bi * SQ * SQ..(bi + 1) * SQ * SQ])
                        } else {
                            None
                        };
                        let sq_b = if do_tap && has_q_skip {
                            Some(&mut skip_q[bi * SQ * SQ..(bi + 1) * SQ * SQ])
                        } else {
                            None
                        };
                        // Reborrow per-head via raw slice split? Since each head touches the same board slice sequentially,
                        // pass Option<&mut [f32]> by splitting or passing Option inside a small loop.
                        let mut sp_opt = sp_b;
                        let mut sq_opt = sq_b;
                        for hi in 0..h {
                            let bhi = bi * h + hi;
                            let bh = if has_bias { &bias_64[bhi * SQ * SQ..(bhi + 1) * SQ * SQ] } else { &[] };
                            let out_base = (bi * t_len) * d + hi * hd;
                            let tap = if do_tap {
                                Some(AttnSkipTap {
                                    w_pol_fwd: blk.skip_pol_fwd.as_ref().unwrap()[hi],
                                    w_pol_rev: blk.skip_pol_rev.as_ref().unwrap()[hi],
                                    w_q_fwd: blk.skip_q_fwd.as_ref().map_or(0.0, |v| v[hi]),
                                    w_q_rev: blk.skip_q_rev.as_ref().map_or(0.0, |v| v[hi]),
                                    skip_pol: sp_opt.as_deref_mut(),
                                    skip_q: sq_opt.as_deref_mut(),
                                })
                            } else {
                                None
                            };
                            unsafe {
                                attn_head_avx512(
                                    &q[bhi * t_len * hd..(bhi + 1) * t_len * hd],
                                    &k[bhi * t_len * hd..(bhi + 1) * t_len * hd],
                                    &v[bhi * t_len * hd..(bhi + 1) * t_len * hd],
                                    bh, t_len, hd, d, scale, &mut scores,
                                    &mut attn_cat[out_base..(out_base + t_len * d).min(total_t * d)],
                                    &mut kpack, &mut qwords, &mut kwords, &mut vwords, &mut swords,
                                    tap,
                                );
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    unreachable!("attn_head_avx512 is x86_64-only; avx512f_available() is false elsewhere");
                } else {
                    for bi in 0..bs {
                        let mut sp_opt = if do_tap && has_pol_skip {
                            Some(&mut skip_pol[bi * SQ * SQ..(bi + 1) * SQ * SQ])
                        } else {
                            None
                        };
                        let mut sq_opt = if do_tap && has_q_skip {
                            Some(&mut skip_q[bi * SQ * SQ..(bi + 1) * SQ * SQ])
                        } else {
                            None
                        };
                        for hi in 0..h {
                            let bhi = bi * h + hi;
                            let qh = &q[bhi * t_len * hd..(bhi + 1) * t_len * hd];
                            let kh = &k[bhi * t_len * hd..(bhi + 1) * t_len * hd];
                            let vh = &v[bhi * t_len * hd..(bhi + 1) * t_len * hd];
                            let bh = if has_bias { &bias_64[bhi * SQ * SQ..(bhi + 1) * SQ * SQ] } else { &[] };
                            let mut tap = if do_tap {
                                Some(AttnSkipTap {
                                    w_pol_fwd: blk.skip_pol_fwd.as_ref().unwrap()[hi],
                                    w_pol_rev: blk.skip_pol_rev.as_ref().unwrap()[hi],
                                    w_q_fwd: blk.skip_q_fwd.as_ref().map_or(0.0, |v| v[hi]),
                                    w_q_rev: blk.skip_q_rev.as_ref().map_or(0.0, |v| v[hi]),
                                    skip_pol: sp_opt.as_deref_mut(),
                                    skip_q: sq_opt.as_deref_mut(),
                                })
                            } else {
                                None
                            };
                            for ti in 0..t_len {
                                let qi = &qh[ti * hd..(ti + 1) * hd];
                                let mut smax = f32::NEG_INFINITY;
                                for tj in 0..t_len {
                                    let kj = &kh[tj * hd..(tj + 1) * hd];
                                    let mut s = dot_f32(qi, kj) * scale;
                                    if has_bias && ti < SQ && tj < SQ {
                                        s += bh[ti * SQ + tj];
                                    }
                                    scores[tj] = s;
                                    if s > smax {
                                        smax = s;
                                    }
                                }
                                if let Some(ref mut t) = tap {
                                    accumulate_attn_skip_row(&scores[..t_len], ti, t);
                                }
                                let mut sum = 0.0f32;
                                // scores scratch is 8*t_len (sized for the AVX-512
                                // kernel); only the first t_len entries are this
                                // row's scores — summing the rest folds stale
                                // entries into the softmax denominator.
                                for s in &mut scores[..t_len] {
                                    *s = (*s - smax).exp();
                                    sum += *s;
                                }
                                let inv = 1.0 / sum;
                                let out_row = &mut attn_cat[(bi * t_len + ti) * d + hi * hd..(bi * t_len + ti) * d + (hi + 1) * hd];
                                out_row.fill(0.0);
                                for tj in 0..t_len {
                                    let p = scores[tj] * inv;
                                    let vj = &vh[tj * hd..(tj + 1) * hd];
                                    for c in 0..hd {
                                        out_row[c] += p * vj[c];
                                    }
                                }
                            }
                        }
                    }
                }
                prof.beat(5);
                matmul_block(&attn_cat, &blk.proj_w, &blk.proj_q, &mut proj_out, total_t, d, d, parallel,
                             self.use_int8, &mut aq, &mut ascales);
                for (dst, &p) in x.iter_mut().zip(proj_out.iter()) {
                    *dst += p;
                }
                prof.beat(6);
                rms_norm_rows(&x, &blk.n2_w, &mut y, total_t, d, use512);
                prof.beat(7);
                matmul_block(&y, &blk.up_w, &blk.up_q, &mut gu, total_t, 2 * self.hid, d, parallel,
                             self.use_int8, &mut aq, &mut ascales);
                prof.beat(8);
                if avx512f_available() {
                    #[cfg(target_arch = "x86_64")]
                    for ti in 0..total_t {
                        let row = &gu[ti * 2 * self.hid..(ti + 1) * 2 * self.hid];
                        let (g, u) = row.split_at(self.hid);
                        unsafe { swiglu512(g, u, &mut swiglu[ti * self.hid..(ti + 1) * self.hid]) };
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    unreachable!("swiglu512 is x86_64-only; avx512f_available() is false elsewhere");
                } else {
                    for ti in 0..total_t {
                        let g = &gu[ti * 2 * self.hid..ti * 2 * self.hid + self.hid];
                        let u = &gu[ti * 2 * self.hid + self.hid..(ti + 1) * 2 * self.hid];
                        let dst = &mut swiglu[ti * self.hid..(ti + 1) * self.hid];
                        for c in 0..self.hid {
                            let gv = g[c];
                            dst[c] = (gv / (1.0 + (-gv).exp())) * u[c];
                        }
                    }
                }
                prof.beat(9);
                matmul_block(&swiglu, &blk.down_w, &blk.down_q, &mut down_out, total_t, d, self.hid, parallel,
                             self.use_int8, &mut aq, &mut ascales);
                for (dst, &dv) in x.iter_mut().zip(down_out.iter()) {
                    *dst += dv;
                }
                prof.beat(10);
            }
        }

        // Final norm + fp32 heads
        let mut xn = vec![0.0f32; total_t * d];
        rms_norm_rows(&x, &self.norm_w, &mut xn, total_t, d, use512);
        // Pack only the 64 square tokens when think tokens exist so policy linears stay tight.
        let xn_sq: Vec<f32>;
        let sq_slice: &[f32] = if self.n_think == 0 {
            &xn
        } else {
            let mut tmp = vec![0.0f32; bs * SQ * d];
            for bi in 0..bs {
                tmp[bi * SQ * d..(bi + 1) * SQ * d]
                    .copy_from_slice(&xn[bi * t_len * d..bi * t_len * d + SQ * d]);
            }
            xn_sq = tmp;
            &xn_sq
        };

        let pd = self.policy_dim;
        let mut pq = vec![0.0f32; bs * SQ * pd];
        let mut pk = vec![0.0f32; bs * SQ * pd];
        // INT8 heads: one activation quantize of the square-token rows
        // (into the block-loop `aq` scratch) serves pq/pk and, below, the
        // v3 action heads (all k == d, same row stride).
        if self.pq_q.is_some() {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let k_pad = self.pq_q.as_ref().unwrap().k_pad;
                quantize_rows_avx512(sq_slice, bs * SQ, d, k_pad, &mut aq, &mut ascales);
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("pq_q only built when VNNI is available (x86_64)");
        }
        if let Some(q) = &self.pq_q {
            matmul_quant_ex(&aq, &ascales, q, &mut pq, bs * SQ, pd, d, parallel, Some(&self.pq_b));
        } else {
            matmul_nt_ex(sq_slice, &self.pq_w, Some(&self.pq_b), &mut pq, bs * SQ, pd, d, parallel);
        }
        if let Some(q) = &self.pk_q {
            matmul_quant_ex(&aq, &ascales, q, &mut pk, bs * SQ, pd, d, parallel, Some(&self.pk_b));
        } else {
            matmul_nt_ex(sq_slice, &self.pk_w, Some(&self.pk_b), &mut pk, bs * SQ, pd, d, parallel);
        }

        let mut v_anchors = vec![0.0f32; bs];
        let mut wps_override: Option<Vec<f32>> = None;
        let mut err_hats = vec![0.0f32; bs];
        let val_logits: Vec<f32> = match &self.value_head {
            ValueHeadWeights::Think { v1_w, v1_b, v2_w, v2_b } => {
                let v_in_dim = if self.think_concat { self.n_think * d } else { d };
                let mut pooled = vec![0.0f32; bs * v_in_dim];
                if self.think_concat {
                    for bi in 0..bs {
                        pooled[bi * v_in_dim..(bi + 1) * v_in_dim]
                            .copy_from_slice(&xn[(bi * t_len + SQ) * d..(bi * t_len + t_len) * d]);
                    }
                } else {
                    let inv_nt = 1.0 / self.n_think as f32;
                    for bi in 0..bs {
                        let p_b = &mut pooled[bi * d..(bi + 1) * d];
                        for ti in SQ..t_len {
                            let row = &xn[(bi * t_len + ti) * d..(bi * t_len + ti + 1) * d];
                            for c in 0..d {
                                p_b[c] += row[c] * inv_nt;
                            }
                        }
                    }
                }
                let mut vh = vec![0.0f32; bs * 64];
                matmul_nt_ex(&pooled, v1_w, Some(v1_b), &mut vh, bs, 64, v_in_dim, parallel);
                for v in &mut vh {
                    *v = gelu(*v);
                }
                let mut v2_out: Vec<f32> = (0..bs)
                    .map(|bi| dot_f32(&vh[bi * 64..(bi + 1) * 64], v2_w) + v2_b[0])
                    .collect();
                if let Some(v3) = &self.v3 {
                    let nb = v3.n_hl_bins;
                    let mut sf_logits = vec![0.0f32; bs * nb];
                    matmul_nt_ex(&vh, &v3.v_sf_bins_w, Some(&v3.v_sf_bins_b), &mut sf_logits, bs, nb, 64, parallel);
                    for bi in 0..bs {
                        let sl = &sf_logits[bi * nb..(bi + 1) * nb];
                        let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        let mut wp_sf = 0.0f32;
                        for (i, &l) in sl.iter().enumerate() {
                            let e = (l - mx).exp();
                            sum += e;
                            wp_sf += e * ((i as f32 + 0.5) / nb as f32);
                        }
                        wp_sf = (wp_sf / sum.max(1e-12)).clamp(1e-4, 1.0 - 1e-4);
                        v_anchors[bi] = (wp_sf / (1.0 - wp_sf)).ln();
                    }
                    if let (Some(wdl_w), Some(wdl_b)) = (&v3.v_wdl_w, &v3.v_wdl_b) {
                        let vh_wdl_buf;
                        let vh_wdl: &[f32] = if let (Some(in_w), Some(in_b)) = (&v3.v_wdl_in_w, &v3.v_wdl_in_b) {
                            let mut tmp = vec![0.0f32; bs * 64];
                            matmul_nt_ex(&pooled, in_w, Some(in_b), &mut tmp, bs, 64, v_in_dim, parallel);
                            for v in &mut tmp {
                                *v = gelu(*v);
                            }
                            vh_wdl_buf = tmp;
                            &vh_wdl_buf
                        } else {
                            &vh
                        };
                        let mut wdl_logits = vec![0.0f32; bs * 3];
                        matmul_nt_ex(vh_wdl, wdl_w, Some(wdl_b), &mut wdl_logits, bs, 3, 64, parallel);
                        let mut wp_vec = vec![0.0f32; bs];
                        for bi in 0..bs {
                            let wl = &wdl_logits[bi * 3..(bi + 1) * 3];
                            let mx = wl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let e0 = (wl[0] - mx).exp();
                            let e1 = (wl[1] - mx).exp();
                            let e2 = (wl[2] - mx).exp();
                            let s = (e0 + e1 + e2).max(1e-12);
                            let wp = ((e0 + 0.5 * e1) / s).clamp(1e-6, 1.0 - 1e-6);
                            wp_vec[bi] = wp;
                            v2_out[bi] = (wp / (1.0 - wp)).ln();
                        }
                        wps_override = Some(wp_vec);
                    }
                    if let Some(err_w) = &v3.err_w {
                        let vh_err_buf;
                        let vh_err: &[f32] = if let (Some(in_w), Some(in_b)) = (&v3.v_err_in_w, &v3.v_err_in_b) {
                            let mut tmp = vec![0.0f32; bs * 64];
                            matmul_nt_ex(&pooled, in_w, Some(in_b), &mut tmp, bs, 64, v_in_dim, parallel);
                            for v in &mut tmp {
                                *v = gelu(*v);
                            }
                            vh_err_buf = tmp;
                            &vh_err_buf
                        } else {
                            &vh
                        };
                        for bi in 0..bs {
                            let el = dot_f32(&vh_err[bi * 64..(bi + 1) * 64], err_w) + v3.err_b;
                            err_hats[bi] = 1.0 / (1.0 + (-el).exp());
                        }
                    }
                }
                v2_out
            }
            ValueHeadWeights::Flatten { value_dim, v1_w, v1_b, v2_w, v2_b, v3_w, v3_b } => {
                let mut v1_out = vec![0.0f32; bs * SQ * *value_dim];
                matmul_nt_ex(sq_slice, v1_w, Some(v1_b), &mut v1_out, bs * SQ, *value_dim, d, parallel);
                for v in &mut v1_out {
                    *v = gelu(*v);
                }
                let mut v2_out = vec![0.0f32; bs * 64];
                matmul_nt_ex(&v1_out, v2_w, Some(v2_b), &mut v2_out, bs, 64, SQ * *value_dim, parallel);
                for v in &mut v2_out {
                    *v = gelu(*v);
                }
                (0..bs)
                    .map(|bi| dot_f32(&v2_out[bi * 64..(bi + 1) * 64], v3_w) + v3_b[0])
                    .collect()
            }
        };

        let (pku_all, aq_all, ak_all, q_dim) = if let Some(v3) = &self.v3 {
            let pku = if let (Some(pku_w), Some(pku_b)) = (&v3.pk_under_w, &v3.pk_under_b) {
                let mut r8 = vec![0.0f32; bs * 8 * d];
                for bi in 0..bs {
                    r8[bi * 8 * d..(bi + 1) * 8 * d]
                        .copy_from_slice(&sq_slice[bi * SQ * d + 56 * d..bi * SQ * d + 64 * d]);
                }
                let mut out = vec![0.0f32; bs * 8 * 3 * pd];
                matmul_nt_ex(&r8, pku_w, Some(pku_b), &mut out, bs * 8, 3 * pd, d, parallel);
                Some(out)
            } else if let (Some(pku_q), Some(pku_b)) = (&v3.pk_under_q, &v3.pk_under_b) {
                let mut r8 = vec![0.0f32; bs * 8 * d];
                for bi in 0..bs {
                    r8[bi * 8 * d..(bi + 1) * 8 * d]
                        .copy_from_slice(&sq_slice[bi * SQ * d + 56 * d..bi * SQ * d + 64 * d]);
                }
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    quantize_rows_avx512(&r8, bs * 8, d, pku_q.k_pad, &mut aq, &mut ascales);
                }
                #[cfg(not(target_arch = "x86_64"))]
                unreachable!("pk_under_q only built when VNNI is available (x86_64)");
                let mut out = vec![0.0f32; bs * 8 * 3 * pd];
                matmul_quant_ex(&aq, &ascales, pku_q, &mut out, bs * 8, 3 * pd, d, parallel, Some(pku_b));
                Some(out)
            } else {
                None
            };
            // The pk_under quantize overwrote the shared `aq` scratch;
            // redo the square-token quantize for the action heads.
            if v3.aq_q.is_some() {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let k_pad = v3.aq_q.as_ref().unwrap().k_pad;
                    quantize_rows_avx512(sq_slice, bs * SQ, d, k_pad, &mut aq, &mut ascales);
                }
                #[cfg(not(target_arch = "x86_64"))]
                unreachable!("aq_q only built when VNNI is available (x86_64)");
            }
            let qd = v3.q_dim;
            let mut aq_out = vec![0.0f32; bs * SQ * qd];
            let mut ak_out = vec![0.0f32; bs * SQ * qd];
            if let Some(q) = &v3.aq_q {
                matmul_quant_ex(&aq, &ascales, q, &mut aq_out, bs * SQ, qd, d, parallel, Some(&v3.aq_b));
            } else {
                matmul_nt_ex(sq_slice, &v3.aq_w, Some(&v3.aq_b), &mut aq_out, bs * SQ, qd, d, parallel);
            }
            if let Some(q) = &v3.ak_q {
                matmul_quant_ex(&aq, &ascales, q, &mut ak_out, bs * SQ, qd, d, parallel, Some(&v3.ak_b));
            } else {
                matmul_nt_ex(sq_slice, &v3.ak_w, Some(&v3.ak_b), &mut ak_out, bs * SQ, qd, d, parallel);
            }
            (pku, Some(aq_out), Some(ak_out), qd)
        } else {
            (None, None, None, 0)
        };

        let sq_pd = SQ * pd;
        let sq_pku = 8 * 3 * pd;
        let sq_qd = SQ * q_dim;
        prof.beat(11);
        if prof.on {
            const NAMES: [&str; 12] = ["embed", "norm1", "qkv", "split", "gab", "attn",
                                       "proj", "norm2", "up", "swiglu", "down", "heads"];
            let tot: u64 = prof.acc.iter().sum();
            let parts: Vec<String> = NAMES.iter().enumerate()
                .map(|(i, n)| format!("{n}={:.1}us", prof.acc[i] as f64 / 1000.0))
                .collect();
            eprintln!("[sections bs={bs}] {} sum={:.1}us", parts.join(" "), tot as f64 / 1000.0);
        }
        (0..bs)
            .map(|bi| {
                let val_logit = val_logits[bi];
                let wp = wps_override
                    .as_ref()
                    .map_or_else(|| 1.0 / (1.0 + (-val_logit).exp()), |v| v[bi]);
                PawnForward {
                    pq: pq[bi * sq_pd..(bi + 1) * sq_pd].to_vec(),
                    pk: pk[bi * sq_pd..(bi + 1) * sq_pd].to_vec(),
                    pk_under: pku_all.as_ref().map(|v| v[bi * sq_pku..(bi + 1) * sq_pku].to_vec()),
                    aq: aq_all.as_ref().map(|v| v[bi * sq_qd..(bi + 1) * sq_qd].to_vec()),
                    ak: ak_all.as_ref().map(|v| v[bi * sq_qd..(bi + 1) * sq_qd].to_vec()),
                    val_logit,
                    wp,
                    v_anchor: v_anchors[bi],
                    err_hat: err_hats[bi],
                    flip: flips[bi],
                    skip_pol: if has_pol_skip { Some(skip_pol[bi * SQ * SQ..(bi + 1) * SQ * SQ].to_vec()) } else { None },
                    skip_q: if has_q_skip { Some(skip_q[bi * SQ * SQ..(bi + 1) * SQ * SQ].to_vec()) } else { None },
                }
            })
            .collect()
    }

    /// Gather bilinear move logits for `legal` (under-promotions use `pk_under`
    /// when loaded, or fall back to -1e9 on legacy PAWN nets).
    pub fn legal_logits(&self, fwd: &PawnForward, board: &Board, legal: &[Move]) -> Vec<f32> {
        let pd = self.policy_dim;
        let scale = (pd as f32).powf(-0.5);
        legal
            .iter()
            .map(|m| {
                let (f, t, pr) = net::move_slots(fwd.flip, board, m);
                let skip = fwd.skip_pol.as_ref().map_or(0.0, |sp| sp[f * SQ + t]);
                if pr == 1 || pr == 2 || pr == 3 {
                    if let Some(pku) = &fwd.pk_under {
                        if (48..56).contains(&f) && (56..64).contains(&t) {
                            let row = (t - 56) * (3 * pd) + (pr - 1) * pd;
                            return dot_f32(&fwd.pq[f * pd..(f + 1) * pd], &pku[row..row + pd]) * scale + skip;
                        }
                    }
                    -1e9
                } else {
                    dot_f32(&fwd.pq[f * pd..(f + 1) * pd], &fwd.pk[t * pd..(t + 1) * pd]) * scale + skip
                }
            })
            .collect()
    }

    /// Gather Dueling non-positive Q(s, a) win probabilities for `legal`
    /// (`None` on legacy nets without v3 heads).
    pub fn legal_q_wps(&self, fwd: &PawnForward, board: &Board, legal: &[Move]) -> Option<Vec<f32>> {
        let v3 = self.v3.as_ref()?;
        let aq = fwd.aq.as_ref()?;
        let ak = fwd.ak.as_ref()?;
        let qd = v3.q_dim;
        let scale = (qd as f32).powf(-0.5);
        Some(
            legal
                .iter()
                .map(|m| {
                    let (f, t, pr_raw) = net::move_slots(fwd.flip, board, m);
                    let pr = if pr_raw == 4 { 0 } else { pr_raw.min(3) };
                    let aq_f = &aq[f * qd..(f + 1) * qd];
                    let ak_t = &ak[t * qd..(t + 1) * qd];
                    let pq_pr = &v3.promo_q[pr * qd..(pr + 1) * qd];
                    let mut r = 0.0f32;
                    for c in 0..qd {
                        r += aq_f[c] * (ak_t[c] + pq_pr[c]);
                    }
                    r *= scale;
                    if let Some(sq_skip) = &fwd.skip_q {
                        r += sq_skip[f * SQ + t];
                    }
                    let neg_r = -r;
                    let softplus = if neg_r > 20.0 { neg_r } else { neg_r.exp().ln_1p() };
                    let adv = EPS_ADV_V3 - softplus;
                    1.0 / (1.0 + (-(fwd.v_anchor + adv)).exp())
                })
                .collect(),
        )
    }

    /// Convenience: run forward and return `(legal_logits, stm_value_in_m1_p1)`.
    pub fn eval_legal(&self, board: &Board, legal: &[Move]) -> (Vec<f32>, f32) {
        let fwd = self.forward_raw(board);
        let logits = self.legal_logits(&fwd, board, legal);
        (logits, 2.0 * fwd.wp - 1.0)
    }

    /// Full 4,096 policy logits + value logit (for direct parity checks vs PyTorch).
    pub fn forward_4096(&self, board: &Board) -> (Vec<f32>, f32) {
        let fwd = self.forward_raw(board);
        let pd = self.policy_dim;
        let scale = (pd as f32).powf(-0.5);
        let mut pol = vec![0.0f32; 4096];
        matmul_nt(&fwd.pq, &fwd.pk, None, &mut pol, SQ, SQ, pd);
        for v in &mut pol {
            *v *= scale;
        }
        if let Some(sp) = &fwd.skip_pol {
            for (dst, &s) in pol.iter_mut().zip(sp.iter()) {
                *dst += s;
            }
        }
        (pol, fwd.val_logit)
    }
}

/// STM-canonical board encoding matching `training/pawn_board.py`.
pub fn encode_board(board: &Board) -> ([usize; SQ], usize, usize, bool) {
    let flip = board.side_to_move() == Color::Black;
    let stm = board.side_to_move();
    let opp = !stm;
    let mut toks = [0usize; SQ];
    let pieces = [
        Piece::Pawn, Piece::Knight, Piece::Bishop,
        Piece::Rook, Piece::Queen, Piece::King,
    ];
    for (pi, &pc) in pieces.iter().enumerate() {
        for sq in board.colored_pieces(stm, pc) {
            let i = (sq as u8 as usize) ^ if flip { 56 } else { 0 };
            toks[i] = pi + 1;
        }
        for sq in board.colored_pieces(opp, pc) {
            let i = (sq as u8 as usize) ^ if flip { 56 } else { 0 };
            toks[i] = pi + 7;
        }
    }
    let rights = |c: Color, short: bool| -> usize {
        let r = board.castle_rights(c);
        if short { r.short.is_some() as usize } else { r.long.is_some() as usize }
    };
    let castle = rights(stm, true)
        | (rights(stm, false) << 1)
        | (rights(opp, true) << 2)
        | (rights(opp, false) << 3);
    let ep = board.en_passant().map(|f| f as usize + 1).unwrap_or(0);
    (toks, castle, ep, flip)
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    let s = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    s * (1.0 - p * (-ax * ax).exp())
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn rms_norm_row(x: &[f32], w: &[f32], out: &mut [f32], _use512: bool) {
    #[cfg(target_arch = "x86_64")]
    if _use512 {
        unsafe { rms_norm512(x, w, out) };
        return;
    }
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + EPS).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

/// 1/sqrt(ss/n + EPS) via rsqrt14 + 2 Newton iterations (rel err ~1e-7,
/// vs exact sqrt+div). ~7k norm rows/forward pay sqrt/div throughput
/// otherwise. v > 0 always (EPS floor).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn inv_rms512(ss: f32, n: f32) -> f32 {
    use std::arch::x86_64::*;
    let v = ss / n + EPS;
    let mut r = _mm_cvtss_f32(_mm_rsqrt14_ss(_mm_setzero_ps(), _mm_set_ss(v)));
    r = r * (1.5 - 0.5 * v * r * r);
    r = r * (1.5 - 0.5 * v * r * r);
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn rms_norm512(x: &[f32], w: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    if n == 16 {
        // QK-norm head_dim rows dominate the call count (2*heads*tokens per
        // layer): one chunk, no iterator/remainder machinery. Same ops and
        // reduction order as the generic path below (bit-identical).
        let v = _mm512_loadu_ps(x.as_ptr());
        let ss = hsum512(_mm512_fmadd_ps(v, v, _mm512_setzero_ps()));
        let inv_v = _mm512_set1_ps(inv_rms512(ss, 16.0));
        let r = _mm512_mul_ps(_mm512_mul_ps(v, inv_v), _mm512_loadu_ps(w.as_ptr()));
        _mm512_storeu_ps(out.as_mut_ptr(), r);
        return;
    }
    let mut acc = _mm512_setzero_ps();
    let mut xc = x.chunks_exact(16);
    for ch in &mut xc {
        let v = _mm512_loadu_ps(ch.as_ptr());
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    let mut ss = hsum512(acc);
    for &v in xc.remainder() {
        ss += v * v;
    }
    let inv = inv_rms512(ss, n as f32);
    let inv_v = _mm512_set1_ps(inv);
    let mut oc = out.chunks_exact_mut(16);
    let mut wc = w.chunks_exact(16);
    let mut xc = x.chunks_exact(16);
    for ((ov, wv), xv) in (&mut oc).zip(&mut wc).zip(&mut xc) {
        let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xv.as_ptr()), inv_v), _mm512_loadu_ps(wv.as_ptr()));
        _mm512_storeu_ps(ov.as_mut_ptr(), v);
    }
    let (xr, wr, orr) = (xc.remainder(), wc.remainder(), oc.into_remainder());
    for ((&xv, &wv), ov) in xr.iter().zip(wr.iter()).zip(orr.iter_mut()) {
        *ov = xv * inv * wv;
    }
}

/// RMSNorm over many rows, AVX512 version (loop inside the target-feature
/// fn so per-row calls inline; same reason as `split_qkv512`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn rms_norm_rows512(x: &[f32], w: &[f32], out: &mut [f32], rows: usize, d: usize) {
    for r in 0..rows {
        rms_norm512(&x[r * d..(r + 1) * d], w, &mut out[r * d..(r + 1) * d]);
    }
}

fn rms_norm_rows(x: &[f32], w: &[f32], out: &mut [f32], rows: usize, d: usize, use512: bool) {
    #[cfg(target_arch = "x86_64")]
    if use512 {
        unsafe { rms_norm_rows512(x, w, out, rows, d) };
        return;
    }
    for r in 0..rows {
        rms_norm_row(&x[r * d..(r + 1) * d], w, &mut out[r * d..(r + 1) * d], use512);
    }
}

/// Split qkv [B, T, 3Hhd] -> q/k/v [B, H, T, hd] with QK-RMSNorm, AVX512
/// version. Whole loop inside one target-feature fn so the per-head
/// `rms_norm512` calls inline (they cannot inline into generic callers,
/// which cost a call per row: 2*heads*tokens per layer).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn split_qkv512(
    qkv: &[f32], qn_w: &[f32], kn_w: &[f32],
    q: &mut [f32], k: &mut [f32], v: &mut [f32],
    bs: usize, t_len: usize, h: usize, hd: usize, d: usize,
) {
    for bi in 0..bs {
        for ti in 0..t_len {
            let row = &qkv[(bi * t_len + ti) * 3 * d..(bi * t_len + ti + 1) * 3 * d];
            for hi in 0..h {
                let dst = ((bi * h + hi) * t_len + ti) * hd;
                rms_norm512(&row[hi * hd..(hi + 1) * hd], qn_w, &mut q[dst..dst + hd]);
                rms_norm512(&row[d + hi * hd..d + (hi + 1) * hd], kn_w, &mut k[dst..dst + hd]);
                v[dst..dst + hd].copy_from_slice(&row[2 * d + hi * hd..2 * d + (hi + 1) * hd]);
            }
        }
    }
}

/// Generic split dispatch (scalar fallback keeps per-row dispatch).
fn split_qkv(
    qkv: &[f32], qn_w: &[f32], kn_w: &[f32],
    q: &mut [f32], k: &mut [f32], v: &mut [f32],
    bs: usize, t_len: usize, h: usize, hd: usize, d: usize, use512: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use512 {
        unsafe { split_qkv512(qkv, qn_w, kn_w, q, k, v, bs, t_len, h, hd, d) };
        return;
    }
    for bi in 0..bs {
        for ti in 0..t_len {
            let row = &qkv[(bi * t_len + ti) * 3 * d..(bi * t_len + ti + 1) * 3 * d];
            for hi in 0..h {
                let dst = ((bi * h + hi) * t_len + ti) * hd;
                rms_norm_row(&row[hi * hd..(hi + 1) * hd], qn_w, &mut q[dst..dst + hd], use512);
                rms_norm_row(&row[d + hi * hd..d + (hi + 1) * hd], kn_w, &mut k[dst..dst + hd], use512);
                v[dst..dst + hd].copy_from_slice(&row[2 * d + hi * hd..2 * d + (hi + 1) * hd]);
            }
        }
    }
}

/// ValueResidual blend `v = (1-lam)*v + lam*v0`, AVX512 version
/// (separate muls + add: bit-identical to the scalar loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn vr_blend512(v: &mut [f32], v0: &[f32], lam: f32, one_m: f32) {
    use std::arch::x86_64::*;
    let lam_v = _mm512_set1_ps(lam);
    let om_v = _mm512_set1_ps(one_m);
    let mut vc = v.chunks_exact_mut(16);
    let mut sc = v0.chunks_exact(16);
    for (dv, sv) in (&mut vc).zip(&mut sc) {
        let d = _mm512_loadu_ps(dv.as_ptr());
        let s = _mm512_loadu_ps(sv.as_ptr());
        let r = _mm512_add_ps(_mm512_mul_ps(om_v, d), _mm512_mul_ps(lam_v, s));
        _mm512_storeu_ps(dv.as_mut_ptr(), r);
    }
    let (dt, st) = (vc.into_remainder(), sc.remainder());
    for (d, &s) in dt.iter_mut().zip(st.iter()) {
        *d = one_m * *d + lam * s;
    }
}

fn vr_blend(v: &mut [f32], v0: &[f32], lam: f32, use512: bool) {
    let one_m = 1.0 - lam;
    #[cfg(target_arch = "x86_64")]
    if use512 {
        unsafe { vr_blend512(v, v0, lam, one_m) };
        return;
    }
    for (dst, &src0) in v.iter_mut().zip(v0.iter()) {
        *dst = one_m * *dst + lam * src0;
    }
}

/// GAB average-pool: `z[bi, sq, gp] = mean(y[bi, sq, gp*stride..(gp+1)*stride])`
/// over the 64 square tokens of each board. AVX512F; caller checks support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn pool512(y: &[f32], z: &mut [f32], bs: usize, t_len: usize, d: usize, gp_count: usize, stride: usize) {
    use std::arch::x86_64::*;
    let inv = 1.0 / stride as f32;
    let full = stride / 16;
    let rem = stride % 16;
    let rmask: __mmask16 = ((1u32 << rem) - 1) as u16;
    for bi in 0..bs {
        for sq in 0..SQ {
            let row = &y[(bi * t_len + sq) * d..(bi * t_len + sq + 1) * d];
            let out = &mut z[(bi * SQ + sq) * gp_count..(bi * SQ + sq + 1) * gp_count];
            for gp in 0..gp_count {
                let seg = row.as_ptr().add(gp * stride);
                let mut acc = _mm512_setzero_ps();
                for c in 0..full {
                    acc = _mm512_add_ps(acc, _mm512_loadu_ps(seg.add(c * 16)));
                }
                if rem > 0 {
                    acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(rmask, seg.add(full * 16)));
                }
                out[gp] = hsum512(acc) * inv;
            }
        }
    }
}

fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len();
    let mu = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|&v| (v - mu) * (v - mu)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + EPS).sqrt();
    for i in 0..n {
        x[i] = (x[i] - mu) * inv * w[i] + b[i];
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512f_available() && a.len() >= 16 {
            return unsafe { dot512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(k));
        let vb = _mm256_loadu_ps(b.as_ptr().add(k));
        acc = _mm256_fmadd_ps(va, vb, acc);
        k += 8;
    }
    let mut sum = hsum_avx2(acc);
    while k < n {
        sum += *a.get_unchecked(k) * *b.get_unchecked(k);
        k += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
}

/// Test-only override: force all AVX-512F-gated kernels onto their scalar
/// fallbacks on the current thread, so parity tests can reach those paths
/// on AVX-512 machines. Compiled out of non-test builds entirely.
#[cfg(test)]
thread_local! {
    static FORCE_NO_AVX512: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_NO_BF16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only BF16 disable (parity tests measure the fp32 kernels exactly);
/// always false in production builds.
#[cfg(target_arch = "x86_64")]
#[inline]
fn bf16_force_off() -> bool {
    #[cfg(test)]
    {
        FORCE_NO_BF16.with(|f| f.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[inline]
fn avx512f_available() -> bool {
    #[cfg(test)]
    if FORCE_NO_AVX512.with(|f| f.get()) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn hsum512(a: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castps512_ps256(a);
    let hi = _mm512_extractf32x8_ps(a, 1);
    hsum_avx2(_mm256_add_ps(lo, hi))
}

/// 16-wide exp via exp2: y = x*log2e, k = round(y), r = y-k in [-0.5, 0.5],
/// degree-6 Taylor for 2^r (coeffs ln2^n/n!) + `scalef` reconstruction.
/// Max rel error ~1e-5 over [-80, 80] (unit-tested; dominated by the
/// y = x*log2e rounding at large |x| — far below INT8 activation noise);
/// input clamped to +-87.34 so huge-magnitude inputs saturate instead of
/// overflowing to inf.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn exp512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let xc = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3365)), _mm512_set1_ps(87.3365));
    let y = _mm512_mul_ps(xc, _mm512_set1_ps(std::f32::consts::LOG2_E));
    let ki = _mm512_cvtps_epi32(y);
    let kf = _mm512_cvtepi32_ps(ki);
    let r = _mm512_sub_ps(y, kf);
    let mut p = _mm512_set1_ps(0.00015403530393381606f32);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0013333558146428441f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.009618129107628477f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.055504108664821576f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.2402265069591007f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.6931471805599453f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    // 2^k via exponent-bit construction instead of vscalefps (low throughput
    // on Zen4): ki in [-126, 126] after clamping, so (ki+127) is a valid
    // exponent field; the product p*2^k is exact-scaled, identical bits to
    // scalef (single rounding of the same exact product).
    let two_k = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    _mm512_mul_ps(p, two_k)
}

/// In-place softmax exp over `scores[..]` (already max-subtracted by the
/// caller via `smax`); returns the sum. AVX512 path, scalar tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn softmax_exp512(scores: &mut [f32], smax: f32) -> f32 {
    use std::arch::x86_64::*;
    let smax_v = _mm512_set1_ps(smax);
    let mut acc = _mm512_setzero_ps();
    let mut chunks = scores.chunks_exact_mut(16);
    for ch in &mut chunks {
        let v = _mm512_loadu_ps(ch.as_ptr());
        let e = exp512(_mm512_sub_ps(v, smax_v));
        acc = _mm512_add_ps(acc, e);
        _mm512_storeu_ps(ch.as_mut_ptr(), e);
    }
    let mut sum = hsum512(acc);
    for s in chunks.into_remainder() {
        *s = (*s - smax).exp();
        sum += *s;
    }
    sum
}

/// `dst = silu(g) * u` elementwise (g/u/dst equal length), AVX512 + tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn swiglu512(g: &[f32], u: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let mut gc = g.chunks_exact(16);
    let mut uc = u.chunks_exact(16);
    let mut dc = dst.chunks_exact_mut(16);
    for ((gv, uv), dv) in (&mut gc).zip(&mut uc).zip(&mut dc) {
        let g = _mm512_loadu_ps(gv.as_ptr());
        let e = exp512(_mm512_sub_ps(zero, g));
        // sigmoid via rcp14 + 2 Newton iterations instead of divps (very
        // low throughput on Zen4): rel err ~1e-7, far below exp512's ~1e-5.
        let denom = _mm512_add_ps(one, e);
        let mut sig = _mm512_rcp14_ps(denom);
        sig = _mm512_mul_ps(sig, _mm512_fnmadd_ps(sig, denom, _mm512_set1_ps(2.0)));
        sig = _mm512_mul_ps(sig, _mm512_fnmadd_ps(sig, denom, _mm512_set1_ps(2.0)));
        let r = _mm512_mul_ps(_mm512_mul_ps(g, sig), _mm512_loadu_ps(uv.as_ptr()));
        _mm512_storeu_ps(dv.as_mut_ptr(), r);
    }
    let (g, u, d) = (gc.remainder(), uc.remainder(), dc.into_remainder());
    for ((&gv, &uv), dv) in g.iter().zip(u.iter()).zip(d.iter_mut()) {
        *dv = (gv / (1.0 + (-gv).exp())) * uv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn dot512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let mut acc = _mm512_setzero_ps();
    let mut ac = a.chunks_exact(16);
    let mut bc = b.chunks_exact(16);
    for (av, bv) in (&mut ac).zip(&mut bc) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(av.as_ptr()), _mm512_loadu_ps(bv.as_ptr()), acc);
    }
    let mut sum = hsum512(acc);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// QK^T for a block of `MT` query rows: lanes over keys (16 per vector),
/// packed-K loads shared across the block. Writes scores rows
/// (`scores[r * t_len + tj]`, r < MT) and per-row maxima.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn qk_block512<const MT: usize>(
    q: &[f32], kpack: &[f32], bias: &[f32], t_len: usize, hd: usize, tp: usize,
    scale: f32, ti0: usize, scores: &mut [f32], smax: &mut [f32],
) {
    use std::arch::x86_64::*;
    let has_bias = !bias.is_empty();
    let scale_v = _mm512_set1_ps(scale);
    for r in 0..MT {
        smax[r] = f32::NEG_INFINITY;
    }
    let mut tj0 = 0usize;
    while tj0 < t_len {
        let rem = t_len - tj0;
        let mask: __mmask16 = if rem >= 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
        let mut acc = [_mm512_setzero_ps(); MT];
        for c in 0..hd {
            let kv = _mm512_loadu_ps(kpack.as_ptr().add(c * tp + tj0));
            for r in 0..MT {
                let av = _mm512_set1_ps(*q.get_unchecked((ti0 + r) * hd + c));
                acc[r] = _mm512_fmadd_ps(av, kv, acc[r]);
            }
        }
        for r in 0..MT {
            let mut a = _mm512_mul_ps(acc[r], scale_v);
            let ti = ti0 + r;
            if has_bias && ti < SQ {
                let brem = SQ.saturating_sub(tj0).min(rem).min(16);
                let bmask: __mmask16 = ((1u32 << brem) - 1) as u16;
                let bv = _mm512_maskz_loadu_ps(bmask, bias.as_ptr().add(ti * SQ + tj0));
                a = _mm512_add_ps(a, bv);
            }
            _mm512_mask_storeu_ps(scores.as_mut_ptr().add(r * t_len + tj0), mask, a);
            for tj in tj0..(tj0 + rem).min(tj0 + 16) {
                let sv = scores[r * t_len + tj];
                if sv > smax[r] {
                    smax[r] = sv;
                }
            }
        }
        tj0 += 16;
    }
}

/// Wide QK^T for `t_len <= 80` (<=5 key chunks): loops c outermost, so each
/// Q broadcast serves every key chunk and each K load serves all MT rows.
/// Same per-accumulator FMA order (c ascending) as [`qk_block512`] — outputs
/// are bit-identical; only the instruction mix changes (broadcasts shared
/// across chunks instead of re-broadcast per chunk). Row maxima use a vector
/// reduce over chunks with pad lanes forced to -inf (replaces the scalar
/// post-store scan). Pad lanes never reach `scores` (masked store), exactly
/// as in the narrow kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn qk_block512_wide<const MT: usize>(
    q: &[f32], kpack: &[f32], bias: &[f32], t_len: usize, hd: usize, tp: usize,
    scale: f32, ti0: usize, scores: &mut [f32], smax: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(t_len <= 80);
    let has_bias = !bias.is_empty();
    let scale_v = _mm512_set1_ps(scale);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let nch = t_len.div_ceil(16);
    let mut acc = [[_mm512_setzero_ps(); 5]; MT];
    for c in 0..hd {
        let mut av = [_mm512_setzero_ps(); MT];
        for r in 0..MT {
            av[r] = _mm512_set1_ps(*q.get_unchecked((ti0 + r) * hd + c));
        }
        for ch in 0..nch {
            let kv = _mm512_loadu_ps(kpack.as_ptr().add(c * tp + ch * 16));
            for r in 0..MT {
                acc[r][ch] = _mm512_fmadd_ps(av[r], kv, acc[r][ch]);
            }
        }
    }
    // Vector-max epilogue: track per-row maxima in registers across chunks
    // (pad lanes are -inf after the mask_mov), one horizontal reduce per row
    // at the end instead of one per chunk. Max is exact — bit-identical.
    let mut amax = [neg_inf; MT];
    for ch in 0..nch {
        let tj0 = ch * 16;
        let rem = t_len - tj0;
        let mask: __mmask16 = if rem >= 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
        for r in 0..MT {
            let mut a = _mm512_mul_ps(acc[r][ch], scale_v);
            let ti = ti0 + r;
            if has_bias && ti < SQ {
                let brem = SQ.saturating_sub(tj0).min(rem).min(16);
                let bmask: __mmask16 = ((1u32 << brem) - 1) as u16;
                let bv = _mm512_maskz_loadu_ps(bmask, bias.as_ptr().add(ti * SQ + tj0));
                a = _mm512_add_ps(a, bv);
            }
            a = _mm512_mask_mov_ps(neg_inf, mask, a);
            _mm512_mask_storeu_ps(scores.as_mut_ptr().add(r * t_len + tj0), mask, a);
            amax[r] = _mm512_max_ps(amax[r], a);
        }
    }
    for r in 0..MT {
        smax[r] = _mm512_reduce_max_ps(amax[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512bf16_available() -> bool {
    std::arch::is_x86_feature_detected!("avx512bf16")
}

/// Wide BF16 QK^T (`t_len <= 80`, hd even): same loop shape and epilogue as
/// [`qk_block512_wide`] but the inner product runs on `vpdpbf16ps` over
/// pre-packed bf16 word pairs (qwords `[t, hd/2]`, kwords `[hd/2, tp]`).
/// Scores differ from the fp32 kernel by bf16 rounding (~0.4% relative) —
/// deliberate approximation, gated on puzzle suites. Set `LINN_NO_BF16=1`
/// to disable. Padding keys are zero words → zero contributions, exactly
/// as fp32 zero-padded kpack.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
unsafe fn qk_block512_bf16_wide<const MT: usize>(
    qwords: &[u32], kwords: &[u32], bias: &[f32], t_len: usize, hd: usize, tp: usize,
    scale: f32, ti0: usize, scores: &mut [f32], smax: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(t_len <= 80 && hd % 2 == 0);
    let has_bias = !bias.is_empty();
    let scale_v = _mm512_set1_ps(scale);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let nch = t_len.div_ceil(16);
    let cps = hd / 2;
    let mut acc = [[_mm512_setzero_ps(); 5]; MT];
    for cp in 0..cps {
        let mut av: [__m512bh; MT] =
            [std::mem::transmute(_mm512_setzero_si512()); MT];
        for r in 0..MT {
            let w = qwords[(ti0 + r) * cps + cp];
            av[r] = std::mem::transmute(_mm512_set1_epi32(w as i32));
        }
        for ch in 0..nch {
            let kv: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(kwords.as_ptr().add(cp * tp + ch * 16) as *const __m512i));
            for r in 0..MT {
                acc[r][ch] = _mm512_dpbf16_ps(acc[r][ch], av[r], kv);
            }
        }
    }
    let mut amax = [neg_inf; MT];
    for ch in 0..nch {
        let tj0 = ch * 16;
        let rem = t_len - tj0;
        let mask: __mmask16 = if rem >= 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
        for r in 0..MT {
            let mut a = _mm512_mul_ps(acc[r][ch], scale_v);
            let ti = ti0 + r;
            if has_bias && ti < SQ {
                let brem = SQ.saturating_sub(tj0).min(rem).min(16);
                let bmask: __mmask16 = ((1u32 << brem) - 1) as u16;
                let bv = _mm512_maskz_loadu_ps(bmask, bias.as_ptr().add(ti * SQ + tj0));
                a = _mm512_add_ps(a, bv);
            }
            a = _mm512_mask_mov_ps(neg_inf, mask, a);
            _mm512_mask_storeu_ps(scores.as_mut_ptr().add(r * t_len + tj0), mask, a);
            amax[r] = _mm512_max_ps(amax[r], a);
        }
    }
    for r in 0..MT {
        smax[r] = _mm512_reduce_max_ps(amax[r]);
    }
}

/// BF16 P@V over key pairs: `out[r][c] += p[r][2j]*V[2j][c] + p[r][2j+1]*V[2j+1][c]`
/// via `vpdpbf16ps` (32 MACs/instr). `vwords` is `[pairs, hd]` u32 with
/// word(c) = (bf16(V[2j][c]) lo, bf16(V[2j+1][c]) hi); `swords` is
/// `[MT, pairs]` with word = (bf16(p[2j]*inv) lo, bf16(p[2j+1]*inv) hi).
/// Requires t_len even and hd a multiple of 16 (caller dispatch).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
unsafe fn pv_block512_bf16<const MT: usize>(
    vwords: &[u32], swords: &[u32], pairs: usize, t_len: usize, hd: usize, d: usize,
    ti0: usize, out: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(pairs * 2, t_len);
    let mut c0 = 0usize;
    while c0 + 16 <= hd {
        let mut acc = [_mm512_setzero_ps(); MT];
        for p in 0..pairs {
            let vv: __m512bh = std::mem::transmute(
                _mm512_loadu_si512(vwords.as_ptr().add(p * hd + c0) as *const __m512i));
            for r in 0..MT {
                let pw: __m512bh =
                    std::mem::transmute(_mm512_set1_epi32(swords[r * pairs + p] as i32));
                acc[r] = _mm512_dpbf16_ps(acc[r], pw, vv);
            }
        }
        for r in 0..MT {
            _mm512_storeu_ps(out.as_mut_ptr().add((ti0 + r) * d + c0), acc[r]);
        }
        c0 += 16;
    }
    // hd % 16 == 0 is a dispatch precondition; no tail.
    debug_assert_eq!(c0, hd);
}

/// P@V for a block of `MT` query rows: V vectors shared across the block,
/// MT x 2 independent accumulator chains on the 32-wide path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn pv_block512<const MT: usize>(
    v: &[f32], scores: &[f32], inv: &[f32], t_len: usize, hd: usize, d: usize,
    ti0: usize, out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut c0 = 0usize;
    while c0 + 32 <= hd {
        let mut acc = [[_mm512_setzero_ps(); 2]; MT];
        for tj in 0..t_len {
            let base = v.as_ptr().add(tj * hd + c0);
            let v0 = _mm512_loadu_ps(base);
            let v1 = _mm512_loadu_ps(base.add(16));
            for r in 0..MT {
                let p = _mm512_set1_ps(scores[r * t_len + tj] * inv[r]);
                acc[r][0] = _mm512_fmadd_ps(p, v0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(p, v1, acc[r][1]);
            }
        }
        for r in 0..MT {
            _mm512_storeu_ps(out.as_mut_ptr().add((ti0 + r) * d + c0), acc[r][0]);
            _mm512_storeu_ps(out.as_mut_ptr().add((ti0 + r) * d + c0 + 16), acc[r][1]);
        }
        c0 += 32;
    }
    while c0 + 16 <= hd {
        let mut acc = [_mm512_setzero_ps(); MT];
        for tj in 0..t_len {
            let vv = _mm512_loadu_ps(v.as_ptr().add(tj * hd + c0));
            for r in 0..MT {
                let p = _mm512_set1_ps(scores[r * t_len + tj] * inv[r]);
                acc[r] = _mm512_fmadd_ps(p, vv, acc[r]);
            }
        }
        for r in 0..MT {
            _mm512_storeu_ps(out.as_mut_ptr().add((ti0 + r) * d + c0), acc[r]);
        }
        c0 += 16;
    }
    while c0 < hd {
        for r in 0..MT {
            let mut acc = 0.0f32;
            for tj in 0..t_len {
                acc += scores[r * t_len + tj] * inv[r] * v[tj * hd + c0];
            }
            out[(ti0 + r) * d + c0] = acc;
        }
        c0 += 1;
    }
}

/// One attention head: Q@K^T (+GAB bias) -> softmax (exp512) -> P@V.
/// `q`/`k`/`v` are [t_len, hd] for this head; `out` is [t_len, d] with the
/// head's hd-wide segment at column offset 0. `bias` is [64, 64] or empty.
/// `scores` is scratch for 8 rows of t_len (QK/softmax run in 4-row
/// sub-blocks; P@V runs in 8-row blocks so each V load serves 8 rows);
/// `kpack` is caller scratch of `align16(t_len) * hd` floats holding K
/// transposed to [hd, align16(t_len)] (zero-padded keys), rebuilt once
/// per head. `qwords`/`kwords` are caller scratch for the BF16 QK path
/// (`[t_len, hd/2]` / `[hd/2, align16(t_len)]` u32 pairs), rebuilt per
/// head from `q`/`kpack` when the BF16 kernel is dispatched.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
unsafe fn attn_head_avx512(
    q: &[f32], k: &[f32], v: &[f32], bias: &[f32], t_len: usize, hd: usize, d: usize,
    scale: f32, scores: &mut [f32], out: &mut [f32], kpack: &mut [f32],
    qwords: &mut [u32], kwords: &mut [u32], vwords: &mut [u32], swords: &mut [u32],
    mut tap: Option<AttnSkipTap<'_>>,
) {
    let tp = t_len.next_multiple_of(16);
    // Transpose K into packed layout (once per head). hd==16 takes 8x8
    // ymm tiles; other head dims keep the scalar loop.
    if hd == 16 {
        use std::arch::x86_64::*;
        let mut tj0 = 0usize;
        while tj0 + 8 <= t_len {
            for half in 0..2 {
                let src = |i: usize| _mm256_loadu_ps(k.as_ptr().add((tj0 + i) * 16 + half * 8));
                let (r0, r1, r2, r3, r4, r5, r6, r7) =
                    (src(0), src(1), src(2), src(3), src(4), src(5), src(6), src(7));
                let t0 = _mm256_unpacklo_ps(r0, r1);
                let t1 = _mm256_unpackhi_ps(r0, r1);
                let t2 = _mm256_unpacklo_ps(r2, r3);
                let t3 = _mm256_unpackhi_ps(r2, r3);
                let t4 = _mm256_unpacklo_ps(r4, r5);
                let t5 = _mm256_unpackhi_ps(r4, r5);
                let t6 = _mm256_unpacklo_ps(r6, r7);
                let t7 = _mm256_unpackhi_ps(r6, r7);
                let u0 = _mm256_shuffle_ps(t0, t2, 0x44);
                let u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                let u2 = _mm256_shuffle_ps(t1, t3, 0x44);
                let u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                let u4 = _mm256_shuffle_ps(t4, t6, 0x44);
                let u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                let u6 = _mm256_shuffle_ps(t5, t7, 0x44);
                let u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                let outs = [
                    _mm256_permute2f128_ps(u0, u4, 0x20),
                    _mm256_permute2f128_ps(u1, u5, 0x20),
                    _mm256_permute2f128_ps(u2, u6, 0x20),
                    _mm256_permute2f128_ps(u3, u7, 0x20),
                    _mm256_permute2f128_ps(u0, u4, 0x31),
                    _mm256_permute2f128_ps(u1, u5, 0x31),
                    _mm256_permute2f128_ps(u2, u6, 0x31),
                    _mm256_permute2f128_ps(u3, u7, 0x31),
                ];
                for (j, o) in outs.into_iter().enumerate() {
                    _mm256_storeu_ps(kpack.as_mut_ptr().add((half * 8 + j) * tp + tj0), o);
                }
            }
            tj0 += 8;
        }
        for tj in tj0..t_len {
            for c in 0..hd {
                kpack[c * tp + tj] = k[tj * hd + c];
            }
        }
    } else {
        for tj in 0..t_len {
            for c in 0..hd {
                kpack[c * tp + tj] = k[tj * hd + c];
            }
        }
    }
    for tj in t_len..tp {
        for c in 0..hd {
            kpack[c * tp + tj] = 0.0;
        }
    }
    // BF16 QK dispatch: requires even hd (word pairs), multiple-of-16 hd
    // for the vectorized word builds, t_len<=80 (wide kernel), AVX512BF16,
    // and no test-force-disable. Builds qwords from q rows and kwords from
    // the fp32 kpack just built (convert + epi16 interleave per 16 keys).
    static BF16_ENV_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let bf16_use = hd % 16 == 0 && t_len <= 80 && avx512bf16_available()
        && !*BF16_ENV_OFF.get_or_init(|| std::env::var_os("LINN_NO_BF16").is_some())
        && !bf16_force_off();
    if bf16_use {
        use std::arch::x86_64::*;
        let cps = hd / 2;
        for t in 0..t_len {
            let mut c0 = 0usize;
            while c0 + 16 <= hd {
                let v = _mm512_loadu_ps(q.as_ptr().add(t * hd + c0));
                let w: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(v));
                _mm256_storeu_si256(
                    qwords.as_mut_ptr().add(t * cps + c0 / 2) as *mut __m256i, w);
                c0 += 16;
            }
        }
        for cp in 0..cps {
            let mut tj0 = 0usize;
            while tj0 + 16 <= tp {
                let a: __m256i = std::mem::transmute(
                    _mm512_cvtneps_pbh(_mm512_loadu_ps(kpack.as_ptr().add((2 * cp) * tp + tj0))));
                let b: __m256i = std::mem::transmute(
                    _mm512_cvtneps_pbh(_mm512_loadu_ps(kpack.as_ptr().add((2 * cp + 1) * tp + tj0))));
                // Full epi16 interleave into 16 u32 words (64B = two stores):
                // unpacklo/hi lanes hold [tj0..4 | tj8..12] / [tj4..8 | tj12..16];
                // recombine per store as (lo_lane, hi_lane) pairs.
                let lo = _mm256_unpacklo_epi16(a, b);
                let hi = _mm256_unpackhi_epi16(a, b);
                let w0 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm256_castsi256_si128(lo)),
                    _mm256_castsi256_si128(hi), 1);
                let w1 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm256_extracti128_si256(lo, 1)),
                    _mm256_extracti128_si256(hi, 1), 1);
                _mm256_storeu_si256(kwords.as_mut_ptr().add(cp * tp + tj0) as *mut __m256i, w0);
                _mm256_storeu_si256(kwords.as_mut_ptr().add(cp * tp + tj0 + 8) as *mut __m256i, w1);
                tj0 += 16;
            }
        }
    }
    // BF16 PV additionally needs even t_len (key pairs).
    let bf16_pv = bf16_use && t_len % 2 == 0;
    if bf16_pv {
        // vwords[p][c] = word(bf16(V[2p][c]), bf16(V[2p+1][c])) — same
        // convert+interleave as kwords, over c-chunks of 16.
        use std::arch::x86_64::*;
        let pairs = t_len / 2;
        for p in 0..pairs {
            let mut c0 = 0usize;
            while c0 + 16 <= hd {
                let a: __m256i = std::mem::transmute(
                    _mm512_cvtneps_pbh(_mm512_loadu_ps(v.as_ptr().add((2 * p) * hd + c0))));
                let b: __m256i = std::mem::transmute(
                    _mm512_cvtneps_pbh(_mm512_loadu_ps(v.as_ptr().add((2 * p + 1) * hd + c0))));
                let lo = _mm256_unpacklo_epi16(a, b);
                let hi = _mm256_unpackhi_epi16(a, b);
                let w0 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm256_castsi256_si128(lo)),
                    _mm256_castsi256_si128(hi), 1);
                let w1 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm256_extracti128_si256(lo, 1)),
                    _mm256_extracti128_si256(hi, 1), 1);
                _mm256_storeu_si256(vwords.as_mut_ptr().add(p * hd + c0) as *mut __m256i, w0);
                _mm256_storeu_si256(vwords.as_mut_ptr().add(p * hd + c0 + 8) as *mut __m256i, w1);
                c0 += 16;
            }
        }
    }
    let mut ti0 = 0usize;
    while ti0 < t_len {
        let mt = (t_len - ti0).min(8);
        let mut smax = [f32::NEG_INFINITY; 8];
        // QK + softmax in 4-row sub-blocks writing scores rows [off..off+sub].
        let mut off = 0usize;
        while off < mt {
            let sub = (mt - off).min(4);
            let (sc_sub, sm_sub) = (
                &mut scores[off * t_len..(off + 4) * t_len],
                &mut smax[off..off + 4],
            );
            if bf16_use {
                match sub {
                    4 => qk_block512_bf16_wide::<4>(qwords, kwords, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    3 => qk_block512_bf16_wide::<3>(qwords, kwords, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    2 => qk_block512_bf16_wide::<2>(qwords, kwords, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    _ => qk_block512_bf16_wide::<1>(qwords, kwords, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                }
            } else if t_len <= 80 {
                match sub {
                    4 => qk_block512_wide::<4>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    3 => qk_block512_wide::<3>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    2 => qk_block512_wide::<2>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    _ => qk_block512_wide::<1>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                }
            } else {
                match sub {
                    4 => qk_block512::<4>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    3 => qk_block512::<3>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    2 => qk_block512::<2>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                    _ => qk_block512::<1>(q, kpack, bias, t_len, hd, tp, scale, ti0 + off, sc_sub, sm_sub),
                }
            }
            off += sub;
        }
        let mut inv = [0.0f32; 8];
        for r in 0..mt {
            let row_scores = &mut scores[r * t_len..(r + 1) * t_len];
            if let Some(ref mut t) = tap {
                accumulate_attn_skip_row(row_scores, ti0 + r, t);
            }
            let sum = softmax_exp512(row_scores, smax[r]);
            inv[r] = 1.0 / sum;
        }
        if bf16_pv {
            // Vectorized swords build: scaled scores -> bf16 pairs per row
            // (16 scores = 8 pair-words per chunk; masked tail for t_len%16).
            use std::arch::x86_64::*;
            let pairs = t_len / 2;
            for r in 0..mt {
                let inv_v = _mm512_set1_ps(inv[r]);
                let srow = &scores[r * t_len..(r + 1) * t_len];
                let mut tj0 = 0usize;
                while tj0 + 16 <= t_len {
                    let v = _mm512_mul_ps(_mm512_loadu_ps(srow.as_ptr().add(tj0)), inv_v);
                    let w: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(v));
                    _mm256_storeu_si256(
                        swords.as_mut_ptr().add(r * pairs + tj0 / 2) as *mut __m256i, w);
                    tj0 += 16;
                }
                if tj0 < t_len {
                    let rem = t_len - tj0;
                    let mask: __mmask16 = ((1u32 << rem) - 1) as u16;
                    let v = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, srow.as_ptr().add(tj0)), inv_v);
                    let w: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(v));
                    debug_assert_eq!(rem % 2, 0);
                    let wmask: __mmask8 = ((1u32 << (rem / 2)) - 1) as u8;
                    _mm256_mask_storeu_epi32(
                        swords.as_mut_ptr().add(r * pairs + tj0 / 2) as *mut i32, wmask, w);
                }
            }
            match mt {
                8 => pv_block512_bf16::<8>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                7 => pv_block512_bf16::<7>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                6 => pv_block512_bf16::<6>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                5 => pv_block512_bf16::<5>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                4 => pv_block512_bf16::<4>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                3 => pv_block512_bf16::<3>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                2 => pv_block512_bf16::<2>(vwords, swords, pairs, t_len, hd, d, ti0, out),
                _ => pv_block512_bf16::<1>(vwords, swords, pairs, t_len, hd, d, ti0, out),
            }
        } else {
            match mt {
                8 => pv_block512::<8>(v, scores, &inv, t_len, hd, d, ti0, out),
                7 => pv_block512::<7>(v, scores, &inv, t_len, hd, d, ti0, out),
                6 => pv_block512::<6>(v, scores, &inv, t_len, hd, d, ti0, out),
                5 => pv_block512::<5>(v, scores, &inv, t_len, hd, d, ti0, out),
                4 => pv_block512::<4>(v, scores, &inv, t_len, hd, d, ti0, out),
                3 => pv_block512::<3>(v, scores, &inv, t_len, hd, d, ti0, out),
                2 => pv_block512::<2>(v, scores, &inv, t_len, hd, d, ti0, out),
                _ => pv_block512::<1>(v, scores, &inv, t_len, hd, d, ti0, out),
            }
        }
        ti0 += mt;
    }
}

/// `C[m, n] = A[m, k] @ Bt[k, n] (+ bias[n])` with AVX512 FMA, lanes over
/// n. For small-k matmuls (GAB templates, k=16) this avoids the per-output
/// horizontal reductions of the k-vector kernel. Caller guarantees the
/// CPU has AVX512F (checked at the call site).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn matmul_tn512(
    a: &[f32], bt: &[f32], bt_stride: usize, bias: Option<&[f32]>, c: &mut [f32],
    m: usize, n: usize, k: usize, parallel: bool,
) {
    let run_rows = |m0: usize, m_cnt: usize, c_slice: &mut [f32]| {
        let mut mi = 0usize;
        while mi < m_cnt {
            if mi + 4 <= m_cnt {
                matmul_tn_tile512::<4>(a, bt, bt_stride, bias, c_slice, m0 + mi, mi, n, k);
                mi += 4;
            } else if mi + 2 <= m_cnt {
                matmul_tn_tile512::<2>(a, bt, bt_stride, bias, c_slice, m0 + mi, mi, n, k);
                mi += 2;
            } else {
                matmul_tn_tile512::<1>(a, bt, bt_stride, bias, c_slice, m0 + mi, mi, n, k);
                mi += 1;
            }
        }
    };
    if parallel && m >= 16 && n >= 128 {
        let chunk_rows = 8usize;
        c.par_chunks_mut(chunk_rows * n).enumerate().for_each(|(ci, c_chunk)| {
            run_rows(ci * chunk_rows, c_chunk.len() / n, c_chunk);
        });
    } else {
        run_rows(0, m, c);
    }
}

/// One block of `MR` rows x all columns for `matmul_tn512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn matmul_tn_tile512<const MR: usize>(
    a: &[f32], bt: &[f32], bt_stride: usize, bias: Option<&[f32]>, c: &mut [f32],
    a_row0: usize, c_row0: usize, n: usize, k: usize,
) {
    use std::arch::x86_64::*;
    let mut ni = 0usize;
    while ni < n {
        let rem = n - ni;
        let mask: __mmask16 = if rem >= 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
        let mut acc = [_mm512_setzero_ps(); MR];
        for kk in 0..k {
            let bv = if rem >= 16 {
                _mm512_loadu_ps(bt.as_ptr().add(kk * bt_stride + ni))
            } else {
                _mm512_maskz_loadu_ps(mask, bt.as_ptr().add(kk * bt_stride + ni))
            };
            for r in 0..MR {
                let av = _mm512_set1_ps(*a.get_unchecked((a_row0 + r) * k + kk));
                acc[r] = _mm512_fmadd_ps(av, bv, acc[r]);
            }
        }
        let bias_v = match bias {
            Some(bs) if rem >= 16 => _mm512_loadu_ps(bs.as_ptr().add(ni)),
            Some(bs) => _mm512_maskz_loadu_ps(mask, bs.as_ptr().add(ni)),
            None => _mm512_setzero_ps(),
        };
        for r in 0..MR {
            let out_v = _mm512_add_ps(acc[r], bias_v);
            _mm512_mask_storeu_ps(c.as_mut_ptr().add((c_row0 + r) * n + ni), mask, out_v);
        }
        ni += 16;
    }
}

/// Matrix multiply `C[m, n] = A[m, k] @ B[n, k].T (+ bias[n])`.
fn matmul_nt(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    matmul_nt_ex(a, b, bias, c, m, n, k, rayon::current_num_threads() > 1);
}

fn matmul_nt_ex(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    parallel: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let fast = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;

    let run_rows = |m0: usize, m_cnt: usize, c_slice: &mut [f32]| {
        if fast {
            #[cfg(target_arch = "x86_64")]
            unsafe { matmul_nt_avx2(&a[m0 * k..], b, bias, c_slice, m_cnt, n, k) }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("matmul_nt_avx2 is x86_64-only; fast is false elsewhere")
        } else {
            matmul_nt_scalar(&a[m0 * k..], b, bias, c_slice, m_cnt, n, k)
        }
    };

    if parallel && m >= 16 && n >= 128 {
        let chunk_rows = 8usize;
        c.par_chunks_mut(chunk_rows * n)
            .enumerate()
            .for_each(|(ci, c_chunk)| {
                let m0 = ci * chunk_rows;
                let m_cnt = c_chunk.len() / n;
                run_rows(m0, m_cnt, c_chunk);
            });
    } else {
        run_rows(0, m, c);
    }
}

/// Block Linear dispatch: INT8 VNNI when allowed+supported, else fp32 AVX2.
#[allow(clippy::too_many_arguments)]
fn matmul_block(
    a: &[f32],
    w: &[f32],
    q: &QuantLinear,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    parallel: bool,
    use_int8: bool,
    aq: &mut [u8],
    ascales: &mut [f32],
) {
    if use_int8 && vnni_available() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            quantize_rows_avx512(a, m, k, q.k_pad, aq, ascales);
        }
        matmul_quant_ex(aq, ascales, q, c, m, n, k, parallel, None);
    } else {
        matmul_nt_ex(a, w, None, c, m, n, k, parallel);
    }
}

#[inline]
fn vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Per-token symmetric dynamic quantization into offset u8 (`q + 128`),
/// row stride `stride` (>= k, multiple of 4; padding bytes stay 128 = 0).
/// Only called when AVX512-VNNI was detected (implies F+BW). Conversion
/// rounds via MXCSR (nearest-even) rather than scalar `round()` (nearest-
/// away); the 1-ulp difference on exact ties is immaterial for INT8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_rows_avx512(
    a: &[f32], m: usize, k: usize, stride: usize, aq: &mut [u8], ascales: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(stride >= k && stride % 4 == 0);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let lo = _mm512_set1_epi32(-127);
    let hi = _mm512_set1_epi32(127);
    let off = _mm512_set1_epi32(128);
    for mi in 0..m {
        let row = &a[mi * k..(mi + 1) * k];
        let out = &mut aq[mi * stride..mi * stride + stride];
        let mut ki = 0usize;
        // absmax over 16-wide chunks + scalar tail
        let mut vacc = _mm512_setzero_ps();
        while ki + 16 <= k {
            let v = _mm512_loadu_ps(row.as_ptr().add(ki));
            let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            vacc = _mm512_max_ps(vacc, av);
            ki += 16;
        }
        let mut buf = [0.0f32; 16];
        _mm512_storeu_ps(buf.as_mut_ptr(), vacc);
        let mut absmax = buf.iter().fold(0.0f32, |acc, &v| acc.max(v));
        while ki < k {
            absmax = absmax.max(row[ki].abs());
            ki += 1;
        }
        let (scale, inv) = if absmax > 0.0 {
            let s = absmax / 127.0;
            (s, 1.0 / s)
        } else {
            (1.0, 1.0)
        };
        ascales[mi] = scale;
        let inv_v = _mm512_set1_ps(inv);
        let mut ki = 0usize;
        while ki + 16 <= k {
            let v = _mm512_loadu_ps(row.as_ptr().add(ki));
            let q = _mm512_cvtps_epi32(_mm512_mul_ps(v, inv_v));
            let q = _mm512_add_epi32(_mm512_min_epi32(_mm512_max_epi32(q, lo), hi), off);
            let packed = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(out.as_mut_ptr().add(ki) as *mut __m128i, packed);
            ki += 16;
        }
        while ki < k {
            out[ki] = ((row[ki] * inv).round().clamp(-127.0, 127.0) as i32 + 128) as u8;
            ki += 1;
        }
        out[k..].fill(128);
    }
}

fn matmul_quant_ex(
    aq: &[u8], ascales: &[f32], q: &QuantLinear, c: &mut [f32], m: usize, n: usize, k: usize,
    parallel: bool, bias: Option<&[f32]>,
) {
    debug_assert_eq!(q.n, n);
    debug_assert_eq!(q.k, k);
    #[cfg(target_arch = "x86_64")]
    {
        let run_rows = |m0: usize, m_cnt: usize, c_slice: &mut [f32]| {
            let a_sub = &aq[m0 * q.k_pad..(m0 + m_cnt) * q.k_pad];
            unsafe { matmul_quant_avx512(a_sub, &ascales[m0..m0 + m_cnt], q, c_slice, m_cnt, n, bias) }
        };
        if parallel && m >= 16 && n >= 128 {
            let chunk_rows = 8usize;
            c.par_chunks_mut(chunk_rows * n).enumerate().for_each(|(ci, c_chunk)| {
                let m0 = ci * chunk_rows;
                run_rows(m0, c_chunk.len() / n, c_chunk);
            });
        } else {
            run_rows(0, m, c);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (aq, ascales, q, c, m, n, k, parallel, bias);
        unreachable!("INT8 kernel requires x86_64; dispatch falls back to fp32 elsewhere")
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn matmul_quant_avx512(
    aq: &[u8], ascales: &[f32], q: &QuantLinear, c: &mut [f32], m: usize, n: usize,
    bias: Option<&[f32]>,
) {
    let mut mi = 0usize;
    while mi < m {
        if mi + 8 <= m {
            matmul_quant_tile::<8>(aq, ascales, q, c, mi, n, bias);
            mi += 8;
        } else if mi + 4 <= m {
            matmul_quant_tile::<4>(aq, ascales, q, c, mi, n, bias);
            mi += 4;
        } else {
            matmul_quant_tile::<1>(aq, ascales, q, c, mi, n, bias);
            mi += 1;
        }
    }
}

/// One block of `MR` rows x all columns. Accumulator lanes are output
/// channels (16 per group); each `dpbusd` adds 4 k's for all 16 channels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn matmul_quant_tile<const MR: usize>(
    aq: &[u8], ascales: &[f32], q: &QuantLinear, c: &mut [f32], mi: usize, n: usize,
    bias: Option<&[f32]>,
) {
    use std::arch::x86_64::*;
    let ap = aq.as_ptr();
    let bp = q.packed.as_ptr();
    let kc_total = q.k_pad / 4;
    let mut ni = 0usize;
    while ni < n {
        let rem = n - ni;
        let mask: __mmask16 = if rem >= 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
        let mut acc = [_mm512_setzero_si512(); MR];
        for kc in 0..kc_total {
            let b = _mm512_loadu_si512(bp.add(((ni / 16) * kc_total + kc) * 64) as *const __m512i);
            for r in 0..MR {
                let a_bits = std::ptr::read_unaligned(ap.add((mi + r) * q.k_pad + kc * 4) as *const i32);
                let av = _mm512_set1_epi32(a_bits);
                acc[r] = _mm512_dpbusd_epi32(acc[r], av, b);
            }
        }
        let corr = _mm512_loadu_si512(q.corr.as_ptr().add(ni) as *const __m512i);
        let ws = _mm512_loadu_ps(q.scales.as_ptr().add(ni));
        let bias_v = match bias {
            Some(bs) if rem >= 16 => _mm512_loadu_ps(bs.as_ptr().add(ni)),
            Some(bs) => _mm512_maskz_loadu_ps(mask, bs.as_ptr().add(ni)),
            None => _mm512_setzero_ps(),
        };
        for r in 0..MR {
            let f = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r], corr)),
                _mm512_set1_ps(ascales[mi + r]),
            );
            let f = _mm512_mul_ps(f, ws);
            let f = if bias.is_some() { _mm512_add_ps(f, bias_v) } else { f };
            _mm512_mask_storeu_ps(c.as_mut_ptr().add((mi + r) * n + ni), mask, f);
        }
        ni += 16;
    }
}

fn matmul_nt_scalar(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for mi in 0..m {
        let ar = &a[mi * k..(mi + 1) * k];
        for ni in 0..n {
            let br = &b[ni * k..(ni + 1) * k];
            let mut s = bias.map_or(0.0, |bs| bs[ni]);
            for ki in 0..k {
                s += ar[ki] * br[ki];
            }
            c[mi * n + ni] = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_nt_avx2(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut mi = 0usize;
    while mi + 4 <= m {
        let a0 = ap.add(mi * k);
        let a1 = a0.add(k);
        let a2 = a1.add(k);
        let a3 = a2.add(k);
        let mut ni = 0usize;
        while ni + 4 <= n {
            let b0 = bp.add(ni * k);
            let b1 = b0.add(k);
            let b2 = b1.add(k);
            let b3 = b2.add(k);
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c22 = _mm256_setzero_ps();
            let mut c23 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut c32 = _mm256_setzero_ps();
            let mut c33 = _mm256_setzero_ps();
            let mut ki = 0usize;
            while ki + 8 <= k {
                let va0 = _mm256_loadu_ps(a0.add(ki));
                let va1 = _mm256_loadu_ps(a1.add(ki));
                let va2 = _mm256_loadu_ps(a2.add(ki));
                let va3 = _mm256_loadu_ps(a3.add(ki));
                let vb0 = _mm256_loadu_ps(b0.add(ki));
                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c10 = _mm256_fmadd_ps(va1, vb0, c10);
                c20 = _mm256_fmadd_ps(va2, vb0, c20);
                c30 = _mm256_fmadd_ps(va3, vb0, c30);
                let vb1 = _mm256_loadu_ps(b1.add(ki));
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c21 = _mm256_fmadd_ps(va2, vb1, c21);
                c31 = _mm256_fmadd_ps(va3, vb1, c31);
                let vb2 = _mm256_loadu_ps(b2.add(ki));
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);
                c22 = _mm256_fmadd_ps(va2, vb2, c22);
                c32 = _mm256_fmadd_ps(va3, vb2, c32);
                let vb3 = _mm256_loadu_ps(b3.add(ki));
                c03 = _mm256_fmadd_ps(va0, vb3, c03);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);
                c23 = _mm256_fmadd_ps(va2, vb3, c23);
                c33 = _mm256_fmadd_ps(va3, vb3, c33);
                ki += 8;
            }
            let mut s00 = hsum_avx2(c00); let mut s01 = hsum_avx2(c01);
            let mut s02 = hsum_avx2(c02); let mut s03 = hsum_avx2(c03);
            let mut s10 = hsum_avx2(c10); let mut s11 = hsum_avx2(c11);
            let mut s12 = hsum_avx2(c12); let mut s13 = hsum_avx2(c13);
            let mut s20 = hsum_avx2(c20); let mut s21 = hsum_avx2(c21);
            let mut s22 = hsum_avx2(c22); let mut s23 = hsum_avx2(c23);
            let mut s30 = hsum_avx2(c30); let mut s31 = hsum_avx2(c31);
            let mut s32 = hsum_avx2(c32); let mut s33 = hsum_avx2(c33);
            while ki < k {
                let x0 = *a0.add(ki); let x1 = *a1.add(ki);
                let x2 = *a2.add(ki); let x3 = *a3.add(ki);
                let y0 = *b0.add(ki); let y1 = *b1.add(ki);
                let y2 = *b2.add(ki); let y3 = *b3.add(ki);
                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
                ki += 1;
            }
            let (bi0, bi1, bi2, bi3) = match bias {
                Some(bs) => (*bs.get_unchecked(ni), *bs.get_unchecked(ni + 1),
                             *bs.get_unchecked(ni + 2), *bs.get_unchecked(ni + 3)),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            *cp.add(mi * n + ni) = s00 + bi0;
            *cp.add(mi * n + ni + 1) = s01 + bi1;
            *cp.add(mi * n + ni + 2) = s02 + bi2;
            *cp.add(mi * n + ni + 3) = s03 + bi3;
            *cp.add((mi + 1) * n + ni) = s10 + bi0;
            *cp.add((mi + 1) * n + ni + 1) = s11 + bi1;
            *cp.add((mi + 1) * n + ni + 2) = s12 + bi2;
            *cp.add((mi + 1) * n + ni + 3) = s13 + bi3;
            *cp.add((mi + 2) * n + ni) = s20 + bi0;
            *cp.add((mi + 2) * n + ni + 1) = s21 + bi1;
            *cp.add((mi + 2) * n + ni + 2) = s22 + bi2;
            *cp.add((mi + 2) * n + ni + 3) = s23 + bi3;
            *cp.add((mi + 3) * n + ni) = s30 + bi0;
            *cp.add((mi + 3) * n + ni + 1) = s31 + bi1;
            *cp.add((mi + 3) * n + ni + 2) = s32 + bi2;
            *cp.add((mi + 3) * n + ni + 3) = s33 + bi3;
            ni += 4;
        }
        while ni < n {
            let br = std::slice::from_raw_parts(bp.add(ni * k), k);
            let bi = bias.map_or(0.0, |bs| *bs.get_unchecked(ni));
            for r in 0..4 {
                let ar = std::slice::from_raw_parts(ap.add((mi + r) * k), k);
                *cp.add((mi + r) * n + ni) = dot_avx2(ar, br) + bi;
            }
            ni += 1;
        }
        mi += 4;
    }
    while mi < m {
        let ar = std::slice::from_raw_parts(ap.add(mi * k), k);
        for ni in 0..n {
            let br = std::slice::from_raw_parts(bp.add(ni * k), k);
            let bi = bias.map_or(0.0, |bs| *bs.get_unchecked(ni));
            *cp.add(mi * n + ni) = dot_avx2(ar, br) + bi;
        }
        mi += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_avx2_matches_scalar() {
        let (m, n, k) = (17, 19, 29);
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i * 11) % 17) as f32 * 0.1 - 0.8).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.05).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_fast = vec![0.0f32; m * n];
        matmul_nt_scalar(&a, &b, Some(&bias), &mut c_ref, m, n, k);
        matmul_nt(&a, &b, Some(&bias), &mut c_fast, m, n, k);
        for (x, y) in c_ref.iter().zip(c_fast.iter()) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    #[test]
    fn encode_startpos_and_black_flip() {
        let b = Board::default();
        let (toks, c, ep, flip) = encode_board(&b);
        assert!(!flip);
        assert_eq!(c, 15);
        assert_eq!(ep, 0);
        assert_eq!(toks[0], 4);   // a1 = own Rook
        assert_eq!(toks[4], 6);   // e1 = own King
        assert_eq!(toks[8], 1);   // a2 = own Pawn
        assert_eq!(toks[60], 12); // e8 = opp King

        // After 1.e4, Black is stm with ep on file e (5).
        let b2: Board = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
            .parse().unwrap();
        let (toks2, c2, ep2, flip2) = encode_board(&b2);
        assert!(flip2);
        assert_eq!(c2, 15);
        assert_eq!(ep2, 5);
        assert_eq!(toks2[4], 6); // Black's own king e8 mirrored to e1 (sq 4)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp512_matches_libm() {
        if !avx512f_available() {
            return;
        }
        let mut maxrel = 0.0f32;
        for i in -8000..=8000 {
            let x = i as f32 * 0.01;
            let mut out = [0.0f32; 16];
            unsafe {
                let v = exp512(std::arch::x86_64::_mm512_set1_ps(x));
                std::arch::x86_64::_mm512_storeu_ps(out.as_mut_ptr(), v);
            }
            let want = x.exp();
            maxrel = maxrel.max(((out[0] - want) / want).abs());
        }
        assert!(maxrel < 2e-5, "exp512 max rel err {maxrel:e}");
        // SwiGLU512 vs scalar formula on a 37-wide (tail) row.
        let (g, u): (Vec<f32>, Vec<f32>) = (0..37).map(|i| (i as f32 * 0.37 - 6.0, i as f32 * 0.11 - 2.0)).unzip();
        let mut dst = vec![0.0f32; 37];
        unsafe { swiglu512(&g, &u, &mut dst) };
        for i in 0..37 {
            let want = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
            assert!((dst[i] - want).abs() < 1e-5 * (1.0 + want.abs()), "swiglu [{i}]: {} vs {want}", dst[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmul_tn512_matches_scalar() {
        if !avx512f_available() {
            return;
        }
        for &(m, n, k) in &[(5usize, 37usize, 16usize), (6, 4096, 16), (1, 16, 3), (9, 31, 192), (4, 64, 1)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 11) as f32 * 0.13 - 0.7).collect();
            let b: Vec<f32> = (0..n * k).map(|i| ((i * 13) % 17) as f32 * 0.09 - 0.8).collect();
            let mut bt = vec![0.0f32; k * n];
            for ni in 0..n {
                for ki in 0..k {
                    bt[ki * n + ni] = b[ni * k + ki];
                }
            }
            let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.03).collect();
            let mut c_ref = vec![0.0f32; m * n];
            matmul_nt_scalar(&a, &b, Some(&bias), &mut c_ref, m, n, k);
            for parallel in [false, true] {
                let mut c = vec![0.0f32; m * n];
                unsafe { matmul_tn512(&a, &bt, n, Some(&bias), &mut c, m, n, k, parallel) };
                for (x, y) in c.iter().zip(c_ref.iter()) {
                    assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "tn512 m={m} n={n} k={k} par={parallel}: {x} vs {y}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attn_head_avx512_matches_scalar() {
        if !avx512f_available() {
            return;
        }
        // Exact-parity test: force the fp32 QK kernel (BF16 path has its
        // own loose-tolerance test below).
        FORCE_NO_BF16.with(|f| f.set(true));
        for &(t_len, hd) in &[(68usize, 32usize), (13, 20), (1, 16), (37, 48)] {
            let d = hd * 2;
            let mk = |seed: usize, n: usize| -> Vec<f32> {
                (0..n).map(|i| (((i * 11 + seed * 7) % 13) as f32) * 0.09 - 0.55).collect()
            };
            let (q, k, v) = (mk(1, t_len * hd), mk(2, t_len * hd), mk(3, t_len * hd));
            let bias: Vec<f32> = (0..SQ * SQ).map(|i| ((i * 3) % 7) as f32 * 0.05 - 0.15).collect();
            let scale = (hd as f32).powf(-0.5);
            for use_bias in [true, false] {
                // Scalar reference (libm exp, bias per `use_bias`).
                let mut want = vec![0.0f32; t_len * d];
                let mut sc = vec![0.0f32; t_len];
                for ti in 0..t_len {
                    let mut smax = f32::NEG_INFINITY;
                    for tj in 0..t_len {
                        let mut s = dot_scalar(&q[ti * hd..(ti + 1) * hd], &k[tj * hd..(tj + 1) * hd]) * scale;
                        if use_bias && ti < SQ && tj < SQ {
                            s += bias[ti * SQ + tj];
                        }
                        sc[tj] = s;
                        smax = smax.max(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut sc {
                        *s = (*s - smax).exp();
                        sum += *s;
                    }
                    for tj in 0..t_len {
                        let p = sc[tj] / sum;
                        for c in 0..hd {
                            want[ti * d + c] += p * v[tj * hd + c];
                        }
                    }
                }
                let mut got = vec![0.0f32; t_len * d];
                let mut kpack = vec![0.0f32; t_len.next_multiple_of(16) * hd];
                let mut qwords = vec![0u32; t_len * (hd / 2).max(1)];
                let mut kwords = vec![0u32; (hd / 2).max(1) * t_len.next_multiple_of(16)];
                let mut vwords = vec![0u32; (t_len / 2).max(1) * hd];
                let mut swords = vec![0u32; 8 * (t_len / 2).max(1)];
                let mut scores = vec![0.0f32; 8 * t_len];
                unsafe {
                    attn_head_avx512(&q, &k, &v, if use_bias { &bias } else { &[] },
                                     t_len, hd, d, scale, &mut scores, &mut got, &mut kpack,
                                     &mut qwords, &mut kwords, &mut vwords, &mut swords, None);
                }
                for ti in 0..t_len {
                    for c in 0..hd {
                        let (g2, w2) = (got[ti * d + c], want[ti * d + c]);
                        assert!((g2 - w2).abs() < 1e-4 * (1.0 + w2.abs()),
                            "attn t={t_len} hd={hd} bias={use_bias} [{ti},{c}]: {g2} vs {w2}");
                    }
                }
            }
        }
        FORCE_NO_BF16.with(|f| f.set(false));
    }

    /// BF16 QK path: loose tolerance vs scalar fp32 reference (bf16 rounding
    /// is ~0.4% per element; attention outputs must stay within a few %).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attn_head_bf16_close_to_scalar() {
        if !avx512f_available() || !avx512bf16_available() {
            return;
        }
        FORCE_NO_BF16.with(|f| f.set(false));
        let (t_len, hd) = (68usize, 16usize);
        let d = hd * 2;
        let mk = |seed: usize, n: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 11 + seed * 7) % 13) as f32) * 0.09 - 0.55).collect()
        };
        // q/k scaled ×3 so the softmax is sharp and score errors visible
        // (near-uniform softmax would hide pairing bugs).
        let (q, k, v) = (
            mk(1, t_len * hd).iter().map(|x| x * 3.0).collect::<Vec<f32>>(),
            mk(2, t_len * hd).iter().map(|x| x * 3.0).collect::<Vec<f32>>(),
            mk(3, t_len * hd),
        );
        let bias: Vec<f32> = (0..SQ * SQ).map(|i| ((i * 3) % 7) as f32 * 0.05 - 0.15).collect();
        let scale = (hd as f32).powf(-0.5);
        let mut want = vec![0.0f32; t_len * d];
        let mut sc = vec![0.0f32; t_len];
        for ti in 0..t_len {
            let mut smax = f32::NEG_INFINITY;
            for tj in 0..t_len {
                let mut s = dot_scalar(&q[ti * hd..(ti + 1) * hd], &k[tj * hd..(tj + 1) * hd]) * scale;
                if ti < SQ && tj < SQ {
                    s += bias[ti * SQ + tj];
                }
                sc[tj] = s;
                smax = smax.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut sc {
                *s = (*s - smax).exp();
                sum += *s;
            }
            for tj in 0..t_len {
                let p = sc[tj] / sum;
                for c in 0..hd {
                    want[ti * d + c] += p * v[tj * hd + c];
                }
            }
        }
        let mut got = vec![0.0f32; t_len * d];
        let mut kpack = vec![0.0f32; t_len.next_multiple_of(16) * hd];
        let mut qwords = vec![0u32; t_len * (hd / 2)];
        let mut kwords = vec![0u32; (hd / 2) * t_len.next_multiple_of(16)];
        let mut vwords = vec![0u32; (t_len / 2) * hd];
        let mut swords = vec![0u32; 8 * (t_len / 2)];
        let mut scores = vec![0.0f32; 8 * t_len];
        unsafe {
            attn_head_avx512(&q, &k, &v, &bias, t_len, hd, d, scale,
                             &mut scores, &mut got, &mut kpack, &mut qwords, &mut kwords,
                             &mut vwords, &mut swords, None);
        }
        let mut maxdiff = 0.0f32;
        for (g2, w2) in got.iter().zip(want.iter()) {
            maxdiff = maxdiff.max((g2 - w2).abs() / (1.0 + w2.abs()));
        }
        // Synthetic uniform inputs + sharpish softmax amplify bf16 rounding
        // to ~5%; a lane-pairing bug would be ~100%. Guard is for gross
        // errors only — real-net drift is gated on puzzle suites.
        assert!(maxdiff < 0.08, "bf16 attn max rel diff {maxdiff}");
    }

    fn pawn1_test_file(tag: &str, tensors: &[(&str, &[usize], &[f32])]) -> String {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"PAWN1");
        b.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, dims, data) in tensors {
            b.push(name.len() as u8);
            b.extend_from_slice(name.as_bytes());
            b.push(dims.len() as u8);
            for d in *dims {
                b.extend_from_slice(&(*d as u32).to_le_bytes());
            }
            for v in *data {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        let path = std::env::temp_dir().join(format!("linn-loader-test-{tag}-{}.bin", std::process::id()));
        std::fs::write(&path, b).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// Bug 8: wrong tensor shapes must return Err naming the tensor,
    /// not panic in load/forward.
    #[test]
    fn loader_rejects_bad_square_dims() {
        let piece = vec![0.0f32; 13 * 4];
        let square = vec![0.0f32; 63 * 4]; // want [64,4]
        let path = pawn1_test_file("badsquare", &[
            ("piece.weight", &[13, 4], &piece),
            ("square", &[63, 4], &square),
        ]);
        let err = Model::load(&path).err().expect("must reject bad square dims");
        assert!(err.contains("square"), "error should name the tensor: {err}");
    }

    /// Re-audit L5: a flatten value head with value_dim == 0 is
    /// degenerate (zero-width activations) and must be rejected, not
    /// silently loaded. Full minimal-shape file so validation reaches
    /// the v1.weight check.
    #[test]
    fn loader_rejects_zero_value_dim() {
        let z = |n: usize| vec![0.0f32; n];
        let owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("piece.weight".into(), vec![13, 4], z(52)),
            ("square".into(), vec![64, 4], z(256)),
            ("castle.weight".into(), vec![16, 4], z(64)),
            ("ep.weight".into(), vec![9, 4], z(36)),
            ("blocks.0.n1.weight".into(), vec![4], z(4)),
            ("blocks.0.n2.weight".into(), vec![4], z(4)),
            ("blocks.0.qn.weight".into(), vec![2], z(2)),
            ("blocks.0.kn.weight".into(), vec![2], z(2)),
            ("blocks.0.qkv.weight".into(), vec![12, 4], z(48)),
            ("blocks.0.proj.weight".into(), vec![4, 4], z(16)),
            ("blocks.0.up.weight".into(), vec![4, 4], z(16)),
            ("blocks.0.down.weight".into(), vec![4, 2], z(8)),
            ("norm.weight".into(), vec![4], z(4)),
            ("pq.weight".into(), vec![2, 4], z(8)),
            ("pq.bias".into(), vec![2], z(2)),
            ("pk.weight".into(), vec![2, 4], z(8)),
            ("pk.bias".into(), vec![2], z(2)),
            ("v1.weight".into(), vec![0, 4], z(0)),
            ("v1.bias".into(), vec![0], z(0)),
            ("v2.weight".into(), vec![64, 0], z(0)),
            ("v2.bias".into(), vec![64], z(64)),
            ("v3.weight".into(), vec![1, 64], z(64)),
            ("v3.bias".into(), vec![1], z(1)),
        ];
        let tensors: Vec<(&str, &[usize], &[f32])> = owned.iter()
            .map(|(n, d, data)| (n.as_str(), d.as_slice(), data.as_slice()))
            .collect();
        let path = pawn1_test_file("zerovalue", &tensors);
        let err = Model::load(&path).err().expect("must reject value_dim == 0");
        assert!(err.contains("v1.weight"), "error should name v1.weight: {err}");
    }

    /// Bug 8: overflowing dims must return Err (checked arithmetic), not
    /// wrap/panic.
    #[test]
    fn loader_rejects_overflow_dims() {
        let piece = vec![0.0f32; 13 * 4];
        let path = pawn1_test_file("overflow", &[
            ("piece.weight", &[13, 4], &piece),
            ("square", &[u32::MAX as usize, u32::MAX as usize], &[]),
        ]);
        let err = Model::load(&path).err().expect("must reject overflowing dims");
        assert!(err.contains("overflow"), "expected overflow error: {err}");
    }

    /// Bug 8: truncated files return Err (checked offset arithmetic).
    #[test]
    fn loader_rejects_truncated_file() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let bytes = std::fs::read(p).unwrap();
        let path = std::env::temp_dir()
            .join(format!("linn-loader-test-trunc-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes[..1000]).unwrap();
        assert!(Model::load(&path.to_string_lossy()).is_err());
    }

    /// Regression (Bug 2): the inline scalar attention fallback summed the
    /// whole 8*t_len `scores` scratch instead of the first t_len entries,
    /// folding stale exponentials into every softmax denominator — silently
    /// corrupting evals on CPUs without AVX-512F. Force the scalar path via
    /// FORCE_NO_AVX512 and require full-forward parity with the AVX-512 path.
    #[test]
    fn scalar_forward_matches_avx512_forward() {
        if !avx512f_available() {
            return; // scalar path is the native path here; nothing to compare
        }
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let net = match Model::load(p).unwrap() {
            Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20",
        ] {
            let board: Board = fen.parse().unwrap();
            FORCE_NO_AVX512.with(|f| f.set(false));
            let want = net.forward_raw(&board);
            FORCE_NO_AVX512.with(|f| f.set(true));
            let got = net.forward_raw(&board);
            FORCE_NO_AVX512.with(|f| f.set(false));
            // Thresholds sit ~100x below the Bug-2 corruption signature
            // (pre-fix: wp diff ~0.13, pq/pk mean|diff| ~1.6, max ~14;
            // post-fix residuals are kernel summation-order noise amplified
            // through 8 layers: wp ~1e-3, mean|diff| ~0.02).
            assert!((got.wp - want.wp).abs() < 1e-2,
                "scalar vs AVX512 wp differ on {fen}: {} vs {}", got.wp, want.wp);
            let (mut mx, mut sum, mut n) = (0.0f32, 0.0f32, 0usize);
            for (x, y) in got.pq.iter().zip(want.pq.iter()).chain(got.pk.iter().zip(want.pk.iter())) {
                mx = mx.max((x - y).abs());
                sum += (x - y).abs();
                n += 1;
            }
            let mean = sum / n as f32;
            assert!(mean < 0.2 && mx < 1.0,
                "scalar vs AVX512 policy rows differ on {fen}: mean|diff|={mean} max={mx}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmul_int8_matches_scalar_int8() {
        if !vnni_available() {
            return;
        }
        for (seed, &(m, n, k)) in [(1usize, 1usize, 1usize), (3, 5, 7), (17, 19, 29), (68, 130, 192), (9, 16, 4)]
            .iter().enumerate()
        {
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 7 + seed * 31) % 13) as f32) * 0.13 - 0.8).collect();
            let mut w: Vec<f32> = (0..n * k).map(|i| (((i * 11 + seed * 17) % 17) as f32) * 0.07 - 0.55).collect();
            if seed == 1 {
                // zero activation row + zero weight row exercise absmax==0 paths
                for v in &mut w[..k] { *v = 0.0; }
            }
            let q = QuantLinear::from_fp32(&w, n, k);
            let mut aq = vec![128u8; m * q.k_pad];
            let mut ascales = vec![0.0f32; m];
            let mut a2 = a.clone();
            if seed == 1 {
                for v in &mut a2[..k] { *v = 0.0; }
            }
            unsafe { quantize_rows_avx512(&a2, m, k, q.k_pad, &mut aq, &mut ascales) };
            let mut c_fast = vec![0.0f32; m * n];
            matmul_quant_ex(&aq, &ascales, &q, &mut c_fast, m, n, k, false, None);
            // Scalar INT8 reference straight from the packed layout.
            let kc = q.k_pad / 4;
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0i32;
                    for ki in 0..k {
                        let qw = q.packed[((ni / 16) * kc + ki / 4) * 64 + (ni % 16) * 4 + ki % 4] as i32;
                        let qa = aq[mi * q.k_pad + ki] as i32 - 128;
                        acc += qa * qw;
                    }
                    let want = acc as f32 * ascales[mi] * q.scales[ni];
                    let got = c_fast[mi * n + ni];
                    assert!((got - want).abs() < 1e-4 * (1.0 + want.abs()),
                        "shape m={m} n={n} k={k} [{mi},{ni}]: {got} vs {want}");
                }
            }
            // Bias epilogue: same kernel + bias[n] must shift every row by bias.
            let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.11 - 0.7).collect();
            let mut c_bias = vec![0.0f32; m * n];
            matmul_quant_ex(&aq, &ascales, &q, &mut c_bias, m, n, k, false, Some(&bias));
            for mi in 0..m {
                for ni in 0..n {
                    let want = c_fast[mi * n + ni] + bias[ni];
                    let got = c_bias[mi * n + ni];
                    assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()),
                        "bias shape m={m} n={n} k={k} [{mi},{ni}]: {got} vs {want}");
                }
            }
            // Quantized result must also track the fp32 matmul.
            let mut c_ref = vec![0.0f32; m * n];
            matmul_nt_scalar(&a2, &w, None, &mut c_ref, m, n, k);
            let (mut mx, mut ss) = (0.0f32, 0.0f32);
            for (x, y) in c_fast.iter().zip(c_ref.iter()) {
                mx = mx.max((x - y).abs());
                ss += (x - y) * (x - y);
            }
            let rmse = (ss / (m * n) as f32).sqrt();
            let scale_ref = c_ref.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            assert!(rmse < 0.05 * (1.0 + scale_ref), "shape m={m} n={n} k={k} rmse={rmse} max={mx} scale={scale_ref}");
        }
    }

    #[test]
    fn int8_full_net_parity_if_present() {
        if !vnni_available() {
            return;
        }
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let m_int8 = match Model::load(p).unwrap() {
            Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let mut m_fp = m_int8.clone();
        m_fp.use_int8 = false;
        let boards: Vec<Board> = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqk2r/ppp2ppp/2n2n2/2bpp3/8/3P1NP1/PPP1PPBP/RNBQK2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ]
        .iter().map(|s| s.parse().unwrap()).collect();
        for b in &boards {
            let mut legal = Vec::new();
            b.generate_moves(|pm| { legal.extend(pm); false });
            let fi = m_int8.forward_raw(b);
            let ff = m_fp.forward_raw(b);
            assert_eq!(fi.flip, ff.flip);
            let (wp_d, val_d) = ((fi.wp - ff.wp).abs(), (fi.val_logit - ff.val_logit).abs());
            let li = m_int8.legal_logits(&fi, b, &legal);
            let lf = m_fp.legal_logits(&ff, b, &legal);
            let mut ss = 0.0f64;
            let mut cnt = 0usize;
            for (x, y) in li.iter().zip(lf.iter()) {
                if *y > -1e8 {
                    ss += ((x - y) as f64).powi(2);
                    cnt += 1;
                }
            }
            let rmse = (ss / cnt.max(1) as f64).sqrt();
            let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            println!("parity {b}: wp_d={wp_d:.5} val_d={val_d:.4} legal_rmse={rmse:.4}");
            assert!(wp_d < 0.01, "wp diff {wp_d}");
            assert!(val_d < 0.05 + 0.05 * ff.val_logit.abs(), "val_logit diff {val_d} (fp {})", ff.val_logit);
            assert!(rmse < 0.25, "legal logit rmse {rmse}");
            assert_eq!(top(&li), top(&lf), "legal top1 disagrees on {b}");
        }
    }

    #[test]
    fn trackb_bin_parity_if_present() {
        // Verify load + gather == forward_4096 on the champion net.
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let m = match Model::load(p).unwrap() {
            Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        assert_eq!(m.dim, 192);
        assert_eq!(m.layers, 8);
        assert_eq!(m.n_think, 4);

        let b: Board = "r1bqk2r/ppp2ppp/2n2n2/2bpp3/8/3P1NP1/PPP1PPBP/RNBQK2R w KQkq - 0 1"
            .parse().unwrap();
        let mut legal = Vec::new();
        b.generate_moves(|pm| { legal.extend(pm); false });
        let fwd = m.forward_raw(&b);
        let gathered = m.legal_logits(&fwd, &b, &legal);
        let (pol, val) = m.forward_4096(&b);
        assert!((val - fwd.val_logit).abs() < 1e-5);
        for (mv, g) in legal.iter().zip(gathered.iter()) {
            let (f, t, pr) = net::move_slots(fwd.flip, &b, mv);
            if pr == 1 || pr == 2 || pr == 3 {
                assert!(*g <= -1e8);
            } else {
                assert!((*g - pol[f * 64 + t]).abs() < 1e-4, "{mv}: {g} vs {}", pol[f * 64 + t]);
            }
        }
    }

    #[test]
    fn batch_matches_single_board() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lily_v2.bin");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let m = match Model::load(p).unwrap() {
            Model::Pawn(pn) => pn,
            _ => panic!("expected PAWN model"),
        };
        let boards: Vec<Board> = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        ]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();

        let singles: Vec<PawnForward> = boards.iter().map(|b| m.forward_raw(b)).collect();
        for batch in [m.forward_batch_seq(&boards), m.forward_batch_par(&boards)] {
            assert_eq!(batch.len(), singles.len());
            for (i, (got, want)) in batch.iter().zip(singles.iter()).enumerate() {
                assert_eq!(got.flip, want.flip, "board {i}");
                assert!((got.val_logit - want.val_logit).abs() < 1e-5, "board {i} val");
                for (a, b) in got.pq.iter().zip(want.pq.iter()) {
                    assert!((a - b).abs() < 1e-4, "board {i} pq");
                }
                for (a, b) in got.pk.iter().zip(want.pk.iter()) {
                    assert!((a - b).abs() < 1e-4, "board {i} pk");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attn_head_avx512_skip_center_and_parity() {
        if !avx512f_available() {
            return;
        }
        FORCE_NO_BF16.with(|f| f.set(true));
        let (t_len, hd) = (68usize, 16usize);
        let d = hd;
        let mk = |seed: usize, n: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 11 + seed * 7) % 13) as f32) * 0.09 - 0.55).collect()
        };
        let (q, k, v) = (mk(1, t_len * hd), mk(2, t_len * hd), mk(3, t_len * hd));
        let bias: Vec<f32> = (0..SQ * SQ).map(|i| ((i * 5) % 11) as f32 * 0.07 - 0.3).collect();
        let mut bias_shifted = bias.clone();
        for ti in 0..SQ {
            let row_const = (ti as f32 - 31.5) * 0.25;
            for tj in 0..SQ {
                bias_shifted[ti * SQ + tj] += row_const;
            }
        }
        let scale = (hd as f32).powf(-0.5);
        let run_skip = |b_slice: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut got = vec![0.0f32; t_len * d];
            let mut kpack = vec![0.0f32; t_len.next_multiple_of(16) * hd];
            let mut qwords = vec![0u32; t_len * (hd / 2)];
            let mut kwords = vec![0u32; (hd / 2) * t_len.next_multiple_of(16)];
            let mut vwords = vec![0u32; (t_len / 2) * hd];
            let mut swords = vec![0u32; 8 * (t_len / 2)];
            let mut scores = vec![0.0f32; 8 * t_len];
            let mut sp = vec![0.0f32; SQ * SQ];
            let mut sq = vec![0.0f32; SQ * SQ];
            let tap = Some(AttnSkipTap {
                w_pol_fwd: 0.7,
                w_pol_rev: -0.4,
                w_q_fwd: 0.3,
                w_q_rev: 0.9,
                skip_pol: Some(&mut sp),
                skip_q: Some(&mut sq),
            });
            unsafe {
                attn_head_avx512(
                    &q, &k, &v, b_slice, t_len, hd, d, scale,
                    &mut scores, &mut got, &mut kpack, &mut qwords, &mut kwords,
                    &mut vwords, &mut swords, tap,
                );
            }
            (sp, sq)
        };
        let (sp1, sq1) = run_skip(&bias);
        let (sp2, sq2) = run_skip(&bias_shifted);
        // Scalar reference (center BEFORE transpose)
        let mut sp_ref = vec![0.0f32; SQ * SQ];
        let mut sq_ref = vec![0.0f32; SQ * SQ];
        for ti in 0..SQ {
            let mut row = vec![0.0f32; SQ];
            let mut sum = 0.0f32;
            for tj in 0..SQ {
                let s = dot_scalar(&q[ti * hd..(ti + 1) * hd], &k[tj * hd..(tj + 1) * hd]) * scale
                    + bias[ti * SQ + tj];
                row[tj] = s;
                sum += s;
            }
            let mean = sum / SQ as f32;
            for tj in 0..SQ {
                let c = row[tj] - mean;
                sp_ref[ti * SQ + tj] += 0.7 * c;
                sp_ref[tj * SQ + ti] += -0.4 * c;
                sq_ref[ti * SQ + tj] += 0.3 * c;
                sq_ref[tj * SQ + ti] += 0.9 * c;
            }
        }
        for i in 0..(SQ * SQ) {
            assert!((sp1[i] - sp_ref[i]).abs() < 1e-4, "skip_pol[{i}]: {} vs {}", sp1[i], sp_ref[i]);
            assert!((sq1[i] - sq_ref[i]).abs() < 1e-4, "skip_q[{i}]: {} vs {}", sq1[i], sq_ref[i]);
            // Row-constant invariance on both fwd and rev taps
            assert!((sp1[i] - sp2[i]).abs() < 1e-4, "row shift leaked into skip_pol[{i}]");
            assert!((sq1[i] - sq2[i]).abs() < 1e-4, "row shift leaked into skip_q[{i}]");
        }
        FORCE_NO_BF16.with(|f| f.set(false));
    }

    #[test]
    fn loader_rejects_bad_v5_specs() {
        let z = |n: usize| vec![0.0f32; n];
        let base = |extra: &[(&str, &[usize], &[f32])]| -> Vec<(String, Vec<usize>, Vec<f32>)> {
            let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
                ("piece.weight".into(), vec![13, 4], z(52)),
                ("square".into(), vec![64, 4], z(256)),
                ("castle.weight".into(), vec![16, 4], z(64)),
                ("ep.weight".into(), vec![9, 4], z(36)),
                ("think".into(), vec![2, 4], z(8)),
                ("templates.weight".into(), vec![225, 2], z(450)),
                ("templates.bias".into(), vec![225], z(225)),
                ("blocks.0.n1.weight".into(), vec![4], z(4)),
                ("blocks.0.n2.weight".into(), vec![4], z(4)),
                ("blocks.0.qn.weight".into(), vec![2], z(2)),
                ("blocks.0.kn.weight".into(), vec![2], z(2)),
                ("blocks.0.qkv.weight".into(), vec![12, 4], z(48)),
                ("blocks.0.proj.weight".into(), vec![4, 4], z(16)),
                ("blocks.0.up.weight".into(), vec![4, 4], z(16)),
                ("blocks.0.down.weight".into(), vec![4, 2], z(8)),
                ("blocks.0.gab.compress.weight".into(), vec![2, 128], z(256)),
                ("blocks.0.gab.compress.bias".into(), vec![2], z(2)),
                ("blocks.0.gab.norm1.weight".into(), vec![2], z(2)),
                ("blocks.0.gab.norm1.bias".into(), vec![2], z(2)),
                ("blocks.0.gab.mix.weight".into(), vec![4, 2], z(8)),
                ("blocks.0.gab.mix.bias".into(), vec![4], z(4)),
                ("blocks.0.gab.norm2.weight".into(), vec![2], z(2)),
                ("blocks.0.gab.norm2.bias".into(), vec![2], z(2)),
                ("norm.weight".into(), vec![4], z(4)),
                ("pq.weight".into(), vec![2, 4], z(8)),
                ("pq.bias".into(), vec![2], z(2)),
                ("pk.weight".into(), vec![2, 4], z(8)),
                ("pk.bias".into(), vec![2], z(2)),
                ("v1.weight".into(), vec![64, 4], z(256)),
                ("v1.bias".into(), vec![64], z(64)),
                ("v2.weight".into(), vec![1, 64], z(64)),
                ("v2.bias".into(), vec![1], z(1)),
            ];
            for (n, d, data) in extra {
                out.push(((*n).into(), d.to_vec(), data.to_vec()));
            }
            out
        };
        let load_from = |tag: &str, items: Vec<(String, Vec<usize>, Vec<f32>)>| {
            let refs: Vec<(&str, &[usize], &[f32])> = items.iter()
                .map(|(n, d, data)| (n.as_str(), d.as_slice(), data.as_slice()))
                .collect();
            let path = pawn1_test_file(tag, &refs);
            Model::load(&path)
        };
        // 1. Unknown geo pack tag
        assert!(load_from("badgeo", base(&[
            ("blocks.0.gab.geo_badpack.weight", &[8, 2], &z(16)),
            ("blocks.0.gab.geo_badpack.bias", &[8], &z(8)),
        ])).is_err());
        // 2. Partial input masks (pinned without escape)
        assert!(load_from("badmask", base(&[
            ("mask_pinned.weight", &[2, 4], &z(8)),
        ])).is_err());
        // 3. Partial king-rel embeddings
        assert!(load_from("badkr", base(&[
            ("kr_own_r.weight", &[15, 4], &z(60)),
        ])).is_err());
        // 4. Mismatched skip_pol_fwd without skip_pol_rev
        assert!(load_from("badskip", base(&[
            ("blocks.0.skip_pol_fwd", &[2], &z(2)),
        ])).is_err());
        // 5. Partial pawn-structure embeddings
        assert!(load_from("badps", base(&[
            ("ps_own_passed.weight", &[2, 4], &z(8)),
        ])).is_err());
        // 6. Partial attack-count embeddings
        assert!(load_from("badac", base(&[
            ("ac_own.weight", &[8, 4], &z(32)),
        ])).is_err());
    }

    #[test]
    fn pawn_struct_and_attack_counts_edge_cases() {
        let mut toks = [0usize; SQ];
        toks[6 * 8 + 0] = 1; // a7 own passed & isolated
        toks[1 * 8 + 7] = 7; // h2 opp passed & isolated
        toks[3 * 8 + 3] = 1; // d4 own blocked by opp e5 (not passed), supported by c3 (not iso)
        toks[4 * 8 + 4] = 7; // e5 opp blocked by own d4 (not passed), isolated
        toks[2 * 8 + 2] = 1; // c3 own passed (no opp on b/c/d > rank 2) & not iso (d4 adj)
        toks[0 * 8 + 4] = 6;
        toks[7 * 8 + 4] = 12;
        let (op, ep, oi, ei) = compute_pawn_struct(&toks);
        assert_eq!(op[6 * 8 + 0], 1);
        assert_eq!(oi[6 * 8 + 0], 1);
        assert_eq!(ep[1 * 8 + 7], 1);
        assert_eq!(ei[1 * 8 + 7], 1);
        assert_eq!(op[3 * 8 + 3], 0);
        assert_eq!(oi[3 * 8 + 3], 0);
        assert_eq!(ep[4 * 8 + 4], 0);
        assert_eq!(ei[4 * 8 + 4], 1);
        assert_eq!(op[2 * 8 + 2], 1); // opp e5 is on file 4, not b/c/d -> c3 IS passed
        assert_eq!(oi[2 * 8 + 2], 0);

        // Star-attacked d4 (8 own knights attacking d4 -> clamped to 7)
        let mut t2 = [0usize; SQ];
        for sq in [
            2 * 8 + 1, 1 * 8 + 2, 1 * 8 + 4, 2 * 8 + 5,
            4 * 8 + 5, 5 * 8 + 4, 5 * 8 + 2, 4 * 8 + 1,
        ] {
            t2[sq] = 2; // own knight
        }
        t2[0 * 8 + 7] = 6;
        t2[7 * 8 + 7] = 12;
        let mut att = vec![0.0f32; SQ * SQ];
        compute_geo_maps_board(&t2, &[GeoChannel::Att], &mut att);
        let (no, ne) = compute_attack_counts_from_att(&t2, &att);
        assert_eq!(no[3 * 8 + 3], 7);
        assert_eq!(ne[3 * 8 + 3], 0);
    }
}
