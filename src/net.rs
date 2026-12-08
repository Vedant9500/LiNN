//! Nano inference: loader + forward + plane encoder (Phase 1c).
//!
//! Pure-Rust port of `training/model_nano.py` (no BLAS, no new deps).
//! Weights come from `training/export_nano.py` (`LINN1` binary: magic +
//! u32LE count, then per tensor u8-namelen/name/u8-ndim/dims-u32LE/f32LE).
//! Convs are biasless, there is no BN/LN — the port is bit-close to torch
//! (float assoc-order only, ~1e-6).
//!
//! The net NEVER sees legality: input is 104 planes, output is raw
//! from/to/promo maps. Callers gather over the legal list with
//! [`legal_logits`] (stm-oriented) and pick via `policy::softmax_over_legal`
//! — the Phase 0 guard stays the only path to a played move.

use cozy_chess::{Board, Color, Move, Piece, Square};
use rayon::prelude::*;
use std::collections::HashMap;

pub const PLANES: usize = 104;
pub const SQ: usize = 64;

/// One tensor: row-major data + dims (NCHW for convs, [out,in] for linears).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

/// Nano weights: 6xSE-ResNet(64) in the champ file, generic over (blocks,ch,se)
/// so tests can run a tiny net.
///
/// Optional depth/policy extensions (absent in older files — loader tolerates,
/// behavior is exactly the old path when missing):
/// - `film.weight` [n_depths, blocks*2*ch]: FiLM scale+shift per (depth,block),
///   applied as `h = h*(1+gamma) + beta` after each block (see `depth_nano.py`).
/// - `cond_fc1.{weight [hidden,2*ch],bias}` + `cond_fc2.{weight [1,hidden],bias}`:
///   move-specific correction `MLP(h[from],h[to])` added to the gathered logit
///   (see `cond_nano.py`). Unknown extra tensors (e.g. Micro `m_mat`) are ignored.
#[derive(Debug, Clone)]
pub struct Nano {
    pub blocks: usize,
    pub ch: usize,
    pub se: usize,
    pub n_depths: usize,
    pub cond_hidden: usize,
    map: HashMap<String, Tensor>,
}

/// Full forward output: head maps plus the torso features (ch*64, stm-oriented
/// square order) needed by the cond correction gather.
#[derive(Debug, Clone)]
pub struct FullOutput {
    pub out: NanoOutput,
    pub feat: Vec<f32>,
}

/// Raw forward output (maps, not moves).
#[derive(Debug, Clone)]
pub struct NanoOutput {
    pub from: [f32; 64],
    pub to: [f32; 64],
    pub promo: [f32; 5],
    pub wdl: [f32; 3],
    pub cp: f32,
}

fn stem_name() -> String {
    "stem.weight".to_string()
}

#[cfg(test)]
fn block_names(b: usize) -> [(String, Vec<usize>, usize, usize); 6] {
    // (name, kind-tag unused, placeholder) — shapes resolved by caller.
    let p = format!("torso.{b}");
    [
        (format!("{p}.c1.weight"), vec![], 0, 0),
        (format!("{p}.c2.weight"), vec![], 0, 0),
        (format!("{p}.se1.weight"), vec![], 0, 0),
        (format!("{p}.se1.bias"), vec![], 0, 0),
        (format!("{p}.se2.weight"), vec![], 0, 0),
        (format!("{p}.se2.bias"), vec![], 0, 0),
    ]
}

#[cfg(test)]
fn head_names() -> [&'static str; 12] {
    [
        "p_from.weight",
        "p_from.bias",
        "p_to.weight",
        "p_to.bias",
        "p_promo.weight",
        "p_promo.bias",
        "v_fc1.weight",
        "v_fc1.bias",
        "v_wdl.weight",
        "v_wdl.bias",
        "v_cp.weight",
        "v_cp.bias",
    ]
}

impl Nano {
    fn get(&self, k: &str) -> &[f32] {
        &self.map.get(k).unwrap_or_else(|| panic!("LiNN net: missing tensor {k}")).data
    }

    /// Load a `LINN1` (fp32) or `LINN2` (int8 weights + fp32 scales,
    /// dequantized at load) file; infers (blocks, ch, se) from tensor shapes
    /// and validates every expected tensor is present with exact dims.
    /// v2 dequantizes once, so the compute path (and its parity tests) is
    /// shared: 4x smaller files, faster load, identical math.
    pub fn load(path: &str) -> Result<Nano, String> {
        let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> Result<&[u8], String> {
            if *off + n > b.len() {
                return Err("truncated LINN1 file".to_string());
            }
            let s = &b[*off..*off + n];
            *off += n;
            Ok(s)
        };
        let magic = take(&mut off, 5)?;
        let v2 = match magic {
            b"LINN2" => true,
            b"LINN1" => false,
            _ => return Err("bad magic (want LINN1/LINN2)".to_string()),
        };
        let n = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
        let mut map = HashMap::new();
        for _ in 0..n {
            let nl = take(&mut off, 1)?[0] as usize;
            let name = String::from_utf8(take(&mut off, nl)?.to_vec())
                .map_err(|_| "bad tensor name".to_string())?;
            let nd = take(&mut off, 1)?[0] as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize);
            }
            let num: usize = dims.iter().product::<usize>();
            let data = if v2 {
                let tag = take(&mut off, 1)?[0];
                match tag {
                    0 => {
                        let raw = take(&mut off, num * 4)?;
                        let mut data = Vec::with_capacity(num);
                        for w in raw.chunks_exact(4) {
                            data.push(f32::from_le_bytes(w.try_into().unwrap()));
                        }
                        data
                    }
                    1 => {
                        let raw = take(&mut off, num)?;
                        let n_sc = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
                        let sraw = take(&mut off, n_sc * 4)?;
                        let mut scales = Vec::with_capacity(n_sc);
                        for w in sraw.chunks_exact(4) {
                            scales.push(f32::from_le_bytes(w.try_into().unwrap()));
                        }
                        // Per-output-channel dequant (axis 0).
                        let stride = num / n_sc.max(1);
                        raw.iter().enumerate().map(|(i, &q)| {
                            let s = if q == 0 { 0.0 } else { scales[i / stride] };
                            (q as i8 as f32) * s
                        }).collect()
                    }
                    t => return Err(format!("bad dtype tag {t} for tensor {name}")),
                }
            } else {
                let raw = take(&mut off, num * 4)?;
                let mut data = Vec::with_capacity(num);
                for w in raw.chunks_exact(4) {
                    data.push(f32::from_le_bytes(w.try_into().unwrap()));
                }
                data
            };
            map.insert(name, Tensor { dims, data });
        }
        // Infer dims from stem + block 0, then validate the full set.
        let stem = map.get(&stem_name()).ok_or("missing stem.weight")?;
        if stem.dims.len() != 4 || stem.dims[1] != PLANES || stem.dims[2] != 3 || stem.dims[3] != 3 {
            return Err(format!("bad stem shape {:?}", stem.dims));
        }
        let ch = stem.dims[0];
        let se1 = map.get("torso.0.se1.weight").ok_or("missing torso.0.se1.weight")?;
        if se1.dims.len() != 4 || se1.dims[1] != ch || se1.dims[2] != 1 || se1.dims[3] != 1 {
            return Err(format!("bad se1 shape {:?}", se1.dims));
        }
        let se = se1.dims[0];
        let mut blocks = 0usize;
        while map.contains_key(&format!("torso.{blocks}.c1.weight")) {
            blocks += 1;
        }
        let net = Nano { blocks, ch, se, map, n_depths: 0, cond_hidden: 0 };
        net.validate()?;
        let n_depths = match net.map.get("film.weight") {
            None => 0,
            Some(t) => {
                let want = blocks * 2 * ch;
                if t.dims.len() != 2 || t.dims[1] != want {
                    return Err(format!("tensor film.weight: want [n_depths,{want}], got {:?}", t.dims));
                }
                t.dims[0]
            }
        };
        // Cond tensors must be all present or all absent (partial file = error).
        let cond_names = ["cond_fc1.weight", "cond_fc1.bias", "cond_fc2.weight", "cond_fc2.bias"];
        let cond_present = cond_names.iter().filter(|k| net.map.contains_key(**k)).count();
        let cond_hidden = match cond_present {
            0 => 0,
            4 => {
                let w1 = &net.map["cond_fc1.weight"];
                if w1.dims.len() != 2 || w1.dims[1] != 2 * ch {
                    return Err(format!("tensor cond_fc1.weight: want [hidden,{}], got {:?}", 2 * ch, w1.dims));
                }
                let hd = w1.dims[0];
                net.expect("cond_fc1.bias", &[hd])?;
                net.expect("cond_fc2.weight", &[1, hd])?;
                net.expect("cond_fc2.bias", &[1])?;
                hd
            }
            _ => return Err("partial cond tensors (want all of cond_fc1/cond_fc2 weight+bias or none)".to_string()),
        };
        let net = Nano { n_depths, cond_hidden, ..net };
        Ok(net)
    }

    fn expect(&self, k: &str, dims: &[usize]) -> Result<(), String> {
        match self.map.get(k) {
            Some(t) if t.dims == dims => Ok(()),
            Some(t) => Err(format!("tensor {k}: want {dims:?}, got {:?}", t.dims)),
            None => Err(format!("missing tensor {k}")),
        }
    }

    fn validate(&self) -> Result<(), String> {
        let (ch, se, bl) = (self.ch, self.se, self.blocks);
        self.expect(&stem_name(), &[ch, PLANES, 3, 3])?;
        for i in 0..bl {
            let p = format!("torso.{i}");
            self.expect(&format!("{p}.c1.weight"), &[ch, ch, 3, 3])?;
            self.expect(&format!("{p}.c2.weight"), &[ch, ch, 3, 3])?;
            self.expect(&format!("{p}.se1.weight"), &[se, ch, 1, 1])?;
            self.expect(&format!("{p}.se1.bias"), &[se])?;
            self.expect(&format!("{p}.se2.weight"), &[ch, se, 1, 1])?;
            self.expect(&format!("{p}.se2.bias"), &[ch])?;
        }
        self.expect("p_from.weight", &[1, ch, 1, 1])?;
        self.expect("p_from.bias", &[1])?;
        self.expect("p_to.weight", &[1, ch, 1, 1])?;
        self.expect("p_to.bias", &[1])?;
        self.expect("p_promo.weight", &[5, ch])?;
        self.expect("p_promo.bias", &[5])?;
        self.expect("v_fc1.weight", &[32, ch])?;
        self.expect("v_fc1.bias", &[32])?;
        self.expect("v_wdl.weight", &[3, 32])?;
        self.expect("v_wdl.bias", &[3])?;
        self.expect("v_cp.weight", &[1, 32])?;
        self.expect("v_cp.bias", &[1])?;
        Ok(())
    }

    /// Write back to `LINN1` (roundtrip / tooling).
    pub fn save(&self, path: &str) -> Result<(), String> {
        let mut names: Vec<&String> = self.map.keys().collect();
        names.sort();
        let mut out = Vec::new();
        out.extend_from_slice(b"LINN1");
        out.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for k in names {
            let t = &self.map[k];
            out.push(k.len() as u8);
            out.extend_from_slice(k.as_bytes());
            out.push(t.dims.len() as u8);
            for d in &t.dims {
                out.extend_from_slice(&(*d as u32).to_le_bytes());
            }
            for v in &t.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, out).map_err(|e| format!("write {path}: {e}"))
    }

    /// Deepest trained head (the inference query target per the depth
    /// curriculum: staged training finishes on the deepest bucket).
    /// 0 when the file carries no FiLM table.
    pub fn deepest_head(&self) -> usize {
        self.n_depths.saturating_sub(1)
    }

    /// Forward: [104,8,8] f32 (plane 101 pre-scaled /100, plane 17 pre-scaled
    /// /255 when threat planes are in use — see [`encode_planes`]).
    /// Depth-blind: even files WITH FiLM run unconditioned here; use
    /// [`forward_full`](Self::forward_full) with `Some(depth)` for the
    /// depth-aware path.
    pub fn forward(&self, input: &[f32]) -> NanoOutput {
        self.forward_full(input, None).out
    }

    /// Forward with optional depth-bucket index (clamped to the FiLM table).
    /// Returns head maps plus torso features for the cond gather.
    pub fn forward_full(&self, input: &[f32], depth: Option<usize>) -> FullOutput {
        assert_eq!(input.len(), PLANES * SQ, "want 104 planes");
        let (ch, se) = (self.ch, self.se);
        let film: Option<Vec<f32>> = match (depth, self.n_depths) {
            (Some(d), nd) if nd > 0 => {
                let row = d.min(nd - 1) * self.blocks * 2 * ch;
                Some(self.get("film.weight")[row..row + self.blocks * 2 * ch].to_vec())
            }
            _ => None,
        };
        let mut h = relu(&conv(input, self.get(&stem_name()), PLANES, ch, 3, 1));
        for b in 0..self.blocks {
            let p = format!("torso.{b}");
            let y1 = relu(&conv(&h, self.get(&format!("{p}.c1.weight")), ch, ch, 3, 1));
            let y2 = conv(&y1, self.get(&format!("{p}.c2.weight")), ch, ch, 3, 1);
            let gap = gap(&y2, ch);
            let z = relu(&linear(&gap, self.get(&format!("{p}.se1.weight")), self.get(&format!("{p}.se1.bias")), ch, se));
            let s = linear(&z, self.get(&format!("{p}.se2.weight")), self.get(&format!("{p}.se2.bias")), se, ch);
            // FiLM slice for this block (gamma=0/beta=0 = identity when absent).
            let (mut gam, mut bet) = (vec![0.0f32; ch], vec![0.0f32; ch]);
            if let Some(fb) = &film {
                let base = b * 2 * ch;
                gam.copy_from_slice(&fb[base..base + ch]);
                bet.copy_from_slice(&fb[base + ch..base + 2 * ch]);
            }
            for c in 0..ch {
                let sc = sigmoid(s[c]);
                let g = 1.0 + gam[c];
                let be = bet[c];
                for i in 0..SQ {
                    // Python order (depth_nano.py / SEBlock): block output is
                    // ReLU(h + y2*sc); FiLM then applies with NO trailing ReLU.
                    h[c * SQ + i] = (h[c * SQ + i] + y2[c * SQ + i] * sc).max(0.0) * g + be;
                }
            }
        }
        let f = add_bias(conv(&h, self.get("p_from.weight"), ch, 1, 1, 0), self.get("p_from.bias"));
        let t = add_bias(conv(&h, self.get("p_to.weight"), ch, 1, 1, 0), self.get("p_to.bias"));
        let feat = h;
        let g = gap(&feat, ch);
        let pr = linear(&g, self.get("p_promo.weight"), self.get("p_promo.bias"), ch, 5);
        let v = relu(&linear(&g, self.get("v_fc1.weight"), self.get("v_fc1.bias"), ch, 32));
        let wdl = linear(&v, self.get("v_wdl.weight"), self.get("v_wdl.bias"), 32, 3);
        let cpv = linear(&v, self.get("v_cp.weight"), self.get("v_cp.bias"), 32, 1);
        let mut out = NanoOutput {
            from: [0.0; 64],
            to: [0.0; 64],
            promo: [0.0; 5],
            wdl: [0.0; 3],
            cp: cpv[0],
        };
        out.from.copy_from_slice(&f);
        out.to.copy_from_slice(&t);
        out.promo.copy_from_slice(&pr);
        out.wdl.copy_from_slice(&wdl);
        FullOutput { out, feat }
    }
}

/// One saxpy row: `acc[..8] += w * src[..8]`. Explicit SIMD via
/// `core::arch` (portable `std::simd` is still nightly-only): AVX2+FMA fast
/// path with SSE2 baseline fallback, picked once per conv by runtime feature
/// detection. Non-x86_64 falls back to the scalar loop (NEON autovectorizes
/// cleanly there; the x86 autovectorizer demonstrably did not).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn saxpy_row(acc: *mut f32, src: *const f32, w: f32, fast: bool) {
    if fast {
        unsafe { saxpy_row_avx2(acc, src, w) }
    } else {
        unsafe { saxpy_row_sse2(acc, src, w) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn saxpy_row_avx2(acc: *mut f32, src: *const f32, w: f32) {
    use std::arch::x86_64::*;
    let a = _mm256_loadu_ps(acc);
    let s = _mm256_loadu_ps(src);
    _mm256_storeu_ps(acc, _mm256_fmadd_ps(s, _mm256_set1_ps(w), a));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn saxpy_row_sse2(acc: *mut f32, src: *const f32, w: f32) {
    use std::arch::x86_64::*;
    let vw = _mm_set1_ps(w);
    for i in 0..2 {
        let a = _mm_loadu_ps(acc.add(i * 4));
        let s = _mm_loadu_ps(src.add(i * 4));
        _mm_storeu_ps(acc.add(i * 4), _mm_add_ps(a, _mm_mul_ps(s, vw)));
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn saxpy_row(acc: *mut f32, src: *const f32, w: f32, _fast: bool) {
    unsafe {
        for i in 0..8 {
            *acc.add(i) += w * *src.add(i);
        }
    }
}

/// 2D conv (8x8, square kernel, symmetric zero pad), biasless.
/// Weight [o,c,k,k]. Output channels are independent -> rayon-parallel.
///
/// Speed shape (blocked-GEMM spirit, no new deps): the input is padded ONCE
/// per call (10x10 per channel, zeros = the old skip-OOB semantics exactly),
/// then every tap is a branch-free saxpy over 8 contiguous floats
/// (`acc[row] += w * pad[row]`). Fixed trip count 8 + contiguous slices is
/// what the autovectorizer needs (the old per-element bounds branches
/// defeated it — same MAC count, ~5x faster). Zero weights skip the tap
/// exactly (finite inputs: `x * 0.0 == 0.0` always, so numerics are unchanged
/// apart from float assoc-order vs the old nest order, ~1e-6).
fn conv(x: &[f32], w: &[f32], c_in: usize, c_out: usize, k: usize, pad: usize) -> Vec<f32> {
    assert!(k == 1 || k == 3, "only 1x1/3x3 convs");
    assert!(pad == 0 || (k == 3 && pad == 1), "only pad-0/1");
    // Padded input: [c_in, 8+2*pad, 8+2*pad], zeros outside the 8x8 core.
    let stride = 8 + 2 * pad;
    let mut pin = vec![0.0f32; c_in * stride * stride];
    for c in 0..c_in {
        for yy in 0..8 {
            let src = &x[c * SQ + yy * 8..c * SQ + yy * 8 + 8];
            let dst = &mut pin[c * stride * stride + (yy + pad) * stride + pad..][..8];
            dst.copy_from_slice(src);
        }
    }
    #[cfg(target_arch = "x86_64")]
    let fast: bool = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    let mut y = vec![0.0f32; c_out * SQ];
    y.par_chunks_mut(SQ).enumerate().for_each(|(o, yc)| {
        // Accumulate in a stack buffer, write back once: the old code
        // round-tripped yc through L1 on every tap (load+store per tap =
        // 2/3 of all memory traffic); the buffer lives in registers/L1
        // across the whole channel. Raw pointers hoist ALL per-row address
        // math out of the hot loop (stride bumps only).
        let mut acc = [0.0f32; SQ];
        for c in 0..c_in {
            let prow = pin.as_ptr().wrapping_add(c * stride * stride);
            for ky in 0..k {
                for kx in 0..k {
                    let wv = w[((o * c_in + c) * k + ky) * k + kx];
                    if wv == 0.0 {
                        continue;
                    }
                    unsafe {
                        let mut a = acc.as_mut_ptr();
                        let mut p = prow.add(ky * stride + kx);
                        for _ in 0..8 {
                            saxpy_row(a, p, wv, fast);
                            a = a.add(8);
                            p = p.add(stride);
                        }
                    }
                }
            }
        }
        yc.copy_from_slice(&acc);
    });
    y
}

/// y[o] = sum_i w[o*in+i] x[i] + b[o].
/// Deliberately serial: every call site is tiny (largest is v_fc1 32x64,
/// ~2K MACs ≈ 1us) — a rayon dispatch per head costs more than the math.
/// (Blocked-GEMM followup: the convs, not these.)
fn linear(x: &[f32], w: &[f32], b: &[f32], n_in: usize, n_out: usize) -> Vec<f32> {
    assert_eq!(x.len(), n_in);
    assert_eq!(w.len(), n_out * n_in);
    assert_eq!(b.len(), n_out);
    let mut y = vec![0.0f32; n_out];
    for o in 0..n_out {
        let mut acc = b[o];
        let row = &w[o * n_in..(o + 1) * n_in];
        for i in 0..n_in {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

fn add_bias(y: Vec<f32>, b: &[f32]) -> Vec<f32> {
    assert_eq!(b.len(), 1, "only single-channel conv heads use add_bias");
    y.into_iter().map(|v| v + b[0]).collect()
}

fn relu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| x.max(0.0)).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gap(h: &[f32], ch: usize) -> Vec<f32> {
    assert_eq!(h.len(), ch * SQ);
    (0..ch).map(|c| h[c * SQ..(c + 1) * SQ].iter().sum::<f32>() / SQ as f32).collect()
}

fn sq_idx(s: Square) -> usize {
    s as usize
}

fn mirror_idx(i: usize) -> usize {
    (7 - i / 8) * 8 + (i % 8)
}

fn piece_plane(p: Piece) -> usize {
    match p {
        Piece::Pawn => 0,
        Piece::Knight => 1,
        Piece::Bishop => 2,
        Piece::Rook => 3,
        Piece::Queen => 4,
        Piece::King => 5,
    }
}

/// Board -> 104 planes, stm-oriented (matches `training/dataset.py` exactly):
/// black-stm positions are rank-flipped with colors swapped, so the net always
/// sees "own pieces in 0-5". Plane 101 is halfmove/100 (train loop divides the
/// stored uint8 by 100 — same value). Planes 12-17 carry the threat/capture
/// maps (see `threat.py`; plane 17 pre-scaled value/9). History slots 18-95
/// and reps (102-103) are zero in v1 (isolated positions, same bootstrap as
/// Lc0-T60 supervised).
pub fn encode_planes(board: &Board) -> Vec<f32> {
    encode_planes_threat(board, true)
}

/// Board -> 104 planes with optional threat/capture lookahead (planes 12-17).
/// Pass `false` for nets trained on zeroed history slots (all S1 probe nets:
/// `training/dataset.encode_line` leaves 12-95 at zero) — train/infer parity
/// requires the same zeros at inference. Threat-trained nets pass `true`.
pub fn encode_planes_threat(board: &Board, threats: bool) -> Vec<f32> {
    let mut p = vec![0.0f32; PLANES * SQ];
    let stm = board.side_to_move();
    let flip = stm == Color::Black;
    for i in 0..SQ {
        let sq = Square::index(i);
        let (pc, cc) = match (board.piece_on(sq), board.color_on(sq)) {
            (Some(pc), Some(cc)) => (pc, cc),
            _ => continue,
        };
        let base = if cc == stm { 0 } else { 6 };
        let j = if flip { mirror_idx(i) } else { i };
        p[(base + piece_plane(pc)) * SQ + j] = 1.0;
    }
    for j in 0..SQ {
        p[96 * SQ + j] = 1.0; // stm
    }
    let opp = if stm == Color::White { Color::Black } else { Color::White };
    let (sr, or_) = (board.castle_rights(stm), board.castle_rights(opp));
    for (plane, present) in [
        (97, sr.short.is_some()),
        (98, sr.long.is_some()),
        (99, or_.short.is_some()),
        (100, or_.long.is_some()),
    ] {
        if present {
            for j in 0..SQ {
                p[plane * SQ + j] = 1.0;
            }
        }
    }
    let hfm = board.halfmove_clock() as f32 / 100.0;
    for j in 0..SQ {
        p[101 * SQ + j] = hfm;
    }
    // Threat/capture lookahead (planes 12-17; history slots 1-7 stay zero).
    // Must run for every position threat-trained nets score — they learned
    // non-zero weights on these planes (unlike v1 factorized nets, where the
    // weights are random but the inputs were always zero).
    if threats {
        fill_threat_planes(board, stm, flip, &mut p);
    }
    p
}

fn piece_value(p: Piece) -> f32 {
    match p {
        Piece::Pawn => 1.0,
        Piece::Knight => 3.0,
        Piece::Bishop => 3.0,
        Piece::Rook => 5.0,
        Piece::Queen => 9.0,
        Piece::King => 0.0,
    }
}

/// True attack detection (matches python-chess `is_attacked_by`, which counts
/// pinned pieces as attackers — unlike a legal-destination map). Pure square
/// arithmetic on occupancy; no movegen involved.
fn is_attacked_by(board: &Board, sq: usize, by: Color) -> bool {
    let (r, f) = (sq as i8 / 8, sq as i8 % 8);
    let at = |rr: i8, ff: i8| -> Option<(Piece, Color)> {
        if !(0..8).contains(&rr) || !(0..8).contains(&ff) {
            return None;
        }
        let s = Square::index((rr * 8 + ff) as usize);
        match (board.piece_on(s), board.color_on(s)) {
            (Some(pc), Some(cc)) => Some((pc, cc)),
            _ => None,
        }
    };
    // Pawns attack forward (from the target's perspective: look behind).
    let pr = if by == Color::White { r - 1 } else { r + 1 };
    for df in [-1, 1] {
        if let Some((Piece::Pawn, c)) = at(pr, f + df) {
            if c == by {
                return true;
            }
        }
    }
    // Leapers.
    for (dr, df) in [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)] {
        if let Some((Piece::Knight, c)) = at(r + dr, f + df) {
            if c == by {
                return true;
            }
        }
    }
    for dr in -1..=1 {
        for df in -1..=1 {
            if dr == 0 && df == 0 {
                continue;
            }
            if let Some((Piece::King, c)) = at(r + dr, f + df) {
                if c == by {
                    return true;
                }
            }
        }
    }
    // Sliders: first blocker along each ray attacks iff right piece type.
    for (dr, df, orth) in [(1, 0, true), (-1, 0, true), (0, 1, true), (0, -1, true),
                           (1, 1, false), (1, -1, false), (-1, 1, false), (-1, -1, false)] {
        let (mut rr, mut ff) = (r + dr, f + df);
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            if let Some((pc, c)) = at(rr, ff) {
                if c == by && (pc == Piece::Queen || (orth && pc == Piece::Rook) || (!orth && pc == Piece::Bishop)) {
                    return true;
                }
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    false
}

/// Threat/capture planes 12-17 (see `threat.py`): 1-ply lookahead as input.
/// Computed in board coords, mirrored with everything else when black is stm.
/// Plane 17 is written pre-scaled (value/9, matching `batch_to`'s /255 of the
/// uint8 training values) — `forward` applies no further scaling.
fn fill_threat_planes(board: &Board, stm: Color, flip: bool, p: &mut [f32]) {
    let opp = if stm == Color::White { Color::Black } else { Color::White };
    let put = |p: &mut [f32], plane: usize, sq: usize, v: f32| {
        let j = if flip { mirror_idx(sq) } else { sq };
        p[plane * SQ + j] = v;
    };
    let mut att_own = [false; SQ];
    let mut att_opp = [false; SQ];
    for sq in 0..SQ {
        att_own[sq] = is_attacked_by(board, sq, stm);
        att_opp[sq] = is_attacked_by(board, sq, opp);
        if att_own[sq] {
            put(p, 12, sq, 1.0);
        }
        if att_opp[sq] {
            put(p, 13, sq, 1.0);
        }
    }
    for sq in 0..SQ {
        let s = Square::index(sq);
        let (pc, cc) = match (board.piece_on(s), board.color_on(s)) {
            (Some(pc), Some(cc)) => (pc, cc),
            _ => continue,
        };
        if cc == stm && att_opp[sq] {
            put(p, 14, sq, 1.0);
            if !att_own[sq] {
                put(p, 16, sq, 1.0); // hanging undefended — the blunder signal
            }
        }
        if cc == opp && att_own[sq] {
            put(p, 15, sq, 1.0);
            let v = piece_value(pc) / 9.0;
            if v > 0.0 {
                let idx = 17 * SQ + if flip { mirror_idx(sq) } else { sq };
                if v > p[idx] {
                    p[idx] = v;
                }
            }
        }
    }
}
fn promo_idx(mv: &Move) -> usize {
    match mv.promotion {
        None => 0,
        Some(Piece::Knight) => 1,
        Some(Piece::Bishop) => 2,
        Some(Piece::Rook) => 3,
        Some(Piece::Queen) => 4,
        Some(_) => 0, // pawn/king promotion is unrepresentable; guard keeps it legal-only
    }
}

/// Shared per-move gather coords: stm-oriented (from, to) + promo index.
/// Castle moves arrive king-captures-rook (`e1h1`/`e1a1`) from cozy movegen
/// but were labeled king-destination (`e1g1`/`e1c1`) in training — normalize
/// before gathering or the castle prior mass is lost. Detection is
/// king-takes-own-rook (NOT file distance: cozy's deltas are 3 and 4, and a
/// ==2 check never fires — shipped dead from the start, caught by a WAC
/// parity row where O-O outscored O-O-O on h1-square mass).
pub fn move_slots(black_stm: bool, board: &Board, m: &Move) -> (usize, usize, usize) {
    let (mut f, mut t) = (sq_idx(m.from), sq_idx(m.to));
    if board.piece_on(m.from) == Some(Piece::King)
        && board.piece_on(m.to) == Some(Piece::Rook)
        && board.color_on(m.to) == Some(board.side_to_move())
    {
        let dest = if t % 8 > f % 8 { 6 } else { 2 }; // g- / c-file
        t = f / 8 * 8 + dest;
    }
    if black_stm {
        f = mirror_idx(f);
        t = mirror_idx(t);
    }
    (f, t, promo_idx(m))
}

/// Gather factorized logits over the LEGAL list: logit = F[from] + T[to] + P[promo].
/// Squares are mapped to stm-oriented coords (mirrored when black is to move),
/// matching the training labels.
/// Output aligns with `legal` — feed straight to `policy::softmax_over_legal`.
pub fn legal_logits(
    out: &NanoOutput,
    black_stm: bool,
    board: &Board,
    legal: &[Move],
) -> Vec<f32> {
    legal_logits_scaled(out, black_stm, board, legal, 1.0)
}

/// Gather with an explicit promo-head scale. The S1 candidate spec trains the
/// promo term at 0.2x (`train_depth.candidate_logits`); inference callers
/// that need probe-parity (audit gate) pass 0.2 here. The pre-existing 1.0x
/// path above is untouched (search.rs behavior identical).
pub fn legal_logits_scaled(
    out: &NanoOutput,
    black_stm: bool,
    board: &Board,
    legal: &[Move],
    promo_scale: f32,
) -> Vec<f32> {
    legal
        .iter()
        .map(|m| {
            let (f, t, pr) = move_slots(black_stm, board, m);
            out.from[f] + out.to[t] + promo_scale * out.promo[pr]
        })
        .collect()
}

impl Nano {
    /// Full gathered logits incl. the cond correction when the file carries
    /// cond tensors: logit = F[from] + T[to] + P[promo] + MLP(feat[from],feat[to]).
    /// Without cond tensors this equals [`legal_logits`](crate::net::legal_logits)
    /// exactly (then prefer that free function — same result, no feature gather).
    /// NOTE train/infer promo scale: probe training weights promo 0.2x inside the
    /// candidate softmax (`train_depth.candidate_logits`); inference gathers 1.0x
    /// here (same as the pre-existing factorized path). Harmless for quiet moves
    /// (promo mass ~0); revisit if promotions misbehave.
    /// Output aligns with `legal` — feed straight to `policy::softmax_over_legal`.
    pub fn legal_logits_full(
        &self,
        full: &FullOutput,
        black_stm: bool,
        board: &Board,
        legal: &[Move],
    ) -> Vec<f32> {
        if self.cond_hidden == 0 {
            return legal_logits(&full.out, black_stm, board, legal);
        }
        let ch = self.ch;
        let hd = self.cond_hidden;
        let w1 = self.get("cond_fc1.weight");
        let b1 = self.get("cond_fc1.bias");
        let w2 = self.get("cond_fc2.weight");
        let b2 = self.get("cond_fc2.bias");
        legal
            .iter()
            .map(|m| {
                let (f, t, pr) = move_slots(black_stm, board, m);
                let base = full.out.from[f] + full.out.to[t] + full.out.promo[pr];
                // cond MLP over concatenated torso features (Python: ReLU(FC1) -> FC2).
                let mut hid = vec![0.0f32; hd];
                for o in 0..hd {
                    let mut acc = b1[o];
                    for c in 0..ch {
                        acc += w1[o * 2 * ch + c] * full.feat[c * SQ + f];
                        acc += w1[o * 2 * ch + ch + c] * full.feat[c * SQ + t];
                    }
                    hid[o] = acc.max(0.0);
                }
                let mut corr = b2[0];
                for o in 0..hd {
                    corr += w2[o] * hid[o];
                }
                base + corr
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HistoryBoard;

    /// Tiny net (ch=4, se=2, 1 block) with hand-set weights, via save/load roundtrip.
    fn tiny_net() -> Nano {
        let (ch, se, bl) = (4usize, 2usize, 1usize);
        let mut map = HashMap::new();
        let mut put = |k: String, dims: Vec<usize>, v: Vec<f32>| {
            assert_eq!(v.len(), dims.iter().product::<usize>());
            map.insert(k, Tensor { dims, data: v });
        };
        put(stem_name(), vec![ch, PLANES, 3, 3], vec![0.0; ch * PLANES * 9]);
        for b in 0..bl {
            for (k, _, _, _) in block_names(b) {
                let dims = if k.ends_with("c1.weight") || k.ends_with("c2.weight") {
                    vec![ch, ch, 3, 3]
                } else if k.ends_with("se1.weight") {
                    vec![se, ch, 1, 1]
                } else if k.ends_with("se1.bias") {
                    vec![se]
                } else if k.ends_with("se2.weight") {
                    vec![ch, se, 1, 1]
                } else {
                    vec![ch]
                };
                let n: usize = dims.iter().product();
                put(k, dims, vec![0.0; n]);
            }
        }
        for k in head_names() {
            let dims = match k {
                "p_from.weight" | "p_to.weight" => vec![1, ch, 1, 1],
                "p_from.bias" | "p_to.bias" => vec![1],
                "p_promo.weight" => vec![5, ch],
                "p_promo.bias" => vec![5],
                "v_fc1.weight" => vec![32, ch],
                "v_fc1.bias" => vec![32],
                "v_wdl.weight" => vec![3, 32],
                "v_wdl.bias" => vec![3],
                "v_cp.weight" => vec![1, 32],
                "v_cp.bias" => vec![1],
                _ => unreachable!(),
            };
            let n: usize = dims.iter().product();
            put(k.to_string(), dims, vec![0.0; n]);
        }
        // Known head biases: zero-weight forward must reproduce them exactly.
        map.get_mut("p_promo.bias").unwrap().data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        map.get_mut("v_wdl.bias").unwrap().data = vec![0.1, 0.2, 0.7];
        map.get_mut("v_cp.bias").unwrap().data = vec![0.5];
        let net = Nano { blocks: bl, ch, se, map, n_depths: 0, cond_hidden: 0 };
        net.validate().unwrap();
        net
    }

    #[test]
    fn save_load_roundtrip() {
        let net = tiny_net();
        let path = "/tmp/opencode-net-rt.bin";
        net.save(path).unwrap();
        let back = Nano::load(path).unwrap();
        assert_eq!((back.blocks, back.ch, back.se), (1, 4, 2));
        assert_eq!(back.get("p_promo.bias"), &[1.0, 2.0, 3.0, 4.0, 5.0]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn zero_forward_reproduces_head_bias() {
        let net = tiny_net();
        let out = net.forward(&vec![0.0; PLANES * SQ]);
        assert!(out.from.iter().all(|&x| x == 0.0));
        assert!(out.to.iter().all(|&x| x == 0.0));
        assert_eq!(out.promo, [1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(out.wdl, [0.1, 0.2, 0.7]);
        assert_eq!(out.cp, 0.5);
    }

    #[test]
    fn conv_ones_kernel_counts_taps() {
        // 1 in / 1 out, all-ones 3x3, all-ones input: each cell counts its
        // in-bounds taps (zero pad) — pins padding semantics exactly.
        let w = vec![1.0f32; 9];
        let y = super::conv(&vec![1.0; super::SQ], &w, 1, 1, 3, 1);
        let at = |r: usize, f: usize| y[r * 8 + f];
        assert_eq!(at(0, 0), 4.0); // corner
        assert_eq!(at(0, 3), 6.0); // edge
        assert_eq!(at(3, 3), 9.0); // center
        // 1x1 identity: output == input.
        let y1 = super::conv(&vec![2.0; super::SQ], &vec![1.0], 1, 1, 1, 0);
        assert!(y1.iter().all(|&v| v == 2.0));
    }

    #[test]
    fn conv_padding_center_beats_corner() {
        // All-positive weights + all-ones input: center cell sees 9 taps, corner 4.
        let mut net = tiny_net();
        for v in net.map.get_mut(&stem_name()).unwrap().data.iter_mut() {
            *v = 0.01;
        }
        // Open the from-head (1x1 ones) so spatial differences reach the output.
        for v in net.map.get_mut("p_from.weight").unwrap().data.iter_mut() {
            *v = 1.0;
        }
        let out = net.forward(&vec![1.0; PLANES * SQ]);
        assert!(out.from.iter().all(|x| x.is_finite()));
        let corner = out.from[0]; // a1
        let center = out.from[3 * 8 + 3]; // d4
        assert!(center > corner, "center {center} vs corner {corner}");
    }

    #[test]
    fn encode_startpos_counts() {
        let b = Board::default(); // white stm
        let p = encode_planes(&b);
        assert_eq!(p.len(), PLANES * SQ);
        let sum = |pl: usize| -> f32 { p[pl * SQ..(pl + 1) * SQ].iter().sum() };
        // White pieces in 0-5 (16), black in 6-11 (16).
        let own: f32 = (0..6).map(sum).sum();
        let opp: f32 = (6..12).map(sum).sum();
        assert_eq!((own, opp), (16.0, 16.0));
        assert_eq!(sum(0), 8.0); // 8 white pawns
        assert_eq!(sum(96), 64.0); // stm
        for pl in [97, 98, 99, 100] {
            assert_eq!(sum(pl), 64.0); // all castling intact
        }
        assert_eq!(sum(101), 0.0); // halfmove 0
        // Threat planes 12-17 are live (startpos: 22 own-attack squares from
        // pawns+knights; nothing hanging, nothing capturable).
        assert_eq!(sum(12), 22.0);
        assert_eq!(sum(13), 22.0);
        assert_eq!(sum(14), 0.0);
        assert_eq!(sum(15), 0.0);
        assert_eq!(sum(16), 0.0);
        assert_eq!(sum(17), 0.0);
        for pl in [18, 50, 95, 102, 103] {
            assert_eq!(sum(pl), 0.0); // remaining history/rep zero in v1
        }
    }

    #[test]
    fn encode_black_stm_flips_to_own() {
        // After 1.e4 black is stm: net must see BLACK pieces as "own" (0-5).
        let mut h = HistoryBoard::startpos();
        let e4: Move = "e2e4".parse().unwrap();
        h.play(e4);
        let p = encode_planes(h.board());
        let sum = |pl: usize| -> f32 { p[pl * SQ..(pl + 1) * SQ].iter().sum() };
        let own: f32 = (0..6).map(sum).sum();
        let opp: f32 = (6..12).map(sum).sum();
        assert_eq!((own, opp), (16.0, 16.0));
        // Mirrored white pawn now on e5 (stm-oriented): e5 = rank 4, file 4,
        // in the OPPONENT pawn plane (mirror swaps colors: white e4 -> black e5).
        assert_eq!(p[6 * SQ + 4 * 8 + 4], 1.0);
        // Mirrored black pawn e7 -> white e2-oriented (rank 1, file 4), OWN plane.
        assert_eq!(p[0 * SQ + 1 * 8 + 4], 1.0);
        assert_eq!(p[0 * SQ + 4 * 8 + 4], 0.0);
        // Origin square e2 (mirrored e7 = rank 6, file 4) is empty.
        assert_eq!(p[0 * SQ + 6 * 8 + 4], 0.0);
    }

    #[test]
    fn legal_logits_peak_on_target_move() {
        let h = HistoryBoard::startpos();
        let legal = h.legal_moves();
        let mut out = NanoOutput {
            from: [0.0; 64],
            to: [0.0; 64],
            promo: [0.0; 5],
            wdl: [0.0; 3],
            cp: 0.0,
        };
        let sq = |s: &str| -> usize {
            let f = (s.as_bytes()[0] - b'a') as usize;
            let r = (s.as_bytes()[1] - b'1') as usize;
            r * 8 + f
        };
        out.from[sq("e2")] = 10.0;
        out.to[sq("e4")] = 10.0;
        let logits = legal_logits(&out, false, h.board(), &legal);
        let e4: Move = "e2e4".parse().unwrap();
        let i = legal.iter().position(|&m| m == e4).unwrap();
        assert_eq!(crate::policy::argmax_index(&logits), i);
    }

    #[test]
    fn forward_matches_forward_full_none() {
        // Depth-blind entry must equal the unconditioned full path exactly.
        let net = tiny_net();
        let x = vec![0.5; PLANES * SQ];
        let a = net.forward(&x);
        let b = net.forward_full(&x, None);
        assert_eq!(a.from, b.out.from);
        assert_eq!(a.cp, b.out.cp);
    }

    /// Tiny net + hand-set FiLM table (2 depths, film row1 = beta 0.5/ch).
    fn film_net() -> Nano {
        let mut net = tiny_net();
        let (ch, bl, nd) = (net.ch, net.blocks, 2usize);
        // [depth, block, scale|shift, ch]: row0 = identity, row1 = +0.5 shift.
        let mut w = vec![0.0f32; nd * bl * 2 * ch];
        for c in 0..ch {
            w[1 * bl * 2 * ch + 0 * 2 * ch + ch + c] = 0.5;
        }
        net.map.insert("film.weight".to_string(), Tensor {
            dims: vec![nd, bl * 2 * ch],
            data: w,
        });
        net.n_depths = nd;
        net
    }

    #[test]
    fn film_identity_at_init_row() {
        // Zero conv weights + zero input: d0 features stay 0, d1 shift to 0.5.
        let net = film_net();
        let x = vec![0.0; PLANES * SQ];
        let f0 = net.forward_full(&x, Some(0)).feat;
        let f1 = net.forward_full(&x, Some(1)).feat;
        assert!(f0.iter().all(|&v| v == 0.0));
        assert!(f1.iter().all(|&v| v == 0.5));
    }

    #[test]
    fn film_depth_clamps() {
        // Out-of-range depth must not panic: clamps to the deepest row.
        let net = film_net();
        let x = vec![0.0; PLANES * SQ];
        let a = net.forward_full(&x, Some(99)).feat;
        let b = net.forward_full(&x, Some(1)).feat;
        assert_eq!(a, b);
        assert_eq!(net.deepest_head(), 1);
    }

    /// Tiny net + hand-set cond head: fc1 zero-weight/bias [1,0] -> relu [1,0],
    /// fc2 [[2,3]] + 0.5 -> every legal move gets +2.5.
    fn cond_net() -> Nano {
        let mut net = tiny_net();
        let ch = net.ch;
        net.map.insert("cond_fc1.weight".to_string(), Tensor {
            dims: vec![2, 2 * ch],
            data: vec![0.0; 2 * 2 * ch],
        });
        net.map.insert("cond_fc1.bias".to_string(), Tensor {
            dims: vec![2],
            data: vec![1.0, 0.0],
        });
        net.map.insert("cond_fc2.weight".to_string(), Tensor {
            dims: vec![1, 2],
            data: vec![2.0, 3.0],
        });
        net.map.insert("cond_fc2.bias".to_string(), Tensor {
            dims: vec![1],
            data: vec![0.5],
        });
        net.cond_hidden = 2;
        net
    }

    #[test]
    fn cond_adds_constant_correction() {
        let net = cond_net();
        let h = HistoryBoard::startpos();
        let legal = h.legal_moves();
        let full = net.forward_full(&vec![0.0; PLANES * SQ], None);
        let base = legal_logits(&full.out, false, h.board(), &legal);
        let got = net.legal_logits_full(&full, false, h.board(), &legal);
        assert_eq!(got.len(), base.len());
        for (g, b) in got.iter().zip(base.iter()) {
            assert!((g - (b + 2.5)).abs() < 1e-5, "got {g} want {}", b + 2.5);
        }
    }

    #[test]
    fn int8_matches_fp32() {
        // LINN2 (int8 weights, dequantized at load) vs LINN1 from the same
        // .pt: absolute logit agreement (near-zero cells make relative
        // tolerance meaningless) plus identical argmax (the policy claim).
        let dir = env!("CARGO_MANIFEST_DIR");
        let a = Nano::load(&format!("{dir}/src/testdata/cond_parity.bin")).unwrap();
        let b = Nano::load(&format!("{dir}/src/testdata/cond_parity_int8.bin")).unwrap();
        let raw = std::fs::read_to_string(format!("{dir}/src/testdata/cond_parity.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let x: Vec<f32> = v["x"].as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
        let fa = a.forward_full(&x, Some(2));
        let fb = b.forward_full(&x, Some(2));
        let mut worst = 0.0f32;
        for (g, w) in fa.out.from.iter().zip(fb.out.from.iter())
            .chain(fa.out.to.iter().zip(fb.out.to.iter()))
            .chain(fa.feat.iter().zip(fb.feat.iter()))
        {
            worst = worst.max((g - w).abs());
        }
        assert!(worst <= 0.3, "max abs drift {worst}");
        assert!((fa.out.cp - fb.out.cp).abs() <= 0.05, "cp {} vs {}", fa.out.cp, fb.out.cp);
        // Same best move over the legal list.
        let board: Board = v["fen"].as_str().unwrap().parse().unwrap();
        let mut legal = Vec::new();
        board.generate_moves(|pms| {
            legal.extend(pms);
            false
        });
        let la = a.legal_logits_full(&fa, false, &board, &legal);
        let lb = b.legal_logits_full(&fb, false, &board, &legal);
        let arg = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
        assert_eq!(arg(&la), arg(&lb), "top-1 move differs after int8");
    }

    #[test]
    fn python_parity_threat_planes() {
        // Fixtures from threat.py on 30 scale10k FENs (mixed stm). Planes 12-16
        // are binary (exact match); plane 17 is value/9 vs training's
        // round(v/9*255)/255 (tolerance 0.003 = quantization + fp error).
        // This also covers black-stm mirroring (fixtures contain both).
        let dir = env!("CARGO_MANIFEST_DIR");
        let raw = std::fs::read_to_string(format!("{dir}/src/testdata/threat_parity.json")).unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
        assert_eq!(rows.len(), 30);
        for r in &rows {
            let board: Board = r["fen"].as_str().unwrap().parse().unwrap();
            let p = encode_planes(&board);
            let exp: Vec<u64> = r["threat"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap()).collect();
            assert_eq!(exp.len(), 6 * SQ);
            for pl in 0..5 {
                for i in 0..SQ {
                    let got = p[(12 + pl) * SQ + i];
                    let want = exp[pl * SQ + i] as f32;
                    assert!(got == want, "fen {} plane {} sq {}: got {got} want {want}", r["fen"], 12 + pl, i);
                }
            }
            for i in 0..SQ {
                let got = p[17 * SQ + i];
                let want = exp[5 * SQ + i] as f32 / 255.0;
                assert!((got - want).abs() <= 0.003, "fen {} plane17 sq {}: got {got} want {want}", r["fen"], i);
            }
        }
    }
    #[test]
    fn python_parity_cond_film() {
        // End-to-end port proof: fixtures generated by cond_nano.py
        // (seed 0, film/=0, depth idx 2) + export_nano.py. Compares head maps,
        // value, and the full per-move logits (factorized + cond correction).
        let dir = env!("CARGO_MANIFEST_DIR");
        let net = Nano::load(&format!("{dir}/src/testdata/cond_parity.bin")).unwrap();
        assert_eq!((net.blocks, net.ch, net.n_depths, net.cond_hidden), (6, 64, 4, 32));
        let raw = std::fs::read_to_string(format!("{dir}/src/testdata/cond_parity.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let x: Vec<f32> = v["x"].as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
        let d = v["d"].as_u64().unwrap() as usize;
        let full = net.forward_full(&x, Some(d));
        let close = |a: f32, b: f64, tol: f32| (a - b as f32).abs() <= tol;
        for (i, e) in v["from"].as_array().unwrap().iter().enumerate() {
            assert!(close(full.out.from[i], e.as_f64().unwrap(), 2e-4), "from[{i}]");
        }
        for (i, e) in v["to"].as_array().unwrap().iter().enumerate() {
            assert!(close(full.out.to[i], e.as_f64().unwrap(), 2e-4), "to[{i}]");
        }
        for (i, e) in v["promo"].as_array().unwrap().iter().enumerate() {
            assert!(close(full.out.promo[i], e.as_f64().unwrap(), 2e-4), "promo[{i}]");
        }
        for (i, e) in v["wdl"].as_array().unwrap().iter().enumerate() {
            assert!(close(full.out.wdl[i], e.as_f64().unwrap(), 2e-4), "wdl[{i}]");
        }
        assert!(close(full.out.cp, v["cp"].as_f64().unwrap(), 2e-4), "cp");
        // Per-move full logits over the position's legal list, keyed by UCI.
        let board: Board = v["fen"].as_str().unwrap().parse().unwrap();
        let mut legal = Vec::new();
        board.generate_moves(|pms| {
            legal.extend(pms);
            false
        });
        let got = net.legal_logits_full(&full, false, &board, &legal);
        let exp = v["full"].as_object().unwrap();
        assert_eq!(got.len(), exp.len());
        for (m, g) in legal.iter().zip(got.iter()) {
            let u = m.to_string();
            let e = exp.get(&u).unwrap_or_else(|| panic!("missing uci {u}")).as_f64().unwrap();
            assert!(close(*g, e, 1e-3), "{u}: got {g} want {e}");
        }
    }

    #[test]
    fn factorized_file_falls_back_exactly() {
        // No cond tensors -> full path must equal the free function bit-for-bit.
        let net = tiny_net();
        let h = HistoryBoard::startpos();
        let legal = h.legal_moves();
        let full = net.forward_full(&vec![1.0; PLANES * SQ], None);
        let a = legal_logits(&full.out, false, h.board(), &legal);
        let b = net.legal_logits_full(&full, false, h.board(), &legal);
        assert_eq!(a, b);
    }
    #[test]
    fn castle_gathers_training_squares() {
        // Kiwipete-ish: white can castle both sides; cozy encodes e1h1/e1a1
        // but the net learned e1g1/e1c1. Boost to[g1] must land on O-O.
        let b: Board = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
            .parse()
            .unwrap();
        let mut legal = Vec::new();
        b.generate_moves(|pm| {
            legal.extend(pm);
            false
        });
        let sq = |s: &str| -> usize {
            ((s.as_bytes()[0] - b'a') + (s.as_bytes()[1] - b'1') * 8) as usize
        };
        let mut out = NanoOutput {
            from: [0.0; 64],
            to: [0.0; 64],
            promo: [0.0; 5],
            wdl: [0.0; 3],
            cp: 0.0,
        };
        out.from[sq("e1")] = 10.0;
        out.to[sq("g1")] = 10.0;
        let logits = legal_logits(&out, false, &b, &legal);
        let at = |u: &str| {
            logits[legal.iter().position(|&m| m == u.parse().unwrap()).unwrap()]
        };
        // cozy short/long castles are e1h1/e1a1; both must gather via the
        // training squares g1/c1. Exact values (a tie-break pass would hide
        // a dead normalization — which is how the ==2 version shipped).
        assert_eq!(at("e1h1"), 20.0, "O-O must gather to[g1]");
        assert_eq!(at("e1a1"), 10.0, "O-O-O gathers to[c1]=0 + from[e1]=10");
        // cozy short castle is e1h1; it must win via the g1 mass.
        let oo: Move = "e1h1".parse().unwrap();
        let i = legal.iter().position(|&m| m == oo).unwrap();
        assert_eq!(crate::policy::argmax_index(&logits), i);
    }
}
