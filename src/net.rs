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
#[derive(Debug, Clone)]
pub struct Nano {
    pub blocks: usize,
    pub ch: usize,
    pub se: usize,
    map: HashMap<String, Tensor>,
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

    /// Load a `LINN1` file; infers (blocks, ch, se) from tensor shapes and
    /// validates every expected tensor is present with exact dims.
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
        if take(&mut off, 5)? != b"LINN1" {
            return Err("bad magic (want LINN1)".to_string());
        }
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
            let num: usize = dims.iter().product();
            let raw = take(&mut off, num * 4)?;
            let mut data = Vec::with_capacity(num);
            for w in raw.chunks_exact(4) {
                data.push(f32::from_le_bytes(w.try_into().unwrap()));
            }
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
        let net = Nano { blocks, ch, se, map };
        net.validate()?;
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

    /// Forward: [104,8,8] f32 (plane 101 pre-scaled /100, see [`encode_planes`]).
    pub fn forward(&self, input: &[f32]) -> NanoOutput {
        assert_eq!(input.len(), PLANES * SQ, "want 104 planes");
        let (ch, se) = (self.ch, self.se);
        let mut h = relu(&conv(input, self.get(&stem_name()), PLANES, ch, 3, 1));
        for b in 0..self.blocks {
            let p = format!("torso.{b}");
            let y1 = relu(&conv(&h, self.get(&format!("{p}.c1.weight")), ch, ch, 3, 1));
            let y2 = conv(&y1, self.get(&format!("{p}.c2.weight")), ch, ch, 3, 1);
            let gap = gap(&y2, ch);
            let z = relu(&linear(&gap, self.get(&format!("{p}.se1.weight")), self.get(&format!("{p}.se1.bias")), ch, se));
            let s = linear(&z, self.get(&format!("{p}.se2.weight")), self.get(&format!("{p}.se2.bias")), se, ch);
            for c in 0..ch {
                let sc = sigmoid(s[c]);
                for i in 0..SQ {
                    h[c * SQ + i] = (h[c * SQ + i] + y2[c * SQ + i] * sc).max(0.0);
                }
            }
        }
        let f = add_bias(conv(&h, self.get("p_from.weight"), ch, 1, 1, 0), self.get("p_from.bias"));
        let t = add_bias(conv(&h, self.get("p_to.weight"), ch, 1, 1, 0), self.get("p_to.bias"));
        let g = gap(&h, ch);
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
        out
    }
}

/// 2D conv (8x8, square kernel, symmetric pad), biasless. Weight [o,c,k,k].
fn conv(x: &[f32], w: &[f32], c_in: usize, c_out: usize, k: usize, pad: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; c_out * SQ];
    for o in 0..c_out {
        for yy in 0..8 {
            for xx in 0..8 {
                let mut acc = 0.0f32;
                for c in 0..c_in {
                    for ky in 0..k {
                        let iy = yy as isize + ky as isize - pad as isize;
                        if iy < 0 || iy > 7 {
                            continue;
                        }
                        for kx in 0..k {
                            let ix = xx as isize + kx as isize - pad as isize;
                            if ix < 0 || ix > 7 {
                                continue;
                            }
                            acc += x[c * SQ + iy as usize * 8 + ix as usize]
                                * w[((o * c_in + c) * k + ky) * k + kx];
                        }
                    }
                }
                y[o * SQ + yy * 8 + xx] = acc;
            }
        }
    }
    y
}

/// y[o] = sum_i w[o*in+i] x[i] + b[o].
fn linear(x: &[f32], w: &[f32], b: &[f32], n_in: usize, n_out: usize) -> Vec<f32> {
    assert_eq!(x.len(), n_in);
    assert_eq!(w.len(), n_out * n_in);
    assert_eq!(b.len(), n_out);
    (0..n_out)
        .map(|o| {
            let mut acc = b[o];
            for i in 0..n_in {
                acc += w[o * n_in + i] * x[i];
            }
            acc
        })
        .collect()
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
/// stored uint8 by 100 — same value). History (12-95) and reps (102-103) are
/// zero in v1 (isolated positions, same bootstrap as Lc0-T60 supervised).
pub fn encode_planes(board: &Board) -> Vec<f32> {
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
    p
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

/// Gather factorized logits over the LEGAL list: logit = F[from] + T[to] + P[promo].
/// Squares are mapped to stm-oriented coords (mirrored when black is to move),
/// matching the training labels. Castle moves arrive king-captures-rook
/// (`e1h1`) from cozy movegen but were labeled king-destination (`e1g1`) in
/// training — normalize before gathering or the castle prior mass is lost.
/// Output aligns with `legal` — feed straight to `policy::softmax_over_legal`.
pub fn legal_logits(
    out: &NanoOutput,
    black_stm: bool,
    board: &Board,
    legal: &[Move],
) -> Vec<f32> {
    use cozy_chess::Piece;
    legal
        .iter()
        .map(|m| {
            let (mut f, mut t) = (sq_idx(m.from), sq_idx(m.to));
            // Castle normalization first (standard squares), mirror second.
            if board.piece_on(m.from) == Some(Piece::King) {
                let (ff, tf) = (f % 8, t % 8);
                if f / 8 == t / 8 && tf.abs_diff(ff) == 2 {
                    let dest = if tf > ff { 6 } else { 2 }; // g- / c-file
                    t = f / 8 * 8 + dest;
                }
            }
            if black_stm {
                f = mirror_idx(f);
                t = mirror_idx(t);
            }
            out.from[f] + out.to[t] + out.promo[promo_idx(m)]
        })
        .collect()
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
            assert_eq!(v.len(), dims.iter().product());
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
        let net = Nano { blocks: bl, ch, se, map };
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
        for pl in [12, 50, 95, 102, 103] {
            assert_eq!(sum(pl), 0.0); // history/rep zero in v1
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
        // cozy short castle is e1h1; it must win via the g1 mass.
        let oo: Move = "e1h1".parse().unwrap();
        let i = legal.iter().position(|&m| m == oo).unwrap();
        assert_eq!(crate::policy::argmax_index(&logits), i);
    }
}
