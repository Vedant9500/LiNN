#!/usr/bin/env python3
"""Staged depth-curriculum training: blind ablation vs depth-aware (isolated).

Answers the user's question with numbers:
  A) blind net, mixed depths  -> measures confusion (same FEN, 4 targets)
  B) depth-aware (FiLM), mixed -> measures whether conditioning resolves it
  C) staged curriculum d4 -> +d6 -> +d8 -> +d10 (depth-aware, keep old mixed
     in = anti-forgetting, mirrors league R2), per-depth top1-agree tracked.

Targets per row: policy soft-CE over SF top-3 (softmax cp/200) + value MSE
tanh(top1/800). Same loss as train_probe.py, plus depth idx per row.

Usage:
  python3 train_depth.py --chains out/scale10k.jsonl --epochs-per-stage 3
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))
sys.path.insert(0, HERE)
from dataset import encode_line
from model_nano import Nano
from depth_nano import DepthNano, DEPTHS, DEEP_DEPTHS, LICH_DEPTHS, make_depth_map, depth_to_idx
from cond_nano import CondDepthNano
from cond_micro import CondMicroFiLM
from threat import threat_planes_stm


def resolve_depths(s):
    s = s.strip().lower()
    if s == "shallow":
        return list(DEPTHS)
    if s == "deep":
        return list(DEEP_DEPTHS)
    if s == "lich":
        return list(LICH_DEPTHS)
    return [int(x) for x in s.split(",")]


def bucket_depth(d, depths):
    """Nearest-bucket with decade cap: d>=60 -> 60 slot (long tail)."""
    if d >= depths[-1]:
        return depths[-1]
    return min(depths, key=lambda b: abs(b - d))


def mirror_uci(uci):
    mv = chess.Move.from_uci(uci)
    f = chess.square_mirror(mv.from_square)
    t = chess.square_mirror(mv.to_square)
    s = chess.square_name(f) + chess.square_name(t)
    if mv.promotion:
        s += chess.piece_symbol(mv.promotion)
    return s


def pv_rows(r, depth_idx, raw_depth, group, pv_plies, mirror_row=False):
    """Walk the top-1 PV into (position -> next-move) rows (chain-distill).

    Each extra row: PI = single hard target (the PV continuation), value
    weight 0 (puzzle-style: PV nodes carry no SF score, and fabricating one
    would teach the wrong eval — policy-only). stm_cp is still flipped per
    ply so the column stays well-formed, but VW=0 keeps it out of the loss.
    Group key = root FEN: PV nodes never strand across train/val (R10).
    Mirror rows mirror each token (same rule as the root mirror path).
    Returns list of 5-tuples (..., val_w); root rows use val_w=1.0."""
    out = []
    pv = (r["moves"][0].get("pv") or [])[:pv_plies + 1]
    if len(pv) < 2:
        return out
    try:
        b = chess.Board(r["fen"])
        if mirror_row:
            b = b.mirror()
        # Apply the root move first (== the row's own target), then emit rows
        # for each subsequent PV ply.
        first = mirror_uci(pv[0]) if mirror_row else pv[0]
        mv0 = chess.Move.from_uci(first)
        if mv0 not in b.legal_moves:
            return out
        b.push(mv0)
        for tok in pv[1:]:
            if mirror_row:
                tok = mirror_uci(tok)
            try:
                mv = chess.Move.from_uci(tok)
            except ValueError:
                break
            if mv not in b.legal_moves:
                break  # trust-but-verify: never train on illegal tails
            enc = f"{b.fen()}|{tok}|0|0.5|puzzle|PI={tok}:1000"
            out.append((enc, depth_idx, raw_depth, group, 0.0))
            b.push(mv)
    except Exception:
        pass
    return out


def _promo_cp(promotion):
    import chess
    return {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3,
            chess.QUEEN: 4}.get(promotion, 0)


def parse_neg_uci(uci_list, fen_s):
    """Bottom-PV UCIs (original-FEN coords) -> stm-canonical (from,to,promo).

    Same mirror rule as encode_line: black-stm boards train mirrored, so the
    exclusion set and the stored indices must match the encoded frame."""
    import chess
    out = []
    try:
        mirrored = (chess.Board(fen_s).turn == chess.BLACK)
    except Exception:
        return out
    for u in uci_list or []:
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            continue
        cf, ct = mv.from_square, mv.to_square
        if mirrored:
            cf = chess.square_mirror(cf)
            ct = chess.square_mirror(ct)
        out.append((cf, ct, _promo_cp(mv.promotion)))
    return out


def load_all(path, depths, dmap, mirror=False, pv_plies=0):
    """-> list of (encode_input_line, depth_idx, raw_depth, group[, val_w]).

    val_w defaults 1.0 (only PV rows carry 0.0). Tuple length varies, so all
    downstream access uses r[0..3] positionally and vw(r) for the weight.
    group = original FEN: mirror pairs share it so fen_split can never
    strand mirrors across train/val (R10, same as aug_policy G rule).
    paths may be comma-separated (e.g. scale10k + scale20k).
    Lichess rows (depth 20-245) are bucketed via bucket_depth; our rows
    (depth 4-14) map exactly."""
    dset = set(depths)
    rows = []
    n_mbad = n_bucket = 0
    for p in path.split(","):
        for line in open(p.strip()):
            r = json.loads(line)
            if r["depth"] not in dset:
                if max(depths) >= 60 and r["depth"] >= 20:
                    r = dict(r, depth=bucket_depth(r["depth"], depths))
                    n_bucket += 1
                else:
                    continue
            ms = r["moves"][:3]
            if len(ms) < 2:
                continue
            cps = [m["stm_cp"] for m in ms]
            mx = max(cps)
            w = [math.exp((c - mx) / 200.0) for c in cps]
            s = sum(w)
            pi = " ".join(f"{m['move']}:{max(1, int(w[i] / s * 1000))}" for i, m in enumerate(ms))
            top1 = ms[0]
            enc_line = f"{r['fen']}|{top1['move']}|{top1['stm_cp']}|0.5|game|PI={pi}"
            di = depth_to_idx(r["depth"], depths, dmap)
            bottom = [m["move"] for m in r["moves"][3:5]]
            rows.append((enc_line, di, r["depth"], r["fen"], 1.0, bottom))
            if pv_plies > 0:
                rows.extend(pv_rows(r, di, r["depth"], r["fen"], pv_plies))
            if mirror:
                try:
                    mb = chess.Board(r["fen"]).mirror()
                    mmoves = [(mirror_uci(m["move"]), m["stm_cp"]) for m in ms]
                    mtop = mmoves[0][0]
                    mpi = " ".join(f"{u}:{max(1, int(w[i] / s * 1000))}" for i, (u, _) in enumerate(mmoves))
                    mcp = -top1["stm_cp"]  # mirror swaps stm: negate
                    menc = f"{mb.fen()}|{mtop}|{mcp}|0.5|game|PI={mpi}"
                    # legality check (aug_policy rule: drop, never unchecked)
                    mv = chess.Move.from_uci(mtop)
                    assert mv in mb.legal_moves
                    mbottom = [mirror_uci(u) for u in [m["move"] for m in r["moves"][3:5]]]
                    rows.append((menc, depth_to_idx(r["depth"], depths, dmap), r["depth"], r["fen"], 1.0, mbottom))
                    if pv_plies > 0:
                        rows.extend(pv_rows(r, depth_to_idx(r["depth"], depths, dmap), r["depth"], r["fen"], pv_plies, mirror_row=True))
                except Exception:
                    n_mbad += 1
    if mirror:
        print(f"mirror-aug: {len(rows)} rows total, mirror_bad={n_mbad}, depth_bucketed={n_bucket}")
    return rows


def encode_to_mmap(rows, prefix, chunk=50000):
    raise NotImplementedError("superseded by --seq-chunks (simpler, same RAM profile)")


def _encode_row_worker(args):
    """Module-level (picklable) per-row encode for --encode-workers pool.

    Returns (planes, F, T, P, CP, pif, pit, pip, piw, d_idx, raw_d) or None.
    All imports are local so workers need no shared state.
    """
    import random as _random
    import hashlib as _hashlib
    import chess as _chess
    import numpy as _np
    enc_line, d_idx, raw_d, neg_mode, neg_n, threat_on = args[:6]  # vw + bottom handled by caller
    bottom_uci = args[7] if len(args) > 7 else []
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(HERE, "..", "..", "training"))
    from dataset import encode_line as _enc
    e = _enc(enc_line)
    if e is None:
        return None
    _mat = float(e[7])
    planes = _np.asarray(e[0])
    pif = list(e[11]); pit = list(e[12]); pip = list(e[13])
    piw = [float(w) for w in e[14]]
    fail = ""
    if threat_on:
        try:
            from threat import threat_planes_stm as _tp
            planes[12:18] = _tp(enc_line.split("|", 1)[0])
        except Exception as ex:
            fail += f"threat:{type(ex).__name__};"
    if neg_mode in ("random", "bottom") and neg_n > 0:
        try:
            fen_s = enc_line.split("|", 1)[0]
            b = _chess.Board(fen_s)
            mirrored = (b.turn == _chess.BLACK)
            pos = set(zip([x for x in pif if x != 255],
                          [x for x in pit if x != 255]))
            # bottom mode: SF-plausible wrong moves first (ranks 4-5), random
            # fill after; random mode: all random. Bottom UCIs arrive in
            # original-FEN coords -> parse_neg_uci canonicalizes.
            pref = parse_neg_uci(bottom_uci if neg_mode == "bottom" else [], fen_s)
            pref = [(cf, ct, cp_) for (cf, ct, cp_) in pref
                    if (cf, ct) not in pos][:neg_n]
            legal = []
            for mv in b.legal_moves:
                cf, ct = mv.from_square, mv.to_square
                if mirrored:
                    cf = _chess.square_mirror(cf)
                    ct = _chess.square_mirror(ct)
                if (cf, ct) in pos:
                    continue
                cp_ = {None: 0, _chess.KNIGHT: 1, _chess.BISHOP: 2,
                       _chess.ROOK: 3, _chess.QUEEN: 4}.get(mv.promotion, 0)
                legal.append((cf, ct, cp_))
            if legal:
                seed = _hashlib.md5(f"{fen_s}:{d_idx}:{neg_n}".encode()).hexdigest()
                rng = _random.Random(int(seed[:8], 16))
                rng.shuffle(legal)
                for (cf, ct, cp_) in pref:
                    if (cf, ct) not in [(c[0], c[1]) for c in legal]:
                        legal.insert(0, (cf, ct, cp_))
                filled = 0
                for k in range(32):
                    if filled >= min(neg_n, len(legal)):
                        break
                    if pif[k] == 255:
                        cf, ct, cp_ = legal[filled]
                        pif[k], pit[k], pip[k], piw[k] = cf, ct, cp_, 0.0
                        filled += 1
        except Exception as ex:
            fail += f"neg:{type(ex).__name__};"
    return (planes, e[1], e[2], e[3], e[6], pif, pit, pip, piw,
            d_idx, raw_d, fail, _mat)


def to_tensors(enc_rows, chunk=50000, neg_mode="none", neg_n=2, threat_on=False,
               workers=0):
    """CPU-resident tensors, STREAMING encode (no full-tuple list).

    OOM history: v1 held all 16-tuples in `enc` (530k rows peaked >9GB —
    per-row numpy planes + python-chess garbage). This version encodes in
    50k-row slices and appends directly into preallocated numpy arrays, then
    converts once. Peak = one slice (~0.5GB) + final tensors.

    X stays uint8 on CPU (same as league MM in train_nano.py); upcast +
    plane-101 decode happens per-batch on GPU in batch_to().

    neg_mode="random": append neg_n random legal non-top3 moves per row as
    PI candidates with target weight 0 (contrastive denominator signal).
    Done POST-encode (dataset.parse_pi drops ":0" tokens, so stuffing
    negatives into the PI string would silently vanish). Deterministic per
    (fen,pos) via md5 so train/val negatives are stable across runs.
    threat_on: fill planes 12-17 with threat.py stm-oriented attack/hanging
    maps (history slot 0, ZERO in v1). Computed from the enc_line FEN
    (actual board, not the mirror-group key in r[3])."""
    import gc
    import hashlib
    import chess
    from dataset import encode_line
    from collections import Counter
    n = len(enc_rows)
    fails = Counter()
    if workers and workers > 1:
        # Parallel CPU encode (threat + neg legal-gen are python-chess bound).
        # Chunked Pool.map keeps peak at one 50k slice plus final tensors.
        from multiprocessing import Pool
        payload = [(s[0], s[1], s[2], neg_mode, neg_n, threat_on, (s[4] if len(s) > 4 else 1.0), (s[5] if len(s) > 5 else [])) for s in enc_rows]
        X = np.empty((n, 104, 8, 8), np.uint8)
        F = np.empty(n, np.uint8); TT = np.empty(n, np.uint8)
        P = np.empty(n, np.uint8); CP = np.empty(n, np.float32)
        PIF = np.empty((n, 32), np.uint8); PIT = np.empty((n, 32), np.uint8)
        PIP = np.empty((n, 32), np.uint8); PIW = np.empty((n, 32), np.float32)
        DD = np.empty(n, np.int64); DRAW = np.empty(n, np.int64)
        MAT = np.empty(n, np.float32)
        VW = np.empty(n, np.float32)
        kept = 0
        with Pool(workers) as pool:
            for off in range(0, n, chunk):
                recs = pool.map(_encode_row_worker, payload[off:off + chunk], chunksize=500)
                for rec, pw in zip(recs, payload[off:off + chunk]):
                    if rec is None:
                        continue
                    (pl, f, t, p, cp, pif, pit, pip, piw, di, rd, fl, mt) = rec
                    MAT[kept] = mt
                    VW[kept] = pw[6]
                    if fl:
                        fails[fl] += 1
                    X[kept] = pl
                    F[kept] = f; TT[kept] = t; P[kept] = p; CP[kept] = cp
                    PIF[kept] = np.asarray(pif, np.uint8); PIT[kept] = np.asarray(pit, np.uint8)
                    PIP[kept] = np.asarray(pip, np.uint8); PIW[kept] = np.asarray(piw, np.float32)
                    DD[kept] = di; DRAW[kept] = rd
                    kept += 1
                del recs
                gc.collect()
                print(f"  encode [{min(off+chunk,n)}/{n}] kept={kept}", flush=True)
        print(f"encoded {kept}/{n} fails={dict(fails)}", flush=True)
        out = {
            "X": torch.from_numpy(X[:kept]),
            "F": torch.from_numpy(F[:kept].astype(np.int64)),
            "T": torch.from_numpy(TT[:kept].astype(np.int64)),
            "P": torch.from_numpy(P[:kept].astype(np.int64)),
            "PIF": torch.from_numpy(PIF[:kept]).long(),
            "PIT": torch.from_numpy(PIT[:kept]).long(),
            "PIP": torch.from_numpy(PIP[:kept]).long(),
            "PIW": torch.from_numpy(PIW[:kept]),
            "CP": torch.from_numpy(CP[:kept]),
            "MAT": torch.from_numpy(MAT[:kept]),
            "VW": torch.from_numpy(VW[:kept]),
            "D": torch.from_numpy(DD[:kept]),
            "Draw": DRAW[:kept],
            "RawDepth": DRAW[:kept],  # alias: "Draw" is a legacy misnomer (stores raw depth, used for staged masks)
        }
        return out
    X = np.empty((n, 104, 8, 8), np.uint8)
    F = np.empty(n, np.uint8); TT = np.empty(n, np.uint8)
    P = np.empty(n, np.uint8); CP = np.empty(n, np.float32)
    PIF = np.empty((n, 32), np.uint8); PIT = np.empty((n, 32), np.uint8)
    PIP = np.empty((n, 32), np.uint8); PIW = np.empty((n, 32), np.float32)
    DD = np.empty(n, np.int64); DRAW = np.empty(n, np.int64)
    MAT = np.empty(n, np.float32)
    VW = np.empty(n, np.float32)
    kept = 0
    for off in range(0, n, chunk):
        sl = enc_rows[off:off + chunk]
        for e, r in zip([encode_line(s[0]) for s in sl], sl):
            if e is None:
                continue
            X[kept] = e[0]
            F[kept] = e[1]; TT[kept] = e[2]; P[kept] = e[3]; CP[kept] = e[6]
            MAT[kept] = e[7]
            VW[kept] = r[4] if len(r) > 4 else 1.0
            pif = list(e[11]); pit = list(e[12])
            pip = list(e[13]); piw = [float(w) for w in e[14]]
            if threat_on:
                try:
                    fen_s = r[0].split("|", 1)[0]
                    X[kept, 12:18] = threat_planes_stm(fen_s)
                except Exception as ex:
                    fails[f"threat:{type(ex).__name__}"] += 1
            if neg_mode in ("random", "bottom") and neg_n > 0:
                try:
                    fen_s = r[0].split("|", 1)[0]
                    b = chess.Board(fen_s)
                    # mirror to stm-canonical like encode_line, so exclusion
                    # set matches the encoded (possibly mirrored) indices.
                    mirrored = (b.turn == chess.BLACK)
                    pos = set(zip([x for x in pif if x != 255],
                                  [x for x in pit if x != 255]))
                    # bottom mode: SF ranks 4-5 first (parsed to stm frame),
                    # random fill after. promo ignored for exclusion (rare).
                    pref = parse_neg_uci((r[5] if len(r) > 5 else []) if neg_mode == "bottom" else [], fen_s)
                    pref = [(cf, ct, cp_) for (cf, ct, cp_) in pref
                            if (cf, ct) not in pos][:neg_n]
                    # promo ignored for exclusion (rare); from/to collision
                    # is enough to avoid duplicating a positive.
                    legal = []
                    for mv in b.legal_moves:
                        cf, ct = mv.from_square, mv.to_square
                        if mirrored:
                            cf = chess.square_mirror(cf)
                            ct = chess.square_mirror(ct)
                        if (cf, ct) in pos:
                            continue
                        cp_ = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
                               chess.ROOK: 3, chess.QUEEN: 4}.get(mv.promotion, 0)
                        legal.append((cf, ct, cp_))
                    if legal:
                        seed = hashlib.md5(f"{fen_s}:{r[1]}:{neg_n}".encode()).hexdigest()
                        rng = random.Random(int(seed[:8], 16))
                        rng.shuffle(legal)
                        for (cf, ct, cp_) in pref:
                            if (cf, ct) not in [(c[0], c[1]) for c in legal]:
                                legal.insert(0, (cf, ct, cp_))
                        filled = 0
                        for k in range(32):
                            if filled >= min(neg_n, len(legal)):
                                break
                            if pif[k] == 255:
                                cf, ct, cp_ = legal[filled]
                                pif[k], pit[k], pip[k], piw[k] = cf, ct, cp_, 0.0
                                filled += 1
                except Exception as ex:
                    fails[f"neg:{type(ex).__name__}"] += 1
            PIF[kept] = np.asarray(pif, np.uint8); PIT[kept] = np.asarray(pit, np.uint8)
            PIP[kept] = np.asarray(pip, np.uint8); PIW[kept] = np.asarray(piw, np.float32)
            DD[kept] = r[1]; DRAW[kept] = r[2]
            kept += 1
        del sl
        gc.collect()
        print(f"  encode [{min(off+chunk,n)}/{n}] kept={kept}", flush=True)
    print(f"encoded {kept}/{n} fails={dict(fails)}", flush=True)
    out = {
        "X": torch.from_numpy(X[:kept]),
        "F": torch.from_numpy(F[:kept].astype(np.int64)),
        "T": torch.from_numpy(TT[:kept].astype(np.int64)),
        "P": torch.from_numpy(P[:kept].astype(np.int64)),
        "PIF": torch.from_numpy(PIF[:kept]).long(),
        "PIT": torch.from_numpy(PIT[:kept]).long(),
        "PIP": torch.from_numpy(PIP[:kept]).long(),
        "PIW": torch.from_numpy(PIW[:kept]),
        "CP": torch.from_numpy(CP[:kept]),
        "MAT": torch.from_numpy(MAT[:kept]),
        "VW": torch.from_numpy(VW[:kept]),
        "D": torch.from_numpy(DD[:kept]),
        "Draw": DRAW[:kept],
        "RawDepth": DRAW[:kept],  # alias: "Draw" is a legacy misnomer (stores raw depth, used for staged masks)
    }
    return out


def batch_to(T, idx, dev):
    """Slice CPU tensors -> GPU batch (X upcast fp32 + plane decodes)."""
    xb = T["X"][idx].to(dev, dtype=torch.float32, non_blocking=True)
    xb[:, 101] /= 100.0
    # threat plane 17 is capturable-value x255 (threat.py); scale to 0-1 like
    # plane 101. No-op on v1 rows (plane 17 is zero there). Planes 12-16 are
    # binary 0/1 and must NOT be scaled.
    xb[:, 17] /= 255.0
    return {
        "X": xb,
        "F": T["F"][idx].to(dev, non_blocking=True),
        "T": T["T"][idx].to(dev, non_blocking=True),
        "P": T["P"][idx].to(dev, non_blocking=True),
        "PIF": T["PIF"][idx].to(dev, non_blocking=True),
        "PIT": T["PIT"][idx].to(dev, non_blocking=True),
        "PIP": T["PIP"][idx].to(dev, non_blocking=True),
        "PIW": T["PIW"][idx].to(dev, non_blocking=True),
        "CP": T["CP"][idx].to(dev, non_blocking=True),
        "MAT": T["MAT"][idx].to(dev, non_blocking=True),
        "VW": T["VW"][idx].to(dev, non_blocking=True),
        "D": T["D"][idx].to(dev, non_blocking=True),
    }


def soft_policy_loss(m_out, PIF, PIT, PIP, PIW, depth=None, plain=False):
    f, t, p, wdl, v = m_out[:5]
    logf, logt, logpp = f.log_softmax(1), t.log_softmax(1), p.log_softmax(1)
    pmask = (PIF != 255).float()
    cand = (logf.gather(1, PIF.clamp(0, 63)) + logt.gather(1, PIT.clamp(0, 63))
            + 0.2 * logpp.gather(1, PIP.clamp(0, 4))) * pmask
    return -(cand * PIW).sum(1) / PIW.sum(1).clamp_min(1e-6), v


def candidate_logits(f, t, p, corr, PIF, PIT, PIP):
    """Full per-candidate logits [B,K]: F[from]+T[to]+0.2*P[promo]+C."""
    base = (f.gather(1, PIF.clamp(0, 63)) + t.gather(1, PIT.clamp(0, 63))
            + 0.2 * p.gather(1, PIP.clamp(0, 4)))
    if corr is not None:
        base = base + corr
    return torch.where(PIF != 255, base, torch.full_like(base, -1e9))


MATE_CP_FLOOR = 50000.0  # |stm_cp| above this is a mapped mate (100000-100N); real evals never reach it


def soft_wdl_from_cp(cp):
    """cp (stm, float tensor) -> soft (p_win, p_draw, p_loss) [B,3].

    Chains rows carry no game results (res 0.5 dummy -> wdl=draw always), so
    the WDL head would train on a constant without this. Derive a calibrated
    soft target from the teacher cp instead (Lc0/SF-WDL idea: decisive vs
    drawish positions separate even at equal cp distance):
      p_win  = sigmoid((cp-50)/150), p_loss = sigmoid((-cp-50)/150),
      p_draw = clamp(1-p_win-p_loss, 0, 1), renormalized (≈17% draw at
      equality, ~7% at +300, ~0% at +800 — dead zone ±50cp).
    Mates (|cp|>floor) -> hard win/loss. No new labels needed.
    Refs: official-stockfish/WDL_model, lc0 WDL head.
    """
    import torch as _t
    ab = cp.abs()
    pw = _t.sigmoid((cp - 50.0) / 150.0)
    pl = _t.sigmoid((-cp - 50.0) / 150.0)
    pd = (1.0 - pw - pl).clamp_min(0.0)
    soft = _t.stack([pw, pd, pl], dim=1)
    soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-6)
    hard_w = _t.zeros_like(soft)
    hard_w[:, 0] = 1.0
    hard_l = _t.zeros_like(soft)
    hard_l[:, 2] = 1.0
    is_mate = ab > MATE_CP_FLOOR
    soft = _t.where(is_mate.unsqueeze(1) & (cp.unsqueeze(1) > 0), hard_w, soft)
    soft = _t.where(is_mate.unsqueeze(1) & (cp.unsqueeze(1) < 0), hard_l, soft)
    return soft


def value_target(cp, mate_value="tanh"):
    """Value target in tanh space. tanh: tanh(cp/800) (mates saturate at 1.0,
    same as +15 pawns — no urgency gradient). urgency: mate rows map to
    sign*(1-min(N,95)/100) so mate-in-4 (0.96) outranks mate-in-50 (0.5) and the
    net learns to prefer faster mates; non-mates unchanged."""
    base = torch.tanh(cp / 800.0)
    if mate_value != "urgency":
        return base
    ab = cp.abs()
    n = ((100000.0 - ab) / 100.0).clamp_min(0.0)
    urg = torch.sign(cp) * (1.0 - n.clamp_max(95.0) / 100.0)
    return torch.where(ab > MATE_CP_FLOOR, urg, base)


def candidate_ce_loss(f, t, p, corr, PIF, PIT, PIP, PIW):
    """Soft CE over candidates (positives carry mass, negatives 0).
    Negatives appear in the softmax denominator -> explicit push-down,
    which the factorized sum-of-logsoftmax loss cannot express (0-weight
    rows contribute 0 there). Target PIW must already be normalized over
    positives (load_all guarantees this; negatives are exactly 0)."""
    l = candidate_logits(f, t, p, corr, PIF, PIT, PIP)
    logp = l.log_softmax(1)
    denom = PIW.sum(1).clamp_min(1e-6)
    return -(logp * PIW).sum(1) / denom


def run_epoch(m, T, opt, batch, aware, ent_coef=0.0, dev=None, use_cand=False,
              scaler=None, mate_value="tanh", value_loss="mse", mat_w=0.0, amp_dtype="fp16",
              value_w=0.15, wdl_w=0.0):
    m.train()
    dev = dev or next(m.parameters()).device
    n = len(T["X"])
    perm = torch.randperm(n)
    tot = 0.0
    is_cond = hasattr(m, "forward_candidates")
    use_bf16 = amp_dtype == "bf16" and dev.type == "cuda"
    use_amp = (scaler is not None or use_bf16) and dev.type == "cuda"
    for i in range(0, n, batch):
        idx = perm[i:i + batch]
        B = batch_to(T, idx, dev)
        opt.zero_grad()
        if use_amp:
            ac = torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
            with ac:
                lpol_mean, lval, lmat, lwdl = _forward_losses(m, B, aware, is_cond, use_cand, ent_coef, mate_value, value_loss, mat_w, wdl_w)
                loss = lpol_mean + value_w * lval + wdl_w * lwdl
                if lmat is not None:
                    loss = loss + mat_w * lmat
            if use_bf16:
                # bf16 has fp32 range: no loss scaling needed (unlike fp16).
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        else:
            lpol_mean, lval, lmat, lwdl = _forward_losses(m, B, aware, is_cond, use_cand, ent_coef, mate_value, value_loss, mat_w, wdl_w)
            loss = lpol_mean + value_w * lval + wdl_w * lwdl
            if lmat is not None:
                loss = loss + mat_w * lmat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        tot += loss.item() * len(idx)
    return tot / n


def _forward_losses(m, B, aware, is_cond, use_cand, ent_coef, mate_value="tanh", value_loss="mse", mat_w=0.0, wdl_w=0.0):
    """Shared forward+loss (AMP-safe: no .item(), no scaler ops inside)."""
    corr = mat = None
    if is_cond:
        if aware:
            f, t, p, wdl, v, corr, mat = m.forward_candidates(B["X"], B["D"], B["PIF"], B["PIT"])
        else:
            f, t, p, wdl, v, corr, mat = m.forward_candidates(B["X"], B["D"], B["PIF"], B["PIT"], plain=True)
        outs = (f, t, p, wdl, v)
    else:
        if aware:
            outs = m(B["X"], B["D"])
        else:
            outs = (m.forward_plain(B["X"]) if isinstance(m, DepthNano)
                    else m(B["X"]))
        f, t, p, wdl, v = outs[:5]
    if use_cand or is_cond:
        lpol = candidate_ce_loss(f, t, p, corr, B["PIF"], B["PIT"], B["PIP"], B["PIW"])
    else:
        lpol, v = soft_policy_loss(outs, B["PIF"], B["PIT"],
                                   B["PIP"], B["PIW"])
    _vt = value_target(B["CP"], mate_value)
    if value_loss == "mse":
        lval = (F.mse_loss(v, _vt, reduction="none") * B["VW"]).mean()
    else:
        lval = (F.huber_loss(v, _vt, reduction="none", delta=1.0) * B["VW"]).mean()
    lmat = None
    if mat_w > 0.0 and mat is not None:
        # Micro m_mat head: stm-rel material diff / 39 (labels free from FEN).
        # Grounds piece values (bishop=3 vs pawn=1) as a durable fact instead
        # of hoping eval correlation teaches it.
        lmat = F.mse_loss(mat, B["MAT"] / 39.0)
    if wdl_w > 0.0 and wdl is not None:
        # WDL head was dead (unpacked, never in loss): train it on a soft
        # cp-derived target (chains rows have no game results). Separates
        # decisive vs drawish positions; 0=off/repro.
        _wt = soft_wdl_from_cp(B["CP"])
        lwdl = (-(_wt * wdl.log_softmax(1)).sum(1) * B["VW"]).mean()
    else:
        lwdl = v.new_zeros(())
    if ent_coef > 0.0:
        # Anti-collapse reg (league --ent-coef): entropy bonus over the
        # from/to heads keeps the policy spread on 3x data.
        f_, t_ = outs[0], outs[1]
        ent = (-(f_.softmax(1) * f_.log_softmax(1)).sum(1)
               - (t_.softmax(1) * t_.log_softmax(1)).sum(1))
        lpol = lpol - ent_coef * ent
    return lpol.mean(), lval, lmat, lwdl.mean()


@torch.no_grad()
def per_depth_agree(m, T, aware, depths, prefix="", dev=None, chunk=4096, use_cand=False, mate_value="tanh"):
    m.eval()
    dev = dev or next(m.parameters()).device
    out = {}
    is_cond = hasattr(m, "forward_candidates")
    cand_mode = bool(use_cand or is_cond)
    for di, d in enumerate(depths):
        sel = (T["D"] == di).nonzero(as_tuple=True)[0]
        if len(sel) == 0:
            continue
        agree_n = top3_n = kl_sum = err = cnt = err_cnt = mat_err = mat_cnt = sgn_n = 0
        for i in range(0, len(sel), chunk):
            B = batch_to(T, sel[i:i + chunk], dev)
            corr = bmat = None
            if is_cond:
                if aware:
                    f, t, p, _, v, corr, bmat = m.forward_candidates(B["X"], B["D"], B["PIF"], B["PIT"])
                else:
                    f, t, p, _, v, corr, bmat = m.forward_candidates(B["X"], B["D"], B["PIF"], B["PIT"], plain=True)
            elif aware:
                f, t, p, _, v = m(B["X"], B["D"])[:5]
            elif isinstance(m, DepthNano):
                f, t, p, _, v = m.forward_plain(B["X"])[:5]
            else:
                f, t, p, _, v = m(B["X"])[:5]
            if cand_mode:
                # Inference-faithful: rank PI candidates (positives + negatives)
                # by full logit, as Rust legal_logits gathers over legal list.
                l = candidate_logits(f, t, p, corr, B["PIF"], B["PIT"], B["PIP"])
                pred = l.argmax(1)
                true = B["PIW"].argmax(1)
                agree_n += (pred == true).sum().item()
                top3 = l.topk(min(3, l.shape[1]), dim=1).indices
                top3_n += (top3 == true.unsqueeze(1)).any(1).sum().item()
                logp = l.log_softmax(1)
                tgt = B["PIW"] / B["PIW"].sum(1, keepdim=True).clamp_min(1e-6)
                kl = torch.where(tgt > 0, tgt * (tgt.clamp_min(1e-12).log() - logp), torch.zeros_like(logp))
                kl_sum += kl.sum(1).sum().item()
            else:
                agree_n += (((f.argmax(1) == B["F"]) & (t.argmax(1) == B["T"])).sum().item())
                # top3-hit via factorized candidate ranking (same PI set, corr=None)
                l = candidate_logits(f, t, p, None, B["PIF"], B["PIT"], B["PIP"])
                true = B["PIW"].argmax(1)
                top3 = l.topk(min(3, l.shape[1]), dim=1).indices
                top3_n += (top3 == true.unsqueeze(1)).any(1).sum().item()
                logp = l.log_softmax(1)
                tgt = B["PIW"] / B["PIW"].sum(1, keepdim=True).clamp_min(1e-6)
                kl = torch.where(tgt > 0, tgt * (tgt.clamp_min(1e-12).log() - logp), torch.zeros_like(logp))
                kl_sum += kl.sum(1).sum().item()
            vt = torch.tanh(B["CP"] / 800.0)
            vwmask = (B["VW"] > 0).float()
            if mate_value == "urgency":
                # mate rows excluded from cpmAE (urgency target lives in a
                # different scale); mate skill is judged by play/WAC, not cpmAE
                keep = (B["CP"].abs() <= MATE_CP_FLOOR).float() * vwmask
                err += (((v - vt).abs() * keep).sum().item())
                err_cnt += int(keep.sum().item())
                sgn_n += ((((v > 0) == (vt > 0)) * keep).sum().item())
            else:
                err += (((v - vt).abs() * vwmask).sum().item())
                err_cnt += int(vwmask.sum().item())
                sgn_n += ((((v > 0) == (vt > 0)) * vwmask).sum().item())
            cnt += len(B["X"])
            if bmat is not None:
                mat_err += ((bmat - B["MAT"] / 39.0).abs().sum().item())
                mat_cnt += len(B["X"])
        out[d] = (agree_n / max(1, cnt) * 100, err / max(1, err_cnt) * 800,
                  top3_n / max(1, cnt) * 100, kl_sum / max(1, cnt),
                  mat_err / max(1, mat_cnt) * 39.0,
                  sgn_n / max(1, err_cnt) * 100)
    return out


def fmt(agree):
    parts = []
    for d, vals in sorted(agree.items()):
        if len(vals) == 6:
            a, e, t3, kl, mm, sg = vals
            parts.append(f"d{d}: top1={a:.1f}% top3={t3:.1f}% kl={kl:.2f} cpmAE~{e:.0f} mat~{mm:.2f} sign={sg:.1f}%")
        elif len(vals) == 5:
            a, e, t3, kl, mm = vals
            parts.append(f"d{d}: top1={a:.1f}% top3={t3:.1f}% kl={kl:.2f} cpmAE~{e:.0f} mat~{mm:.2f}")
        elif len(vals) == 4:
            a, e, t3, kl = vals
            parts.append(f"d{d}: top1={a:.1f}% top3={t3:.1f}% kl={kl:.2f} cpmAE~{e:.0f}")
        else:
            a, e = vals[:2]
            parts.append(f"d{d}: top1={a:.1f}% cpmAE~{e:.0f}")
    return " ".join(parts)


def fen_split(rows, val_frac=0.1, seed=7):
    """FEN-disjoint train/val split (R10: same FEN at 4 depths never splits)."""
    import random
    fens = sorted({r[3] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(fens)
    n_val = max(1, int(len(fens) * val_frac))
    val_fens = set(fens[:n_val])
    tr = [r for r in rows if r[3] not in val_fens]
    va = [r for r in rows if r[3] in val_fens]
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="out/scale10k.jsonl")
    ap.add_argument("--mode", default="aware-mixed", choices=["blind", "aware-mixed", "staged"],
                    help="aware-mixed=default (staged leaves transient garbage value on unseen heads: cpmAE 500-800 pre-stage; blind=ablation only)")
    ap.add_argument("--epochs-per-stage", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="out/depthnano.pt")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--depths", default="shallow",
                    help="'shallow'=4,6,8,10 'deep'=10,12,14 'lich'=20,30,40,50,60 or explicit")
    ap.add_argument("--only-stage", default="",
                    help="'d40' etc: train ONLY that stage's cumulative rows (resume crashed staged run)")
    ap.add_argument("--val-file", default="",
                    help="pre-split val chains file (skips fen_split; use with make_subset.py)")
    ap.add_argument("--mirror", action="store_true",
                    help="board.mirror() aug (2x rows, R10-safe grouping)")
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--head", default="factorized", choices=["factorized", "cond"],
                    help="factorized=F[from]+T[to] baseline; cond=+MLP(h[from],h[to]) move-specific correction")
    ap.add_argument("--tier", default="nano", choices=["nano", "micro"],
                    help="nano=0.5M DepthNano/CondDepthNano; micro=2.5M CondMicroFiLM (requires --head cond: plain Micro has no depth conditioning)")
    ap.add_argument("--neg-mode", default="none", choices=["none", "random", "bottom"],
                    help="random=append neg_n random legal non-top3 moves as 0-target candidates (contrastive denominator)")
    ap.add_argument("--neg-n", type=int, default=2)
    ap.add_argument("--threat", action="store_true",
                    help="fill planes 12-17 with stm-oriented attack/hanging maps (threat.py)")
    ap.add_argument("--mate-value", default="tanh", choices=["tanh", "urgency"],
                    help="tanh=tanh(cp/800) (mates saturate at 1.0, repro); urgency=mate rows target sign*(1-N/100) so faster mates outrank slower ones")
    ap.add_argument("--ckpt", default="",
                    help="checkpoint prefix: saves {prefix}.last.pt every epoch (model+opt+epoch+best) and {prefix}.best.pt on improvement. Crash recovery via --resume.")
    ap.add_argument("--resume", default="",
                    help="resume from {ckpt}.last.pt (blind/aware-mixed only; staged keeps --only-stage)")
    ap.add_argument("--resume-lr", type=float, default=0.0,
                    help="LR override after --resume (0=keep ckpt LR). Needed because a finished cosine schedule leaves LR near-min; continuing without a boost barely learns.")
    ap.add_argument("--warm-start", default="",
                    help="model weights only (fresh optimizer/scheduler) — for finetunes on new splits, unlike --resume which restores opt state too")
    ap.add_argument("--pv-plies", type=int, default=0,
                    help="extra policy-only rows per chain from walking the top-1 PV (0=off/repro). Same-FEN group keys keep splits clean.")
    ap.add_argument("--pv-plies-val", type=int, default=0,
                    help="PV expansion for VAL rows (default 0 = root-only val: comparable across runs; PV skill is judged by probes, and full PV val blew 14GB RAM on 9M-row composites)")
    ap.add_argument("--mat-w", type=float, default=0.0,
                    help="material aux weight on Micro m_mat head (stm diff/39, labels free from FEN; 0=off/repro). Grounds piece values explicitly.")
    ap.add_argument("--value-loss", default="mse", choices=["mse", "huber"],
                    help="mse=repro; huber(delta=1.0) caps single-batch damage on bounded tanh targets (late-training value explosions like micfix ep8 loss 2608)")
    ap.add_argument("--value-w", type=float, default=0.15,
                    help="weight on cp-distill value loss (0.15=repro; 0.5 recommended on remix: value cpmAE 100-400 is the PUCT bottleneck, policy already learns)")
    ap.add_argument("--wdl-w", type=float, default=0.0,
                    help="weight on soft-WDL CE (cp-derived target, no new labels; 0=off/repro; 0.5 recommended: wakes the dead WDL head, separates decisive vs drawish)")
    ap.add_argument("--encode-workers", type=int, default=0,
                    help="parallel CPU encode processes for threat/neg rows (0=serial repro path). Compose with --seq-chunks for big data.")
    ap.add_argument("--schedule", default="none", choices=["none", "cosine"],
                    help="none=repro (constant LR); cosine=anneal over all epochs (blind/aware-mixed; staged already uses cosine)")
    ap.add_argument("--amp", action="store_true",
                    help="autocast on CUDA (2x speed on 4060; off=repro)")
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"],
                    help="bf16=fp32 range, no loss scaling (Ada-safe default); fp16=legacy GradScaler path")
    ap.add_argument("--seq-chunks", type=int, default=0,
                    help="N sequential chunks: encode+train one chunk at a time, "
                    "delete after. RAM peak = 1 chunk. One pass over chunks = 1 epoch. "
                    "E.g. 1.6M rows + 5 chunks = 320k resident (~2GB).")
    a = ap.parse_args()
    import resource as _rs
    def _rss(tag):
        print(f"[rss {tag}] {_rs.getrusage(_rs.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)
    depths = resolve_depths(a.depths)
    dmap = make_depth_map(depths)
    use_cand = bool(a.neg_mode != "none" or a.head == "cond")
    mv = a.mate_value
    vl = a.value_loss
    mw = a.mat_w
    vw = a.value_w
    ww = a.wdl_w
    print(f"depths: {depths} mirror={a.mirror} ent={a.ent_coef} wd={a.weight_decay} seq_chunks={a.seq_chunks} head={a.head} tier={a.tier} neg={a.neg_mode}x{a.neg_n} threat={a.threat} cand_loss={use_cand} pv={a.pv_plies} value_w={vw} wdl_w={ww}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"dev={dev}", flush=True)
    rows = load_all(a.chains, depths, dmap, mirror=a.mirror, pv_plies=a.pv_plies)
    print(f"rows: {len(rows)}", flush=True)
    _rss("after train load_all")
    if a.val_file:
        va_rows = load_all(a.val_file, depths, dmap, mirror=False, pv_plies=a.pv_plies_val)
        # val mirrors would leak across split; keep val unaugmented (honest).
        tr_rows = rows
        # drop any train FEN that appears in val (hash-split already disjoint,
        # this is belt-and-braces against mirror FEN collisions)
        val_fens = {r[3] for r in va_rows}
        tr_rows = [r for r in tr_rows if r[3] not in val_fens]
        print(f"train {len(tr_rows)} / val {len(va_rows)} (pre-split files, FEN-disjoint)", flush=True)
    else:
        tr_rows, va_rows = fen_split(rows, a.val_frac, a.seed)  # FEN-clean with PV rows too (shared r[3] group key)
        print(f"train {len(tr_rows)} / val {len(va_rows)} (FEN-disjoint)", flush=True)
    del rows
    import gc as _gc; _gc.collect()
    _rss("after row filtering")
    enc_kw = dict(neg_mode=a.neg_mode, neg_n=a.neg_n, threat_on=a.threat, workers=a.encode_workers)
    T = to_tensors(tr_rows, **enc_kw) if not a.seq_chunks else None
    _rss("after T encode (None if chunked)")
    V = to_tensors(va_rows, **enc_kw)
    del va_rows
    _gc.collect()
    _rss("after V encode")
    best = {"score": -1.0, "sd": None, "tag": ""}
    opt = None
    m = None
    start_ep = 0
    scaler = torch.cuda.amp.GradScaler() if (a.amp and a.amp_dtype == "fp16" and dev.type == "cuda") else None
    adt = a.amp_dtype if (a.amp and dev.type == "cuda") else "off"
    print(f"amp={a.amp and a.amp_dtype} schedule={a.schedule} ckpt={a.ckpt or 'off'} resume={a.resume or 'no'} workers={a.encode_workers}", flush=True)

    def save_ckpt(tag, ep):
        if not a.ckpt:
            return
        torch.save({"epoch": ep, "tag": tag, "mode": a.mode, "head": a.head,
                    "tier": a.tier, "model": m.state_dict(), "opt": opt.state_dict(),
                    "best": {"score": best["score"], "tag": best["tag"],
                             "sd": best["sd"]}}, f"{a.ckpt}.last.pt")
        if tag == best["tag"]:
            torch.save({"epoch": ep, "tag": tag,
                        "model": {k: v.cpu().clone() for k, v in m.state_dict().items()},
                        "best_score": best["score"]}, f"{a.ckpt}.best.pt")

    def val_tick(tag, aware):
        agree = per_depth_agree(m, V, aware, depths, use_cand=use_cand, mate_value=mv)
        score = sum(v[0] for v in agree.values()) / max(1, len(agree))
        if score > best["score"]:
            best.update(score=score, tag=tag,
                        sd={k: v.cpu().clone() for k, v in m.state_dict().items()})
            mark = " BEST"
        else:
            mark = ""
        tr_str = fmt(per_depth_agree(m, T, aware, depths, use_cand=use_cand, mate_value=mv)) if T is not None else "tr=chunked"
        print(f"{tag}: loss={loss:.4f} | {tr_str} || va {fmt(agree)}{mark}", flush=True)

    def apply_warm_start():
        if not a.warm_start:
            return
        sd = torch.load(a.warm_start, map_location=dev, weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]  # accept ckpt-style files too
        m.load_state_dict(sd)
        print(f"warm-started model weights from {a.warm_start} (fresh opt/sched)", flush=True)

    def make_model():
        if a.head == "cond":
            if a.tier == "micro":
                return CondMicroFiLM(n_depths=len(depths)).to(dev)
            return CondDepthNano(n_depths=len(depths)).to(dev)
        if a.tier == "micro":
            raise SystemExit("micro tier requires --head cond (plain Micro has no FiLM depth conditioning)")
        return None  # caller picks Nano/DepthNano per mode for repro

    def maybe_resume():
        """Load {resume}.last.pt into current m/opt; returns start epoch."""
        nonlocal start_ep, best
        if not a.resume:
            return 0
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        assert ck.get("mode", a.mode) == a.mode, f"ckpt mode {ck.get('mode')} != {a.mode}"
        assert ck.get("head", a.head) == a.head, f"ckpt head {ck.get('head')} != {a.head}"
        assert ck.get("tier", "nano") == a.tier, f"ckpt tier {ck.get('tier')} != {a.tier}"
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if a.resume_lr > 0.0:
            for pg in opt.param_groups:
                pg["lr"] = a.resume_lr
            print(f"resume LR overridden to {a.resume_lr}", flush=True)
        best = ck.get("best", best) or best
        if best.get("sd") is None and a.ckpt:
            try:
                cb = torch.load(f"{a.ckpt}.best.pt", map_location="cpu", weights_only=False)
                best["sd"] = cb["model"]
            except Exception:
                pass
        print(f"resumed {a.resume} @ep{ck['epoch']} best={best['tag']} {best['score']:.1f}%", flush=True)
        return int(ck["epoch"])

    def make_sched(steps_per_epoch):
        if a.schedule != "cosine":
            return None
        remaining = max(1, a.epochs_per_stage - start_ep)
        total = max(1, steps_per_epoch * remaining)
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)

    if a.mode == "blind":
        m = make_model() or Nano().to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        apply_warm_start()
        start_ep = maybe_resume()
        sched = make_sched(len(T["X"]) // a.batch + 1) if T is not None else None
        for ep in range(start_ep, a.epochs_per_stage):
            loss = run_epoch(m, T, opt, a.batch, aware=False, ent_coef=a.ent_coef, use_cand=use_cand, scaler=scaler, mate_value=mv, value_loss=vl, mat_w=mw, amp_dtype=adt, value_w=vw, wdl_w=ww)
            if sched is not None:
                sched.step()
            val_tick(f"blind ep{ep+1}", False)
            save_ckpt(f"blind ep{ep+1}", ep + 1)
    elif a.mode == "aware-mixed":
        m = make_model() or DepthNano(n_depths=len(depths)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        apply_warm_start()
        start_ep = maybe_resume()
        if a.seq_chunks and len(tr_rows) > 0:
            # Sequential-chunk training (OOM-proof): one chunk resident at a
            # time; a pass over all chunks = 1 epoch. Shuffle chunk order per
            # epoch; within-chunk shuffle happens in run_epoch.
            n = len(tr_rows)
            idx_all = list(range(n))
            sched = make_sched(n // a.batch + 1) if a.schedule == "cosine" else None
            for ep in range(start_ep, a.epochs_per_stage):
                random.Random(a.seed + ep).shuffle(idx_all)
                tot = 0.0
                for ci in range(a.seq_chunks):
                    print(f"[ep{ep+1} chunk {ci+1}/{a.seq_chunks}] encode...", flush=True)
                    sub = idx_all[ci::a.seq_chunks]
                    Tc = to_tensors([tr_rows[i] for i in sub], **enc_kw)
                    del sub
                    _gc.collect()
                    _rss(f"ep{ep+1} chunk{ci} encoded")
                    print(f"[ep{ep+1} chunk {ci+1}/{a.seq_chunks}] train {len(Tc['X'])} rows...", flush=True)
                    tot += run_epoch(m, Tc, opt, a.batch, aware=True,
                                     ent_coef=a.ent_coef, use_cand=use_cand, scaler=scaler, mate_value=mv, value_loss=vl, mat_w=mw, amp_dtype=adt, value_w=vw, wdl_w=ww) * len(Tc["X"])
                    del Tc
                    _gc.collect()
                    _rss(f"ep{ep+1} chunk{ci} trained")
                loss = tot / n
                if sched is not None:
                    sched.step()
                val_tick(f"aware-mixed ep{ep+1}", True)
                save_ckpt(f"aware-mixed ep{ep+1}", ep + 1)
        else:
            sched = make_sched(len(T["X"]) // a.batch + 1)
            for ep in range(start_ep, a.epochs_per_stage):
                loss = run_epoch(m, T, opt, a.batch, aware=True, ent_coef=a.ent_coef, use_cand=use_cand, scaler=scaler, mate_value=mv, value_loss=vl, mat_w=mw, amp_dtype=adt, value_w=vw, wdl_w=ww)
                if sched is not None:
                    sched.step()
                val_tick(f"aware-mixed ep{ep+1}", True)
                save_ckpt(f"aware-mixed ep{ep+1}", ep + 1)
    else:  # staged curriculum: train d4, then +d6, +d8, +d10 (old kept)
        m = make_model() or DepthNano(n_depths=len(depths)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        apply_warm_start()
        stages = [d for d in depths if not a.only_stage or d == int(a.only_stage.lstrip("d"))]
        total_steps = (len(T["X"]) // a.batch + 1) * a.epochs_per_stage * len(stages)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)
        for si, d in enumerate(depths):
            if a.only_stage and d != int(a.only_stage.lstrip("d")):
                continue
            allowed = set(depths[:depths.index(d) + 1])
            sel = torch.tensor([r in allowed for r in T["Draw"]], dtype=torch.bool)  # CPU mask (tensors CPU-resident)
            Ts = {k: (v[sel] if torch.is_tensor(v) and len(v) == len(T["X"]) else v)
                  for k, v in T.items()}
            del sel
            print(f"--- stage d{d} ({len(Ts['X'])} rows, depths {sorted(allowed)}) ---", flush=True)
            for ep in range(a.epochs_per_stage):
                loss = run_epoch(m, Ts, opt, a.batch, aware=True, ent_coef=a.ent_coef, use_cand=use_cand, scaler=scaler, mate_value=mv, value_loss=vl, mat_w=mw, amp_dtype=adt, value_w=vw, wdl_w=ww)
                sched.step()
                val_tick(f"stage-d{d} ep{ep+1}", True)
                save_ckpt(f"stage-d{d} ep{ep+1}", ep + 1)
            del Ts
    if best["sd"] is not None:
        m.load_state_dict(best["sd"])
    torch.save(m.state_dict(), a.out)
    print(f"saved {a.out} (best-val {best['tag']} mean-top1={best['score']:.1f}%)")


if __name__ == "__main__":
    main()
