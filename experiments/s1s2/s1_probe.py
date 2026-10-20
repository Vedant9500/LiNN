#!/usr/bin/env python3
"""S1 probe: mixed vs deep-only ablation, size-matched, shared val (isolated).

Thin wrapper over sf-chain-distill/train_depth.py (imports, never edits it).
Answers: does training ONLY on deep-teacher rows beat mixed-depth training
at equal data volume, judged on the deep bucket (the S1 inference target)?

Design (size-matched, shared val):
- Load lich1m chains with PI temp /200 (repro), no mirror (speed).
- ONE fen_split (seed 7) -> shared val V for both runs (honest comparison).
- Run A (mixed): seeded 30k subsample of train FENs, all raw depths.
- Run B (deep): train-FEN rows with raw depth >= 50 (~27k, same scale).
- Both: fresh plain Nano (S1 ship shape, no FiLM), blind, 3ep, lr 3e-3 const.
- Metrics: per-depth top1/top3/KL/cpmAE (train_depth.per_depth_agree) + ECE
  + mass-on-best on shared val (decision-model calibration gates).

Usage: python3 s1_probe.py [--epochs 3 --max-rows 30000 --temp 200.0]
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..", "sf-chain-distill")
sys.path.insert(0, SF)
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))

from train_depth import (  # noqa: E402 (thin-wrapper import, shared file untouched)
    to_tensors, run_epoch, per_depth_agree, candidate_logits, batch_to,
    fen_split, fmt, bucket_depth,
)
from depth_nano import LICH_DEPTHS, make_depth_map, depth_to_idx  # noqa: E402
from model_nano import Nano  # noqa: E402


def hard_pseudo_bottom(fen, exclude, n=6):
    """Near-miss distractors: captures (MVV-LVA) + promotions + checks.

    Feeds the shared `bottom` negatives path (train_depth neg-mode=bottom),
    which our 3-move rows otherwise leave empty (-> random fallback). No new
    SF queries: hardness comes from chess priors, not teacher scores.
    Returns UCI strings in original-FEN coords (parse_neg_uci canonicalizes).
    """
    import chess
    VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
           chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    try:
        b = chess.Board(fen)
    except Exception:
        return []
    caps, promos, checks = [], [], []
    for mv in b.legal_moves:
        u = mv.uci()
        if u in exclude:
            continue
        if b.is_capture(mv):
            vic = b.piece_at(mv.to_square)
            vv = VAL.get(vic.piece_type, 0) if vic else 1  # en-passant pawn
            atk = b.piece_at(mv.from_square)
            av = VAL.get(atk.piece_type, 0) if atk else 0
            caps.append((vv, -av, u))
        elif mv.promotion:
            promos.append(u)
        elif b.gives_check(mv):
            checks.append(u)
    caps.sort(key=lambda x: (-x[0], x[1]))
    out = [u for _, _, u in caps] + promos + checks
    seen, ded = set(), []
    for u in out:
        if u not in seen:
            seen.add(u)
            ded.append(u)
    return ded[:n]


def load_temp(path, depths, dmap, temp=200.0, hard_negs=False, min_moves=2, vw=1.0,
               tol_cp=0.0, defer_hard=False):
    """load_all clone with tunable PI softmax temp (shared file hardcodes 200).

    tol_cp: ordinal-noise threshold — positives within tol_cp of the best get
    the BEST's mass (tie), so CE stops spending capacity on teacher coin-flips
    (SF #1 vs #2 is often <=15cp). 0.0 = legacy exact-PI behavior.
    Row tuple carries the raw cp 5-tuple (r[6], NaN-padded) for RankNet.
    defer_hard: skip hard-neg chess (r[5]=[]); synthesis moves to the parallel
    encode workers (2M scale: serial board-per-row load is hours).
    """
    rows = []
    for p in path.split(","):
        for i, line in enumerate(open(p.strip())):
            r = json.loads(line)
            if not (r["depth"] >= 20):
                continue
            bd = bucket_depth(r["depth"], depths)
            ms = r["moves"][:5]
            if len(ms) < min_moves:
                continue
            cps = [m["stm_cp"] for m in ms]
            mx = max(cps)
            w = [(1.0 if mx - c <= tol_cp else math.exp((c - mx) / temp)) for c in cps]
            s = sum(w)
            pi = " ".join(f"{m['move']}:{max(1, int(w[i] / s * 1000))}" for i, m in enumerate(ms))
            top1 = ms[0]
            enc = f"{r['fen']}|{top1['move']}|{top1['stm_cp']}|0.5|game|PI={pi}"
            if defer_hard:
                bottom = []
            elif hard_negs:
                bottom = hard_pseudo_bottom(r["fen"], {m["move"] for m in ms})
            else:
                bottom = [m["move"] for m in r["moves"][5:7]]
            cps5 = [float(c) for c in cps] + [float("nan")] * (5 - len(cps))
            rows.append((enc, depth_to_idx(bd, depths, dmap), r["depth"], r["fen"], vw, bottom, cps5))
            if len(rows) % 500000 == 0:
                print(f"load_temp: {len(rows)} rows ({p.strip().split('/')[-1]})", flush=True)
    return rows


@torch.no_grad()
def calibration(m, V, dev, chunk=4096):
    """Candidate-level ECE + mass-on-best over val rows (single forward each)."""
    m.eval()
    n_bins = 10
    bin_conf = np.zeros(n_bins)
    bin_acc = np.zeros(n_bins)
    bin_n = np.zeros(n_bins)
    mass = 0.0
    n = 0
    for i in range(0, len(V["X"]), chunk):
        idx = slice(i, i + chunk)
        B = batch_to(V, torch.arange(i, min(i + chunk, len(V["X"]))), dev)
        f, t, p, _, _ = m(B["X"])[:5]
        l = candidate_logits(f, t, p, None, B["PIF"], B["PIT"], B["PIP"])
        prob = l.softmax(1)
        conf, pred = prob.max(1)
        true = B["PIW"].argmax(1)
        mass += prob.gather(1, true[:, None]).squeeze(1).sum().item()
        ok = (pred == true).float().cpu().numpy()
        cf = conf.float().cpu().numpy()
        b = np.clip((cf * n_bins).astype(int), 0, n_bins - 1)
        for k in range(len(cf)):
            bin_conf[b[k]] += cf[k]
            bin_acc[b[k]] += ok[k]
            bin_n[b[k]] += 1
        n += len(cf)
    ece = float((np.abs(bin_conf - bin_acc).sum()) / max(1, n))
    return ece, float(mass / max(1, n))


def encode_hard(enc_rows, neg_n=2, hard_n=None, threat_fens=False):
    """Local hard-negative encoder (shared bottom path is dead code: pref moves
    are already in the shuffled legal list, so its `not in` guard never fires
    and bottom == random — verified by byte-identical PIF/PIT on 20 rows).

    Candidate set = SF top-3 positives + hard UCI list in r[5] (captures/
    promos/checks from load_temp hard_negs=True), random seeded fill when
    short. Same output dict as train_depth.to_tensors; deterministic.
    threat_fens: fill planes 12-17 live via threat.threat_planes_stm (for
    judging threat-trained nets; zeros otherwise = their training regime).
    """
    import hashlib
    import random as _random
    import chess
    import numpy as np
    import torch
    from train_depth import parse_neg_uci
    from dataset import encode_line

    n = len(enc_rows)
    X = np.empty((n, 104, 8, 8), np.uint8)
    F = np.empty(n, np.int64); TT = np.empty(n, np.int64); P = np.empty(n, np.int64)
    CP = np.empty(n, np.float32)
    PIF = np.full((n, 32), 255, np.uint8); PIT = np.full((n, 32), 255, np.uint8)
    PIP = np.full((n, 32), 255, np.uint8); PIW = np.zeros((n, 32), np.float32)
    CPC = np.full((n, 5), np.nan, np.float32)  # raw teacher cp 5-tuple (NaN-pad)
    kept_fens = []
    DD = np.empty(n, np.int64); DRAW = np.empty(n, np.int64)
    MAT = np.empty(n, np.float32); VW = np.empty(n, np.float32)
    kept = 0
    hard_n = neg_n if hard_n is None else min(hard_n, neg_n)
    for r in enc_rows:
        e = encode_line(r[0])
        if e is None:
            continue
        fen_s = r[0].split("|", 1)[0]
        pif = list(e[11]); pit = list(e[12]); pip = list(e[13])
        piw = [float(w) for w in e[14]]
        pos = set(zip([x for x in pif if x != 255], [x for x in pit if x != 255]))
        hard = [(cf, ct, cp_) for (cf, ct, cp_) in parse_neg_uci(r[5], fen_s)
                if (cf, ct) not in pos][:hard_n]
        if len(hard) < neg_n:
            try:
                b = chess.Board(fen_s)
                mirrored = (b.turn == chess.BLACK)
                legal = []
                for mv in b.legal_moves:
                    cf, ct = mv.from_square, mv.to_square
                    if mirrored:
                        cf = chess.square_mirror(cf)
                        ct = chess.square_mirror(ct)
                    if (cf, ct) in pos or (cf, ct) in [(h[0], h[1]) for h in hard]:
                        continue
                    cp_ = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
                           chess.ROOK: 3, chess.QUEEN: 4}.get(mv.promotion, 0)
                    legal.append((cf, ct, cp_))
                seed = hashlib.md5(f"{fen_s}:{r[1]}:{neg_n}".encode()).hexdigest()
                _random.Random(int(seed[:8], 16)).shuffle(legal)
                hard += legal[:neg_n - len(hard)]
            except Exception:
                pass
        k = 0
        for (cf, ct, cp_) in hard:
            while k < 32 and pif[k] != 255:
                k += 1
            if k >= 32:
                break
            pif[k], pit[k], pip[k], piw[k] = cf, ct, cp_, 0.0
            k += 1
        X[kept] = np.asarray(e[0])
        F[kept] = e[1]; TT[kept] = e[2]; P[kept] = e[3]; CP[kept] = e[6]
        MAT[kept] = float(e[7]); VW[kept] = r[4] if len(r) > 4 else 1.0
        PIF[kept] = np.asarray(pif, np.uint8); PIT[kept] = np.asarray(pit, np.uint8)
        PIP[kept] = np.asarray(pip, np.uint8); PIW[kept] = np.asarray(piw, np.float32)
        DD[kept] = r[1]; DRAW[kept] = r[2]
        CPC[kept] = np.asarray(list(r[6][:5]) + [float("nan")] * 5, np.float32)[:5]
        if threat_fens:
            kept_fens.append(fen_s)
        kept += 1
    print(f"encode_hard {kept}/{n}", flush=True)
    if threat_fens:
        import sys as _s2
        _s2.path.insert(0, os.path.join(HERE, "..", "sf-chain-distill"))
        from threat import threat_planes_stm
        Xk = X[:kept]
        for i, fs in enumerate(kept_fens):
            Xk[i, 12:18] = threat_planes_stm(fs)
        print(f"threat planes filled ({len(kept_fens)} rows)", flush=True)
    return {"X": torch.from_numpy(X[:kept]), "F": torch.from_numpy(F[:kept]),
            "T": torch.from_numpy(TT[:kept]), "P": torch.from_numpy(P[:kept]),
            "PIF": torch.from_numpy(PIF[:kept]).long(),
            "PIT": torch.from_numpy(PIT[:kept]).long(),
            "PIP": torch.from_numpy(PIP[:kept]).long(),
            "PIW": torch.from_numpy(PIW[:kept]),
            "CP": torch.from_numpy(CP[:kept]), "MAT": torch.from_numpy(MAT[:kept]),
            "VW": torch.from_numpy(VW[:kept]), "D": torch.from_numpy(DD[:kept]),
            "CPC": torch.from_numpy(CPC[:kept]),
            "Draw": DRAW[:kept], "RawDepth": DRAW[:kept]}


def run_epoch_rank(m, T, opt, batch, dev, rank_w, tol_gap):
    """Local epoch: candidate-CE + RankNet over the positive slots.

    Positives sit at candidate slots 0..np-1 in cp-desc order (asserted once
    in train_run: PIW mass lives exactly there). For pairs with teacher gap >
    tol_gap, logistic loss -log σ(li-lj) enforces the confident order only —
    tied moves (gap <= tol) get no ordering pressure (CE target ties them too).
    rank_w scales the per-enforced-pair mean; rank_w=0 == pure candidate-CE.
    """
    from train_depth import candidate_ce_loss, candidate_logits
    m.train()
    n = len(T["X"])
    perm = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, batch):
        idx = perm[i:i + batch]
        B = batch_to(T, idx, dev)
        cpc = T["CPC"][idx].to(dev)
        opt.zero_grad()
        f, t, p, _, _ = m(B["X"])[:5]
        lpol = candidate_ce_loss(f, t, p, None, B["PIF"], B["PIT"], B["PIP"], B["PIW"])
        l = candidate_logits(f, t, p, None, B["PIF"], B["PIT"], B["PIP"])
        rank = torch.zeros((), device=dev)
        npairs = 0
        npos = cpc.shape[1]
        for a in range(npos):
            for b in range(a + 1, npos):
                va, vb = cpc[:, a], cpc[:, b]
                ok = ~(torch.isnan(va) | torch.isnan(vb)) & ((va - vb) > tol_gap)
                if ok.any():
                    rank = rank + torch.nn.functional.softplus(-(l[:, a] - l[:, b])[ok]).sum()
                    npairs += int(ok.sum().item())
        loss = lpol.mean() + (rank_w * rank / max(1, npairs) if npairs else 0.0)
        loss.backward()
        opt.step()
        tot += float(loss.item()) * len(idx)
    return tot / max(1, n)


def assert_pos_slots(T, n=512):
    """Positives (PIW mass) must occupy candidate slots 0..np-1 exactly."""
    piw = T["PIW"][:n]
    cpc = T["CPC"][:n]
    np_ = (~torch.isnan(cpc)).sum(1)
    mass = (piw > 0)
    for i in range(len(piw)):
        want = torch.zeros(32, dtype=torch.bool)
        want[:np_[i]] = True
        assert torch.equal(mass[i], want), f"row {i}: mass slots != 0..{np_[i]}"
    print(f"pos-slot alignment ok ({len(piw)} rows)", flush=True)


def _encode_job(job):
    """Pool worker: synthesize deferred hard negs (needs fen+PI only), encode,
    save shard. Returns (path, n_kept). All imports lazy (spawn-safe)."""
    import torch as _t  # noqa
    import os as _o  # noqa
    import sys as _s
    _s.path.insert(0, HERE)
    _s.path.insert(0, os.path.join(HERE, "..", "..", "training"))
    _s.path.insert(0, os.path.join(HERE, "..", "sf-chain-distill"))
    from s1_probe import hard_pseudo_bottom, encode_hard
    chunk, neg_n, hard_n, synth, path, threat = job
    if synth:
        filled = []
        for r in chunk:
            pi = r[0].split("PI=")[1].split()
            excl = {t.split(":")[0] for t in pi}
            filled.append((r[0], r[1], r[2], r[3], r[4],
                           hard_pseudo_bottom(r[3], excl), r[6]))
        chunk = filled
    T = encode_hard(chunk, neg_n=neg_n, hard_n=hard_n, threat_fens=threat)
    # npz-compressed: X is sparse uint8 (382MB torch-zip -> ~5MB npz, 76x);
    # the 2M corpus streams ~225MB from disk instead of 17GB.
    import numpy as _np
    arrs = {k: (v.numpy() if isinstance(v, _t.Tensor) else v) for k, v in T.items()}
    # NOTE: np.savez* appends ".npz" unless the name already ends with it —
    # the temp name must keep the suffix (".tmp.npz"), else the rename misses.
    tmp = path[:-4] + ".tmp.npz" if path.endswith(".npz") else path + ".tmp"
    _np.savez_compressed(tmp, **arrs)  # atomic, see below
    _o.replace(tmp, path)
    return path, len(T["X"])


def load_shard(path):
    """Load a shard (.npz or legacy .pt) -> tensor dict on CPU."""
    import torch as _t
    import numpy as _np
    if path.endswith(".npz"):
        z = _np.load(path, allow_pickle=False)
        T = {}
        for k in z.files:
            v = z[k]
            T[k] = _t.from_numpy(v) if isinstance(v, _np.ndarray) else v
        return T
    return _t.load(path, map_location="cpu", weights_only=False)


def par_encode_shards(enc_rows, prefix, neg_n=2, hard_n=None, synth=False,
                       workers=16, shard_rows=200000, reuse=False, have=(),
                       threat=False):
    """Encode rows to per-shard .pt files (2M scale: merged dict is ~17GB,
    streams from disk instead). Returns [paths] in row order.
    reuse: skip indices whose .pt already exists (crash/OOM resume — row
    order is deterministic, so missing indices map to exact row ranges).
    have: index strings (e.g. {"007"}) already encoded elsewhere (spillover
    dir) — skipped here, appended by the caller via --corpus-extra."""
    import multiprocessing as mp
    paths, jobs = [], []
    for i in range(0, len(enc_rows), shard_rows):
        idx = f"{i // shard_rows:03d}"
        if idx in have:
            continue  # encoded in spillover dir; caller appends via --corpus-extra
        p = f"{prefix}-{idx}.npz"
        paths.append(p)
        # size guard: a dead worker's partial save must re-encode, not "reuse"
        # (valid shards are ~5MB; partials are KBs)
        if reuse and os.path.exists(p) and os.path.getsize(p) > 1000000:
            continue
        jobs.append((enc_rows[i:i + shard_rows], neg_n, hard_n, synth, p, threat))
    if jobs:
        print(f"encode_shards: {len(jobs)}/{len(paths)} missing, {workers} workers",
              flush=True)
        with mp.Pool(workers) as pool:
            pool.map(_encode_job, jobs)
    else:
        print(f"encode_shards: all {len(paths)} present, reuse", flush=True)
    return paths


def par_encode_merge(enc_rows, neg_n=2, hard_n=None, synth=False, workers=16,
                     threat=False):
    """Parallel encode merged to ONE dict (val scale only: ~250k rows)."""
    import multiprocessing as mp
    import torch
    ch = max(1, len(enc_rows) // workers)
    jobs = [(enc_rows[i:i + ch], neg_n, hard_n, synth,
             f"/tmp/opencode/enc-tmp-{os.getpid()}-{i}.npz", threat)
            for i in range(0, len(enc_rows), ch)]
    with mp.Pool(workers) as pool:
        paths = [p for p, _ in pool.map(_encode_job, jobs)]
    Ts = [load_shard(p) for p in paths]
    for p in paths:
        os.remove(p)
    out = {}
    for k in Ts[0]:
        v = Ts[0][k]
        if isinstance(v, torch.Tensor):
            out[k] = torch.cat([t[k] for t in Ts])
        else:
            import numpy as _np
            out[k] = _np.concatenate([t[k] for t in Ts])
    return out


def train_run_shards(shard_paths, V, depths, args, dev, tag, extra_V=None,
                     rank_w=0.0, tol_gap=15.0):
    """Corpus-scale train_run: streams per-shard .pt (2M rows never in RAM).
    Same model/opt/eval as train_run; per epoch shuffles shard order."""
    import torch
    uc = bool(args.use_cand or args.neg_mode != "none")
    torch.manual_seed(7)
    if args.tier == "micro":
        from model_micro import Micro
        m = Micro().to(dev)
    else:
        m = Nano().to(dev)
    if args.init_from:
        sd = torch.load(args.init_from, map_location=dev, weights_only=True)
        m.load_state_dict(sd, strict=True)
        print(f"init-from {args.init_from}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    use_rank = rank_w > 0
    if use_rank:
        T0 = load_shard(shard_paths[0])
        assert "CPC" in T0, "RankNet needs encode_hard CPC"
        assert_pos_slots(T0, n=min(512, len(T0["X"])))
        del T0
    order = list(range(len(shard_paths)))
    for ep in range(args.epochs):
        random.Random(7 + ep).shuffle(order)
        tot, n = 0.0, 0
        for si in order:
            T = load_shard(shard_paths[si])
            if use_rank:
                loss = run_epoch_rank(m, T, opt, args.batch, dev, rank_w, tol_gap)
            else:
                loss = run_epoch(m, T, opt, args.batch, aware=False, use_cand=uc, dev=dev)
            tot += loss * len(T["X"])
            n += len(T["X"])
            del T
        ag = per_depth_agree(m, V, False, depths, use_cand=uc)
        print(f"{tag} ep{ep+1}/{args.epochs}: loss={tot/max(1,n):.4f} || va {fmt(ag)}", flush=True)
        if args.save_every:
            torch.save(m.state_dict(), os.path.join(HERE, "out", f"{tag}.ep{ep+1}.pt"))
    ag = per_depth_agree(m, V, False, depths, use_cand=uc)
    ece, mass = calibration(m, V, dev)
    print(f"{tag} FINAL: {fmt(ag)} | ECE={ece:.4f} mass-on-best={mass:.3f}", flush=True)
    if extra_V:
        for label, VV in extra_V:
            ag2 = per_depth_agree(m, VV, False, depths, use_cand=uc)
            ece2, mass2 = calibration(m, VV, dev)
            print(f"{tag} [{label}]: {fmt(ag2)} | ECE={ece2:.4f} mass={mass2:.3f}", flush=True)
    torch.save(m.state_dict(), os.path.join(HERE, "out", f"{tag}.pt"))
    print(f"saved out/{tag}.pt", flush=True)
    return ag, ece, mass


def train_run(tr_rows, V, depths, args, dev, tag, extra_V=None, rank_w=0.0, tol_gap=15.0):
    uc = bool(args.use_cand or args.neg_mode != "none")
    if args.neg_mode == "hard":
        T = encode_hard(tr_rows, neg_n=args.neg_n, hard_n=args.hard_n,
                        threat_fens=args.threat)
    else:
        T = to_tensors(tr_rows, neg_mode=args.neg_mode, neg_n=args.neg_n,
                       threat_on=args.threat, workers=args.encode_workers)
    torch.manual_seed(7)
    if args.tier == "micro":
        from model_micro import Micro
        m = Micro().to(dev)
    else:
        m = Nano().to(dev)
    if args.init_from:
        sd = torch.load(args.init_from, map_location=dev, weights_only=True)
        m.load_state_dict(sd, strict=True)
        print(f"init-from {args.init_from}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    use_rank = rank_w > 0
    if use_rank:
        assert args.neg_mode == "hard" and "CPC" in T, "RankNet needs encode_hard CPC"
        assert_pos_slots(T)
    for ep in range(args.epochs):
        if use_rank:
            loss = run_epoch_rank(m, T, opt, args.batch, dev, rank_w, tol_gap)
        else:
            loss = run_epoch(m, T, opt, args.batch, aware=False, use_cand=uc, dev=dev)
        ag = per_depth_agree(m, V, False, depths, use_cand=uc)
        print(f"{tag} ep{ep+1}/{args.epochs}: loss={loss:.4f} || va {fmt(ag)}", flush=True)
        if args.save_every:
            torch.save(m.state_dict(), os.path.join(HERE, "out", f"{tag}.ep{ep+1}.pt"))
    ag = per_depth_agree(m, V, False, depths, use_cand=uc)
    ece, mass = calibration(m, V, dev)
    print(f"{tag} FINAL: {fmt(ag)} | ECE={ece:.4f} mass-on-best={mass:.3f}", flush=True)
    if extra_V:
        for label, VV in extra_V:
            ag2 = per_depth_agree(m, VV, False, depths, use_cand=uc)
            ece2, mass2 = calibration(m, VV, dev)
            print(f"{tag} [{label}]: {fmt(ag2)} | ECE={ece2:.4f} mass={mass2:.3f}", flush=True)
    torch.save(m.state_dict(), os.path.join(HERE, "out", f"{tag}.pt"))
    print(f"saved out/{tag}.pt", flush=True)
    return ag, ece, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=30000)
    ap.add_argument("--max-val-rows", type=int, default=60000,
                    help="cap val rows (FEN-disjoint subsample; 60k is ample for "
                         "per-depth stats and keeps the merged val dict ~420MB)")
    ap.add_argument("--temp", type=float, default=200.0)
    ap.add_argument("--min-raw-deep", type=int, default=50)
    ap.add_argument("--neg-mode", default="none", choices=["none", "random", "bottom", "hard"],
                    help="hard = local capture/promo/check injection (shared bottom path is dead code)")
    ap.add_argument("--neg-n", type=int, default=2)
    ap.add_argument("--hard-negs", action="store_true",
                    help="synthesize capture/promo/check pseudo-bottom UCIs in load_temp (feeds hard path)")
    ap.add_argument("--hard-n", type=int, default=None,
                    help="hard negatives per row (rest random-filled to --neg-n; default all)")
    ap.add_argument("--val-neg-mode", default="",
                    help="neg mode for the shared val (default: same as --neg-mode). "
                         "Use random to keep val identical to prior sweeps.")
    ap.add_argument("--use-cand", action="store_true",
                    help="candidate-CE loss (negatives in denominator) + inference-faithful ranking; makes top3 real")
    ap.add_argument("--temps", default="200",
                    help="comma-separated PI softmax temps, one row-load per temp (weights bake temp)")
    ap.add_argument("--tol-cp", type=float, default=0.0,
                    help="positives within tol-cp of best share best's PI mass (0=legacy)")
    ap.add_argument("--rank-ws", default="0",
                    help="comma-separated RankNet weights (loss-only; 0=plain candidate-CE)")
    ap.add_argument("--filters", default="mixed,deep",
                    help="comma-separated subset of {mixed,deep}")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tier", default="nano", choices=["nano", "micro"],
                    help="micro=2.5M plain Micro (same factorized heads + material head, Rust-portable)")
    ap.add_argument("--init-from", default="",
                    help="warm-start weights (Kev lesson: never fresh when a prior checkpoint exists)")
    ap.add_argument("--tag-extra", default="",
                    help="suffix for output tags (keeps extends from overwriting base checkpoints)")
    ap.add_argument("--puzzle-chains", default="",
                    help="puzzle JSONL mixed into train only (policy-only vw=0 rows)")
    ap.add_argument("--puzzle-reps", type=int, default=4,
                    help="repeat factor for puzzle rows")
    ap.add_argument("--encode-workers", type=int, default=8)
    ap.add_argument("--corpus", default="",
                    help="shard prefix for corpus-scale encode (streams 2M rows from "
                         "disk; e.g. out/corp2m). Empty = legacy in-RAM path.")
    ap.add_argument("--reuse-tensors", action="store_true",
                    help="skip encode when shard .pt files already exist")
    ap.add_argument("--corpus-extra", default="",
                    help="extra shard globs (spillover dir, e.g. /tmp/...) appended "
                         "to the shard list for streaming train")
    ap.add_argument("--shard-tag", default="",
                    help="override the shard filename base (reuse a previous run's "
                         "shards under a new model --tag-extra; must include the "
                         "dir, e.g. out/corp2m-..., else shards land in cwd)")
    ap.add_argument("--save-every", action="store_true",
                    help="save per-epoch checkpoints ({tag}.epN.pt) for best-epoch "
                         "selection (extends can diverge late at constant LR)")
    ap.add_argument("--shard-rows", type=int, default=200000)
    ap.add_argument("--par-workers", type=int, default=16)
    ap.add_argument("--threat", action="store_true",
                    help="fill planes 12-17 live (threat.py) at train AND val "
                         "encode; judge with eval_tol --threat / wac0 --threat")
    a = ap.parse_args()

    depths = list(LICH_DEPTHS)
    dmap = make_depth_map(depths)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    temps = [float(x) for x in a.temps.split(",")]
    filters = [x.strip() for x in a.filters.split(",")]
    chain_paths = [os.path.join(HERE, p) if not os.path.isabs(p) else p
                   for p in a.chains.split(",")]
    chain_paths = ",".join(chain_paths)
    print(f"dev={dev} temps={temps} filters={filters} epochs={a.epochs} "
          f"max_rows={a.max_rows} neg={a.neg_mode}x{a.neg_n} use_cand={a.use_cand} "
          f"hard_negs={a.hard_negs} val_neg={a.val_neg_mode or a.neg_mode}", flush=True)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)

    def mean_top(ag):
        return sum(v[0] for v in ag.values()) / max(1, len(ag))

    for temp in temps:
        # Same chains + same seed => identical FEN partition every temp,
        # so val sets stay comparable across the sweep.
        rows = load_temp(chain_paths, depths, dmap, temp=temp, hard_negs=a.hard_negs,
                          tol_cp=a.tol_cp, defer_hard=bool(a.corpus))
        tr_all, va_rows = fen_split(rows, 0.1, a.seed)
        del rows
        val_neg = a.val_neg_mode or a.neg_mode
        synth = bool(a.corpus)  # deferred hard negs synthesized in workers
        V = None
        if not a.corpus:
            if val_neg == "hard":
                V = encode_hard(va_rows, neg_n=a.neg_n, threat_fens=a.threat)
            else:
                V = to_tensors(va_rows, neg_mode=val_neg, neg_n=a.neg_n,
                               threat_on=a.threat, workers=a.encode_workers)
        extra = []
        if a.hard_negs and val_neg != "hard":
            # Hard-distractor val (all-hard) + mixed val (mirrors 1+1 train mix).
            hn = a.neg_n if a.hard_n is None else min(a.hard_n, a.neg_n)
            Vhard = encode_hard(va_rows, neg_n=a.neg_n, hard_n=a.neg_n)
            extra = [("val-hard", Vhard)]
            if hn != a.neg_n:
                extra.append(("val-mix", encode_hard(va_rows, neg_n=a.neg_n, hard_n=hn)))
        val_fens = {r[3] for r in va_rows}
        # Corpus mode: val encodes AFTER train shards (OOM order: rows list +
        # workers must never coexist with the merged val dict). Cap val rows.
        if not a.corpus:
            del va_rows
        else:
            if a.max_val_rows and len(va_rows) > a.max_val_rows:
                va_rows = random.Random(a.seed).sample(va_rows, a.max_val_rows)
        n_val = 0 if a.corpus else len(V["X"])
        print(f"temp={temp}: train {len(tr_all)} / val {n_val or len(va_rows)} "
              f"(FEN-disjoint, shared)", flush=True)

        rng = random.Random(a.seed)
        subsets = {}
        if "mixed" in filters:
            mixed = tr_all[:]
            rng.shuffle(mixed)
            subsets["mixed"] = mixed[:a.max_rows]
        if "deep" in filters:
            deep = [r for r in tr_all if r[2] >= a.min_raw_deep]
            rng.shuffle(deep)
            subsets["deep"] = deep[:a.max_rows]
        if a.puzzle_chains:
            prows = load_temp(os.path.join(HERE, a.puzzle_chains)
                              if not os.path.isabs(a.puzzle_chains) else a.puzzle_chains,
                              depths, dmap, temp=temp, hard_negs=a.hard_negs,
                              min_moves=1, vw=0.0)
            over = sum(1 for r in prows if r[3] in val_fens)
            prows = [r for r in prows if r[3] not in val_fens]
            print(f"puzzles: {len(prows)} rows x{a.puzzle_reps} (val-overlap dropped {over})", flush=True)
            for k in subsets:
                subsets[k] = subsets[k] + prows * a.puzzle_reps
        print(" | ".join(f"{k}: {len(v)} rows" for k, v in subsets.items()), flush=True)

        results = {}
        corp_jobs = []  # corpus mode: (name, base, shards) — rank loop after val
        for name, sub in subsets.items():
            tier_pfx = "s1m" if a.tier == "micro" else "s1"
            base = f"{tier_pfx}-{name}-t{int(temp)}-neg{a.neg_n if a.neg_mode != 'none' else 0}"
            if a.neg_mode == "hard":
                hn = a.neg_n if a.hard_n is None else min(a.hard_n, a.neg_n)
                base += f"-h{hn}r{a.neg_n - hn}"
            if a.tol_cp:
                base += f"-tol{int(a.tol_cp)}"
            if a.tag_extra:
                base += f"-{a.tag_extra}"
            if a.corpus:
                stag = a.shard_tag or f"{a.corpus}-{name}-{base}"
                cpre = os.path.join(HERE, stag)
                hn = a.neg_n if a.hard_n is None else min(a.hard_n, a.neg_n)
                have = set()
                if a.corpus_extra and a.reuse_tensors:
                    import glob as _glob3
                    for pat in a.corpus_extra.split(","):
                        for q in _glob3.glob(pat.strip()):
                            have.add(os.path.basename(q).split("-")[-1].split(".")[0])
                shards = par_encode_shards(sub, cpre, neg_n=a.neg_n,
                                           hard_n=hn, synth=synth,
                                           workers=a.par_workers,
                                           shard_rows=a.shard_rows,
                                           reuse=a.reuse_tensors, have=have,
                                           threat=a.threat)
                if a.corpus_extra:
                    import glob as _glob2
                    for pat in a.corpus_extra.split(","):
                        shards += sorted(_glob2.glob(pat.strip()))
                corp_jobs.append((name, base, shards))
                del sub
                continue
            for rw in [float(x) for x in a.rank_ws.split(",")]:
                tag = base + (f"-rk{rw}" if rw else "")
                ag, ece, mass = train_run(sub, V, depths, a, dev, tag=tag,
                                          extra_V=extra, rank_w=rw, tol_gap=a.tol_cp or 15.0)
                results[name + (f"/rk{rw}" if rw else "")] = (ag, ece, mass)
            del sub
        del tr_all
        if a.corpus:
            # OOM order: rows list freed above; val merges only now (capped).
            import gc as _gc
            _gc.collect()
            V = par_encode_merge(va_rows, neg_n=a.neg_n, synth=synth,
                                 workers=a.par_workers, threat=a.threat)
            del va_rows
            _gc.collect()
            print(f"val merged: {len(V['X'])} rows", flush=True)
            for name, base, shards in corp_jobs:
                for rw in [float(x) for x in a.rank_ws.split(",")]:
                    tag = base + (f"-rk{rw}" if rw else "")
                    ag, ece, mass = train_run_shards(shards, V, depths, a, dev,
                                                     tag=tag, extra_V=extra,
                                                     rank_w=rw,
                                                     tol_gap=a.tol_cp or 15.0)
                    results[name + (f"/rk{rw}" if rw else "")] = (ag, ece, mass)
        del V, extra
        import gc as _gc
        _gc.collect()

        parts = " | ".join(
            f"{n}: mean-top1={mean_top(ag):.1f}% ECE={ece:.4f} mass={mass:.3f}"
            for n, (ag, ece, mass) in results.items())
        print(f"SUMMARY temp={temp} shared-val: {parts}", flush=True)
        for d in sorted({d for ag, _, _ in results.values() for d in ag}):
            row = " | ".join(
                f"{n} top1={ag.get(d, (0, 0, 0, 0))[0]:.1f}% "
                f"top3={ag.get(d, (0, 0, 0, 0))[2]:.1f}% kl={ag.get(d, (0, 0, 0, 0))[3]:.2f}"
                for n, (ag, _, _) in results.items())
            print(f"  d{d}: {row}", flush=True)


if __name__ == "__main__":
    main()
