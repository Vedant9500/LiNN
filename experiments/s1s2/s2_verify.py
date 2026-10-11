#!/usr/bin/env python3
"""S2 v1: 2-ply verify-and-pick vs S1 argmax (offline gate, no training).

Per position: S1 top-8 candidates (full legal list) -> each verified by
opponent replies (top-4 mass + all captures/checks, cap 12) -> leaf value =
blend(net_v, L1_prior) -> candidate = min over replies (opponent best) ->
pick argmax. Metrics in eval_tol.py shape (exact/tol/miss/cploss) for direct
S1 comparison. Miss = pick outside teacher top-3 (conservative).

Leaf evals are stm-consistent by construction (2 plies = same stm).
Batched: roots -> children -> leaves in 3 GPU passes per chunk.
Usage: python3 s2_verify.py [--max-rows 2000 --blend 0.5 --value blend]
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..", "sf-chain-distill")
sys.path.insert(0, SF)
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))

from model_nano import Nano  # noqa: E402
from dataset import encode_line  # noqa: E402
from train_depth import mirror_uci  # noqa: E402
from mem_probe import l1_key, cap  # noqa: E402

PROMO = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def to_frame(fen):
    b = chess.Board(fen)
    m = (b.turn == chess.BLACK)
    return (b.mirror() if m else b, m)


def mass_order(F, T, P, b):
    scored = []
    for mv in b.legal_moves:
        s = float(F[mv.from_square] + T[mv.to_square] + 0.2 * P[PROMO[mv.promotion]])
        scored.append((s, mv))
    scored.sort(key=lambda x: -x[0])
    return scored


@torch.no_grad()
def fwd_fens(m, fens, dev, bs=1024):
    Xs = []
    for fen in fens:
        b = chess.Board(fen)
        dummy = next(iter(b.legal_moves)).uci()
        e = encode_line(f"{fen}|{dummy}|0|0.5|game")
        if e is None:
            return None
        x = torch.from_numpy(np.asarray(e[0])).float()
        x[101] /= 100.0
        Xs.append(x)
    X = torch.stack(Xs).to(dev)
    F, T, P, V = [], [], [], []
    for i in range(0, len(X), bs):
        f, t, p, _, v = m(X[i:i + bs])
        F.append(f.cpu())
        T.append(t.cpu())
        P.append(p.cpu())
        V.append(v.cpu())
    return torch.cat(F), torch.cat(T), torch.cat(P), torch.cat(V)


def leaf_cp(vtanh):
    v = max(-0.999, min(0.999, float(vtanh)))
    return 800.0 * 0.5 * np.log((1 + v) / (1 - v))


def l1_prior(store, fen, maxn=32):
    k = l1_key(fen)
    nb = store.get(k, [])
    if not nb:
        return None
    nb = nb[:maxn]
    return sum(nb) / len(nb)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/s1-mixed-t200-neg2-h1r1-ext7.pt")
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--max-rows", type=int, default=2000)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--top-rep", type=int, default=4)
    ap.add_argument("--rep-cap", type=int, default=12)
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--margins", default="25,50,100,200",
                    help="challenge-mode override margins (cp); S1 recovered as margin->inf")
    ap.add_argument("--value", default="blend", choices=["blend", "net", "l1"])
    ap.add_argument("--mode", default="min", choices=["min", "pv", "challenge"],
                    help="min=maximin over replies (pessimistic) vs pv=single "
                         "principal-variation line (top-mass replies) vs challenge="
                         "S1-default with pairwise margin overrides (downside-bounded)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chain_path = os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains
    m = Nano().to(dev)
    m.load_state_dict(torch.load(os.path.join(HERE, a.model), map_location=dev,
                                 weights_only=True))
    m.eval()

    recs = []  # (fen, best_uci, top3_uci, top3_cp, depth)
    for line in open(chain_path):
        r = json.loads(line)
        ms = r["moves"][:3]
        if len(ms) < 3:
            continue
        recs.append((r["fen"], ms[0]["move"], [x["move"] for x in ms],
                     [x["stm_cp"] for x in ms], r["depth"]))
    fens = sorted({f for f, _, _, _, _ in recs})
    rng = random.Random(a.seed)
    rng.shuffle(fens)
    val_fens = set(fens[:max(1, int(len(fens) * 0.1))])
    train = [r for r in recs if r[0] not in val_fens]
    val = [r for r in recs if r[0] in val_fens][:a.max_rows]
    print(f"train {len(train)} / val-gate {len(val)}", flush=True)

    t0 = time.time()
    l1 = collections.defaultdict(list)
    for fen, _, _, cps, d in train:
        if d < 50:  # ship params: deep-teacher neighbors only
            continue
        k = l1_key(fen)
        if k:
            l1[k].append(cap(cps[0]))
    print(f"L1: {len(l1)} keys ({time.time()-t0:.1f}s)", flush=True)

    # S1 baseline (argmax, full legal list) + candidate lists per row
    t0 = time.time()
    RF, RT, RP, _ = fwd_fens(m, [to_frame(f)[0].fen() for f, _, _, _, _ in val], dev)
    cand_moves, base_pick = [], []  # per row: [uci...] top-k (orig coords), argmax uci
    for i, (fen, _, _, _, _) in enumerate(val):
        b, mirrored = to_frame(fen)
        ordered = mass_order(RF[i], RT[i], RP[i], b)
        ucis = []
        for _, mv in ordered[:a.top_k]:
            u = mv.uci()
            ucis.append(mirror_uci(u) if mirrored else u)
        cand_moves.append(ucis)
        base_pick.append(ucis[0])
    print(f"roots {len(val)} ({time.time()-t0:.1f}s)", flush=True)

    # children: push each candidate, forward (terminals resolved immediately:
    # child has no moves -> candidate delivered mate (+2000) or stalemate (0))
    MATEV = 2000.0
    child_fens, child_idx = [], []  # (fen-framed, row)
    resolved = {}  # (row, cand_pos) -> verify value (game already over)
    child_of = []  # per row: ("term",) | ("idx", ci) aligned with cand_moves
    for i, (fen, _, _, _, _) in enumerate(val):
        row = []
        for u in cand_moves[i]:
            b = chess.Board(fen)
            b.push(chess.Move.from_uci(u))
            if b.legal_moves.count() == 0:
                resolved[(i, len(row))] = MATEV if b.is_checkmate() else 0.0
                row.append(("term",))
                continue
            bf, _ = to_frame(b.fen())
            child_fens.append(bf.fen())
            child_idx.append(i)
            row.append(("idx", len(child_fens) - 1))
        child_of.append(row)
    CF, CT, CP, _ = fwd_fens(m, child_fens, dev)
    print(f"children {len(child_fens)} resolved {len(resolved)}", flush=True)

    # replies per child capped; leaves forwarded (terminal leaves resolved:
    # root-stm no moves -> mated (-2000) or stalemate (0))
    leaf_fens, leaf_meta = [], []  # (fen-framed, (row, cand_pos))
    presets = collections.defaultdict(list)  # (row, pos) -> [terminal values]
    for i, (fen, _, _, _, _) in enumerate(val):
        for pos, u in enumerate(cand_moves[i]):
            tag = child_of[i][pos]
            if tag[0] == "term":
                continue
            ci = tag[1]
            b = chess.Board(fen)
            b.push(chess.Move.from_uci(u))
            bf, _ = to_frame(b.fen())
            ordered = mass_order(CF[ci], CT[ci], CP[ci], bf)
            reps = []
            for _, mv in ordered[:a.top_rep]:
                reps.append(mv)
            if a.mode == "pv":
                # principal variation only: single most-likely reply
                reps = reps[:1]
                if not reps:
                    continue
            else:
                for mv in bf.legal_moves:
                    if len(reps) >= a.rep_cap:
                        break
                    if mv not in reps and (bf.is_capture(mv) or bf.gives_check(mv)):
                        reps.append(mv)
            for mv in reps[:a.rep_cap]:
                nb = bf.copy()
                nb.push(mv)
                if nb.legal_moves.count() == 0:
                    # reply ended the game: we are mated (-2000) or drew (0)
                    presets[(i, pos)].append(-MATEV if nb.is_checkmate() else 0.0)
                    continue
                nf, _ = to_frame(nb.fen())
                leaf_fens.append(nf.fen())
                leaf_meta.append((i, pos))
    _, _, _, LV = fwd_fens(m, leaf_fens, dev)
    print(f"leaves {len(leaf_fens)} ({len(leaf_fens)/max(1,len(val)):.0f}/row)", flush=True)

    # L1 per leaf (python loop; 0.4ms each)
    t0 = time.time()
    l1v = []
    for lf in leaf_fens:
        l1v.append(l1_prior(l1, lf))
    print(f"L1 lookups {len(l1v)} ({time.time()-t0:.1f}s)", flush=True)

    # score candidates: verified value per candidate; pick rule by mode.
    # min/pv: argmax over verified (override always). challenge: S1-default,
    # override only when a later candidate beats #1 by margin (downside-bounded:
    # margin->inf recovers S1 exactly).
    res = collections.Counter()
    cploss = collections.defaultdict(list)
    from collections import defaultdict
    cand_leaf = defaultdict(list)  # (row,pos) -> leaf js
    for j, key in enumerate(leaf_meta):
        cand_leaf[key].append(j)

    def leaf_value(j):
        parts = []
        if a.value in ("blend", "net"):
            parts.append(leaf_cp(LV[j]))
        if a.value in ("blend", "l1"):
            p = l1v[j]
            parts.append(p if p is not None else leaf_cp(LV[j]))
        if a.value == "blend":
            return a.blend * parts[0] + (1 - a.blend) * parts[1]
        return parts[0]

    def score_pick(pick, best, gaps):
        if pick is None:
            return "none", None
        if pick == best:
            return "exact", 0.0
        if pick in gaps:
            g = gaps[pick]
            return ("t" + ("15" if g <= 15 else "25" if g <= 25 else "50" if g <= 50 else "miss")), g
        return "miss", None

    margins = [float(x) for x in a.margins.split(",")] if a.mode == "challenge" else []
    for i, (fen, best, top3, cps, _) in enumerate(val):
        gaps = {u: cps[0] - c for u, c in zip(top3, cps)}
        bp = base_pick[i]
        # verified value per candidate position
        vpos = {}
        for pos, u in enumerate(cand_moves[i]):
            if (i, pos) in resolved:
                vpos[pos] = resolved[(i, pos)]
                continue
            js = cand_leaf.get((i, pos), [])
            vals = list(presets.get((i, pos), []))
            if not js and not vals:
                continue
            worst = min(vals) if vals else 1e18
            for j in js:
                worst = min(worst, leaf_value(j))
            vpos[pos] = worst
        picks = {"s1": bp}
        if a.mode in ("min", "pv"):
            bu = None
            if vpos:
                bu = cand_moves[i][max(vpos, key=lambda p: vpos[p])]
            picks["s2"] = bu
        else:
            v0 = vpos.get(0)
            for mg in margins:
                tag = f"s2m{int(mg)}"
                if v0 is None:
                    picks[tag] = bp
                    continue
                chal = [(p, u) for p, u in enumerate(cand_moves[i])
                        if p in vpos and p > 0 and vpos[p] - v0 > mg]
                picks[tag] = (max(chal, key=lambda t: vpos[t[0]])[1]
                              if chal else bp)
        for tag, pick in picks.items():
            cls, g = score_pick(pick, best, gaps)
            res[(tag, cls)] += 1
            if g is not None:
                cploss[tag].append(g)
            if tag != "s1" and pick != bp:
                res[(tag, "override")] += 1
        # (cploss appended once per tag in the loop above)
    tags = ["s1"] + ([f"s2m{int(mg)}" for mg in margins] if a.mode == "challenge" else ["s2"])
    for tag in tags:
        tot = sum(v for (t, _), v in res.items() if t == tag)
        e = res[(tag, "exact")] / tot * 100
        t50 = sum(res[(tag, k)] for k in ("exact", "t15", "t25", "t50")) / tot * 100
        ms = res[(tag, "miss")] / tot * 100
        cl = float(np.mean(cploss[tag])) if cploss[tag] else -1
        ov = "" if tag == "s1" else f" override={res[(tag, 'override')]/tot*100:.1f}%"
        print(f"{tag}: exact={e:.1f}% t@50={t50:.1f}% miss={ms:.1f}% cploss={cl:.1f}{ov}", flush=True)


if __name__ == "__main__":
    main()
