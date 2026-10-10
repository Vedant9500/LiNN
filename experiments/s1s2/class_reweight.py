#!/usr/bin/env python3
"""Class-reweight eval: does a motif move-class prior lift S1 ranking? (no training)

P_S1'(slot) = softmax( L_slot + beta * log prior[class(slot)] ), prior from
motif store (train, alpha-smoothed). Slot class from input planes directly:
role = stm piece plane set at from-square, capture = enemy plane at to-square.
beta=0 reproduces the ship baseline. Reports top1/top3/KL per beta.

Usage: python3 class_reweight.py [--model out/s1-mixed-t200-neg2-h1r1-ext7.pt]
"""
import argparse
import collections
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..", "sf-chain-distill")
sys.path.insert(0, SF)
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))

from train_depth import to_tensors, candidate_logits, batch_to, fen_split  # noqa: E402
from depth_nano import LICH_DEPTHS, make_depth_map  # noqa: E402
from model_nano import Nano  # noqa: E402
from s1_probe import load_temp  # noqa: E402
from motif_probe import motifs, move_class  # noqa: E402


def slot_classes(Xb, PIF, PIT):
    """[B,K] class ids from planes: role via stm planes 0-5 at from-sq."""
    B, K = PIF.shape
    out = torch.zeros((B, K), dtype=torch.long)
    X = Xb.cpu().numpy()
    F = PIF.cpu().numpy()
    T = PIT.cpu().numpy()
    for b in range(B):
        for k in range(K):
            f, t = int(F[b, k]), int(T[b, k])
            if f >= 64 or t >= 64:
                out[b, k] = -1
                continue
            fr, fc = divmod(f, 8)
            tr, tc = divmod(t, 8)
            role = 0
            for p in range(6):
                if X[b, p, fr, fc] > 0:
                    role = p
                    break
            cap = 1 if X[b, 6:12, tr, tc].sum() > 0 else 0
            out[b, k] = role * 2 + cap
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/s1-mixed-t200-neg2-h1r1-ext7.pt")
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--betas", default="0,0.5,1,2")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--encode-workers", type=int, default=8)
    a = ap.parse_args()
    betas = [float(x) for x in a.betas.split(",")]

    depths = list(LICH_DEPTHS)
    dmap = make_depth_map(depths)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chain_path = os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains

    # motif store from TRAIN fens (chain rows carry true best-move UCI)
    import json
    store = collections.defaultdict(collections.Counter)
    glob = collections.Counter()
    train_fens, val_fens = set(), set()
    allf = []
    for line in open(chain_path):
        r = json.loads(line)
        if len(r["moves"][:3]) >= 2:
            allf.append((r["fen"], r["moves"][0]["move"]))
    import random
    fens = sorted({f for f, _ in allf})
    rng = random.Random(a.seed)
    rng.shuffle(fens)
    val_fens = set(fens[:max(1, int(len(fens) * 0.1))])
    for fen, uci in allf:
        cl = move_class(fen, uci)
        if cl is None:
            continue
        glob[cl] += 1
        if fen not in val_fens:
            m = motifs(fen)
            if m is not None:
                store[m][cl] += 1
    gtot = sum(glob.values())
    gdist = [glob[c] / gtot for c in range(12)]

    rows = load_temp(chain_path, depths, dmap, temp=200.0)
    tr_all, va_rows = fen_split(rows, 0.1, a.seed)
    del rows, tr_all
    V = to_tensors(va_rows, neg_mode="random", neg_n=2, threat_on=False,
                   workers=a.encode_workers)
    vmasks = [motifs(r[0].split("|", 1)[0]) for r in va_rows]
    del va_rows

    m = Nano().to(dev)
    m.load_state_dict(torch.load(os.path.join(HERE, a.model), map_location=dev,
                                 weights_only=True))
    m.eval()
    stat = {b: [0, 0, 0.0, 0] for b in betas}  # top1, top3, kl, n
    chunk = 4096
    for i in range(0, len(V["X"]), chunk):
        j = torch.arange(i, min(i + chunk, len(V["X"])))
        B = batch_to(V, j, dev)
        f, t, p, _, _ = m(B["X"])[:5]
        L = candidate_logits(f, t, p, None, B["PIF"], B["PIT"], B["PIP"])
        cls = slot_classes(B["X"], B["PIF"], B["PIT"]).to(dev)
        tgt = (B["PIW"] / B["PIW"].sum(1, keepdim=True).clamp_min(1e-6))
        true = B["PIW"].argmax(1)
        for bi, mm in enumerate(vmasks[i:i + len(j)]):
            cnt = store.get(mm)
            if cnt:
                tot = sum(cnt.values())
                pr = torch.tensor([(cnt[c] + a.alpha * gdist[c]) / (tot + a.alpha)
                                   for c in range(12)], device=dev)
            else:
                pr = torch.tensor(gdist, device=dev)
            lp = pr[cls[bi].clamp_min(0)] + (cls[bi] < 0) * 1.0
            lp = torch.where(cls[bi] < 0, torch.ones_like(lp), lp)
            for b in betas:
                adj = (L[bi] + b * lp.log()).unsqueeze(0)
                logp = adj.log_softmax(1)
                pred = adj.argmax(1)
                stat[b][0] += (pred == true[bi]).sum().item()
                stat[b][1] += (adj.topk(3, dim=1).indices == true[bi]).any(1).sum().item()
                kl = torch.where(tgt[bi] > 0, tgt[bi] * (tgt[bi].clamp_min(1e-12).log()
                                 - logp[0]), torch.zeros_like(logp[0]))
                stat[b][2] += kl.sum().item()
                stat[b][3] += 1
    print(f"{'beta':>5s} {'top1':>6s} {'top3':>6s} {'kl':>6s}", flush=True)
    for b in betas:
        t1, t3, kl, n = stat[b]
        print(f"{b:5.1f} {t1/n*100:6.2f} {t3/n*100:6.2f} {kl/n:6.3f}", flush=True)


if __name__ == "__main__":
    main()
