#!/usr/bin/env python3
"""Overfit probe: can Nano learn SF top-3 + eval at one depth? (isolated)

Data: out/chains.jsonl (depth filter). Targets per row:
- policy: softmax(stm_cp/200) over the top-k SF moves (soft CE, same
  mechanism as league R5b visit-PI: soft target over candidates).
- value: tanh(top1_stm_cp/800) MSE (same as league cp-distill).

Encoding: reuse training/dataset.py encode + model_nano.Nano via sys.path
insert — no code copied, league stays the single source of truth.
"""
import argparse
import json
import math
import sys
import os

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from dataset import encode_line
from model_nano import Nano

def load(depth, path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r["depth"] != depth:
            continue
        ms = r["moves"][:3]
        if len(ms) < 2:
            continue
        cps = [m["stm_cp"] for m in ms]
        mx = max(cps)
        w = [math.exp((c - mx) / 200.0) for c in cps]
        s = sum(w)
        # NB: dataset.parse_pi expects int visits ("uci:N"); floats are
        # dropped -> empty PI -> zero loss. Scale probs to int counts.
        pi = " ".join(f"{m['move']}:{max(1, int(w[i]/s*1000))}" for i, m in enumerate(ms))
        # encode_line needs FEN|MOVE|CP|RESULT|TAG|PI: use top1 move+cp, res 0.5 dummy
        top1 = ms[0]
        line = f"{r['fen']}|{top1['move']}|{top1['stm_cp']}|0.5|game|PI={pi}"
        rows.append((line, r["fen"], ms))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="out/chains.jsonl")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    rows = load(a.depth, a.chains)
    print(f"rows: {len(rows)} @d{a.depth}")
    enc = [encode_line(r[0]) for r in rows]
    enc = [e for e in enc if e is not None]
    print(f"encoded {len(enc)}/{len(rows)}")
    X = torch.from_numpy(np.stack([e[0] for e in enc]).astype(np.float32))
    X[:, 101] /= 100.0
    F_ = torch.tensor([e[1] for e in enc])
    T_ = torch.tensor([e[2] for e in enc])
    P_ = torch.tensor([e[3] for e in enc])
    PIF = torch.tensor(np.stack([e[11] for e in enc]))
    PIT = torch.tensor(np.stack([e[12] for e in enc]))
    PIP = torch.tensor(np.stack([e[13] for e in enc]))
    PIW = torch.tensor(np.stack([e[14] for e in enc]).astype(np.float32))
    CP = torch.tensor([e[6] for e in enc], dtype=torch.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = Nano().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    X, F_, T_, P_ = X.to(dev), F_.to(dev), T_.to(dev), P_.to(dev)
    PIF, PIT, PIP, PIW, CP = PIF.to(dev), PIT.to(dev), PIP.to(dev), PIW.to(dev), CP.to(dev)
    n = len(X)
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        m.train()
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            xb, fb, tb, pb = X[idx], F_[idx], T_[idx], P_[idx]
            pif, pit, pip, piw = PIF[idx].long(), PIT[idx].long(), PIP[idx].long(), PIW[idx]
            f, t, p, wdl, v = m(xb)
            logf, logt, logpp = f.log_softmax(1), t.log_softmax(1), p.log_softmax(1)
            pmask = (pif != 255).float()
            cand = (logf.gather(1, pif.clamp(0, 63)) + logt.gather(1, pit.clamp(0, 63))
                    + 0.2 * logpp.gather(1, pip.clamp(0, 4))) * pmask
            lpol = -(cand * piw).sum(1) / piw.sum(1).clamp_min(1e-6)
            tgt = torch.tanh(CP[idx] / 800.0)
            lval = F.mse_loss(v, tgt)
            loss = lpol.mean() + 0.15 * lval
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        # train top1 agreement (argmax over full 64 grid vs SF top1)
        m.eval()
        with torch.no_grad():
            f, t, _, _, v = m(X)
            agree = (((f.argmax(1) == F_) & (t.argmax(1) == T_)).float().mean().item())
            smae = (v.cpu() - torch.tanh(CP.cpu() / 800.0)).abs().mean().item() * 800
        print(f"ep{ep+1}: loss={tot/n:.4f} top1-agree={agree*100:.1f}% cpmAE~{smae:.0f}", flush=True)

if __name__ == "__main__":
    main()
