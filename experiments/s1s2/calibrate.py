#!/usr/bin/env python3
"""Post-hoc temperature scaling for S1 ship candidates (isolated).

Freezes the net, fits scalar T on the FEN-disjoint val to minimize NLL over
the candidate softmax. Ranking-invariant (monotonic): fixes confidence, not
accuracy. T ports to Rust as one division on gathered legal logits (S2 phase).

Usage: python3 calibrate.py --model out/s1-deep-t200-neg2.pt --temp 200
Reports NLL / ECE / mass-on-best before -> after; writes {model}.T.json.
"""
import argparse
import json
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
from s1_probe import load_temp, calibration  # noqa: E402


@torch.no_grad()
def collect(m, V, dev, chunk=4096):
    m.eval()
    Ls, Ts = [], []
    for i in range(0, len(V["X"]), chunk):
        j = torch.arange(i, min(i + chunk, len(V["X"])))
        B = batch_to(V, j, dev)
        f, t, p, _, _ = m(B["X"])[:5]
        Ls.append(candidate_logits(f, t, p, None, B["PIF"], B["PIT"], B["PIP"]).cpu())
        Ts.append(B["PIW"].argmax(1).cpu())
    return torch.cat(Ls), torch.cat(Ts)


def nll_ece_mass(L, true, T):
    logp = (L / T).log_softmax(1)
    nll = float(-logp.gather(1, true[:, None]).squeeze(1).mean())
    prob = (L / T).softmax(1)
    conf, pred = prob.max(1)
    mass = float(prob.gather(1, true[:, None]).squeeze(1).mean())
    cf, ok = conf.numpy(), (pred == true).float().numpy()
    bins = np.clip((cf * 10).astype(int), 0, 9)
    ece = float(sum(abs(cf[bins == b].mean() - ok[bins == b].mean()) * (bins == b).mean()
                    for b in range(10) if (bins == b).any()))
    return nll, ece, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--temp", type=float, default=200.0)
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--neg-mode", default="random")
    ap.add_argument("--neg-n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--encode-workers", type=int, default=8)
    a = ap.parse_args()

    depths = list(LICH_DEPTHS)
    dmap = make_depth_map(depths)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chain_path = os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains

    rows = load_temp(chain_path, depths, dmap, temp=a.temp)
    _, va_rows = fen_split(rows, 0.1, a.seed)
    del rows
    V = to_tensors(va_rows, neg_mode=a.neg_mode, neg_n=a.neg_n, threat_on=False,
                   workers=a.encode_workers)
    del va_rows

    m = Nano().to(dev)
    m.load_state_dict(torch.load(a.model, map_location=dev, weights_only=True))
    L, true = collect(m, V, dev)

    nll0, ece0, mass0 = nll_ece_mass(L, true, 1.0)
    grid = np.concatenate([np.arange(0.1, 1.0, 0.05), np.arange(1.0, 5.0, 0.1)])
    best = min(((float(-((L / T).log_softmax(1)).gather(1, true[:, None]).squeeze(1).mean()), T)
                for T in grid), key=lambda x: x[0])[1]
    for _ in range(3):  # refine x10 around best, 3 passes
        grid = np.arange(max(0.05, best - 0.1), best + 0.1, 0.005)
        best = min(((float(-((L / T).log_softmax(1)).gather(1, true[:, None]).squeeze(1).mean()), T)
                    for T in grid), key=lambda x: x[0])[1]
    nll1, ece1, mass1 = nll_ece_mass(L, true, best)
    print(f"{a.model}: T=1.0 NLL={nll0:.4f} ECE={ece0:.4f} mass={mass0:.3f}", flush=True)
    print(f"{a.model}: T={best:.3f} NLL={nll1:.4f} ECE={ece1:.4f} mass={mass1:.3f}", flush=True)

    ece_check, _ = calibration(m, V, dev)
    print(f"(probe ECE at T=1.0 recomputed: {ece_check:.4f} — must match)", flush=True)

    out = a.model + ".T.json"
    json.dump({"T": round(float(best), 4), "nll_before": round(nll0, 4),
               "nll_after": round(nll1, 4), "ece_before": round(ece0, 4),
               "ece_after": round(ece1, 4), "mass_before": round(mass0, 4),
               "mass_after": round(mass1, 4), "temp": a.temp,
               "neg": f"{a.neg_mode}x{a.neg_n}", "seed": a.seed}, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
