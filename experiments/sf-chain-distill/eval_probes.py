#!/usr/bin/env python3
"""Skill-probe eval: top-1 solve rate per probe set per model (isolated).

Top-1 = argmax over PI candidates == slot 0 (the known-good move: fastest
mate / check evasion / material-keeping move). Single-move rows (kqk) work:
the model ranks the mate against sampled random distractors (neg-style), so
the metric is mate-vs-legal-field, not mate-vs-nothing.

Usage: python3 eval_probes.py out/probes-mate1.jsonl out/endmat.pt [--neg-n 4]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))
sys.path.insert(0, HERE)

import chess
import torch

import train_depth as td
from cond_micro import CondMicroFiLM
from cond_nano import CondDepthNano
from depth_nano import make_depth_map


def load_model(pt, dev):
    sd = torch.load(pt, map_location=dev, weights_only=True)
    ch = sd["stem.weight"].shape[0]
    m = (CondMicroFiLM(n_depths=5) if ch == 128 else CondDepthNano(n_depths=4)).to(dev)
    # tolerantly remap blocks.* (export canonicalizes, raw pts don't)
    sd = {("torso" + k[len("blocks"):] if k.startswith("blocks.") else k): v
          for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", help="comma-separated probe jsonl files")
    ap.add_argument("pts", help="comma-separated model .pt files")
    ap.add_argument("--neg-n", type=int, default=4)
    ap.add_argument("--depths", default="4,6,8,10,20,30,40,50,60")
    a = ap.parse_args()
    # NOTE: depth buckets must match the MODEL's FiLM table (lich 5), not the
    # row depths: film(d) with d>=n_depths is a CUDA OOB (caught live 2026-09-17).
    depths = [20, 30, 40, 50, 60]
    from train_depth import bucket_depth as _bd
    dmap = make_depth_map(depths)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for probe in a.probes.split(","):
        brows = [json.loads(l) for l in open(probe.strip())]
        # build enc rows: slot0 = answer, slots 1.. = distractors
        enc = []
        for r in brows:
            ms = r["moves"][:1]
            cps = [m["stm_cp"] for m in ms]
            pi = f"{ms[0]['move']}:{1000}"
            enc_line = f"{r['fen']}|{ms[0]['move']}|{ms[0]['stm_cp']}|0.5|game|PI={pi}"
            di = depths.index(_bd(r["depth"], depths))
            enc.append((enc_line, di, r["depth"], r["fen"]))
        T = td.to_tensors(enc, neg_mode="random", neg_n=a.neg_n, threat_on=True)
        n = len(T["X"])
        line = f"{probe.strip().split('/')[-1]} n={n}: "
        for pt in a.pts.split(","):
            m = load_model(pt.strip(), dev)
            hit = 0
            with torch.no_grad():
                for i in range(0, n, 512):
                    idx = list(range(i, min(n, i + 512)))
                    B = td.batch_to(T, idx, dev)
                    if hasattr(m, "forward_candidates"):
                        f, t, p, _, _, c, *_ = m.forward_candidates(B["X"], B["D"], B["PIF"], B["PIT"])
                    else:
                        f, t, p, _, _ = m(B["X"])[:5]
                        c = None
                    l = td.candidate_logits(f, t, p, c, B["PIF"], B["PIT"], B["PIP"])
                    hit += (l.argmax(1) == 0).sum().item()
            line += f"{pt.strip().split('/')[-1]}={hit/n*100:.1f}%  "
            del m
        print(line, flush=True)
        del T


if __name__ == "__main__":
    main()
