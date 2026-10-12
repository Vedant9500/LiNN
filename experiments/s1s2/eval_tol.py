#!/usr/bin/env python3
"""Tolerance-aware rescoring of saved S1 checkpoints (eval-only, no training).

Exact-top1 understates decision quality: SF #1 vs #2 are often <=15cp apart
(both "best" tier per rl_bestmove_reward). Reports per model, same val split:
- exact top1 (candidate-rank, for reference)
- tol-top1@15/25/50cp: pred is a teacher move within gap of best
- neg-pick%: pred is an unevaluated (random-negative) move = clean miss
- cond cp-loss: mean (best_cp - pred_cp) over teacher-move picks
- Kendall tau: predicted logit order vs teacher order over the 3 positives

Negatives carry PIW=0, positives PIW>0 with PIW order == cp order (softmax is
monotonic), so no UCI matching is needed. cp gaps come from chains rows.
Usage: python3 eval_tol.py [--temps 100,200,400]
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
from s1_probe import load_temp  # noqa: E402


def tau3(pred_order):
    """Kendall tau over ranked items given predicted rank positions (0=top)."""
    k = len(pred_order)
    conc = disc = 0
    for i in range(k):
        for j in range(i + 1, k):
            if (pred_order[i] - pred_order[j]) < 0:
                conc += 1
            elif (pred_order[i] - pred_order[j]) > 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else 0.0


@torch.no_grad()
def score_model(m, V, gaps, dev, chunk=4096, use_cond=False):
    """gaps: [n,3] cp gaps of rank1/2/3 vs best (gap[:,0]==0)."""
    m.eval()
    n = len(V["X"])
    exact = t15 = t25 = t50 = neg = 0
    cploss = []
    taus = []
    for i in range(0, n, chunk):
        j = torch.arange(i, min(i + chunk, n))
        B = batch_to(V, j, dev)
        if use_cond and hasattr(m, "forward_candidates"):
            f, t, p, _, _, corr, _ = m.forward_candidates(
                B["X"], B["D"], B["PIF"], B["PIT"])
        else:
            f, t, p, _, _ = m(B["X"])[:5]
            corr = None
        L = candidate_logits(f, t, p, corr, B["PIF"], B["PIT"], B["PIP"])
        piw = B["PIW"]
        pos = (piw > 0)
        pred = L.argmax(1)
        pred_pos = pos.gather(1, pred[:, None]).squeeze(1)
        # rank of pred among positives by PIW desc (0=best); -1 if negative
        order = piw.argsort(1, descending=True)
        is_pred = (order == pred[:, None]).nonzero()
        for k in range(len(j)):
            g = i + k
            if not bool(pred_pos[k]):
                neg += 1
                continue
            row = (order[k] == pred[k]).nonzero(as_tuple=True)[0]
            r = int(row[0]) if len(row) else -1
            if r < 0 or r > 2:
                neg += 1
                continue
            gap = float(gaps[g][r])
            if r == 0:
                exact += 1
            if gap <= 15:
                t15 += 1
            if gap <= 25:
                t25 += 1
            if gap <= 50:
                t50 += 1
            cploss.append(min(gap, 1000.0))
            pslots = order[k][pos[k][order[k]]]  # positive slots, teacher-rank order
            ll = L[k][pslots].cpu().numpy()
            net_rank = np.argsort(np.argsort(-ll))  # net position of teacher i
            taus.append(tau3(net_rank))
    return dict(n=n, exact=exact / n * 100, t15=t15 / n * 100, t25=t25 / n * 100,
                t50=t50 / n * 100, neg=neg / n * 100,
                cploss=float(np.mean(cploss)) if cploss else -1.0,
                tau=float(np.mean(taus)) if taus else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", default="100,200,400")
    ap.add_argument("--models", default="",
                    help="comma-separated model tags (basename, no .pt); overrides temps loop")
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--neg-mode", default="random", choices=["random", "hard"])
    ap.add_argument("--tier", default="nano", choices=["nano", "micro", "condmicro"])
    ap.add_argument("--model-path", default="",
                    help="explicit .pt file (overrides out/{name}.pt; for cross-"
                         "experiment models like sf-chain-distill/out/endfin.pt)")
    ap.add_argument("--threat", action="store_true",
                    help="encode live threat planes (models trained threat-on; "
                         "judging them on zeros is a train/infer mismatch)")
    ap.add_argument("--cond", action="store_true",
                    help="score with the cond correction (forward_candidates)")
    ap.add_argument("--hard-negs", action="store_true")
    ap.add_argument("--encode-workers", type=int, default=8)
    a = ap.parse_args()
    temps = [float(x) for x in a.temps.split(",")]

    depths = list(LICH_DEPTHS)
    dmap = make_depth_map(depths)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chain_path = os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains

    # FEN -> top3 cps (temp-independent); gap vs best.
    cps = {}
    for line in open(chain_path):
        r = json.loads(line)
        ms = r["moves"][:3]
        if len(ms) < 3:
            continue
        c = [m["stm_cp"] for m in ms]
        cps[r["fen"]] = c

    print(f"{'model':28s} {'exact':>6s} {'t@15':>6s} {'t@25':>6s} {'t@50':>6s} {'neg%':>6s} {'cploss':>7s} {'tau':>6s}", flush=True)
    temps = [0.0] if a.models else temps
    for temp in temps:
        rows = load_temp(chain_path, depths, dmap, temp=(temp or 200.0), hard_negs=a.hard_negs)
        _, va_rows = fen_split(rows, 0.1, a.seed)
        del rows
        va_rows = [r for r in va_rows if r[3] in cps]  # 3-move rows only
        gaps = np.array([[0.0, cps[r[3]][0] - cps[r[3]][1],
                          cps[r[3]][0] - cps[r[3]][2]] for r in va_rows], dtype=np.float32)
        if a.neg_mode == "hard":
            from s1_probe import encode_hard as _eh
            V = _eh(va_rows, neg_n=2, threat_fens=a.threat)
        else:
            V = to_tensors(va_rows, neg_mode="random", neg_n=2, threat_on=a.threat,
                           workers=a.encode_workers)
        del va_rows
        assert len(V["X"]) == len(gaps), (len(V["X"]), len(gaps))
        names = a.models.split(",") if a.models else [f"s1-{n}-t{int(temp)}-neg2" for n in ("mixed", "deep")]
        for name in names:
            if a.model_path:
                tag = a.model_path
                label = os.path.basename(tag)
            else:
                tag = f"out/{name}.pt"
                label = name
            if a.tier == "micro":
                from model_micro import Micro as _M
                m = _M().to(dev)
            elif a.tier == "condmicro":
                sys.path.insert(0, os.path.join(HERE, "..", "sf-chain-distill"))
                from cond_micro import CondMicroFiLM as _M
                m = _M().to(dev)
            else:
                m = Nano().to(dev)
            mp = tag if os.path.isabs(tag) else os.path.join(HERE, tag)
            m.load_state_dict(torch.load(mp, map_location=dev, weights_only=True))
            s = score_model(m, V, gaps, dev, use_cond=a.cond)
            print(label.ljust(28) +
                  f" {s['exact']:6.1f} {s['t15']:6.1f} {s['t25']:6.1f} {s['t50']:6.1f}"
                  f" {s['neg']:6.1f} {s['cploss']:7.1f} {s['tau']:6.3f}", flush=True)
        del V
        import gc as _gc
        _gc.collect()


if __name__ == "__main__":
    main()
