#!/usr/bin/env python3
"""S2 audit: S1-default + forced-evidence veto chain (value-net-free).

Per position: S1 top-k candidates (ship net, full legal list) -> audit #1:
  push candidate; mate delivered -> ACCEPT immediately; stalemate -> veto.
  Else FULL-WIDTH opponent replies (no net, material truth only):
    - any reply delivers checkmate -> VETO (forced evidence)
    - min over replies of stm-relative material < M0 - threshold -> VETO
  First non-vetoed candidate wins. All vetoed -> fall back to S1 #1.
Never compares challengers by opinion; veto-or-keep in S1 order only.
Threshold sweep: sound sacs (~-200) should survive 300; unsound piece sacs die.

Metrics: eval_tol.py shape (exact/t@50/miss/cploss) + veto/override rates +
veto precision P(vetoed #1 was not teacher-best). Miss = outside teacher top-3.
Usage: python3 s2_audit.py [--max-rows 2000 --thresholds 200,300,500 --top-k 8]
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))

from s2_verify import to_frame, mass_order, fwd_fens  # noqa: E402
from train_depth import mirror_uci  # noqa: E402

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def mat_stm(b):
    """Stm-relative material (centipawns, K=0)."""
    s = 0
    for pt, v in VAL.items():
        s += v * (len(b.pieces(pt, chess.WHITE)) - len(b.pieces(pt, chess.BLACK)))
    return s if b.turn == chess.WHITE else -s


def audit_pick(b0, cands, thr, guard_checks=False):
    """Veto chain on orig-coords board. Returns (pick_uci, n_vetoed).
    guard_checks: skip the material clause when the candidate gives check
    (sac-attack pattern — 1.5-ply material can't see past a sound sac)."""
    M0 = mat_stm(b0)
    for pos, u in enumerate(cands):
        b = b0.copy()
        b.push(chess.Move.from_uci(u))
        if b.legal_moves.count() == 0:
            if b.is_checkmate():
                return u, pos  # delivered mate: accept immediately
            continue  # self-stalemate: veto, try next
        gives_check = b.is_check()
        mated = False
        worst = 1e18
        for reply in b.legal_moves:  # FULL WIDTH, material truth
            b.push(reply)
            if b.is_checkmate():
                mated = True
                b.pop()
                break
            v = mat_stm(b)  # stm == root stm (2 plies), directly comparable
            worst = min(worst, v)
            b.pop()
        if mated:
            continue  # forced evidence: allows mate-in-1, always veto
        if not (guard_checks and gives_check) and worst < M0 - thr:
            continue  # vetoed: try next candidate
        return u, pos
    return cands[0], len(cands)  # all vetoed: fall back to #1


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/s1-mixed-t200-neg2-h1r1-ext7.pt")
    ap.add_argument("--chains", default="../sf-chain-distill/out/lich1m.jsonl")
    ap.add_argument("--max-rows", type=int, default=2000)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--thresholds", default="200,300,500")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--guard", action="store_true",
                    help="skip material veto when candidate gives check")
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(HERE, "..", "sf-chain-distill"))
    from model_nano import Nano  # noqa: E402

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chain_path = os.path.join(HERE, a.chains) if not os.path.isabs(a.chains) else a.chains
    m = Nano().to(dev)
    m.load_state_dict(torch.load(os.path.join(HERE, a.model), map_location=dev,
                                 weights_only=True))
    m.eval()

    recs = []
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
    val = [r for r in recs if r[0] in val_fens][:a.max_rows]
    print(f"val-gate {len(val)} (same seed-7 split as s2_verify)", flush=True)

    # S1 ranking pass only — audit itself is net-free
    t0 = time.time()
    RF, RT, RP, _ = fwd_fens(m, [to_frame(f)[0].fen() for f, _, _, _, _ in val], dev)
    cand_moves, base_pick = [], []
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

    thresholds = [float(x) for x in a.thresholds.split(",")]

    def audit_row(fen, cands, thr):
        """Returns (pick_pos, n_vetoed). n_vetoed = candidates rejected before pick."""
        b0 = chess.Board(fen)
        pick, nvet = audit_pick(b0, cands, thr, guard_checks=a.guard)
        return cands.index(pick), nvet

    t0 = time.time()
    for thr in thresholds:
        res = collections.Counter()
        cploss = collections.defaultdict(list)
        vetoed_best_n = vetoed_best_tot = 0
        for i, (fen, best, top3, cps, _) in enumerate(val):
            gaps = {u: cps[0] - c for u, c in zip(top3, cps)}
            bp = base_pick[i]
            pos, nvet = audit_row(fen, cand_moves[i], thr)
            pick = cand_moves[i][pos] if pos < len(cand_moves[i]) else bp
            for tag, p in (("s1", bp), ("audit", pick)):
                if p == best:
                    res[(tag, "exact")] += 1
                    g = 0.0
                elif p in gaps:
                    g = gaps[p]
                    res[(tag, "t" + ("15" if g <= 15 else "25" if g <= 25
                                     else "50" if g <= 50 else "miss"))] += 1
                else:
                    res[(tag, "miss")] += 1
                    g = None
                if g is not None:
                    cploss[tag].append(g)
            if pos > 0:
                res[("audit", "override")] += 1
            res[("audit", "vetoes")] += nvet
            # veto precision: was S1 #1 actually wrong when vetoed?
            if nvet > 0:
                vetoed_best_tot += 1
                if bp != best:
                    vetoed_best_n += 1
        tot = len(val)
        out = []
        for tag in ("s1", "audit"):
            e = res[(tag, "exact")] / tot * 100
            t50 = sum(res[(tag, k)] for k in ("exact", "t15", "t25", "t50")) / tot * 100
            ms = res[(tag, "miss")] / tot * 100
            cl = float(np.mean(cploss[tag])) if cploss[tag] else -1
            out.append(f"{tag}: exact={e:.1f}% t@50={t50:.1f}% miss={ms:.1f}% cploss={cl:.1f}")
        ovr = res[("audit", "override")] / tot * 100
        avgv = res[("audit", "vetoes")] / tot
        prec = vetoed_best_n / max(1, vetoed_best_tot) * 100
        print(f"thr={thr:.0f} | {' | '.join(out)} | override={ovr:.1f}% "
              f"avgveto={avgv:.2f} veto-prec={prec:.0f}% ({vetoed_best_n}/{vetoed_best_tot})",
              flush=True)
    print(f"audit {time.time()-t0:.1f}s net-free", flush=True)


if __name__ == "__main__":
    main()
