#!/usr/bin/env python3
"""WAC@0 searchless gate: pure S1 policy top-1/top-3 vs WAC solutions.

No search, no server, no src edits. Loads the ship .pt in torch, gathers
factorized from/to+promo logits over legal moves (stm-mirrored frame, same
rule as dataset.encode_line), argmax vs bm set. Misses -> out/wac0-miss.txt
(future S2/memory material, same role as blundermine rows).

Usage: python3 wac0.py [--model out/s1-mixed-t200-neg2-h1r1-ext7.pt]
  [--epd /mnt/data/lily/tactics/wac.epd]
"""
import argparse
import os
import sys
import time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "training"))
sys.path.insert(0, HERE)
from dataset import encode_line  # noqa: E402
from model_nano import Nano  # noqa: E402
from s2_audit import audit_pick  # noqa: E402

PROMO = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def mirror_uci(uci):
    mv = chess.Move.from_uci(uci)
    return chess.square_name(chess.square_mirror(mv.from_square)) + \
        chess.square_name(chess.square_mirror(mv.to_square)) + \
        (chess.piece_symbol(mv.promotion) if mv.promotion else "")


def parse_epd(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or " bm " not in line:
            continue
        fen, rest = line.split(" bm ", 1)
        moves = rest.split(";")[0].strip().replace(",", " ").split()
        rows.append((fen.strip(), [m.strip() for m in moves if m.strip()]))
    return rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/s1-mixed-t200-neg2-h1r1-ext7.pt")
    ap.add_argument("--epd", default="/mnt/data/lily/tactics/wac.epd")
    ap.add_argument("--misses-out", default="out/wac0-miss.txt")
    ap.add_argument("--dump-picks", default=None,
                    help="tsv dump: fen, s1 pick, audit pick (orig coords) per row")
    ap.add_argument("--audit", type=float, default=0.0,
                    help="forced-evidence veto threshold (cp); 0=off, 300=ship")
    ap.add_argument("--guard", action="store_true",
                    help="skip material veto when candidate gives check")
    ap.add_argument("--tier", default="nano", choices=["nano", "micro"],
                    help="micro=2.5M plain Micro (same factorized heads)")
    ap.add_argument("--threat", action="store_true",
                    help="fill planes 12-17 live (threat-trained nets only; "
                         "zero-trained nets must stay zeros)")
    a = ap.parse_args()

    if a.tier == "micro":
        from model_micro import Micro as _M
        m = _M()
    else:
        m = Nano()
    m.load_state_dict(torch.load(os.path.join(HERE, a.model), map_location="cpu",
                                 weights_only=True))
    m.eval()
    rows = parse_epd(a.epd)
    print(f"{len(rows)} positions, model {a.model}", flush=True)
    dump_lines = []

    t1 = top3 = 0
    at1 = aovr = 0  # audit top1 / audit overrides of S1 #1
    cov = {1: 0, 3: 0, 5: 0, 8: 0, 16: 0}
    w1 = wn = b1 = bn = 0
    misses = []
    lat = []
    for fen, want in rows:
        b = chess.Board(fen)
        mirrored = (b.turn == chess.BLACK)
        if mirrored:
            b = b.mirror()
        want_u = set()
        for tok in want:
            try:
                mv = chess.Move.from_uci(tok if not mirrored else mirror_uci(tok))
                if mv in b.legal_moves:
                    want_u.add(mv.uci())
                    continue
            except ValueError:
                pass
            for mv in b.legal_moves:  # SAN fallback
                if b.san(mv).strip("+#") == tok.strip("+#"):
                    want_u.add(mv.uci())
                    break
        dummy = next(iter(b.legal_moves)).uci()
        e = encode_line(f"{b.fen()}|{dummy}|0|0.5|game")
        x = torch.from_numpy(np.asarray(e[0])).unsqueeze(0).float()
        x[:, 101] /= 100.0
        if a.threat:
            sys.path.insert(0, os.path.join(HERE, "..", "sf-chain-distill"))
            from threat import threat_planes_stm
            x[0, 12:18] = torch.from_numpy(
                threat_planes_stm(b.fen()).astype(np.float32))
            x[:, 17] /= 255.0  # plane 17 is value/9*255 (same rule as batch_to)
        t0 = time.perf_counter()
        F, T, P, _, _ = m(x)
        lat.append((time.perf_counter() - t0) * 1000)
        scored = []
        for mv in b.legal_moves:
            u = mv.uci()
            f_, t_ = mv.from_square, mv.to_square
            s = float(F[0, f_] + T[0, t_] + 0.2 * P[0, PROMO[mv.promotion]])
            scored.append((s, u))
        scored.sort(reverse=True)
        ranked = [u for _, u in scored]
        pick = ranked[0]
        if a.audit > 0:
            # veto chain in ORIGINAL coords (audit is frame-agnostic material truth)
            b0 = chess.Board(fen)
            cands = [(mirror_uci(u) if mirrored else u) for _, u in scored[:8]]
            pick0, _ = audit_pick(b0, cands, a.audit, guard_checks=a.guard)
            pick = mirror_uci(pick0) if mirrored else pick0
            if pick != ranked[0]:
                aovr += 1
            if pick in want_u:
                at1 += 1
        if a.dump_picks:
            au = pick if a.audit > 0 else "-"
            s1orig = mirror_uci(ranked[0]) if mirrored else ranked[0]
            auorig = (mirror_uci(au) if mirrored else au) if a.audit > 0 else "-"
            dump_lines.append(f"{fen}\t{s1orig}\t{auorig}")
        if ranked[0] in want_u:
            t1 += 1
        if any(u in want_u for u in ranked[:3]):
            top3 += 1
        else:
            misses.append(fen)
        for k in cov:
            if any(u in want_u for u in ranked[:k]):
                cov[k] += 1
        if mirrored:
            bn += 1
            b1 += (ranked[0] in want_u)
        else:
            wn += 1
            w1 += (ranked[0] in want_u)
    n = len(rows)
    print(f"WAC@0: top1={t1}/{n} ({t1/n*100:.1f}%) top3={top3}/{n} ({top3/n*100:.1f}%)", flush=True)
    if a.audit > 0:
        print(f"AUDIT@{a.audit:.0f}{'+guard' if a.guard else ''}: top1={at1}/{n} "
              f"({at1/n*100:.1f}%) override={aovr}/{n} ({aovr/max(1,n)*100:.1f}%)",
              flush=True)
    print("coverage@k: " + " ".join(f"@{k}={v/n*100:.1f}%" for k, v in sorted(cov.items())), flush=True)
    print(f"side split: white-stm {w1}/{wn} ({w1/max(1,wn)*100:.1f}%) black-stm {b1}/{bn} ({b1/max(1,bn)*100:.1f}%)", flush=True)
    print(f"cpu fwd latency: median={float(np.median(lat)):.2f}ms p95={float(np.percentile(lat,95)):.2f}ms (torch, {n} fwd)", flush=True)
    mp = os.path.join(HERE, a.misses_out)
    open(mp, "w").write("\n".join(misses) + ("\n" if misses else ""))
    print(f"misses -> {a.misses_out} ({len(misses)})", flush=True)
    if a.dump_picks:
        dp = os.path.join(HERE, a.dump_picks) if not os.path.isabs(a.dump_picks) else a.dump_picks
        open(dp, "w").write("\n".join(dump_lines) + "\n")
        print(f"picks -> {a.dump_picks} ({len(dump_lines)})", flush=True)


if __name__ == "__main__":
    main()
