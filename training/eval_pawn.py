#!/usr/bin/env python3
"""Searchless move selection + DeepMind puzzle protocol for Track B models.

Port of d3xvn/pawn `pawn/engine.py`: legal-move masking at inference
(under-promotions dropped — they share the queen-promo slot), optional
`--avoid-repetition` filter (skip repeating moves while the value head says
the position is winning), and exact-sequence puzzle scoring: Moves[0] is the
opponent's move, the model plays every odd ply and must match the solution
exactly, except that any mating move also counts as solved.

Usage: python3 eval_pawn.py CKPT.pt --puzzles puzzles.csv [--limit 1000]
"""
import argparse
import csv
import json

import chess
import numpy as np
import torch

from model import load_v3_checkpoint


def load_checkpoint(path: str, device="cpu"):
    return load_v3_checkpoint(path, device=device, stripped=True)
from pawn_board import compute_aux_masks, encode_board, legal_move_indices


class Engine:
    def __init__(self, model, device="cuda", batch: int = 512):
        self.model = model
        self.device = device
        self.batch = batch

    @torch.no_grad()
    def logits(self, boards):
        imode = getattr(getattr(self.model, "cfg", None), "input_masks", "none")
        need_masks = imode != "none"
        need_checks = imode == "full"
        pieces, aux, flips, masks = [], [], [], []
        for b in boards:
            p, a, f = encode_board(b)
            pieces.append(p)
            aux.append(a)
            flips.append(f)
            if need_masks:
                masks.append(compute_aux_masks(b, f, need_checks=need_checks))
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            p = torch.as_tensor(np.stack(pieces[i:i + self.batch]), device=self.device)
            a = torch.as_tensor(np.stack(aux[i:i + self.batch]), device=self.device)
            m = torch.as_tensor(np.stack(masks[i:i + self.batch]), device=self.device) if need_masks else None
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                 enabled=self.device.startswith("cuda")):
                pl, v = self.model(p, a, masks=m) if need_masks else self.model(p, a)
            pol.append(pl.float().cpu().numpy())
            val.append(torch.sigmoid(v.float()).cpu().numpy())
        return np.concatenate(pol), np.concatenate(val), flips

    def best_moves(self, boards, temperature: float = 0.0, rng=None,
                   avoid_repetition: bool = False):
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        out = []
        for b, logits, v, flip in zip(boards, pol, val, flips):
            legal = legal_move_indices(b, flip)
            if avoid_repetition and v > 0.6:
                fresh = []
                for i, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((i, mv))
                    b.pop()
                legal = fresh or legal
            scores = logits[[i for i, _ in legal]]
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = int((rng or np.random).choice(len(legal), p=p / p.sum()))
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


def puzzle_accuracy(model, device="cuda", path="puzzles.csv", limit=None,
                    batch: int = 512):
    """DeepMind protocol (upstream pawn/engine.py), plus Lichess theme
    breakdown when the csv carries a Themes column (docs/09 §9.2)."""
    was_training = model.training
    model.eval()
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))[:limit]
        engine = Engine(model, device=device, batch=batch)
        boards = [chess.Board(r["FEN"]) for r in rows]
        moves = [r["Moves"].split() for r in rows]
        solved = [None] * len(rows)
        ply = 0
        while True:
            active = [i for i in range(len(rows)) if solved[i] is None]
            if not active:
                break
            need = []
            for i in active:
                if ply >= len(moves[i]):
                    solved[i] = True
                elif ply % 2 == 0:
                    boards[i].push_uci(moves[i][ply])
                else:
                    need.append(i)
            for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
                boards[i].push(mv)
                if mv.uci() != moves[i][ply]:
                    solved[i] = boards[i].is_checkmate()
            ply += 1
        ratings = np.array([int(r["Rating"]) for r in rows])
        solved = np.array(solved, dtype=bool)
        bands = {}
        for lo in range(0, 3200, 400):
            m = (ratings >= lo) & (ratings < lo + 400)
            if m.any():
                bands[f"{lo}-{lo + 399}"] = (float(solved[m].mean()), int(m.sum()))
        result = {"acc": float(solved.mean()), "n": int(len(rows)), "bands": bands}
        if rows and "Themes" in rows[0]:
            from collections import defaultdict
            tot, hit = defaultdict(int), defaultdict(int)
            for r, s in zip(rows, solved):
                for t in r["Themes"].split():
                    tot[t] += 1
                    hit[t] += int(s)
            key_themes = ["mate", "fork", "pin", "skewer", "discoveredAttack",
                          "crushing", "hangingPiece", "endgame", "middlegame"]
            result["themes"] = {t: (hit[t] / tot[t], tot[t])
                                for t in key_themes if tot.get(t, 0) >= 20}
        return result
    finally:
        model.train(was_training)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--puzzles", default="puzzles.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model = load_checkpoint(args.ckpt, device=args.device)
    res = puzzle_accuracy(model, device=args.device, path=args.puzzles,
                          limit=args.limit, batch=args.batch)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
