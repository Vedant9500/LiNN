#!/usr/bin/env python3
"""Evaluate sequential-pilot checkpoints (Python-only; no Rust export yet).

Subcommands:
  heldout  paired legal-gather best-move accuracy on prep_seq heldout rows
           for one or more checkpoints (McNemar-style discordant counts).
  puzzles  DM 10k puzzle solve rate (history = puzzle moves played so far).
  games    searchless Python match between two checkpoints (temp 0.5 x8 plies).
"""
import argparse
import csv
import os
import sys
import time

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import PawnV3Config, PawnV3Transformer  # noqa: E402
from pawn_board import encode_fen  # noqa: E402

PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
REV_PROMO = "PNBRQK"


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfgd = {k: v for k, v in dict(ck["cfg"]).items()
            if k in PawnV3Config.__dataclass_fields__}
    m = PawnV3Transformer(PawnV3Config(**cfgd))
    m.load_state_dict(ck["sd"], strict=True)
    return m.to(dev).eval(), cfgd


def board_from_packed(pieces, castle, ep):
    """Reconstruct a chess.Board in STM frame (own = White)."""
    rows = []
    for r in range(7, -1, -1):
        s = ""
        empty = 0
        for f in range(8):
            c = int(pieces[r * 8 + f])
            if c == 0:
                empty += 1
                continue
            if empty:
                s += str(empty); empty = 0
            p = REV_PROMO[(c - 1) % 6]
            s += p if c <= 6 else p.lower()
        if empty:
            s += str(empty)
        rows.append(s)
    cast = "".join(ch for ch, bit in (("K", 1), ("Q", 2), ("k", 4), ("q", 8)) if castle & bit) or "-"
    eps = "-" if ep == 0 else f"{chr(96 + ep)}6"
    return chess.Board(f"{'/'.join(rows)} w {cast} {eps} 0 1")


def legal_idx(board):
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append(mv.from_square * 64 + mv.to_square)
    return out


@torch.no_grad()
def heldout(models, data, cap, batch=1024):
    z = np.load(os.path.join(data, "heldout.npz"))
    boards, aux, best = z["boards"], z["aux"], z["best_idx"]
    hist = z["hist"]
    n = min(cap, len(best)) if cap else len(best)
    dev = next(models[0].parameters()).device
    correct = [np.zeros(n, dtype=bool) for _ in models]
    for s in range(0, n, batch):
        e = min(n, s + batch)
        b = torch.from_numpy(boards[s:e].astype(np.int64)).to(dev)
        a = torch.from_numpy(aux[s:e].astype(np.int64)).to(dev)
        h = torch.from_numpy(hist[s:e].astype(np.int64)).to(dev)
        # legal masks per row (python-chess, STM frame)
        legals = []
        for i in range(s, e):
            bd = board_from_packed(boards[i], int(aux[i][0]), int(aux[i][1]))
            legals.append(legal_idx(bd))
        for mi, m in enumerate(models):
            pol = m(b, a, history=h if m.cfg.history_moves else None)["pol"][:, :4096]
            pick = np.empty(e - s, dtype=np.int64)
            for j, idxs in enumerate(legals):
                pick[j] = idxs[int(torch.argmax(pol[j, idxs]).item())]
            correct[mi][s:e] = pick == best[s:e]
        if s % (batch * 20) == 0:
            print(f"  heldout {e}/{n} acc={[f'{c[:e].mean():.4f}' for c in correct]}", flush=True)
    return correct


def encode_state(board: chess.Board, played_moves):
    """-> (pieces, aux, hist(K=12,3)) tensors-ready arrays for one position."""
    pieces, castle, ep, flip = encode_fen(board.fen())
    K = 12
    hist = np.zeros((K, 3), dtype=np.int64)
    hist[:, 0] = 64; hist[:, 1] = 64
    for slot in range(K):
        j = len(played_moves) - 1 - slot
        if j < 0:
            break
        mv = played_moves[j]
        f, t = mv.from_square, mv.to_square
        if flip:
            f ^= 56; t ^= 56
        hist[slot] = (f, t, PROMO_CODE[mv.promotion])
    return pieces, (castle, ep), hist


@torch.no_grad()
def puzzles(model, path, batch=512):
    rows = list(csv.DictReader(open(path)))
    dev = next(model.parameters()).device
    solved = np.zeros(len(rows), dtype=bool)
    # state per puzzle
    boards = [chess.Board(r["FEN"]) for r in rows]
    sol = [r["Moves"].split() for r in rows]
    played = [[] for _ in rows]
    alive = list(range(len(rows)))
    # opponent first move
    for i in alive:
        mv = chess.Move.from_uci(sol[i][0])
        boards[i].push(mv); played[i].append(mv)
    turn = 1  # index into sol for model moves (odd entries are opponent replies)
    while alive:
        nxt = []
        for s in range(0, len(alive), batch):
            grp = alive[s:s + batch]
            B = len(grp)
            pieces = np.zeros((B, 64), dtype=np.int64)
            aux = np.zeros((B, 2), dtype=np.int64)
            hist = np.zeros((B, 12, 3), dtype=np.int64)
            legals = []
            for j, i in enumerate(grp):
                p, a, h = encode_state(boards[i], played[i])
                pieces[j] = p; aux[j] = a; hist[j] = h
                legals.append(legal_idx(boards[i]))
            pol = model(torch.from_numpy(pieces).to(dev), torch.from_numpy(aux).to(dev),
                        history=torch.from_numpy(hist).to(dev)
                        if model.cfg.history_moves else None)["pol"][:, :4096]
            for j, i in enumerate(grp):
                idxs = legals[j]
                pick_idx = idxs[int(torch.argmax(pol[j, idxs]).item())]
                # map idx back to legal move (queen frame; promo queen if any)
                cand = [mv for mv in boards[i].legal_moves
                        if mv.from_square * 64 + mv.to_square == pick_idx
                        and mv.promotion in (None, chess.QUEEN)]
                mv = cand[0]
                boards[i].push(mv); played[i].append(mv)
                if boards[i].is_checkmate():
                    solved[i] = True
                    continue
                want = sol[i][turn] if turn < len(sol[i]) else None
                if want is None or mv.uci() != want:
                    continue  # failed (or beyond solution: treat as solved only if mate above)
                # opponent reply
                if turn + 1 < len(sol[i]):
                    omv = chess.Move.from_uci(sol[i][turn + 1])
                    boards[i].push(omv); played[i].append(omv)
                    nxt.append(i)
                else:
                    solved[i] = True
        alive = nxt
        turn += 2
        if turn > 40:
            break
    return solved


@torch.no_grad()
def games(ma, mb, n_games=500, seed=42, open_plies=8, temp=0.5):
    rng = np.random.default_rng(seed)
    dev = next(ma.parameters()).device
    boards = [chess.Board() for _ in range(n_games)]
    played = [[] for _ in range(n_games)]
    a_white = [i % 2 == 0 for i in range(n_games)]

    def finished(b):
        return b.is_game_over(claim_draw=True) or b.ply() >= 400

    def model_moves(model, grp, t):
        B = len(grp)
        pieces = np.zeros((B, 64), dtype=np.int64)
        aux = np.zeros((B, 2), dtype=np.int64)
        hist = np.zeros((B, 12, 3), dtype=np.int64)
        legals = []
        for j, i in enumerate(grp):
            p, a, h = encode_state(boards[i], played[i])
            pieces[j] = p; aux[j] = a; hist[j] = h
            legals.append([mv for mv in boards[i].legal_moves
                           if mv.promotion in (None, chess.QUEEN)])
        pol = model(torch.from_numpy(pieces).to(dev), torch.from_numpy(aux).to(dev),
                    history=torch.from_numpy(hist).to(dev)
                    if model.cfg.history_moves else None)["pol"][:, :4096].float()
        out = []
        for j, i in enumerate(grp):
            idxs = [mv.from_square * 64 + mv.to_square for mv in legals[j]]
            logits = pol[j, idxs]
            if t and t > 0:
                p = torch.softmax(logits / t, dim=0).cpu().numpy()
                k = int(rng.choice(len(idxs), p=p))
            else:
                k = int(torch.argmax(logits).item())
            out.append(legals[j][k])
        return out

    while True:
        live = [i for i in range(n_games) if not finished(boards[i])]
        if not live:
            break
        for is_a in (True, False):
            grp = [i for i in live
                   if ((boards[i].turn == chess.WHITE) == a_white[i]) == is_a
                   and not finished(boards[i])]
            if not grp:
                continue
            model = ma if is_a else mb
            t = temp if boards[grp[0]].ply() < open_plies else 0.0
            opening = [i for i in grp if boards[i].ply() < open_plies]
            rest = [i for i in grp if i not in set(opening)]
            for sub, tt in ((opening, temp), (rest, 0.0)):
                if not sub:
                    continue
                for i, mv in zip(sub, model_moves(model, sub, tt)):
                    boards[i].push(mv); played[i].append(mv)
    w = d = l = 0
    for i, b in enumerate(boards):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
        elif (out.winner == chess.WHITE) == a_white[i]:
            w += 1
        else:
            l += 1
    return w, d, l


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("heldout")
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--data", required=True)
    p.add_argument("--cap", type=int, default=200000)
    p = sub.add_parser("puzzles")
    p.add_argument("ckpt")
    p.add_argument("--csv", default="/mnt/games/linn-trackb/data/puzzles.csv")
    p = sub.add_parser("games")
    p.add_argument("ckpt_a"); p.add_argument("ckpt_b")
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.cmd == "heldout":
        models = [load_model(c, dev)[0] for c in args.ckpts]
        correct = heldout(models, args.data, args.cap)
        for c, corr in zip(args.ckpts, correct):
            print(f"{c}: heldout legal acc = {corr.mean():.4f} (n={len(corr)})")
        if len(models) == 2:
            a, b = correct
            both = int((a & b).sum()); ao = int((a & ~b).sum()); bo = int((~a & b).sum())
            neither = int((~a & ~b).sum())
            import math
            z = (ao - bo) / math.sqrt(ao + bo) if ao + bo else 0.0
            print(f"paired: both={both} A-only={ao} B-only={bo} neither={neither} "
                  f"delta={(ao-bo)/len(a)*100:+.3f}pp z={z:+.2f}")
    elif args.cmd == "puzzles":
        m, _ = load_model(args.ckpt, dev)
        t0 = time.time()
        solved = puzzles(m, args.csv)
        print(f"{args.ckpt}: puzzles solved {int(solved.sum())}/10000 "
              f"({solved.mean()*100:.2f}%) in {time.time()-t0:.0f}s")
    elif args.cmd == "games":
        ma, _ = load_model(args.ckpt_a, dev)
        mb, _ = load_model(args.ckpt_b, dev)
        t0 = time.time()
        w, d, l = games(ma, mb, args.games, args.seed)
        n = w + d + l
        score = (w + 0.5 * d) / n
        elo = 400 * np.log10(score / (1 - score)) if 0 < score < 1 else float("inf")
        print(f"A vs B searchless (Python): +{w} ={d} -{l} score={score:.3f} "
              f"Elo(A-B)={elo:+.0f} in {time.time()-t0:.0f}s")
        print(f"  A={args.ckpt_a}\n  B={args.ckpt_b}")


if __name__ == "__main__":
    main()
