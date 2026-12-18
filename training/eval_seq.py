#!/usr/bin/env python3
"""Evaluate sequential-pilot checkpoints (Python-only; no Rust export yet).

Subcommands:
  heldout  paired legal-gather best-move accuracy on prep_seq heldout rows
           for one or more checkpoints (+ game-level bootstrap CI for 2,
           + optional --rep-slice repetition-decision stats).
  puzzles  DM 10k puzzle solve rate (history = puzzle moves played so far).
  games    searchless Python match between two checkpoints. Openings are
           generated once per pair (temp 0.5, model A) and played with
           colors reversed; Elo CI by resampling opening pairs.

All move gathering goes through pawn_board.legal_move_indices(board, flip):
the model consumes/produces STM-frame slots, so Black-to-move positions must
flip squares (^56) both ways. (The pre-fix version gathered absolute slots
for Black — every Black move evaluated was garbage.)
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
from pawn_board import compute_aux_masks, encode_fen, legal_move_indices  # noqa: E402

PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
REV_PROMO = "PNBRQK"
CONST_MOVE = (8, 16, 0)  # a2a3 placeholder for constant-history arms


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfgd = {k: v for k, v in dict(ck["cfg"]).items()
            if k in PawnV3Config.__dataclass_fields__}
    m = PawnV3Transformer(PawnV3Config(**cfgd))
    m.load_state_dict(ck["sd"], strict=True)
    m = m.to(dev).eval()
    m._hist_mode = ck.get("history_mode", "real")
    return m, cfgd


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
    """STM-frame legal slots for a board already in STM frame (own=White)."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append(mv.from_square * 64 + mv.to_square)
    return out


def absolute_board(pieces, castle, ep, flip):
    """Reconstruct the absolute-frame board from STM-packed codes + flip."""
    stm = board_from_packed(pieces, castle, ep)
    if not flip:
        return stm
    # mirror squares ^56, swap case, black to move, castling/ep transformed
    b = chess.Board.empty()
    for sq in chess.SQUARES:
        pt = stm.piece_type_at(sq)
        if pt:
            color = not stm.color_at(sq)
            b.set_piece_at(sq ^ 56, chess.Piece(pt, color))
    b.turn = chess.BLACK
    c = ""
    if castle & 1: c += "k"
    if castle & 2: c += "q"
    if castle & 4: c += "K"
    if castle & 8: c += "Q"
    # canonical KQkq order
    cast = "".join(ch for ch in "KQkq" if ch in c) or "-"
    b.set_castling_fen(cast)
    if ep:
        b.ep_square = chess.square(chess.square_file(stm.ep_square),
                                     7 - chess.square_rank(stm.ep_square))
    return b


def prep_hist(arr, K, mode):
    """Stored 12-slot hist -> model K slots (newest K), honoring constant mode."""
    h = arr[:, :K].copy()
    if mode == "constant":
        valid = h[:, :, 0] != 64
        out = np.zeros_like(h)
        out[:, :, 0] = 64; out[:, :, 1] = 64
        out[valid] = CONST_MOVE
        h = out
    return h


def encode_state(board: chess.Board, played_moves, K=12, mode="real"):
    """-> (pieces, aux, hist(K,3)) for one position (STM frame)."""
    pieces, castle, ep, flip = encode_fen(board.fen())
    hist = np.zeros((max(K, 0), 3), dtype=np.int64)
    if K > 0:
        hist[:, 0] = 64; hist[:, 1] = 64
        for slot in range(K):
            j = len(played_moves) - 1 - slot
            if j < 0:
                break
            if mode == "constant":
                hist[slot] = CONST_MOVE
                continue
            mv = played_moves[j]
            f, t = mv.from_square, mv.to_square
            if flip:
                f ^= 56; t ^= 56
            hist[slot] = (f, t, PROMO_CODE[mv.promotion])
    return pieces, (castle, ep), hist


def _masks_for(model, boards, idxs, dev):
    """pe2/full input masks for models that need them (v6 arms: none -> None).

    compute_aux_masks(board, flip) matches prep_v2 REC_DT_V2 bytes; only the
    pinned/escape channels (indices 1,2) are consumed by pe2, so the costly
    gives-check scan is skipped.
    """
    if model.cfg.input_masks == "none":
        return None
    m = np.stack([compute_aux_masks(boards[i], boards[i].turn == chess.BLACK,
                                     need_checks=False) for i in idxs])
    return torch.from_numpy(m).to(dev)  # uint8 packed bytes; see unpack_masks_to_sq


@torch.no_grad()
def heldout(models, data, cap, batch=1024):
    z = np.load(os.path.join(data, "heldout.npz"))
    boards, aux, best, hist = z["boards"], z["aux"], z["best_idx"], z["hist"]
    n = min(cap, len(best)) if cap else len(best)
    dev = next(models[0].parameters()).device
    correct = [np.zeros(n, dtype=bool) for _ in models]
    picks = [np.zeros(n, dtype=np.int64) for _ in models]
    for s in range(0, n, batch):
        e = min(n, s + batch)
        mask = np.zeros((e - s, 4096), dtype=bool)
        for j in range(s, e):
            bd = board_from_packed(boards[j], int(aux[j][0]), int(aux[j][1]))
            mask[j - s, legal_idx(bd)] = True
        b = torch.from_numpy(boards[s:e].astype(np.int64)).to(dev)
        a = torch.from_numpy(aux[s:e].astype(np.int64)).to(dev)
        mask_t = torch.from_numpy(mask).to(dev)
        for mi, m in enumerate(models):
            K = m.cfg.history_moves
            h = None
            if K > 0:
                hh = prep_hist(hist[s:e], K, getattr(m, "_hist_mode", "real"))
                h = torch.from_numpy(hh.astype(np.int64)).to(dev)
            pol = m(b, a, history=h)["pol"][:, :4096]
            pick = pol.masked_fill(~mask_t, -1e9).argmax(-1).cpu().numpy()
            picks[mi][s:e] = pick
            correct[mi][s:e] = pick == best[s:e]
        if s % (batch * 20) == 0:
            print(f"  heldout {e}/{n} acc={[f'{c[:e].mean():.4f}' for c in correct]}", flush=True)
    return correct, picks


def game_bootstrap_ci(correct_a, correct_b, gid):
    """CI for row-weighted accuracy delta resampling whole games."""
    games = {}
    for i, g in enumerate(gid):
        games.setdefault(int(g), []).append(i)
    per = []
    for idxs in games.values():
        idxs = np.array(idxs)
        per.append((len(idxs), int(correct_a[idxs].sum()), int(correct_b[idxs].sum())))
    per = np.array(per, dtype=np.float64)
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(2000):
        sel = per[rng.integers(0, len(per), len(per))]
        deltas.append((sel[:, 1].sum() - sel[:, 2].sum()) / sel[:, 0].sum())
    deltas = np.array(deltas)
    return np.percentile(deltas, [2.5, 50, 97.5])


def rep_slice(models, data, correct, picks, cap_rows):
    """Repetition-decision stats on held-out games (needs flip+gid columns)."""
    z = np.load(os.path.join(data, "heldout.npz"))
    if "flip" not in z.files or "gid" not in z.files:
        print("rep-slice: npz lacks flip/gid columns (pre-fix prep); skipping")
        return
    boards, aux, flip, gid = z["boards"], z["aux"], z["flip"], z["gid"]
    best, swp = z["best_idx"], z["score_wp"]
    n = min(cap_rows, len(best))
    stats = {"slice": 0, "teacher_repeat": 0}
    model_rep = [0] * len(models)
    i = 0
    while i < n:
        j = i
        while j < n and gid[j] == gid[i]:
            j += 1
        # one game: absolute boards in order
        seen = {}
        abs_boards = []
        for k in range(i, j):
            abs_boards.append(absolute_board(boards[k], int(aux[k][0]), int(aux[k][1]), bool(flip[k])))
        hm = 0  # plies since last irreversible move (reconstructed boards lose the clock)
        for t, k in enumerate(range(i, j)):
            b = abs_boards[t]
            key = b._transposition_key()
            if t > 0:
                prev = abs_boards[t - 1]
                if prev.pawns.bit_count() != b.pawns.bit_count() or prev.occupied.bit_count() != b.occupied.bit_count():
                    hm = 0
                else:
                    hm += 1
            if 0 < t and hm >= 3 and swp[k] > 0.60:
                pairs = legal_move_indices(b, bool(flip[k]))
                idx2move = dict(pairs)
                repeat_moves = {}
                for mv in b.legal_moves:
                    if mv.promotion and mv.promotion != chess.QUEEN:
                        continue
                    b.push(mv)
                    if b._transposition_key() in seen:
                        repeat_moves[mv] = seen[b._transposition_key()]
                    b.pop()
                if repeat_moves and len(repeat_moves) < len(pairs):
                    stats["slice"] += 1
                    teacher_mv = idx2move.get(int(best[k]))
                    if teacher_mv in repeat_moves:
                        stats["teacher_repeat"] += 1
                    for mi in range(len(models)):
                        pmv = idx2move.get(int(picks[mi][k]))
                        if pmv in repeat_moves:
                            model_rep[mi] += 1
            seen[key] = t
        i = j
    print(f"rep-slice (wp>0.60, both options exist): n={stats['slice']} "
          f"teacher repeats {stats['teacher_repeat']} "
          f"models repeat {model_rep}")


@torch.no_grad()
def puzzles(model, path, batch=512):
    rows = list(csv.DictReader(open(path)))
    dev = next(model.parameters()).device
    K = model.cfg.history_moves
    mode = getattr(model, "_hist_mode", "real")
    solved = np.zeros(len(rows), dtype=bool)
    boards = [chess.Board(r["FEN"]) for r in rows]
    sol = [r["Moves"].split() for r in rows]
    played = [[] for _ in rows]
    alive = list(range(len(rows)))
    for i in alive:
        mv = chess.Move.from_uci(sol[i][0])
        boards[i].push(mv); played[i].append(mv)
    turn = 1  # sol index of the model's move
    while alive:
        nxt = []
        for s in range(0, len(alive), batch):
            grp = alive[s:s + batch]
            B = len(grp)
            pieces = np.zeros((B, 64), dtype=np.int64)
            aux = np.zeros((B, 2), dtype=np.int64)
            hist = np.zeros((B, max(K, 0), 3), dtype=np.int64)
            pairs_list = []
            for j, i in enumerate(grp):
                p, a, h = encode_state(boards[i], played[i], K, mode)
                pieces[j] = p; aux[j] = a
                if K:
                    hist[j] = h
                pairs_list.append(legal_move_indices(boards[i], boards[i].turn == chess.BLACK))
            pol = model(torch.from_numpy(pieces).to(dev), torch.from_numpy(aux).to(dev),
                        masks=_masks_for(model, boards, grp, dev),
                        history=torch.from_numpy(hist).to(dev) if K else None)["pol"][:, :4096]
            for j, i in enumerate(grp):
                pairs = pairs_list[j]
                idxs = [idx for idx, _ in pairs]
                mv = pairs[int(torch.argmax(pol[j, idxs]).item())][1]
                boards[i].push(mv); played[i].append(mv)
                if boards[i].is_checkmate():
                    solved[i] = True
                    continue
                want = sol[i][turn] if turn < len(sol[i]) else None
                if want is None or mv.uci() != want:
                    continue  # failed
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
def _model_moves(model, boards, played, idxs, temp, rng):
    """Batch-pick moves for boards[idxs] from model. Returns list[Move]."""
    dev = next(model.parameters()).device
    K = model.cfg.history_moves
    mode = getattr(model, "_hist_mode", "real")
    B = len(idxs)
    pieces = np.zeros((B, 64), dtype=np.int64)
    aux = np.zeros((B, 2), dtype=np.int64)
    hist = np.zeros((B, max(K, 0), 3), dtype=np.int64)
    pairs_list = []
    for j, i in enumerate(idxs):
        p, a, h = encode_state(boards[i], played[i], K, mode)
        pieces[j] = p; aux[j] = a
        if K:
            hist[j] = h
        pairs_list.append(legal_move_indices(boards[i], boards[i].turn == chess.BLACK))
    pol = model(torch.from_numpy(pieces).to(dev), torch.from_numpy(aux).to(dev),
                masks=_masks_for(model, boards, idxs, dev),
                history=torch.from_numpy(hist).to(dev) if K else None)["pol"][:, :4096].float()
    out = []
    for j in range(B):
        pairs = pairs_list[j]
        logits = pol[j, [idx for idx, _ in pairs]]
        if temp and temp > 0:
            p = torch.softmax(logits / temp, dim=0).cpu().numpy()
            k = int(rng.choice(len(pairs), p=p))
        else:
            k = int(torch.argmax(logits).item())
        out.append(pairs[k][1])
    return out


def games(ma, mb, n_games=500, seed=42, open_plies=8, temp=0.5):
    """Paired-opening searchless match. Returns (w, d, l, pair_scores)."""
    rng = np.random.default_rng(seed)
    n_pairs = n_games // 2
    # openings: model A temp-samples open_plies for every pair (batched by ply)
    pair_boards = [chess.Board() for _ in range(n_pairs)]
    pair_played = [[] for _ in range(n_pairs)]
    for _ in range(open_plies):
        mv_list = _model_moves(ma, pair_boards, pair_played,
                               list(range(n_pairs)), temp, rng)
        for p, mv in enumerate(mv_list):
            pair_boards[p].push(mv); pair_played[p].append(mv)
    boards, played, a_white = [], [], []
    for p in range(n_pairs):
        for aw in (True, False):
            b = chess.Board()
            for mv in pair_played[p]:
                b.push(mv)
            boards.append(b); played.append(list(pair_played[p])); a_white.append(aw)
    if n_games % 2 == 1:
        boards.append(chess.Board()); played.append([]); a_white.append(True)
    n = len(boards)

    def finished(b):
        return b.is_game_over(claim_draw=True) or b.ply() >= 400

    while True:
        live = [i for i in range(n) if not finished(boards[i])]
        if not live:
            break
        for is_a in (True, False):
            grp = [i for i in live
                   if ((boards[i].turn == chess.WHITE) == a_white[i]) == is_a
                   and not finished(boards[i])]
            if not grp:
                continue
            model = ma if is_a else mb
            for i, mv in zip(grp, _model_moves(model, boards, played, grp, 0.0, rng)):
                boards[i].push(mv); played[i].append(mv)
    w = d = l = 0
    scores = np.zeros(n)
    for i, b in enumerate(boards):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1; scores[i] = 0.5
        elif (out.winner == chess.WHITE) == a_white[i]:
            w += 1; scores[i] = 1.0
        else:
            l += 1
    pair_scores = scores[:2 * n_pairs].reshape(n_pairs, 2)
    return w, d, l, pair_scores, scores


def elo_from_score(s):
    s = min(max(s, 1e-9), 1 - 1e-9)
    return 400 * np.log10(s / (1 - s))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("heldout")
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--data", required=True)
    p.add_argument("--cap", type=int, default=200000)
    p.add_argument("--rep-slice", action="store_true")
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
        correct, picks = heldout(models, args.data, args.cap)
        for c, corr in zip(args.ckpts, correct):
            print(f"{c}: heldout legal acc = {corr.mean():.4f} (n={len(corr)})")
        if len(models) == 2:
            a, b = correct
            both = int((a & b).sum()); ao = int((a & ~b).sum()); bo = int((~a & b).sum())
            neither = int((~a & ~b).sum())
            import math
            z = (ao - bo) / math.sqrt(ao + bo) if ao + bo else 0.0
            print(f"paired: both={both} A-only={ao} B-only={bo} neither={neither} "
                  f"delta={(ao-bo)/len(a)*100:+.3f}pp McNemar z={z:+.2f} (rows correlated within games; see bootstrap)")
            zdata = np.load(os.path.join(args.data, "heldout.npz"))
            if "gid" in zdata.files:
                lo, med, hi = game_bootstrap_ci(a, b, zdata["gid"][:len(a)])
                print(f"game-bootstrap delta CI95: [{lo*100:+.3f}pp, {hi*100:+.3f}pp] (median {med*100:+.3f}pp)")
        if args.rep_slice:
            rep_slice(models, args.data, correct, picks, args.cap)
    elif args.cmd == "puzzles":
        m, _ = load_model(args.ckpt, dev)
        t0 = time.time()
        solved = puzzles(m, args.csv)
        print(f"{args.ckpt}: puzzles solved {int(solved.sum())}/{len(solved)} "
              f"({solved.mean()*100:.2f}%) in {time.time()-t0:.0f}s")
    elif args.cmd == "games":
        ma, _ = load_model(args.ckpt_a, dev)
        mb, _ = load_model(args.ckpt_b, dev)
        t0 = time.time()
        w, d, l, pair_scores, scores = games(ma, mb, args.games, args.seed)
        n = w + d + l
        score = (w + 0.5 * d) / n
        # Laplace-smoothed Elo (finite even for 0/N or N/N)
        p_smooth = (w + 0.5 * d + 0.5) / (n + 1)
        elo = elo_from_score(p_smooth)
        # pair bootstrap CI
        rng = np.random.default_rng(0)
        pair_sums = pair_scores.sum(axis=1)
        boots = []
        for _ in range(2000):
            sel = pair_sums[rng.integers(0, len(pair_sums), len(pair_sums))]
            boots.append(elo_from_score((sel.sum() + 0.5) / (2 * len(sel) + 1)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"A vs B searchless (Python, paired openings): +{w} ={d} -{l} score={score:.3f} "
              f"Elo(A-B)={elo:+.0f} pair-bootstrap CI95 [{lo:+.0f}, {hi:+.0f}] in {time.time()-t0:.0f}s")
        print(f"  A={args.ckpt_a}\n  B={args.ckpt_b}")


if __name__ == "__main__":
    main()
