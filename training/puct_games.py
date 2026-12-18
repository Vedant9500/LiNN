#!/usr/bin/env python3
"""Batched Python PUCT matches at a fixed per-move simulation budget.

Rust Mode C cannot load history-token (v6 pilot) checkpoints, so this is
the fair-budget comparator: both nets get identical PUCT with `nodes`
simulations per move, leaf evaluations batched across all live games in
lockstep. Priors = legal-gathered policy softmax; values = sigmoid(val)
(STM win-prob); backup in win-prob space (negamax 1-v). Paired openings
(temp-sampled by the --opener model) with colours reversed, draw claims
on, exactly as eval_seq.games.
"""
import argparse
import math
import os
import sys
import time

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_seq import _masks_for, _model_moves, encode_state, load_model  # noqa: E402
from pawn_board import legal_move_indices  # noqa: E402


class Tree:
    """One game's search tree for one move. Boards materialised lazily."""

    def __init__(self, board):
        self.boards = [board.copy()]
        self.parent = [-1]
        self.move = [None]
        self.prior = [0.0]
        self.children = [{}]
        self.N = [0]
        self.W = [0.0]  # value sum from perspective of player who moved INTO node
        self.expanded = [False]

    def materialize(self, node):
        if self.boards[node] is None:
            b = self.materialize(self.parent[node]).copy()
            b.push(self.move[node])
            self.boards[node] = b
        return self.boards[node]

    def path_moves(self, node):
        ms = []
        while self.parent[node] >= 0:
            ms.append(self.move[node])
            node = self.parent[node]
        return ms[::-1]

    def add(self, board_placeholder, parent, move, prior):
        self.boards.append(None)
        self.parent.append(parent)
        self.move.append(move)
        self.prior.append(prior)
        self.children.append({})
        self.N.append(0)
        self.W.append(0.0)
        self.expanded.append(False)
        return len(self.N) - 1


def terminal_value(board):
    """Value for the player who moved INTO this node, or None if non-terminal."""
    if not board.is_game_over(claim_draw=True):
        return None
    out = board.outcome(claim_draw=True)
    if out is None or out.winner is None:
        return 0.5
    mover_is_white = board.turn == chess.BLACK  # stm is the side that just got mated
    return 1.0 if out.winner == mover_is_white else 0.0


def backup(tree, leaf, value_for_parent):
    v = value_for_parent
    node = leaf
    while node >= 0:
        tree.W[node] += v
        tree.N[node] += 1
        v = 1.0 - v
        node = tree.parent[node]


def select_leaf(tree, c_puct):
    node = 0
    while tree.expanded[node] and tree.children[node]:
        fpu = 1.0 - tree.W[node] / tree.N[node] if tree.N[node] else 0.5
        total_sqrt = math.sqrt(max(1, tree.N[node]))
        best, best_s = None, -1e18
        for child in tree.children[node].values():
            q = tree.W[child] / tree.N[child] if tree.N[child] else fpu
            s = q + c_puct * tree.prior[child] * total_sqrt / (1 + tree.N[child])
            if s > best_s:
                best, best_s = child, s
        node = best
    return node


@torch.no_grad()
def expand_leaves(model, items):
    """items: [(tree, leaf, root_played)]. Expands + backs up each leaf."""
    dev = next(model.parameters()).device
    ready = []
    for tree, leaf, root_played in items:
        board = tree.materialize(leaf)
        tv = terminal_value(board)
        if tv is not None:
            tree.expanded[leaf] = True
            backup(tree, leaf, tv)
        else:
            ready.append((tree, leaf, root_played, board))
    if not ready:
        return
    K = model.cfg.history_moves
    mode = getattr(model, "_hist_mode", "real")
    B = len(ready)
    pieces = np.zeros((B, 64), dtype=np.int64)
    aux = np.zeros((B, 2), dtype=np.int64)
    hist = np.zeros((B, max(K, 0), 3), dtype=np.int64)
    pairs_list = []
    boards = []
    for j, (tree, leaf, root_played, board) in enumerate(ready):
        boards.append(board)
        played = root_played + tree.path_moves(leaf)
        p, a, h = encode_state(board, played, K, mode)
        pieces[j] = p
        aux[j] = a
        if K:
            hist[j] = h
        pairs_list.append(legal_move_indices(board, board.turn == chess.BLACK))
    out = model(torch.from_numpy(pieces).to(dev), torch.from_numpy(aux).to(dev),
                masks=_masks_for(model, boards, list(range(B)), dev),
                history=torch.from_numpy(hist).to(dev) if K else None)
    pol = out["pol"][:, :4096].float().cpu().numpy()
    val = torch.sigmoid(out["val"].float()).cpu().numpy()
    for j, (tree, leaf, _, _) in enumerate(ready):
        pairs = pairs_list[j]
        idxs = np.array([i for i, _ in pairs])
        logits = pol[j, idxs]
        logits = logits - logits.max()
        pr = np.exp(logits)
        pr /= pr.sum()
        for (_, mv), p in zip(pairs, pr):
            child = tree.add(None, leaf, mv, float(p))
            tree.children[leaf][mv] = child
        tree.expanded[leaf] = True
        backup(tree, leaf, 1.0 - float(val[j]))


def root_choice(tree):
    best, best_key = None, None
    for child in tree.children[0].values():
        q = tree.W[child] / tree.N[child] if tree.N[child] else 0.0
        key = (tree.N[child], q, tree.prior[child])
        if best_key is None or key > best_key:
            best, best_key = child, key
    return tree.move[best]


def play_match(ma, mb, opener_is_a, n_games, nodes, seed, c_puct):
    rng = np.random.default_rng(seed)
    n_pairs = n_games // 2
    opener = ma if opener_is_a else mb
    pair_boards = [chess.Board() for _ in range(n_pairs)]
    pair_played = [[] for _ in range(n_pairs)]
    for _ in range(8):
        mv_list = _model_moves(opener, pair_boards, pair_played,
                               list(range(n_pairs)), 0.5, rng)
        for p, mv in enumerate(mv_list):
            pair_boards[p].push(mv)
            pair_played[p].append(mv)
    games = []
    for p in range(n_pairs):
        for aw in (True, False):
            b = pair_boards[p].copy()
            games.append({"board": b, "played": list(pair_played[p]), "a_white": aw})

    def finished(b):
        return b.is_game_over(claim_draw=True) or b.ply() >= 400

    ply = 0
    t0 = time.time()
    while True:
        live = [g for g in games if not finished(g["board"])]
        if not live:
            break
        trees = [Tree(g["board"]) for g in live]
        root_playeds = [list(g["played"]) for g in live]
        side_model = []
        for g in live:
            a_turn = (g["board"].turn == chess.WHITE) == g["a_white"]
            side_model.append(ma if a_turn else mb)
        for _ in range(nodes):
            leaves = [select_leaf(t, c_puct) for t in trees]
            for model in (ma, mb):
                items = [(trees[i], leaves[i], root_playeds[i])
                         for i in range(len(live)) if side_model[i] is model]
                if items:
                    expand_leaves(model, items)
        for g, t in zip(live, trees):
            mv = root_choice(t)
            g["board"].push(mv)
            g["played"].append(mv)
        ply += 1
        if ply % 20 == 0:
            print(f"ply {ply} live={len(live)}/{len(games)} {time.time()-t0:.0f}s",
                  flush=True)

    w = d = l = 0
    scores = np.zeros(len(games))
    for i, g in enumerate(games):
        out = g["board"].outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            scores[i] = 0.5
        elif (out.winner == chess.WHITE) == g["a_white"]:
            w += 1
            scores[i] = 1.0
        else:
            l += 1
    pair_scores = scores[:2 * n_pairs].reshape(n_pairs, 2)
    return w, d, l, pair_scores, time.time() - t0


def elo_from_score(s):
    s = min(max(s, 1e-9), 1 - 1e-9)
    return 400 * np.log10(s / (1 - s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_a")
    ap.add_argument("ckpt_b")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--nodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--opener", choices=["a", "b"], default="a",
                    help="which model temp-samples the paired openings")
    ap.add_argument("--c-puct", type=float, default=1.5)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ma = load_model(args.ckpt_a, dev)[0]
    mb = load_model(args.ckpt_b, dev)[0]
    w, d, l, pair_scores, el = play_match(ma, mb, args.opener == "a",
                                          args.games, args.nodes, args.seed,
                                          args.c_puct)
    n = w + d + l
    score = (w + 0.5 * d) / n
    p_smooth = (w + 0.5 * d + 0.5) / (n + 1)
    elo = elo_from_score(p_smooth)
    rng = np.random.default_rng(0)
    pair_sums = pair_scores.sum(axis=1)
    boots = []
    for _ in range(2000):
        sel = pair_sums[rng.integers(0, len(pair_sums), len(pair_sums))]
        boots.append(elo_from_score((sel.sum() + 0.5) / (2 * len(sel) + 1)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"PUCT nodes={args.nodes} opener={args.opener} A vs B: +{w} ={d} -{l} "
          f"score={score:.3f} Elo(A-B)={elo:+.0f} pair-bootstrap CI95 [{lo:+.0f}, {hi:+.0f}] "
          f"in {el:.0f}s")
    print(f"  A={args.ckpt_a}\n  B={args.ckpt_b}")


if __name__ == "__main__":
    main()
