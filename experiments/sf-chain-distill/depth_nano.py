#!/usr/bin/env python3
"""Depth-aware Nano: same 0.5M torso + FiLM depth conditioning (isolated probe).

Problem (user's question): same FEN has different SF answers at d4 vs d10
(measured: top1 agrees only 64%). A plain net trained on mixed depths gets
contradictory targets -> confusion. It is NOT already handled: Nano's 104
planes (model_nano.py) carry no depth signal, and league rows (dataset.py)
carry no depth either (all SF rescores are d12, single depth, so league
never needed it).

Fix: FiLM conditioning. Each (depth, block) learns a per-channel scale+shift
applied to the block output. Init zeros -> gamma=0/beta=0 -> identity, so a
fresh DepthNano behaves exactly like plain Nano; depth dependence is learned,
not imposed. Cost: 4 depths x 6 blocks x 2 x 64ch = 3072 params (+0.6%).

Usage: from depth_nano import DepthNano, depth_to_idx
  m = DepthNano()                      # .forward(x, d) with d: LongTensor idx
  m = DepthNano(); m.forward_plain(x)  # depth-blind (ablation: confusion demo)
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from model_nano import Nano

DEPTHS = (4, 6, 8, 10)
DEPTH_TO_IDX = {d: i for i, d in enumerate(DEPTHS)}

# Deep regime (d10,12,14): second FiLM table, same mechanism. Kept as a
# separate constant so the 10k d4-10 runs stay reproducible; train_depth.py
# takes --depths to pick the set, and DepthNano sizes itself from it.
DEEP_DEPTHS = (10, 12, 14)

# Lichess regime: depths 20-245, p10/med/p90 = 21/28/62. Buckets by decade
# (191k-row audit: 20s 58%, 30s 18%, 40s 8%, 50s 4%, 60+ 11%).
LICH_DEPTHS = (20, 30, 40, 50, 60)


def make_depth_map(depths):
    return {d: i for i, d in enumerate(depths)}


def depth_to_idx(d, depths=DEPTHS, dmap=None):
    """Map a depth to nearest supported idx (clamp out-of-range)."""
    dmap = dmap if dmap is not None else (DEPTH_TO_IDX if depths == DEPTHS else make_depth_map(depths))
    if d in dmap:
        return dmap[d]
    return min(range(len(depths)), key=lambda i: abs(depths[i] - d))


class DepthNano(Nano):
    def __init__(self, blocks=6, ch=64, n_depths=len(DEPTHS)):
        super().__init__(blocks=blocks, ch=ch)
        # Sequential -> ModuleList so we can modulate between blocks.
        self.blocks = nn.ModuleList(list(self.torso))
        del self.torso
        self.n_depths = n_depths
        self.n_blocks = blocks
        self.ch = ch
        # [depth, block, scale|shift, ch]: zeros = identity at init.
        self.film = nn.Embedding(n_depths, blocks * 2 * ch)
        nn.init.zeros_(self.film.weight)

    def forward(self, x, d):
        h = self.relu(self.stem(x))
        fb = self.film(d).view(-1, self.n_blocks, 2, self.ch)
        for b in range(self.n_blocks):
            h = self.blocks[b](h)
            gamma = 1.0 + fb[:, b, 0].view(-1, self.ch, 1, 1)
            beta = fb[:, b, 1].view(-1, self.ch, 1, 1)
            h = h * gamma + beta
        f = self.p_from(h).flatten(1)
        t = self.p_to(h).flatten(1)
        g = h.mean(dim=(2, 3))
        p = self.p_promo(g)
        v = self.relu(self.v_fc1(g))
        return f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1)

    def forward_plain(self, x):
        """Depth-blind forward (d=dedicated? no: zeros => same as film idx unused).

        Implemented by passing a zero-modulation directly: equivalent to
        plain Nano, used for the confusion ablation without a second net."""
        h = self.relu(self.stem(x))
        for b in range(self.n_blocks):
            h = self.blocks[b](h)
        f = self.p_from(h).flatten(1)
        t = self.p_to(h).flatten(1)
        g = h.mean(dim=(2, 3))
        p = self.p_promo(g)
        v = self.relu(self.v_fc1(g))
        return f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1)


if __name__ == "__main__":
    m = DepthNano()
    n = sum(p.numel() for p in m.parameters())
    print(f"DepthNano params: {n} ({n/1e6:.3f}M)")
    x = torch.randn(4, 104, 8, 8)
    d = torch.tensor([0, 1, 2, 3])
    f, t, p, wdl, v = m(x, d)
    print("shapes:", tuple(f.shape), tuple(t.shape), tuple(p.shape),
          tuple(wdl.shape), tuple(v.shape))
    # identity check: fresh net must ignore depth
    with torch.no_grad():
        f0 = m(x, torch.zeros(4, dtype=torch.long))[0]
        f3 = m(x, 3 * torch.ones(4, dtype=torch.long))[0]
        fp = m.forward_plain(x)[0]
    print(f"fresh-net depth-invariance: max|d0-d3|={ (f0-f3).abs().max():.2e} "
          f"max|d0-plain|={(f0-fp).abs().max():.2e} (both ~0 = correct init)")
