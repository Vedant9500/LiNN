#!/usr/bin/env python3
"""Micro + FiLM depth conditioning + to-conditioned policy head (isolated probe).

Nano-cond saturated at ~49.3% val (data 1.45x gave same ceiling, faster) ->
capacity verdict -> 5x params here. Same recipe as cond_nano.py, scaled torso:
  stem 104->128 + 8x SE-ResNet(128) + FiLM per (depth, block) + cond MLP.
Param delta: FiLM 5x8x2x128 = 10240, cond 2*128->32->1 = 8225; ~+18k (+0.7%)
over Micro 2.5M. Zero-init film + cond_fc2 = factorized Micro at birth.

Micro.forward returns 6 outputs (extra m_mat material head); this subclass
keeps that (index 5) and adds forward_candidates for the candidate-softmax
loss. m_mat is currently untrained (free aux target for later).

Rust net.rs has no FiLM/cond support: judge by val/WAC + Python eval first,
port if it wins (same TODO as FiLM-strip).
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_micro import Micro


class CondMicroFiLM(Micro):
    def __init__(self, blocks=8, ch=128, se=16, n_depths=5, cond_hidden=32):
        super().__init__(blocks=blocks, ch=ch, se=se)
        self.blocks = nn.ModuleList(list(self.torso))
        del self.torso
        self.n_depths = n_depths
        self.n_blocks = blocks
        self.ch = ch
        self.film = nn.Embedding(n_depths, blocks * 2 * ch)
        nn.init.zeros_(self.film.weight)
        self.cond_fc1 = nn.Linear(2 * ch, cond_hidden)
        self.cond_relu = nn.ReLU(inplace=True)
        self.cond_fc2 = nn.Linear(cond_hidden, 1)
        for b in self.blocks:
            nn.init.zeros_(b.c2.weight)
        nn.init.zeros_(self.cond_fc2.weight)
        nn.init.zeros_(self.cond_fc2.bias)
        nn.init.normal_(self.cond_fc1.weight, std=0.02)
        nn.init.zeros_(self.cond_fc1.bias)
        # Fixup-lite (init-only, Rust-port unaffected): 8 wide blocks with no
        # norm grow activation std ~3.7x (from-map spread 18.6 vs Nano's 9.5 ->
        # candidate CE 31 vs 1.7 fresh). Zero each block's output conv so every
        # branch starts as identity relu(r); symmetry breaks via gradients
        # (c1 + SE path stay kaiming). Base Micro (league file) untouched.

    def torso_forward(self, x, d=None):
        h = self.relu(self.stem(x))
        if d is None:
            for b in range(self.n_blocks):
                h = self.blocks[b](h)
            return h
        fb = self.film(d).view(-1, self.n_blocks, 2, self.ch)
        for b in range(self.n_blocks):
            h = self.blocks[b](h)
            gamma = 1.0 + fb[:, b, 0].view(-1, self.ch, 1, 1)
            beta = fb[:, b, 1].view(-1, self.ch, 1, 1)
            h = h * gamma + beta
        return h

    def heads_forward(self, h):
        f = self.p_from(h).flatten(1)
        t = self.p_to(h).flatten(1)
        g = h.mean(dim=(2, 3))
        p = self.p_promo(g)
        v = self.relu(self.v_fc1(g))
        return f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1), self.m_mat(v).squeeze(1)

    def forward(self, x, d):
        return self.heads_forward(self.torso_forward(x, d))

    def forward_plain(self, x):
        return self.heads_forward(self.torso_forward(x, None))

    def corr_for(self, h, PIF, PIT):
        B, K = PIF.shape
        ch = self.ch
        hf = h.view(B, ch, 64)
        idx_f = PIF.clamp(0, 63).unsqueeze(1).expand(-1, ch, -1)
        idx_t = PIT.clamp(0, 63).unsqueeze(1).expand(-1, ch, -1)
        feat = torch.cat([hf.gather(2, idx_f).transpose(1, 2),
                          hf.gather(2, idx_t).transpose(1, 2)], dim=-1)
        c = self.cond_fc2(self.cond_relu(self.cond_fc1(feat))).squeeze(-1)
        return c * (PIF != 255).to(c.dtype)

    def forward_candidates(self, x, d, PIF, PIT, plain=False):
        h = self.torso_forward(x, None if plain else d)
        f, t, p, wdl, v, mat = self.heads_forward(h)
        return f, t, p, wdl, v, self.corr_for(h, PIF, PIT), mat


if __name__ == "__main__":
    m = CondMicroFiLM(n_depths=5)
    n = sum(p.numel() for p in m.parameters())
    print(f"CondMicroFiLM params: {n} ({n/1e6:.3f}M)")
    x = torch.randn(2, 104, 8, 8)
    d = torch.tensor([0, 4])
    PIF = torch.tensor([[12, 20, 255, 255], [8, 9, 10, 11]])
    PIT = torch.tensor([[28, 36, 255, 255], [16, 17, 18, 19]])
    f, t, p, wdl, v, c = m.forward_candidates(x, d, PIF, PIT)
    print("shapes:", tuple(f.shape), tuple(t.shape), tuple(p.shape),
          tuple(wdl.shape), tuple(v.shape), tuple(c.shape))
    print(f"fresh-net max|corr|={c.abs().max():.2e} (~0 = correct init)")
