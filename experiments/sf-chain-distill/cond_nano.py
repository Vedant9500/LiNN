#!/usr/bin/env python3
"""To-conditioned Nano: fixes factorized-head blunders (isolated probe).

Problem (FIXES_NEXT.md #1): plain Nano logit = F[from]+T[to]+P[promo].
From/to scores are shared across moves using those squares, so the net
cannot represent "Qxb4 loses, Qe2 wins" no matter how much data.

Fix: keep F/T/P maps (cheap global prior, Rust-portable gather) and add a
move-specific correction C(from,to) = MLP(h[from] ++ h[to]).
Full logit = F[from] + T[to] + 0.2*P[promo] + C.

- h is the torso output [B,ch,8,8] before heads (spatial features).
- MLP: 2*ch -> 32 -> 1 (~4k params at ch=64, +0.8%). Zero-init last layer
  so a fresh net behaves exactly like factorized Nano.
- Rust port: gather h[from],h[to] (2x64 floats) + 64x32 + 32x1 matmuls per
  legal move (~30 moves). Trivial vs conv cost, no LayerNorm/softmax needed
  except a final softmax over the legal list (already in policy).
- FiLM depth conditioning inherited from DepthNano (same 0.6%).

Usage:
  from cond_nano import CondDepthNano
  m = CondDepthNano(n_depths=4)
  f,t,p,wdl,v,corr = m.forward_candidates(x, d, PIF, PIT)  # corr [B,K]
  # full candidate logits = f.gather + t.gather + 0.2*p.gather + corr
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from depth_nano import DepthNano


class CondDepthNano(DepthNano):
    def __init__(self, blocks=6, ch=64, n_depths=4, cond_hidden=32):
        super().__init__(blocks=blocks, ch=ch, n_depths=n_depths)
        self.cond_hidden = cond_hidden
        self.cond_fc1 = nn.Linear(2 * ch, cond_hidden)
        self.cond_relu = nn.ReLU(inplace=True)
        self.cond_fc2 = nn.Linear(cond_hidden, 1)
        # zero-init last layer -> fresh net == factorized Nano
        nn.init.zeros_(self.cond_fc2.weight)
        nn.init.zeros_(self.cond_fc2.bias)
        nn.init.normal_(self.cond_fc1.weight, std=0.02)
        nn.init.zeros_(self.cond_fc1.bias)

    def torso_forward(self, x, d=None):
        """Torso + FiLM (or plain) -> h [B,ch,8,8]."""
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
        f = self.p_from(h).flatten(1)  # [B,64]
        t = self.p_to(h).flatten(1)
        g = h.mean(dim=(2, 3))
        p = self.p_promo(g)
        v = self.relu(self.v_fc1(g))
        return f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1)

    def forward(self, x, d):
        h = self.torso_forward(x, d)
        f, t, p, wdl, v = self.heads_forward(h)
        return f, t, p, wdl, v

    def forward_plain(self, x):
        h = self.torso_forward(x, None)
        f, t, p, wdl, v = self.heads_forward(h)
        return f, t, p, wdl, v

    def corr_for(self, h, PIF, PIT):
        """Move-specific correction [B,K] from torso features.

        h: [B,ch,8,8], PIF/PIT: [B,K] long (255 = pad).
        """
        B, K = PIF.shape
        ch = self.ch
        hf = h.view(B, ch, 64)
        idx_f = PIF.clamp(0, 63).unsqueeze(1).expand(-1, ch, -1)  # [B,ch,K]
        idx_t = PIT.clamp(0, 63).unsqueeze(1).expand(-1, ch, -1)
        feat_f = hf.gather(2, idx_f).transpose(1, 2)  # [B,K,ch]
        feat_t = hf.gather(2, idx_t).transpose(1, 2)
        feat = torch.cat([feat_f, feat_t], dim=-1)  # [B,K,2ch]
        c = self.cond_fc2(self.cond_relu(self.cond_fc1(feat))).squeeze(-1)  # [B,K]
        valid = (PIF != 255).to(c.dtype)
        return c * valid

    def forward_candidates(self, x, d, PIF, PIT, plain=False):
        """Full return + per-candidate correction (for candidate-softmax loss)."""
        h = self.torso_forward(x, None if plain else d)
        f, t, p, wdl, v = self.heads_forward(h)
        return f, t, p, wdl, v, self.corr_for(h, PIF, PIT), None


if __name__ == "__main__":
    m = CondDepthNano(n_depths=4)
    n = sum(p.numel() for p in m.parameters())
    print(f"CondDepthNano params: {n} ({n/1e6:.3f}M)")
    x = torch.randn(2, 104, 8, 8)
    d = torch.tensor([0, 3])
    PIF = torch.tensor([[12, 20, 255, 255], [8, 9, 10, 11]])
    PIT = torch.tensor([[28, 36, 255, 255], [16, 17, 18, 19]])
    f, t, p, wdl, v, c = m.forward_candidates(x, d, PIF, PIT)
    print("shapes:", tuple(f.shape), tuple(t.shape), tuple(p.shape),
          tuple(wdl.shape), tuple(v.shape), tuple(c.shape))
    # identity check: fresh net correction must be ~0
    print(f"fresh-net max|corr|={c.abs().max():.2e} (~0 = correct init)")
    # depth-invariance of correction at init is NOT expected (cond MLP sees
    # FiLM-modulated h), but factorized maps must match plain Nano init rule.
