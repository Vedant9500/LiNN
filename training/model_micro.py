#!/usr/bin/env python3
"""LiNN Micro: 2.5M policy+value net (Phase 2a, G2/G3 tier).

Same recipe as Nano (`model_nano.py`), scaled torso: stem 104->128 3x3 +
8x SE-ResNet(128, se=16) + ReLU (pre-act, no BN — same Rust-port constraint).
Same factorized heads (from/to-64 + promo-5, WDL-3 + cp-distill-1) plus a
material head (Linear 32->1, predicts stm-rel diff/39 — target is FEN-derived
in dataset.py, no new labels needed); no moves-left head yet (needs game
lengths from the parse stage — Phase 2c).

SEBlock is imported from model_nano (single source of truth — the Rust port
in src/net.rs implements exactly this op sequence).

Export: same `export_nano.py` (generic state_dict -> LINN1).
"""
from model_nano import SEBlock
import torch
import torch.nn as nn

PLANES = 104


class Micro(nn.Module):
    def __init__(self, blocks=8, ch=128, se=16):
        super().__init__()
        self.stem = nn.Conv2d(PLANES, ch, 3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.torso = nn.Sequential(*[SEBlock(ch, se) for _ in range(blocks)])
        self.p_from = nn.Conv2d(ch, 1, 1)
        self.p_to = nn.Conv2d(ch, 1, 1)
        self.p_promo = nn.Linear(ch, 5)
        self.v_fc1 = nn.Linear(ch, 32)
        self.v_wdl = nn.Linear(32, 3)
        self.v_cp = nn.Linear(32, 1)
        self.m_mat = nn.Linear(32, 1)  # stm-rel material diff / 39
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.relu(self.stem(x))
        h = self.torso(h)
        f = self.p_from(h).flatten(1)          # [B,64]
        t = self.p_to(h).flatten(1)            # [B,64]
        g = h.mean(dim=(2, 3))                 # [B,ch]
        p = self.p_promo(g)                    # [B,5]
        v = self.relu(self.v_fc1(g))
        return (f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1),
                self.m_mat(v).squeeze(1))


if __name__ == "__main__":
    m = Micro()
    n = sum(p.numel() for p in m.parameters())
    print(f"Micro params: {n} ({n/1e6:.3f}M)")
    x = torch.randn(4, PLANES, 8, 8)
    f, t, p, wdl, cp, mat = m(x)
    print("shapes:", tuple(f.shape), tuple(t.shape), tuple(p.shape),
          tuple(wdl.shape), tuple(cp.shape), tuple(mat.shape))
