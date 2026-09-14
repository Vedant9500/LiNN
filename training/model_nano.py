#!/usr/bin/env python3
"""LiNN Nano: 0.5M policy+value net (PyTorch trainer; ships to Rust native).

Torso: stem 104->64 3x3 + 6x SE-ResNet(64) + ReLU (pre-act, no BN — BN hurts
tiny-batch MCTS-fused inference and complicates the Rust port; LayerNorm-free
by design, init-scaled instead).

Heads (fully convolutional, no FC bulk — the laptop trick):
- policy: 1x1 64->1 from-map (64 logits) + 1x1 64->1 to-map (64) +
  GAP->5 promo logits. logit(move) = F[from] + T[to] + P[promo].
  Factorized source-dest (Chessformer/Maia-3 style): ~400 head params vs
  ~260k for a flat 4096 head. Promo index 0 = non-promo, 1=N, 2=B, 3=R, 4=Q.
- value: GAP 64 -> FC 64->32 -> WDL(3) + cp-distill(1).

Loss (train_nano.py): CE over legal list (policy) + CE WDL (result) +
0.15 * MSE cp-distill (tanh(cp_stm/800)).
No material head in Nano (Micro adds it).

Export: state_dict -> Rust f32 loader (see export docstring in train_nano.py).
"""
import torch
import torch.nn as nn

PLANES = 104  # 12 piece x1 (current only; history zero-filled in v1) + aux
# Plane layout (side-to-move oriented, white stm = as-is, black = flipped):
#   0-11 : pieces P N B R Q K p n b r q k (current position only)
#   12-95: history slots 1..7 (12 planes each, ZERO in v1 supervised rows)
#   96   : stm (all ones)
#   97-100: castling K Q k q (stm-relative)
#   101  : fifty-move count / 100
#   102  : repetition-1 (ones if position occurred before)
#   103  : repetition-2 (ones if occurred twice before)
# (moves-left head deferred to Micro: rows lack game-length labels;
#  PGN game lengths will supply it. Nano value = WDL + cp-distill.)


class SEBlock(nn.Module):
    def __init__(self, ch=64, se=8):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.se1 = nn.Conv2d(ch, se, 1)
        self.se2 = nn.Conv2d(se, ch, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        r = x
        x = self.relu(self.c1(x))
        x = self.c2(x)
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.se2(self.relu(self.se1(w))))
        return self.relu(r + x * w)


class Nano(nn.Module):
    def __init__(self, blocks=6, ch=64):
        super().__init__()
        self.stem = nn.Conv2d(PLANES, ch, 3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.torso = nn.Sequential(*[SEBlock(ch) for _ in range(blocks)])
        self.p_from = nn.Conv2d(ch, 1, 1)
        self.p_to = nn.Conv2d(ch, 1, 1)
        self.p_promo = nn.Linear(ch, 5)
        self.v_fc1 = nn.Linear(ch, 32)
        self.v_wdl = nn.Linear(32, 3)
        self.v_cp = nn.Linear(32, 1)  # tanh(cp_stm/800): distill target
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
        g = h.mean(dim=(2, 3))                 # [B,64]
        p = self.p_promo(g)                    # [B,5]
        v = self.relu(self.v_fc1(g))
        return f, t, p, self.v_wdl(v), self.v_cp(v).squeeze(1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    m = Nano()
    n = count_params(m)
    print(f"Nano params: {n} ({n/1e6:.3f}M)")
    x = torch.randn(4, PLANES, 8, 8)
    f, t, p, wdl, ml = m(x)
    print("shapes:", tuple(f.shape), tuple(t.shape), tuple(p.shape),
          tuple(wdl.shape), tuple(ml.shape))
