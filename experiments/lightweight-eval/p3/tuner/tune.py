#!/usr/bin/env python3
"""P3a Texel tuner (report 02 §5-6, pilot scale).

Texel logistic fit: sigma = 1/(1+10^(-K*q/400)), K fit once on init eval
(golden-section on train) then frozen. Target R = 1/(1+10^(-sf/400)) from
SF depth-10 cp (clipped +-1000). Loss = mean(R-sigma)^2 + 3e-4 * mean(d^2),
d = (theta-theta0)/scale (normalized deltas; scale=|DEFAULT|, min 1).
Full-batch Adam (seed-pinned, deterministic), then round-to-int + clamp to
PARAM_BOUNDS + coordinate hill-climb polish on TRAIN (val stays clean).

Inputs: feats TSV (game_id, fen, phase, q0, f0..f29 space-separated) +
        annotated TSV (fen, sf_cp, phase).
Outputs: tuned_params.txt (NPAR ints), metrics printed (train/val sigma-MSE
         + clip-MAE, linear model). Exact numbers via score_with binary.
Usage: tune.py <feats> <annotated> <outdir> [--epochs N --lr X]
"""
import math
import os
import sys

import numpy as np

DEFAULT = np.array(
    [100, 100, 325, 325, 325, 325, 500, 500, 975, 975, 12, 50,
     0, 0, 0, 0, 6, 5, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, -20, -15,
     0, 0, 0, 0, 6, 5, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    dtype=float)
BOUNDS = np.array(
    [(80, 130), (80, 130), (280, 360), (280, 360), (280, 360),
     (280, 360), (450, 550), (450, 550), (900, 1050), (900, 1050),
     (0, 30), (0, 100), (0, 60), (0, 60), (-30, 60),
     (-30, 60), (0, 12), (0, 12), (0, 12), (0, 12), (0, 30),
     (0, 6), (-5, 5), (-5, 5), (-5, 5),
     (-5, 5), (-5, 5), (-5, 5), (-50, 0),
     (-40, 0), (0, 30), (0, 100), (0, 60),
     (0, 60), (0, 12), (0, 12), (0, 12),
     (0, 12), (-50, 0), (-40, 0), (0, 8),
     (0, 8), (0, 16), (0, 16), (0, 20),
     (0, 20), (0, 16), (0, 16)], dtype=float)
NPAR = len(DEFAULT)
assert NPAR == 48 == len(BOUNDS)
L10 = math.log(10)


def sig(Kq):
    return 1.0 / (1.0 + np.exp(-Kq * (L10 / 400.0)))


def load(feats_path, ann_path):
    sf = {}
    with open(ann_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fen, cp, phase = line.split("\t")
            sf[fen] = (float(cp), int(phase))
    gids, fens, q0s, Fs, phases = [], [], [], [], []
    with open(feats_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            g, fen, phase, q0, fs = line.split("\t")
            if fen not in sf:
                continue
            gids.append(int(g))
            fens.append(fen)
            q0s.append(float(q0))
            phases.append(int(phase))
            Fs.append([float(x) for x in fs.split(" ")])
    return (np.array(gids), fens, np.array(q0s),
            np.array(Fs), sf, np.array(phases))


def main():
    seed = 12345
    rng = np.random.default_rng(seed)  # pinned; only used if shuffling added
    feats_path, ann_path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    epochs, lr = 500, 0.01
    for i, a in enumerate(sys.argv[4:]):
        if a == "--epochs":
            epochs = int(sys.argv[5 + i])
        if a == "--lr":
            lr = float(sys.argv[5 + i])
    os.makedirs(outdir, exist_ok=True)

    gids, fens, q0, F, sf, phases = load(feats_path, ann_path)
    n = len(fens)
    R = np.array([1.0 / (1.0 + 10.0 ** (-sf[fen][0] / 400.0)) for fen in fens])
    sfc = np.array([sf[fen][0] for fen in fens])

    # By-game 85/15 split (sorted game ids, deterministic).
    games = sorted(set(gids.tolist()))
    cut = int(0.85 * len(games))
    tr_games = set(games[:cut])
    tr = np.array([g in tr_games for g in gids])
    va = ~tr
    print(f"n={n} games={len(games)} train={tr.sum()} val={va.sum()}", flush=True)

    # K fit once on init eval (train), golden section on [0.1, 5].
    def mse_k(K):
        return float(np.mean((R[tr] - sig(K * q0[tr])) ** 2))
    a, b = 0.1, 5.0
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(60):
        if mse_k(c) < mse_k(d):
            b = d
        else:
            a = c
        c, d = b - gr * (b - a), a + gr * (b - a)
    K = (a + b) / 2
    print(f"K={K:.4f} init_train_MSE={mse_k(K):.6f}", flush=True)

    scale = np.maximum(np.abs(DEFAULT), 1.0)
    theta = DEFAULT.copy()

    def loss_q(q, th):
        s = sig(K * q)
        d = (th - DEFAULT) / scale
        return float(np.mean((R[tr] - s[tr]) ** 2) + 3e-4 * np.mean(d ** 2))

    # Full-batch Adam in normalized-delta space.
    m = np.zeros(NPAR)
    v = np.zeros(NPAR)
    b1, b2, eps = 0.9, 0.999, 1e-8
    c1 = K * L10 / 400.0
    for ep in range(1, epochs + 1):
        q = q0 + F @ (theta - DEFAULT)
        s = sig(K * q)
        # dL/dq (train only)
        g_q = np.zeros(n)
        resid = (s[tr] - R[tr]) * s[tr] * (1 - s[tr]) * c1
        g_q[tr] = 2.0 * resid / tr.sum()
        g_th = F.T @ g_q
        d = (theta - DEFAULT) / scale
        g_th = g_th + 3e-4 * 2.0 * d / (float(NPAR) * scale)
        # Adam step on normalized deltas: theta = DEFAULT + scale*z
        g_z = g_th * scale
        m = b1 * m + (1 - b1) * g_z
        v = b2 * v + (1 - b2) * g_z ** 2
        mh = m / (1 - b1 ** ep)
        vh = v / (1 - b2 ** ep)
        z = (theta - DEFAULT) / scale - lr * mh / (np.sqrt(vh) + eps)
        theta = DEFAULT + scale * z
        if ep % 100 == 0:
            print(f"ep={ep} loss={loss_q(q0 + F @ (theta - DEFAULT), theta):.6f}",
                  flush=True)

    # Round, clamp, hill-climb polish on TRAIN.
    theta_i = np.clip(np.round(theta), BOUNDS[:, 0], BOUNDS[:, 1])

    def train_loss(th):
        q = q0[tr] + F[tr] @ (th - DEFAULT)
        s = sig(K * q)
        d = (th - DEFAULT) / scale
        return float(np.mean((R[tr] - s) ** 2) + 3e-4 * np.mean(d ** 2))

    best = train_loss(theta_i)
    for sweep in range(3):
        moved = False
        for j in range(NPAR):
            for step in (1, 2, -1, -2):
                cand = theta_i.copy()
                cand[j] = min(BOUNDS[j][1], max(BOUNDS[j][0], cand[j] + step))
                val = train_loss(cand)
                if val < best - 1e-12:
                    theta_i, best = cand, val
                    moved = True
        if not moved:
            break
    print(f"hill-climb sweeps done, train_loss={best:.6f}", flush=True)

    with open(os.path.join(outdir, "tuned_params.txt"), "w") as f:
        f.write(" ".join(str(int(x)) for x in theta_i) + "\n")
    with open(os.path.join(outdir, "K.txt"), "w") as f:
        f.write(f"{K}\n")

    def metrics(mask, name, th):
        q = q0[mask] + F[mask] @ (th - DEFAULT)
        s = sig(K * q)
        mse = float(np.mean((R[mask] - s) ** 2))
        mae = float(np.mean(np.abs(
            np.clip(q, -1000, 1000) - sfc[mask])))
        print(f"{name}: sigma-MSE={mse:.6f} clip-MAE={mae:.2f}cp", flush=True)
        return mse, mae

    print("--- linear-model metrics (init vs tuned) ---", flush=True)
    metrics(tr, "init_train", DEFAULT)
    metrics(va, "init_val  ", DEFAULT)
    metrics(tr, "tuned_train", theta_i)
    metrics(va, "tuned_val  ", theta_i)
    # Save split fens for exact scoring via score_with.
    for mask, nm in ((tr, "train"), (va, "val")):
        with open(os.path.join(outdir, f"{nm}_fens.txt"), "w") as f:
            for i in np.where(mask)[0]:
                f.write(fens[i] + "\n")
    with open(os.path.join(outdir, "val_sf.txt"), "w") as f:
        for i in np.where(va)[0]:
            f.write(f"{int(sfc[i])}\n")
    with open(os.path.join(outdir, "val_q0.txt"), "w") as f:
        for i in np.where(va)[0]:
            f.write(f"{int(q0[i])}\n")
    with open(os.path.join(outdir, "val_phase.txt"), "w") as f:
        for i in np.where(va)[0]:
            f.write(f"{int(phases[i])}\n")


main()
