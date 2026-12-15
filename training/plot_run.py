#!/usr/bin/env python3
"""Plot training curves from a train_pawn run (log.jsonl + train log).

Usage: python3 plot_run.py RUN_DIR TRAIN_LOG OUT_DIR [--total-steps N]
Writes individual PNGs + dashboard.png into OUT_DIR.
"""
import argparse
import json
import re
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#4da3ff"
ACCENT2 = "#ff9f43"
GREEN = "#2ecc71"


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


_V3_PAT = re.compile(
    r"step[= ](\d+)/(\d+) pass=\d+ lr=[\d.]+ tot=([\d.]+) pol=([\d.]+) vsf=([\d.]+) "
    r"wdl=([\d.]+) q=([\d.]+) hng=([\d.]+) rep=([\d.]+) acc=([\d.]+)%"
    r"(?: junc=([\d.]+)C edge=([\d.]+)C pwr=([\d.]+)W)? \((\d+) pos/s\)")
_OLD_PAT = re.compile(r"step (\d+)/(\d+) pol ([\d.]+) val ([\d.]+) aux ([\d.]+) acc ([\d.]+) (\d+) pos/s")


def load_train_log(path):
    """Parse train_v3 step lines (current format) or legacy train_pawn lines.
    `path` may be comma-separated (e.g. main log + resume log)."""
    rows = []
    for single in (path or "").split(","):
        single = single.strip()
        if not single or not os.path.exists(single):
            continue
        with open(single) as f:
            for line in f:
                m = _V3_PAT.search(line)
                if m:
                    (step, total, tot, pol, vsf, wdl, q, hng, rep, acc,
                     junc, edge, pwr, pps) = m.groups()
                    rows.append({"step": int(step), "total": int(total),
                                 "tot": float(tot), "pol": float(pol),
                                 "val": float(vsf), "aux": float(hng),
                                 "vsf": float(vsf), "wdl": float(wdl),
                                 "q": float(q), "hng": float(hng),
                                 "rep": float(rep), "acc": float(acc),
                                 "junc": float(junc) if junc else None,
                                 "edge": float(edge) if edge else None,
                                 "pwr": float(pwr) if pwr else None,
                                 "pos_s": int(pps)})
                    continue
                m = _OLD_PAT.search(line)
                if m:
                    step, total, pol, val, aux, acc, pps = m.groups()
                    rows.append({"step": int(step), "total": int(total),
                                 "pol": float(pol), "val": float(val),
                                 "aux": float(aux), "acc": float(acc),
                                 "pos_s": int(pps)})
    rows.sort(key=lambda r: r["step"])
    return rows


def lr_factor(s, total, warmup=500, decay_frac=0.25):
    if s < warmup:
        return (s + 1) / warmup
    ds = int(total * (1 - decay_frac))
    if s < ds:
        return 1.0
    return max(0.0, 1.0 - (s - ds) / max(1, total - ds))


def save(fig, outdir, name):
    fig.tight_layout()
    p = os.path.join(outdir, name)
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print("wrote", p)


def curve_ax(ax, x, y, color, xlabel, ylabel, title, decay_step=None, fmt="{:.3f}"):
    ax.plot(x, y, color=color, lw=1.6)
    ax.scatter(x[-1:], y[-1:], color=color, s=28, zorder=5)
    ax.annotate(fmt.format(y[-1]), (x[-1], y[-1]), textcoords="offset points",
                xytext=(6, 6), fontsize=9, color=color)
    if decay_step:
        ax.axvline(decay_step, color=ACCENT2, ls="--", lw=1, alpha=0.8)
        ax.text(decay_step, ax.get_ylim()[1], " decay", color=ACCENT2, fontsize=9, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("train_log")
    ap.add_argument("out_dir")
    ap.add_argument("--total-steps", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ev = load_jsonl(os.path.join(args.run_dir, "metrics.jsonl"))
    if not ev:
        ev = load_jsonl(os.path.join(args.run_dir, "log.jsonl"))
    # Normalize train_v3 metrics.jsonl keys to the legacy panel schema.
    for r in ev:
        r.setdefault("seen", int(r.get("step", 0)) * 1024)
        if r.get("puzzles") is None:
            r["puzzles"] = r.get("puzzles_acc")
        r.setdefault("val_value", r.get("val_vsf"))
        r.setdefault("val_aux", r.get("val_hinge"))
    tr = load_train_log(args.train_log)
    if not ev:
        raise SystemExit(f"no metrics.jsonl/log.jsonl records in {args.run_dir}")
    total_steps = args.total_steps or tr[-1]["total"] if tr else ev[-1]["step"]
    decay_step = int(total_steps * 0.75)
    xs = np.array([r["seen"] / 1e6 for r in ev])

    panels = {}

    fig, ax = plt.subplots(figsize=(8, 4.2))
    curve_ax(ax, xs, [r["val_acc"] * 100 for r in ev], ACCENT,
             "positions seen (M)", "val_acc (%)", "Held-out best-move accuracy", decay_step / 1024 * 1000 / 1000 * 1024 / 1e6 if False else decay_step * 1024 / 1e6)
    panels["val_acc"] = fig

    fig, ax = plt.subplots(figsize=(8, 4.2))
    curve_ax(ax, xs, [r["val_pol"] for r in ev], ACCENT,
             "positions seen (M)", "val_pol (CE)", "Held-out policy CE", decay_step * 1024 / 1e6)
    panels["val_pol"] = fig

    fig, ax = plt.subplots(figsize=(8, 4.2))
    curve_ax(ax, xs, [r["val_value"] for r in ev], GREEN,
             "positions seen (M)", "val BCE", "Value-head BCE (held-out)", decay_step * 1024 / 1e6)
    panels["val_value"] = fig

    fig, ax = plt.subplots(figsize=(8, 4.2))
    curve_ax(ax, xs, [r["val_aux"] for r in ev], GREEN,
             "positions seen (M)", "val aux loss", "Aux bitboard loss (held-out)", decay_step * 1024 / 1e6)
    panels["val_aux"] = fig

    # puzzles subset series (final record may be full 10k)
    pz = [(r["seen"] / 1e6, r["puzzles"]) for r in ev if r.get("puzzles") is not None]
    if pz:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        px, py = zip(*pz)
        ax.plot(px[:-1], [v * 100 for v in py[:-1]], color=ACCENT2, lw=1.6, marker="o", ms=4, label="1k subset")
        ax.scatter(px[-1:], [py[-1] * 100], color=ACCENT2, s=70, marker="*", zorder=5, label="final full 10k" if len(pz) > 1 else "puzzles")
        ax.annotate(f"{py[-1]*100:.1f}%", (px[-1], py[-1] * 100), textcoords="offset points", xytext=(6, 6), fontsize=10, color=ACCENT2)
        ax.axvline(decay_step * 1024 / 1e6, color=ACCENT2, ls="--", lw=1, alpha=0.5)
        ax.set_xlabel("positions seen (M)")
        ax.set_ylabel("puzzles solved (%)")
        ax.set_title("DeepMind puzzles (exact-sequence)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
        panels["puzzles"] = fig

    if tr:
        tx = np.array([r["step"] * 1024 / 1e6 for r in tr])
        fig, ax = plt.subplots(figsize=(8, 4.2))
        curve_ax(ax, tx, [r["pol"] for r in tr], ACCENT,
                 "positions seen (M)", "train policy CE", "Training policy loss (log windows)", decay_step * 1024 / 1e6)
        panels["train_pol"] = fig
        fig, ax = plt.subplots(figsize=(8, 4.2))
        curve_ax(ax, tx, [r["acc"] * 100 for r in tr], GREEN,
                 "positions seen (M)", "train acc (%)", "Training best-move accuracy", decay_step * 1024 / 1e6)
        panels["train_acc"] = fig

    # LR schedule reconstruction
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ss = np.arange(0, total_steps + 1, max(1, total_steps // 2000))
    ax.plot(ss * 1024 / 1e6, [lr_factor(int(s), total_steps) for s in ss], color=ACCENT2, lw=1.6)
    ax.axvline(decay_step * 1024 / 1e6, color=ACCENT2, ls="--", lw=1, alpha=0.8)
    ax.set_xlabel("positions seen (M)")
    ax.set_ylabel("LR factor")
    ax.set_title("WSD LR schedule (reconstructed)")
    ax.grid(alpha=0.25)
    panels["lr"] = fig

    # final bands bar
    last = ev[-1]
    bands = last.get("puzzle_bands")
    if bands:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        labels = list(bands.keys())
        vals = [bands[k][0] * 100 for k in labels]
        ax.bar(labels, vals, color=ACCENT)
        for i, (k, v) in enumerate(bands.items()):
            ax.text(i, vals[i] + 1, f"{vals[i]:.0f}%\nn={v[1]}", ha="center", fontsize=8)
        ax.set_ylabel("solved (%)")
        ax.set_title(f"Final puzzle bands (full 10k = {last.get('puzzles', 0)*100:.1f}%)")
        ax.set_ylim(0, 112)
        ax.grid(axis="y", alpha=0.25)
        panels["bands"] = fig

    for name, fig in panels.items():
        save(fig, args.out_dir, f"{name}.png")

    # dashboard: rebuild simple combined view from data
    n_panels = 6
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    def put(i, x, y, color, title, ylabel):
        if i >= len(axes):
            return
        ax = axes[i]
        ax.plot(x, y, color=color, lw=1.4)
        ax.axvline(decay_step * 1024 / 1e6, color=ACCENT2, ls="--", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.25)
    put(0, xs, [r["val_acc"] * 100 for r in ev], ACCENT, "val_acc (%)", "%")
    put(1, xs, [r["val_pol"] for r in ev], ACCENT, "val_pol CE", "CE")
    put(2, xs, [r["val_value"] for r in ev], GREEN, "value BCE", "BCE")
    if pz:
        px, py = zip(*pz)
        ax = axes[3]
        ax.plot(px, [v * 100 for v in py], color=ACCENT2, lw=1.4, marker="o", ms=3)
        ax.axvline(decay_step * 1024 / 1e6, color=ACCENT2, ls="--", lw=0.9, alpha=0.7)
        ax.set_title("puzzles (%)", fontsize=11); ax.grid(alpha=0.25)
    if tr:
        put(4, tx, [r["pol"] for r in tr], ACCENT, "train pol CE", "CE")
        put(5, tx, [lr_factor(int(s), total_steps) for s in ss * 1024 / 1e6 * 0 + (tx[:1] * 0)], ACCENT2, "LR factor", "") if False else None
        ax = axes[5]
        ax.plot(ss * 1024 / 1e6, [lr_factor(int(s), total_steps) for s in ss], color=ACCENT2, lw=1.4)
        ax.set_title("LR factor (WSD)", fontsize=11); ax.grid(alpha=0.25)
    fig.suptitle(f"{os.path.basename(os.path.normpath(args.run_dir))} training curves — seen {xs[-1]:.1f}M / {total_steps*1024/1e6:.0f}M planned", fontsize=13)
    save(fig, args.out_dir, "dashboard.png")
    print("DONE plots ->", args.out_dir)


if __name__ == "__main__":
    main()
