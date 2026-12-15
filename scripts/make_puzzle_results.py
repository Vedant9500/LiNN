"""Regenerate assets/puzzle-results.svg (README chart).

Data is the README comparison table: DeepMind 10k puzzles, searchless
unless the label says Mode C. Edit `rows` when a net's gates change,
then run: python3 scripts/make_puzzle_results.py
Pass --png PATH for a raster preview.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, value, color), top to bottom.
rows = [
    ("Lily v4-full (3.16M class)\n+ Mode C 400 evals (1k subset)", 98.1, "#0f766e"),
    ("Lily v2 + Mode C\n400 evals", 97.4, "#1a7f4b"),
    ("Lily Flash + Mode C\n400 evals (1k subset)", 96.8, "#d97706"),
    ("DeepMind (9M)\nsearchless", 85.5, "#6b7c93"),
    ("TinyPawn Goliath (6.2M)\nsearchless (INT8)", 83.6, "#64748b"),
    ("Lily v4-full (3.16M class)\nsearchless", 81.69, "#2a9d8f"),
    ("Lily v2 (3.16M)\nsearchless", 80.4, "#2f6f4f"),
    ("Lily v3 (3.16M)\nsearchless", 77.7, "#47617f"),
    ("TinyPawn David (0.88M)\nsearchless", 77.5, "#94a3b8"),
    ("Pawn (0.94M)\nsearchless", 74.6, "#9ca3af"),
    ("Lily Flash v4 (0.74M)\nsearchless", 74.34, "#b97a2f"),
]

labels = [r[0] for r in rows][::-1]
vals = [r[1] for r in rows][::-1]
cols = [r[2] for r in rows][::-1]

fig, ax = plt.subplots(figsize=(9.6, 5.0))
fig.subplots_adjust(left=0.335, right=0.965, top=0.875, bottom=0.13)
ax.barh(labels, vals, color=cols, height=0.62)
ax.set_xlim(0, 109)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("DeepMind 10,000 puzzles solved (%)", fontsize=10)
ax.xaxis.grid(True, color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#d1d5db")
ax.tick_params(axis="y", labelsize=9, length=0, colors="#111827")
ax.tick_params(axis="x", labelsize=9, colors="#111827")
for y, v in zip(range(len(vals)), vals):
    ax.text(v + 1.2, y, f"{v:.1f}%", va="center", ha="left",
            fontsize=10, fontweight="bold", color="#111827")
ax.set_title("DeepMind puzzles: searchless vs Mode C", fontsize=13,
             fontweight="bold", color="#111827", pad=12)

out = Path(__file__).resolve().parent.parent / "assets" / "puzzle-results.svg"
fig.savefig(out)
print(f"wrote {out}")

ap = argparse.ArgumentParser()
ap.add_argument("--png", help="also save a raster preview to this path")
args = ap.parse_args()
if args.png:
    fig.savefig(args.png, dpi=150)
    print(f"wrote {args.png}")
