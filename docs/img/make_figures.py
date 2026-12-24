"""Draws the README figures as plain SVG (no dependencies).

Run: python3 docs/img/make_figures.py

Style follows the tinypawn lineage (warm card, one idea per figure,
generated not hand-edited) with Lily's own palette and subjects:
relative GAB, los4_att2 geometry, and the self-play fine-tune pipeline.
Shading in the geometry figures is schematic, not measured values.
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', Menlo, Consolas, monospace"
INK, MUTED, CARD, EDGE = "#182420", "#66736A", "#FBFAF5", "#DFE3D8"
TEAL, AMBER, CORAL, LAV, SKY = "#0E7C66", "#E9A319", "#E4572E", "#7A68B8", "#3E7CB1"
SAGE, LIGHT, PALE = "#7FA36B", "#EFE9D8", "#DDE8E2"
GLYPH = dict(K="♔", Q="♕", R="♖", B="♗", N="♘", P="♙",
             k="♚", q="♛", r="♜", b="♝", n="♞", p="♟")


def text(x, y, s, size=16, weight=400, color=INK, anchor="start", font=FONT, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}" {extra}>{s}</text>')


def rect(x, y, w, h, fill, r=0, stroke="none", sw=0, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def arrow(x1, y1, x2, y2, color=INK, w=2.5):
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - 10 * math.cos(a), y2 - 10 * math.sin(a)
    pts = (f"{hx:.1f},{hy - 5.5 * math.cos(a):.1f} {x2:.1f},{y2:.1f} "
           f"{hx:.1f},{hy + 5.5 * math.cos(a):.1f}")
    # arrowhead as a simple triangle, widened perpendicular to direction
    px, py = math.sin(a), -math.cos(a)
    pts = (f"{hx + 6 * px:.1f},{hy + 6 * py:.1f} {x2:.1f},{y2:.1f} "
           f"{hx - 6 * px:.1f},{hy - 6 * py:.1f}")
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" '
            f'stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>'
            f'<polygon points="{pts}" fill="{color}"/>')


def canvas(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><title>{title}</title>'
            f'{rect(1, 1, w - 2, h - 2, CARD, 18, EDGE, 2)}{body}</svg>\n')


def head(b, title, sub):
    b.append(text(34, 48, title, 25, 800))
    if sub:
        b.append(text(34, 75, sub, 15, 400, MUTED))


def fen_pos(fen):
    pos = {}
    for r, row in enumerate(fen.split()[0].split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                pos[(f, 7 - r)] = GLYPH[ch]
                f += 1
    return pos


def board(x, y, sq, pos, marks=None):
    """marks: {(file, rank_from_bottom): hex} overlay tint."""
    b = [rect(x - 3, y - 3, 8 * sq + 6, 8 * sq + 6, INK, 6)]
    for r in range(8):
        for f in range(8):
            b.append(rect(x + f * sq, y + (7 - r) * sq, sq, sq,
                          LIGHT if (r + f) % 2 else SAGE))
    if marks:
        # translucent full-square tint over the checker: the board stays a
        # board (alternation visible) while the ring shading reads as heat
        for (f, r), spec in marks.items():
            col, op = spec if isinstance(spec, tuple) else (spec, 0.8)
            b.append(rect(x + f * sq, y + (7 - r) * sq, sq, sq, col,
                          extra=f'opacity="{op}"'))
    for (f, r), g in pos.items():
        if g in "♔♕♖♗♘♙":
            # White pieces: DejaVu's white codepoints are hollow outlines
            # (nothing to fill), so draw the matching SOLID black-codepoint
            # silhouette in white fill with an ink outline instead.
            g = g.translate(str.maketrans("♔♕♖♗♘♙", "♚♛♜♝♞♟"))
            b.append(text(x + f * sq + sq / 2, y + (7 - r) * sq + sq * 0.82, g,
                          int(sq * 0.88), 400, "#FFFFFF", "middle", "'DejaVu Sans', serif",
                          extra=f'stroke="{INK}" stroke-width="{sq * 0.07:.1f}" '
                                f'paint-order="stroke" stroke-linejoin="round"'))
        else:
            b.append(text(x + f * sq + sq / 2, y + (7 - r) * sq + sq * 0.82, g,
                          int(sq * 0.88), 400, INK, "middle", "'DejaVu Sans', serif"))
    for i in range(8):
        b.append(text(x + i * sq + sq / 2, y + 8 * sq + 19, "abcdefgh"[i], 12, 500, MUTED, "middle"))
        b.append(text(x - 11, y + (7 - i) * sq + sq / 2 + 4, str(i + 1), 12, 500, MUTED, "middle"))
    return "".join(b)


def vecbar(x, y, w, n, color, seed=0):
    out = []
    cw = w / n
    for i in range(n):
        v = (math.sin(seed + i * 1.7) + math.cos(i * 0.6 + seed)) / 2 + 1
        out.append(rect(x + i * cw + 1, y, cw - 2, 22, color, 3,
                        extra=f'opacity="{0.25 + 0.37 * min(v, 2):.2f}"'))
    return "".join(out)


def heatgrid(x, y, n, cell, fn):
    out = []
    for r in range(n):
        for c in range(n):
            out.append(rect(x + c * cell, y + r * cell, cell - 1, cell - 1, fn(c, r), 2))
    return "".join(out)


ITALIAN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


# ---------------------------------------------------------------- architecture
def fig_architecture():
    W, H = 1000, 430
    b = []
    head(b, "One board in, a move (and a search) out",
         "Flash v5: dim 96 × 8 blocks, FFN 128 · v2/v3: dim 192 × 8. Same recipe, different size.")
    pos = fen_pos(ITALIAN)
    b.append(board(46, 100, 25, pos))
    b.append(text(146, 344, "the position", 15, 700, INK, "middle"))
    b.append(text(146, 363, "(side to move's view)", 13, 400, MUTED, "middle"))
    b.append(arrow(262, 200, 296, 200))
    # tokens
    tx, ty = 304, 104
    for r in range(8):
        for f in range(8):
            col = TEAL if (f, 7 - r) in pos else PALE
            b.append(rect(tx + f * 21, ty + r * 21, 17, 17, col, 4))
    for i in range(4):  # think tokens
        b.append(rect(tx + i * 21, ty + 172, 17, 17, LAV, 4))
    b.append(text(390, 344, "64 square tokens", 15, 700, INK, "middle"))
    b.append(text(390, 363, "empty squares included, + think tokens", 13, 400, MUTED, "middle"))
    b.append(arrow(488, 200, 522, 200))
    # transformer block
    bx, by, bw, bh = 530, 100, 232, 220
    b.append(rect(bx, by, bw, bh, "#FFFFFF", 14, INK, 2.5))
    b.append(text(bx + bw / 2, by - 12, "transformer block", 15, 800, INK, "middle"))
    rows = [("RMSNorm", "#EFEAE0", INK, 26), ("attention + rel-GAB bias", LAV, "#FFFFFF", 66),
            ("RMSNorm", "#EFEAE0", INK, 26), ("SwiGLU FFN · hidden 128", TEAL, "#FFFFFF", 34)]
    yy = by + 14
    for name, fill, col, hh in rows:
        b.append(rect(bx + 16, yy, bw - 32, hh, fill, 8))
        if name.startswith("attention"):
            b.append(text(bx + bw / 2, yy + 26, name, 15, 700, col, "middle"))
            b.append(rect(bx + 28, yy + 36, bw - 56, 20, AMBER, 6))
            b.append(text(bx + bw / 2, yy + 50, "+ relative-offset bias", 12, 800, INK, "middle"))
        else:
            b.append(text(bx + bw / 2, yy + hh / 2 + 5, name, 14, 700, col, "middle"))
        yy += hh + 8
    b.append(text(bx + bw / 2, by + bh + 24, "×8 for Flash v5 and v2/v3", 13, 500, MUTED, "middle"))
    # heads
    hx = 828
    b.append(arrow(bx + bw + 6, by + 60, hx - 6, 142))
    b.append(arrow(bx + bw + 6, by + 120, hx - 6, 232))
    b.append(arrow(bx + bw + 6, by + 170, hx - 6, 308))
    for hy, label, sub, col in [(100, "policy", "4,096 from→to scores", CORAL),
                                (190, "value / WDL", "win probability", SKY),
                                (278, "Dueling-Q (aq/ak)", "feeds Mode C", TEAL)]:
        b.append(rect(hx, hy, 146, 76, "#FFFFFF", 12, INK, 2))
        # small heat strip instead of full grid (keeps boxes legible)
        b.append(rect(hx + 14, hy + 12, 118, 16, col, 5, extra='opacity="0.85"'))
        b.append(rect(hx + 14, hy + 12, 74, 16, "#FFFFFF", 5, extra='opacity="0.35"'))
        b.append(text(hx + 73, hy + 46, label, 14, 700, INK, "middle"))
        b.append(text(hx + 73, hy + 64, sub, 11, 500, MUTED, "middle"))
    b.append(text(hx + 73, 388, "Mode C picks the root move", 13, 800, INK, "middle"))
    return canvas(W, H, "".join(b), "Lily architecture")


# ---------------------------------------------------------------- tokens
def fig_tokens():
    W, H = 1000, 470
    b = []
    head(b, "How one Lily token is built",
         "A sum of learned vectors, same recipe on every square — v5 adds pinned/escape masks.")
    pos = fen_pos(ITALIAN)
    b.append(board(46, 100, 22, pos, marks={(4, 3): (AMBER, 0.9)}))
    b.append(text(132, 322, "one square: e4", 15, 700, INK, "middle"))
    b.append(text(132, 341, "(any square works the same)", 13, 400, MUTED, "middle"))
    # five ingredient bars converging (pe2 masks are the v5 addition)
    labels = [("piece on this square", TEAL, 1.0), ("which square it is", SKY, 4.2),
              ("pinned? (pe2 mask)", CORAL, 2.9), ("escape square? (pe2)", AMBER, 3.7),
              ("castling + en-passant code", LAV, 2.4)]
    yy = 104
    for name, col, seed in labels:
        b.append(text(280, yy + 4, name, 15, 700, INK))
        b.append(vecbar(280, yy + 12, 300, 18, col, seed))
        yy += 50
    b.append(text(280, yy + 6, "pinned/escape: exact per-position masks (pe2), side-to-move mirrored", 13, 400, MUTED))
    b.append(text(280, yy + 26, "each bar is a learned vector of size d; castle/EP broadcast to all 64", 13, 400, MUTED))
    # plus signs and plain converging lines into one sum node
    # (arrowheads on all five would stack into a blob at the junction)
    for y0 in [127, 177, 227, 277, 327]:
        b.append(text(598, y0 + 6, "+", 22, 800, MUTED, "middle"))
        b.append(f'<line x1="612" y1="{y0 - 4}" x2="652" y2="227" stroke="{INK}" '
                 f'stroke-width="2.5" stroke-linecap="round"/>')
    b.append(f'<circle cx="656" cy="227" r="4.5" fill="{INK}"/>')
    b.append(vecbar(664, 216, 220, 13, LAV, 0.7))
    b.append(text(664, 204, "token (dim d)", 16, 800, LAV))
    b.append(rect(664, 248, 250, 46, "#FFFFFF", 10, INK, 2))
    b.append(text(789, 276, "× 64 squares  +  think tokens", 15, 700, INK, "middle"))
    b.append(rect(280, 396, 634, 44, INK, 10))
    b.append(text(597, 424, "token = piece + square + pinned + escape + castle + ep",
                  15, 600, "#FFFFFF", "middle", MONO))
    return canvas(W, H, "".join(b), "How one Lily token is built")


# ---------------------------------------------------------------- GAB
def fig_gab():
    W, H = 1000, 450
    b = []
    head(b, "Relative GAB: bias by offset, not by square",
         "Flash v5 ships rel-GAB: the same (Δrank, Δfile) offset shares one bias entry anywhere. Schematic.")
    # white knights on d4 and g1: identical relative offsets, one shared entry.
    pos = fen_pos("8/8/3p4/4p3/3Np3/8/6N1/8 w - - 0 1")
    marks = {}
    for f0, r0 in [(3, 3), (6, 0)]:
        for df, dr in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]:
            f, r = f0 + df, r0 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                marks[(f, r)] = (LAV, 0.55)
        marks[(f0, r0)] = (AMBER, 0.9)
    b.append(board(52, 104, 34, pos, marks=marks))
    b.append(text(188, 420, "knight offsets from d4 and g1 share one entry", 14, 700, INK, "middle"))
    b.append(arrow(336, 240, 376, 240))
    # flow boxes
    fy = 118
    for label, sub, col in [("pooled board", "one vector for the position", SKY),
                            ("mix per head", "16 template weights", TEAL),
                            ("225 offset templates", "Δrank, Δfile ∈ −7…+7", LAV)]:
        b.append(rect(384, fy, 196, 58, "#FFFFFF", 12, INK, 2))
        b.append(rect(394, fy + 10, 8, 38, col, 4))  # inset capsule, flush inside
        b.append(text(414, fy + 24, label, 15, 700, INK))
        b.append(text(414, fy + 44, sub, 12, 400, MUTED))
        fy += 76
        if fy < 340:
            b.append(arrow(482, fy - 18, 482, fy - 2))
    b.append(arrow(588, 240, 626, 240))
    # 15x15 relative-offset schematic heat (knight offsets lit)
    def heat(c, r):
        dc, dr = abs(c - 7), abs(r - 7)
        return CORAL if (dc, dr) in [(1, 2), (2, 1)] else ("#DCD6EE" if max(dc, dr) <= 2 else "#E4E0F2")
    b.append(heatgrid(634, 104, 15, 16, heat))
    b.append(rect(634, 104, 240, 240, "none", 4, INK, 2))
    b.append(rect(684, 118, 140, 58, "#FFFFFF", 8, extra='opacity="0.82"'))
    b.append(text(754, 144, "15×15", 22, 800, INK, "middle"))
    b.append(text(754, 166, "offset templates", 14, 700, INK, "middle"))
    b.append(text(768, 372, "one gathered 64×64 bias per head,", 14, 700, INK, "middle"))
    b.append(text(768, 392, "added to QK logits before softmax", 13, 400, MUTED, "middle"))
    b.append(rect(366, 356, 260, 62, "#FFFFFF", 12, CORAL, 2))
    b.append(text(504, 382, "funded block #8 + FFN 128", 14, 800, CORAL, "middle"))
    b.append(text(504, 402, "16×225 vs 16×4,096 templates/block", 12, 500, MUTED, "middle"))
    return canvas(W, H, "".join(b), "Lily relative geometric attention bias")


# ---------------------------------------------------------------- los4_att2 geometry
def fig_los():
    W, H = 1000, 470
    b = []
    head(b, "los4_att2: rays, blockers, and attacks",
         "Six exact geometry maps per position, mixed decoupled per head. Shading schematic.")
    # Rook d4 + bishop f4 both bearing on pawn d6: clear rays vs 1-blocker x-rays.
    pos = fen_pos("8/8/3p4/8/3R1B2/8/8/8 w - - 0 1")
    marks = {}
    for sq in [(0, 3), (1, 3), (2, 3), (4, 3), (5, 3), (3, 4), (3, 5), (3, 2), (3, 1), (3, 0)]:
        marks[sq] = (TEAL, 0.70)   # orth, 0 blockers
    for sq in [(6, 3), (7, 3), (3, 6), (3, 7)]:
        marks[sq] = (TEAL, 0.38)   # orth, 1 blocker (x-ray)
    for sq in [(4, 4), (3, 5), (6, 4), (7, 5), (4, 2), (3, 1), (2, 0), (6, 2), (7, 1)]:
        marks[sq] = (LAV, 0.70)    # diag, 0 blockers
    for sq in [(2, 6), (1, 7)]:
        marks[sq] = (LAV, 0.38)    # diag, 1 blocker (x-ray)
    marks[(3, 3)] = (AMBER, 0.9)
    marks[(5, 3)] = (AMBER, 0.9)
    b.append(board(52, 104, 34, pos, marks=marks))
    b.append(text(188, 420, "clear ray (0 blockers) vs x-ray (1 blocker)", 13, 700, INK, "middle"))
    b.append(arrow(336, 240, 376, 240))
    # six channel cards
    fy = 104
    for label, sub, col in [("los · orth 0", "same rank/file, clear", TEAL),
                            ("los · diag 0", "same diagonal, clear", LAV),
                            ("los · orth 1", "x-ray through 1 piece", SKY),
                            ("los · diag 1", "x-ray through 1 piece", "#B9AEDD"),
                            ("attacks", "piece i aims at square j", CORAL),
                            ("attacked-by", "attacks, transposed", AMBER)]:
        b.append(rect(384, fy, 204, 46, "#FFFFFF", 10, INK, 2))
        b.append(rect(394, fy + 8, 8, 30, col, 4))
        b.append(text(412, fy + 20, label, 14, 700, INK))
        b.append(text(412, fy + 38, sub, 11, 400, MUTED))
        fy += 56
    b.append(arrow(594, 240, 630, 240))

    def heat(c, r):
        v = abs(math.sin(c * 0.5) * math.cos(r * 0.42))
        return TEAL if v > 0.66 else ("#B9AEDD" if v > 0.4 else "#E4E0F2")
    b.append(heatgrid(638, 104, 16, 15, heat))
    b.append(rect(638, 104, 240, 240, "none", 4, INK, 2))
    b.append(rect(688, 196, 140, 58, "#FFFFFF", 8, extra='opacity="0.85"'))
    b.append(text(758, 222, "bias add", 17, 800, INK, "middle"))
    b.append(text(758, 244, "Σc w_c · map_c", 13, 600, MUTED, "middle", MONO))
    b.append(text(758, 372, "per-head weights from the pooled board", 13, 700, INK, "middle"))
    b.append(text(758, 392, "separate zero-init mixer (decoupled)", 12, 400, MUTED, "middle"))
    return canvas(W, H, "".join(b), "Lily los4_att2 geometry")


# ---------------------------------------------------------------- self-play fine-tune
def fig_selfplay():
    W, H = 1000, 430
    b = []
    head(b, "Fine-tuned on its own games (sp512)",
         "50k searchless self-play games → Stockfish labels → last block + heads only (512 steps).")
    stages = [
        ("1 · Self-play", TEAL, ["50,000 games", "base v5 tail both sides",
                                 "temp 0.65 × 12 plies", "searchless, repetition guard"]),
        ("2 · Label", SKY, ["366,572 positions", "Stockfish dev-20261213",
                            "MultiPV3 @ 20k nodes", "deep recheck @ 100k"]),
        ("3 · Fine-tune", CORAL, ["last block + heads only", "512 steps, rest frozen",
                                  "half of each batch", "is replay of base data"]),
        ("4 · Game gate", LAV, ["export Stage-1 INT8", "+51 Elo vs Flash v4",
                                "−36 vs David (was −56)", "77.99% searchless puzzles"]),
    ]
    x, y, w, h = 34, 108, 222, 178
    for i, (title, col, lines) in enumerate(stages):
        b.append(rect(x, y, w, h, "#FFFFFF", 12, INK, 2))
        b.append(rect(x + 12, y + 12, 8, 40, col, 4))
        b.append(text(x + 30, y + 34, title, 16, 800, INK))
        for j, ln in enumerate(lines):
            b.append(text(x + 30, y + 72 + j * 26, ln, 13, 500, INK))
        if i < 3:
            b.append(arrow(x + w + 4, y + h // 2, x + w + 24, y + h // 2))
        x += 242
    b.append(rect(34, 322, 932, 58, CORAL, 12))
    b.append(text(60, 358, "2,048 steps → −119 vs David: self-play overfit", 15, 800, "#FFFFFF"))
    b.append(text(940, 358, "checkpoint picked by games, not puzzles", 13, 600, "#FFFFFF", "end"))
    return canvas(W, H, "".join(b), "Lily self-play fine-tune (sp512)")


# ---------------------------------------------------------------- puzzles scatter
def fig_puzzles():
    W, H = 1000, 540
    b = []
    head(b, "Searchless puzzles vs parameter count",
         "DeepMind 10k, one forward pass per move. Log scale. One step right is roughly 10× the parameters.")
    x0, x1, y0, y1 = 90, 950, 110, 440  # plot box

    def X(p):
        return x0 + (math.log10(p) - math.log10(0.5)) / (math.log10(12) - math.log10(0.5)) * (x1 - x0)

    def Y(v):
        return y1 - (v - 55) / (90 - 55) * (y1 - y0)
    for gv in [60, 70, 80, 90]:
        b.append(f'<line x1="{x0}" y1="{Y(gv):.0f}" x2="{x1}" y2="{Y(gv):.0f}" stroke="{EDGE}" stroke-width="1.5"/>')
        b.append(text(x0 - 12, Y(gv) + 5, f"{gv}%", 13, 500, MUTED, "end"))
    for gp in [0.5, 1, 2, 5, 10]:
        b.append(f'<line x1="{X(gp):.0f}" y1="{y0}" x2="{X(gp):.0f}" y2="{y1}" stroke="{EDGE}" stroke-width="1.5"/>')
        b.append(text(X(gp), y1 + 24, f"{gp}M", 13, 500, MUTED, "middle"))
    b.append(f'<line x1="{x0}" y1="{Y(74):.0f}" x2="{x1}" y2="{Y(74):.0f}" stroke="{CORAL}" stroke-width="2" stroke-dasharray="7 6"/>')
    b.append(text(x1 - 6, Y(74) - 10, "74% line", 13, 800, CORAL, "end"))
    # (name, params, %, color, radius, dx, dy, anchor)
    pts = [("TinyPawn David", 0.88, 77.5, MUTED, 15, 24, -38, "start"),
           ("Pawn", 0.94, 74.6, MUTED, 15, 30, 34, "start"),
           ("Chessformer GAB", 2.5, 61.5, MUTED, 14, 0, 38, "middle"),
           ("Lily v4-full (cand.)", 2.75, 81.69, LAV, 20, -38, -8, "end"),
           ("Lily v3", 3.16, 77.7, "#9AA39B", 16, 28, 16, "start"),
           ("Lily v2 (champion)", 3.16, 80.4, INK, 18, 28, 10, "start"),
           ("TinyPawn Goliath", 6.2, 83.6, MUTED, 16, -26, -34, "end"),
           ("DeepMind", 9.0, 85.5, MUTED, 16, -26, -34, "end"),
           ("Lily Flash v5", 0.74, 77.99, TEAL, 26, 0, -42, "middle"),
           ("Lily Flash v4", 0.74, 74.34, TEAL, 26, 0, 58, "middle")]
    for name, p, v, col, r, dx, dy, anch in pts:
        cx, cy = X(p), Y(v)
        if name.startswith("Lily Flash"):  # keep label clear of the 74% line
            b.append(rect(cx + dx - 68, cy + dy - 18, 136, 42, CARD, 6, extra='opacity="0.9"'))
        b.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r}" fill="{col}" fill-opacity="0.88" stroke="#FFFFFF" stroke-width="2.5"/>')
        b.append(text(cx + dx, cy + dy, name, 14, 800 if col != MUTED else 600,
                      INK if col == MUTED else col, anch))
        b.append(text(cx + dx, cy + dy + 17, f"{v:g}% · {p:g}M", 12, 500, MUTED, anch))
    b.append(text(500, 514, "Mode C @400 is not plotted: Flash 96.8% · v2 97.4% · v4-full 98.1%  (1k subsets, except v2 full 10k)",
                  14, 600, INK, "middle"))
    b.append(rect(x0, y0, x1 - x0, y1 - y0, "none", 0, EDGE, 2))
    return canvas(W, H, "".join(b), "Searchless puzzles vs parameters")


FIGS = [fig_architecture, fig_tokens, fig_gab, fig_los, fig_selfplay, fig_puzzles]
NAMES = ["architecture.svg", "tokens.svg", "gab.svg", "los-att.svg", "selfplay-ft.svg", "puzzles.svg"]

if __name__ == "__main__":
    for fn, name in zip(FIGS, NAMES):
        path = os.path.join(HERE, name)
        with open(path, "w") as fh:
            fh.write(fn())
        print("wrote", name)
