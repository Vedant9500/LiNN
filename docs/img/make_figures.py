"""Draws the README figures as plain SVG (no dependencies).

Run: python3 docs/img/make_figures.py

Style follows the tinypawn lineage (warm card, one idea per figure,
generated not hand-edited) with Lily's own palette and subjects:
absolute GAB, the persistent Mode C tree, and laptop-CPU speed.
Shading in the GAB figure is schematic, not measured values.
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
         "Flash: dim 96 × 7 blocks · v2/v3: dim 192 × 8. Same recipe, different size.")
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
    rows = [("RMSNorm", "#EFEAE0", INK, 26), ("attention + GAB bias", LAV, "#FFFFFF", 66),
            ("RMSNorm", "#EFEAE0", INK, 26), ("SwiGLU feed-forward", TEAL, "#FFFFFF", 34)]
    yy = by + 14
    for name, fill, col, hh in rows:
        b.append(rect(bx + 16, yy, bw - 32, hh, fill, 8))
        if name.startswith("attention"):
            b.append(text(bx + bw / 2, yy + 26, name, 15, 700, col, "middle"))
            b.append(rect(bx + 28, yy + 36, bw - 56, 20, AMBER, 6))
            b.append(text(bx + bw / 2, yy + 50, "+ learned 64×64 bias", 12, 800, INK, "middle"))
        else:
            b.append(text(bx + bw / 2, yy + hh / 2 + 5, name, 14, 700, col, "middle"))
        yy += hh + 8
    b.append(text(bx + bw / 2, by + bh + 24, "×7 for Flash, ×8 for v2/v3", 13, 500, MUTED, "middle"))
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
    W, H = 1000, 390
    b = []
    head(b, "How one Lily token is built",
         "A sum of learned vectors, same recipe on every square, empty ones included.")
    pos = fen_pos(ITALIAN)
    b.append(board(46, 100, 22, pos, marks={(4, 3): (AMBER, 0.9)}))
    b.append(text(132, 322, "one square: e4", 15, 700, INK, "middle"))
    b.append(text(132, 341, "(any square works the same)", 13, 400, MUTED, "middle"))
    # three ingredient bars converging
    labels = [("piece on this square", TEAL, 1.0), ("which square it is", SKY, 4.2),
              ("castling + en-passant code", AMBER, 2.4)]
    yy = 112
    for name, col, seed in labels:
        b.append(text(280, yy + 4, name, 15, 700, INK))
        b.append(vecbar(280, yy + 12, 300, 18, col, seed))
        yy += 62
    b.append(text(280, yy + 2, "castle / EP are broadcast to all 64 tokens", 13, 400, MUTED))
    b.append(text(280, yy + 22, "each bar is a learned vector of size d", 13, 400, MUTED))
    # plus signs and plain converging lines into one sum node
    # (arrowheads on all three would stack into a blob at the junction)
    for y0 in [128, 190, 252]:
        b.append(text(598, y0 + 6, "+", 22, 800, MUTED, "middle"))
        b.append(f'<line x1="612" y1="{y0 - 4}" x2="652" y2="176" stroke="{INK}" '
                 f'stroke-width="2.5" stroke-linecap="round"/>')
    b.append(f'<circle cx="656" cy="176" r="4.5" fill="{INK}"/>')
    b.append(vecbar(664, 164, 220, 13, LAV, 0.7))
    b.append(text(664, 152, "token (dim d)", 16, 800, LAV))
    b.append(rect(664, 196, 250, 46, "#FFFFFF", 10, INK, 2))
    b.append(text(789, 224, "× 64 squares  +  think tokens", 15, 700, INK, "middle"))
    b.append(rect(280, 306, 634, 44, INK, 10))
    b.append(text(597, 334, "token = piece[square] + square[square] + castle[aux] + ep[aux]",
                  16, 600, "#FFFFFF", "middle", MONO))
    return canvas(W, H, "".join(b), "How one Lily token is built")


# ---------------------------------------------------------------- GAB
def fig_gab():
    W, H = 1000, 450
    b = []
    head(b, "Geometric attention bias: geometry, learned per head",
         "Flash ships absolute GAB, a bias for every square pair. Shading below is schematic.")
    # white knight on d4 (solid white fill + ink outline via board());
    # kings dropped, they were just noise.
    pos = fen_pos("8/8/3p4/4p3/3Np3/8/8/8 w - - 0 1")
    cx, cy = 3, 3  # d4 (0-indexed file/rank)

    def ring(f, r):
        d = max(abs(f - cx), abs(r - cy))
        return {0: (LAV, 0.80), 1: ("#8F7FC4", 0.62),
                2: ("#B9AEDD", 0.46), 3: ("#DCD6EE", 0.28)}.get(d)
    marks = {(f, r): ring(f, r) for f in range(8) for r in range(8) if ring(f, r)}
    b.append(board(52, 104, 34, pos, marks=marks))
    b.append(text(188, 420, "attention from d4, by square distance", 14, 700, INK, "middle"))
    b.append(arrow(336, 240, 376, 240))
    # flow boxes
    fy = 118
    for label, sub, col in [("pooled board", "one vector for the position", SKY),
                            ("mix per head", "MLP → template weights", TEAL),
                            ("16 templates", "each a full 64×64 bias map", LAV)]:
        b.append(rect(384, fy, 196, 58, "#FFFFFF", 12, INK, 2))
        b.append(rect(394, fy + 10, 8, 38, col, 4))  # inset capsule, flush inside
        b.append(text(414, fy + 24, label, 15, 700, INK))
        b.append(text(414, fy + 44, sub, 12, 400, MUTED))
        fy += 76
        if fy < 340:
            b.append(arrow(482, fy - 18, 482, fy - 2))
    b.append(arrow(588, 240, 626, 240))
    # 64x64 schematic heat
    def heat(c, r):
        v = abs(math.sin(c * 0.55) * math.cos(r * 0.45))
        return LAV if v > 0.66 else ("#B9AEDD" if v > 0.4 else "#E4E0F2")
    b.append(heatgrid(634, 104, 22, 11, heat))
    b.append(rect(634, 104, 242, 242, "none", 4, INK, 2))
    b.append(rect(700, 152, 110, 58, "#FFFFFF", 8, extra='opacity="0.82"'))
    b.append(text(755, 178, "64×64", 22, 800, INK, "middle"))
    b.append(text(755, 200, "bias map", 15, 700, INK, "middle"))
    b.append(text(755, 372, "one map per head,", 14, 700, INK, "middle"))
    b.append(text(755, 392, "added to QK logits before softmax", 13, 400, MUTED, "middle"))
    b.append(rect(384, 356, 238, 62, "#FFFFFF", 12, CORAL, 2))
    b.append(text(503, 382, "~9% of Flash Stage-1", 15, 800, CORAL, "middle"))
    b.append(text(503, 402, "69,632 of 742,795 params", 12, 500, MUTED, "middle"))
    return canvas(W, H, "".join(b), "Lily geometric attention bias")


# ---------------------------------------------------------------- Mode C tree
def node(x, y, r, fill, stroke=INK):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'


def tree_panel(b, ox, title, kept):
    """kept: set of child indices kept (warm subtree); each kept child
    gets two grandchildren, dropped children get none."""
    cx, ry = ox + 110, 168
    kids = [(ox + 30, 258), (ox + 88, 258), (ox + 140, 258), (ox + 196, 258)]
    b.append(text(ox + 110, ry - 52, title, 16, 800, INK, "middle"))
    for kx, ky in kids:
        b.append(f'<line x1="{cx}" y1="{ry + 18}" x2="{kx}" y2="{ky - 16}" '
                 f'stroke="#C9CFC9" stroke-width="3" stroke-linecap="round"/>')
    for i, (kx, ky) in enumerate(kids):
        on = i in kept
        if on:  # recolor the kept branch teal
            b.append(f'<line x1="{cx}" y1="{ry + 18}" x2="{kx}" y2="{ky - 16}" '
                     f'stroke="{TEAL}" stroke-width="3" stroke-linecap="round"/>')
        b.append(node(kx, ky, 16, TEAL if on else "#EFF1EE", "#9AA39B" if not on else INK))
        if on:
            for gx in (kx - 26, kx + 26):
                b.append(f'<line x1="{kx}" y1="{ky + 16}" x2="{gx}" y2="324" '
                         f'stroke="{TEAL}" stroke-width="3" stroke-linecap="round"/>')
                b.append(node(gx, 338, 13, TEAL, INK))
    b.append(node(cx, ry, 20, AMBER))
    b.append(text(cx, ry + 5, "root", 11, 800, INK, "middle"))
    return b


def fig_modec():
    W, H = 1000, 470
    b = []
    head(b, "Mode C: the tree survives the move",
         "Persistent PUCT, batch-of-one leaves. A played move re-roots the tree, so search starts warm.")
    tree_panel(b, 30, "your move: grow the tree", {1, 2})
    b.append(arrow(272, 240, 322, 240, CORAL, 3.5))
    b.append(text(297, 224, "play it", 13, 800, CORAL, "middle"))
    tree_panel(b, 330, "opponent replies", {2})
    b.append(arrow(572, 240, 622, 240, CORAL, 3.5))
    b.append(text(597, 224, "again", 13, 800, CORAL, "middle"))
    tree_panel(b, 630, "next move: warm start", {0, 2})
    b.append(text(740, 404, "kept subtree (teal) stays searched · siblings are dropped", 13, 500, MUTED, "middle"))
    # bottom strip: threads + features
    b.append(rect(34, 420, 932, 36, INK, 10))
    dots = "".join(node(58 + i * 26, 438, 8, AMBER, "none") for i in range(4))
    b.append(dots)
    b.append(text(172, 443, "Threads = 4: four B=1 leaf evals in flight, NN outside the tree lock",
                  14, 600, "#FFFFFF"))
    b.append(text(966, 443, "solver proofs · transpositions", 13, 500, "#FFFFFF", "end"))
    return canvas(W, H, "".join(b), "Mode C persistent tree")


# ---------------------------------------------------------------- speed
def fig_speed():
    W, H = 1000, 470
    b = []
    head(b, "Faster, without changing a move",
         "Milliseconds per eval, seq B=1, Ryzen 7 7840HS (AVX-512). Every net got the same kernels.")
    rows = [("Flash v4 (0.74M)", 0.82, 0.52, TEAL, "0.52 ms · ~1,950/s · ~7,100/s @4T"),
            ("v3 (3.16M)", 1.82, 1.42, SKY, "1.42 ms · ~700/s"),
            ("v2 (3.16M, champion)", 1.78, 1.42, LAV, "1.42 ms · ~700/s")]
    x0, scale = 250, 300  # px per ms, max 2.2 ms
    y = 118
    for name, before, after, col, note in rows:
        b.append(text(x0 - 14, y + 21, name, 16, 700, INK, "end"))
        b.append(rect(x0, y, before * scale, 30, "#CFC6B4", 6))
        b.append(text(x0 + before * scale + 10, y + 21, f"{before:.2f}", 14, 700, MUTED))
        b.append(text(x0 + 10, y + 20, "before", 12, 700, "#FFFFFF"))
        b.append(rect(x0, y + 36, after * scale, 30, col, 6))
        b.append(text(x0 + after * scale + 10, y + 57, note, 15, 800, INK))
        b.append(text(x0 + 10, y + 56, "after", 12, 700, "#FFFFFF"))
        y += 86
    # proper axis under the bars so the tick labels belong to the scale
    ay = y + 2
    b.append(f'<line x1="{x0}" y1="{ay}" x2="{x0 + 2 * scale}" y2="{ay}" stroke="{MUTED}" stroke-width="1.5"/>')
    for t in (0, 1, 2):
        b.append(f'<line x1="{x0 + t * scale}" y1="{ay - 5}" x2="{x0 + t * scale}" y2="{ay + 5}" stroke="{MUTED}" stroke-width="1.5"/>')
        b.append(text(x0 + t * scale, ay - 10, f"{t} ms", 12, 500, MUTED, "middle"))
    # kernel chips
    chips = [("BF16 attention", "QK^T and P·V in BF16", SKY),
             ("INT8 VNNI", "linears, GAB + heads on AVX-512", TEAL),
             ("leaner resident", "3.95 → 0.96 MB, fp32 copies freed", AMBER)]
    x = 34
    for t1, t2, col in chips:
        b.append(rect(x, 402, 300, 54, "#FFFFFF", 12, INK, 2))
        b.append(rect(x + 10, 414, 8, 30, col, 4))  # inset capsule, flush inside
        b.append(text(x + 28, 426, t1, 15, 800, INK))
        b.append(text(x + 28, 446, t2, 12, 500, MUTED))
        x += 316
    return canvas(W, H, "".join(b), "Lily speed-ups")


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


FIGS = [fig_architecture, fig_tokens, fig_gab, fig_modec, fig_speed, fig_puzzles]
NAMES = ["architecture.svg", "tokens.svg", "gab.svg", "mode-c.svg", "speed.svg", "puzzles.svg"]

if __name__ == "__main__":
    for fn, name in zip(FIGS, NAMES):
        path = os.path.join(HERE, name)
        with open(path, "w") as fh:
            fh.write(fn())
        print("wrote", name)
