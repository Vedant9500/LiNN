#!/usr/bin/env python3
"""Policy rows -> training tensors. Preprocess text to memmap once, train fast.

Input:  `FEN|MOVE|RESULT`, `FEN|MOVE|CP|RESULT`, each optionally `|TAG`
(TAG==puzzle marks tactics rows: wdl-weight 0, policy-only — game results
stay pure per docs/03). 4-col lines disambiguate by numerics: numeric 3rd
field is CP, non-numeric 3rd field is RESULT with 4th TAG.
Any row may carry a trailing `|G=<game-id>` (emitted by pgn_to_rows.py and
the parsers' --tag-game): rows sharing a game id are NEVER split across
train/val (R10 — the 2c 91.5% mirror-leakage lesson). Mirror-aug rows keep
their source game id, so mirrors stay together. Rows without G fall back
to per-row groups (legacy supervised files predate IDs).
Output: planes.mmap uint8 [N,104,8,8] + labels.npz
  (from,to,promo uint8; wdl uint8 0=win/1=draw/2=loss STM-relative;
   res float32 stm-rel 1/0.5/0; cp float32 stm-rel, NaN if absent;
   mat float32 stm-rel material diff in pawns (P1 N3 B3 R5 Q9, always);
   ww float32 wdl weight 0 for puzzle rows else 1;
   G int64 fnv1a hash of the game id, 0 when absent).

Orientation: black-stm positions are mirrored (python-chess Board.mirror),
result/cp flipped to stm-relative — same convention as aug (which already
halved the need, but LTC-raw/uneven inputs still skew; this makes EVERY row
stm-canonical, so orientation is exact, not statistical).

Planes: see model_nano.py layout. History slots (12-95) and rep planes are
ZERO in v1 rows (isolated FENs carry no history — same bootstrap as Lc0-T60
supervised; MCTS supplies history at inference).

Usage: python3 dataset.py IN.txt OUT_PREFIX [--workers 8]
"""
import sys
import numpy as np
import chess
from multiprocessing import Pool

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
PROMO = {"n": 1, "b": 2, "r": 3, "q": 4}
MATVAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def fnv1a(s):
    """Stable 64-bit hash for game ids (no python-hash randomization)."""
    h = 0xCBF29CE484222325
    for ch in s.encode():
        h ^= ch
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


PI_K = 32  # max soft-target candidates/row (root width after top-k
# narrowing is <=16 quiet + tactics; longer tails are cut + renormalized).
PI_PAD = 255  # pad index for PIF/PIT/PIP (squares 0-63, promo 0-4)


def split_pi(line):
    """Trailing `|PI=u1:n1 u2:n2 ...` (R5b visit distribution) or None.

    Stripped by split_row before parsing, so every downstream tool keeps
    working on the 6-tuple; only the encoder reads PI via this helper."""
    parts = [p.strip() for p in line.split("|")]
    if parts and parts[-1].startswith("PI=") and len(parts) > 3:
        return parts[-1][3:].strip() or None
    return None


def parse_pi(pi_s):
    """`'e2e4:30 d2d4:12'` -> [(uci, visits)] (order kept, junk dropped)."""
    out = []
    for tok in (pi_s or "").split():
        if ":" not in tok:
            continue
        u, _, n = tok.rpartition(":")
        try:
            out.append((u.strip(), int(n)))
        except ValueError:
            continue
    return [(u, n) for u, n in out if u and n > 0]


def split_row(line):
    """-> (fen, move, cp|None, result, tag, game) or None.

    Trailing `|G=<id>` is stripped first (game id for R10 disjoint splits);
    a trailing `|PI=...` (R5b visit distribution) is stripped before that
    (see split_pi — the encoder's soft target, invisible to other tools);
    the remainder follows the numeric-3rd-field rule."""
    parts = [p.strip() for p in line.split("|")]
    if parts and parts[-1].startswith("PI=") and len(parts) > 3:
        parts.pop()
    game = ""
    if parts and parts[-1].startswith("G=") and len(parts) > 3:
        game = parts.pop()[2:].strip()
        if not game:
            return None
    if len(parts) == 3:
        fen_s, move_s, res_s = parts
        return fen_s, move_s, None, res_s, "", game
    if len(parts) == 4:
        # Ambiguous shape: numeric 4th field -> (fen,move,cp,res),
        # else (fen,move,res,tag). (`0.5` as cp never pairs with a tag.)
        try:
            float(parts[3])
            fen_s, move_s, cp_s, res_s = parts
            return fen_s, move_s, float(cp_s), res_s, "", game
        except ValueError:
            fen_s, move_s, res_s, tag = parts
            return fen_s, move_s, None, res_s, tag, game
    if len(parts) == 5:
        fen_s, move_s, cp_s, res_s, tag = parts
        return fen_s, move_s, float(cp_s), res_s, tag, game
    return None


def encode_line(line):
    try:
        row = split_row(line)
        if row is None:
            return None
        fen_s, move_s, cp, res_s, tag, game = row
        cp = np.nan if cp is None else float(cp)
        res_w = float(res_s)
        b = chess.Board(fen_s)
        mv = chess.Move.from_uci(move_s)
        assert mv in b.legal_moves
        mirrored = (b.turn == chess.BLACK)
        if mirrored:
            b = b.mirror()
            f = chess.square_mirror(mv.from_square)
            t = chess.square_mirror(mv.to_square)
            res, cpv = 1.0 - res_w, (-cp if cp == cp else cp)
        else:
            f, t, res, cpv = mv.from_square, mv.to_square, res_w, cp
        planes = np.zeros((104, 8, 8), np.uint8)
        pm = b.piece_map()
        mat = 0
        for sq, pc in pm.items():
            idx = PIECES.index(pc.piece_type) + (0 if pc.color == chess.WHITE else 6)
            planes[idx, sq // 8, sq % 8] = 1
            # Oriented board is stm-as-white: white material minus black.
            if pc.piece_type != chess.KING:
                mat += MATVAL[pc.piece_type] if pc.color == chess.WHITE else -MATVAL[pc.piece_type]
        planes[96, :, :] = 1
        if b.has_kingside_castling_rights(chess.WHITE):
            planes[97, :, :] = 1
        if b.has_queenside_castling_rights(chess.WHITE):
            planes[98, :, :] = 1
        if b.has_kingside_castling_rights(chess.BLACK):
            planes[99, :, :] = 1
        if b.has_queenside_castling_rights(chess.BLACK):
            planes[100, :, :] = 1
        planes[101, :, :] = min(b.halfmove_clock, 255)
        wdl = 0 if res == 1.0 else (2 if res == 0.0 else 1)
        promo = PROMO.get(move_s[4:], 0) if len(move_s) > 4 else 0
        ww = 0.0 if tag == "puzzle" else 1.0
        # R5b soft target: visit distribution over legal moves. Candidates
        # are re-checked against the (possibly mirrored) board and
        # renormalized; tails beyond PI_K are cut (highest visits kept).
        pif, pit, pip, piw, truncated = [], [], [], [], 0
        for u, n in parse_pi(split_pi(line)):
            try:
                cm = chess.Move.from_uci(u)
            except ValueError:
                continue
            cf, ct = cm.from_square, cm.to_square
            cp_ = PROMO.get(u[4:], 0) if len(u) > 4 else 0
            if mirrored:
                cf, ct = chess.square_mirror(cf), chess.square_mirror(ct)
            if chess.Move(cf, ct, promotion=cm.promotion) not in b.legal_moves:
                continue
            pif.append(cf); pit.append(ct); pip.append(cp_); piw.append(float(n))
        if len(piw) > PI_K:
            order = sorted(range(len(piw)), key=lambda i: -piw[i])[:PI_K]
            pif, pit, pip, piw = ([v[i] for i in order] for v in (pif, pit, pip, piw))
            truncated = 1
        s = sum(piw)
        if s > 0:
            piw = [w / s for w in piw]
        pad = PI_K - len(piw)
        pif += [PI_PAD] * pad; pit += [PI_PAD] * pad
        pip += [PI_PAD] * pad; piw += [0.0] * pad
        return (planes, f, t, promo, wdl, res, (cpv if cpv == cpv else np.nan),
                float(mat), ww, tag if tag else "game", fnv1a(game) if game else 0,
                pif, pit, pip, piw, truncated)
    except Exception:
        return None


def main():
    inp, prefix = sys.argv[1], sys.argv[2]
    workers = 8
    rest = sys.argv[3:]
    for t in rest:
        if t == "--workers":
            workers = int(rest[rest.index(t) + 1])
        elif t.startswith("--workers="):
            workers = int(t.split("=", 1)[1])
        elif not t.startswith("--"):
            workers = int(t)
    # Stream in chunks: a full 7M-row file materialized as decoded planes
    # needs ~46 GB RAM (6656 B/row). Chunked imap + incremental append keeps
    # peak at one chunk (~0.7 GB per 100k rows). Labels are tiny (~10 B/row)
    # and accumulate in memory.
    CHUNK = 100_000
    with open(inp) as fh:
        lines = [l for l in fh if l.strip()]
    total = len(lines)
    print(f"encode {total} rows x{workers} chunk={CHUNK} ...", flush=True)
    F_all, T_all, P_all, W_all, R_all, C_all = [], [], [], [], [], []
    M_all, WW_all, G_all = [], [], []
    PIF_all, PIT_all, PIP_all, PIW_all = [], [], [], []
    kept = dropped = 0
    n_cp = n_puz = n_pi = n_trunc = 0
    with Pool(workers) as pool, open(prefix + ".planes.mmap", "wb") as fout:
        for off in range(0, total, CHUNK):
            chunk = lines[off:off + CHUNK]
            recs = pool.map(encode_line, chunk, chunksize=2000)
            recs = [r for r in recs if r is not None]
            dropped += len(chunk) - len(recs)
            if recs:
                pl = np.stack([r[0] for r in recs]).astype(np.uint8)
                fout.write(pl.tobytes())
                for r in recs:
                    F_all.append(r[1]); T_all.append(r[2]); P_all.append(r[3])
                    W_all.append(r[4]); R_all.append(r[5]); C_all.append(r[6])
                    M_all.append(r[7]); WW_all.append(r[8]); G_all.append(r[10])
                    PIF_all.append(r[11]); PIT_all.append(r[12])
                    PIP_all.append(r[13]); PIW_all.append(r[14])
                    n_cp += (r[6] == r[6])
                    n_puz += (r[9] == "puzzle")
                    n_pi += (sum(r[14]) > 0.0)
                    n_trunc += r[15]
                kept += len(recs)
            print(f"  [{min(off + CHUNK, total)}/{total}] kept={kept} dropped={dropped}",
                  flush=True)
    n = kept
    n_games = len(set(G_all))
    print(f"kept {n}/{total} ({100*n/max(1,total):.2f}%) "
          f"cp={n_cp} ({100*n_cp/max(1,n):.1f}%) puzzles={n_puz} games={n_games} "
          f"pi={n_pi} ({100*n_pi/max(1,n):.1f}%) pi_trunc={n_trunc}", flush=True)
    F = np.array(F_all, np.uint8); T = np.array(T_all, np.uint8)
    P = np.array(P_all, np.uint8); W = np.array(W_all, np.uint8)
    R = np.array(R_all, np.float32); C = np.array(C_all, np.float32)
    M = np.array(M_all, np.float32); WW = np.array(WW_all, np.float32)
    G = np.array(G_all, np.uint64)
    PIF = np.array(PIF_all, np.uint8); PIT = np.array(PIT_all, np.uint8)
    PIP = np.array(PIP_all, np.uint8); PIW = np.array(PIW_all, np.float32)
    np.savez_compressed(prefix + ".labels.npz", F=F, T=T, P=P, W=W, R=R, C=C,
                        M=M, WW=WW, G=G, PIF=PIF, PIT=PIT, PIP=PIP, PIW=PIW)
    import os
    gb = os.path.getsize(prefix + ".planes.mmap") / 1e9
    print(f"wrote {prefix}.planes.mmap ({gb:.2f} GB) + labels.npz", flush=True)


if __name__ == "__main__":
    main()
