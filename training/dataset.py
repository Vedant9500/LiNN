#!/usr/bin/env python3
"""Policy rows -> training tensors. Preprocess text to memmap once, train fast.

Input:  `FEN|MOVE|RESULT` or `FEN|MOVE|CP|RESULT` (see training/README.md).
Output: planes.mmap uint8 [N,104,8,8] + labels.npz
  (from,to,promo uint8; wdl uint8 0=win/1=draw/2=loss STM-relative;
   res float32 stm-rel 1/0.5/0; cp float32 stm-rel, NaN if absent).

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


def encode_line(line):
    try:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 4:
            fen_s, move_s, cp_s, res_s = parts
            cp = float(cp_s)
        elif len(parts) == 3:
            fen_s, move_s, res_s = parts
            cp = np.nan
        else:
            return None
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
        for sq, pc in pm.items():
            idx = PIECES.index(pc.piece_type) + (0 if pc.color == chess.WHITE else 6)
            planes[idx, sq // 8, sq % 8] = 1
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
        return planes, f, t, promo, wdl, res, (cpv if cpv == cpv else np.nan)
    except Exception:
        return None


def main():
    inp, prefix = sys.argv[1], sys.argv[2]
    workers = 8
    rest = sys.argv[3:]
    if "--workers" in rest:
        workers = int(rest[rest.index("--workers") + 1])
    elif rest:
        workers = int(rest[0])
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
    kept = dropped = 0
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
                kept += len(recs)
            print(f"  [{min(off + CHUNK, total)}/{total}] kept={kept} dropped={dropped}",
                  flush=True)
    n = kept
    print(f"kept {n}/{total} ({100*n/max(1,total):.2f}%)", flush=True)
    F = np.array(F_all, np.uint8); T = np.array(T_all, np.uint8)
    P = np.array(P_all, np.uint8); W = np.array(W_all, np.uint8)
    R = np.array(R_all, np.float32); C = np.array(C_all, np.float32)
    np.savez_compressed(prefix + ".labels.npz", F=F, T=T, P=P, W=W, R=R, C=C)
    import os
    gb = os.path.getsize(prefix + ".planes.mmap") / 1e9
    print(f"wrote {prefix}.planes.mmap ({gb:.2f} GB) + labels.npz", flush=True)


if __name__ == "__main__":
    main()
