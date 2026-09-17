#!/usr/bin/env python3
"""Threat/capture planes for the probe (isolated, league untouched).

Fills history slot 0 (planes 12-17, ZERO in v1 rows) with 1-ply lookahead
as input so hanging pieces are linearly visible:
  12: own attacks (stm-oriented)
  13: opp attacks
  14: own pieces attacked by opp (capture targets for opponent)
  15: opp pieces attacked by own (our captures)
  16: hanging own undefended (attacked by opp, NOT defended by own) — blunder signal
  17: capturable value: max capturable opp piece value / 9 (0-1 float -> x255 uint8)

Stm-orientation: mirrors exactly like training/dataset.py encode_line —
black-stm boards are mirrored so the net always sees stm-as-white. Compute
threats on the MIRRORED board to stay consistent with piece planes 0-11.

Cost: python-chess attackers walk ~µs; at Rust inference time same via
cozy-chess movegen. Must port to src/net.rs encode_planes if adopted
(currently 12-95 are zero there too).

PIECEVAL: P1 N3 B3 R5 Q9 K0 (king never capturable).
"""
import chess

PIECEVAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

N_THREAT = 6
THREAT_IDX = (12, 13, 14, 15, 16, 17)


def threat_planes_stm(fen):
    """-> 6x8x8 uint8 (stm-oriented) for one FEN. Never raises (zeros on error)."""
    import numpy as np
    out = np.zeros((6, 8, 8), np.uint8)
    try:
        b = chess.Board(fen)
        if b.turn == chess.BLACK:
            b = b.mirror()
        # b.turn is now WHITE == stm.
        own, opp = chess.WHITE, chess.BLACK
        own_att = set()
        opp_att = set()
        for sq in chess.SQUARES:
            if b.is_attacked_by(own, sq):
                own_att.add(sq)
                out[0, sq // 8, sq % 8] = 1
            if b.is_attacked_by(opp, sq):
                opp_att.add(sq)
                out[1, sq // 8, sq % 8] = 1
        pm = b.piece_map()
        for sq, pc in pm.items():
            attacked_by_opp = sq in opp_att
            attacked_by_own = sq in own_att
            if pc.color == own and attacked_by_opp:
                out[2, sq // 8, sq % 8] = 1
                if not b.is_attacked_by(own, sq):
                    out[4, sq // 8, sq % 8] = 1  # undefended hanging
            if pc.color == opp and attacked_by_own:
                out[3, sq // 8, sq % 8] = 1
                v = PIECEVAL.get(pc.piece_type, 0)
                if v > 0:
                    out[5, sq // 8, sq % 8] = max(out[5, sq // 8, sq % 8],
                                                  int(round(v / 9.0 * 255)))
    except Exception:
        pass
    return out
