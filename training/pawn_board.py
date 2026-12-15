#!/usr/bin/env python3
"""Board encoding shared by Track B prep (parity reference), training, inference.

Ported from d3xvn/pawn `pawn/board.py` (MIT, https://github.com/d3xvn/pawn),
extended with the Rust-prep parity helpers. Everything is seen from the side
to move: if black is to move, ranks are mirrored (sq ^ 56) and colours
swapped, so the model always plays "up the board". Squares a1=0 .. h8=63.

Tokens: 0 empty, 1..6 own PNBRQK, 7..12 opponent PNBRQK (STM-canonical).
Aux: [castle 0..15 (ownK|ownQ<<1|oppK<<2|oppQ<<3), ep_file 0..8 (0=none)].
"""
import math

import chess
import numpy as np

PIECES = "PNBRQK"
OWN = {c: i + 1 for i, c in enumerate(PIECES)}   # 1..6
OPP = {c: i + 7 for i, c in enumerate(PIECES)}   # 7..12
N_PIECE, N_CASTLE, N_EP = 13, 16, 9
K = 5  # MultiPV targets per position

# Lichess eval lines encode castling as king-takes-rook; normalize to the
# standard square pair when a king actually sits on e1/e8 (pawn prep rule —
# the same position may appear in either form in the dump).
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1",
                          "e8h8": "e8g8", "e8a8": "e8c8"}


def fen_key(fen: str) -> str:
    """First 4 FEN fields (placement, stm, castling, ep) — upstream pawn."""
    return " ".join(fen.split()[:4])


def pos_key3(fen: str) -> str:
    """First 3 FEN fields (placement, stm, castling) — Rust prep exclusion key.

    Broader than fen_key (ignores the ep field, whose conventions differ
    between producers), so exclusion can only over-drop, never leak.
    """
    return " ".join(fen.split()[:3])


def encode_fen(fen: str):
    """FEN -> (pieces uint8[64], castle int, ep int, flip bool)."""
    parts = fen.split()
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    flip = stm == "b"
    board = np.zeros(64, dtype=np.uint8)
    rank, file = 7, 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            white = ch.isupper()
            p = ch.upper()
            mine = white != flip
            sq = rank * 8 + file
            if flip:
                sq ^= 56
            board[sq] = OWN[p] if mine else OPP[p]
            file += 1
    c = 0
    if castling != "-":
        own_k, own_q, opp_k, opp_q = ("k", "q", "K", "Q") if flip else ("K", "Q", "k", "q")
        c = (own_k in castling) | (own_q in castling) << 1 | (opp_k in castling) << 2 | (opp_q in castling) << 3
    e = 0 if ep == "-" else ord(ep[0]) - ord("a") + 1
    return board, c, e, flip


def sq_uci_to_idx(sq_name: str, flip: bool) -> int:
    sq = (ord(sq_name[0]) - 97) + 8 * (ord(sq_name[1]) - 49)
    return sq ^ 56 if flip else sq


def uci_to_idx(uci: str, flip: bool) -> int:
    f = sq_uci_to_idx(uci[:2], flip)
    t = sq_uci_to_idx(uci[2:4], flip)
    return f * 64 + t


def idx_to_squares(idx: int, flip: bool):
    f, t = divmod(idx, 64)
    if flip:
        f ^= 56
        t ^= 56
    return f, t


def cp_to_wp(cp: float) -> float:
    """Lichess centipawn -> win probability curve."""
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def pv_wp_white(pv: dict) -> float:
    if "mate" in pv:
        return 1.0 if pv["mate"] > 0 else 0.0
    return cp_to_wp(pv["cp"])


def normalize_castle_uci(uci: str, board_tokens: np.ndarray, flip: bool) -> str:
    """King-takes-rook -> standard UCI iff an own king sits on the from square."""
    if uci in CASTLE_KING_TAKES_ROOK and board_tokens[uci_to_idx(uci, flip) // 64] == 6:
        return CASTLE_KING_TAKES_ROOK[uci]
    return uci


def encode_board(board: chess.Board):
    """chess.Board -> (pieces int32[64], aux int32[2], flip) for the model."""
    b, c, e, flip = encode_fen(board.fen())
    return b.astype(np.int32), np.array([c, e], np.int32), flip


def legal_move_indices(board: chess.Board, flip: bool):
    """(idx, move) pairs for legal masks; under-promotions are dropped
    (they share the queen-promotion from/to slot, as in upstream pawn)."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


def mirror_u64(bb: int) -> int:
    """Mirror a bitboard across ranks (sq ^ 56) — Rust prep canonicalization."""
    out = 0
    for sq in range(64):
        if bb >> sq & 1:
            out |= 1 << (sq ^ 56)
    return out


def compute_pinned_escape(board: chess.Board, flip: bool) -> tuple[int, int]:
    """Compute `(pinned, escape)` u64 bitboards matching `src/prep_v2.rs`."""
    pinned = 0
    escape = 0
    for color in (chess.WHITE, chess.BLACK):
        ksq = board.king(color)
        if ksq is None:
            continue
        own_occ = board.occupied_co[color]
        bb = own_occ & ~(1 << ksq)
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            if board.pin(color, sq) != chess.BB_ALL:
                pinned |= lsb
        cand = chess.BB_KING_ATTACKS[ksq] & ~own_occ
        opp = not color
        while cand:
            lsb = cand & -cand
            sq = lsb.bit_length() - 1
            cand ^= lsb
            if not board.is_attacked_by(opp, sq):
                escape |= lsb
    if flip:
        pinned = mirror_u64(pinned)
        escape = mirror_u64(escape)
    return pinned, escape


def compute_aux_masks(board: chess.Board, flip: bool, need_checks: bool = True) -> np.ndarray:
    """Compute `(4, 8)` uint8 aux masks `[gives_check, pinned, escape, unsafe_check]`
    matching `src/prep_v2.rs` (`REC_DT_V2` bytes `64..96`, STM-mirrored when `flip`).
    """
    pinned, escape = compute_pinned_escape(board, flip)
    gives_check = 0
    unsafe_check = 0
    if need_checks:
        opp = not board.turn
        for mv in board.legal_moves:
            if board.is_castling(mv):
                dest_file = 6 if chess.square_file(mv.to_square) > chess.square_file(mv.from_square) else 2
                dest_sq = chess.square(dest_file, chess.square_rank(mv.from_square))
            else:
                dest_sq = mv.to_square
            board.push(mv)
            if board.is_check():
                bit = 1 << mv.from_square
                gives_check |= bit
                if board.is_attacked_by(opp, dest_sq):
                    unsafe_check |= bit
            board.pop()
        if flip:
            gives_check = mirror_u64(gives_check)
            unsafe_check = mirror_u64(unsafe_check)
    masks_u64 = np.array([gives_check, pinned, escape, unsafe_check], dtype="<u8")
    return masks_u64.view(np.uint8).reshape(4, 8)
