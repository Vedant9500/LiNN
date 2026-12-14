#!/usr/bin/env python3
"""Evaluate checkpoints on unseen-game DAgger holdout JSONL (torch FP32).

Reports per-kind (`mistake`, `after_bad`, `after_best`, `anchor`):
  - `mse_wdl`, `mse_sf`: value calibration error vs deep SF target wp
  - `prior_best`: mean policy probability on SF top-1 move
  - `prior_bad`: mean policy probability on the blundered move (`mistake` rows)
  - `top1`: legal top-1 == SF best fraction
  - `beat_bad`: on `mistake` rows where `_played` is known, fraction where top-1 != `_played`
"""
from __future__ import annotations

import json
import sys

import chess
import numpy as np
import torch

from loss_v3 import LossHelperTables, material_from_boards, q_idx_to_policy_slot, scores_to_s_and_wdl
from model_v3 import PawnV3Config, PawnV3Transformer
from pawn_board import encode_board, legal_move_indices, uci_to_idx


def load_model(path: str, dev: str):
    ck = torch.load(path, map_location=dev, weights_only=True)
    cfgd = ck["cfg"]
    cfg = PawnV3Config(**cfgd) if isinstance(cfgd, dict) else cfgd
    m = PawnV3Transformer(cfg, use_triton_attn=False).to(dev)
    m.load_state_dict(ck["sd"])
    m.eval()
    return m


def slot_of(uci: str, flip: bool) -> int:
    idx = uci_to_idx(uci, flip)
    promo_map = {"n": 1, "b": 2, "r": 3, "q": 0}
    pr = promo_map.get(uci[4:], 0) if len(uci) > 4 else 0
    packed = idx | (pr << 12)
    return int(q_idx_to_policy_slot(torch.tensor([[packed]]))[0, 0])


def pv_white_key(p: dict) -> int:
    if p.get("mate") is not None:
        m = int(p["mate"])
        return (30000 - min(abs(m), 99)) if m > 0 else -(30000 - min(abs(m), 99))
    return int(p.get("cp") or 0)


@torch.no_grad()
def evaluate(path: str, rows: list[dict], dev: str = "cuda", batch: int = 512):
    m = load_model(path, dev)
    tables = LossHelperTables(dev)
    res = []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        boards, auxs, flips, metas = [], [], [], []
        for r in chunk:
            b = chess.Board(r["fen"])
            enc, aux, flip = encode_board(b)
            boards.append(enc)
            auxs.append(aux)
            flips.append(flip)
            metas.append((b, r))
        boards_t = torch.tensor(np.stack(boards), device=dev)
        aux_t = torch.tensor(np.stack(auxs), device=dev)
        out = m(boards_t, aux_t, return_aux=False)
        pol = torch.softmax(out["pol"].float(), dim=-1)
        vwdl = torch.softmax(out["v_wdl"].float(), dim=-1)
        wp_wdl = vwdl[:, 0] + 0.5 * vwdl[:, 1]
        wp_sf = out["wp_sf_hat"].float()

        vcp = []
        best_ucis = []
        for b, r in metas:
            best = max(r["pvs"], key=pv_white_key)
            best_ucis.append(best["first"])
            if best.get("mate") is not None:
                mm = int(best["mate"]) if b.turn == chess.WHITE else -int(best["mate"])
                v = (30000 - min(2 * abs(mm) - 1, 98)) * (1 if mm > 0 else -1)
            else:
                v = int(best["cp"]) if b.turn == chess.WHITE else -int(best["cp"])
            vcp.append(v)
        vcp_t = torch.tensor(vcp, device=dev)
        material = material_from_boards(boards_t, tables.mat_weights)
        wp_t = scores_to_s_and_wdl(vcp_t, material)[4]

        for i, (b, r) in enumerate(metas):
            flip = flips[i]
            best_uci = best_ucis[i]
            sl = slot_of(best_uci, flip)
            legal = legal_move_indices(b, flip)
            legal_slots = [slot_of(mv.uci(), flip) for _idx, mv in legal]
            legal_ucis = [mv.uci() for _idx, mv in legal]
            priors = pol[i, legal_slots]
            top1 = legal_ucis[int(torch.argmax(priors).item())]
            played = r.get("_played")
            prior_bad = float(pol[i, slot_of(played, flip)]) if played else None
            res.append({
                "kind": r["_kind"],
                "mse_wdl": float((wp_wdl[i] - wp_t[i]) ** 2),
                "mse_sf": float((wp_sf[i] - wp_t[i]) ** 2),
                "prior_best": float(pol[i, sl]),
                "prior_bad": prior_bad,
                "top1": top1 == best_uci,
                "avoided_bad": (top1 != played) if played else None,
            })
    return res


def summarize(name: str, res: list[dict]):
    def agg(rs: list[dict]) -> str:
        bad_ps = [x["prior_bad"] for x in rs if x["prior_bad"] is not None]
        avoids = [x["avoided_bad"] for x in rs if x["avoided_bad"] is not None]
        extra = ""
        if bad_ps:
            extra = f" prior_bad={np.mean(bad_ps):.3f} avoid_bad={np.mean(avoids):.3f}"
        return (
            f"n={len(rs)} mse_wdl={np.mean([x['mse_wdl'] for x in rs]):.4f} "
            f"mse_sf={np.mean([x['mse_sf'] for x in rs]):.4f} "
            f"prior_best={np.mean([x['prior_best'] for x in rs]):.3f} "
            f"top1={np.mean([x['top1'] for x in rs]):.3f}{extra}"
        )

    print(f"=== {name} ===")
    print("  ALL       ", agg(res))
    for k in sorted({x["kind"] for x in res}):
        print(f"  {k:<10s}", agg([x for x in res if x["kind"] == k]))


if __name__ == "__main__":
    holdout_path = sys.argv[1]
    rows = [json.loads(l) for l in open(holdout_path) if l.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"holdout rows={len(rows)} dev={dev}")
    for ckpt in sys.argv[2:]:
        summarize(ckpt, evaluate(ckpt, rows, dev=dev))
