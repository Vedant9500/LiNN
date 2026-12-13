#!/usr/bin/env python3
"""Held-out action-value accuracy on grouped ChessBench TEST bag shards.

Loads a checkpoint, runs REC_DT_V2 rows (cartesian per-position labels),
and reports: dueling-Q argmax == best-move accuracy, policy argmax accuracy,
and mean |wp_hat - wp_true| for both dueling Q (best move) and v_sf value.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loss_v3 import LossHelperTables, REC_DT_V2, scores_to_s_and_wdl, material_from_boards, q_idx_to_policy_slot
from model_v3 import load_v3_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="/mnt/games/lily_v4flash/shards-cbtest-val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_v3_checkpoint(args.ckpt, device=dev)
    tables = LossHelperTables(dev, model.cfg.n_hl_bins, model.cfg.hl_sigma_bins)

    files = sorted(glob.glob(os.path.join(args.data, "train_*.bin"))) or \
        sorted(glob.glob(os.path.join(args.data, "val.bin")))
    rows = []
    for f in files:
        mm = np.memmap(f, dtype=REC_DT_V2, mode="r")
        rows.append(mm)
    all_rows = np.concatenate([np.asarray(r) for r in rows], axis=0) if len(rows) > 1 else np.asarray(rows[0])
    if args.limit > 0:
        all_rows = all_rows[: args.limit]
    print(f"eval_q: {len(all_rows):,} rows from {args.data}")

    q_top1 = pol_top1 = n = 0
    q_wp_err = v_wp_err = 0.0
    with torch.no_grad():
        for s in range(0, len(all_rows), args.batch):
            chunk = all_rows[s: s + args.batch]
            raw = torch.from_numpy(np.ascontiguousarray(chunk).view(np.uint8).reshape(-1, 160)).to(dev)
            boards = raw[:, 0:64].long()
            aux = raw[:, 150:152].long()
            q_idx = raw[:, 96:120].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            q_cp = raw[:, 120:144].contiguous().view(torch.int16).to(torch.int32)
            v_cp = raw[:, 144:146].contiguous().view(torch.int16).squeeze(1).to(torch.int32)
            num_scored = raw[:, 157].int()
            out = model(boards, aux, return_aux=False, q_idx=q_idx)
            material = material_from_boards(boards, tables.mat_weights)
            _, _, _, _, wp_q = scores_to_s_and_wdl(q_cp, material)
            _, _, _, _, wp_v = scores_to_s_and_wdl(v_cp, material)
            slots = torch.arange(12, device=dev).unsqueeze(0)
            scored = slots < num_scored.unsqueeze(1)
            # best scored move per label / prediction (mask unscored with -inf)
            lab = wp_q.masked_fill(~scored, -1e9)
            best_lab = lab.argmax(1)
            q_pred = out["q_logits"].masked_fill(~scored, -1e9)
            q_top1 += int((q_pred.argmax(1) == best_lab).sum())
            pol_slots = q_idx_to_policy_slot(q_idx.masked_fill(q_idx == 65535, 0)).long()
            # policy top1: global 4288-argmax equals the label-best move's slot
            pol_best_global = out["pol"].argmax(1)
            pol_top1 += int((pol_best_global == pol_slots.gather(1, best_lab.unsqueeze(1)).squeeze(1)).sum())
            q_wp_best = torch.sigmoid(q_pred.gather(1, best_lab.unsqueeze(1)).squeeze(1))
            q_wp_err += float((q_wp_best - wp_q.gather(1, best_lab.unsqueeze(1)).squeeze(1)).abs().sum())
            v_wp_err += float((out["wp_sf_hat"] - wp_v).abs().sum())
            n += len(chunk)
    print(f"rows={n:,} duelingQ_top1={q_top1 / n * 100:.2f}% policy_top1={pol_top1 / n * 100:.2f}% "
          f"Q_wp_MAE={q_wp_err / n:.4f} Vsf_wp_MAE={v_wp_err / n:.4f}")


if __name__ == "__main__":
    main()
