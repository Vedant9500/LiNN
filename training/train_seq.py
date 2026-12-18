#!/usr/bin/env python3
"""Sequential-history pilot trainer (twins: --history-moves 0 vs K>0).

Data: prep_seq.py npz arrays (boards/aux/best_idx/score_wp/hist). Loss is
deliberately simple and identical for both arms: hard CE on the rescorer best
move (4096 queen frame) + 0.5 * BCE(value, score_wp). Optimizer AdamW only
(no Muon split — twins must differ ONLY in history tokens).

Schedule: constant LR with cosine decay to 5% over the single epoch
(pawn-style one-pass), warmup 200 steps.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import PawnV3Config, PawnV3Transformer, save_v3_checkpoint, count_params  # noqa: E402
from train import ThermalGuard  # noqa: E402


def load_npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train.npz/heldout.npz")
    ap.add_argument("--history-moves", type=int, default=12,
                    help="K trailing-move tokens (0=none). Stored data has 12 slots; K>12 rejected")
    ap.add_argument("--history-mode", choices=["real", "constant"], default="real",
                    help="constant: every real slot replaced by placeholder a2a3 (capacity control)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-cfg", default="/mnt/games/lily_v5flash/runs/c-l8-ffn128/ema_final.pt")
    ap.add_argument("--positions", type=int, default=0, help="cap train rows (0=all)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=2000,
                    help="eval-compatible checkpoint + resume state every N steps (0=off)")
    ap.add_argument("--resume", default="",
                    help="resume from <out>.resume.pt written by --ckpt-every")
    args = ap.parse_args()
    if args.history_moves > 12:
        sys.exit(f"--history-moves {args.history_moves} > 12 stored slots; rejected")
    if args.history_moves == 0 and args.history_mode != "real":
        sys.exit("--history-mode requires --history-moves > 0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr = load_npz(os.path.join(args.data, "train.npz"))
    ho = load_npz(os.path.join(args.data, "heldout.npz"))
    n = len(tr["best_idx"])
    if args.positions:
        n = min(n, args.positions)
    print(f"train rows={n:,} heldout rows={len(ho['best_idx']):,} K={args.history_moves}", flush=True)

    ck = torch.load(args.base_cfg, map_location="cpu", weights_only=True)
    cfgd = {k: v for k, v in dict(ck["cfg"]).items()
            if k in PawnV3Config.__dataclass_fields__}
    cfgd["input_masks"] = "none"  # pilot simplification (both arms)
    cfgd["history_moves"] = args.history_moves
    cfg = PawnV3Config(**cfgd)
    model = PawnV3Transformer(cfg).to(dev)
    print(f"params={count_params(model):,} cfg_dim={cfg.dim} L={cfg.layers}", flush=True)
    if not args.no_compile and dev == "cuda":
        model = torch.compile(model)
        print("torch.compile on", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                              weight_decay=0.0, fused=(dev == "cuda"))
    steps_total = (n + args.batch - 1) // args.batch

    def raw_model():
        return model._orig_mod if hasattr(model, "_orig_mod") else model

    start_step = 0
    if args.resume:
        # Local file we wrote ourselves; optimizer state needs full unpickle.
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        if st["history_moves"] != args.history_moves or \
                st["history_mode"] != (args.history_mode if args.history_moves else "none"):
            sys.exit("resume state history setup != args; refusing to mix arms")
        raw_model().load_state_dict(st["sd"])
        opt.load_state_dict(st["opt"])
        start_step = int(st["step"])
        if not 0 < start_step < steps_total:
            sys.exit(f"resume step {start_step} out of range (total {steps_total})")
        print(f"resumed at step {start_step} from {args.resume}", flush=True)
        del st

    def save_periodic(completed):
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        ckpt = f"{args.out}.step{completed}.pt"
        # save_v3_checkpoint copies each tensor to CPU; live model stays on GPU.
        save_v3_checkpoint(raw_model(), ckpt + ".tmp",
                           extra={"pilot": "seq-history" if args.history_moves else "seq-nohist",
                                  "history_mode": args.history_mode if args.history_moves else "none",
                                  "train_rows": int(n), "step": completed})
        os.replace(ckpt + ".tmp", ckpt)
        resume = f"{args.out}.resume.pt"
        torch.save({"sd": {k: v.detach().cpu() for k, v in raw_model().state_dict().items()},
                    "opt": opt.state_dict(), "step": completed,
                    "history_moves": args.history_moves,
                    "history_mode": args.history_mode if args.history_moves else "none"},
                   resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        print(f"checkpoint step {completed}: {ckpt} (+resume)", flush=True)
    warmup = 200

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, steps_total - warmup)
        c = 0.5 * (1 + np.cos(np.pi * min(1.0, t)))
        return args.lr_min_frac * args.lr + (1 - args.lr_min_frac) * args.lr * c

    thermal = ThermalGuard()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    # Keep boards uint8 / hist int16 resident on GPU; cast per batch (an
    # int64 materialization of both at 10M rows would be ~8 GB — OOM on 8 GB).
    boards = torch.from_numpy(tr["boards"][:n]).to(dev)
    aux = torch.from_numpy(tr["aux"][:n].astype(np.int64)).to(dev)
    best = torch.from_numpy(tr["best_idx"][:n].astype(np.int64)).to(dev)
    swp = torch.from_numpy(tr["score_wp"][:n]).to(dev)
    def prep_hist(arr):
        h = arr[:, :args.history_moves]  # slots are recent-first; keep newest K
        if args.history_mode == "constant":
            valid = h[:, :, 0] != 64
            out = np.full(h.shape, 0, dtype=np.int16)
            out[:, :, 0] = 64; out[:, :, 1] = 64
            out[valid] = (8, 16, 0)  # constant placeholder a2a3, no promo
            h = out
        return torch.from_numpy(np.ascontiguousarray(h)).to(dev)

    hist_all = prep_hist(tr["hist"][:n]) if args.history_moves else None
    ho_boards = torch.from_numpy(ho["boards"]).to(dev)
    ho_aux = torch.from_numpy(ho["aux"].astype(np.int64)).to(dev)
    ho_best = torch.from_numpy(ho["best_idx"].astype(np.int64)).to(dev)
    ho_hist = prep_hist(ho["hist"]) if args.history_moves else None

    model.train()
    t0 = time.time()
    run_pol = run_val = 0.0
    for step in range(start_step, steps_total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = torch.from_numpy(order[step * args.batch:(step + 1) * args.batch]).to(dev)
        out = model(boards[idx].long(), aux[idx],
                    history=hist_all[idx].long() if hist_all is not None else None)
        pol = out["pol"][:, :4096]
        l_pol = F.cross_entropy(pol.float(), best[idx])
        l_val = F.binary_cross_entropy_with_logits(out["val"].float(), swp[idx])
        loss = l_pol + 0.5 * l_val
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        run_pol += float(l_pol.detach()); run_val += float(l_val.detach())
        thermal.check(step)
        if (step + 1) % 500 == 0:
            model.eval()
            with torch.no_grad():
                m = min(8192, len(ho_best))
                n_ok = 0
                for s0 in range(0, m, 1024):  # chunked: no 8192-row forward
                    sel = torch.arange(s0, min(m, s0 + 1024), device=dev)
                    o = model(ho_boards[sel].long(), ho_aux[sel],
                              history=ho_hist[sel].long() if ho_hist is not None else None)
                    n_ok += int((o["pol"][:, :4096].argmax(-1) == ho_best[sel]).sum())
                acc = torch.tensor(n_ok / m)
            model.train()
            el = time.time() - t0
            print(f"step {step+1}/{steps_total} pos={(step+1)*args.batch:,} "
                  f"pol={run_pol/500:.4f} val={run_val/500:.4f} "
                  f"ho_top1={float(acc):.4f} {((step+1)*args.batch)/el:.0f} pos/s "
                  f"junc={thermal.last_mem}C pauses={thermal.pause_events}", flush=True)
            run_pol = run_val = 0.0
            if args.ckpt_every and (step + 1) % args.ckpt_every == 0 \
                    and step + 1 < steps_total:
                save_periodic(step + 1)

    raw = raw_model()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_v3_checkpoint(raw.cpu(), args.out,
                       extra={"pilot": "seq-history" if args.history_moves else "seq-nohist",
                              "history_mode": args.history_mode if args.history_moves else "none",
                              "train_rows": int(n)})
    print(f"saved {args.out} pauses={thermal.pause_events} total_pause_s={thermal.pause_seconds:.0f}", flush=True)


if __name__ == "__main__":
    main()
