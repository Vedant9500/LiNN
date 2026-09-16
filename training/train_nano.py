#!/usr/bin/env python3
"""Train Nano on preprocessed policy data (see dataset.py).

Loss = policy-CE (factorized CE over full 64 grid + 0.2*promo CE)
     + 0.5 * WDL-CE (stm result, x wdl-weight: 0 for puzzle rows)
     + 0.15 * MSE(v_cp, tanh(cp_stm/800)) + 0.10 * MSE(mat, M/39, Micro only).
Policy target is the MCTS visit distribution (R5b AZ pi, soft CE over the
logged candidates) wherever the row carries PI=; rows without PI (puzzles,
legacy npz) fall back to the played move (hard CE). pfrac logs the mix.
Policy denominator runs over ALL 64 squares (not legal-only): same surrogate
as Lc0's flat-1858 CE, doubles as dense legality signal. Inference always
gathers over the legal list (guarded), identical train/infer mismatch to Lc0.

Export for Rust (Phase 1C): state_dict tensors are plain f32 NCHW/Linear —
`python3 -c "torch.save({k: v.cpu() for k,v in sd.items()}, 'nano.pt')"` and
the Rust loader reads (shape, raw LE f32) per named tensor. No BN/LN means
exact bit-reproducible port (only op needed: conv2d-biasless + ReLU + SE).

Usage: python3 train_nano.py PREFIX [--epochs 10 --batch 1024 --lr 3e-3 --out nets/nano --workers 2 --arch nano|micro --val-prefix VAL]
  --val-prefix VAL: separate game-disjoint val encode (split_games.py output,
  the R10 league path). Without it: legacy random split (inflated val).
  --init-from CKPT.pt: warm start from these weights (AZ continuous training)
  instead of random init. League retrain always passes the member's current
  checkpoint; arch mismatch fails loudly (strict load).
"""
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from model_nano import Nano
from model_micro import Micro
from dataset import PI_K

class MM(Dataset):
    def __init__(self, prefix):
        self.x = np.memmap(prefix + ".planes.mmap", dtype=np.uint8, mode="r")
        n = self.x.shape[0] // (104 * 8 * 8)
        self.x = self.x.reshape(n, 104, 8, 8)
        self.n = n
        z = np.load(prefix + ".labels.npz")
        for k in ("F", "T", "P", "W", "R", "C"):
            setattr(self, k, z[k])
        # Additive v2 keys (old npz predate them): M=0 placeholder, WW=1.
        self.M = z["M"] if "M" in z else np.zeros(len(self.F), np.float32)
        self.WW = z["WW"] if "WW" in z else np.ones(len(self.F), np.float32)
        # Game ids for provenance only (disjointness is enforced at the text
        # stage by split_games.py; see --val-prefix). 0 = untagged legacy.
        self.G = z["G"] if "G" in z else np.zeros(len(self.F), np.uint64)
        # R5b soft targets (old npz predate them): no-PI rows train hard.
        n = len(self.F)
        self.PIF = z["PIF"] if "PIF" in z else np.full((n, PI_K), 255, np.uint8)
        self.PIT = z["PIT"] if "PIT" in z else np.full((n, PI_K), 255, np.uint8)
        self.PIP = z["PIP"] if "PIP" in z else np.full((n, PI_K), 255, np.uint8)
        self.PIW = z["PIW"] if "PIW" in z else np.zeros((n, PI_K), np.float32)
        self.has_PI = "PIW" in z
        self.has_M = "M" in z
        assert len(self.F) == n, (len(self.F), n)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # Keep uint8 on the host (4x smaller prefetch buffers); the training
        # loop upcasts to float32 on-GPU. Plane 101 decode (/100) happens
        # after upcast — see main().
        # Copy off the read-only memmap view (torch rejects non-writable
        # numpy); 6.6 KB/row memcpy is noise next to the forward pass.
        x = torch.from_numpy(np.array(self.x[i]))
        has_cp = bool(self.C[i] == self.C[i])
        # gather()/CE need int64 indices — npz stores uint8, so cast via int.
        return (x, int(self.F[i]), int(self.T[i]), int(self.P[i]),
                int(self.W[i]), float(self.R[i]),
                float(self.C[i] if has_cp else 0.0), has_cp,
                float(self.M[i]), float(self.WW[i]),
                self.PIF[i], self.PIT[i], self.PIP[i], self.PIW[i])


def args():
    a = {"epochs": 10, "batch": 1024, "lr": 3e-3, "out": "nets/nano-proof",
         "workers": 2, "arch": "nano", "save_every": 0, "val_prefix": "",
         "ent_coef": 0.0, "init_from": ""}
    for t in sys.argv[2:]:
        if t.startswith("--"):
            k, v = t[2:].split("=")
            k = k.replace("-", "_")  # --save-every hits save_every
            a[k] = type(a.get(k, ""))(v) if k in a else v
    return a


def main():
    prefix = sys.argv[1]
    a = args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = MM(prefix)
    if a["val_prefix"]:
        # R10 league path: val comes from a SEPARATE encode of game-disjoint
        # text (split_games.py). No random split, no mirror leakage.
        va = MM(a["val_prefix"])
        tr = ds
        n_val = len(va)
        print(f"val-prefix {a['val_prefix']}: {n_val} rows, "
              f"games={len(set(va.G.tolist()))} (disjoint by construction)", flush=True)
    else:
        # Legacy path (supervised proofs): random split INFLATES val when
        # mirror pairs straddle it (2c 91.5% lesson) — never promote on it.
        n_val = max(1024, len(ds) // 10)
        print("WARNING: random val split (no --val-prefix) — val INFLATED by "
              "mirror/transposition leakage; H2H+tactics gate, never loss", flush=True)
        tr, va = random_split(ds, [len(ds) - n_val, n_val],
                              torch.Generator().manual_seed(12345))
    tl = DataLoader(tr, batch_size=a["batch"], shuffle=True,
                    num_workers=a["workers"], pin_memory=True, drop_last=True)
    vl = DataLoader(va, batch_size=min(2048, a["batch"] * 2),
                    num_workers=a["workers"], pin_memory=True)
    m = (Micro() if a["arch"] == "micro" else Nano()).to(dev)
    init = a.get("init_from", "")
    if init:
        sd = torch.load(init, map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=False)
        # Strict in effect: any shape/name mismatch must fail loudly (a
        # nano checkpoint into a micro net would silently half-load).
        msd = m.state_dict()
        bad = [k for k in sd if k not in msd or msd[k].shape != sd[k].shape]
        assert not bad and len(sd) == len(msd), f"init-from arch mismatch: {bad[:5]}"
        print(f"init-from {init} (warm start, {len(sd)} tensors)", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(tl) * a["epochs"])
    print(f"train {len(tr)} val {n_val} dev={dev} params={sum(p.numel() for p in m.parameters())}", flush=True)
    # Ship best-val, not last: val top1 peaked ep1 then slid 40.5->35.7% on
    # m1-G2 while train kept improving (overfit to train lines). The final
    # artifact is the best-val epoch; the last epoch is kept as -last.pt
    # for provenance. Val top1 is argmax-based; H2H+tactics still gate.
    best_acc, best_ep, best_sd = -1.0, 0, None
    for ep in range(a["epochs"]):
        m.train()
        t0 = time.time()
        tot = pol = wdl = dsl = mtl = enm = 0.0
        pim = phm = pfrac = 0.0
        nb = 0
        for x, f, t, p, w, r, c, hcp, ml, ww, pif, pit, pip, piw in tl:
            # Host batches arrive uint8 (see MM); upcast on-GPU after the
            # plane-101 decode so host prefetch stays 4x smaller.
            x = x.to(dev, dtype=torch.float32, non_blocking=True)
            x[:, 101] /= 100.0
            f, t, p, w = f.to(dev), t.to(dev), p.to(dev), w.to(dev)
            c, hcp = c.to(dev), hcp.to(dev)
            ml, ww = ml.to(dev), ww.to(dev)
            pif = pif.to(dev, dtype=torch.long)
            pit = pit.to(dev, dtype=torch.long)
            pip = pip.to(dev, dtype=torch.long)
            piw = piw.to(dev)
            outs = m(x)
            F_, T_, P_, W_, V_ = outs[:5]
            mat = outs[5] if len(outs) > 5 else None
            lp = (torch.logsumexp(F_, 1) - F_.gather(1, f[:, None]).squeeze(1)
                  + torch.logsumexp(T_, 1) - T_.gather(1, t[:, None]).squeeze(1)
                  + 0.2 * F.cross_entropy(P_, p, reduction="none"))
            # R5b AZ pi target: rows carrying a visit distribution distill
            # the full search (soft CE over candidates); rows without PI
            # (puzzles, legacy npz) train on the played move (hard CE).
            # piw is pre-normalized with 0 pads; 255 pads are masked.
            logf, logt, logpp = F_.log_softmax(1), T_.log_softmax(1), P_.log_softmax(1)
            pmask = (pif != 255).float()
            cand = (logf.gather(1, pif.clamp(0, 63)) + logt.gather(1, pit.clamp(0, 63))
                    + 0.2 * logpp.gather(1, pip.clamp(0, 4))) * pmask
            soft = -(cand * piw).sum(1) / piw.sum(1).clamp_min(1e-6)
            has_pi = piw.sum(1) > 0
            lp = torch.where(has_pi, soft, lp)
            # Puzzle rows (ww=0) train policy only — game results stay pure.
            lw = F.cross_entropy(W_, w, reduction="none")
            wden = ww.sum().clamp_min(1.0)
            tgt = torch.tanh(c / 800.0)
            ld = F.mse_loss(V_, tgt, reduction="none") * hcp.float()
            denom = hcp.float().sum().clamp_min(1.0)
            loss = lp.mean() + 0.5 * (lw * ww).sum() / wden + 0.15 * (ld.sum() / denom)
            # Anti-collapse (G1 lesson: micro-g2 policy went near-delta,
            # P(1.g3)=0.988, killing all opening variety): entropy bonus
            # over the from/to heads keeps the policy spread. 0 = off.
            ec = float(a.get("ent_coef", 0.0) or 0.0)
            if ec > 0.0:
                ent = (-(F_.softmax(1) * F_.log_softmax(1)).sum(1)
                       - (T_.softmax(1) * T_.log_softmax(1)).sum(1))
                loss = loss - ec * ent.mean()
            else:
                ent = torch.zeros((), device=dev)
            if mat is not None:
                lm = F.mse_loss(mat, ml / 39.0, reduction="none")
                loss = loss + 0.10 * lm.mean()
            else:
                lm = torch.zeros((), device=dev)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item(); pol += lp.mean().item()
            enm += ent.mean().item()
            pim += soft[has_pi].mean().item() if has_pi.any() else 0.0
            phm += lp[~has_pi].mean().item() if (~has_pi).any() else 0.0
            pfrac += has_pi.float().mean().item()
            wdl += ((lw * ww).sum() / wden).item(); dsl += (ld.sum() / denom).item()
            mtl += lm.mean().item()
            nb += 1
        # val
        m.eval()
        acc = wacc = sgn = cpmae = nv = ncp = nww = 0
        matmae = 0.0
        with torch.no_grad():
            for x, f, t, p, w, r, c, hcp, ml, ww, *_ in vl:
                x = x.to(dev, dtype=torch.float32, non_blocking=True)
                x[:, 101] /= 100.0
                outs = m(x)
                F_, T_, P_, W_, V_ = outs[:5]
                Vm = outs[5] if len(outs) > 5 else None
                acc += ((F_.argmax(1).cpu() == f) & (T_.argmax(1).cpu() == t)).sum().item()
                # WDL acc over game rows only (puzzle ww=0 would inflate it:
                # their synthetic 1.0 is never trained, never scored).
                wm = ww.cpu()
                if wm.any():
                    wacc += (((W_.argmax(1).cpu() == w) * wm).sum().item())
                    nww += int(wm.sum().item())
                if Vm is not None and ds.has_M:
                    matmae += ((Vm.cpu() - ml / 39.0).abs().sum().item())
                tgt = torch.tanh(c / 800.0)
                # Distill metrics only over rows that HAVE cp (3-col elite
                # rows carry NaN->0 placeholder; scoring them would pollute
                # the metric). ncp guards the zero-cp edge case.
                msk = hcp.cpu()
                if msk.any():
                    d = (V_.cpu() - tgt).abs() * msk.float()
                    cpmae += d.sum().item()
                    sgn += ((((V_.cpu() > 0) == (tgt > 0)) * msk).sum().item())
                    ncp += int(msk.sum().item())
                nv += len(x)
        dt = time.time() - t0
        cpm = cpmae / max(1, ncp) * 800
        sgnm = sgn / max(1, ncp) * 100
        waccm = wacc / max(1, nww) * 100
        matm = f" matMAE~{matmae/nv*39:.2f}" if ds.has_M and a["arch"] == "micro" else ""
        cur_acc = acc / max(1, nv) * 100
        if cur_acc > best_acc:
            best_acc = cur_acc
            best_ep = ep + 1
            best_sd = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        print(f"ep{ep+1}/{a['epochs']} loss={tot/nb:.4f} (pol={pol/nb:.3f} wdl={wdl/nb:.3f} dst={dsl/nb:.4f} mat={mtl/nb:.4f} ent={enm/nb:.2f} soft={pim/nb:.3f} hard={phm/nb:.3f} pfrac={pfrac/nb:.2f}) "
              f"val: top1={acc/nv*100:.1f}% wdl={waccm:.1f}% cpmAE~{cpm:.0f} sign={sgnm:.1f}%{matm} "
              f"{dt:.0f}s lr={sched.get_last_lr()[0]:.2e}"
              + (" BEST" if best_ep == ep + 1 else ""), flush=True)
        se = int(a["save_every"])
        if se > 0 and (ep + 1) % se == 0:
            torch.save(m.state_dict(), a["out"] + f"-ep{ep+1}.pt")
            print(f"checkpoint {a['out']}-ep{ep+1}.pt", flush=True)
    last_sd = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    if best_sd is not None:
        m.load_state_dict(best_sd)
    torch.save(m.state_dict(), a["out"] + ".pt")
    print(f"saved {a['out']}.pt (best-val ep{best_ep} top1={best_acc:.1f}%)", flush=True)
    torch.save(last_sd, a["out"] + "-last.pt")


if __name__ == "__main__":
    main()
