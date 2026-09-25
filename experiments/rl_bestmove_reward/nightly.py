#!/usr/bin/env python3
"""P3 nightly shadow driver + bf16 — rl_bestmove_reward (experiment-local).

Loop (CONTINUAL.md learner side): warm-start learner from champ anchor ->
attach LoRA-r8 (shadow.py) -> Fisher on replay sample (fp32) -> canary
pre-flight -> adapt on current + replay-keep-3 window with
  loss = task (train_nano weights: pol-CE + 0.5 WDL + 0.15 distill + 0.10 mat)
       + KL_BETA * factorized-KL(learner || anchor)
       + EWC(lam) over adapters
-> canary post-check -> merge + parity -> save adapter/merged/provenance.
Promotion stays R9-only (league.py); this driver never plays rated games.

Precision policy (measured 2026-09-23, Micro fwd+bwd: bf16 2.59x faster,
1.72x less mem, grad cosine-sim 0.9989 vs fp32):
  bf16 : forward + task/KL loss compute (torch.amp.autocast, CUDA only).
  fp32 : master weights (model stays fp32, autocast is compute-only),
         Fisher accumulation (squared grads underflow in bf16),
         KL math (log_softmax precision), EWC penalty, merge.
  No loss scaling (bf16 has fp32 range, unlike fp16). Export stays fp32
  LINN1 (Rust net.rs unchanged). CPU or --amp=off => pure fp32.

KL note: factorized proxy KL(from)+KL(to)+0.2*KL(promo) over full 64-grids
(train_nano gathers over legal lists; exact legal-list KL needs movegen per
batch — same optimum direction, deferred). WW-masked WDL + cp-masked
distill mirror train_nano.py:159-177 exactly (puzzles/distill rows: wdl0).

Usage:
  nightly.py --self-test                      (CPU synthetic, no data/GPU)
  nightly.py --data TR_PREFIX --anchor A.pt [--init L.pt] [--replay R..]
             [--epochs E --batch B --lr LR --lam LAM --kl-beta KB]
             [--amp bf16|off] [--steps S] [--out DIR] [--seed SEED]
  --steps caps training batches (smoke runs); --replay snapshots mirror
  league.py assemble_replay keep=3 (snapshot copy itself stays there).
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))  # read-only
sys.path.insert(0, HERE)  # shadow.py (experiment-local)
import shadow  # noqa: E402

KL_BETA, EWC_LAM, LR = 0.02, 3e3, 3e-4


class Stream:
    """Shuffled batch stream over dataset.py artifacts (planes stay mmap)."""

    def __init__(self, prefixes, batch=1024, seed=7):
        pls, lbs = [], []
        for p in prefixes:
            x = np.memmap(p + ".planes.mmap", dtype=np.uint8, mode="r")
            n = x.shape[0] // (104 * 8 * 8)
            pls.append(x.reshape(n, 104, 8, 8))
            lbs.append(np.load(p + ".labels.npz"))
        self.n = int(sum(len(z["F"]) for z in lbs))
        self.pl, self.lb, self.off = pls, lbs, \
            np.cumsum([0] + [len(z["F"]) for z in lbs])
        self.batch, self.rng = batch, np.random.default_rng(seed)

    def epoch_batches(self, cap=0):
        idx = self.rng.permutation(self.n)
        if cap:
            idx = idx[:cap * self.batch]
        for s in range(0, len(idx), self.batch):
            yield self.get(idx[s:s + self.batch])

    def get(self, idx):
        # Batched fancy-index per source (a per-row Python loop over the
        # memmap cost 3.0s/batch vs 0.33s batched — measured 2026-09-23).
        # Boolean-mask placement preserves the caller's row order.
        idx = np.asarray(idx)
        n = len(idx)
        xs = np.empty((n, 104, 8, 8), np.uint8)
        cols, hcp = {}, np.empty(n, bool)
        for s in range(len(self.pl)):
            m = (idx >= self.off[s]) & (idx < self.off[s + 1])
            if not m.any():
                continue
            local = idx[m] - self.off[s]
            xs[m] = np.array(self.pl[s][local])
            z = self.lb[s]
            for k in ("F", "T", "P", "W", "R", "C", "M", "WW"):
                arr = np.asarray(z[k][local])
                if k not in cols:
                    cols[k] = np.empty(n, arr.dtype)
                cols[k][m] = arr
            hcp[m] = z["C"][local] == z["C"][local]
        b = {"x": xs, "has_cp": hcp}
        b.update(cols)
        b["gidx"] = np.asarray(idx, dtype=np.int64)
        return b


def to_dev(b, dev):
    x = torch.from_numpy(b["x"]).to(dev, dtype=torch.float32)
    x[:, 101] /= 100.0  # plane-101 decode mirrors train_nano.py:146
    d = {"x": x}
    for k in ("F", "T", "P", "W"):
        d[k] = torch.from_numpy(b[k].astype(np.int64)).to(dev)
    for k in ("R", "M", "WW"):
        d[k] = torch.from_numpy(b[k].astype(np.float32)).to(dev)
    # MM rule (dataset.py:72): missing cp arrives as 0.0 + has_cp=False;
    # NaN must never reach tanh (NaN*0 mask = NaN, poisons the loss).
    d["C"] = torch.from_numpy(np.nan_to_num(b["C"]).astype(np.float32)
                              ).to(dev)
    d["has_cp"] = torch.from_numpy(b["has_cp"]).to(dev)
    d["gidx"] = torch.from_numpy(b["gidx"]).to(dev)
    return d


def task_loss(outs, d, micro, adv=None):
    """Supervised (adv=None, mirrors train_nano.py:159-177) or GRPO
    advantage-weighted policy: -(adv * logpi_played).mean() over the same
    factorized heads (from + to + 0.2*promo). Value heads stay supervised
    (R4 terminal truth); KL + EWC added by the caller in both modes."""
    f, t, p, wdl, vcp = outs[:5]
    mat = outs[5] if len(outs) > 5 else None
    if adv is None:
        lp = (torch.logsumexp(f, 1) - f.gather(1, d["F"][:, None]).squeeze(1)
              + torch.logsumexp(t, 1) - t.gather(1, d["T"][:, None]).squeeze(1)
              + 0.2 * F.cross_entropy(p, d["P"], reduction="none"))
        pol, pkey = lp.mean(), "pol"
    else:
        s = (f.log_softmax(1).gather(1, d["F"][:, None]).squeeze(1)
             + t.log_softmax(1).gather(1, d["T"][:, None]).squeeze(1)
             + 0.2 * p.log_softmax(1).gather(1, d["P"][:, None]).squeeze(1))
        pol, pkey = -(adv * s).mean(), "rl_pol"
    wden = d["WW"].sum().clamp_min(1.0)
    lw = 0.5 * (F.cross_entropy(wdl, d["W"], reduction="none")
                * d["WW"]).sum() / wden
    tgt = torch.tanh(d["C"] / 800.0)
    ld = 0.15 * (F.mse_loss(vcp, tgt, reduction="none")
                 * d["has_cp"].float()).sum() / d["has_cp"].float().sum(
                     ).clamp_min(1.0)
    lm = 0.0
    if micro and mat is not None:
        lm = 0.10 * F.mse_loss(mat, (d["M"] / 39.0)).mean()
    return pol + lw + ld + lm, \
        {pkey: float(pol.detach()), "wdl": float(lw.detach()),
         "dst": float(ld.detach()),
         "mat": float(lm.detach()) if micro else 0.0}


def factorized_kl(lo, ao):
    kl = 0.0
    for i, w in ((0, 1.0), (1, 1.0), (2, 0.2)):
        lq = torch.log_softmax(lo[i].float(), -1)
        lp = torch.log_softmax(ao[i].float(), -1)
        kl = kl + w * (lq.exp() * (lq - lp)).sum(-1).mean()
    return kl


def merge_parity(learner, merged_model, batches):
    """(maxdiff, argmax_agree) over probe batches. A merge CODE bug shows
    as large diffs or flipped argmax; fp32 eval-order rounding after real
    drift reaches ~1e-3 with argmax intact (measured 8.27e-04 GPU vs
    1.53e-05 CPU, agree 1.0 — 2026-09-23). Gate: agree==1.0 and
    maxdiff<1e-2 => merge sound (calibrated 0.0), else raw maxdiff."""
    md, ag, n = 0.0, 0.0, 0
    with torch.no_grad():
        for d in batches:
            la, ma = learner(d["x"])[:3], merged_model(d["x"])[:3]
            md = max(md, max((a.float() - b.float()).abs().max().item()
                             for a, b in zip(la, ma)))
            ag += np.mean([(a.argmax(-1) == b.argmax(-1)).float().mean()
                           .item() for a, b in zip(la, ma)])
            n += 1
    return md, ag / max(1, n)


def fisher_probe(learner, params, stream, dev, micro, k=8):
    """Empirical Fisher over adapter params from the FULL task loss, fp32
    (no autocast — squared grads underflow in bf16). Single-head CE would
    leave other heads' Fisher at 0 (canary coverage gate catches that)."""
    closures = []
    for b in stream.epoch_batches(cap=k):
        d = to_dev(b, dev)
        def loss_fn(d=d):
            outs = learner(d["x"])
            task, _ = task_loss(outs, d, micro)
            return task
        closures.append(loss_fn)
        if len(closures) >= k:
            break
    return shadow.accumulate_fisher(learner, params, closures)


def run(cfg):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] == "bf16" and dev == "cuda"
    if cfg["amp"] == "bf16" and dev != "cuda":
        print("nightly: bf16 needs CUDA, falling back to fp32", flush=True)
    from model_micro import Micro
    from model_nano import Nano
    arch = cfg.get("arch", "micro")
    mk = Micro if arch == "micro" else Nano
    anchor, learner = mk().to(dev), mk().to(dev)
    anchor.load_state_dict(torch.load(cfg["anchor"], map_location=dev,
                                      weights_only=True))
    if cfg.get("init"):
        learner.load_state_dict(torch.load(cfg["init"], map_location=dev,
                                           weights_only=True))
    else:
        learner.load_state_dict(torch.load(cfg["anchor"], map_location=dev,
                                           weights_only=True))
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    learner, params, adapter_anchor = shadow.attach_lora(
        learner, cfg.get("rank", 8))
    # Fisher lives on a frozen ANCHOR copy (EWC theory: curvature at the
    # task boundary), not the drifted learner. Matters once --init chains
    # iterations (iter1: identical; iter2+: learner starts drifted).
    fish_net = mk().to(dev)
    fish_net.load_state_dict(torch.load(cfg["anchor"], map_location=dev,
                                        weights_only=True))
    fish_net, fish_params, _ = shadow.attach_lora(
        fish_net, cfg.get("rank", 8))
    micro = arch == "micro"
    prefixes = [cfg["data"]] + cfg.get("replay", [])
    stream = Stream(prefixes, cfg.get("batch", 1024), cfg.get("seed", 7))
    wts = None
    if cfg.get("adv_weights"):
        wts = np.loadtxt(cfg["adv_weights"], dtype=np.float32)
        assert len(wts) == stream.n, \
            f"weights {len(wts)} != rows {stream.n} (order drift?)"
        print(f"nightly: RL mode, adv weights mean="
              f"{wts.mean():.4f} std={wts.std():.4f}", flush=True)
    print(f"nightly: rows={stream.n} device={dev} "
          f"amp={'bf16' if amp else 'fp32'}", flush=True)
    fisher = fisher_probe(fish_net, fish_params, stream, dev, micro)
    # Coverage is KEY-level over the B/up side: at zero-init, grads flow
    # through B=0, so A-side Fisher is EXACTLY 0 by construction (not a
    # bug). Each B-key must show SOME support where its training signal
    # exists — except v_cp on cp-less data (distill masked => structurally
    # zero, e.g. pre-rescore rollout rows). Elementwise fractions mislead:
    # a trained net can hold 84% dead value units (v_fc1.B 40/256 on G3
    # data — consistent with the known value-blindness) while every head
    # still receives signal. A from-only probe fails here (5 of 6 B-keys
    # at exactly 0).
    probe = to_dev(next(stream.epoch_batches(cap=1)), dev)
    need_cp = bool(probe["has_cp"].any())
    per_key, missing = {}, []
    for k, v in fisher.items():
        if ".B" not in k and "up." not in k:
            continue
        f = float((v > 0).float().mean().item())
        per_key[k] = round(f, 4)
        if f == 0.0 and (need_cp or "v_cp" not in k):
            missing.append(k)
    print(f"fisher key coverage: {per_key} "
          f"{'missing=' + str(missing) if missing else 'all-required-covered'}",
          flush=True)
    cov = 0.0 if missing else 1.0
    # canary pre-flight with MEASURED initial KL (zero only when
    # --init == anchor; chained iterations start drifted).
    d0 = to_dev(next(stream.epoch_batches(cap=1)), dev)
    with torch.no_grad():
        kl0 = float(factorized_kl(learner(d0["x"]), anchor(d0["x"])))
    go, checks, adv = shadow.canary_report(kl0, cov, 0.0, 0.0,
                                            cov_thresh=0.5)
    print(f"canary pre: {checks} -> {adv}", flush=True)
    opt = torch.optim.AdamW([p for _, p in params], lr=cfg.get("lr", LR),
                            weight_decay=1e-4)
    lam, kb = cfg.get("lam", EWC_LAM), cfg.get("kl_beta", KL_BETA)
    hist, step = [], 0
    import contextlib
    import torch.amp as tamp
    for ep in range(cfg.get("epochs", 1)):
        for b in stream.epoch_batches(cap=cfg.get("steps", 0)):
            d = to_dev(b, dev)
            opt.zero_grad(set_to_none=True)
            ctx = tamp.autocast("cuda", dtype=torch.bfloat16) if amp \
                else contextlib.nullcontext()
            with ctx, torch.no_grad():
                aouts = anchor(d["x"])
            with ctx:
                louts = learner(d["x"])
                adv = torch.from_numpy(wts[d["gidx"].cpu().numpy()]).to(
                    dev) if wts is not None else None
                task, comp = task_loss(louts, d, micro, adv)
                kl = kb * factorized_kl(louts, aouts)
                loss = task + kl
            ewc = lam * 0.0
            if lam > 0:
                st = shadow._adapter_state(learner)
                ewc = shadow.ewc_penalty(st, adapter_anchor, fisher, lam)
                loss = loss + ewc
            loss.backward()
            opt.step()
            klv = float(kl.detach())
            hist.append({"ep": ep, "step": step, **{k: round(v, 4) for
                                                    k, v in comp.items()},
                         "kl": round(klv, 4),
                         "ewc": round(float(ewc.detach()), 4),
                         "loss": round(float(loss.detach()), 4)})
            step += 1
            if step % 50 == 0:
                print(f"  ep{ep} step{step}: " +
                      " ".join(f"{k}={v}" for k, v in hist[-1].items()
                               if k not in ("ep", "step")), flush=True)
    # Cumulative champ guard (CONTINUAL): step-KL gates the trust region
    # (chained, TRPO-style); champ-KL is reported alongside so multi-step
    # drift from birth can't hide behind per-step anchoring (grpo-2 lesson).
    kl_champ = None
    if cfg.get("anchor_champ"):
        from model_micro import Micro as _Mk2
        champ_cls = _Mk2 if arch == "micro" else __import__(
            "model_nano", fromlist=["Nano"]).Nano
        champ = champ_cls().to(dev)
        champ.load_state_dict(torch.load(cfg["anchor_champ"],
                                         map_location=dev, weights_only=True))
        champ.eval()
        for pp in champ.parameters():
            pp.requires_grad_(False)
        with torch.no_grad():
            kl_champ = float(factorized_kl(learner(d["x"]), champ(d["x"])))
        print(f"champ-drift kl={kl_champ:.4f} "
              f"{'(WATCH: >0.2)' if kl_champ > 0.2 else '(ok)'}", flush=True)
    # canary post + merge parity over probe batches.
    probes = []
    for b in stream.epoch_batches(cap=2):
        probes.append(to_dev(b, dev))
        if len(probes) >= 2:
            break
    d = probes[0]
    with torch.no_grad():
        klv = float(factorized_kl(learner(d["x"]), anchor(d["x"])))
        merged = shadow.merge_lora(learner)
        m2 = mk().to(dev)
        m2.load_state_dict(merged, strict=True)
        md_raw, agree = merge_parity(learner, m2, probes)
    md = 0.0 if (agree == 1.0 and md_raw < 1e-2) else md_raw
    go, checks, adv = shadow.canary_report(
        klv, cov, md, hist[-1]["ewc"] if hist else 0.0, cov_thresh=0.5)
    print(f"canary post: kl={klv:.4f} merge={md:.2e} {checks} -> {adv}",
          flush=True)
    os.makedirs(cfg["out"], exist_ok=True)
    torch.save({k: v.cpu() for k, v in
                shadow._adapter_state(learner).items()},
               os.path.join(cfg["out"], "adapter.pt"))
    torch.save({k: v.cpu() for k, v in merged.items()},
               os.path.join(cfg["out"], "merged.pt"))
    prov = {"cfg": {k: v for k, v in cfg.items()},
            "rows": stream.n, "device": dev,
            "amp": "bf16" if amp else "fp32",
            "anchor": cfg["anchor"], "fisher_cov": round(cov, 4),
            "kl_final": round(klv, 4),
            "kl_champ": round(kl_champ, 4) if kl_champ is not None else None,
            "merge_diff": md,
            "merge_raw": md_raw, "merge_agree": agree,
            "canary": adv, "hist": hist}
    with open(os.path.join(cfg["out"], "provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(f"nightly done: {step} steps -> {cfg['out']}", flush=True)
    return prov


def self_test():
    torch.manual_seed(11)
    from model_nano import Nano
    # synthetic dataset.py-shaped artifacts (uint8 planes + labels npz).
    N, pre = 256, "/tmp/nightly_test_tr"
    x = np.random.randint(0, 2, (N, 104, 8, 8)).astype(np.uint8)
    x.reshape(N, -1).tofile(pre + ".planes.mmap")
    F = np.random.randint(0, 64, N).astype(np.uint8)
    T = np.random.randint(0, 64, N).astype(np.uint8)
    P = np.random.randint(0, 5, N).astype(np.uint8)
    W = np.random.randint(0, 3, N).astype(np.uint8)
    np.savez_compressed(pre + ".labels.npz", F=F, T=T, P=P, W=W,
                        R=np.full(N, 0.5, np.float32),
                        C=np.full(N, np.nan, np.float32),
                        M=np.zeros(N, np.float32),
                        WW=np.ones(N, np.float32),
                        G=np.arange(N, dtype=np.uint64))
    a = Nano()
    torch.save(a.state_dict(), "/tmp/nightly_test_anchor.pt")
    st = Stream([pre], batch=32, seed=11)
    assert st.n == N, st.n
    b = st.get(np.arange(64))
    assert (b["x"] == x[:64]).all() and (b["F"] == F[:64]).all() \
        and (b["T"] == T[:64]).all() and (b["P"] == P[:64]).all() \
        and (b["W"] == W[:64]).all(), "Stream.get scrambles rows"
    # multi-source order: shuffled global indices map to right sources.
    b2 = st.get(np.array([200, 5, 130, 5]))
    assert (b2["x"][0] == x[200]).all() and (b2["x"][1] == x[5]).all() \
        and (b2["F"][2] == F[130]), "Stream.get mis-indexes"
    prov = run({"data": pre, "anchor": "/tmp/nightly_test_anchor.pt",
                "arch": "nano", "epochs": 1, "steps": 5, "batch": 32,
                "lr": 1e-3, "lam": 1e3, "kl_beta": 0.02, "amp": "off",
                "anchor_champ": "/tmp/nightly_test_anchor.pt",
                "out": "/tmp/nightly_test_out", "seed": 11})
    assert len(prov["hist"]) == 5, len(prov["hist"])
    assert all(math.isfinite(h["loss"]) and h["kl"] >= 0
               and h["ewc"] >= 0 for h in prov["hist"]), prov["hist"]
    ad = torch.load("/tmp/nightly_test_out/adapter.pt", weights_only=True)
    assert sum(v.numel() for v in ad.values()) == 2906, \
        sum(v.numel() for v in ad.values())  # Nano LoRA-r8 heads only
    assert os.path.exists("/tmp/nightly_test_out/adapter.pt")
    assert os.path.exists("/tmp/nightly_test_out/merged.pt")
    assert os.path.exists("/tmp/nightly_test_out/provenance.json")
    # bf16-on-CPU must fall back, never crash.
    prov2 = run({"data": pre, "anchor": "/tmp/nightly_test_anchor.pt",
                 "arch": "nano", "epochs": 1, "steps": 2, "batch": 32,
                 "amp": "bf16", "out": "/tmp/nightly_test_out2", "seed": 11})
    assert prov2["amp"] == ("bf16" if torch.cuda.is_available()
                            else "fp32")
    assert len(prov2["hist"]) == 2
    # RL branch: random centered advantages replace policy CE.
    rng = np.random.default_rng(3)
    w = rng.normal(0, 1, N).astype(np.float32)
    w -= w.mean()
    np.savetxt("/tmp/nightly_test_adv.txt", w)
    prov3 = run({"data": pre, "anchor": "/tmp/nightly_test_anchor.pt",
                 "arch": "nano", "epochs": 1, "steps": 2, "batch": 32,
                 "amp": "off", "adv_weights": "/tmp/nightly_test_adv.txt",
                 "out": "/tmp/nightly_test_out3", "seed": 11})
    assert all("rl_pol" in h and math.isfinite(h["rl_pol"]) for h in
               prov3["hist"]), prov3["hist"]
    assert all("wdl" in h for h in prov3["hist"])  # value stays supervised
    print("SELF-TEST PASS: 5-step loop finite, KL/EWC>=0, "
          "artifacts+provenance written, amp fallback OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        sys.exit(0)
    a = dict(e.lstrip("-").split("=", 1) for e in sys.argv[1:]
               if e.startswith("--"))
    if "data" not in a or "anchor" not in a or "out" not in a:
        sys.exit("usage: nightly.py --data=PREFIX --anchor=A.pt --out=DIR "
                 "[--init=L.pt --replay=R.. --arch=micro --epochs=1 "
                 "--batch=1024 --lr=3e-4 --lam=3000 --kl-beta=0.02 "
                 "--amp=bf16|off --steps=S --seed=7 "
                 "--adv-weights=W.txt --anchor-champ=C.pt] | --self-test")
    reps = a.get("replay", "")
    run({"data": a["data"], "anchor": a["anchor"], "init": a.get("init"),
         "replay": [r for r in reps.split(",") if r],
         "arch": a.get("arch", "micro"), "epochs": int(a.get("epochs", 1)),
         "batch": int(a.get("batch", 1024)), "lr": float(a.get("lr", LR)),
         "lam": float(a.get("lam", EWC_LAM)),
         "kl_beta": float(a.get("kl_beta", KL_BETA)),
         "amp": a.get("amp", "bf16"), "steps": int(a.get("steps", 0)),
         "adv_weights": a.get("adv-weights"),
         "anchor_champ": a.get("anchor-champ"),
         "out": a["out"], "seed": int(a.get("seed", 7))})