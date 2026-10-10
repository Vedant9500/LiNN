# S1 — calibrated candidate decision model

## Decision-model mapping (Jev/Laya/SemIf pattern)
- Non-autoregressive, single forward pass. Our Nano/Micro (`training/model_nano.py`, `training/model_micro.py`) already qualify: board in, decisions out, no token loop.
- `choice` = best move among legals (factorized from/to+promo head, gather over legal list, guarded by cozy-chess).
- `noul` per candidate = "within 50cp of SF best?" (derive from calibrated policy mass; no new head in v1).
- `score` = cp/WDL value head (exists, currently blind — S2 dependency, not S1 gate).
- Latency budget unchanged: <10ms CPU, <15MB (`README.md` hard constraints).

## Why current S1 fails as a decision model
- Trained on hard played moves + exploration noise (temp/Dirichlet/prelude) + ent-coef 0.01 → diffuse, uncalibrated. Evidence: startpos delta 0.988→0.16, WAC 239→55, val top1 35-44% flat (HANDOVER G1-G3).
- Decision models live/die on calibration; ours never had it (no temp scaling, top1-exact metric understates: d4 move in d10 top-3 70% per `sf-chain-distill/README.md`).

## S1 v1 spec (frozen before code)
- Input: same 104 planes, no arch change (Nano 0.5M first, Micro if val flats while train climbs per RESEARCH rule).
- Target: dense SF MultiPV soft distribution, softmax(cp/200), top-3/5 + cp + PV chain. Reuse `experiments/sf-chain-distill/query_sf.py` + chains corpus (5.16M lichS0 rows already converted).
- Loss: `(1-b)*CE(hard) + b*T²*KL(soft)`, b~0.7; keep hard to avoid inheriting teacher blind spots. Temp sweep cp/100/200/400 (cheap, informs all runs).
- Metrics (gates, not top1-only): top1-agree + top3-hit + policy KL + mass-on-best. Calibration: temp-scale on FEN-disjoint val, report ECE.
- Data rules: FEN-disjoint splits only (mirror leakage lesson), stratify opening/mid/end, cap pos/game, dedup. Single-PV rows → value-only, not dropped.
- Export: existing `export_nano.py` → Rust `src/net.rs`; latency bench before any arch talk.

## Out of scope (S2/memory)
- Reject rule, rescore quota, quiescence, explicit chunk store — separate docs.

## First build (proposed)
1. `s1_train.py` thin wrapper over `train_depth.py` aware-mixed + cond head off: d10-rows-only vs mixed ablation on 344k subset (answers "drop FiLM?" open Q).
2. Temp sweep + top3/KL/ECE metrics.
3. Best-val ship → `out/s1-nano.pt` → Rust latency + WAC@0 (searchless) gate.
