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

## Ship v2 (2026-10-11): tol15 + RankNet-0.3
Recipe: mixed full-volume (172k) + PI temp 200 + 1 hard + 1 random +
candidate-CE + **tol-cp 15** (positives within 15cp of best share best's mass)
+ **RankNet-0.3** (logistic ordering on confident pairs only, `s1_probe.py`
local loop, shared files untouched; CPC triple rides encode_hard).
File: `out/s1-mixed-t200-neg2-h1r1-tol15-tol15full-rk0.3.pt` (3ep).
- Chains (n=18258, hard): 41.1/67.0/72.0/77.5/neg 11.3/tau 0.176 vs v1-ship
  ext7 40.1/77.2/11.3/0.170 — exact +1.0 (sig), t@50 +0.3, at 3ep vs 10ep.
- WAC: S1 34 / audit+guard 38 (v1: 38/44 — within noise, n=300); coverage
  @8/@16 BETTER (37.3/53.7 vs 36.0/51.7) — S1's contract (audit window) holds.
- ECE 0.038 (v1 ~0.01); T=1.085 available but ranking-invariant — unscaled.
- ext7 (+7ep) kept as chains-specialist ONLY (42.3/78.1/10.7/0.191) — NOT
  shipped: WAC collapses to 29/31. More epochs on quiet chains overfit away
  tactics (same lesson as puzzle-mix: optimize one distribution, pay on the
  other). tol15 alone (no rank) also costs WAC (27) — RankNet recovers it (34).
- RankNet at 30k paid distractor-rejection for ordering (neg +2.3); at 172k
  the trade dissolved (t@50 net positive) — same curve hard negs traced.
- `nets/ship-s1.bin` = v2 file; Rust parity 300/300 semantic (one row differs
  only in castle UCI encoding e1a1/e1c1 — same move).

## Ship v3 (2026-10-11): 2.3M-row MultiPV5 corpus (mpv5-2m)
Corpus: lich1m (191k, 3-PV) + lichB-mpv5 (2.30M novel rows, 5-PV groups from
HF shard-0001, lich1m-FEN-deduped, depth>=20, knodes unfiltered: spread 7..178M
median 26k — no dominant band, fixed-node banding rejected). Recipe unchanged
(t200 + h1r1 + tol15 + rk0.3, 3ep). File: `out/...-tol15-mpv5-2m-rk0.3.pt`.
- Chains (n=18258, hard, FIXED judge): 44.4/70.7/75.5/80.4/neg 10.3/tau 0.226
  vs v2 41.1/77.5/0.176 — exact +3.3 (sig), t@50 +2.9. Quantity wins despite
  lower per-row quality (median 26k nodes vs lich1m's ~4M).
- WAC: S1 64/300 (21.3%, was 34!) / audit 60; coverage @8/@16 58.7/70.7
  (was 37.3/53.7). Tactical breadth transferred; audit WAC-neutral (-4, noise).
- Probe-val numbers (d60 38.0, ECE 0.09) are REGIME ARTIFACTS (7-way val,
  harder mix) — the fixed judge is the only cross-scale comparator. Lesson:
  never conclude across val regimes (third instance: candidate-rank, PIW-tol).
- Infra: sharded parallel encode (`--corpus`, streams 45×~5MB npz shards;
  torch-zip was 76x bigger uncompressed — storage format was the binding
  constraint, not RAM/GPU); 60k val cap; OOM order (rows freed before val
  merge); crash resume (per-index skip, atomic saves, size guard caught 10
  silent corrupt shards). `out/corp2m-*.npz` (45 shards, 2.24M rows) kept.
- `nets/ship-s1.bin` = v3 file; Rust parity 300/300 semantic; fwd 0.91ms.

## Ship v4 (2026-10-12): best-epoch selection (ex5.ep3, 6ep-total)
Extend of v3 (+5ep, per-epoch saves via --save-every) after the ex7 run
diverged at ep7 (loss spike, val crater — ~90k updates at const LR 3e-3;
stability clock is update count, not epochs). Fixed-judge selection:
- ep1 (4ep): 45.3/80.8/10.0 | ep3 (6ep): 45.9/81.0/10.2 | ep5 (8ep): 45.2/82.3/8.4.
- WAC discriminates: ep3 audit 72/cover@16 80.7 vs ep5 audit 65/@16 73.0.
  ep5's chains-tolerance edge again costs tactics — quiet-overfit, 3rd instance
  (ep3 itself is past v3's WAC: 64/72 vs 64/60 — the extra 3ep helped BOTH
  until ep5 split them).
File: `out/s1v4-ship.pt` (copy of ex5.ep3). Chains 45.9/81.0/tau ~0.24;
WAC S1 64 / audit 72 (best audit yet); Rust parity 300/300; fwd 0.83ms.
`nets/ship-s1.bin` = v4. Diverged ex7 checkpoint deleted, never shipped.
Rule going forward: extends save per-epoch and ship on (eval_tol, WAC) jointly
— never on chains alone, never the final epoch by default.

## Regime trap: threat planes are a per-net property (2026-10-12)
`net::encode_planes` in Rust defaults to `encode_planes_threat(board, true)`, and
`src/search.rs` / `selfplay.rs` use it. That is correct for the league/remix1
nets (trained `--threat`) and WRONG for every S1 probe net (trained with planes
12-17 identically zero, so their weights on those planes are frozen kaiming
noise). Measured on v4 with live planes: value shifts are negligible (mean
3e-4 tanh) but the top-1 pick flips on 50/300 WAC positions (16.7%) and WAC
goes 64 -> 69 (paired: 50 flips, net +5 = coin flip, i.e. random reordering,
not a gain). Rule: a net must declare its threat regime, and every consumer
(search, selfplay, audit, tactics parity) must read it instead of guessing.
`tactics.rs` already passes `false`; any threat-net parity run must pass `true`.

## Out of scope (S2/memory)
- Reject rule, rescore quota, quiescence, explicit chunk store — separate docs.

## First build (proposed)
1. `s1_train.py` thin wrapper over `train_depth.py` aware-mixed + cond head off: d10-rows-only vs mixed ablation on 344k subset (answers "drop FiLM?" open Q).
2. Temp sweep + top3/KL/ECE metrics.
3. Best-val ship → `out/s1-nano.pt` → Rust latency + WAC@0 (searchless) gate.
