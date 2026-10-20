# S1 results (2026-10-10)

## Probe AB — mixed vs deep-only (`out/s1ab.log`)
- d60 target: deep 17.6% top1 / KL 0.40 vs mixed 12.9% / 0.49 (26k vs 30k rows).
- ECE ~0.24 both, mass-on-best ~0.40 (3-candidate set).
- Caveats: top3=100% vacuous (no negatives); sign% = label skew (value untrained).

## Sweep — temp x filter, all +random neg2 + candidate loss (`out/s1sweep.log`)
Shared FEN-disjoint val, plain Nano, 3ep. Metric = candidate-rank (5-way),
NOT comparable to probe-AB grid-exact numbers.

| run | d60 top1 | d60 top3 | d60 KL | mean top1 | ECE | mass |
|---|---|---|---|---|---|---|
| mixed-t100 | 40.6% | 84.3% | 0.58 | 41.3% | 0.0221 | 0.304 |
| deep-t100 | 42.9% | 86.2% | 0.53 | 39.6% | 0.0161 | 0.279 |
| mixed-t200 | 41.5% | 83.5% | 0.50 | 41.9% | 0.0264 | 0.299 |
| deep-t200 | 43.6% | 88.7% | 0.46 | 39.7% | 0.0197 | 0.279 |
| mixed-t400 | 41.2% | 84.3% | 0.47 | 40.6% | 0.0243 | 0.294 |
| deep-t400 | 42.2% | 87.9% | 0.43 | 39.4% | 0.0212 | 0.276 |

- Filter effect (d60): deep beats mixed at every temp (+2.3/+2.1/+1.0 top1).
- Temp effect: flat (±1.5%); t200 best top1/top3, t400 best KL.
- Contrastive training fixed calibration: ECE 0.24 -> ~0.02 across the board.

## Calibration (`out/s1-deep-t200-neg2.pt.T.json`)
- Winner deep-t200: T=1.045, NLL 1.4032 -> 1.4030, ECE 0.0197 -> 0.0240.
- Verdict: already calibrated; T=1.0 (identity) ships, no Rust change needed.

## Decision (S1 ship recipe)
Plain Nano + deep-teacher rows (raw>=50) + PI temp 200 + random neg2 +
candidate-CE + no FiLM. Next lever is data scale (26k -> 191k+ rows), not
temp/filter tuning. Value head stays blind (cpmAE ~230-320) — S2 work.

## Hard negatives (`out/s1hard.log`, deep-t200 + capture/promo/check distractors)
- Train cost: same 26k rows/3ep. Local `encode_hard()` — shared `--neg-mode bottom`
  is DEAD CODE (pref moves already sit in the shuffled legal list, `not in`
  guard never fires; proved byte-identical PIF/PIT on 20 rows). s1s2 works
  around it locally; sf-chain-distill owns the bug (its runs used random/bottom-fallback-random, unaffected).
- val-random d60: hard 40.3/81.0/0.52 vs random-trained 43.6/88.7/0.46 (loses).
- val-hard d60: hard 43.8/88.4/0.40 — ties random-trained's home-turf score.
- Cross tolerance matrix (all-bucket exact/t@50/neg%/tau):

| train \ val | random | hard |
|---|---|---|
| random negs | 37.0 / 72.1 / 16.3 / 0.167 | 32.2 / 62.2 / 28.5 / 0.159 |
| hard negs | 31.3 / 64.7 / 22.7 / 0.079 | 35.3 / 73.5 / 11.4 / 0.065 |

- Verdict: tie on home turf, BOTH fragile cross (each fails the other's
  distractors). Hard training buys distractor rejection (neg-pick on
  attractive moves 28.5% -> 11.4%) but spends positive-ordering capacity
  (tau 0.16 -> 0.07, cploss 40 -> 52). Real chess serves both distractor
  types -> NEXT: mixed neg set (1 hard + 1 random).

## Mixed negs 1+1 (`out/s1mixed.log`, deep-t200-h1r1)
- d60 candidate-rank across all three vals: random-val 43.4/85.2/0.47,
  hard-val 43.9/89.0/0.42, mix-val 43.6/87.9/0.43. Matches both specialists
  on their home turf (random 43.6, hard 43.8) — did NOT split the difference.
  ECE 0.0104, best calibration yet.
- Tolerance (all-bucket): random-val 33.1/57.7/62.9/68.2/neg 19.3/tau 0.097;
  hard-val 35.3/61.5/67.1/73.0/neg 13.5/tau 0.091. Positive ordering still
  pays for hard exposure (tau 0.167 -> ~0.09), but S1's contract is
  top-k inclusion + distractor rejection + calibration (ordering is S2's
  job via verification), and on those mix wins or ties everywhere.
- RECIPE LOCK (0.5M): deep rows + temp 200 + 1 hard + 1 random + candidate-CE.
  NEXT: volume-vs-purity (full-data 172k mixed h1r1) then Micro capacity test.

## Full-data mixed h1r1 (`out/s1full.log`, 172233 rows, 3ep)
- d60: random-val 43.9/86.9/0.47, hard-val 44.4/89.2/0.41, mix-val 44.3/88.1.
  d60 ties 30k-deep (43.4): deep-row count identical (26k) in both — deep rows
  drive the target; shallow buckets jump +5-9 (d20 31.0->40.2, mean 36.3->41.8).
- Tolerance: random-val 39.5/65.1/70.4/75.8/neg 12.7/cploss 41.1/tau 0.160;
  hard-val 40.2/66.5/71.9/77.5/neg 10.7/cploss 40.0/tau 0.157. Volume DISSOLVED
  the 30k capacity trade-off: tau back to 0.16 AND best distractor rejection
  AND best t@50. Full-data mixed h1r1 dominates everything at 0.5M.
- SHIP CANDIDATE (Nano). Remaining d60 ceiling (~44%) -> Micro capacity test.

## Extends to 10ep-effective (`out/s1nano-ext7.log`, `out/s1micro-ext7.log`)
- Nano-ext7 d60: random-val 44.5/87.4/0.49, hard-val 45.3/89.4/0.44,
  mix-val 45.7/88.9/0.45. Mean 41.9 (was 41.8 at 3ep: shallow flat, d60 +0.6).
- Micro-ext7 d60: random-val 44.1/86.7/0.53, hard-val 44.7/89.4/0.47,
  mean 41.8. At-or-below Nano-10ep everywhere at 5x params.
- VERDICT: capacity not binding at 191k rows; extra epochs flat on mean.
  Per RESEARCH rule, next is MORE DATA, not size/epochs. S1 SHIPS AS NANO
  (`out/s1-mixed-t200-neg2-h1r1-ext7.pt`). Next: Rust export + latency bench
  + WAC@0 searchless gate, then S2 reject rule.

## Micro 3ep (`out/s1micro.log`, 2.5M, same recipe/data)
- d60: random-val 42.2/85.3/0.47, hard-val 42.0/88.2/0.42, mean 40.6.
  Tolerance: 38.5/64.3/69.6/75.4/neg 12.3/tau 0.141 (random),
  39.6/66.1/71.6/77.6/neg 9.8/tau 0.138 (hard). At-or-below Nano-3ep
  everywhere, curves still rising -> capacity NOT binding at 3ep, optimization
  time is. NEXT: warm-start extends (Kev init lesson), Nano 3+7ep then Micro
  3+7ep, constant LR, watch val for the flat-while-train-climbs signal.

## Tolerance rescoring (`eval_tol.py`, 3-move rows only, n=18258)
Exact-top1 understates: SF #1 vs #2 often <=15cp (both "best" tier).

| run | exact | t@15 | t@25 | t@50 | neg% | cploss* | tau |
|---|---|---|---|---|---|---|---|
| mixed-t100 | 40.5% | 66.0% | 70.8% | 76.1% | 12.5% | 42.2 | 0.177 |
| deep-t100 | 37.3% | 62.8% | 67.7% | 72.8% | 15.8% | 42.2 | 0.152 |
| mixed-t200 | 40.7% | 65.8% | 70.7% | 76.1% | 12.5% | 42.4 | 0.179 |
| deep-t200 | 37.0% | 62.0% | 66.9% | 72.1% | 16.3% | 43.2 | 0.147 |
| mixed-t400 | 39.5% | 65.0% | 70.1% | 75.6% | 12.7% | 42.3 | 0.163 |
| deep-t400 | 36.9% | 61.9% | 66.8% | 72.1% | 16.2% | 44.1 | 0.149 |

*cploss = mean(best-pred) clipped at 1000cp (mate scores distort raw mean),
conditional on teacher-move picks. tau = Kendall over the 3 positives
(0.18 ~= bimodal: nails best ~40% or scrambles — consistent, not a bug).
Tol numbers are all-bucket (val is shallow-heavy); deep's edge is d60-only.
Honest headline: picks within 50cp ~3/4 of the time, exact-best ~2/5.

## Paper survey (2026-10-10, via subagents) -> ranked S1 upgrades
Sources: Kev (pointer head, CE-only, init-from-checkpoint, soft>hard),
Clef (label-smooth CE + Brier, RLCD), Nimble (contrastive minimal pairs),
CLM-8B (InfoNCE dual-encoder, 30M hard-neg stage), Laya (PPO/proper scoring,
fine-tune beats teacher ceiling), ChessBench (AV > SV > BC, HL-Gauss,
ranking over full legal set), Maia-3/Chessformer (GAB, from-to head),
Gigafish (loss never flattens to 1B rows), Microsoft-D1 (flip-rate protocol).
1. Hard negatives (near-miss moves, not random) — CLM + Laya-neighbor collapse agree. No new SF: high-prior legal moves (captures/checks).
2. AV-auxiliary / ranking loss over the 3 cps (ChessBench mechanism) — free labels, zero inference cost.
3. Contrastive minimal-pair positions (Nimble-style one-piece flips best move).
4. Tolerance/ordinal training targets (stop optimizing coin-flips between tied moves).
5. Scale 191k -> 1M+ rows, new labels fixed-node MultiPV5 (only lever that never saturates).
Also: warm-start ship runs from best checkpoint (Kev 0.33-collapse lesson);
stolen transformer bits (relative from-to bias, global context) within CNN.

## Ship verdict (10ep-effective final tolerance, n=18258)

| model | val | exact | t@15 | t@25 | t@50 | neg% | cploss | tau |
|---|---|---|---|---|---|---|---|---|
| nano-ext7 | random | 39.1 | 64.9 | 69.8 | 75.0 | 13.7 | 40.6 | 0.171 |
| nano-ext7 | hard | 40.1 | 66.8 | 71.8 | 77.2 | 11.3 | 39.7 | 0.170 |
| micro-ext7 | random | 39.8 | 65.9 | 71.1 | 76.2 | 12.5 | 39.9 | 0.166 |
| micro-ext7 | hard | 40.7 | 67.1 | 72.5 | 77.8 | 10.6 | 40.0 | 0.166 |

Micro marginally ahead on tolerance, Nano ahead on d60 candidate-rank
(44.5 vs 44.1); wash at 5x size -> NANO SHIPS (hard constraint <10ms/<15MB).
Ship file: `out/s1-mixed-t200-neg2-h1r1-ext7.pt`. S1 gates next: Rust export
+ latency bench + WAC@0 searchless, then S2 reject rule.

## Tolerance + RankNet probe (2026-10-11, s1_probe.py --tol-cp/--rank-ws)
Loss-only changes, shared files untouched (local run_epoch_rank; CPC triple
rides encode_hard; pos-slot alignment asserted once per run).
30k deep: tol15/rk0 35.7/73.4/13.1/0.094 vs base 35.3/73.0/13.5/0.091 (free win);
rk0.3: exact 36.3/tau 0.123 BUT neg 15.8/t@50 71.9 (ordering bought with
rejection); rk1.0 destructive (t@50 69.2, neg 19.3).
172k mixed: rk0.3 exact 41.1/t@50 77.5/tau 0.176 vs rk0 39.1/77.0/0.141 —
trade dissolved with volume (same curve as hard negs).
ext7 (rk0.3 +7ep): chains 42.3/78.1/10.7/0.191 but WAC 29/31 (was 34/38 at 3ep;
v1-ship 38/44) — quiet-epoch overfit, NOT shipped. tol15 alone costs WAC (27).
Ship = 3ep rk0.3 (above). Lesson: S1 accuracy is multi-objective (chains
tolerance × tactics coverage); single-distribution optimization pays elsewhere.

## endfin cross-exam: 50/90 claim decomposed, NOT shipped (2026-10-12)
sf-chain-distill's endfin (CondMicroFiLM 2.5M, threat+mirror+cond+cosine) reported
d60 54.8/top3 94.4. Cross-examined on our fixed judge (eval_tol + --model-path/
--tier condmicro/--threat/--cond, threat_fens fill added to encode_hard):
- 50.0/86.9/neg 5.4 WITHOUT --hard-negs (load_temp silently used random fill)
  vs 46.0/80.1/neg 13.1 WITH --hard-negs. ~4pp exact + halved neg% = NEGATIVE
  REGIME, not model. Their pipeline also used neg=randomx2 (log header).
- Train contamination: 21.7% of judge FENs in endfin.train.jsonl. Split-half
  control (v4 flat across halves after difficulty adjustment): leakage lift
  ≈ +2pp exact, concentrated; t50/neg worse on contaminated (harder positions).
- Equalized vs v4-ship (45.9/81.0/neg 10.2/tau 0.242): endfin 46.0/80.1/13.1/
  tau 0.275. Exact tied, tolerance/rejection WORSE, ordering better (RankNet
  already banks that). No ship case; no distillable ingredient (threat planes
  don't transfer rejection: 13.1 > 10.2). v4 stands.
- Standing rule: cross-experiment numbers are inadmissible until re-judged on
  the fixed judge in the native regime of EACH model (zeros for zero-trained,
  live-threat for threat-trained). neg-mode flag audits now mandatory.

## S0 volume probe: quality floor found (2026-10-12, +2M novel 300-node rows)
Corpus 2.24M -> 4.06M (+2.02M S0, hash-spread, FEN-deduped). Fresh 3ep.
Fixed judge ep3: 45.3/81.4/neg 8.8/tau 0.229 vs v3 44.4/80.4/10.3 — chains
win on all four. BUT WAC: S1 61/audit 61/@16 70.3 vs v4 64/72/80.7, and audit
adds ZERO (override 27%, net zero). 300-node volume trades tactics for
tolerance — 4th instance of optimize-X-pay-tactics (tol15-alone, ext7, ep5).
NOT shipped; v4 stands. Floor verdict: 300-node labels clear chains but fail
the joint gate. Full-14M scaling rejected on evidence (trade steepens with
noise; chains gains already diminishing: +0.9 for 2x rows vs +3.3 for 13x).
`out/lichC-s0.jsonl` + `out/corpS0-*.npz` kept for remix ablations.

## Threat-plane ablation (2026-10-12, `out/corpT-*`, s1_probe --threat)
Same 2.24M corpus + same recipe (tol15 + RankNet 0.3 + 1 hard/1 rand neg),
fresh 3ep. Only change: planes 12-17 filled live (`threat.threat_planes_stm`)
at train AND val encode; judge with `eval_tol --threat` / `wac0 --threat`.
- Pipeline parity: `encode_hard(threat_fens=True)` bit-identical to
  `train_depth.to_tensors(threat_on=True)` on 80 rows incl 31 black-stm.
  WAC judge path (mirrored board vs original FEN) identical on 110/110
  black-stm positions.
- Rust cost (`cargo run --release --bin bench_encode`): 0.7 -> 21.3 us/pos
  (+20.6 us). Against a 10ms budget with 0.83ms forward: threat planes are
  free at inference. Cost is NOT the ship objection.
- Fixed judge (hard negs): ep1 43.2/78.7/neg 11.3, ep2 44.7/80.1/10.7,
  ep3 45.4/81.5/8.8/tau 0.229. Monotone, no divergence at 3ep.
- Same-budget control v3 (3ep, zeros): 44.4/80.4/10.3. Threat +1.0 exact,
  +1.1 t50, -1.5pp neg. WAC: S1 67 vs 64; audit 66 vs 60 (v3's audit HURTS);
  cov@16 73.0 vs 70.7. Threat dominates v3 on every axis at equal budget.
- vs v4 (6ep): 45.9/81.0/10.2, WAC 64/audit 72/cov@16 80.7. Threat ep3 has
  better top-1 but narrower breadth; v4's breadth+audit value is an EXTEND
  effect (v3 3ep cov@16 70.7 -> v4 6ep 80.7, audit 60 -> 72).
- Val is a mirage again (4th): threat val 38.8 mean top1 vs 41.1 non-threat,
  while the fixed judge is better. Val encodes the new planes but its neg
  regime does not track the judge.
- Extend (+3ep, warm start, 6ep total) judge: ep1 45.0/81.9/8.5, ep2 45.9/80.9/
  10.5, ep3 46.5/82.5/8.5/tau 0.245 — monotone, no divergence.
- VERDICT: trade, NOT shipped; v4 stands (5th instance of optimize-X-pay-Y).
  thrx ep3 beats v4 on every chains axis (+0.6 exact, +1.5 t50, -1.7pp neg,
  cploss 28.3 vs 31.2) but loses the S2 system: WAC S1 62 (v4 64), audit 66
  (v4 72), cov@8 58.0 (v4 66.7), cov@16 74.3 (v4 80.7). thrx ep2 ties v4 on
  chains (45.9/80.9/10.5) and wins WAC S1/audit (70/75 vs 64/72) but still
  loses breadth (cov@8 63.0). Epoch choice flips the verdict on both axes =>
  WAC S1 differences across extend epochs (62/65/70; sigma~2.3pp at n=300)
  are noise. The one consistent signal is candidate breadth: threat planes
  sharpen top-1 and shrink top-8/top-16 everywhere, which is exactly the
  resource S2 audits.
- Mechanism: threat planes hand the net the hanging-piece signal directly,
  which (a) improves rejection on played positions and (b) removes most of
  the work the material veto was doing (audit +8 on v4, -1..+5 on thrx).
  The audit and the threat planes are substitutes, not complements.
- Kept as the best *single* S1 on the chains judge (`thrx ep3`) and as the
  base for the Micro capacity screen (`out/corpT-*` shards already encoded).
- Rust threat path is ship-ready if ever needed: `tactics --threat` matches
  Python pick-for-pick (69/300 top-1 on v4-with-live-planes, 1.10ms fwd).

## v3 extend + best-epoch ship v4 (2026-10-12)
- ex7 (+7ep, no per-epoch saves): diverged ep7, file deleted. Cause: ~90k
  updates const-LR; v2-ext7 survived same LR at ~7k updates.
- ex5 (+5ep, --save-every): no collapse; ep3 ships (45.9/81.0, WAC 64/72).
- Standing rules: per-epoch saves on all extends; ship jointly on fixed
  judge + WAC; final-epoch-by-default is how ex7 nearly burned us.

## 2.3M-row MultiPV5 (2026-10-11, lichB-mpv5 + --corpus pipeline)
- HF shard-0001 (2.2GB, bulk 3.3MB/s; datasets-streaming is latency-bound and
  flaky — retries burned 40 min). make_1m.py: local pyarrow + imported
  convert(), min-PVs 5, lich1m-FEN dedup (overlap EXACTLY 0 — shards are
  position-disjoint), 2.30M kept of 42.5M rows.
- 5-PV training extension (load_temp ms[:5], CPC (n,5), RankNet 10 pairs) —
  verified on synthetic + legacy rows before the corpus landed.
- Fixed-node rejected with data: knodes uniform-ish spread, no band.
- OOM (16×1.4GB workers) + disk-full (torch-zip 17GB) saga -> npz shards
  (76x), val cap, order-swap, resume. Full notes in S1_DESIGN ship v3.
- Third val-regime lesson: probe-val said WORSE (d60 38.0), fixed judge said
  +3.3 exact. The anchor held; the mirage didn't.

## Puzzle finetune: memorization, not learning (retracted 58.7%)
- Training on all 300 WAC + testing same 300 scored 58.7% top1 / 97.3%@16 —
  CONTAMINATED (train-on-test), retracted as evidence.
- Honest 150/150 split (seed 7): puz2 (train-half x8 + deep replay) scores
  68.0% top1 / 98.7%@16 on the TRAINED half but 8.7% / 60.7%@16 on HELD-OUT
  (ship baseline 11.3% / 52.7%). Zero transfer: 150 puzzles memorize positions,
  teach no motifs. Lichess-mean unaffected (d60 43.2 vs 44.5, noise).
- S1 SHIPS WITHOUT PUZZLES. Tactics stay S2's job (quiescence +
  never-prune-tactics search the forcing moves S1 under-ranks — the same
  mechanism behind league WAC@50 with weak priors). Real puzzle-mix needs
  1k+ varied puzzles (lichess DB gone with /mnt/games; re-download is a
  data task, deferred). `out/wac-puzzle*.jsonl` + split EPDs kept for then.
