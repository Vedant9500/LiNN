# SF chain-distill probe (ISOLATED from league)

Tests the user's plan: random positions -> SF19 MultiPV=3 + PV chains at
depths 4,6,8,10 -> student learns eval + top-3 chains, depth curriculum.

## Why this dir exists
- `/mnt/data/LiNN` league = self-play + sparse SF-d12 rescore (8% quota).
- This probe = dense SF labels on random positions, multiple depths.
- Nothing here touches `league-g1/`, `nets/`, or `training/` outputs.
- All artifacts land in `./out/`.

## Architecture choice (after considering the task)
Task = policy (top-3 moves + chains) + value (SF eval) distillation.
Reuse **Nano 0.5M** (`training/model_nano.py`): 6x SE-ResNet-64,
factorized from/to+promo policy head, WDL + cp-distill value head.
Reasons:
- Factorized head (~400 params vs ~260k flat) is the cheapest way to
  learn a move *distribution* (top-3), not just argmax.
- Policy denominator over 64 squares doubles as dense legality signal;
  inference gathers over the legal list (guarded) — same as Lc0.
- Value head already distills `tanh(cp/800)` — exactly the SF-eval target.
- 0.5M trains in minutes on the 4060; proves the loop before Micro.

## Guard / rules (net NEVER learns these, it obeys them)
- Movegen ground truth: `python-chess` here (probe), `cozy-chess` in prod
  (`src/board.rs` HistoryBoard). Handles en passant, castling, promotion,
  50-move, insufficient material, threefold/fivefold.
- Net outputs masked logits over legal moves only. Illegal top-1 before
  mask is a *metric*, never a game loss (fallback = random legal).
- Draw rules checked in `gen_positions.py` filter (skip already-drawn).

## Depth curriculum
`depths = [4, 6, 8, 10]` (config in `query_sf.py`). Train d4 -> add d6 ->
add d8 -> add d10, keeping old depths mixed in (anti-forgetting).
Mirrors league R2 (score-gated depth curriculum) + R5 (deep teacher).

## Files
- `gen_positions.py` — random positions (random plies from startpos,
  legal movegen only, skip drawn/terminal) -> `out/positions.fen`
- `query_sf.py` — SF19 MultiPV=3 at each depth, parses score + PV chain
  -> `out/chains.jsonl` (one row per fen/depth, top-3 with cp/mate + pv)
- `train_probe.py` — Nano overfit probe on d4 rows: policy soft-CE over
  SF top-3 (softmax of cp) + value MSE tanh(cp/800). Proves learnability.

## Depth-awareness (user's question — answered, 2026-09-16)
No, it was NOT already done. Nano's 104 planes (`training/model_nano.py:24`)
carry no depth signal, and league rows are all single-depth SF-d12, so the
league never needed it. Mixed-depth targets on the same FEN are contradictory
(measured: d4-top1 == d10-top1 only 64.3% on 10k fens).

Fix: `depth_nano.py` — DepthNano = same 0.5M torso + FiLM conditioning
(per depth x block: per-channel scale+shift, +3072 params / +0.6%).
Zero-init = identity, fresh net behaves exactly like plain Nano.
Depth mixing plan (R2-style): staged d4 -> +d6 -> +d8 -> +d10, old depths
kept mixed in (anti-forgetting). At inference, query the d10 head.

Pilot (200 fens, 8ep): blind-mixed d4/d6 top1 = 22/23% vs aware-mixed =
30/31%. Conditioning beats confusion. Full 10k-fen staged run below.

## Scale (2026-09-16, DONE)
- 10k fens (`out/scale10k.fen`, seed 42) x depths 4,6,8,10 MultiPV3 =
  40k rows (`out/scale10k.jsonl`), 8 SF shards x Threads=2, ~12 min.
- Disagreement grows with depth gap: d4==d6 67.5%, d4==d8 65.4%,
  d4==d10 64.3% -> curriculum has a real signal at every stage.
- Train: `python3 train_depth.py --chains out/scale10k.jsonl --mode staged
  --epochs-per-stage 3` (modes: blind | aware-mixed | staged).
- Staged 10k v1 (`out/scale10k-staged.log`, 12ep total, train-only numbers):
  loss 6.7->3.3; top1 d4 31.5% / d6 31.5% / d8 32.6% / d10 32.6%.
- Staged 10k v2 (`out/scale10k-v2-staged.log`, 20ep, FEN-disjoint 36k/4k
  train/val — honest numbers): train top1 ~34-35% all depths, VAL top1
  d4 17.0% / d6 17.9% / d8 18.0% / d10 20.5%, val cpmAE ~356-390.
  Train/val gap (~2x) = overfit on 9k train FENs; v1's 32% was train-only.
  No forgetting holds on train (d4 34.2% after all stages). d10 val best
  (20.5%) — deepest head generalizes best. Model `out/scale10k-v2-staged.pt`.
- Staged 30k v3 (`out/scale30k-staged.log`, 20ep, 216k train / 24k val
  with mirror-aug + ent 0.003 + best-val ship): final BEST stage-d10 ep4 —
  VAL top1 d4 24.3% / d6 24.1% / d8 25.8% / d10 25.4% (mean 24.9%),
  val cpmAE ~270-283. Train ~35%. Gap narrowed ~2x -> ~1.4x vs v2.
  Model `out/scale30k-staged.pt`.
  ANOMALY (honest note): staged d4/d6/d8 phases show exploding cpmAE on
  UNSEEN deeper heads (d6-10 cpmAE ~500-800 during stage-d4; d10 ~400 during
  stage-d8) — FiLM heads for not-yet-trained depths output garbage value,
  recovering when their stage arrives (d10 cpmAE 399->269). Policy top1 on
  unseen heads stays sane (~20%) — value head is the fragile one. At
  inference only the d10 head is queried, which is fully trained, so this
  does not affect the shipped model — but a joint (non-staged) aware-mixed
  run would avoid the transient entirely.
- Blind baseline at scale (`out/scale10k-v2-blind.log`, 20ep, same split):
  final train ~35% / val d4 20.1% / d6 19.9% / d8 19.1% / d10 19.9%,
  best val ~22% (ep3). I.e. blind ≈ aware on val, slightly AHEAD.
  Qualifies the pilot claim (aware 30/31 vs blind 22/23 on 200 fens was
  train-only, no val). At 10k with honest val, FiLM depth conditioning shows
  NO generalization benefit — the net learns the compatible part of the
  targets (d4 move is in d10's top-3 70% of the time) and memorizes the rest.
  Model `out/scale10k-v2-blind.pt`.
  NEXT: train d10-rows-only (the actual inference target) vs mixed; if parity,
  drop FiLM and keep the plain net.
- Learnable: policy loss 8.5->2.2, top1-agree 0.5%->35% over 20ep on d4
  top-3 soft targets (softmax cp/200). PV chains parse cleanly at all depths.
- Data-starved: value cpmAE stuck ~400 (need 10k+ fens for eval head).
- Depth signal real: SF d4-top1 == d6-top1 only 64% -> curriculum has
  something to teach (d4 moves get overturned at d6).
- Bug found+fixed: `train_probe.py` wrote float PI weights, `dataset.parse_pi`
  drops non-ints -> empty PI -> zero loss. Now scaled x1000 ints.
- NEXT: 10k fens -> query d4,6,8,10 (~40k rows) -> staged train
  d4 -> +d6 -> +d8 -> +d10, track top1-agree + cpmAE per depth.

## Lichess shard-0 (2026-09-16, Rust converter, 5.16M chains)
- `src/bin/parquet_to_chains.rs` on local `data_0000.parquet` (first ~28M rows,
  `--jobs 6 --max-batches 28`): 5,160,692 chains rows in 14.7s
  (`/mnt/windows_d/lichess_data/lichS0.jsonl`, log `out/lichS0-dl-convert.log`).
  vs Python streaming: 19% conversion rate identical, ~1000x faster convert,
  no RAM death (bounded batches), no re-download waste (local file).
- Validated: schema keys, 2000/2000 sample rows pass `dataset.encode_line`,
  depths 20-245 d20-heavy (stratify via `make_subset.py` before training).
- Total corpus now ~5.5M lines (5.16M + 191k lich1m + ~120k shallow).
- NEXT: `make_subset.py` stratified train/val (e.g. 300/300/300/300/400k buckets
  + mirror in `train_depth.py` = ~3.2M train rows) -> lichfix run (fixes x data).

## Lichess 1M (2026-09-16)
- Streamed 1M parquet rows -> 191k chains rows (depth>=20; 95k single-PV
  dropped, 53 illegal). Depth med/p90 = 28/62. Buckets `lich` = 20/30/40/50/60.
- Staged run OOM-killed at stage-d50 by LEAGUE contention (G3 datagen running:
  3 eval servers + selfplay; our 8GB peak + league > 14GB box). Partial log
  kept: val d20 20.4 / d30 21.9 / d40 21.5 / d50 22.6, cpmAE ~100-180.
- d60-only recovery (`out/lich1m-d60.log`, all-depths mixed, 3ep): BEST ep3 —
  VAL d20 19.2 / d30 20.8 / d40 22.8 / d50 25.6 / d60 25.5 (mean 22.8%),
  cpmAE ~98-261. Model `out/lich1m-d60.pt`.
  Lesson: schedule big encodes/trains when league datagen is idle. Added
  `--only-stage` for crash recovery.

## Lichess 10ep (2026-09-16, aware-mixed, 344k/38k)
- BEST ep6, mean val top1 24.8%: d20 21.5 / d30 23.1 / d40 26.6 / d50 26.3 /
  d60 26.6. Train ~33-35%. Model `out/lich1m-10ep.pt`.
- Curve: val BESTs at ep1,2,3,5,6 then flat/declining ep7-10 (train keeps
  climbing to 38% on d60). Nano capacity ceiling reached on 344k rows —
  per RESEARCH.md rule, next is MORE DATA (5-10M rows), not more epochs.

## Fixes ablation (2026-09-16, 10k fens, aware-mixed 5ep, FEN-disjoint val)
- A baseline repro (`out/ablation-A-base.log`): best-val ep3 mean top1 20.9%,
  loss 4.15, KL ~1.0, cpmAE ~370. Matches v2 — repro confirmed.
- B +random-negatives +threat-planes +candidate-loss
  (`out/ablation-B-negthreat.log`): best-val ep1 mean 33.9%, loss 1.53, KL 0.53.
- C +cond head (`out/ablation-C-all.log`, `cond_nano.py`, `threat.py`):
  best-val ep3 mean 33.8%, loss 1.41; value cpmAE ~260 vs B ~320.
  Head = policy parity, value win + later overfit. Train top1 now 58% (was 35%)
  while val flats ~33% — fitting fixed, gap is data. See `FIXES_NEXT.md`.
  CAVEAT: A grid-top1 vs B/C candidate-rank-among-5 (easy distractors) — part
  of 21->34 is metric easiness; B-vs-C is apples-to-apples.

## Training loop v2 (2026-09-16, `train_depth.py`)
- `--ckpt PREFIX`: per-epoch `{prefix}.last.pt` (model+opt+epoch+best) +
  `{prefix}.best.pt` on improvement. `--resume` continues blind/aware-mixed
  (staged keeps `--only-stage`). No more losing runs to OOM-kills.
- `--encode-workers N`: parallel CPU encode (threat + neg legal-gen are
  python-chess bound); bit-identical to serial (verified tensor-equal on 40 rows).
- `--schedule cosine` (default none=repro), `--amp` (fp16+scaler, 4060).
- No silent failures: encode reports `fails={...}` counters (previously a
  NameError disabled threat+neg silently). `RawDepth` alias documents the
  legacy `Draw` key (stores raw depth for staged masks).
- Why no sub2m continuation: 3.2M-row data + ckpt live on the games drive
  (unmounted); and the resumable run (`lich1m-10ep`, 344k) provably saturated
  at ep6 (ep7-10 flat while train ->38%). Next = fixes x more data, not epochs.
  Command when ready:
  `python3 train_depth.py --chains out/lich1m.jsonl --depths lich --mode aware-mixed --epochs-per-stage 6 --batch 256 --mirror --ent-coef 0.003 --head cond --neg-mode random --threat --encode-workers 8 --schedule cosine --ckpt out/lichfix --out out/lichfix.pt`
- LAUNCHED 2026-09-17 on sub5m split (1,460,508 train / 153,140 val; d40/d50/d60
  capped by raw availability at 251k/144k/265k unique) + mirror = 2.9M rows,
  `--seq-chunks 8`, log `out/lichfix.log`. 10k ablation says expect val top1
  ~30%+ (vs 24.8% pre-fix) with best-val ep1-3; watch train/val gap for the
  Micro signal.
- DONE ep1-10 (`out/lichfix-cont.log`): best-val ep8 mean 49.3% (d20 48.7 /
  d30 47.2 / d40 47.2 / d50 50.1 / d60 53.2), top3 ~93%, KL ~0.33, loss
  1.32->1.22. Curve flattening (ep8 best, ep9/10 flat) = Nano saturation
  signal on 2.9M rows per RESEARCH.md rule. Model `out/lichfix.pt`.
  NEXT (branch): (A) bigger split from same shard (d20/d30 have ~750k/700k
  unique vs 400k used; d40+ exhausted) -> ~2.2M train + mirror = 4.4M rows;
  (B) Micro-FiLM 2.5M on sub5m; (C) both. CHOSEN: (A) then Micro.
- Endgame finetune DONE (`out/endfin.log`): warm-start Micro ep6 -> endfin split
  (689k + mirror = 1.38M) + urgency + huber + LR 3e-4, 3ep. Best-val ep1 mean
  52.6% (52.6/52.9/50.8/51.9/54.8), ep2-3 flat. cpmAE d40+ halved (234->117,
  305->85, 421->154); d20/d30 slightly up (middlegame value drift — watch).
  Model `out/endfin.pt`.
- Mate-skill probe (300 mate rows): critical-mate-find (only rank-1 mates, 36
  rows) 80.6% -> 86.1%, mass-on-mates 94.3% -> 95.7%. Directional, noisy.
- Play (`out/microE-pure.pgn`, pure policy, same seed): game1 0-1 BLACK WON
  (first decisive result in 6 games), game2 draw despite +13 final material.
  Converts sometimes now; still can't finish +Q. NEXT: search games (@50 sims)
  + WAC tactics gate.
- Tactics gate DONE (`tactics --local --value-head=cptanh --sims=50`, endfin
  Micro): mate1 200/200, evade 106/200 (53%), hang 45/200 (22.5%). Search beats
  policy only where terminals decide (mates exact); on quiet defense it
  UNDERPERFORMS single-shot policy (evade 67->53, hang 56->22.5): cpmAE ~150+
  values mislead 50-sim PUCT. Value quality is the binding constraint.

## Full retrain re0 (2026-09-17, STAGED not started)
- Recipe: from scratch, Micro-cond, sub5m-big 2.1M + school5 282k, bottom-PV
  negatives (56% coverage, random fallback), PV-1 continuation rows,
  threat + mirror (~9.6M rows), tanh + huber + mat-w 0.2, cosine, 8ep.
- OOM saga (14GB box): 18.7M rows (PV-3) needs ~16GB — strings 5.8GB + val
  2GB + 5.3GB/chunk. Cut to PV-1 (~9.6M, ~10GB peak), 24 chunks, 6 workers.
  Structural fix queued: streaming load (never materialize strings/chunks).
- Status: 3 OOM kills during setup, final config ready, launch deferred
  (6h runtime) — run `out/re0.log` command when scheduled.

## Inference: bf16 + int8 + parallel (2026-09-17, `src/net.rs`)
- Train: `--amp --amp-dtype bf16` (default; fp32 range, no loss scaling;
  `--amp-dtype fp16` = legacy GradScaler path).
- Deploy: `training/export_int8.py` -> LINN2 (per-channel int8 weights, fp32
  biases; 10.1MB -> 2.56MB). Rust dequantizes at load: same compute path,
  parity-tested (`int8_matches_fp32`: max drift <= 0.3 logit units, identical
  argmax; live: same top-5 order, probs within 0.005).
- Speed: rayon over conv output-channels + linears (same accumulation order,
  all 39 tests green). Micro forward 33ms -> ~20ms on 16 cores. int8 GEMM +
  AVX2 dpbusd is the flagged follow-up for the next 3-4x.

## Sub2m 6ep (2026-09-16, 1.6M stratified + mirror = 3.2M rows, chunked)
- BEST ep5, mean val top1 30.5%: d20 26.3 / d30 27.0 / d40 29.1 / d50 34.0 /
  d60 35.9. Every epoch BEST (25.6->30.5). Model `sub2m-6ep.pt` (games drive).
- Nano NOT ceilinged at 5x data — next is MORE data (5M+), then Micro.
- OOM saga closed: killer was `to_tensors.enc` full-tuple list (530k rows
  >9GB), not tensors. Streaming rewrite peaks ~5GB/chunk; `--seq-chunks 6`
  trains 3.2M rows on 14GB box alongside NOTHING (G3 retrain still kills it).
- Rebalance decision: KEEP all buckets (d20/d30 still climb; torso needs
  volume; knowledge flows shallow->deep per 30k logs). Shift weight toward
  deep in next subset (e.g. 300/300/300/300/400k) instead of amputating.
- Play test: `sub2m-italian.pgn` (2 self-play games @50 sims, Italian book):
  100% legal, 0 panics; opening book ok, middlegame shuffles (weak but
  expected at Nano-0.5M). NOTE: played with FiLM STRIPPED (nofilm export —
  Rust net.rs has no FiLM support yet); film max|.|\ ~4.0 so strip costs real
  strength. TODO: port FiLM to Rust net or eval via Python server.
