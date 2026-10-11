# S2 — GM verification loop (propose, verify narrow, reject-and-next)

## Loop (the Magnus move)
1. S1 proposes top-k candidates by mass (ship Nano, full legal list).
2. Verify top candidate narrow: 2-ply (v1) -> D=4-5 (later). Replies ordered
   by S1 mass; captures/checks never pruned (league R3 rule).
3. Collapse at depth (verified value << expectation) -> REJECT, try #2.
   Never breadth-search; at most k verifications per move.

## Reject rule v1 (concrete)
- Candidates: S1 top-8 by mass (full legal list, guarded).
- Verify(m) = min over opponent replies (top-4 mass + all captures/checks)
  of leaf_value, leaf_value = 0.5*net_v + 0.5*L1_prior (ablate weights).
- Pick argmax verified; margin rule later (fail-low vs best - 50cp).
- Cost counted in leaf evals, compared vs 50-sim MCTS forwards (R1 spirit).

## Value-signal ablation (the actual question)
S2 is only as good as its verifier. Candidates: (a) net cp head (blind ~250),
(b) L1 deep-neighbor prior (MAE 184 deep), (c) blend. If (c)-verified picks
don't beat S1 argmax on chains cp-loss, value is too weak and S2 waits for a
distilled value head — no amount of search shape fixes blind verification.

## Gates (no SF binary on this box; all offline)
- Primary: chains cp-loss/exact/tol/neg% on 5-candidate sets — SAME metrics as
  S1 (`eval_tol.py`), direct S2-vs-S1 comparison. Picks outside teacher top-3
  = miss (conservative, documented).
- End-to-end: WAC solve (`wac0.py` harness) once S2 beats S1 offline.
- Budget: leaf evals/move <= MCTS-50 forwards.

## Verdict (s2_verify.py, chains cp-loss gate — PRE-REGISTERED ABLATION FIRES)
n=200: S1 39.0/59.0t50/33cp vs pv+blend 22.5, pv+L1 33.5, min+L1 34.5, min+net 16.5.
n=2000: S1 31.1/50.3 vs pv+L1 24.2/40.8, min+L1 25.7/43.7 (subset more decisive;
cploss mate-dominated, same-row comparison is what counts).
- Net head is poison (16.5%, arctanh saturation -> cp 4937). Never verify on it.
- L1-only is the best verifier and still loses ~5-7pp to S1 argmax. pv~=min:
  aggregation doesn't matter; SIGNAL does.
- CONCLUSION: S2 waits for a distilled value head. No search shape fixes blind
  verification. Next: dense value distillation (all rows, SF cp, value loss up,
  policy frozen-or-joint) -> re-run this exact gate. WAC end-to-end after.

## Audit mode (s2_audit.py, value-net-free forced-evidence veto — STOLEN IDEA WINS)
n=2000, seed-7 split: thr=300 audit 32.7/52.3t50/42.2miss vs S1 31.1/50.3/45.5.
All 3 thresholds beat S1 on all 3 metrics; veto precision 80-82% stable from
n=200 pilot (77%) — when the audit rejects #1, S1 was actually wrong 4-in-5.
thr=300 sits at the unsound-sac boundary as theorized (200 eats sound sacs,
500 barely fires). Cost: net-free after S1 ranking (3.6s/2000 rows python).
S2 UNBLOCKED with zero value machinery. Next gate: WAC end-to-end.

## WAC end-to-end: UNGUARDED audit loses (sac-blindness), GUARDED audit wins
Unguarded thr=300 on WAC300: audit 32/300 (10.7%) vs S1 38 (12.7%),
override 33% (vs 17% chains). Diagnosis: 1.5-ply material scan vetoes sound
sacs — tactics solutions are sacs, blunders are not. Mate-only veto (thr=1e5):
39/300, override 1.7% — safe but near-dead (mate vetoes fire ~10x/300).
Guard (skip material veto when candidate gives check; mate vetoes
unconditional, shared `audit_pick()` in s2_audit.py, both gates same code):
- WAC300 thr=300+guard: audit 44/300 (14.7%) vs S1 38 (12.7%). +6 solves.
- Chains n=2000 +guard: thr=300 32.9/52.5t50/42.4miss vs 31.1/50.3/45.5;
  all thresholds green on all metrics, veto-prec 81-88%.
- 40% of WAC solutions give check — guard covers the sac-attack pattern class.
SHIP RULE: S1 ranks top-8, veto chain on forced evidence (mate-in-1 allowed,
decisive material loss), checks exempt from material veto, all-vetoed falls
back to #1. Added cost over S1: one python-chess scan, zero net forwards.

## Rust port (src/audit.rs + tactics --s1/--audit/--guard): BIT-EXACT, SHIPPED
- `audit_pick()` + `material_stm()` in new `src/audit.rs` (6 unit tests:
  startpos-quiet, delivered-mate accept, fool's-mate veto, Qxh7 guard split).
- `tactics --s1` / `--audit=300 --guard`: S1 rank via `encode_planes_threat
  (false)` + 0.2x promo gather (frame-coords tiebreak, top-8 window).
- PORT BUG FOUND+FIXED: Rust filled live threat planes 12-17, Python
  `encode_line` trains/infers zeros — S1 scored 27 vs 38 until
  `encode_planes_threat(board, false)`. Train/infer parity is load-bearing.
- Parity: 300/300 identical S1 picks AND 300/300 identical audit picks vs
  `wac0.py` (`--dump-picks` both sides). WAC: S1 38, audit+guard 44.
- Latency (release, 16-core laptop): fwd median 0.97ms (p95 1.2ms),
  audit median 17us (p95 86us). S1+audit ≈ 1.0ms = 10x under budget, at torch
  CPU parity (0.8ms). Path: 6.7ms naive direct conv -> 2.1ms pad-once saxpy
  (branch-free rows) -> 0.95ms explicit AVX2+FMA rows (`core::arch`, runtime
  dispatch, SSE2 fallback) + stack-buffer accumulation (no per-tap writeback)
  + serial micro-linears. Single-thread 4.7ms still fits budget serially.
  Remaining headroom (not chased): o-blocked packed-weight micro-kernel.
- `nets/ship-s1.bin` (gitignored, local): `python3 training/export_nano.py
  experiments/s1s2/out/s1-mixed-t200-neg2-h1r1-ext7.pt nets/ship-s1.bin`.
s1: 31.1/50.3t50. m25: 26.7/44.3 ovr 10.7%. m50: 27.7/46.0 ovr 8.0%.
m100: 29.0/47.5 ovr 5.7%. m200: 30.4/49.4 ovr 2.3%. Graceful degradation to
S1 confirmed (downside bounded as designed), miss rate improves (45.5->40.8),
but overrides break more exacts than they fix at EVERY margin. Verifier
confidence isn't real confidence at L1-MAE-184. Triple-confirmed (min, pv,
challenge): value quality is THE binding constraint. S2 BLOCKED on value
distillation — next build: s2_value.py (warm-start ship torso, value loss
dominant, policy loss small to preserve ranking), then re-run this gate.
