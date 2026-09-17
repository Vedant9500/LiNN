# Fix list — pure-policy blunders (logged 2026-09-16, APPLIED 2026-09-16, see below)

Observed (`sub2m-pure.pgn`, 0 sims): hangs pieces in 1, misses simple captures,
no mate awareness. Should-have-emergent properties that didn't. Causes ranked:

1. **Factorized head can't score move-specific danger** (`training/model_nano.py`:
   logit = F[from]+T[to]+P[promo]). From/to scores shared across moves using
   those squares — cannot represent "Qxb4 loses, Qe2 wins". Biggest cause.
   FIX: flat 1968 head, or to-conditioned head (score(to | from)). Ablate vs
   factorized on tactics (WAC @0 sims).
   APPLIED: `cond_nano.py` CondDepthNano = F/T/P maps + MLP(h[from],h[to])
   correction (~4k params, zero-init = factorized at birth). Rust-portable
   (gather + 2 tiny matmuls/legal move). Result 10k ablation: policy parity
   (B 33.9% vs C 33.8% val top1) BUT value cpmAE 320->260 and best-val ep1->ep3
   (head absorbs move-specific pressure, frees torso for eval; regularizes).
2. **No explicit negatives.** Soft targets over SF top-3 (all good moves);
   blunders get only denominator push-down. FIX: contrastive rows —lichess
   rows have sibling PVs with WORSE cp; add bottom-PV move as 0-prob target,
   or blundermine-style positions (`training/blundermine.py` exists in league).
   APPLIED: `train_depth.py --neg-mode random --neg-n 2` (post-encode sampling:
   `dataset.parse_pi` drops ":0" tokens so PI-string stuffing silently vanishes;
   negatives appended to PIF/PIT/PIP with PIW=0, deterministic md5 per fen).
   Needs candidate-softmax loss (0-weights contribute 0 to old factorized loss;
   they bite only via softmax denominator). See (5).
3. **Underfit sharps.** Train top1 ~35% — misses most forced moves even on
   train. FIX: puzzle-heavy mix (mate-in-1/2, hanging-piece sets), more epochs
   on tactics, then Micro 2.5M if Nano flats.
   OPEN (not in this batch; train top1 now 58% with fixes — fitting is fixed,
   generalization is the gap: val flat ~33% while train climbs).
4. **Threat/capture input planes (user proposal).** Attack-map, hanging-piece,
   capturable-value planes from movegen at encode + Rust inference time.
   Cheap (~µs via cozy), = 1-ply lookahead as input. Ablate vs raw-only
   baseline (docs/01 says raw-only; revisit explicitly). Must port to
   `src/net.rs` planes if adopted.
   APPLIED: `threat.py` fills planes 12-17 (history slot 0, ZERO in v1):
   own/opp attacks, own-attacked, opp-attacked, hanging-undefended,
   capturable-value x255. `batch_to` scales plane 17 /255 (caught by smoke test:
   raw 0-255 blew up logits, loss 17.8 -> 1.7 after fix).
   RUST PORT DONE 2026-09-17: `fill_threat_planes` in `encode_planes`
   (hand-rolled exact attack detection — leaper offsets + slider rays, matches
   python-chess incl. pinned attackers, no new deps), plane 17 pre-scaled v/9.
   Parity `python_parity_threat_planes`: 30 FENs, planes 12-16 EXACT vs
   `threat.py`, 17 within quant.
5. **Search already exists, gated by value.** `src/search.rs` PUCT + selfplay
   `--sims=50` IS "play like a tree". Still blundered → value head too noisy
   (cpmAE 130-500). FIX: value-first training (WDL-space, deeper teacher rows
   already help: d50/d60 cpmAE ~170 vs d20 ~150... actually value worsens with
   depth — investigate), then re-test search games.
   PARTIAL: no WDL change yet, but cond head cut value cpmAE ~320->~260 on 10k;
   value still the fragile head (overfits ep3+, train 242 vs val 264).
6. **FiLM strip cost.** Play tests used nofilm export (Rust net.rs lacks FiLM;
   film max|.|~4.0 = non-negligible). FIX: port FiLM to `src/net.rs` or eval
   via Python server before judging model strength.
   PORT DONE 2026-09-17 (`src/net.rs`: optional `film.weight` + cond MLP,
   old files load identically, 13/13 net tests incl. Python-parity fixtures
   `src/testdata/cond_parity.*`; `export_nano.py` canonicalizes `blocks.*` to
   `torso.*`). OPEN: `src/search.rs` still calls depth-blind `forward` +
   `legal_logits_full` — WIRED 2026-09-17: `Evaluator::{evaluate_full,
   gather_logits}` (default factorized impls; mocks/server untouched) +
   `ScalarEval` overrides (deepest head) + `expand` + `selfplay`/`infer`
   paths. Live parity: Rust-vs-Python top-5 identical on trained cond net.

Ablation (10k fens, aware-mixed 5ep, FEN-disjoint val — `out/ablation-*.log`):
- A factorized/old-loss/grid-metric (repro anchor): best-val ep3 mean 20.9%,
  loss 4.15, KL ~1.0, cpmAE ~370. Matches v2 (20.5%) — repro confirmed.
- B +neg+threat+candidate-loss: best-val ep1 mean 33.9%, loss 1.53, KL 0.53.
- C +cond head on top: best-val ep3 mean 33.8%, loss 1.41, KL 0.59,
  value cpmAE ~260 vs B ~320.
CAVEAT (honest): A grid-top1-over-64 vs B/C candidate-rank-top1-among-5
(random negatives are easy distractors) — part of the 21->34 jump is metric
easiness + loss optimizing ranking directly. B-vs-C is apples-to-apples
(same loss/metric): head = policy parity, value win. Bugs caught by smoke
tests: `s[0]`->`r[0]` NameError swallowed by try/except (threat+neg silently
off, sum=0); plane-17 unscaled (loss 17.8).

Test protocol for fixes: WAC/blindspots @0 sims (pure policy) + 2 pure games
vs current `sub2m-pure.pgn` baseline. Metric: hanging-piece rate, top-3 hit
(not just top1-exact).
