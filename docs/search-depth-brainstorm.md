# Searching deeper in limited time — brainstorm & Mode D design

**Date:** 2026-12-10  
**Status note (2026-12-24):** the Mode D design below was implemented in
placeholder form (`search_d` in `src/fast_search.rs`, material+PST student
eval; trained mini-student via `LINN_D_STUDENT=1`) — see AGENTS.md
"Mode D". Mode C remains the default/champion search.
**Question:** Mode C is good but not good enough; SF does millions of nps, Lily
~550 evals/s. Find a search that lets Lily search *as deeply as possible in
limited time*.
**Method:** read current search/net, measured the costs and the depth actually
reached, probed three PAWN-native shortcuts (all three new probes are in
`src/bin/probe_{layers,ab,cdepth}.rs`; supporting API:
`PawnNet::forward_batch_seq_layers`, `CTree::pv_depth`), and surveyed prior
art (SF NNUE search, Lc0, LayerSkip, MuZero, DFPN, MCTS-minimax hybrids).

---

## 0. TL;DR

1. **Depth in fixed time is bounded by `nodes ≈ EB^depth`** (EB = effective
   branching factor). At 550 evals/s and 1 s/move Lily gets ~550 paid nodes:
   depth 9 at EB=2, depth 5.7 at EB=3. Mode C's measured PV depth is 9–12 ply
   at 400 evals (EB≈1.7 along the PV — PUCT *does* concentrate). No selection
   rule inside the "one full PAWN forward per node" frame reaches depth 15–25.
   The only ways down the equation are: **cheaper nodes** (10–1000×), **lower
   EB** (pruning/reduction machinery), or **not paying per node at all**
   (cached/inherited/latent values).
2. **Recommendation — Mode D: iterative-deepening PVS alpha-beta over a
   distilled incremental student eval, with PAWN as a budgeted verifier.**
   SF-style search skeleton (aspiration, TT, LMR, null-move/RFP/futility with
   guards, check extensions, SEE qsearch, histories) driven by a µs-cost
   NNUE-lite student distilled from PAWN/SF labels; full PAWN evals are spent
   only at the root, on PV/frontier verification nodes, and to arbitrate the
   final top-2. Cheap nodes fix the left side of the equation; the pruning
   stack fixes EB; PAWN verification keeps the student honest where it matters.
3. **Two PAWN-native shortcuts were measured and are dead in zero-shot form:**
   early-layer logit-lens exits are garbage until layer 7 (value corr ≤0.16
   at layer 6 of 8), and a parent forward's bilinear scores do **not** rank
   the child's replies (top-1 agreement 12.6% — `pq[from]` rows for
   opponent-occupied squares are never trained, since they never appear in a
   legal logit at the parent). Both need *training* to revive (multi-exit
   finetune; a learned dynamics head) — they are Phase-3 research, not Phase-1.
4. **Crude alpha-beta already works through today's movegen path:** a
   200-line PVS probe with material eval, HashMap TT and SEE-qsearch runs
   0.8–3.0M nps and reaches depth 7–9 in 1–2 s in middlegames (raw movegen is
   7.3M positions/s). The plumbing is not the bottleneck; eval quality at
   µs cost is. That is exactly the student.
5. Quick wins available before any training: fix Mode C's sims-cap waste in
   solved trees, add SEE/mate-threat tactical fast-forwarding in expansion
   (free plies in sharp lines), and parallelize the serial attention/GAB
   sections of the forward (thread scaling saturates at 4 threads today).

---

## 1. Measured facts (this machine, Ryzen 7 7840HS, AVX-512+VNNI)

### 1.1 What one eval costs

| quantity | value |
|---|---|
| net | dim 192, 8 layers, 6 heads, 4 think tokens, 68 tokens/board, 3.16M params |
| MACs/board | 218M (linears 25.1M/layer, attention 1.78M/layer, GAB 0.40M/layer, heads ~0.8M) ≈ 436 MFLOP |
| wall | 1.78 ms/board B=1 sequential → 122 GMAC/s effective |
| batch seq | flat per-board to B=8 (compute-bound; weights fit L3, no streaming amortization to harvest) |
| batch par (rayon) | B=8: 1.92 ms/brd @1T → 1.58 @2T → **1.37 @4T → 1.42 @8–16T** (saturates: attention heads, QKV deinterleave, norms and GAB pooling are serial loops in `forward_batch_impl`) |

### 1.2 How deep Mode C actually gets (`probe_cdepth`, fresh tree per position)

| eval budget | time | PV depth (3 middlegames) | notes |
|---|---|---|---|
| 100 | 0.18 s | 6 / 8 / 12 | |
| 400 | 0.72 s | 9 / 12 / 12 | EB along PV ≈ 400^(1/11) ≈ 1.7 |
| 1600 | 2.9 s | 11 / 15 / 16 | depth grows ~log₂(budget)·(1/log₂EB) |

Anomalies worth fixing regardless of Mode D:

- **NN-cache hits are 0 inside a fresh Mode C search.** The DAG linking makes
  the cache redundant within a move (each node is expanded once). The cache
  only pays across moves / in AB-style re-searches.
- **Sims cap binds before the eval budget in solved-ish trees.** In
  `2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w` at budget 1600,
  Mode C burns 13,824 sims and 0.82 s but spends only 452 NN evals, exiting
  on `max_sims = 8·budget+1024` (`fast_search.rs` search_c loop) while most
  sims terminate cheaply at solver/terminal leaves. Selection keeps
  revisiting proven subtrees instead of forcing expansion of unexplored
  edges. (Its by-visits PV depth reads 2 — that metric is misleading in a
  solved tree; the real cost is the wasted budget.)

### 1.3 Early layers / skipped layers carry no usable output zero-shot (`probe_layers`, 133 positions)

Agreement with the full forward (final norm + heads applied at the exit layer):

| variant | layers | wp MAE | wp corr | policy top-1 agree | top-3 overlap |
|---|---|---|---|---|---|
| upto2 | 2 (25% cost) | .547 | −.37 | .248 | .363 |
| upto4 | 4 (50%) | .520 | −.25 | .256 | .411 |
| upto6 | 6 (75%) | .405 | .16 | .504 | .622 |
| upto7 | 7 (87%) | .205 | .73 | .511 | .639 |
| skip [0,2,4,6] | 4 | .414 | −.00 | .180 | .313 |
| skip [0,2,3,5,6,7] | 6 | .173 | .87 | .376 | .481 |
| skip [0,3,6] | 3 | .278 | .49 | .143 | .266 |

The policy head is partially aligned from layer 6, but the think-token value
path is meaningless until the last layer or two. **Zero-shot early exit is
dead; trained early exit is not** (LayerSkip: layer-dropout + shared-exit
loss during training yields ~2× depth cuts at equal accuracy — finetuning
litmus in §5, Phase 3).

### 1.4 A parent forward cannot order the child's replies (`probe_layers` B, 995 child positions)

Parent-frame bilinear scores `pq[f]·pk[t]` for the child's legal moves vs the
child's own policy logits: **top-1 agreement 12.6%, top-3 overlap 27.5%,
Pearson 0.11** — near noise, and structurally explained: `pq[from]` is only
supervised when `from` holds a side-to-move piece at the parent, so the rows
for opponent pieces are free variables. This kills "order internal AB nodes
from the parent forward for free" and any *untrained* latent-rollout scheme.
It does **not** kill a *trained* dynamics/delta head (§5).

Value smoothness is real but modest: mean |wp_child − (1−wp_parent)| = 0.134
(quiet moves 0.145, captures 0.077, checks 0.097). A delta model must beat
that baseline by a lot to be useful deeper than 1 ply.

### 1.5 Cheap alpha-beta through today's movegen is already fast (`probe_ab`)

PVS + TT (HashMap) + MVV-LVA/SEE ordering + SEE-filtered capture qsearch +
check extension + one LMR rule (−1 for quiet moves after the 3rd), material
eval, board = clone + `play_unchecked` + `legal_moves` Vec per node:

| position type | depth in 1 s | nps | depth in 2 s |
|---|---|---|---|
| startpos-ish / middlegame (×4) | 7–8 | 0.83–3.0M | 7–9 |
| rook endgame | 14 (mate found) | 7.1M | 14 |

Raw movegen alone: **7.3M positions/s**. So even before make/unmake or buffer
allocations, the node plumbing supports SF-class node rates. The probe's
EB is high (~4–6) because ordering is material-only and the pruning stack is
absent — nominal depth 7–9 at material quality is a ~2000-Elo-class search;
the same shell with strong ordering + student eval + LMR/NMP/RFP is where
depth 15–25 comes from (SF at ~2–5M nodes reaches depth ~18–22 in 1 s).

---

## 2. The depth equation, and what each lever buys

`depth ≈ ln(nodes) / ln(EB)`, nodes = time × nodes/sec.

| nodes in 1 s | EB=3 | EB=2.5 | EB=2.2 | EB=2.0 | EB=1.7 (Mode C PV) |
|---|---|---|---|---|---|
| 550 (today) | 5.7 | 6.9 | 8.0 | 9.1 | 11.9 |
| 5,500 (10× evals) | 7.9 | 9.4 | 10.9 | 12.4 | 16.3 |
| 55,000 (100×) | 9.9 | 11.9 | 13.8 | 15.7 | 20.6 |
| 2,000,000 (~student AB) | 13.2 | 15.9 | 18.4 | 21.0 | 27.6 |

Levers, in order of leverage for Lily:

1. **Cheaper nodes** — the only lever with 100–1000× headroom (student eval
   ~0.3–1 µs vs 1800 µs). This is the NNUE lesson: disabling SF's incremental
   accumulator costs −67 Elo (SF wiki measurement); incrementality *is* the
   search strength. Lc0's own thesis found the same inversion from the other
   side: at equal *node* budgets the biggest net always wins, at equal *time*
   the smallest net can win — eval cost, not search shape, decides.
2. **Lower EB** — SF-style ordering (TT move, histories learned online),
   PVS null windows, LMR, and pruning (null-move, RFP, futility, ProbCut)
   take EB from ~5 (probe) to ~2.2. Mode C already achieves EB≈1.7 *along
   the PV* by concentration, but pays 1.8 ms for every concentrated node.
3. **Free nodes** — transpositions (TT hit rates 30–60% in AB), exact cheap
   oracles (mate/SEE/repetition already in Mode C), forced fast-forward.
4. **Not paying per node** — latent/delta models, sibling trunk sharing.
   Measured zero-shot versions fail (§1.3–1.4); trained versions are research
   (§5), not the main bet.

---

## 3. Mode D design (the recommendation)

**Iterative-deepening PVS alpha-beta with a distilled incremental student
eval; PAWN (full) as a budgeted verifier. Mode C remains the arbitrator and
the fallback.**

```
search_d(ctx, history, board, deadline):
    root_eval = PAWN(board)                      # policy ordering + wp_root (1 eval)
    student_ab_id(deadline_soft):
        aspiration window around last iteration score (student cp)
        PVS negamax, TT(depth/bound, persisted across moves like c_tree)
        ordering: TT > PAWN-root prior (iter 1) > SEE-good captures >
                  killers/countermove > histories (main/capture/cont)
        reductions/pruning (guarded; see list below)
        extensions: in-check, mate-threat (existing oracle), recapture?
        qsearch: student stand-pat, SEE/delta pruning, mate exact
        PAWN verifier hooks (budgeted in ms, e.g. ≤25% of move time):
          - frontier nodes on the PV at depth==0 with |score−alpha| small
          - iteration-failure (aspiration) nodes
          - final: PAWN-evaluate PV leaves of top-2 root moves; if PAWN
            flips the decision, re-arbitrate with a small Mode C run
            restricted to those moves (reuse c_tree machinery)
        abort rule: if PAWN spend exceeds budget mid-iteration, finish the
        iteration on student only; never abort ID without a completed depth
    root choice: student AB best move, overridden only by PAWN verification
                 (proved-loss child / disagreement > margin) — same
                 discipline as pick_best_c's solver rules
```

Transplant list (ideas and guard *shapes* from the roadmap audit §3; reimplement,
do not copy GPL code): aspiration windows; TT with depth/bound/generation and
graph-history guards; gravity-updated main/capture/continuation histories;
correction histories keyed by pawn/non-pawn keys (store *unadjusted* student
eval in TT — same discipline as Lily's raw-output NN cache); SEE everywhere
(ordering + pruning + qsearch); LMR with improving/history adjustments and
fail-high re-search; null-move with verification at high depth and mate/TB
guards; RFP/futility/LMP gated on `improving` and a legal line existing
(Ethereal's guard); check and singular extensions; ProbCut at depth≥3.
Every rule ships behind the existing regression/puzzle/match gates — Lily's
own history shows each of these is worth ~10–60 Elo in classical engines and
they compound through EB.

Why AB and not "PUCT with student evals"? PUCT needs a policy at every node;
the student is value-only (parent-policy ordering is measured noise, §1.4).
AB needs only ordering heuristics, which histories provide online. PUCT's
strength — concentration — is reproduced in AB by PVS+LMR+pruning; AB's
weakness — uniform depth — is what the pruning stack fixes. This is also the
empirically settled architecture split: engines with µs evals (SF/Ethereal)
use AB; engines with ms evals (Lc0/AlphaZero) use MCTS. Mode D moves Lily's
bulk search into the µs-eval regime and keeps MCTS+PAWN where it is strongest:
verification and arbitration.

### The student (Tier-1 eval)

- **Features (absolute-color, NOT stm-canonical).** PAWN's stm-relative
  encoding is exactly why it cannot be incremental: every move flips every
  token's label. The student must use SF-style absolute features — both
  perspectives maintained, side-to-move selects/negates. V1: piece-square
  (12 types × 64) per perspective + castling/EP terms; V2: king-bucket
  HalfKP (own king square × piece-square), the single biggest NNUE quality
  lever. Accumulator 256×i16 per perspective.
- **Incremental update:** a move changes ≤4 pieces (from/to/capture/rook on
  castle/EP victim). With clone-board AB, compute changed squares from the
  move + captured piece (no board diff needed): ~6 accumulator row adds per
  perspective ≈ 3k i16 ops ≈ 0.3–0.8 µs with AVX-512. Accumulator stack per
  ply (pointer swap on backtrack, SF-style dirty-piece stack).
- **Head:** 256 → 32 clipped-ReLU → 1 logit (calibrated so logit ≈ student
  cp/…; store raw in TT for correction histories). Target ≥1M nps end-to-end
  in AB (probe shows plumbing already allows it).
- **Training:** two label sources, both available now —
  1. `shards-hf60m` (56M rows: board tokens, SF value `wp`, top-5 policy;
   `/mnt/games/linn-trackb/`, readable today) → train student to SF `value`
   directly, GPU (RTX 4060 present), PyTorch embedding-bag accumulator.
  2. Distill-finetune on PAWN `val_logit` for a 1–5M-position subsample,
     teacher-labeled by a parallel Rust labeler (batch par + 8 worker
     processes ⇒ ~2–4k pos/s ⇒ ≤1 h). Distilled-to-teacher is what makes
     PAWN verification *consistent* with the bulk search.
  Success metric before any search work: Pearson(student, teacher wp) and
  student-uci puzzles with student-only AB. A student at corr <0.85 is not
  worth building search around — kill criterion.

### PAWN budget manager

PAWN evals are the scarce resource; account them in wall-ms, not evals.
Suggested split per move: root 1 eval; verification ≤20–30%; rest student.
Verification triggers, cheapest first: (a) final-iteration PV leaves of the
top-2 root moves; (b) any node where the student search *fails high/low*
against the aspiration window at frontier depth; (c) mate-oracle/veto nodes
(already free). Disagreement handling mirrors Search AB's damped backup
(0.35·own + 0.65·hard) so a single PAWN surprise cannot poison the root —
Lily already learned this lesson once.

---

## 4. Phase 0 quick wins (no training, days)

1. **Mode C sims-cap waste (§1.2):** don't count sims that terminate at an
   already-proven solver/terminal node toward `max_sims`, and/or force
   expansion of an unexplored edge when selection lands on a proven node
   whose siblings are unexpanded. Directly converts wasted sims into depth.
   *(2026-12-12 update: the proven-loss half of this is fixed — commit
   `5a4baee` makes `select_edge_c` skip proven-Win children while an
   unproven sibling exists, stores mate distances in `SolverC`, and audits
   zero-visit finalists for mate-in-1; see investigation §18. The
   opponent-exploration follow-up (§19) found the remaining allocation
   failure is deeper: soft prior/FPU/c_puct changes cannot bootstrap a
   0.0018-prior tactical reply past its poisoned first leaf, and visit
   floors at opponent nodes dilute backed values unless paired with
   softmax backup — which is match-negative. Nothing from §19 was
   defaulted; items 2–4 below are unchanged.)*
2. **Tactical fast-forward in expansion:** today only single-legal nodes skip
   the NN. Extend free expansion to (a) in-check nodes with ≤4 evasions,
   ordered by SEE (evasion replies are a small tactic, not airmanship);
   (b) nodes where a mate-in-2 oracle (existing checks-only oracle, cap by
   µs) proves a win/loss — currently only mate-in-1 is checked per node.
   Both spend µs of bitboard work to buy plies the NN would otherwise pay
   1.8 ms for.
3. **Seed the NN cache from the c_tree** across moves (expanded nodes already
   carry raw wp+priors; the 8K direct-mapped cache currently starts cold
   each `ucinewgame`). AB/TT reuse in Mode D will need the same bridge.
4. **Parallelize the serial forward sections** (attention over boards, QKV
   deinterleave, norms): pure kernel work, lifts the 4-thread ceiling from
   1.37 ms/board toward ≤0.8. Worth ~1 doubling (≈+26 Elo by Lily's measured
   slope) if Threads>1 is allowed by the pool; harmless if not.
5. **Equal-time harness:** Mode D must be judged at equal *wall time*, not
   equal evals. `match_fast`/`puzzles_fast` are budget-based; add a ms/move
   mode (UCI clock path already converts time→deadline). Without this, every
   Mode D measurement will lie in Mode C's favor.

## 5. Phase 3 research bets (PAWN-native, ranked)

1. **Trained multi-exit PAWN (LayerSkip-style finetune).** Zero-shot fails
   (§1.3), but the recipe is proven: layer-dropout during a short finetune +
   shared final head (logit lens) at layers 4/6, or tiny adapter heads.
   Trainer + shards + RTX 4060 all exist. Payoff: Tier-1.5 eval at ~50%
   cost with PAWN-grade quality for verification nodes, and a *draft* eval
   for self-speculative schemes. Kill criterion: finetuned layer-4 exit
   wp-corr <0.9 vs full on held-out positions.
2. **Self-speculative sibling evaluation.** Draft all root children (or a
   batch of frontier leaves) through layer k, then continue only the
   promising ones to layer 8, reusing draft activations (LayerSkip's
   self-speculative decoding, transplanted). The obstacle is the frame flip:
   parent hidden states live in the opposite canonical frame, so "reuse"
   needs the 2-ply (same-frame) version or a learned frame-transport —
   measurable with the §1.4-style probe before investing.
3. **Learned latent rollout (MuZero-lite).** A small dynamics head:
   (parent hidden summary, move embedding from pq/to-piece/capture/check
   features) → child wp + reply ordering features, re-anchored by a full
   PAWN eval every 2–4 ply. §1.4 shows the *untrained* version is noise;
   MuZero shows the trained version can plan in latent space at ~1/100th the
   node cost in Go/chess. Highest ceiling, highest risk; only after the
   student exists (the student *is* a dynamics-free version of this bet).
4. **Proof-focused search for sharp lines (DFPN).** Mode C's exact solver is
   proof-number logic restricted to mate/repetition leaves. A DFPN layer over
   checks/evasions only (the existing mate oracle, deepened) would spend
   µs-bitboard work proving mates to depth 10+ while PAWN handles the quiet
   game. Complements rather than replaces Mode D; Phase-0 item 2 is its v1.
5. **Token pruning.** ~half the 64 square tokens are empty; their layer-0
   QKV is a pure function of (square, castle, EP) and cacheable, and
   empty-as-KV attention is plausibly prunable after layer 2–3 with a short
   finetune. Bounded payoff (~1.3–1.6×), do only if kernel work (Phase 0.4)
   stalls.

Explicitly **not** recommended: batched B>1 PUCT as a depth strategy on CPU
(measured flat per-board; it only pays with free threads or a GPU — if the
pool allows Threads, Lc0-style independent B=1 workers with virtual loss are
the better spend, ~550 evals/s × threads, no batching needed); and
"AB with full PAWN leaves" (depth ~5 at EB=3 — strictly worse than Mode C).

---

## 6. Validation plan (each phase gated like previous work)

- Student: held-out corr/MAE vs teacher; student-only AB puzzles @1 s/pos
  vs Mode C @400 evals (0.72 s) — the depth claim in one number.
- Mode D v1 (student AB + root PAWN ordering only): fastchess vs Blunder
  10+0.1 equal clock, and vs Mode C head-to-head; regression suite must pass
  (mate/hm99/root-allow cases ported to the AB score scale).
- Mode D v2 (+ PAWN verification): SPRT vs v1; ablation of PAWN budget
  fraction (0% / 15% / 30%) at equal wall time.
- Report *depth reached* (ID iteration + seldepth) alongside Elo for every
  match — depth is the hypothesis, measure it directly (`CTree::pv_depth`
  exists for Mode C; AB logs its iteration depth).

## 7. References

- Stockfish NNUE/incremental-update measurements (disabling incremental
  accumulator: −67 Elo) — official-stockfish.github.io wiki, "Advanced Topics".
- Lc0 thesis (2026): at fixed nodes biggest net wins; at fixed time the
  ranking inverts — eval cost decides. MCTS threshold ~220 ms/move.
- LayerSkip (ACL 2024): layer dropout + shared exit ⇒ ~2× early-exit speedup
  at equal accuracy; self-speculative decoding reuses draft activations.
- MuZero (Nature 2020): latent-space planning matches AlphaZero on chess
  without the rules model — the trained-dynamics version of §5.3.
- DFPN / proof-number search (Allis 1994; Kishimoto & Müller): best-first
  proof/disproof allocation for forced lines; shogi mate solvers.
- MCTS-minimax hybrids (Baier & Winands, JAIR 2018): minimax-computed priors
  beat either component alone in three domains — precedent for Mode D's
  AB-inside-PUCT verification.
- Internal: `docs/top-engines-comparison-and-3100-roadmap.md` §3 (SF/Ethereal
  search guard recipes), OpenLMlib findings `fnd-91e976fa499a` (Mode C vs AB
  at ~200-eval budgets is a tie; C wins tactically at 400) and
  `fnd-f4ce256169be` (robust-Q ≈ +100 Elo blitz) — Mode D's arbitration rules
  reuse both lessons.

---

## 8. Addendum (same day): the NNUE post-mortem, and alternatives that avoid retraining one

User context: a full NNUE was already trained once (`/mnt/data/NNUE` +
old Lily at `/mnt/data/lily`). What actually happened, from
`/mnt/data/NNUE/HANDOVER.md`: it did not fail technically — `mix50-40`
(hl384, 14.7M elite+LTC mix) beat the previous champion 42.5/60 (+154 Elo
paired d8) and merged into old Lily as v10. The cost was process: data-source
wars (elite vs LTC vs eval-DB), eight separate "MAE ≠ play" lessons, rejected
PSQT-skip/curriculum/clash experiments, tactics-guard regressions that depth
composer only partly cured, and a deferred per-net search retune (D1/D2:
mix50 eval stdev 317 vs the 357 the search was tuned for). The ceiling after
all that: measured today (scratch build of old Lily, personality/veto/jitter
disabled — with them on it loses 16/16 instantly), **LiNN Mode C beats old
NNUE Lily +178 ±91 Elo at 5+0.05 1-thread (36g, SPRT H1)**. Old Lily runs
2.2M nps / depth 13–14 in 1–2 s, so the gap is pure eval quality.

Conclusion: do not redo NNUE *development*. Either reuse the proven assets
as-is, or pick a student family whose training pipeline already works. Ranked
alternatives:

### A. Mini-PAWN student (recommended primary)

Train a small PAWN (dim96/layers6 ⇒ ~0.18× MACs ≈ 0.31 ms/board ≈ 3200
evals/s; dim64/layers6 ⇒ ~12×) with the archived `train_pawn.py` (one-line
`PawnConfig` change; `--preset pawn` is dim96/L8 upstream). Same Rust
inference (loader derives all dims from tensors; INT8 kernels are generic),
policy+value both kept — so it drops into Mode C/AB unchanged, with champion
PAWN as verifier. Training risk is low: this exact recipe produced trackb1
(56.5M positions, ~2.8 h on the 4060). Lc0's equal-time ranking inversion
(thesis, §7) is the precedent: at fixed *time*, a 6× cheaper net searched
6× wider often beats the big net searched narrowly. Measure at equal wall
time (needs the Phase-0 harness), not equal evals.

### B. Draft/lazy-expansion Mode C (recommended parallel prototype)

No new net at all. Expand most tree nodes with heuristic priors (SEE/check/
history ordering → rank-based priors) and a cheap value (material+SEE
qsearch, or a ridge-regression PSQT probe fit to PAWN's logit — convex,
minutes to train, fp32 lookup eval). Spend PAWN evals only on *promotion*:
depth ≤2 always, nodes whose visits cross a threshold, nodes on the current
PV. Backups stay grounded because PAWN leaves sit below the draft layer.
Expected: tree size ×10–50 per PAWN eval, PV depth up several plies at equal
time, inside the existing CTree. Kill criterion: equal-time puzzles/match
behind plain Mode C.

### C. Distill PAWN into the existing NNUE architecture (only if A/B disappoint)

Reuse the two proven halves: bullet schedule (`training/proof500k.rs`,
~15 min/run) + standalone inference crate (`/mnt/data/NNUE/src`, 87 ns
forward / 254 ns incremental, finny cache, 44 tests). Only swap labels:
PAWN `val_logit` on shard positions (≈2–5M labels, ~1 h with a parallel
Rust labeler) converted to bullet binpack. This skips every pitfall that
made the original project painful (no elite/LTC mixing decisions, no
balance/aug/WDL-labeling wars — regression to a consistent teacher logit)
and the student is arbitration-consistent by construction. Target corr ≥0.9
vs teacher before building search around it.

### D. Reuse mix50-40 as-is (no training; capped ceiling)

Port NNUE-crate inference (cleaner than old Lily's `nnue.rs`, which is tied
to its board type; old Lily's `search.rs` has 60 personality/veto hooks to
excise). Ceiling is the measured −178 Elo standalone; hybrid value would come
only from tactical-depth arbitration, and the MetalFish precedent (hybrid
tracked its AB component; the transformer side contributed ~nothing on
tactics) is cautionary. Cheap to test at UCI level before porting anything:
coordinator runs old-Lily-raw (deep) + LiNN-C (verification) — if the
coordinator can't beat LiNN-C alone, porting won't save it.

### E. Linear PSQT probe + AB (fallback)

Ridge/logistic PSQT to PAWN logit, incremental lookup eval. Note old Lily's
own `--distill-sf` experiment: L2-fitting static params to search scores was
*rejected by the play gate* (WAC 224→218, blindspots 8/9→6/9) — "statics-fit
diverges from play". A linear probe inherits that risk and is dominated by
(C)/(D), which already exist. Only worthwhile as B's draft value if ordering
heuristics alone prove insufficient.

### Sequencing

1. **Now, no training:** B prototype + Phase-0 fixes (sims-cap waste,
   tactical fast-forward, equal-time harness).
2. **In parallel on the idle GPU:** A — launch a dim96/L6 PAWN run
   (SF-label shards first; distill-from-champion as a follow-up arm).
3. Gate A at equal wall time vs Mode C (puzzles @ms + fastchess). Winner
   becomes the bulk searcher; champion PAWN stays as verifier (Mode D
   arbitration rules unchanged).
4. C only if A and B both miss their kill criteria.

### B outcome (2026-12-10, worktree `/tmp/opencode/lily-draftB`, branch `variant/draft-b`, uncommitted)

Implemented as specified (draft expansions with heuristic softmax priors +
material value `sigmoid(cp/300)`, promotion at visits ≥4 or depth ≤1,
exact checks first, root never drafted; +237 lines in `fast_search.rs`,
88 lib tests pass, default-off identical).

- Puzzles @200/@400 (1000, same protocol; plain reproduces canonical
  975/984): draft v1 = 934/939. Draft bought ~5× sims and +2–4 PV ply at
  equal wall time (~equal ms/search), but accuracy fell 4.1–4.5 pts.
  Promote-earlier (threshold 1) was worse (916 @200).
- v2 (clean-reset promotion: zero node/edge visit stats at promotion so
  Q/FPU re-accumulate from PAWN-grounded backups): @200 = 929, @400 = 946.
  Still −38 puzzles vs plain @400. Diagnosis: promotions consumed
  399/400 of the NN budget, so the *choice* of which nodes receive NN
  evals is made by draft-guided selection (heuristic priors + material Q)
  rather than NN-prior PUCT — the contamination is in allocation, not
  just in backed-up numbers.
- **Verdict: B dead in both variants** (kill criterion met). Worktree kept
  for reference; do not merge. If revisited, the lever is allocation
  (e.g. draft only below depth 2, or draft values never enter backup),
  not threshold tuning — expected value is low vs A.

### D outcome — UCI-level coordinator litmus (2026-12-11)

Tested §8D's cheap shortcut before any student training: old NNUE Lily
(`/mnt/data/lily`, mix50 v10 net embedded, raw config: Personality balanced,
Chaos/Jitter/Temperature/TempMoves 0, BlunderVeto off) at `go depth 12`
(~0.3 s, ~2.3M nps) nominates a challenger; LiNN Mode C arbitrates by
re-searching `searchmoves {C-best, old-best}` @400. Generous to the
coordinator: it gets old-deep *plus* up to two full C@400 searches.
Harness: `/tmp/opencode/litmus.py` (one UCI process per engine; puzzles
scored first-move-only, paired — baseline A reproduces the canonical
196/200 @400).

| set | A: C@400 alone | B: old@d12 alone | C: coordinator |
|---|---|---|---|
| Puzzles first-200 (first-move) | **196** | 192 | 195 |
| Blindspots EPD 35 (avoided) | 21 | **26** | 23 |

- Disagreements: 6/200 puzzles, 14/35 blindspots. On the 6 blindspot
  disagreements where A was wrong and B right, arbitration sided with B
  only **2/6** — a fresh restricted Mode C search re-evaluates both moves
  with the same blind PAWN leaves and usually re-picks its own blunder.
  Coordinator net: −1 puzzles (unbiased set), +2 blindspots (a set mined
  from old Lily's own personality failures, so B's +5 there is biased
  in B's favor by construction).
- **Verdict: D-as-coordinator dead.** Reusing the old NNUE engine as a
  UCI-level student proxy does not beat Mode C alone even with extra
  time; PAWN re-search arbitration destroys the deep search's edge.
  This kills the *shortcut*, not Mode D proper: a trained SF-labelled
  student (corr ≥0.9 gate) is a much stronger bulk searcher than mix50
  (−178 Elo standalone, 192 vs 196 puzzles), and Mode D arbitration
  must let deep student scores carry the root choice with PAWN as a
  bounded verifier — never "re-search both moves with PAWN and take
  PAWN's favorite," which is what failed here. Do not port the old
  NNUE crate expecting coordinator gains.
