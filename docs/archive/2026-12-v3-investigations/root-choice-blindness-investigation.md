# Root-choice blindness in LiNN Mode C — investigation handoff

**Date:** 2026-12-11 · **Status:** superseded in part by §§18–19 (2026-12-12): solver-picker bug found by external replay and **fixed + committed** (`5a4baee`); opponent-exploration sweep completed, **nothing defaulted** (`46b4d51`, env-gated experiments only). Original status at writing: diagnosis largely complete, fixes prototyped but not yet gated/defaulted.
**Audience:** a strong chess-engineering model *without* access to this codebase. Everything needed to reason about the problem is included below: architecture, the relevant code logic (paraphrased/excerpted), exact positions, telemetry numbers, every hypothesis already tested and its verdict, and open questions where we want fresh ideas.

---

## 0. TL;DR

LiNN's default search (Mode C, a persistent B=1 PUCT over a neural net) plays well for dozens of moves, then occasionally throws the game with one catastrophically bad move that Stockfish refutes by ~200–400cp. We have reproduced three such blunders (two from live games vs Stockfish 19, one pre-existing regression position) and decomposed the failure into **two classes**:

1. **Gate-exclusion class (nf6 exhibit):** the correct move is #2 by visits with a *higher* Q than the chosen blunder, but the root-choice pool rule (≥½ max visits) excludes it. **Fixable at the root-choice layer** — two alternative pool rules and a minimax re-scoring all flip this case. Verified.
2. **Eval/depth-blindness class (b4 and Re6 exhibits):** *every* signal the engine has (visit-weighted Q, win-prob head, SF-score head, Dueling-Q head, legacy alpha-beta search, a cheap material alpha-beta) ranks the blunder first; Stockfish's refutation (a king march / interposition) only becomes visible at depth ~19–22, which Lily cannot reach at equal time because each NN eval costs ~2ms vs Stockfish's ~1µs NNUE node. **No root-choice rule fixes this class** — tested extensively (below). The principled fix is a distilled µs-cost student eval + SF-style search (already designed in `docs/search-depth-brainstorm.md`, §3 "Mode D"), not yet built.

**Postscript (§§18–19, 2026-12-12):** Exhibit B's deeper cause was found by external replay — at ply 8 the winning reply `34…Qh1` gets 0 visits (prior 0.0018 + Dueling-Q FPU clamped to 0; a *queen-adjacent-to-king* move, not a check), so class 2 for Re6 is partly opponent-node allocation, not pure leaf blindness; b4 remains pure eval blindness. A third, separate bug class was also found: the solver picker played **zero-visit moves into mate-in-1** after burning the hard sim cap on proven losses — fixed and committed (`5a4baee`: proven-loss selection skip + `SolverC` mate distances + zero-visit mate audit). The opponent-exploration sweep that followed (§19) flips move 32 organically only via floor+β4, which is match-negative — nothing from it was defaulted.

Two genuine bugs were also found and fixed along the way (PV traversal looping on DAG cycles; in-search repetition cycles valued as flat draws — the second is patched but not yet match-validated).

**What we want from you:** fresh ideas on (a) making Mode C's root choice/backup robust against class-2 failures *within the current net and eval budget*, and (b) any holes in the diagnosis below. Specific questions are collected in §10.

---

## 1. Symptoms (what a spectator sees)

In 10+0 rapid games vs Stockfish 19 (1 thread each), Lily (LiNN + its `lily_v3` net) reaches move ~30–37 in roughly equal positions (own eval within ±100cp), then plays one move after which Stockfish's eval drops 200–500cp within a move or two, and the game collapses (both exhibit games ended 0–1 by checkmate). The chosen blunder typically has:

- 60–95% of all root visits,
- the highest policy prior (often 0.3–0.93),
- the highest backed-up Q in Lily's own estimates — i.e. **Lily is confident, not random**.

The correct move (per Stockfish depth 19–22 MultiPV) is usually ranked #1–#3 by prior but receives only 1–7% of sims, and its backed-up Q is *lower* than the blunder's (class 2) — or higher but gate-excluded (class 1).

---

## 2. System context (everything you need, no repo required)

### 2.1 Engine overview

LiNN ("Lily's Neural Network") is a Rust UCI chess engine. Legality/movegen is ground-truthed by the `cozy-chess` crate (bitboards); the board wrapper tracks repetition history. The strength comes from a transformer pawn net ("PAWN"): dim 192, 8 layers, 6 heads, 4 "think" tokens, 68 tokens/board (64 squares + side/castling/EP/think), ~3.16M params, exported as `PAWN1` (fp32) or `PAWN2` (INT8) binaries with a Rust inference engine (AVX2 / AVX-512 VNNI kernels).

The net outputs, per forward (~1.8–2.0ms/board single-thread, B=1; ~490–550 evals/s):
- per-legal-move policy logits (bilinear `pq·pk` heads),
- a value estimate: for v2 nets a win-probability logit head ("wp", side-to-move perspective, draw = 0.5);
- **v3 nets additionally** (Stage-1 `lily_v3`, file `nets/lily_v3.bin`, PAWN2 INT8): Dueling-Q heads (`aq/ak` → per-move `q_init`, used only as a pessimistic FPU for unvisited edges), an SF-score-bin head (`v_sf_bins`, 64-bin HL expectation → `v_anchor` logit, used to anchor Dueling-Q), a WDL head (**when present, search `wp` is overridden by the WDL head's win+½·draw probability** — see §6.6), a value-error head (`err_hat` ∈ [0,1], used to modulate exploration), `pk_under` (underpromotion policy), `promo_q`.

Two nets matter: `lily_v2.bin` (previous champion, no v3 heads) and `lily_v3.bin` (Stage-1 cooldown-tail export). All three blunders reproduce on **both** nets.

### 2.2 Searches

- **Mode C (default, the subject of this doc):** persistent PUCT MCTS, B=1 (one NN eval per expansion, sequential). One tree per game, reused across moves (subtree re-rooting with visit decay ×0.5). Described in detail in §2.3.
- **Legacy AB hybrid (`Search=ab`):** batched beam/PUCT hybrid over NN leaves with a damped backup. Measured ~120 Elo below Mode C at blitz in prior SPRT. Relevant because it *also* picks the b4 blunder (§5) — the failure is not MCTS-specific.
- Searchless / A / B baselines exist for ablations.

### 2.3 Mode C in detail (the code that matters)

**Tree.** Arena `Vec<NodeC>` + `HashMap<u64, usize>` transposition table keyed by `hash_without_ep` (Zobrist over placement/side/castling, EP-insensitive; verified with `same_position`). Because of table linking, the tree is a **DAG**: a node's edge can point to an existing node anywhere, including ancestors (cycles are possible, §6.1).

```text
NodeC { board, hash, legal: Vec<Move>, expanded: bool,
        eval_wp: Option<f32>, err_hat: f32, terminal_wp01: Option<f32>,
        mate1: bool, solver: SolverC (Unknown/Win/Loss/Draw),   // from stm perspective
        visits: u32, value_sum: f64, edges: Vec<EdgeC> }
EdgeC { mv, prior: f32, q_init: Option<f32>, visits: u32, w: f64,  // w = summed backed-up wp (parent-stm)
        child: Option<usize>, rank: u16, child_hash: u64 }
```

**Expansion (the only NN call site in Mode C).** A node is NN-evaluated **exactly once**, when first expanded: exact exits first (terminal → its value; ≥3rd repetition in real game history → Draw/0.5; mate-in-1 oracle → Win/1.0; single legal move → forced edge, no eval), otherwise one forward gives `eval_wp`, per-move priors (softmax), `q_init` (Dueling-Q if v3), and `expanded=true`. After that the node is never re-evaluated — the tree itself is the memo table (this is why "NN cache hits = 0" in Mode C is expected, verified separately).

**Selection (per sim, from root).** At each expanded node compute FPU and pick argmax over edges of `Q_edge + U`, where:

```text
est           = node.est_wp01()                       // solver ? terminal ? mean backed value : raw NN wp
fpu           = est − 0.3 · sqrt(sum of priors of visited edges)
edge_fpu      = min(fpu, q_init − 0.05) if q_init present else fpu      // v3 Dueling-Q blunder brake, alpha=1.0
Q_edge        = child solver value flipped, if solver known
              else w/visits            if visits > 0
              else 1 − child.est_wp01() if child exists
              else edge_fpu
U             = c_puct(1.5, err-head modulated) · prior · sqrt(parent_visits) / (1 + visits)
```

**Cycle handling during selection.** If the selected edge's `child_hash` equals the root's, any node on the current path's hash, or the current node's hash, the sim terminates immediately ("first repeat in path"). Original code: leaf value **0.5 flat draw**, no node created, no proof stored. (Patched in working tree, §7.) A second check catches `child index already on path` the same way. Real-game repetitions are handled separately via history counts (exact Draw at third occurrence, checked at expansion/selection).

**Backup.** Alternating-perspective mean backup: leaf value flips per ply; each traversed edge increments `visits` and adds to `w`; node `visits`/`value_sum` likewise. Then solver propagation leaf-up along the path only:

```text
recompute_solver(node): if any child is Loss → Win
                        elif all children known: all-children-Win → Loss else Draw
                        else Unknown        // conservative under DAG cycles
```

**Root choice (`pick_best_c`).** Let rows be `(move, visits, Q=w/visits, prior, child_solver)`:

```text
if any move has child_solver == Loss (proven win for mover): pick max-visits among those, done.
pool = rows whose child_solver != Win (proven loss for mover), unless all are Win.
if any pool visits > 0:
  mode 0 (most-visits): argmax (visits, Q, solver_rank, prior)
  mode 1 (robust-Q, DEFAULT): among pool edges with visits·2 >= max_visits_in_pool,
                             argmax (Q, solver_rank, visits, prior)
  mode 2 (experiment): among pool edges with visits >= max(32, total_visits/50),
                             argmax (Q, solver_rank, visits, prior)
  mode 3 (experiment): among top-3 pool edges by visits, argmax (Q, ...)
  mode 4 (experiment, in search_c not pick_best_c): mode-2 pool, argmax by minimax value (§7)
else argmax prior.
solver_rank: Loss-child 3 > Draw 2 > Unknown 1 > Win 0 (tie-break only, never ahead of Q).
```

Then a winning-repetition guard: if root wp > 0.65 and the chosen move repeats a position, prefer the best non-repeating move. (Not triggered in any exhibit below.)

**Tree reuse / caps.** At each move the persistent tree is taken from the context; if the root position is in the table, re-root there and **halve** the new root's node/edge visit counters (Q means preserved). If arena > 200,000 nodes the whole tree is **dropped** and rebuilt fresh. (Observed live in game 1: arena went 201,877 → 9,244 between Lily moves 25 and 27.)

**Simulation caps.** Loop ends when NN evals reach budget, or `sims >= 8·budget + 1024`, or solver-known root, or deadline. Sims that terminate at already-expanded/solver/terminal nodes cost no NN eval — in reused trees sims can exceed NN evals by ~8× (one exhibit: 23,343 root sims vs 2,894 NN evals in a single move; the brainstorm doc `docs/search-depth-brainstorm.md` §1.2 flags this "sims-cap waste" independently).

### 2.4 Clock → budget conversion (UCI)

No fixed depth/time per move. For `go wtime/btime/winc/binc`, the side-to-move allocation is:

```text
budget_ms = min( remaining/22 + 0.75·increment , max(remaining/3, 10) )   // movestogo: remaining/movestogo
node_budget = budget_ms / ms_per_eval_EMA     // init 2.6ms, EMA 0.7/0.3, clamped [0.6, 12]
deadline    = now + 0.92 · budget_ms          // search checks deadline between sims; node budget is the soft estimate
```

So Lily spends ≈4.2% of remaining clock per move, geometrically decaying; it essentially cannot flag unless a single sim overruns (it doesn't — measured think times match the formula move-by-move in both exhibit games; game 2 ended with Lily having 106s left).

### 2.5 Telemetry (how the numbers below were obtained)

- UCI `info depth/seldepth/score cp/nodes/nps/time/pv lily_sims/lily_tree/lily_hits/lily_q` lines stream during search (added this session). For Lily: `depth` = PV depth along most-visited edges, `nodes` = NN evals this move, `score cp` = `400·logit(Q_root_edge)`, `lily_sims` = sims this move, `lily_tree` = arena size.
- `LINN_C_DEBUG_ROOT=1` dumps per-root-move `visits / Q / prior / solver` to stderr after each search (the candidate tables below).
- `LINN_UCI_STATS=1` adds a per-move stderr stats line (nn, expansions, hits, ms, budget, tree nodes, root visits).
- A Python runner (`scripts/stockfish_vs_lily.py`, stdlib + python-chess) plays UCI-vs-UCI games with real clocks and records every move's info + root candidates + final PGN/JSON. Stockfish used: local SF19 build (`/home/vedant/sf-src/src/stockfish`, nets alongside), Threads=1. **It is not on PATH** — `which stockfish` failing is expected on this machine.

### 2.6 Performance facts (measured on this machine: Ryzen 7 7840HS, AVX-512+VNNI, 16 threads)

- PAWN forward: 1.78ms/board B=1 sequential; batching is flat per-board to B=8 (compute-bound); rayon batch saturates ~1.37ms/board at 4 threads. Effective ~500–550 evals/s.
- Stockfish 19, 1 thread: ~1.0–1.6M nps, depth 19–20 in 5s on the exhibit endgames (depth 35–57 at game clocks).
- A crude material/PST PVS alpha-beta probe through the same cozy clone+movegen path (`src/bin/probe_ab.rs`): 0.8–3.0M nps, depth 7–9 in 1–2s middlegame, 7.3M positions/s raw movegen. Plumbing is not the bottleneck; eval quality at µs cost is.

---

## 3. Exhibit A — `59.b4` (game 1, 10+0, Lily White, 0–1 mate in 90)

Position before the blunder (White to move, move 30):

```text
FEN: 8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30
```
(Material is equal — 7 pawns + bishop each. White: advanced a6/c6 pawns, bishop d2, king g1. Black: king f7, bishop e7, and a pawn on f3 deep in White's camp.)

Game context: 1.e4 e5 2.Nf3 Nc6 3.Bb5 Nf6 4.O-O Nxe4 5.Re1 Nd6 6.Bf1 f6 7.d4 Nf7 8.Bc4 d6 9.Nc3 Be7 10.Nd5 O-O 11.a4 Re8 12.a5 Bf8 13.a6 b6 14.c3 Be6 15.Nxf6+ Qxf6 16.d5 Bg4 17.dxc6 e4 18.Ra4 exf3 19.Bxf7+ Qxf7 20.Rxg4 Rxe1+ 21.Qxe1 Re8 22.Be3 Qd5 23.g3 Qb5 24.Qd2 Qe2 25.h4 Re5 26.Rg5 Be7 27.Rxe5 Qxd2 28.Bxd2 dxe5 29.c4 Kf7 **30.b4** Ke6 … 0–1 (45…Qh1#).

Stockfish MultiPV (5s, depth 19–20) on the pre-b4 position:
- **h5 −35cp** (best), Kh2 −207, g4 −225, Kf1 −257; **b4 falls outside the top-4** (≤ −257). In-game SF after 30.b4 played Ke6 and evaluated −361 for White (depth 24).

Lily fresh-search reproduction (`go wtime 366000`, budget ≈6398 NN evals, no inherited tree, LINN_C_DEBUG_ROOT):

```text
sims=6776 nn=6398
b2b4 visits= 6192 Q=0.457 prior=0.2974 solver=Unknown   <- chosen (91% of sims)
g3g4 visits=  127 Q=0.354 prior=0.1063
g1h2 visits=  109 Q=0.316 prior=0.1228
h4h5 visits=  108 Q=0.312 prior=0.1252
g1f1 visits=   80 Q=0.324 prior=0.0855
d2e3 visits=   72 Q=0.238 prior=0.1255
b2b3 visits=   41 Q=0.321 prior=0.0436
```
Live PV at the time literally cycled (`…Bd4 Kf1 Kf5 Bb4 Ke6 Bd2 Kf5 Bb4 Ke6 …`, depth reported 513 — the §6.1 bug).

Head-to-head signal probe (v3 net, child positions after each candidate; wp/SF-logit flipped to White perspective):

```text
b2b4  child_wp_white=0.432  child_sf_logit_white=-0.287  err=0.204  dueling_q=0.414
h4h5  child_wp_white=0.346  child_sf_logit_white=-0.641  err=0.350  dueling_q=0.346
g3g4  child_wp_white=0.223  child_sf_logit_white=-1.209  err=0.464  dueling_q=0.339
d2e3  child_wp_white=0.344  child_sf_logit_white=-0.636  err=0.390  dueling_q=0.352
g1h2  child_wp_white=0.291  child_sf_logit_white=-0.885  err=0.431  dueling_q=0.364
```
Every head ranks b4 first. SF's refutation is a king march (Ke6–Kf5–Ke4–Kd3…) winning the c/b pawns around ply 15–20 — beyond the backed-up horizon.

## 4. Exhibit B — `31.Re6` (game 2, 10+0, Lily White, 0–1 mate in 94)

Position before the blunder (White to move, move 31):

```text
FEN: 5r1k/1p5p/p1pn1qp1/3B4/1PP2p2/P2Q1P2/5P1P/4R1K1 w - - 0 31
```

Lily candidates in-game (budget ≈2985 NN evals): **Re6 3550v Q=0.575 prior=0.214 chosen**; Be6 243v Q=0.428 prior=0.392; Be4 153v Q=0.437; c5 145v Q=0.493. Lily's own score after Re6: +121cp for White. Stockfish replies Qa1+ (−87), then Nf5 (−542). SF MultiPV (4s) on the pre-Re6 position: **Be6 0cp**, c5 −18, Be4 −23; Re6 outside top-3.

Signal probe (v3):

```text
e1e6  child_wp_white=0.525  child_sf_logit_white=+0.073  err=0.124  dueling_q=0.504
d5e6  child_wp_white=0.497  child_sf_logit_white=-0.020  err=0.037  dueling_q=0.554
d5e4  child_wp_white=0.494  child_sf_logit_white=-0.019  err=0.018  dueling_q=0.424
c4c5  child_wp_white=0.380  child_sf_logit_white=-0.504  err=0.268  dueling_q=0.415
```
Only Dueling-Q ranks the correct Be6 first — narrowly, and search overruled it (q_init is only used for unvisited edges' FPU).

Four moves later (33.Be4, position already SF −542): candidates were Be4 **23,343 visits** Q=0.305 prior=0.814 vs alternatives 23–49 visits Q=0.09–0.19, with only 2,894 NN evals spent that move (the rest of the ~23k sims re-traversed expanded tree). In a lost position all Qs are bad/noisy, so the choice among losers looks arbitrary; the game-deciding move was Re6.

## 5. Exhibit C — `20.Nf6+` sac blindness (pre-existing regression, v2 net)

Position (White to move, move 20), FEN `r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20`, from game prefix `…19.c3 Rxe1`. Stockfish: **20.Rxe1 +116cp**; after 20.Nf6+ gxf6 21.Bxf6+ Black has 21…Bg4! (interposition) +416cp. Lily (v2) plays the sac at budgets 400/1600/4000 fresh-tree:

```text
nodes 400:  d5f6 324v Q=0.579 prior=0.693 chosen | d1e1 66v Q=0.540 prior=0.223
nodes 4000: d5f6 2669v Q=0.513 prior=0.693 chosen | d1e1 1287v Q=0.528 prior=0.223
```
At 4000 nodes the correct move has the **higher Q but is excluded by mode 1's pool gate** (needs ≥1334 visits, has 1287 — misses by 47). Diagnosis recorded in-repo at the time: primary = policy prior 0.69 on the sac pattern + leaf values blind to …Bg4; secondary = pool-gate exclusion. Tracked by an `#[ignore]`d unit test at budget 400 (`regression_nf6_sac_blindness`; note at 400 nodes the sac's Q is genuinely higher, so that test cannot pass at its own budget under any pool rule).

Signal probe (v3 net on this fen): root wp=0.929 (!), sac child wp_white=0.893 / SF-logit +2.07 / dueling 0.927 vs Rxe1 0.862 / +1.81 / 0.914 — all heads prefer the sac; static eval thinks White is winning.

---

## 6. Confirmed bugs found during investigation

### 6.1 PV traversal loops on DAG cycles (fixed)
`pv_depth()` (pre-existing) and the newer `pv_line()` followed most-visited edges with only a 512 cap. Transposition linking lets a most-visited edge point to an ancestor, producing cycles (observed live: `depth 513`, PV repeating `Bf8+ Ke6 Bh6 Kd6` ~100×). Purely telemetry — it does not affect move choice (verified: patched build still picks b4 on Exhibit A). **Fix:** visited-node guard in both functions (stop before revisiting a node), plus a hand-built knight-shuffle-cycle unit test. In working tree, lib tests pass (98).

### 6.2 In-search cycles valued as flat draws (patched, ungated)
When selection reaches a child already on the path, the sim used to terminate with leaf value exactly 0.5 ("draw") for that sim only. In a losing subtree this manufactures value: lines that can merely *loop* (bishop/king shuffles) get backed up toward 0.5 regardless of the repeated position's true value. **Patch:** leaf value = repeated node's own `est_wp01()` (side-to-move-at-child perspective) at both cycle-detection sites. Effect on Exhibit A: b4 Q 0.457 → 0.449 — negligible there; the patch's value is principled (no phantom draws) but it has **not** been match-gated yet.

---

## 7. Hypotheses tested and ruled out

Each row: hypothesis → experiment → verdict. ("Fresh" = new process, empty tree, full game move history supplied via UCI `position … moves`.)

| # | Hypothesis | Experiment | Verdict |
|---|---|---|---|
| H1 | Inherited-tree contamination (stale visits/proofs from reuse) | Fresh search on Exhibit A (wtime 366s) | **Ruled out.** Still b4: 6192/6776 sims, Q=0.457. |
| H2 | Mode-C-specific PUCT allocation | Legacy AB search, same position/net | **Ruled out.** AB also picks b4 (nn=6402, hits=4952 — cache works fine in AB). |
| H3 | v3-heads / Dueling-Q FPU misfire | v2 net (no v3 heads), Mode C | **Ruled out.** v2 also picks b4 (3820/6550 sims, Q=0.445, prior 0.167). |
| H4 | PV-cycle bug determines the move | Patched build (§6.1+§6.2) | **Ruled out.** PV sane (depth 17), still b4. |
| H5 | Cycle-draw leaves inflate blunder Q (§6.2) | Cycle-leaf patch A/B | **Ruled out as primary cause.** Q 0.457→0.449, choice unchanged. Minor contributor at most. |
| H6 | SF-bins/WDL/Dueling heads are a free verifier | Signal probe (§3–5 tables) | **Ruled out.** All heads rank blunders first (Exhibits A/C); Dueling-Q alone gets Exhibit B narrowly (0.554 vs 0.504) but search overrules it. All heads share the trunk — not independent. |
| H7 | Cheap material AB veto catches blunders | Ported `probe_ab` PVS+SEE-qsearch (symmetric PST eval) as root veto; caps 200k/1M/3M/10M nodes on Exhibit A | **Ruled out as designed.** Cheap best = h5 (correct direction!) at +65cp, but b4 scores +55…+45cp even at depth 12/10M nodes — margin 10–20cp ≪ 200cp veto threshold. King-march refutation lands ~ply 15–20, beyond material-AB horizon. (First implementation also had a budget bug: chosen-move rescoring starved phase-1's cap and returned no verdict; fixed with sub-cap + split rescoring.) |
| H8 | Visit floor at root flips choice | Floor forcing top-6 prior moves to budget/div sims, div ∈ {20,10,5} | **Partial.** Mechanics work exactly (div20: alternatives 319v, h5 Q 0.300→0.382). Stronger floors *regress* alternative Qs (div5: h5 0.303@1097v — deeper subtrees converge to the NN's biased values) and blunder Q *rises* (0.449→0.473). No flip on A/B. |
| H9 | Ply-1 opponent floor (force opponent replies in candidate subtrees) | Same floor at depth-1 nodes, div20/div10 + mode4 | **Ruled out, harmful.** Blunder Q rose further (b4 0.495–0.545, Re6 0.638): forcing breadth at opponent nodes makes the *mean* backup more optimistic (refutation share diluted), opposite of minimax. Reverted. |
| H10 | Minimax re-scoring over existing tree (mode4) | Post-search minimax (depth 16, visited edges ≥1, cycle→est, memoised) over mode-2 pool; alone and with div5 floor | **Partial.** Flips Exhibit C (nf6-class). Does **not** flip A/B: explored refutation lines either absent from the tree or their leaf estimates are still optimistic. |
| H11 | Pool-gate exclusion is the whole story | Modes 2/3 on all exhibits | **Ruled out as whole story.** Explains Exhibit C only. On A/B, correct moves' Qs are genuinely lower in Lily's estimates, gate or no gate. |

**Confirmed mechanisms (evidence-backed):**

- **M1 (gate exclusion):** robust-Q's ≥½-max-visits pool discards statistically solid #2 moves whenever the favourite holds >⅔ of sims (nf6: excluded by 47 visits despite higher Q). Mode2 (absolute floor `max(32, total/50)`), mode3 (top-3 by visits), and mode4 (minimax over mode-2 pool) all flip Exhibit C at 4000 nodes (verified via UCI `go nodes 4000`: mode1 → `d5f6`, modes 2/3/4 → `d1e1`).
- **M2 (starvation):** alternatives routinely finish searches with 1–7% of root sims (Exhibit A: ~100/6800; Exhibit B: Be6 243/4100 despite highest prior). Selection scores at search end are knife-edge (Exhibit A div20: b4 0.455 vs h5 0.446 vs g4 0.447 in Q+U terms) so PUCT never reallocates; low-visit Qs stay shallow-leaf reflections.
- **M3 (mean-backup dilution):** root Q is a visit-weighted mean over opponent replies chosen by PUCT exploration, not minimax. A refutation reply explored at 2% weight barely moves the mean even when its line is losing for the mover. (Mode4 minimax re-scoring is the post-hoc version of the fix; it helps only when the refutation subtree was explored deeply enough — see H10.)
- **M4 (eval/depth blindness):** in Exhibits A/B every head misranks the candidates at the root-child level (static evals), and backed-up values stay wrong at reachable depths. SF refutations need depth ~19–22 with a consistent eval. This is the binding constraint and matches the repo's earlier depth analysis (`docs/search-depth-brainstorm.md` §1–2: depth ≈ ln(nodes)/ln(EB); at 550 evals/s no selection rule inside "one full forward per node" reaches depth 15–25).
- **M5 (sims-cap waste):** in reused trees most sims terminate at expanded nodes without NN evals (Exhibit B ply65: ~23k sims, 2,894 NN evals), so "more sims" ≠ deeper. Flagged independently in the brainstorm doc's anomalies.

---

## 8. How Stockfish avoids this (external reference)

From the SF19 source (`search.cpp` root loop, `timeman.cpp`):

1. **Iterative deepening + aspiration windows.** Each iteration searches *all* root moves (ordered by previous iteration), with a window around the average score; fail-high/low re-searches widen the window. Best move = highest score at the last completed depth. A move cannot be starved: late root moves are reduced but re-searched whenever they raise alpha.
2. **Minimax backup.** PVS null-window probes exist precisely to find refutations cheaply; pruning (LMR, futility, ProbCut, null-move, singular extensions…) is guarded and re-searched on challenge. The root score *is* the opponent's best-reply value, not a visit mean.
3. **Stability-aware time management.** `fallingEval` (clamped 0.576–1.728), `timeReduction` (best-move stability over iterations), `bestMoveInstability = 1.077 + 2.229·totBestMoveChanges/threads`, effort interpolation by nodes — total time = optimum × fallingEval × reduction × instability × effort. When the best move keeps changing or eval is falling, SF searches significantly longer. Lily's allocation is position-blind.
4. **µs incremental NNUE eval** (king-bucket HalfKP-style features → king activity is first-class, unlike a back-rank-preferring PST or stm-relative tokens), TT + correction histories (pawn/non-pawn/minor keys learn systematic eval biases online).

The transferable lessons are (1) no starvation by construction, (2) minimax rather than mean values at the root, (3) spend time when the position is unstable/critical, (4) cheap consistent eval ⇒ depth. Items (1)–(3) have Mode-C-feasible approximations (tested: floor ≈ (1), mode4 ≈ (2) post-hoc, (3) not yet prototyped); item (4) is the Mode D project (§11).

---

## 9. Fixes implemented in the working tree (uncommitted, exp-gated)

All changes are in the local working tree on top of HEAD `888eff3`; the release binary used for game 2 does **not** include items 2–5 (it was built after item 1 only). Experimental builds were made under a separate `CARGO_TARGET_DIR` so the running game binary was never overwritten.

| # | Change | Where | Default | Evidence |
|---|---|---|---|---|
| 1 | PV traversal cycle guards (`pv_depth`, `pv_line`) | `src/fast_search.rs` | on | Exhibit A PV sane (depth 17); unit test `pv_traversal_stops_at_dag_cycle` |
| 2 | Cycle-leaf value = repeated node's estimate (was flat 0.5) | `src/fast_search.rs` search_c | on (in source) | Q_b4 0.457→0.449; needs match gate |
| 3 | Live UCI info lines (depth/score/PV + `lily_*` extras) | `fast_search.rs`, `src/bin/uci.rs` | on in UCI | telemetry used throughout this doc |
| 4 | Root visit floor (top-6 by prior, target budget/div, div=20) | `search_c`, opts `root_floor_topk/div` | **off** by default (gate §14); env `LINN_C_ROOT_FLOOR[_DIV]` | §7 H8; puzzles −2/1000, matches +1pt/60 (neutral) |
| 5 | Root modes 2/3 (pool rules in `pick_best_c`) and 4 (minimax re-scoring, `CTree::minimax_root_values`) | `fast_search.rs` | **off** (default still 1); env `LINN_C_ROOTQ` | flips Exhibit C; puzzles vs baseline: mode2 194, mode4 194 vs 196/200 (noise, ceiling subset) |
| 6 | Cheap material-AB root veto (`cheap_ab_root`, symmetric PST, budget-split rescoring) | `fast_search.rs` | **off**; env `LINN_CHEAP_VETO[_CP]` | never fires on known blunders (H7); kept as experiment harness |

New tests: `pv_traversal_stops_at_dag_cycle`, `ctree_pv_line_and_info_string`, `cheap_ab_root_picks_h5_over_b4` (asserts direction/depth only — margin is 10cp, veto correctly silent), `root_floor_guarantees_top_prior_visits`, `pick_best_c_mode2_mode3_pool_rules`, `sfhead_signal_diagnostic` (print-only signal probe). Full lib suite: 98 passed, 1 ignored (nf6 at its 400-node budget — see §5 note).

Env toggles (existing pattern in `puzzles_fast`/`match_fast`): `LINN_C_ROOTQ`, `LINN_C_ROOT_FLOOR`, `LINN_C_ROOT_FLOOR_DIV`, `LINN_CHEAP_VETO`, `LINN_CHEAP_VETO_CP`, `LINN_CHEAP_AB_NODES`, `LINN_C_DEBUG_ROOT`, `LINN_UCI_STATS`, plus pre-existing `LINN_C_MATE1/SOLVER/REUSE/WIDEN/Q_FPU/Q_OFFSET/Q_ALPHA/ERR_CPUCT`.

**Puzzles gate status at time of writing:** first-200 subset @400 (baseline 196, +floor 195, +mode2 194, +mode4 194) — near-ceiling, differences are 1–2 puzzles = noise. Full-1000 runs for the four configs were in progress when this doc was written; results are **not** included here. Canonical references: v2 net scored 984/1000 @400 (mode C + robust-Q) in prior work.

---

## 10. Open questions for brainstorming

Ordered roughly by expected value. For each: why we think it might matter, and what we already know that constrains it.

1. **Minimax backup *during* sims, not post-hoc.** Mode4 minimax-over-tree only helps when refutation subtrees were explored. What if backup itself were damped-minimax (e.g. backed value = 0.35·mean + 0.65·best-child-minimax, echoing the legacy AB search's damped backup)? How to keep PUCT selection stable when values are no longer simple means (edge `w` becomes path-dependent)? Any published analogs (MCTS-minimax hybrids, "minimax backup" in Lc0 forks)?
2. **Root tournaments / iterative deepening over root moves.** SF searches every root move to the same depth each iteration. MCTS analog: rounds where each candidate root move's subtree must reach a visit/depth quota before the next round (successive halving?). Our floor is a one-shot version; div5 showed deeper alternative subtrees converge to NN-biased values under mean backup — would tournament + minimax backup (Q1) behave differently? What allocation schedule (e.g. median-elimination) fits a fixed NN budget?
3. **Opponent-node selection.** At opponent nodes, PUCT explores by UCB — refutations get sims roughly ∝ their prior×bonus, not ∝ refutational strength. Should opponent selection become explicitly minimax once a node has enough visits (choose min-Q child, with ε exploration)? Risks: losing the exploration that finds refutations in the first place; interaction with solver proofs?
4. **Stability-triggered second stage (SF timeman analog).** Within the *same* total budget: snapshot root ranking at 25%/50% of sims; if the leader changed or the Q margin is < ~0.05, focus remaining sims on the top-3 candidates (subtree sims, not just root visits) and re-choose by minimax. nf6's margin was 0.015 (would trigger); b4's was 0.07+ (confident-wrong — would not). Is there a better criticality signal (e.g. err_head disagreement between wp and SF-bin heads at root children, prior-vs-Q disagreement, PV instability across snapshots)?
5. **Root-choice statistics.** The half-max gate is a crude reliability filter. Alternatives: lower-confidence-bound on Q (`Q − k/√visits`), Wilson/Beta posterior comparisons, "must exceed favourite's Q by δ(visits) to flip". Mode2's absolute floor is one point in this space; is there a principled estimator that flips nf6 (ΔQ=0.015 at ~1300 visits) but not b4 (ΔQ=−0.07 at ~100–3000 visits depending on floor)?
6. **Solver propagation on DAGs.** Current propagation is leaf-up along sim paths, conservative under cycles, plus exact Draw stamps from real-history repetitions. Can cycles create false Wins/Draws (e.g. a node proven Draw because all children are known, where one child's proof route passes through the node itself)? Would a retrograde fixpoint with cycle-aware semantics (typical game solving on graphs with draws) change any root choices in the exhibits? (In all exhibits the relevant root children were `solver=Unknown`, so this is a correctness audit, not an observed cause.)
7. **Repetition semantics inside search.** Options for first-repeat-in-path: flat 0.5 (original), repeated node's estimate (current patch), tabu re-selection (forbid the cycling edge this sim and pick next-best), or draw only on *second* repeat. Which is least exploitable by PUCT? Tabu re-selection seems attractive (forces sims into fighting lines) — any downsides (selection loops, visit starvation of cycle edges that are genuinely drawing resources)?
8. **Tree-reuse visit inflation.** Root visits at choice time can be ~8× the move's NN budget (inherited + re-traversed sims), which also inflates the mode-2 threshold and distorts pool gates. Is decay ×0.5 per move the right model? Should root choice use *this-search* visit deltas (snapshot at search start) instead of cumulative counts? And the related sims-cap waste: should sims terminating at proven/expanded nodes not count toward the sim cap (brainstorm doc Phase-0 item)?
9. **Policy prior concentration.** Blunder priors were 0.69 (sac), 0.81 (Be4), 0.30 (b4 — not extreme). PUCT multiplies prior into UCB; a miscalibrated prior both directs sims and (via visits) the pool gate. Would prior tempering/smoothing at the root (e.g. prior^0.5 renormalized, or a minimum prior mass for all root moves — Dirichlet-style but deterministic) robustify choice? How do other MCTS engines handle root prior audits?
10. **Uncertainty-aware choice using `err_hat`.** The error head flagged alternatives as *more* uncertain in Exhibit A (err 0.35–0.46) than the blunder (0.20) — opposite of useful there; in Exhibit B the correct moves had err≈0.02–0.04 vs blunder 0.124. Is err_hat calibrated enough to penalize high-error subtrees at root choice, or is it noise? (Currently only modulates c_puct.)
11. **A better cheap verifier.** Material AB fails on horizon, not direction (it ranked h5 first on Exhibit A). What cheap eval features would make a depth-12–16 verifier catch king-march/interposition refutations — tapered PSTs with endgame king centralization, passed-pawn/weakness terms, mobility — and can they be fit cheaply (e.g. logistic PSQT probe fit to PAWN's logit on existing shards, minutes to train)? Prior attempt (Draft B, §11) died as an *allocation* mechanism; as a *veto-only* signal with a large margin it was never tested with a decent eval. Note the cautionary internal result: a PSQT static-fit experiment in the predecessor engine was rejected by its play gate ("statics-fit diverges from play").
12. **Distilled student (Mode D) — critique the plan.** Design (from `docs/search-depth-brainstorm.md` §3/§8): train a µs-cost student (NNUE-lite incremental accumulator, or a mini-PAWN dim96/L6 at ~3200 evals/s drop-in), SF-style ID-PVS over it, PAWN verifies top-2/PV leaves within ≤25% of move time. Kill criteria: student↔teacher wp correlation <0.85–0.9. Existing assets: training shards with SF labels (~56M rows), a proven NNUE inference crate from a predecessor engine (87ns forward / 254ns incremental, but its standalone play was −178 Elo vs Mode C — eval quality, not search, was the gap), GPU (RTX 4060) used for training at ~5–7k pos/s. Is distilling to PAWN's logit (consistent arbitrator) vs SF values (stronger teacher) the right label choice? What student architecture gets corr ≥0.9 cheapest?
13. **Batched/GPU inference.** Batching on CPU is measured flat; on GPU, transformer forwards batch extremely well (training throughput suggests 10–50× inference evals/s). Lc0-style batched PUCT would change the depth equation without a student. Fairness/competition rules aside (our matches are 1-core comparisons), is there a CPU-only batching trick we're missing (e.g. sibling/trunk sharing across the 2-ply frame flip — measured dead zero-shot: parent bilinear scores rank child replies at 12.6% top-1 agreement)?
14. **Draw-score asymmetry in lost positions.** When Q≈0.3, lines that loop to draws (Q→0.5) are genuinely attractive *if* the loop is forcible against best play. Our cycle handling (§6.2) approximates this. Is there a cleaner game-theoretic scoring (e.g. value = mean Q but root choice by "score improvement over root estimate" with repetition lines discounted by opponent deviation probability)?

---

## 11. Prior related work inside the repo (so you don't redo it)

- **`docs/search-depth-brainstorm.md`** (2026-12-10): the depth equation, measured eval costs, dead zero-shot shortcuts (early-layer exits: wp corr ≤0.16 at layer 6/8; parent-frame move ordering: 12.6% top-1), crude material-AB probe speeds, full Mode D design, and Phase-0 quick wins. §8 addendum: NNUE post-mortem from a predecessor engine and ranked alternatives.
- **Draft-B experiment (dead):** lazy-expansion Mode C — heuristic priors + material value for draft nodes, PAWN promotion at visit thresholds. Bought ~5× sims and +2–4 PV plies at equal wall time but puzzles fell 975/984 → 934/939 (@200/@400); v2 clean-reset variant 929/946. Diagnosis: promotions consumed 399/400 of the NN budget, so *which* nodes got NN evals was chosen by draft-guided selection — allocation contamination. Worktree kept at `/tmp/opencode/lily-draftB` (branch `variant/draft-b`), do not merge. **This is the cautionary precedent for any "cheap search guides expensive search" proposal: use cheap signals only as veto/arbitration, never as the allocator, unless gated.**
- **Robust-Q adoption (prior SPRT):** mode1 replaced most-visits after puzzles +3..+9 (@64–400) and match_fast .885→.940 @200. Any pool-rule change must beat that bar, not just fix nf6.
- **Mode C vs AB:** Mode C beat the legacy AB hybrid ~+120 Elo head-to-head at blitz (SPRT, 76 games) despite AB's batching.

## 12. Reproduction guide

Machine paths (this workstation; for orientation if absent):

```text
repo:            (working dir) — Rust crate `linn`, binaries in src/bin/
  uci            the engine (default net nets/lily_v2.bin, Search=c)
  puzzles_fast   <net> <puzzles.csv> --mode=c [--limit=N] [--workers=N] [--fast-budget=N]
  match_fast     <net> --mode=c --levels 2500 --games=N --workers=8 --fast-budget=400 \
                 --stockfish=<sf19 path> [--seed=S] [--out=file.jsonl]
  probe_ab       crude material PVS timing probe (no net)
nets:            nets/lily_v2.bin (champion), nets/lily_v3.bin (Stage-1, gitignored, local-only;
                 provenance in nets/lily_v3.bin.provenance.txt)
stockfish 19:    /home/vedant/sf-src/src/stockfish   (run with cwd=/home/vedant/sf-src/src so it finds nn-*.nnue)
puzzles:         /mnt/games/linn-trackb/data/puzzles.csv
training runs:   /mnt/games/lily_v3/runs/{s0-10m,s2-full,s2-tail}/  (v3 checkpoints/logs)
```

Build: `cargo build --release --bin uci --bin puzzles_fast --bin match_fast` ·
Tests: `cargo test --release --lib` (98 passed, 1 ignored at time of writing).

Minimal reproductions (fresh process each):

```sh
# Exhibit C (nf6), v2 net, 4000-node budget — mode1 picks d5f6, modes 2/3/4 pick d1e1:
printf 'uci\nsetoption name Net value nets/lily_v2.bin\nisready\nposition fen r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20\ngo nodes 4000\nquit\n' \
  | LINN_C_ROOT_FLOOR=0 LINN_C_ROOTQ=1 ./target/release/uci
# (piping quit immediately after go is safe: finite searches defer quit until bestmove)

# Exhibit A (b4): needs the 58-ply game prefix — use position fen instead (history-free):
#   position fen 8/p1p1bkpp/PpP5/4p3/2P4P/5pP1/1P1B1P2/6K1 w - - 1 30
#   Net=lily_v3, go nodes 6400; LINN_C_DEBUG_ROOT=1 prints the candidate table
#   to stderr; all root modes pick b2b4.
```

Full game records (PGN + per-move JSON with candidate tables) from the two exhibit games were written by the runner to `games/stockfish_vs_lily_*.pgn/.json` in the repo.

## 13. Glossary

- **Sim** — one root-to-leaf PUCT traversal + backup. **NN eval / nn** — one net forward (cache miss). Sims ≥ nn always in Mode C; the gap is sims terminating in the existing tree.
- **Q** — backed-up mean win probability of an edge (parent-stm perspective), `w/visits`. Root `score cp` in UCI output = `400·logit(Q)` (display only).
- **Prior** — NN policy probability of a move at expansion. **FPU** — first-play urgency value assigned to unvisited edges.
- **Robust-Q** — root rule mode 1 (pool = ≥½ max visits, then best Q). **Pool gate** — that eligibility filter.
- **Mode D** — planned successor architecture: distilled cheap student eval + SF-style alpha-beta, PAWN as verifier (brainstorm doc §3).
- **Draft B** — dead lazy-expansion variant (§11); cited as the allocation-contamination precedent.

---

---

## 14. Update (same day, after external review): Exhibit B reclassified, patch package v2

External review (Lc0/KataGo/Monty/Princhess-informed) flagged four holes; all four verified against code, and Exhibit B was probed directly. Findings:

**Exhibit B is a shallow tactical/backup miss, not a depth-20 wall.** Static wp along `31.Re6 Qa1+ 32.Kg2 Nf5`: 0.571 (root) → 0.525 (after Re6, White perspective) → 0.398 (after Qa1+) → 0.407 (after Kg2) → 0.317 (after Nf5). Qa1+ is Black's #2 policy reply (prior 0.287, top is Qg5 0.477) — not policy blindness. Re6's backed Q nevertheless *climbed* 0.525 → 0.575 over 3,550 visits: mean-backup dilution + frontier-leaf optimism. Cheap material AB **does** catch Exhibit B: best=Be6 (correct) at −5..−15cp vs Re6 −140..−120cp, depth 5–8 (200k–3M node caps, 0.08–1.4s) — margin 115–135cp, vs Exhibit A's 10–20cp. A veto threshold of **100cp** (lowered from 200cp) fires correctly on B and stays silent on A. Exhibit B therefore belongs to a third, shallower class: *refutation exists within tactical depth but PUCT allocation/backup doesn't find it.*

**Verified code-level holes (in addition to §7):**

- **Stale transposition edge Qs.** `edge_q_c` returns frozen `w/visits` whenever visits > 0, ignoring the child's current backed estimate `1 − child.est_wp01()`. A child refuted via another transposition parent keeps its optimistic edge value until sims re-traverse that exact edge.
- **Zero-eval sims inflate caps and gates.** The sim loop cap (`8·budget + 1024`) counted *all* sims, including those terminating at expanded/proven/cycling nodes; Exhibit B ply 65 (23,343 root sims vs 2,894 NN evals) hit that cap regime. Root visit totals (hence both pool gates) are inflated ~8× by zero-eval traversals. Also, reuse decay halves counters only at the new root node — deeper counters stay large and skew `U` inside reused subtrees.
- **Dueling-Q is a one-way brake.** `edge_fpu = min(fpu, q_init − 0.05)` only affects *unvisited* edges (`visits==0 && child.is_none()`); after one visit the mean takes over entirely. On Exhibit B, Be6 beat Re6 on both Dueling-Q (0.554 vs 0.504) and prior (0.392 vs 0.214) yet starved to 243 visits.
- **PV-cycle bug (§6.1) confirmed telemetry-only** — patched build still picks b4.

**Patch package v2 (implemented in working tree, exp-validated, not defaulted):**

| Patch | Mechanism | Exhibit results | Puzzles (first 200 @400) |
|---|---|---|---|
| Tabu re-selection on cycles | Mask cycling edge ≤8 retries/sim, pick next-best so sim reaches a fighting leaf | (in all tests below) | alone (mode1, floor off): **196/200 = baseline** |
| Productive-sim cap | Only sims that spend NN evals or grow the tree count toward `8·budget+1024`; hard cap 8× beyond | (same runs) | included above |
| LCB root choice (mode 5) | Fresh-visit deltas (snapshot at search start), Welford variance via new `EdgeC.w2` (decay-scaled with `w`), pool fresh-visits ≥16, argmax `Q − z·σ/√N`, z=1.0 (`LINN_C_LCB_Z`) | nf6 → **Rxe1** ✓ (both floor settings); b4/Re6 unchanged | mode5+floor0: 195/200; mode5+floor6: 192/200 |
| Cheap veto threshold 200→100cp | `cheap_ab_root` (budget-split rescoring, §7 H7 fix) | Re6 → veto fires, **Be6** ✓; b4 silent ✓ | package+veto@100: 192/200 (= package without veto) |

Baselines for reference (same subset/binary family): mode1 floor-off 196/200, mode1+floor 195/200, mode2+floor 194/200, mode4+floor 194/200. All differences ≤4 puzzles on a 98%-ceiling subset = noise (σ≈2.4 puzzles).

**Full gate results (added after §14 first written; same package binary, env-only configs):**

| Gate | mode1 floor-off | mode1 +floor | mode2 +floor | mode5(LCB) +floor |
|---|---|---|---|---|
| Puzzles 1000 @400 | **976** | 974 | 973 | 973 |
| `match_fast` vs SF2500 (UCI_LimitStrength, 50ms), 60 games seed-paired | +57 =3 −0 (0.975) | +59 =1 −0 (0.992) | +57 =1 −2 (0.958) | not run |
| Full-10,000 puzzles (pre-package binary, mode1/floor-off) | 9737/10000 (97.37%) | — | — | — |

Paired discordance (same task seeds; SF movetime replies are timing-nondeterministic so openings diverge after ply ~8): floor vs no-floor = net **+1.0pt/60** (3 draw→win upgrades, 1 win→draw downgrade); mode2+floor vs no-floor = net **−1.0pt/60** including the only win→loss conversion. SF2500-at-50ms loses ≥95% to this engine, so match perf/Elo extrapolations (3045–3330) are ceiling artefacts — only the paired diffs are informative, and they are small.

**Decision (2026-12-11):** no root-rule default change. `root_mode` stays 1 (robust-Q); the visit floor's lib/UCI default is **off** (`root_floor_topk=0`, env `LINN_C_ROOT_FLOOR` enables) — its gate evidence is neutral (puzzles −2/1000, matches +1pt/60) and does not clear the adoption bar that robust-Q itself cleared (+3..+9 puzzles, SPRT). Modes 2/3/4/5 and the cheap veto remain env-gated experiments (`LINN_C_ROOTQ`, `LINN_CHEAP_VETO`); the veto@100 nevertheless correctly flips Exhibit B in isolation. Tabu re-selection, productive-sim cap, cycle-leaf estimate, and PV guards stay always-on in code: puzzle-neutral at subset (196=196) and full scale (976 includes them), and each removes a demonstrated pathology. The nf6 gate-exclusion case remains unfixed *by default* — mode2/4/5 fix it — accepted because aggregate evidence for those modes is neutral-to-slightly-negative; revisit if a larger paired sample (e.g. vs SF2900+ or direct H2H SPRT) shows a real edge.

**Revised fix priorities:** (1) gate LCB/mode2 + floor on full-1000 + paired `match_fast` vs SF2500; (2) recursive (KataGo-style) backup with power-mean/softmax damping — the in-search version of mode4, which also subsumes the stale-edge fix since edges would read child values directly — prototyped next, not yet implemented; (3) stability-aware budget (SF timeman analog) via two-stage search with fresh-visit snapshots (LCB infrastructure now exists to support it); (4) Mode D student trained on **SF labels** (not PAWN logits — distilling PAWN would clone its b4 blindness), king-bucketed features.

**Blindspot status (checked 2026-12-11 after the gate):** (i) nf6 — the cheap veto at 100cp flips it under default mode 1 (cheap: Rxe1 −55cp vs sac −260cp, depth 5, margin 205cp; verified via UCI `go nodes 4000`, control without veto still picks the sac). (ii) The predecessor engine's `blindspots.epd` avoid-move set (35 positions, `/mnt/data/lily/blindspots.epd` on this machine): default LiNN v3 (mode 1, floor off) @4000 nodes avoids the annotated bad move in only **21/35** — still blind on 14, disproportionately king-move avoids (e1e2, h8d8, e8e7, e8f8, d8d7, f8e8, d8c7, h1g1…). The package config (mode5 LCB + floor + veto@100) run over the same set (4000 nodes/position) avoids **24/35** (net +3 vs default): it flips e1e2, h8d8, d8d7, g3h4 and c8e6 to OK, but regresses g8h6 and d2d3 (default OK → package BLIND); still blind on 11, mostly king-move avoids (e8e7, e8f8, f8e8, d8c7, h1g1, d7e6, d1c2, f6f5, h3f4, g8h6, d2d3). Caveat: avoid-move EPD is a coarse binary metric at a single budget — directional evidence only, not a gate; the veto/LCB mechanisms that flip several of these (king-move tactics) are the same ones that regress two others, which is exactly the aggregate-neutral picture from the puzzle/match gates. The in-repo regression marker (`regression/nf6-sac-blindness.md`) has been updated with the same status.

## 15. Update (same day, later): clean ablation, subtree dump, recursive backup + PV injection implemented

**Blindspot ablation (old binary, v3 net, 4000 nodes/position) — the package's regressions were the veto's, not LCB/floor's:**

| Config | Avoided | Flips vs default | Regressions vs default |
|---|---|---|---|
| default (mode1, floor off) | 21/35 | — | — |
| veto@100 only | 21/35 | e1e2, d8d7 | **g8h6, d2d3** |
| mode5 (LCB, old z=1.0, floor 0) only | **24/35** | c8e6, d7e6, g3h4, h8d8 | e4d5 |
| package (mode5+floor+veto) | 24/35 | e1e2, h8d8, d8d7, g3h4, c8e6 | g8h6, d2d3 |

So `g8h6`/`d2d3` regressed because of the hard veto's crude PST overrides; mode5 alone matches the package's 24/35 with a different (single) regression. This motivated replacing the hard veto with a verifier (below).

**Exhibit B subtree dump (`LINN_C_DEBUG_SUBTREE`, new — answers the ply-2/3 question):** PUCT allocation to `Qa1+` is *not* the problem (1653/3470 visits at the Re6 node, Black backed Q 0.438). The failure is one ply deeper: after `Qa1+ Kg2`, Black's best reply `d6f5` (Nf5, prior 0.659) gets only 263 visits with backed meanQ(Black) **0.313**, while `d6f7` (Nf7, prior 0.069) absorbs 1309 visits at meanQ 0.471. Nf5's child raw eval is 0.317 (White stm — great for Black), but its backed mean is 0.687 White: below Nf5, `Be4` takes 260/263 visits at meanQ 0.693 White, and the node after Be4 backs Black at 0.307 vs a raw eval of 0.577. I.e. the NN leaves a few plies below `Nf5 Be4` systematically favour White (SF scores the position −542 for White), so Black's PUCT walk learns to abandon Nf5 — classic frontier-leaf optimism, but *in the leaves*, not just the backup. Recursive β=6 revalues correctly from child `q_backed` (Nf5 recQ 0.646 vs mean 0.452; Re6 root recQ 0.468 vs mean 0.571), yet Be6 also drops (0.436→0.405), so **B still picks Re6 under β0/β6/inject/inject+β6** — the cheap PV against Re6 (`Qa1+ Kg2 Nxd5 …`, margin 125cp damped) is also NN-rejected below (`c6d5` backs White 0.89). B is therefore deeper eval blindness than the §14 reclassification suggested: a hard veto flips it (cheap root ranking is right), NN-adjudicated injection does not.

**Exhibit C (v2 net, 4000 nodes):** recursive backup **β0 alone flips nf6 → Rxe1** (the pure stale-transposition/recursive-mean ablation, no softmax needed), as does β6. PV-injection alone also flips it **at 200k cheap nodes** (alarm margin 201–206cp, depth 5, PV prefix exactly `d5f6 g7f6 g5f6 d7g4`); at 100k the probe completes only depth 4 and the depth≥5 alarm gate stays silent — hence the injection node default is 200k (~0.06s). On the **v3 net the default already picks Rxe1**, so C results are only meaningful on v2. **Exhibit A flips under no config** (β0/β6/inject all still b4; damped cheap margins 3–20cp) — unchanged, eval blindness beyond horizon.

**Implemented (all env-gated, shipped defaults unchanged):**

- **Recursive softmax backup** (`LINN_C_RECURSIVE_BACKUP=1` or `LINN_C_BACKUP_BETA=<β>`; β=0 ⇒ pure recursive mean): `NodeC.q_backed` (+valid flag), recomputed leaf-up along the sim path as `(v_raw + N_tot·Q_children)/(1+N_tot)` with `Q_children` the `N_e·e^{β(v−v_max)}`-weighted mean of children's current backed values (solver values exact, unlinked edges fall back to frozen mean). `edge_q_c`, root choice, live telemetry and minimax frontier all read `q_backed` when enabled — a refutation found via a transposition sibling now propagates to every parent immediately. Stale `q_backed` from a previous recursive search is cleared when a later search runs with it off. Unit test: `recursive_backup_softmax_promotes_best_child`.
- **PV-injection verifier** (`LINN_C_PV_INJECT=1`, `LINN_C_PV_INJECT_CP` default 100, `LINN_C_PV_INJECT_NODES` default **200k**, `LINN_C_PV_INJECT_PST` default 25): at ~80% of the NN budget, `cheap_ab_root_pv` (damped PST, TT-walked refutation PV ≤8 plies) probes the interim leader; on a ≥threshold alarm it force-expands the PV into the tree (~1 NN eval/new node), backs it up (incl. `q_backed` recompute), and the final ~20% of search adjudicates — **no hard override**, so false alarms cost a few evals, not the move. Flips C (v2); does not flip B (above) or A.
- **LCB variance floor** (`LINN_C_LCB_SIGMA0`, default 0.20, used by mode 5): pooled variance `(SSD + 16σ₀²)/(N+16)` — at the 400-node gate this stops σ→0 collapse on 16 similar fresh sims. (The floor-spends-30%-of-budget confound at 400 nodes stands: keep floor div larger or topk smaller as budget shrinks.)
- **Debug**: `LINN_C_DEBUG_SUBTREE="e1e6,f6a1,g1g2"` dumps any node's edge table (visits/meanQ/recQ/prior/child est+q_backed+raw).
- **Gating harness**: `puzzles_fast --misses-out=misses.csv` writes the unsolved set in reloadable CSV shape (hard-set gate from the 263 full-10k misses); `match_fast --sf-nodes=N` plays **full-strength SF under a deterministic node cap** instead of LimitStrength+movetime (calibrate N to a ~50% Lily score before trusting SPRT-scale diffs; not yet calibrated).

**Gate results for the new mechanisms (v3 net, 4000 nodes/position; flips/regressions vs the dev-binary default, which reproduced the old default exactly at 21/35):**

| Config | Blindspots | Flips vs default | Regressions | Puzzles 200 @400 |
|---|---|---|---|---|
| default (mode1) | 21/35 | — | — | 196/200 |
| recursive β=0 (pure recursive mean) | **22/35** | d7e6 | **none** | 195/200 |
| recursive β=6 (softmax) | 21/35 | d7e6, d8d7 | a1d1, e4d5 | 196/200 |
| PV-injection only | 21/35 | none | none | 196/200 |
| PV-injection + β6 | 21/35 | d7e6, d8d7 | a1d1, e4d5 | 196/200 |
| mode5 LCB + σ₀ floor (new) | 23/35 | c8e6, d7e6, g3h4 | e4d5 | 195/200 |
| mode5 LCB old (z=1, no σ₀, §14 binary) | 24/35 | c8e6, d7e6, g3h4, h8d8 | e4d5 | 195/200 |

Reading: **β=0 is the clean win on blindspots** (+1, no regressions) and flips Exhibit C on v2 — the stale-edge fix alone, exactly as the β=0 ablation was designed to isolate. β=6's softmax buys a second blindspot flip but pays with two regressions (a1d1, e4d5) — at β=6 a ~30-visit refutation's 3–4.5× per-visit leverage cuts both ways on this king-move set. Injection alone changed no blindspot outcomes (21/35, zero flips/regressions): it neither helps nor harms here, consistent with B (NN leaves reject the injected line) vs C (fresh line, NN agrees). The σ₀ floor did **not** help blindspots (23 vs old 24 — lost h8d8) and mode5new subset puzzles = 195/200 (mode5new+β6 also 195) — no measured benefit anywhere; keep σ₀ only as crash-guard against variance collapse, not a selling point. Injection is puzzle-neutral too (196/200 both with and without β6).

**Full-1000 puzzles @400 (completed):** default **976**, β0 **977**, β6 972 — all within noise of each other (σ≈5) and of the pre-package 976; β6 is the only one trending negative (−4, consistent with its blindspot regressions). **Fixed-node calibration + gate (completed):** full-strength SF19 `go nodes` vs Lily@400, 12 games/point: 1k nodes → Lily **0.833** (+8 =4 −0); 5k → **0.292**; 20k → 0.042; (earlier probes: 50k and 500k both 0/12). The ~50% point interpolates to ~2.5k nodes. At 5k nodes (score ~0.3, near-maximal Fisher information), 60 games seed-paired: default +6 =26 −28 (**0.317**) vs β0 +10 =28 −22 (**0.400**) — paired net **+5.0 pts/60**, but with 41/60 discordant games the pairing is weak (games diverge after the sampled opening) and the diff is ~1σ unpaired. **Full-10k puzzles @400 (default): 9737/10000 (97.37%)** in 1723s — exactly the pre-package baseline — and the **263-miss hard set** was extracted (`--misses-out`, reloadable CSV; default scores 0/263 on it by construction, so any solve by a variant is a pure gain on those positions). **Stage-2 deciders (completed):** Hard-set gate on the 263 default misses (default = 0/263 by construction): **β0 solves 22**, β6 solves 34, mode5new solves 13, inject solves 1. Second calibrated match sample at 2.5k nodes (interpolated ~50%; realised default score 0.625): default +19 =37 −4 (**0.625**) vs β0 +29 =24 −7 (**0.683**), paired net +3.5 pts/60 (up 19 / down 12, paired z=1.07; @5k was z=1.35 — combined z≈1.7, pooled 120g: default 0.471 vs β0 0.542). β6's higher hard-set count (34) does **not** translate (full-1000 −4, blindspot regressions a1d1/e4d5) — softmax trades easy-position accuracy for hard-position solves; β0 is the balanced adoption.

**Decision (2026-12-11): β0 recursive-mean backup is now the shipped default** (`SearchCOptions.recursive_backup=true`, `backup_beta=0`; opt out with `LINN_C_RECURSIVE_BACKUP=0`, raise β via `LINN_C_BACKUP_BETA`). Rationale: positive on every metric family (blindspots 22/35 clean, full-1000 977, hard-set 22 solves, calibrated matches +8.5 pts pooled/120g, nf6-v2 flip by default — verified post-flip: default picks `d1e1`, opt-out restores the sac, A/B unchanged), principled mechanism (stale-transposition fix is correct by construction), and the only negative cell is subset-200 puzzles −1 (noise). β>0, injection, LCB σ₀, modes 2–5, and the hard veto stay env experiments (veto remains off; its g8h6/d2d3 regressions are cleanly attributed to it). The hard set is committed at `regression/hard-misses263.csv` for future gates. Caveat: no single metric is ≥2σ — revisit if a larger H2H SPRT contradicts.

**Revised priorities:** (1) finish the gates above, incl. fixed-node SF calibration; (2) Mode D (SF-labelled HalfKA student, king-bucketed) now looks like the only lever for A and for B's below-Be4 leaves — the king-move EPD cluster (14 default misses, mostly king moves; 1-square moves touch 2/68 tokens and Mode C has no check extension/qsearch) remains a representation tell, not a search-configuration problem; (3) if β0's C-flip replicates on puzzles/matches, adopt recursive-mean backup first (β=0), then tune β.

## 16. Mode D v1 built (search skeleton; student training launched)

Built per `docs/search-depth-brainstorm.md` §3/§6 (v1 = student AB + root PAWN ordering only; PAWN PV-leaf verification/arbitration is v2, **not** built):

- **`search_d`** (`src/fast_search.rs`): iterative-deepening PVS negamax over the Tier-1 student eval — aspiration windows (depth≥4, ±50 widening), TT persisted across moves in `EvalCtx.d_tt`, check extension, SEE-filtered capture qsearch, LMR (quiet, late moves, fail-high re-search), reverse-futility (depth≤4), null-move pruning (depth≥3, non-PV, non-pawn-material guard, mate-score cap; null board via `BoardBuilder::from_board`), killer/history ordering, mate oracle, winning-repetition guard, UCI `info depth/seldepth/score cp/nodes/nps/time/pv` per completed iteration (+`lily_dnodes/lily_nn` extras). Root PAWN ordering costs 1 eval. Select via UCI `Search=d` / `LINN_SEARCH=d`; env `LINN_D_NODES` sets the student node cap (default mapping: UCI PAWN budget ×500, clamped [50k, 5M]; clock play binds via deadline). Also `--mode=d` in `puzzles_fast`/`match_fast` (cap = `LINN_D_NODES` or fast-budget×500).
- **Student seam**: `student_eval_cp` is today the material+PST probe (placeholder). `SearchDOptions.use_ctx_net_as_student` (`LINN_D_STUDENT=1`) swaps the Tier-1 eval to `ctx.net` forward (wp→cp) — so the trained mini-PAWN drops in by loading it as the engine net, no search changes. Unit-tested (`mode_d_student_net_path`).
- **Measured v1 (placeholder student)**: depth 9 / 1.9M nps / 233ms on Exhibit B at 700k nodes (Mode C PV depth ~9–12 costs ~0.72s at 400 evals). Exhibits: A→`h4h5`, B→Be6 (depth 9; Be4 at depth 8 — SF's #1/#3, blunder avoided either way), C→`d1e1` (v3). **Puzzles 60/200** at both 200k and 700k caps — placeholder-student eval quality is the binding constraint, exactly as the §3 design predicted; the search plumbing is not. **Blindspots 24/35** (flips c8e6, d1c2, d8d7, e1e2, h8d8; regresses a3b2, g8h6) — ties the best Mode-C configs on the avoid metric while collapsing on puzzles, i.e. the EPD set measures blunder-avoidance (material tactics), not move quality.
- **Student training ABANDONED (2026-12-11, same day)**: a dim96/L6 mini-PAWN run on `shards-hf60m-v2` (30M positions, `/mnt/games/lily_v3/runs/mini96-l6`) was launched and then killed at step ~1700/29296 on the user's direction — **the ~1M-param student approach was already tried previously and does not work** (user's prior experiment, consistent with the §8 NNUE post-mortem: eval quality at µs cost, not search plumbing, was the gap; the placeholder-student Mode D puzzles=60/200 above is the same wall from the other side). Do not relaunch student training without new evidence. The `search_d` skeleton and `LINN_D_STUDENT` seam remain in-tree (env-gated, dormant; Mode C default untouched) in case a *proven* cheap eval appears later, but Mode D is no longer an active direction.
- **Not built**: PAWN verification/arbitration (v2), NNUE student (§8C), make/unmake (clone+`play` throughout, as in the probe), correction histories, singular extensions, parallel search.

## 17. Update (same day, later): Gemini external review adjudicated — sawtooth is merged-series divergence; STM-bias ruled out

External review (Gemini, of this doc + a stockfish_vs_lily UI screenshot) proposed two readings of a period-2 waveform starting ~halfway through a game (peaks on the 0cp line, troughs −100…−150cp, strictly alternating per ply): (1) two-engine eval divergence in a merged plot, or (2) a side-to-move optimism / colour-symmetry bug in PAWN (~+60cp/turn). It also proposed three fixes: blend the SF-score head into search utility in wp tails, BFS arena compaction + flatter inc==0 clock curve, and a DAgger-style cooldown fine-tune on own-game losing/endgame positions (+ MLH head in a v4). All claims tested against code/nets/recorded games:

**Provenance confirmed (user): Lily White, waveform from the stockfish_vs_lily UI.** `renderGraph` (`scripts/webui/app.js:71`) plots one point per ply from `S.moves[].info.score_val`, White-normalised (`color==='w' ? s : −s`), clamped ±1000cp, at 42px/1000cp (~24cp/px). The underlying server series is likewise a single merged `last_score_white_cp` updated by whichever engine is searching (`scripts/stockfish_vs_lily.py:574,647`). Assignment is therefore forced: **peaks = Lily White plies (~0cp; ±20cp jitter renders on the zero line at this scale), troughs = Stockfish Black plies (stm +100…150 negated)**. Branch (1) confirmed verbatim — Lily reports ≈equal on every turn while SF reports a sustained ~120cp squeeze for Black: the same M4 signature as the exhibits, no new mechanism. Recorded JSONs show the pattern routinely (e.g. `…-225747` tail SF ≈ −330 vs Lily ≈ −500 alternating; `…-230152` SF dead-equal plies at 0/±2 vs Lily ±5–20).

**STM-bias branch ruled out; Gemini's proposed test is muddled.** Probe: 237 positions (puzzles + game positions + exhibit roots) × {orig, mirror-stm-flipped, mirror-stm-fixed} × both nets (temp binary, since deleted; python-chess `mirror()`).

- *Encoder canonicality is exact.* `encode_board` (`src/pawn_net.rs:1183`) is STM-relative (Black-stm mirrored, colours swapped to stm/opp tokens; castle token stm-first; EP = file only). The stm-flipped mirror feeds identical tokens: **wp and v_anchor diffs are exactly 0.00e+00 (max) on all 237 positions, both nets**. There is no colour-asymmetry bug available in the encoding.
- *`wp(pos) + wp(colour_flipped_pos) ≈ 1` is the wrong invariant if the flip keeps stm colour fixed* — that flipped position is the opponent-to-move twin, so the sum measures tempo/zugzwang, not bias. Stockfish itself: puz3 orig 0cp, stm-flipped mirror 0cp (true symmetry), stm-fixed mirror **mate 7** (SF depth 28). Run naively, the test reports a fake "+734cp STM bias" for v3 — pure artefact.
- *Correct test = calibration vs SF* (279 positions, SF depth 12, `400·logit(wp)` vs SF stm cp). Near-equal subset |SF| < 150cp (n=148): **v2 mean +1.4cp / median +5.6 / sd 229; v3 mean +4.8 / median +26.1 / sd 529** (v3 means outlier-driven). |SF| < 50cp (n=98): v2 median +18.5, v3 median +26.1. By stm colour (v2, |SF| < 150): White-to-move +4.3cp vs Black-to-move −1.5cp — no colour asymmetry. **No +60cp stm bonus exists.** v3 does carry a ~+20cp median near-equal offset (≤40cp peak-to-peak self-play amplitude — not the observed 120–150cp). The real divergence scale is the sd: **229cp (v2) / 529cp (v3)** static disagreement with SF on near-equal positions.

**Gemini scorecard.** Correct and code-verified: wp-gradient flattening arithmetic (100cp costs Δwp 0.062 at 0cp → 0.047 at −400 → 0.025 at −800 → 0.011 at −1200, under `cp = 400·logit(wp)`) — but the exhibit blunders were chosen at Q ≈ 0.45–0.58 where the gradient is *strongest*; flattening explains post-blunder wandering (33.Be4's 23k visits), not the initial blunder (§15: the leaves below `Nf5 Be4` are wrong, not merely flat). The 200k arena wipe (`fast_search.rs:2955`), root-only reuse decay, and `remaining/22` clock (`uci.rs:146`, ≈27s move 1 → ≈7s move 30 at 10+0) all check out — and were already documented in §2.3/§2.4/§14. `v_anchor` is indeed search-unused except as the Dueling-Q anchor (H6 caps the blend idea: the SF head ranks the A/C blunders first — same trunk). The "3300 Elo is a ceiling artefact" point was already made and calibrated in §14/§15 (~2.5k SF nodes ≈ even). King-move blindness was already the §14 EPD cluster. **Superseded by §15/§16:** β0 recursive backup is already the shipped default (`fast_search.rs:1555`; stale-edge class fixed, nf6-v2 flipped, hard-set +22); PV-injection/LCB/floor/veto are built and gated (veto off — g8h6/d2d3 regressions attributed to it in §15); the Mode D student path is already abandoned (§16, user's prior ~1M-param experiment failed) — Gemini's DAgger cooldown is the remaining lever it lands on.

**Revised priorities (unchanged in kind, sharpened):** (1) DAgger-style teacher cooldown — own-game positions (ply ≥40, −100…−600cp collapses, simplified endgames) + `hard-misses263` + blindspot positions/successors, SF depth 18–20 labels, short cooldown from s2-tail; gate on hard-set + blindspots + full-1000. MLH head only in a from-scratch v4, not as cooldown head surgery. (2) Subtree-wide visit decay (the cheap §14 hole) before full BFS arena compaction (DAG remap; benefit unproven — one wipe observed, warm-tree value unmeasured since β0). (3) `v_anchor` utility blend as an env-gated experiment, gated on hard-set *and* full-1000 (β6 precedent: 34 hard solves bought with regressions elsewhere). (4) Clock flattening vs the §8/§14 stability-aware allocation — the latter preferred; either needs clock A/Bs through the web runner (`match_fast` is fixed-node and cannot see clock effects).

*End of handoff. The one-line version for your notes: nf6 is a root-choice bug we can fix; b4/Re6 are eval-and-depth blindness that no root-choice rule fixes — the search is confidently wrong because every signal it has ranks the blunder first at reachable depths.* (§15 refinement: Re6's wrongness lives in the leaves below `Nf5 Be4`, one ply deeper than §14's backup-dilution account — recursive backup fixes dilution, not leaf values. §16: Mode D's skeleton reaches depth 9 at 1.9M nps but its material placeholder solves only 60/200 puzzles, and student training was abandoned (prior ~1M-param experiment failed). §17: the UI sawtooth is merged-series eval divergence (Lily White peaks ~0cp, SF troughs ~−120cp); STM-bias ruled out by SF calibration — the remaining lever is teacher-side training data.)

---

## 18. Update (2026-12-12): solver-picker bug fixed; external replay verified independently

External review (`docs/archive/2026-12-v3-investigations/root-choice-replay-2026-12-12.md`, GPT-5.3 Astra high/max on the 50M weekly quota) reported three findings. All were re-verified locally on revision `f26b1da` + v3 net before acting: (1) **Qh1 exhibit** — after `33…Nh4+ 34.Kh3`, Black's winning `34…Qh1+` (SF −604cp White, #1 at depth 20) has prior 0.0018 and **0 visits** in every fresh search (490 visits to that node from move 32, 2,919 from move 33); forcing 32 visits there (position-specific hack in a throwaway worktree) flips both `31.Re6→c5` and `32.Kg2→Qf1` with bit-identical numbers to the replay doc (Qh1: 836v recQ 0.822 from move 32; 86v/0.900 from move 31; 1v→0.058, 8v→0.226). This extends §15 one node deeper: the leaves below `Nf5 Be4` favour White *because* the `…Nh4+ Kh3 Qh1+` branch is absent — Exhibit B is opponent-node allocation at ply 8 (prior×FPU suppression: `q_init` 0.0251 → FPU clamped 0, U ∝ prior 0.0018), with a shallow-eval trap (first Qh1 eval rates White 0.942). The forcing is oracle knowledge; a *general* opponent-exploration rule remains open (§10 Q3/Q9 territory — check-move floors, prior tempering; H9's ply-1 floor result does not settle ply-8 nodes under β0). (2) **Solver-picker bug** — below. (3) **b4 unchanged** — baseline numbers reproduced exactly (5,679v Q0.425 vs h5 176v); equal-budget and forced-Kf5 controls agree with H8/M4: still eval blindness, still the DAgger lever.

**Bug 2 mechanism (code-verified):** in a forced-mate root, `select_edge_c` kept spending sims on proven-Win children (their U bonus beat the *negative* FPU of untouched siblings: `est − 0.3·√Σprior ≈ −0.3 < 0`); solver-terminating sims are non-productive, so the hard cap `(8·budget+1024)·8` fired with 39/2000 NN evals (136,192 sims, game 1) and 33/400 (33,792 sims, game 2). Root proofs never completed because untouched siblings stayed `Unknown`; `pick_best_c` then excluded all visited (proven) moves, tied the untouched pool at caller-assigned Q=0.0, and fell back to prior — playing **zero-visit** `Qa8`/`Qd4` into mate-in-1 (`docs/archive/2026-12-v3-investigations/root-choice-replay-2026-12-12.md`). Hidden from §3–5 telemetry because the debug dump prints top-12 by visits.

**Fix (implemented in `src/fast_search.rs`, default-on, no env gate — a correctness bug, not a tuning knob):**

1. **Selection skip:** `select_edge_c` skips edges whose child is proven Win for the opponent while at least one *selectable* unproven sibling exists (tabu/widening gates respected, so a legal pick always remains; `use_solver=false` ablations unaffected). Winands caveat checked: solver propagation still scans all edges and `recompute_q_backed_c` weights only visited edges, so freezing a proven edge's visits inflates neither proofs nor backed values once siblings accumulate visits.
2. **Distance-to-mate in `SolverC`:** `Win(u8)`/`Loss(u8)` payload = plies to mate (winner minimises, loser maximises). Terminal mate `Loss(0)`, mate-in-1 oracle `Win(1)`; `recompute_solver_c` propagates `Win(1+min child Loss)` / `Loss(1+max child Win)` (saturating). `pick_best_c`: proved-Loss children now win by *fastest* mate (was max visits); if **every** candidate is proven lost, pick the *longest* mate (max child Win distance, then visits/prior) instead of the Q=0 tie fallthrough. Mode-4/5 experiment blocks mirror the same rules (mode 4 keeps the longest-mate choice instead of minimax-over-tied-zeros).
3. **Zero-visit audit:** if the final choice has 0 visits, `move_allows_mate1` (existing mate oracle on the child) runs before the move is played; a mate-in-1-allowing blind move is replaced by `pick_best_c` over the remaining moves. Belt-and-braces for budget/deadline cut-offs where the skip hasn't reached a sibling yet.

**Verification:** both endings now terminate in **43 sims / 23 NN** (game 1: `h3h4` Kh4, child `Win(9)` — SF's mate-in-3 defense, not Qa8) and **54 sims / 20 NN** (game 2: `c3e1` Qe1, `Win(5)` — SF's other mate-in-3 defense, not Qd4) once the root is genuinely proven. Exhibits A (`b2b4`, identical 5,679v), B (`e1e6`), C (`d1e1` on v2) unchanged. Lib tests **111 passed / 1 ignored** (was 98 at §9; +5 new: `pick_best_c_mate_distance_rules`, `recompute_solver_c_mate_distances`, `select_edge_c_skips_proven_losses`, `move_allows_mate1_audit_helper`, `solver_endings_pick_longest_mate_not_zero_visit_move` — the last is v3-gated/skips without the net). Mutation proof: disabling all three mechanisms makes the endings test reproduce `c8a8` and fails the picker/selection tests; restored. One pre-existing test needed a setup change: `fifty_arrival_trumps_reused_mate1_solver` now proves all siblings too (so the skip is inactive and the fifty-arrival leaf is exercised as before — arrival-dependent proofs remain a known §10 Q6 caveat).

**Gates (v3 net, Mode C defaults, fixed binary vs HEAD binary built separately):** puzzles first-200 @400 **195 = HEAD 195, miss lists identical** (recorded 196 was the §14-era dev binary); full-1000 @400 **976** (recorded 976–977); hard-misses263 @400 **25 vs HEAD 22** (HEAD reproduces the recorded β0 number exactly; paired flips 4 solved / 1 regressed: miss71, miss86, miss190, miss240 gained, miss185 lost — small-sample, directionally positive). Not run: full-10,000 (9737 baseline) and blindspots35 — solver-local change, subset/full-1000/hard gates above are the relevant evidence; rerun blindspots if the opponent-exploration experiments (next priority, with the Qh1 mechanism above) land.

**Revised priorities:** (1) general opponent-node exploration for low-prior/checking refutations (Qh1 mechanism) — env-gated experiments (check-move visit floors at opponent nodes, off-root prior tempering, FPU≥0 clamp), gated on flipping Exhibit B *without* oracle move names + hard-set/full-1000; (2) DAgger cooldown (§17) for the b4 class; (3) subtree-wide visit decay (§17). The picker bug itself is closed: check the debug dump's chosen row in future telemetry (zero-visit rows below top-12 are exactly where this hid).

---

## 19. Update (2026-12-12, later): opponent-reply exploration sweep — soft knobs refuted, floor+β4 flips the exhibit but is match-negative; nothing defaulted

Follow-up to Astra's replay (§18 finding 1) and its suggested order — sweep `PolicyTemperature` / `LINN_C_Q_ALPHA` / log-`c_puct` on Game 2 moves 31/32 first (does Qh1 wake up *organically*?), then gate. All knobs are env-gated and **default-off** (`LINN_C_POLICY_TEMP`, `LINN_C_CPUCT_LOG`, `LINN_C_OPP_TACT_K/_MINV/_MINDEPTH`; `LINN_C_Q_ALPHA` now also parsed in `uci.rs`); defaults remain β0 recursive-mean, T=1, flat c_puct, no floor. Implementation: `temper_probs` + `cpuct_at` pure helpers (unit-tested), `EdgeC.tactical` computed at expansion, floor in `select_edge_c` (signature gained sim-path `parent_visits`/`depth`).

**Soft-knob sweep (12 configs × move32@3000 + move31@4000, fresh trees): refuted as sufficient.** Policy temperature lifts Qh1's prior 0.0018→0.0065 (T1.4) / 0.0092 (T1.6) / 0.0162 (T2.2) — renorm caps it near uniform 1/N — yet Qh1 still gets **0 visits** in 11/12 configs; α∈{0,0.3} alone and log-cpuct 0.3 alone change nothing; the best combo (T1.4+α0.3+log0.3) buys exactly **1 visit**, which then starves on the poisoned 0.058 leaf. Astra's prior-swap control worked because Nf5's ~0.48 prior keeps U dominant for ~25 visits; no achievable temperature does that. The 1-visit trap is the binding constraint, not first-visit entry.

**Tactical floor evolution (why each restriction exists).** (a) *Checks-only floor: never fires* — verified with python-chess that `34…Qh1` is **not check** (`gives_check=False`; queen lands h1, king h3, pawn h2 between). The motif is queen landing within Chebyshev 2 of the enemy king, so `EdgeC.tactical = gives_check || queen-within-2-of-enemy-king`. (b) *Unrestricted/principal floor under β0: dilution (H9 redux).* At min-visits 16, Qh1 gets 1,748 visits but recQ stalls at 0.438 (oracle: 0.822@836v) and Kg2's root Q *rises* 0.536→0.674; at min 64 the Kh3 node is starved to 44 visits (Nf5 node 688→201) and never fires. Forcing tactical breadth at many Black nodes drags the visit-weighted recursive mean toward the forced junk replies. (c) *Depth≥4 + principal-share (≥50% of parent) + β4 softmax backup: flips move 32.* Qh1 641v recQ 0.734, `32.Kg2→32.Qf1`. β is load-bearing: β3 doesn't flip, β6 doesn't flip (147v/0.373), and **β4 alone flips move 32 with Qh1 still at 0 visits** (softmax revalues the Nf5/Be4 chain minimax-style) — most of the effect is the backup change, not the floor. Move 31 never flips under any config: closest is floor-K16+β4 where Qh1 reaches 60v/recQ 0.862 yet Re6 still wins Q 0.474 vs c5 0.467 (mode-1 pool excludes c5 regardless; margin is real).

**Gates (v3 net, @400 unless noted; baselines are post-§18-picker-fix binary):**

| Config | Subset200 | Hard263 (paired gain/loss) | Full1000 | Blindspots35 @4000 | Match SF5000 60g seed7 |
|---|---|---|---|---|---|
| base (β0) | 195 | 25 | 976 | 24/35 | **0.450** (+11 =32 −17) |
| C1: β4 alone | 196 (1 gain, 0 loss) | 33 (22/14, z≈1.3) | 976 | 23/35 (a1d1, e4d5 regress — the §15 β6 pair; d7e6 gained) | **0.308** (+3 =31 −26; paired 18 up/28 down) |
| C2: floor d4/K16 + β4 | 195 (identical misses) | 30 (21/16) | 974 | 25/35 (h8d8, e8f8, d7e6 gained; a1d1, e4d5 lost) | not run (β4 core already match-negative) |
| C3: floor d4/K32 + β4 | 194 | 31 (20/14) | — | — | — |

**Decision: no default change.** β>0 repeats the §15 β6 signature almost exactly — hard-set gains (34 then, 33 now) bought with blindspot regressions on the same moves and, at β4, a clearly negative calibrated match (−8.5 pts/60 paired) despite a neutral full-1000. Per the §15 adoption bar (all metric families positive, SPRT-backed), β4 and the floor ship as env-gated experiments only. The Qh1 mechanism itself is now fully characterized for future work: entry needs ~16–32 *forced* visits at the specific node (soft prior/FPU/c_puct changes cannot bootstrap past the poisoned first leaf), and forced visits anywhere else corrupt backed values through the recursive mean. Untested variants that respect both facts: floor with softmax backup *only at floored nodes* (minimax aggregation where forced, mean elsewhere), or floor-under-β0 gated by match first. Lib tests: **113 passed / 1 ignored** (+2: `temper_probs_and_cpuct_log_helpers`, `select_edge_c_opp_tact_floor`).
