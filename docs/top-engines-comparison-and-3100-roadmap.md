# Lily vs. the top engines — comparison, bug audit, and the road to 3100–3200

**Status note (2026-12-24):** snapshot written against the 2026-12-10/11
v2-era tree. §2 ("Lily today") and its latency/Elo figures no longer
describe current code or nets — current records are
`docs/v4-flashlite-2026-12-13.md` (Flash v4), `docs/v5-pilots-2026-12-15.md`
+ `docs/v5-calibration-swa-i5-2026-12-19.md` (Flash v5), and README
Numbers. Retained as the historical audit/roadmap record; individual bug
items may since have been fixed — check code/git history before acting
on them.

**Date:** 2026-12-10
**Subject code:** Lily / LiNN at `/mnt/data/LiNN` (Rust, HEAD `f197705`)
**Comparison engines (all local):**

| Engine | Local source | Version identified |
|---|---|---|
| Lily (subject) | `/mnt/data/LiNN` | champion net `nets/lily_v2.bin`, Mode C default in UCI binary |
| Ethereal | `/tmp/opencode/Ethereal-src` | 12.25 (`src/uci.h:25-33`, git tag `V12.25`) |
| Blunder | binaries only in `/tmp/opencode/blunder-8.5.5/linux/`; source cloned for this audit to `/tmp/opencode/blunder-src-check` | `v8.5.5` = commit `89230a74a966b3400610271eca49c4be241e94cd` (2022-07-20), repo `deanmchris/blunder` |
| Stockfish 19 | `/home/vedant/sf-src` | detached HEAD `edb0d9db…`, tag `sf_19`, “Stockfish 19” (2026-09-05) |
| Stockfish 20-dev | **git refs, no checkout**, in the same repo: `origin/master` = `feb944e2…` (2026-12-08, tag `stockfish-dev-20261208-feb944e2`; shallow/grafted, 1 commit visible) | 161 commits, 2026-09-09 (`b180d657` “Restore Development”) → 2026-12-08 |

**Method.** Each engine was read from source (Lily: all of `src/*.rs` + `src/bin/*.rs`; SF19/SF20-dev via the local tree and `git show/diff edb0d9d feb944e2`; Ethereal/Blunder from their trees). Lily numbers were measured locally (`infer --bench`, UCI stats from prior matches). Elo anchors come from prior LiNN match findings in OpenLMlib (cited as *prior measurement*, with sample sizes). Where a number was not directly measured, this doc says so.

> **License caution.** Stockfish (`Copying.txt`) and Ethereal (`LICENSE`) are GPLv3; Blunder is MIT. Reimplement *ideas and algorithms*; do not paste SF/Ethereal code into LiNN without an explicit license decision. Nothing in this doc requires copying code.

---

## 0. TL;DR

1. **Lily is roughly 2700–2800 CCRL Blitz (wide bars, §1).** 3100 is ~300–400 Elo away, 3200 ~400–500 away. That is not a tuning gap; it is an architecture gap.
2. **The binding constraint is eval cost.** `lily_v2` costs ~1.8 ms/board single-threaded with *zero* sequential batching gain (measured: B=8 sequential = 1.8–1.9 ms/board across two runs), i.e. ~550 NN evals/sec. SF runs 1.4–1.5M nps and Ethereal ~3.15M nps on the same machine (measured locally), because their evals are incremental/cheap and most nodes never eval at all (TT cutoffs).
3. **Speed alone cannot close the gap.** Lily's own measured game scaling is ~+26±28 Elo per budget doubling (AB @64→128, 400g). +300 Elo at that slope needs ~800–1000× more evals. Eval *quality* must improve (net v3) **and** search must get more out of each eval (grounding, proofs, histories), with a possible third act: an AB+NNUE core.
4. **There are real bugs to fix first** — most seriously a terminal-value encoding mismatch that scores draws as wins in the A/B/AB searches (reproduced live by the independent verifier: A/B/AB prefer hm100-drawing quiet moves scored 1.0 over winning captures), and a scalar-softmax bug that silently corrupts evals on any CPU without AVX-512F. Both are cheap fixes with regression tests.
5. **SF20-dev's lesson:** its Elo came mostly from NNUE architecture changes (v18–v20 SPRT gainers; v17 PSQT removal was non-regression only), plus several SPRT-proven search gainers. Nobody tunes +300. The same applies here.

---

## 1. Calibration — what Lily's Elo numbers actually rest on

|_anchor measurement | Result | Implied Lily |
|---|---|---|
| vs Ethereal 12.25, equal blitz clock, conc 4 (38g SPRT early stop) — **AB-era build (pre-robust-Q, pre-clock-fix; mean 0.19s/move vs Ethereal ~0.44s), stale lower anchor for current Mode C** | 0W/2D/36L | Ethereal CCRL 3348 (40/15) / ~3390 Blitz ⇒ AB-era Lily **~2765**, very wide bars (n=38), half clock spend |
| vs Blunder 8.5.5, 10+0.1 fastchess conc 4, Mode C + robust-Q (86g, SPRT H1 accepted) | 65.1% (48W/22L/16D) | Blunder **2695 is its 40/15 rating**; ~2662 Blitz-equivalent ⇒ Lily **~2770 Blitz** (not ~2800 — do not add a 40/15 anchor to a Blitz match) |
| vs Blunder, older AB / old-C builds (100g each) | 51.5% / 46.5% | AB-era Lily ≈ Blunder ± noise (~2700) |
| Budget curve vs SF2500-limited @50ms (400g, draw-corrected) | @32: 2650 · @64: 2723 · @128: 2760 | paired @64→128 delta **+26±28 Elo for 1.82× time** (~30 Elo/doubling; `fnd-a2701bfa2de6`) |
| Puzzles (1000-pos, Mode C + robust-Q) | @64: 948 · @100: 955 · @200: 975 · @400: 984 | tactical solve rate only — *not* an Elo ruler (see §9) |

Anchor facts established during this audit:

- **Blunder 8.5.5 is a ~2700 engine, not ~3550.** Its repo rating table lists 8.5.5 = “2700 estimated”, 8.0.0 = 2670 est / 2674 CCRL Blitz (`README.md:25-42` in the clone). It is also **not** an NNUE engine: handcrafted tapered Texel-tuned eval, single-threaded, no Syzygy, no SMP (`strings` on the local binary: 0 hits for `nnue|syzygy|tablebase`; UCI options confirmed live). Beating it 65% is meaningful — it is a real 2700 — but it is not evidence of being near 3100.
- **Ethereal 12.25 is also handcrafted-eval** (no NNUE at all: tapered MG/EG PSQT + piece/pawn/king terms, `evaluate.c:360-416`), yet reaches ~3350–3390 through search depth/speed (3.14M nps measured), Lazy SMP, Syzygy, and two decades of guard-tuning. That is the alternative proof that search machinery compounds — but at 1 core Lily cannot match its node rate with a 1.8ms eval.
- **SF-limited anchors are soft.** “SF2500-limit” (fixed-depth/node-capped Stockfish) at blitz is far weaker than a CCRL-2500 engine at equal clock. Use SF-limited matches for *paired deltas* between Lily builds, never as absolute Elo.

**Uncertainty statement.** The ~2700–2800 estimate rests on n=38 and n=86 matches, one stale (AB-era, half-clock), one TC-conflated if read carelessly. Treat it as roughly **±75–100** (the n=38 Ethereal bar is far wider and asymmetric; anchor ratings themselves carry ±11–13). The *gap* to 3100 (≥250 even at the optimistic end) is robust to that uncertainty. Re-baseline current Mode C at n≥400 after Phase 0 (§9) before quoting a point estimate.

---

## 2. Lily today — architecture in one section

### 2.1 Board and legality

- `cozy-chess = "0.3"` (`Cargo.toml:9`) is the sole legality/movegen authority. `HistoryBoard` (`src/board.rs:23-27`) wraps a cozy `Board` plus a `HashMap<u64,u8>` repetition counter keyed by cozy's Zobrist `hash()` (`src/board.rs:29-32,83`).
- Every searched/played move is drawn from `generate_moves` (`src/board.rs:64-71`, `src/fast_search.rs:25-29`). `HistoryBoard::play` asserts membership and panics otherwise (`src/board.rs:75-83`); everywhere else the engine `clone()`s the board and calls `play_unchecked` (`src/fast_search.rs:31-35`) — safe only under the “moves always come from the legal list” invariant.
- **There is no make/unmake anywhere.** Every child is a full board clone + `play_unchecked`. Castling is cozy-encoded as king-takes-own-rook (`e1h1`), normalized to `e1g1` only when gathering net policy (`src/net.rs:724-732`). There are **no perft tests** in-repo (startpos=20 and mate asserts only, `src/board.rs:157-193`). Movegen legality verdict from the audit: *sound by delegation* — the bugs are elsewhere.

### 2.2 The net (`lily_v2`, PAWN transformer)

Dims read directly from `nets/lily_v2.bin` (PAWN1 fp32, 12.6 MB, 151 tensors, 3,159,560 params):

- `dim=192, layers=8, heads=6, head_dim=32, hid=384, n_think=4, policy_dim=32` (loader derivations `src/pawn_net.rs:282-321,374-399`); 64 square tokens + 4 think tokens = 68 tokens/layer.
- Block: RMSNorm → QKV → QK-RMSNorm → attention with a learned **GAB bias** (per-head 64×64 bias from 16 templates via pool→compress→mix MLPs, `src/pawn_net.rs:536-585`) → proj → SwiGLU MLP → **ValueResidual** blending layer-0 V into layers 1–7 (`:524-533`). Final RMSNorm, fp32 heads.
- At load, the four block linears are additionally quantized to per-channel symmetric INT8 packed layouts (`:90-135,344-371`); embeddings, GAB, and pq/pk/value heads stay fp32. Runtime: AVX-512 VNNI INT8 matmuls when available (`:1398-1568`), AVX-512F attention/RMSNorm/SwiGLU/GAB kernels, AVX2 fp32 fallback, scalar fallback.
- **Inputs are minimal** (`encode_board`, `:803-833`): 13 piece tokens (empty + 6 own + 6 opp, STM-canonical, rank-flipped for Black), one 16-way castling embedding, one 9-way EP-file embedding. **No history planes, no halfmove/50-move clock, no repetition counts, no attack/threat planes.** (The unused Nano encoder in `src/net.rs:542-585` *does* have a halfmove plane and threat planes — Lily dropped them in the PAWN generation.)
- **Policy:** bilinear `pq[from]·pk[to]/√32` over legal moves only (`:764-780`). Underpromotions (N/B/R) are forced to −1e9 (`:773-774`) ⇒ prior ≈ 0 after softmax: the engine essentially never underpromotes except via mate oracle. This is a real (if narrow) strength leak — underpromotion is the saving move in many fortress/stalemate endgames.
- **Value:** Think head — mean-pool 4 think tokens → 64 GELU → scalar logit → `wp = sigmoid(logit)` ∈ [0,1], STM-relative (`:381-387,709-729`). No WDL, no cp head in the live path.

### 2.3 Search

**Mode C (UCI default, `Search=c`)** — persistent B=1 PUCT in `EvalCtx.c_tree` (`src/fast_search.rs:206-217,1061-1083`):

- Selection: `Q + c·prior·√(N_parent+1)/(1+N_child)`, `c_puct=1.5`; unvisited edges use `FPU = est(parent) − 0.3·√(Σ visited priors)` where `est()` is the node's backed mean if visited, else solver/eval value (`:1144-1155,1281-1325`) — not a pure backed-up Q. Progressive widening exists but is off by default (`widen_base=0`, `:1186-1189,1204`).
- Expansion order per node (`:1217-1278`): terminal → game-history repetition (count≥2 ⇒ proven Draw) → **mate-in-1 oracle before any NN eval** (`:1235-1246`) → single-legal forced fast-forward (prior 1, no eval) → one NN eval. Root additionally gets a mate-in-1/2/3 oracle (`:1391-1396`, oracle `:96-148`).
- **Exact solver:** Win/Loss/Draw propagation (∃ Loss-child ⇒ Win; all-known & all-Win ⇒ Loss; all-known otherwise ⇒ Draw), `src/fast_search.rs:1329-1364`; solved nodes short-circuit selection (`:1451-1456`) and a proved root stops search (`:1433-1437`). *(2026-12-12 update: `SolverC` is now `Win(u8)`/`Loss(u8)` carrying mate distance — `Win = 1+min(child Loss)`, `Loss = 1+max(child Win)`; selection skips proven-loss children while unproven siblings exist, the picker takes fastest mate when winning / longest mate when all lost, and zero-visit finalists are mate-in-1 audited — commit `5a4baee`, investigation §18. Line numbers above predate this.)*
- **Transposition DAG:** `HashMap<u64,usize>` hash→node with full board-equality verification (`:1368-1383`); on-path cycles scored as draw for that simulation only (`:1486-1501`); subtree reuse across moves by hash re-rooting (`:1408-1427`, arena discarded past 200k nodes `:1409`).
- **Root choice:** proved-win first, else **robust-Q** (best mean-Q among edges with ≥½ max visits; `root_mode=1` default, `:1542-1566`), plus a winning-repetition guard (`:1586-1597`). Robust-Q is measured better than most-visits at every budget (`+3..+9` puzzles @64–400, match_fast score .885→.940 @200).
- **Absent in Mode C:** alpha-beta, qsearch, LMR/null-move/futility/RFP/razoring, check extensions, history/killer/countermove ordering (ordering is prior-only), aspiration, iterative deepening, TT depth/bound semantics. The only “extensions” are forced-move fast-forward and exact mate/repetition leaves. Frontier nodes are raw NN evals unless the tree expands them — horizon effects are handled by visit volume alone, which the 1024-eval cap (below) limits.

**Search A** (`:394-564`): top-3 priors → Pass-1 child NN values (with per-candidate mate-in-3 veto) → surprise/clean-margin early exit → Pass-2 finalists vs opponent top-2 replies + sharpest check/positive-SEE reply, scored by min reply. A gated 2-ply beam.

**Search B** (`:733-866`): ≤budget batched PUCT (batch=3, virtual-loss visits during selection `:779-795`) with **hard minimax backup** and optional damped backup for single-visit swings (`0.35·V_self+0.65·V_hard`, `:688-731`); root score is plain backed-up `V` for standalone B (`search_b` passes `anchor_lambda=0.0`, `:733-737`) — the `V + λ·log P` anchor with λ=0.03 (`:829-837`) applies only to the B phase inside AB escalation (`:1056`); post-hoc mate veto (`:847-858`).

**Search AB** (`:904-1059`): Pass-1 top-3, escalate to B on tactical/disagree/tight-sharp triggers (`:979-1002`), quiet positions finish through A. Defaults `budget_nn=16, tight_gate=false` (`:889-896`). **This is what the fastchess script runs by default** (§4, Bug 5).

**Legacy MCTS** (`src/search.rs`, puzzles tool only): sequential PUCT, no FPU (unvisited Q=0, `:648`), Dirichlet root noise in the search core (`:824-826`; disabled in the shipped `puzzles_fast --mode=mcts` path, alpha=eps=0), top-k narrowing (`:580-590`), material qsearch gated by `qdepth` (**default 0 = off**, `:275,285,597-602`; qsearch itself `:495-540`), contempt option default 0 (`:264-269,285`). Also contains a GPU `ServerEval` (`:176-227`) and Nano-net path (`src/net.rs`) — neither reachable from the UCI binary (`ensure_ctx` rejects non-PAWN nets, `src/bin/uci.rs:271-276`).

### 2.4 UCI binary and time management

- Defaults: Mode C (`src/bin/uci.rs:131,157,222-224`), net `nets/lily_v2.bin` relative to cwd (`:123`), `LINN_SEARCH` env also honored. Any `Search` value other than `c` silently means AB (`:222-227`).
- Options advertised: only `Net`, `Hash`, `AlwaysEscalate`, `Search` (`:154-157`). **No Threads, no Syzygy/TB, no contempt/draw-score, no MultiPV, no book.** `setoption` takes a single-token value (`:166-194`), so multi-word names/values break.
- Single-threaded search by design (`:9`); UCI evals always sequential (`forward_batch_seq`, `src/fast_search.rs:257`).
- `Hash` (default 8MB → 8192 slots, clamp `[1024, 1<<20]`, `:185-190`) sizes the **NN cache**: direct-mapped, collision-overwrites, raw outputs only (`src/fast_search.rs:164-183`) — memoization, not a search TT. `ucinewgame` drops ctx *and* Mode-C tree (`uci.rs:195-198`); `position` does not (`:199-202`) — see Bug 7.
- Clock → budget: rolling EMA ms/eval (init 2.6, `:132,235-240`); allocation `min(remaining/22 + ¾·inc, max(remaining/3,10ms))` (or `/movestogo`), soft deadline at 92% (`:92-120`). **Node budget clamped to [8,1024] regardless of clock** (`:117`) — Bug 3.
- Output is minimal: no real `info` lines (a single `info string depth search done`, `:247`), then `bestmove` (`:248`). No draw-offer/contempt handling in the binary.

### 2.5 Measured performance (this machine: Ryzen 7 7840HS, AVX-512+VNNI)

`./target/release/infer nets/lily_v2.bin --bench` (2026-12-10):

```
=== seq (0-rayon, 1-thread) (m = B * 68) ===
  B=1: med=1.79ms | per_board=1.79ms
  B=4: med=7.20ms | per_board=1.80ms | ratio_vs_B1=4.03x
  B=8: med=14.58ms | per_board=1.82ms | ratio_vs_B1=8.16x
=== par (rayon multi-thread) ===
  B=8: med=12.09ms | per_board=1.51ms | ratio_vs_B1=6.71x
```

**Batching gives no throughput gain sequentially** (per-board cost flat to B=8) and only ~1.19× in parallel — the batch is fused as extra token rows in the same matmuls (`pawn_net.rs:434-445`), so total FLOPs dominate; there is no weight-streaming amortization to harvest at these sizes, and attention/norms/GAB sections are sequential even when `parallel=true`.

Section profile from prior commits (B=1, stale since `7e9f071`): INT8 linears 0.84ms (44%), attention 0.64ms, GAB 0.21ms, norms+split ~0.12ms, heads 0.02ms. **Provenance caveat:** the often-quoted "2.56ms/eval effective vs 1.80ms raw ⇒ ~30% search overhead" comes from an **AB budget-64, 100-game, 8-worker match_fast run** (`fnd-0da213b98a57`: 115.1ms/move ÷ 45.05 nn/move) — it does **not** transfer unmeasured to single-threaded Mode C, and the gap was never profiled into specific overheads. Treat "~30% overhead, AB-era" as a hypothesis for §5 to test in Mode C, not a measurement of it. (Independent verifier rerun, same box: B=1 1.81ms, B=8 seq 1.92/board, B=8 par 1.61/board — direction confirmed, exact figures load-dependent; par gain ~1.1–1.2×.)

For contrast on the same box: `stockfish bench` = 170,218 nodes (exact across runs) at 1.36–1.52M nps across runs; Ethereal bench = 4,555,163 nodes at ~3.15M nps. Lily: ~550 evals/sec. The gap is ~3–4 orders of magnitude in node rate, partially (not remotely fully) compensated by per-eval quality.

---

## 3. The comparison engines

### 3.1 Stockfish 19 (local checkout)

**Search** (`src/search.cpp`, templated `search<Root|PV|NonPV>` negamax, iterative deepening, MultiPV-capable root):

- **Aspiration:** δ from `5 + threadIdx%8 + |meanSquaredScore|/10193` around an EMA `averageScore`; fail-low sets `beta=alpha`, fail-high increments `failedHighCnt` and reduces depth; widen δ += `47δ/128`; *optimism* `114·avg/(|avg|+85)` fed into eval (`:375-441`).
- **TT:** 10-byte entry (key16, depth8, genBound8 = 5-bit generation + 2-bit bound + 1-bit PV, move16, value16, eval16); clusters of 3 = 32B; replacement by `depth − 8·relative_age`; mate/TB scores ply-adjusted with rule50 downgrade (`tt.cpp:37-1953` passim). Cutoff requires non-PV, sufficient depth, matching bound, and — notably — **graph-history guards**: no TT cutoff at `rule50≥96`, and at depth≥7 the TT move is re-probed to confirm the child also cuts (`search.cpp:874-920`). Lily's DAG has no equivalent cycle/TT-poisoning guards beyond on-path draw scoring.
- **Histories** (gravity update `val += bonus − val·|bonus|/D` everywhere, `history.h:70-77`):
  | table | key | D |
  |---|---|---|
  | mainHistory | color × from-to | 7183 |
  | lowPlyHistory | ply<5 × from-to (init 102 each ID) | 7183 |
  | captureHistory | `[piece][to][captured type]` | 10692 |
  | continuationHistory | `[inCheck][capture][prev pc][prev to]→[pc][to]`, plies 1–6 weighted {520,390,145,251,66,209} | 30000 |
  | pawnHistory | pawnKey × [pc][to], shared per NUMA node | 8192 |
  | ttMoveHistory | scalar | 8192 |
  Update shape (`search.cpp:1957-2058`): bonus `min(133d−81,1487)` + TT-move bonus + stat-score term; malus decayed per tried move; asymmetric pawn-history scales for bonus vs penalty; fail-low counter-bonuses to the previous quiet move scaled by eval surprise. This machinery is what makes SF's LMR/futility *adaptive* instead of fixed.
- **Correction histories:** per-key bundle `pawn / minor / nonPawnWhite / nonPawnBlack` (D=1024), shared atomics (`history.h:157-194`). Value (`search.cpp:85-107`): `corr = 15341·pawn[us] + 10569·minor[us] + 12906·(nonPawnW+nonPawnB) + 8761·(contCorr[ss−2]+contCorr[ss−4])`, applied as `corrected = clamp(raw + corr/131072, …)`. **Crucially, the unadjusted eval is stored in TT** (`:852-855`) so correction re-applies fresh on every visit — the same “cache raw outputs only” discipline Lily already follows for its NN cache. Update only when not in check, best move not a capture, and error sign matches (`:109-131,1629-1638`).
- **Ordering:** TT → good captures (`captureHistory + 7·victimValue`, “good” = `see_ge(move, −value/18)`) → good quiets (`2·main + 2·pawn + contHist[0..3,5]` + check bonus gated on SEE ≥ −75, minus threatened-square penalty) → bad captures → bad quiets (`movepick.cpp:33-379`). Partial insertion sort above a depth threshold; AVX-512 16-lane sorter when available.
- **SEE:** null-window swap search with pin/x-ray handling and king-capture rules; en-passant/castling/promotion pass iff threshold ≤ 0 (`position.cpp:1389-1492`). Exact, cheap, and used *everywhere* (ordering, pruning, qsearch) — the single most transplantable SF component for Lily (§7).
- **Pruning/extensions/LMR** — every rule carries guards. Highlights: razoring `eval < alpha − 482·depth²` (unrestricted in SF19; SF20 restricts to allNodes, §3.2); RFP margin `min(45+4d,85)·d − (2789·improving + 335·opponentWorsening)·mult/1024 + |corr|/198435`; null-move `R = 7 + d/3 + max((eval−beta)/256,0)` with verification search at depth≥16, never returning mate/TB wins; IIR at depth≥6 without TT move; ProbCut (depth≥3, SEE-filtered captures prove `beta+241−64·improving`) + “small ProbCut” from TT lower bounds; move-loop futility/LMP/SEE pruning gated on `improving`, history sums, and `!is_loss(bestValue)`; singular extensions (ttMove only, excluded search at `newDepth/2`, multicut returns immediately, double/triple extension margins); LMR via `red[depth]·red[moveCount]` (log tables) adjusted by improving/ttPv/cutNode/capture-history/stat-score, applied as reduced zero-window search with fail-high re-search deeper and fail-low re-search shallower-or-equal (`search.cpp:989-1391,1885-1888`). `improving = staticEval > (ss−2)->staticEval` and `opponentWorsening` thread through nearly all margins.
- **Qsearch** (`:1652-1883`): stand-pat on corrected eval, fail-high blend `(441·best+583·beta)/1024`; futility pruning `futilityBase = eval+306`, `!see_ge(move, alpha−futilityBase)`, non-captures skipped, `see_ge(move,−74)` required; mate returned only in-check with zero legal moves searched; stored at `DEPTH_QS` with unadjusted eval.
- **SMP:** Lazy SMP — helper threads run independent ID searches sharing one racy TT; best thread chosen by vote (`score−minScore+14`/PV move), decisive scores prefer shorter mates (`thread.cpp:357-418`). NUMA-shared continuation/pawn/correction histories.
- **Timeman:** optimum/maximum from log-time-to-go, ply, movestogo (cap 50), ponder +25% (`timeman.cpp:46-142`); ID stop adds fallingEval clamp (0.576–1.728), best-move stability interpolation, instability and effort factors (`search.cpp:569-613`); time checked every ~512 calls. Compare Lily's fixed `remaining/22` rule (§2.4).

**NNUE (SF19):** one shared feature transformer (1024/perspective) fed by three input sets, then `1024→32`, dual activation (SqrClippedReLU ‖ ClippedReLU → 64), `64→32` dual (→128 with skips), `128→1`, plus a PSQT accumulator added to the output (`nnue/nnue_architecture.h:39-137`):

- **HalfKAv2_hm:** own-king square (32 buckets, board halved, mirrored) × piece-square; 22528 dims, ≤32 active.
- **FullThreats:** attacker piece/square → victim piece/square, king-relative; 59808 dims, ≤256 active. Threats are a *first-class input*, updated incrementally (refresh on king moves).
- **PP_3Wide:** pawn pairs, 4560 dims, concatenated after threats.
- Layer-stack bucket = `(pieceCount−1)/4` (8 stacks, private fc weights); PSQT has 8 buckets updated incrementally for all. Quantization: FT weights i16 (PSQ) / i8 (threats+PP), PSQT weights i32, transformed features u8, pairwise-product activation exploiting SIMD clipping.

### 3.2 SF20-dev delta (SF19 `edb0d9d` → `feb944e`, 161 commits)

`git diff --stat` = 74 files, much clang-format churn. Semantic headlines:

**NNUE architecture — SF19→v20, mostly the story (see corrections below):**

| Date | Commit | Change |
|---|---|---|
| 2026-09-30 | `a17c0ce2` SFNNv17 | **PSQT removed** entirely |
| 2026-10-13 | `5c4cef0b` SFNNv18 | HalfKAv2_hm → **K32Q2** (32 king buckets × own-queen presence); layer stacks 8→32 `(pcBand·4+queenBucket)`; FT weights → i8 |
| 2026-10-28 | `ff7cee42` SFNNv19 | 3rd block (neither rook nor queen) → **K32H3**, block-major layout |
| 2026-11-09 | `26647279` SFNNv20 | **192 factorized layer stacks**: pcBand × queens(stm,opp) × pawn-layout × many-officers (`network.cpp:140 layer_stack()`) |
| 2026-11-22 → 12-06 | `aa49a249`, `88337401`, `c21ee1e9` | optimism removed; correlation scaling removed; OutputScale removed |

**Correction (independent verification):** v18–v20 each passed gainers `<0,2>` (STC) / `<0.5,2.5>` (LTC), but **v17 (PSQT removal, `a17c0ce2`) passed only as non-regression `<-1.75,0.25>`** at both TCs — by design (it removed machinery for later nets to exploit). Supporting speed work: avoid recomputing threat/PP accumulation on king/block changes (full refreshes ≥15pcs: 55210→8919 on bench, "+1.0% ±0.3" VNNI P-core interleaved, PR #7378, `d1579d70` — verified via patch). *Unverified here:* SSE2 zero-pair (+11.8%), i8 widening (+6.9%), weight-tile prefetch (+1.6%) percentages — commit hashes not recorded in the first-pass audit, grafted clone cannot reach them, GitHub API rate-limited during verification; end-states are visible in the feb tree, percentages should be re-derived before quoting.

**Search/eval changes (mostly small gainers, PR #s in commits):**

- Correction histories: (ss−6) continuation term added, weights rescaled (`7a372f3f`, Sep 18); pawn correction split by **any-queen-present** instead of side-to-move (`7f531dcd`, Nov 26, STC+LTC gainer).
- Capture history subdivided by attacked-to-square threats (`eb0403f1`, Nov 29, gainer); capture-history key unified pre-move (fixes EP/promotion bonuses filed under unread entries in SF19 — a *bug class* Lily should note for any history it adds).
- NMP: prior fail-high count raises the bar (`0c5892a9`); near-miss (fail-low by <57 ⇒ search rest 1 ply shallower, `96b1f64e`); odd Lazy-SMP threads reduce R by 1 for diversification (`61c68717`); static-eval clamp in R (mate-finding fix). Note `feb944e2` itself (2026-12-08) is “Revert #7379 … can be functional in positions with mate scores … closes PR #7401”: the patch #7379 was reverted for mate-score breakage (the simple near-null `depth--` from #7377 remains — what was reverted was a specific variant). NMP guards around decisive values are load-bearing, a warning for any transplant.
- Razoring restricted to **allNodes only**, margin `339·depth` (`9c11e231`) — SF19's unrestricted razoring is explicitly the anti-pattern.
- LMR: delta/rootDelta dependence removed (`885813b0`, non-reg); depth-1 adjustment skip (`39a2bc72`).
- seekMate reworked (`750 + 220000/d²` threshold — end-state confirmed in feb tree) with mate-only adjustments to NMP/small-ProbCut/LMR (first-pass "+~170 extra mates on matetrack" figure **not re-verified** in audit — commit unreachable in grafted clone).
- TT: 16→**21-bit keys** via SWAR restructuring (~32× rarer collisions, `ff3a6c50`); probe/write paths optimized (`3bed74c6`).
- Movegen/attacks: sliding attacks are **hyperbola-quintessence on all platforms in the feb tree** (`attacks.h` scalar/AVX2/wasm paths; no PEXT branch for attacks — `USE_PEXT` survives only in NNUE accumulator paths and Makefile defines, so BMI2 builds are hyperbola too, correcting the first-pass claim); **legal-only move generation** keeping an opponent-threat bitboard in `Position` (end-state confirmed; the +2.2% speedtest / +1.15% Robin-Hood repetition figures were **not re-verified** in audit — hashes unrecorded, API rate-limited); StateInfo ring buffer.

**Takeaway for Lily:** SF20's search deltas are worth studying as *guard recipes*, and several are SPRT-proven gainers in their own right (correction histories, capture history, NMP family, razoring restriction) — so “mostly NNUE” is defensible, “entirely NNUE” is not. The largest single steps were still features/architecture/training. If Lily wants SF20-class gains, the net track (§8) is the lever, with search guard-fixes as a worthwhile tail.

### 3.3 Ethereal 12.25

Handcrafted tapered eval (no NNUE): material + PSQT32 combined to 64-square tables, Fruit phase interpolation, tempo, pawn/knight/bishop/rook/queen/king sub-evals (outposts, mobility, Siberia diagonal, open files, 7th rank, king shelter/storm), pawn-king cache (65,536-entry per thread, `evaluate.c:435-833`), scale factors for OCB/lone-queen/lone-minor (`evaluate.c:360-1249`). This is a *mature* handcrafted eval — hundreds of tuned terms — reaching ~3350–3390. Not transplantable to a learned-value engine except as a list of chess concepts the net could be probed for.

**Search** (`search.c`, ID + Lazy SMP, helpers share only TT, `search.c:64-134`):

- PVS research with reduced null-window first under LMR; aspiration ±14cp from depth 5, fail-low halves beta, fail-high widens and usually drops a depth (`:139-187`); mate-distance pruning; mate score `-MATE+height`.
- TT: 10B entry (depth i8, generation/bound u8, eval/value i16, move/hash16), 3 slots/padded 32B bucket; replacement `depth − 4·ageDiff`, don't overwrite same-position unless exact or newDepth ≥ old−3; cutoff only if `ttDepth≥depth` and not PV (except depth 0); huge pages on Linux; root/MultiPV line not stored (`transposition.c:48-184`, `search.c:250-265,578-584`).
- Ordering: staged picker TT → SEE-good noisy (MVV-LVA + queen-promo bonus) → killers → countermove → quiets by butterfly + continuation−1/−2 → bad noisy; **no capture history** (`movepicker.c:47-286`). History update on quiet fail-high only, gravity `32δ − entry·|δ|/512`, bonus `min(depth²,400)` (`history.c:28-88`) — the author credits history alone with ~760 Elo historically (11.80-era internal estimate, `search.c:574-576`; treat as directional, not additive).
- Pruning: RFP (`eval−85·depth>beta`, depth≤8, non-PV, not in check); null-move `R=4+depth/6+min(3,(eval−beta)/200)` with non-pawn-material and TT guards; ProbCut (depth≥5, `eval+bestCase≥beta+100`); futility/LMP/counter-pruning **only after a non-mate legal line exists** (`best>−MATE_IN_MAX`) — a guard Lily should copy in spirit; SEE pruning (`−18·d²` noisy / `−80·d` quiet, depth≤9) exploiting the picker's pre-filtered stage; improving = `eval > evalStack[height−2]` feeding futility/LMP/LMR limits.
- Extensions: in-check; PV quiet with both continuation histories >10000 (“histex”); singular (ttMove, depth≥8, excluded search at `depth/2−1`, multicut returns `ttValue−depth`). LMR formula `0.75+log(d)·log(played)/2.25` + PV/improving/cut/hist adjustments clamped ±2, never reducing into qsearch (`search.c:51-57,471-538`).
- Qsearch: only at depth≤0 and **not in check** (in-check goes through main search at depth 0); stand-pat, delta pruning, SEE-filtered noisy picker at `max(1,margin)`; TT probe-only, no store (`:623-660`).
- Threading: threads spawned per search, `longjmp` abort, time checked every 1024 nodes and never at depth≤1 (`search.c:74-85,225-228`). Syzygy: in-search WDL probe post-TT, stored at the **searched depth** (`search.c:286` — correcting first-pass claim of SF-style `depth+6`), root DTZ filter excluding losing root moves (`syzygy.c:53-114`, `search.c:64-293`).

**Clever/hard-learned bits:**

- **Draw-score jitter** `1−(nodes&2)` in search and qsearch “to avoid blindness to 3-fold lines” (`search.c:234-236,614-616`).
- Repetition: 2-fold suffices *inside* search after root, but 3-fold required if any occurrence is pre-root (`board.c:301-320`) — subtle root-boundary logic Lily's flat `rep_count>=2` proof lacks.
- EP square hashed **only if an adjacent enemy pawn is present** on the correct rank/file to capture (`move.c:168-178` — presence check, *not* pin/legality-aware; SF by contrast is pin-aware for its EP key, `position.cpp:395-418,945-961`, Blunder likewise presence-only, `position.go:201-203`); Lily/cozy does not do even the presence check (§4, Bug 6).
- Eval reuse after null move: `−prevEval + 2·Tempo`, made valid by adding Tempo *after* taper/scale (`search.c:300-306`, `evaluate.c:388-391`).
- Picker dedups TT/killer/counter across stages and clears refutations when played as noisy, preventing duplicate stats (`movepicker.c:163-247`).
- **Admitted bug:** fifty-move check precedes mate detection, so mate-on-the-100th-halfmove scores as draw (`board.c:293-299`). Lily's `board.rs` has the identical ordering bug in its adjudicator (Bug 6c).

### 3.4 Blunder 8.5.5

Go, single-thread fail-soft negamax AB with ID (`engine/search.go`, 872 lines):

- PVS (first move full-window, others null-window with conditional re-searches); aspiration fixed ±35cp after iteration 1, fail ⇒ full-window redo, one-shot ×1.3 time extension on depth≥6 fail (capped at TimeLeft/8) (`:51,213-234`).
- TT: 16B entries, 2-entry buckets, depth-replace/always-replace with 0/1 age toggle per search; ply-adjusted mate scores; cutoff on `entryDepth≥depth` (`transposition.go:34-250`). Its changelog documents a classic trap — returning `&first` (a copy) left the table permanently empty; fixing to `&tt.entries[index]` measured **+30.0±11.9 Elo in an 8.4.5-vs-8.4.4 test** (`docs/testing.md:678-685`), shipped as part of 8.5.5. (Lily analogue: Bug 6's overwritten table entries silently orphaning nodes.)
- Ordering: TT/PV > captures by MVV-LVA > killers > `history[side][from][to]` + counter bonus (+5). **No SEE in ordering, no capture/continuation history, no queen-promo bonus.** History: `+=depth²` on beta-cutoff, −1 per fail — note non-alpha moves are decremented *twice* (`:593` then `:605`), and aging halves only the side-to-move table (`:786-792`). Copy the concepts, not the quirks.
- Pruning: LMR (non-PV only, `depth≥3`, `legalMoves≥4`, non-tactical; table `max(2,d/4)+n/12`); null-move (`R=3+depth/6`, non-pawn-material guard, no verification); RFP/static-null-move (`static−85·depth≥beta`, fail-soft return); razoring (depth≤2); futility (margins 100…520 by depth, per-move quiet prune); LMP (depth≤5, quietsSeen > `[8,12,16,20,24]`, captures *not* exempt — a flaw SF/Ethereal avoid); IID (depth≥4, PV or TT-beta without TT move ⇒ reduced `depth−3`, move only); singular extensions (PV, TT exact/beta, depth≥4, first-move only); check extension only. **No ProbCut, no SMP, no TB.**
- Qsearch: stand-pat; captures+queen-promos (all moves only within 2 plies of check — though a ply-passing quirk at `:320` largely disables that window deep in the tree); **SEE<0 skipped unconditionally** (`see.go:17-62`), no delta pruning, no qsearch TT.
- Eval: handcrafted tapered MG/EG (material `[84,333,346,441,921]`/`[106,244,268,478,886]`), PSQTs, linear mobility, bishop pair, pawn structure, rook files/7th, outposts (new in 8.5.5), tempo +14, king-safety ring attacks (`points²/4`, MG only, ≥2 attackers + queen). Only material+PSQT+phase incremental; mobility/structure/king-safety recomputed every call (`evaluation.go:43-556`). Drawish-material scaling ÷16.
- Repetition/50mr: linear scan of full Zobrist history including search path, first repeat = draw (root excluded); **`Rule50>=100` ⇒ draw unless mate-in-1 trumps** — an 8.5.5 bugfix (`search.go:328-331`), **but note the fix is ply-limited** (`possibleMateInOne := inCheck && ply==1`): mate delivered deeper still loses to Rule50. Lily's fix should follow its own `terminal_wp_stm` shape (legal-empty/mate checked first), not Blunder's ply-1 condition verbatim. Also fixed in 8.5.5: 50mr counter not reset on capture.
- **Measured trick values** (author's testing docs — the best available prior for transplant expectations): incremental material/PSQT/phase **+56** (speed), LMR **+61**, futility **+37**, SEE-qsearch **+26**, RFP fail-soft **+23**, aspiration **+23**, dynamic TM on aspiration fail **+17**, NMP **reduction-formula tweak +13.9±11.7** (basic NMP itself measured **+116±25** in Blunder's re-add sequence — do not cite +14 as “the NMP value”), history +19. Several kept-at-~0 features (counter bonus +5.1, bishop outposts +6.1, singular +6.8) show the noise floor of single-feature SPRTs at that scale.
- Board/perf: magic bitboards *searched at startup* (`magic.go:185-264` — the binary prints “Finding rook and bishop magics…”), Polyglot book with a default **2-second** `BookMoveDelay` sleep (`uci.go:158-172` — do not copy), EP cleared if no own pawn attacks it (`position.go:201-203`), the `avx2/avx512` binaries are merely `GOAMD64=v3/v4` builds (no VNNI, no explicit SIMD eval).

### 3.5 Side-by-side

| Dimension | Lily (Mode C) | Blunder 8.5.5 | Ethereal 12.25 | SF19 → SF20-dev |
|---|---|---|---|---|
| Eval | transformer policy+value, 1.8ms | handcrafted tapered, ~μs | handcrafted tapered + PK cache, ~μs | NNUE incremental accumulator, ~μs amortized |
| Node rate (1T, this box) | ~550 evals/s | (AB, not benched here) | ~3.15M nps | 1.36–1.52M nps across runs (SF19 binary) |
| Search | B=1 PUCT + exact solver + DAG reuse | PVS AB | PVS AB + Lazy SMP | templated PVS AB + Lazy SMP |
| TT | NN cache 8K slots + DAG HashMap (no bounds/depth) | 16B×2 buckets, 64MB | 10B×3, aging, hugepages | SF19: 10B×3, gen aging. SF20-dev: 8B entries, packed 21-bit keys |
| Ordering | NN prior only (+1-ply SEE approx in AB) | MVV-LVA/killer/history | staged SEE picker, cont−1/−2 | staged, capture-history, SEE, contHist, pawnHist |
| Pruning | none (visit allocation instead) | LMR/NMP/RFP/futility/LMP/IID/singular | + ProbCut, histex, SEE prune | full stack incl. ProbCut, singular, IIR, corrections |
| Qsearch | none in Mode C (legacy material qsearch, off) | SEE-pruned captures | stand-pat/delta/SEE | stand-pat/futility/SEE, corrected eval |
| Exact endgame | solver proofs (mate/rep), cheap insufficient-mat | hand-coded draws | Syzygy WDL+DTZ | Syzygy WDL+DTZ(root), TB-aware scores |
| SMP | none (1T hard) | none | Lazy SMP | Lazy SMP, NUMA-shared histories |
| Threads/book | none / none | none / Polyglot (2s delay!) | SMP / none in options | SMP / none (external) |
| Time mgmt | remaining/22 + EMA nodes, **≤1024 cap** | dynamic, aspiration-fail ext | iterative, effort-based | log-time optimum/maximum, stability/effort/fallingEval |

---

## 4. Bugs and correctness risks in Lily, ranked

Movegen legality: **no bug found in Lily's own code** — castling/EP-pins/promotions/check-evasion are entirely cozy's, and every searched move comes from the legal list (modulo the `play_unchecked` trust invariant). Everything below is value encoding, search/UCI plumbing, or portability. Severity = strength/correctness impact × likelihood of hitting it in rated play.

### 🔴 Bug 1 — Terminal values use [−1,1] encoding inside [0,1] searches: draws scored as wins in A/B/AB

> **Status: FIXED 2026-12-10** (`terminal_wp_stm` now returns mate=0.0/draw=0.5/win-prob encoding; `NodeC` clamp removed; mate-loss filters `> -0.999` → `> 0.0`). Regression tests: `terminal_encoding_is_win_prob`, `hm99_searches_prefer_capture_over_drawing_quiet_move` (A/B/AB/C incl. solver-off) — both verified to FAIL with the fix reverted (A reverts to drawing move d5f6). Legacy `search.rs::terminal_value` ordering (Bug 6d) intentionally unchanged — separate signed-scale system, tools only. **Re-audit fix (L1):** `guard_pick`'s mate-loser filter is now an explicit per-caller mask (`wp_mate_losing` for wp-scale callers, `None` for logit-scale callers — a negative logit is viable, not mate-losing; `guard_pick_allows_negative_logit_nonrep`, revert-proven).

`terminal_wp_stm` returns **−1 = mated, 0 = draw** (`src/fast_search.rs:46-54`, enshrined by the test at `:1681`) — the [−1,1] convention — while A/B/AB treat all values as win probabilities in [0,1] (module doc `:14-15`):

- Search A: `value_us = 1.0 − wp_child_stm` (`:473-476`) ⇒ fifty-move/stalemate move scores **1.0**, mating move scores **2.0**.
- Search B: `root_persp(w,depth)` = `w` or `1−w` by parity (`:353-355,614-620,694-695`) ⇒ draw at odd depth scores 1.0, at even depth 0.0 (a *loss*).
- **Concrete failure:** halfmove clock = 99, a winning capture exists (resets clock, child value ≈0.85) vs any quiet move (child hits hm=100 ⇒ terminal draw ⇒ value_us = 1.0). A/B/AB prefer the quiet move and **draw a won game on the 50-move rule**. Same shape: a stalemating move (true 0.5) beats a near-winning quiet move (0.95).
- Mode C (UCI default) is *mostly* shielded, but by a narrower mechanism than first stated (verified): `NodeC` maps −1→0 (`:1133`), and `est_wp01()` checks `solver.wp01()` **unconditionally** (`:1144-1146`), so FPU/`edge_q_c` values for linked children are correct even with the solver disabled. The actual solver-off leak is the selection loop's terminal break at `:1458-1462`, which returns `terminal_wp01` (draw=0.0 = loss) directly. Symptomatic leftovers: filters `s > −0.999` (`:320`, `:1589`) are meaningless in [0,1]. Two further distortions in A/B: mating moves score **2.0** (A pass-1/pass-2 terminal handling `:473-476,508`; B at odd depth) and **−1.0** at even depth, and AB's damped backup (`0.35·own+0.65·hard`, `:721`) propagates these out-of-range values into mixes. Root-at-hm=100 also yields a zero-edge root → `legal[0]` fallback (same mechanism as Bug 8's threefold root). **Independent reproduction:** on hm=99 probes, A/B/AB pick the drawing quiet move (scored 1.0) over captures in multiple positions; Mode C solver-on picks correctly, solver-off picks the draw — exactly as traced.
- **Fix:** single encoding everywhere — terminal returns 0.0 (loss) / 0.5 (draw) / 1.0 (win) — plus a regression test: hm=99 winning-capture-vs-quiet position must pick the capture in A, B, AB, and C (solver on/off). **Priority: immediate. Effort: ~1 hour + tests.** Note the fastchess script defaults to AB (Bug 5), so this bug is live in script-measured play today.

### 🔴 Bug 2 — Scalar attention softmax sums stale scratch: corrupted evals without AVX-512F

> **Status: FIXED 2026-12-10** (scalar path now sums `scores[..t_len]`; test-only thread-local `FORCE_NO_AVX512` added so the path is reachable on AVX-512 machines — compiled out of non-test builds). Regression test: `scalar_forward_matches_avx512_forward` (wp + pq/pk parity; thresholds sit ~100× below the corruption signature — pre-fix wp Δ≈0.13/mean|Δ|≈1.6 vs post-fix ≈0.001/0.02 residual kernel-order noise; verified to FAIL with fix reverted).

`scores` scratch is allocated `4 * t_len` (`src/pawn_net.rs:483`) sized for the AVX-512 kernel. The scalar fallback fills only `scores[0..t_len]` (`:618-628`) but then exponentiates and sums **all of `&mut scores`** (`:630-634`), folding `3·t_len` stale/zero entries (initially `exp(−smax)` each, later re-exp'd leftovers from previous rows/heads) into every softmax denominator, at every layer. On the dev box (7840HS) the AVX-512 branch hides it; on any CPU without AVX-512F — or ARM, where `avx512f_available()` is false (`:996-1007`) — every attention output is silently mis-scaled. No test covers this inline scalar path (the parity test exercises the AVX-512 kernel against an independent reference, `:1823-1877`).

- **Fix:** operate on `&mut scores[..t_len]` in the scalar path; add a scalar-vs-AVX512 parity test forced via env/trait flag. **Priority: immediate if Lily ever runs off the dev box; effort ~30 min.**

### 🟠 Bug 3 — UCI `go` handling and time management

> **Status: FIXED 2026-12-10** (`src/bin/uci.rs` rewritten): single-step `go` parser (all keywords incl. `depth`→budget table 8·2^d, `mate`, `infinite`, `ponder`, `searchmoves`); 1024-eval clamp removed (clock bounded by deadline only); side-to-move clock only; search on its own thread with stdin channel so `stop`/`ponderhit`/`isready` work during search (ponder bestmove held until hit/stop; finite searches defer piped `quit` to preserve stream semantics, `infinite` treats quit as stop); cooperative `EvalCtx.stop_flag`; saturating budget arithmetic in B/C (`fast_search.rs`); `AlwaysEscalate` advertised default corrected to false (clock play still escalates via deadline); `setoption` value = rest of line; silent `position` desyncs now warn on stderr; mate-in-1 probe in `expand_node_c` skipped once past deadline. Verified live: `go depth 4` searches for real (old code: 0.09s fallback), `searchmoves a2a3` → `a2a3` (old: `e2e4`), infinite+stop and ponder hold/release behave per UCI, huge-nodes+stop returns promptly. Revert-proof: HEAD uci.rs fails both probes. Residual: mate-oracle/veto overrun magnitude still unmeasured (bounded by node caps); pondering with `infinite` budget continues until `stop` (standard). **Re-audit hardening:** `go mate` with clock info now carries the clock deadline (1M-eval cap only when clockless — `mate_budget_deadline_capped_with_clock`, revert-proven); `Hash` option uses saturating multiply; `search_c`'s no-edge fallback respects `searchmoves`. Finite-search `quit` deferral retained deliberately (piped `go`+`quit` streams are this engine's primary test mode; `infinite` quit still stops+emits+exits).

All in `src/bin/uci.rs`:

- **Hard 1024-eval cap** (`:117`): `nodes = (budget_ms/ms_per_eval).clamp(8,1024)`. At `go movetime 5000` or 60s remaining, search stops at 1024 evals ≈1.8s and never uses its allocation; the 92% soft deadline (`:118`) is dead code at long TCs. This alone caps classical strength far below what the clock allows.
- **`parse_go` advances `i += 2` unconditionally** (`:84`): `go ponder wtime …` consumes the `wtime` token (parity shift — note the shift is move-count-dependent: a *single* `searchmoves` move happens to keep `wtime` aligned, other counts misalign); `searchmoves <moves>` is **not honored** regardless — verified live: `go searchmoves a2a3 nodes 64` still plays `e2e4` (analysis-GUI hazard). `go depth/mate/perft/infinite` are all ignored ⇒ falls back to the 100ms/≤1024-node path (`:103-119`; verifier: `go depth 5`, `go infinite`+`stop`, `go ponder wtime…` all return in ~0.1s). `infinite` in particular breaks GUIs/analysis that expect search-until-`stop`.
- **No `stop`/`ponderhit` handling at all** (command match `:150-257` has no such arms; search is synchronous in the input loop). `go nodes <huge>` sets no deadline (`:93-95`) and cannot be interrupted except by killing the process (verifier: `go nodes 100000` unfinished after 4s); `nodes` near `usize::MAX` overflows `budget*8+1024` (`fast_search.rs:1430`) / `budget*8` (`:773`) — in release this *wraps to a small cap* (e.g. `usize::MAX` ⇒ max_sims 1016, early termination rather than hang; debug panics).
- Deadline is only checked at sim/batch tops (`fast_search.rs:1436,775`; A only at `:484`); the root mate oracle (cap 2000 nodes, `:1391`), child mate vetoes (`:441,850-854,939`), and per-node mate-in-1 probes (`:1236`) run unchecked — overrun at very low remaining time is mechanistically certain, magnitude unmeasured (first-pass "tens of ms" was an unverified estimate; uncounted all-legal movegen per oracle node could exceed it). `budget_ms.max(5)` + min-8-nodes (`:116-118`) can overshoot a sub-10ms remainder. Clock fallback arms (`:96-102`) use the *opponent's* clock if only theirs was sent; `remaining=0` yields a 100ms budget (`:113-115`).
- `AlwaysEscalate` is advertised `default true` (`:156`) but code-defaults to `deadline.is_some()` (`:219`) ⇒ under `go nodes`, AB silently does *not* always escalate.
- **Silent `position` desync** (`:40-42,53`): an unparseable FEN silently keeps startpos; the first unrecognized move truncates the replayed history — the engine then searches a different game than the GUI shows, with no error surfaced. **EMA distortion** (`:236-240`): `ms_per_eval` updates from elapsed ÷ NN-misses, so cache hits, mate probes, and deadline-truncated searches inflate the measured rate (clamped ≤12) and shrink the next move's budget; `dn=0` moves (mate oracle, single-legal shortcut) leave it stale.

**Fix:** honor/remove the clamp (deadline becomes the real guard), token-correct `go` parsing (single-step, `searchmoves` filter at root legal list, `depth`/`infinite` mapped to budgets), `stop` via atomic flag checked in the sim loop (requires search off the input thread or a check with timeout — simplest: run `go` on a spawned thread, `stop` sets the flag/deadline), saturating budget arithmetic. **Priority: high (the clamp is a direct Elo cap at any TC ≥ 30s).**

### 🟠 Bug 4 — Mode C root choice uses raw mean-Q, ignoring solver proofs

> **Status: FIXED 2026-12-10** (`pick_best_c` extracted in `fast_search.rs`): proven-Win-for-opponent children excluded from the choice pool (fallback to full pool if all are proven-Win); solver rank added as tie-break *after* the primary key — robust-Q (Q, rank, visits, prior), most-visits (visits, Q, rank, prior) — rank-first was tried and caught by the hm=99 test (proved-draw quiet move outranked Q=0.67 capture), then corrected. Reuse-inherited visits now decayed ×0.5 at re-root (`reuse_decay`, Q preserved) — puzzles @64: 949/1000 with decay vs 948 without (neutral, kept as principled). Tests: `pick_best_c_excludes_proven_win_children`, `decay_root_visits_halves_counts_preserves_q`, `root_allow_restricts_search_choice` — all verified to FAIL with respective fixes reverted. The gate discontinuity itself (≥½-max threshold) remains by design (robust-Q), now over decayed counts. **Re-audit fix (M1):** decay now preserves Q *exactly* — sums scale by new/old count and positive counts never truncate to 0 (`decay_counter`; pre-fix 1-visit edges lost their Q entirely, odd counts inflated it; test updated + revert-proven).

`root_moves` Q is the plain backed-up mean (`fast_search.rs:1533`); `pick_best` special-cases only children proven **Loss** (winning for us, `:1542-1549`), then robust-Q/most-visits chooses by stale Q/visits (`:1550-1565`) with **no exclusion of children proven Win for the opponent** — even though selection itself is solver-aware (`:1301-1304`). A move whose child becomes solver-Win through deeper propagation (as opposed to mate-in-1-at-expansion, which backs up a single 0) retains accumulated positive Q from pre-proof sims; if its visits are ≥½ of max it can be chosen over a safe move. This is the same family as the documented Nf6 failure, where robust-Q's ≥½-visits gate excluded the higher-Q move Rxe1 at 4000 nodes (1287 visits vs 1335 needed — condition is `visits*2 >= maxv`; `regression/nf6-sac-blindness.md:54-60`). Two further robust-Q weaknesses the first pass understated: (i) the ≥½-max gate is **discontinuous** — one visit flips eligibility; (ii) root-edge visit counts are polluted by **subtree-reuse inheritance** — edges carry visits accumulated when the node was a mid-tree frontier in earlier searches, skewing both the gate and Q (flagged in `fnd-f4ce256169be`'s own reasoning, missed here).

- **Fix:** filter proven-Win children before robust-Q (unless all children are proven Win), include solver state in the robust-Q sort key, consider discounting/resetting inherited visits on re-root, and consider a Q-window that re-normalizes pre-proof visits. Add a synthetic test: a root edge that gets proven Win mid-search must not be played. **Priority: high, effort small.**

### 🟠 Bug 5 — Repo plumbing lies about what is being measured/run

> **Status: FIXED 2026-12-10.** `fastchess-match.sh` now defaults `SEARCH_MODE=c` (matching the UCI binary; verified by sourcing the script's variable block: `SEARCH_MODE=c`). `build-pgo.sh` stage 1 builds `--bin infer --bin puzzles_fast --bin uci` (was nonexistent `--bin tactics`) and training now also runs a Mode-C pass (`puzzles_fast --mode=c`) alongside s1/ab; the full two-stage script was run end-to-end successfully (`done: PGO binaries in target/release/`). Note: published strength numbers from prior script runs remain AB-era unless they recorded `SEARCH_MODE=c` — re-baseline per §9.

- `scripts/fastchess-match.sh:34` defaults `SEARCH_MODE=ab` and passes `option.Search="$SEARCH_MODE"` (`:37`). The UCI binary defaults to `c`, the README says Mode C is the engine — but script-based strength claims silently measure legacy AB (which also carries Bug 1). **Fix the default to `c` and re-baseline the published numbers.** (The 65%-vs-Blunder claim's env var is *not recorded* in the finding text — `fnd-f4ce256169be` notes the UCI default flipped to `c` but not what the script was invoked with; the load-bearing point stands regardless: the script as committed would not reproduce a Mode-C run.)
- `scripts/build-pgo.sh:27` builds `--bin tactics`; no `src/bin/tactics.rs` exists (`infer/match_fast/puzzles_fast/uci` only), and `set -euo pipefail` (`:18`) kills stage 1 always. **PGO build is currently broken** — fix the bin name (presumably `uci`/`puzzles_fast` training workload) or delete the script.

### 🟡 Bug 6 — Identity, repetition, and adjudication inconsistencies

> **Status: FIXED 2026-12-10 (a–d).** (a) Mode C nodes link/re-root by cozy `same_position()` with `hash_without_ep` table keys (clocks ignored; `NodeC.hash` is now the without-EP identity hash); pure fifty-move is excluded from intrinsic terminal and handled per-arrival via halfmove tracking along the selection path (sim-local draw leaf, no persistent proof; root at hm≥100 runs no sims). Transposition linking across clock differences verified by `create_child_links_across_clock_difference` (fails pre-fix: duplicates node) and `search_c_reuses_tree_across_clock_difference`. (b) Repetition keys use full hash only when an EP capture is *legal* (`effective_ep_file`: pawn presence + `is_legal`, pins included), else `hash_without_ep` — uncapturable EP no longer splits identity, capturable EP still does (`repetition_identity_ep_aware`). NN cache deliberately keeps full-hash keys (net input is EP-sensitive); encoder masking left alone (trained distribution). (c) `outcome()` checks mate/stalemate first (mate at hm=100 stands), then fifty, then *current-position* threefold, then material; K+B vs K+B same-colour added to dead positions; repetition counters saturate (`mate_at_hm100_is_win_not_fifty_draw`, `threefold_current_position_only`, `kb_vs_kb_same_colour_is_dead`). (d) Legacy `search.rs::terminal_value` reordered identically (signed encoding kept). Puzzles @64 unchanged: 949/1000. **Re-audit fix (M2):** selection checks per-arrival fifty *before* solver state (below intrinsic terminal mate) — a reused mate-1-proven node arriving at hm=100 is a fifty draw, not a mate win (`fifty_arrival_trumps_reused_mate1_solver`, revert-proven).

- **(a) Transposition identity stricter than its hash (fragmentation).** Nodes are keyed by `hash()` (excludes halfmove/fullmove) but linked/re-rooted only on full `Board ==` (`fast_search.rs:1371-1375,1416`). Cozy's derived `PartialEq` covers `inner, pinned, checkers, halfmove_clock, fullmove_number` (cozy-chess 0.3.4 `board/mod.rs:33-39`) — but `pinned`/`checkers`/`inner.hash` are deterministic functions of placement+side+rights+EP, so they are **red herrings**: the consequential fields are **halfmove, fullmove, and EP** (inside `inner`). The same placement+rights reached with a different halfmove (different capture/pawn-move ordering) fails equality ⇒ duplicate node created and the hash-table entry **overwritten** (`:1377-1382`), orphaning the old node; re-rooting after a transposition with different clocks discards the whole persistent tree (`:1418`). Move legality is preserved (equality check prevents wrong linkage), but DAG sharing, solver proofs, and visit statistics fragment — a silent tax on every transposition-rich position. **Fix (corrected in verification):** cozy already ships the right identity — **`Board::same_position()`** (`board/mod.rs:523-545`: `hash_without_ep` equality + `board_is_equal` + effective-EP legal-capture check). Use it (or replicate it) instead of `==`. Caveat the first pass underspecified: with clock-insensitive identity, fifty-move-terminal and repetition status become **per-arrival properties, not node properties** — storing one halfmove per node is insufficient; carry halfmove/repetition context per edge/arrival. (Exact-`Board==` cycles are currently impossible because fullmove is monotone; dropping clocks from identity makes clockless cycles representable — the solver must handle that, see §6 note in Bug 7.)
- **(b) Repetition detection is EP-sensitive.** cozy `hash()` includes the EP file on every double push (`set_en_passant`, `board/mod.rs:744,772`; `en_passant_is_valid` requires only the pawn behind, not a capturer). `HistoryBoard` counts repetitions by that hash (`board.rs:29-32,83`), so a position first reached immediately after a double push and later without EP hashes differently ⇒ threefold undercounts until a fourth occurrence. Affects `outcome()` (`board.rs:91-93`), winning-repetition guards (`fast_search.rs:314,1587`), and Mode C's `rep_count>=2` Draw proof (`:1227-1233`). SF (pin-aware), Ethereal and Blunder (pawn-presence only) all avoid the worst of this; cozy provides `hash_without_ep()` — but blindly using it would merge positions where EP *is* legal, which are genuinely different. **Fix (correct FIDE identity):** EP enters the key only if a legal EP capture exists (pin-checked) — again, exactly cozy's `effective_ep()` inside `same_position()`. Note also the **identity inversion** between Lily's two structures: the NN cache keys on `hash()` only (clock-insensitive — correct for this clock-blind net — but EP-sensitive, splitting on uncapturable EP the net's encoder also always emits, `pawn_net.rs:831`), while the DAG is clock-sensitive (6a). Net v3 should mask uncapturable EP in *both* encoder and keys.
- **(c) Adjudication ordering.** `HistoryBoard::outcome()` checks fifty-move **before** mate (`board.rs:88-93`): mate delivered on the 100th halfmove is a draw in `match_fast` adjudication (`src/bin/match_fast.rs:220-228`) but a win in search terminals (`fast_search.rs:47-52`, legal-empty checked first). Per FIDE/USCF practice the mate stands when delivered on that move. (Blunder's 8.5.5 fix for this family is ply-1-limited, §3.4 — Lily's legal-empty-first shape is the right model, not Blunder's condition.) Also: `outcome()` draws if **any** hash *ever* reached count 3, with no current-position or irreversibility reset (`board.rs:91-93`) — fine for match_fast's check-every-ply loop (`match_fast.rs:183-187`), wrong as a general predicate (though note `seen` never resetting on irreversible moves is harmless: pre-move positions cannot recur). `insufficient_material` (`board.rs:123-151`) covers only KvK and K+minor-vs-K; K+B vs K+B with same-coloured bishops (dead position) is scored live. Repetition counts are unsaturating `u8` (`board.rs:25,83`) — >255 occurrences would wrap in release, but `match_fast` caps games at 400 plies (`match_fast.rs:183`), bounding same-hash occurrences to ~200; reaching 255 needs an unbounded UCI replay. Latent, not practical.
- **(d) Legacy terminal ordering.** `search.rs:418-420` `terminal_value` returns draw at `halfmove>=100` *before* the mate check (`:433-437`) — same bug, in the puzzles-tool path. Fix together with (c): mate/stalemate (legal-empty) first, then fifty-move, then insufficient.

### 🟡 Bug 7 — Persistent solver state leaks across `position` commands

> **Status: FIXED 2026-12-10.** `EvalCtx` now snapshots game-history repetition counts (`hist_snapshot`, via `HistoryBoard::repetition_counts()`); each `search_c` checks append-only growth against the snapshot — a continuing game appends (proofs stay valid, no cost in normal play), a new setup/analysis history invalidates history-dependent proofs only (`invalidate_history_proofs`: mate-in-1 and terminal mate/stalemate/fifty proofs are board-intrinsic and survive). Selection additionally rechecks `rep_count>=2` at every node, so an expanded node that becomes a repetition later in the same game is treated as an exact draw without rerunning expansion. Tests: `history_append_only_detection`, `invalidate_history_proofs_keeps_intrinsic`, `bug7_stale_rep_proof_invalidated_on_new_history`, `bug7_expanded_node_rechecked_for_repetition` — both integration tests verified to FAIL with their respective fix disabled. Residual (documented in the solver-soundness note below): threefold is claimable-not-automatic under FIDE; engines conventionally treat it as drawn.

`ctx`/`c_tree` survive `position` (only `ucinewgame` clears, `uci.rs:195-202`), and re-rooting is by board hash/equality only (`fast_search.rs:1413-1419`). A node proven Draw via game-history repetition in one line keeps `solver=Draw` (`:1228-1233`) when the same board is later set up as a fresh analysis position with unrelated history — search can then stop immediately on the stale proof (`:1435`), and because `est_wp01` solver precedence is unconditional (Bug 1 note), the stale Draw also infects FPU/`edge_q_c` estimates, not only the stop check. Conversely, a node expanded while `rep_count=1` is never rechecked when the count later becomes 2 (expansion is one-shot, `:1463-1472`). Normal game flow (`ucinewgame` per game) avoids the worst of it — within one game rep counts only grow, so a rep-Draw stays valid; analysis use does not. **Fix:** clear or epoch-tag the tree on `position` changes that alter history; recheck repetition at selection time for expanded nodes (cheap: `rep_count` lookup on the path, like terminal checks).

**Solver soundness, assessed in verification:** finite proof derivations are timestamp-ordered (a node is set only from already-known children, `recompute_solver_c:1329-1364`), so DAG transpositions/cycles alone cannot create circular proofs, and exact-`Board==` cycles are currently impossible (fullmove monotone). The genuine unsoundness vectors are the *history/clock-dependent leaves* frozen at node creation — rep-Draw (`:1228-1233`) and fifty/terminal status (`:1133-1138`) — valid only for the context of first creation. This bites cross-`position` (above), stale-recheck (above), and would bite *within* the Bug 6a fix if identity drops clocks without per-arrival context. Also note rules status: threefold is *claimable*, not automatic (fivefold/75-move are) — engines conventionally treat it as drawn, but Mode C's "proven Draw" overstates the rules status; search-internal repetition is handled only by ancestor-cycle→0.5 backup (`:1482-1501`), never as proof, which pollutes Q along cycling lines with 0.5s (correctness-safe, value-noisy).

### 🟡 Bug 8 — Panic surface on malformed nets / NaN values

> **Status: FIXED 2026-12-10.** Loader: checked offset/product/size arithmetic (`checked_add`/`checked_mul`, PAWN2 scale-count must divide element count) plus a full shape-validation block (every consumed tensor's dims checked against the architecture derived from `piece.weight`, incl. head_dim divisibility, GAB template shapes, both value-head variants, non-empty `vr_logit`) — malformed files now `Err` naming the tensor (`loader_rejects_bad_square_dims`, `loader_rejects_overflow_dims`, `loader_rejects_truncated_file`; validation initially mis-stated `templates.bias` as `[16]` vs `[4096]` — caught by the existing real-net parity test, corrected). NaN safety: shared `policy::cmp_f32` (NaN sorts as −∞) used at every live-path comparator (`policy`, `fast_search` incl. `pick_best_c` tuple keys rewritten as chained comparisons, legacy MCTS prior sort, bins infer/match_fast/puzzles_fast); a NaN-poisoned net file now yields a legal bestmove instead of panicking. `search_a` guards `top_k`/`finalists` ≥1 and the early-exit slice length. Search thread wrapped in `catch_unwind` (panic ⇒ fallback move, tree dropped, engine survives) and net loading likewise; thread-join failure now emits a legal fallback instead of exiting. Live probes: truncated net → graceful load error + legal fallback; NaN net → legal bestmove, no panic. Residual by design: net-load failure still plays `legal[0]` (never-hang fallback); Nano (`net.rs`) loader not shape-validated (unreachable from UCI beyond load dispatch). **Re-audit hardening:** flatten-head `value_dim == 0` now rejected (`loader_rejects_zero_value_dim`, revert-proven); zero-warning release build (dead `leaf_node` stores removed).

- PAWN loader validates magic, trailing bytes, tensor existence, and layers>0, but **shapes** of most tensors are unchecked and indexed directly (`pawn_net.rs:343` `t.data[0]`, `:349` `t.dims[0..1]`, `:451-452` slices; only `piece.weight` dims are shape-validated, `:282-285`) — a truncated-but-parseable net file panics in load or forward instead of returning `Err`, killing the UCI process mid-`go` (no `catch_unwind` anywhere in `uci.rs`). Loader size arithmetic (`num*4`, dims product, `take`'s `off+n`, `:214-221,239-275`) can overflow on adversarial headers; release profile has no overflow checks (`Cargo.toml:13-16`).
- NaN/Inf logits (bad net, or Bug 2 on exotic hardware) panic at every `partial_cmp(...).unwrap()` sort: `fast_search.rs:308,359,496,1264` (expansion sort — missed in first pass), `policy.rs:60`, root pick `:1557`.
- Latent API panics: `search_a` with `top_k=0` ⇒ `surv[0]` index panic (`:481`, latent — defaults are 3); `PawnEval::evaluate` is `unreachable!()` (`search.rs:82`) — code-reachable via `AnyEval::LocalPawn` (`:112`) but **no shipped caller** calls `evaluate()` on LocalPawn (`Searcher` uses `eval_board`, `search.rs:574`), so latent only; `ServerEval` expects on IO (`search.rs:210-212`, archive-only path). *(Removed in verification — false positive:* the widening-gate "all edges gated ⇒ returns edge 0" item: with widening on, `widen_limit ≥ 1` and the rank-0 edge is a permutation element, always eligible; with widening off the limit is `usize::MAX`. All-gated cannot occur on a non-empty edge list.*)* Mode C on an already-threefold **or fifty-move** root expands to no edges and falls back to `legal[0]` (`:1228-1233,1581`). Net-load failure in UCI plays `legal[0]` (movegen order) every move (`uci.rs:242-244`) — safe but blind; it does `eprintln!` to stderr (whether fastchess surfaces that as protocol garbage is unverified — fastchess generally logs stderr separately).

### 🟡 Bug 9 — Smaller misclassifications and oracle limits

> **Status: the `is_tactical` castling bug FIXED 2026-12-10** (target must hold an *opponent* piece; king-takes-own-rook no longer counts as a capture — `is_tactical_castling_is_not_a_capture`, revert-proven). Remaining items are documented design limitations, not bugs to patch in place: exact SEE (§7.1 transplant), quiet-mate blindness of the mate oracle, underpromotion suppression (net v3 item, §8.5), legacy MCTS hash-only DAG linking (tools-only).

- Legacy `is_tactical` treats **castling as a capture** (`search.rs:378-380` — cozy castling target holds own rook; no colour check), so castling is always “tactical” in top-k narrowing (`:580-590`) and qsearch (`:511-518`). `fast_search::is_capture` gets this right (`:62-63`). Tools-only impact.
- `see_approx_cp` is 1-ply (`fast_search.rs:77-92`): victim − mover iff *any* legal recapture exists on the target (for promotions the mover value *is* the promoted piece, `:84-86` — corrected from first pass). Ignores x-rays, multiple attackers/defenders, deeper-swap accounting, and non-capture promotions (returns `i32::MIN/2`). Acceptable as a sharp-reply ranker; **not** acceptable as a pruning/veto oracle (§7 wants the real swap).
- Legacy MCTS DAG links by hash-only with **no board verification** (`search.rs` `dag.get(&h)` → link) — clock-insensitive sharing with first-reach board frozen; the mirror image of Mode C's over-strict equality (64-bit collision risk negligible, identity semantics inconsistent with Mode C).
- Mate oracle (`fast_search.rs:96-148`): only *checking* attacker moves are tried, so quiet mate-in-2/3 (zugzwang mates) are invisible; the node cap counts only checking moves while movegen for *all* legal moves at every node is uncounted latency (`:100-108`). In Mode C this probe runs at **every** frontier node (`:1235-1246`) — see §5 for cost. Correctness is safe (returns Some only on fully-proved lines within cap), completeness is not.
- Underpromotion suppression (`pawn_net.rs:773-774`): prior −1e9 for N/B/R promotions in `legal_logits`. In B=1 PUCT these edges get prior≈0 and are visited only via FPU accidents or solver wins. Knight-underpromotion defenses (stalemate avoidance, fortress draws) are systematically missed. Any future net should give underpromotions their own logits (or at least queen-promotion slot sharing only for *quiet* promotions).

---

## 5. Performance audit — where the overhead and the ceiling are

Raw forward is ~1.8ms. (The "2.56ms/eval effective ⇒ ~30% overhead" figure is AB-era provenance — §2.5 caveat — so treat the aggregate below as a hypothesis to profile in Mode C, while the individual mechanisms are code-confirmed.) Hot-loop costs beyond the matmuls, in payoff order:

1. **Per-forward allocation churn.** Each B=1 forward allocates ~20 scratch Vecs zero-filled (`pawn_net.rs:445-498,685-705,711-737`), clones V for ValueResidual (`:526`), copies square tokens into a fresh pack (`:694-700`), and `to_vec()`s pq/pk per board (`:754-755`) — on the order of ~1MB allocation/zeroing per eval at B=1 *(unverified estimate from scratch sizes, not measured)*, pure allocator traffic on top of 1.8ms compute. *Fix:* workspace struct owned by `EvalCtx`, reused buffers, in-place residual blend. Expected: several % of forward time, more at small batch.
2. **Mate-in-1 probe per expansion.** `expand_node_c` calls `find_forced_mate_nodes(…,1,…)` (`fast_search.rs:1236`), which generates all legal moves, plays each, and checks `in_check` (`:100-108`) — for *every* frontier node, before the NN eval it usually precedes by “false”. *Fixes:* king-distance prefilter (no mate-in-1 if kings are far apart and no checking attacker geometry — cheap necessary conditions), candidate restriction to checking moves via attack generation instead of play-all, and memoizing the *negative* result per node (correcting first pass: within a persistent tree an NN-expanded node has `expanded=true` and the probe never reruns; recomputation happens only for fresh/duplicate nodes, e.g. after Bug 6a tree discards — still a real cost, different mechanism). Store a tri-state (unknown/no-mate/mate) instead of a bool.
3. **Child hashes for all edges at expansion.** `play(&board,mv).hash()` for every legal move (`:1272`), then the chosen child board is played *again* in `create_child_c` (`:1370`). ~35 wasted clone+play+hash per expansion. *Fix:* compute `child_hash` lazily on first selection of that edge (selection already needs it for path-repetition checks, `:1481-1484` — but only for the *selected* edge), or play-and-cache the child board in the edge.
4. **Board/legal clones around eval.** Board+legal cloned before `eval_one` (`:1256-1257`), legal cloned again into the miss batch (`:274` `to_vec()`), miss boards cloned again (`:256`). *Fix:* pass slices/references through `eval_batch` (it already takes `&[Board]`/`&[Vec<Move>]` — the clones are caller-side caution, mostly removable).
5. **NN cache economics.** Direct-mapped single-entry slots (`:180-182`), unconditional eviction on collision, O(L²) linear `find` alignment on hits (`:228-235`), double softmax allocation (`:193-201`). Default 8192 entries (`:22`) vs 400 evals/move × 100+ moves/game with an 8MB default Hash. *Fix:* 2–4-way set-associative with simple aging, store logits in move-sorted order for binary-search alignment (or store probs directly and skip re-softmax on hit), default Hash raised (e.g. 256MB ⇒ 256K slots still only ~100MB worst-case given per-entry Vecs — measure entry size first; the current `mb*1024` slots mapping should arguably be bytes-per-entry aware).
6. **SipHash HashMap per child** in the DAG table (`:1160,1371,1380`) and per-simulation `path` Vec allocation (`:1440`). *Fix:* FxHash/ahash (deterministic, much faster) for the tree table; smallvec/static array for path (depth ≤512 safety cap, typical <30).
7. **Repeated runtime CPU-feature detection** in hot helpers: `is_x86_feature_detected!` per `dot_f32` (`pawn_net.rs:942-946`), per matmul (`:1356-1357`), per-call `avx512f_available()` in norm/attention branches (`:851,996-1007`). std caches these in atomics (cheap but not free on per-row paths). *Fix:* resolve once at load into `PawnNet` capability flags.
8. **Quantization tax at load:** fp32 weights *and* packed INT8 copies both built (`:344-371`) even when VNNI is unavailable and the packed copy is never used; `QuantLinear::from_fp32` runs per tensor at every `isready`-adjacent load. Minor (load-time only) but free to gate on the same capability flag.
9. **Sequential sections block thread scaling.** Attention heads (`:589-606` loops), RMSNorm rows (`:502-504,655-657`), GAB pool fallback, and split/qk-norm (`:509-522`) are single-threaded even in `forward_batch_par`; measured B=8 parallel gain is only 1.19×/board. Any SMP plan (§7) must parallelize or batch across these sections, not just the matmuls.
10. **Node evaluation of never-expanded children.** `NodeC::new` generates legal moves for every created child (`:1132`) even if PUCT never expands it. With FPU selection most children are created-but-unexpanded; deferring movegen to expansion saves a full `generate_moves` per created node. (Terminal detection needs legal count — compute lazily with the same deferral, storing `Option<Vec<Move>>`.)

**Aggregate realistic gain (conditional):** *if* Mode C profiling confirms an AB-like overhead gap, items 1–6 plausibly recover most of it (~1.3–1.4× effective evals ≈ +12–18 Elo at ~30/doubling — arithmetic: 30·log₂1.42 ≈ 16). Profile Mode C first; do not book this Elo on the AB-era premise. Item 9 + batched-leaf selection is multi-thread-only upside (§7.10) — at 1 core sequential batching measured ~0 gain — and changes search dynamics, so it needs its own A/B (§9).

---

## 6. Strength gaps vs a 3100–3200 engine, mapped to causes

1. **Eval quality / net inputs (primary).** 3.16M-param net, no history/50mr/threat inputs (§2.2), single win-prob head. Documented blindness: Nf6+ sac where prior 0.69 + leaves ~0.51 at 4000 evals still choose the losing move (`regression/nf6-sac-blindness.md`). 3200-class nets (SF NNUE) see king-relative piece-square + threats + pawn structure, trained on billions of SF-generated positions with staged curricula. Lily's net is several× smaller and trained on far less.
2. **Search depth per move.** ≤1024 NN evals/move by UCI clamp, ~550 evals/s ⇒ <2s/move at *any* clock. No iterative deepening to spend long clocks productively; PUCT visit counts at the regression position were 66–1287 for the best move at budgets 400/4000 — the tree barely gets started before the budget dies.
3. **No selective machinery.** No null-move/LMR/futility/RFP/razoring/check-extensions/qsearch in the default path. Horizon effects (unresolved captures/checks at frontier leaves) are handled only by visit volume, which item 2 caps. SF/Ethereal/Blunder all compound a cheap eval with selective depth; Lily spends uniform visits and uniform 1.8ms evals.
4. **Ordering = prior only.** No history/killer/counter/capture-history/correction anywhere in `fast_search`. Under fixable budgets, ordering *is* the search. (PUCT priors are strong, which is why this ranks below eval quality — but priors are exactly what fails in the Nf6 case, where history/SEE/qsearch grounding would have vetoed.)
5. **TT is memoization, not cutoffs.** 8K-slot NN cache + HashMap DAG with no depth/bound/age semantics (§2.4). AB engines skip whole subtrees via TT cutoffs; Lily re-derives backed-up values through the DAG but never *cuts* on a stored bound. The raw-outputs-only cache discipline is correct and should be kept if a bound-TT is ever added beside it.
6. **No SMP.** One thread, B=1. (Rated pools are typically 1-core — SMP buys local/TC strength, not CCRL Elo. See §10.)
7. **No tablebases, no contempt/draw tuning.** Endgame knowledge stops at a partial insufficient-material check (Bug 6c). Draws are flat 0.5 with no draw-score knob in UCI.
8. **Time management wastes clock.** 1024 cap (Bug 3), fixed `remaining/22` fraction, no soft/hard split, no stability-based early stop, no pondering (and `ponder` token parsing broken). At classical TCs Lily plays far below its allocation.
9. **No opening book.** Every position is searched from scratch at capped budget; book moves are free strength *and* bank clock for later (under a remaining/22 allocator the banking effect is weak — budget is a fixed fraction of *remaining* time — but avoidance of early blunders is real).

---

## 7. Transplant matrix — what to take from SF/Ethereal/Blunder, and how

Expected-Elo ranges are *transfer estimates*, anchored on the source engine's measured value where one exists (Blunder's numbers above; SF/Ethereal SPRT labels “gainer/non-reg”). PUCT already subsumes part of LMR-style allocation, so AB-engine numbers are upper bounds here. **Do not sum the high ends** (they total ~+285, which would contradict §10's phase targets): items overlap and subsume each other. Every item needs the §9 gate before adoption. Classification: #2 top end, #3, #8, #9 are (c) speculation anchored only by analogy; #4/#7/#11 are (a) anchored in Blunder measurements; most others (b) reasoned.

| # | Technique (source) | Lily adaptation | Guards (copy these!) | Expected | Effort |
|---|---|---|---|---|---|
| 1 | **Exact SEE swap** (SF `position.cpp:1389`, Ethereal `search.c:690`) | Replace `see_approx_cp` (`fast_search.rs:77`); use for AB triggers, sharp-reply choice, qsearch filter, later pruning | x-ray attacker revelation; king captures only if no other defender; EP/promo/castle pass at threshold ≤0 | enabler (see #2) | M |
| 2 | **SEE+delta qsearch as leaf grounder** (Ethereal `search.c:643`, SF `:1787`, Blunder `:692` +25.9 measured) | Free (non-NN) tactical search around frontier values: stand-pat material bound + capture search; **blend/veto only** — e.g. confirmed −B after best defense caps leaf wp; never replace wp wholesale | don't prune in-check evasions (Blunder's flaw), don't prune checks or recaptures on prev square, don't prune when best is losing, promotion futility allowed (SF20 `54845c3e`, verified) | +20–30 anchored in Blunder's +25.9; upper end extrapolates the *grounding* benefit for Nf6-class blindness — unmeasured, verify on regression suite before claiming >30 | M |
| 3 | **Solver-aware root + draw handling** (Lily-native fix, Bug 4; Ethereal jitter `search.c:234`) | Exclude proven-Win children at root; optional draw-score <0.5 when winning (contempt), jitter to avoid rep-blindness in won positions | only when wp_root high and a non-repeating alternative is not mate-losing (existing guard shape `:1586-1597`) | +0–15, prevents sold wins | S |
| 4 | **History priors** (SF main/cont/pawn, Ethereal butterfly+cont−1/−2; Blunder measured history +19.0, counter bonus +5.1) | Global tables updated on AB-backup fail-high/low; bounded multiplier/tie-break on NN prior; LMP-style expansion caps for low-prior quiets *after* a proven non-losing move exists | gravity update; update only with direction-match (SF `:1629` shape); key capture-history *pre-move* (SF20 `a37ad9c8`, verified via patch) | +10–30 in AB/B modes (anchored: Blunder history +19); less in pure C | S–M |
| 5 | **Correction-history analogue** (SF `:85-131`; SF20 queen-split + ss−6) | Residual (backed-up − NN) keyed by pawn structure × minor config; small clamped bias (± few % wp) added to leaf values; cache stores *raw* NN (already does) | update only non-capture best moves with matching error sign; clamp hard; decay with age | +5–25 | M |
| 6 | **Null-move / RFP-style veto triggers** (all three engines) | Not AB cutoffs — *veto/escalation triggers*: if cheap qsearch after a null move still loses, deprioritize/veto that subtree or escalate budget there | non-PV-analogue (only as trigger), non-pawn material present, never on decisive values (SF20 #7379 revert lesson) | +10–30 as grounding, risky as cutoff | M |
| 7 | **Aspiration-style budget escalation** (Blunder +23 aspiration, +17 fail-extend; SF stability TM) | Iterative budget doubling at root: if best move/Q swings between rounds, extend budget ×1.3–2 once; stop early when stable and clear | cap extension by remaining clock; never extend into decisive proof (solver already stops) | +10–25 at fixed TC | S |
| 8 | **Syzygy WDL + root DTZ filter** (Ethereal `syzygy.c:53-114`, SF `:922-973`) | Fathom-style probe: root moves to TB-loss filtered pre-search; in-tree WDL stored as solver states | halfmove=0, no castles/EP, cardinality ≤ TB, depth gates per Ethereal | +10–25 (endgame-heavy), more at LTC | M (dependency + board conversion) |
| 9 | **Book** (Blunder Polyglot, minus the 2s delay) | Small curated book; instant moves bank clock | deterministic seed rotation for variety in matches | +5–20 at blitz (clock banking + avoidance) | S |
| 10 | **Batched-leaf Mode C** (Mode B virtual-loss `:779-795` proves the mechanism) | Select K sims with virtual loss, batch-eval K leaves (forward_batch), backup all | K=4–8; keep solver correctness (proofs only from completed backups) | **1-core expectation ≈ 0×**: sequential batching measured zero gain (B=1 1.79–1.81ms vs B=8 seq 1.82–1.92ms/board, two runs). 1.5–3× requires parallelising §5.9 sequential sections + multi-threaded search — worth **0 rated Elo in 1T pools**, real gains only locally/multi-core. (First-pass 1.5–3×/​+15–40 claim was wrong for the stated 1T target.) | L |
| 11 | **Singular-style confirmation** (SF/Ethereal singular, Blunder singular +6.8) | If top root move dominates by a wide Q margin, spend focused visits trying to refute alternatives before committing | only with TT/DAG depth to define “dominates”; budget-capped | +0–15, test-heavy | M |
| 12 | **Lazy-SMP-style parallel PUCT** (SF/Ethereal SMP models) | Independent trees sharing NN cache (raw outputs), vote by visits/Q at deadline — *only* if target pool allows threads | NN cache must be concurrent (currently `&mut` EvalCtx); deterministic mode for testing | local/TC only; **0 rated Elo at 1T pools** | L |

**Explicitly not portable:** ProbCut/singular *searches* as-is (each excluded search costs 1.8ms here vs ~μs static eval there — they multiply NN calls); handcrafted eval terms and PK cache; magic/PEXT movegen replacement (cozy stays); Ethereal's per-step Elo labels (11.80-era, not additive); SF's Lazy-SMP vote (no parallel AB workers to vote among); Blunder's LMP-without-capture-exemption and qsearch-check-evasion pruning (known flaws).

---

## 8. Net roadmap — where the 300 Elo actually is

Ordered by expected value per effort. All items gated by §9 (SPRT vs frozen lily_v2 at equal evals *and* equal time; puzzles are a sanity check, never the selector).

1. **History/50mr/repetition inputs.** Add: halfmove-clock plane (or scalar embedding), repetition-count planes (zero/one/two occurrences of current position in *game* history — note search-internal repetition is handled by proof/cycle rules, game history is the net's blind spot), and last-move planes if the training pipeline supports them. This fixes whole blindness classes (50mr proximity, rep avoidance when winning/losing) that search currently patches with guards. Your Nano encoder had halfmove+threat planes (`net.rs:542-585`); port the *curriculum* if not the code.
2. **Threat/attack features.** SF's FullThreats is first-class for a reason: “my piece is attacked by a lesser piece” is among the most tactical features a from-scratch eval misses. Cheaper Lily analogue: attack maps per piece-type (who attacks this square) as input planes, or attacker→victim pair tokens à la FullThreats. *Hypothesis (not measured anywhere isolated):* this is the largest single-feature gain, especially for sac/hanging-piece blindness — no published isolated FullThreats ablation was cited in audit, so treat the ranking as a prior to test with a feature-ablation SPRT, not a fact.
3. **Tactical/sharp data.** Nf6+ is not exotic — it is a *checking sac with a discovered-check follow-up*. Training labels from SF-depth-scored sharp positions (checks, sacs, SEE-negative captures), upweighted, plus the existing blunder-harvest pipeline (`keep-fails` corpora in the archive) as hard-negative mining, directly targets the documented failure family. Verify with an expanded regression suite (§9), not puzzles alone.
4. **Capacity + data scaling, jointly.** d192×8 / 3.16M params is small by 2026 standards. SFNNv20-class nets are ~100MB quantized with 1024-wide FT. Lily need not match that — but a v3 at d256×12 or equivalent, trained on an order of magnitude more positions with an SF-style staged curriculum (SF-scored first, then rescored), is the realistic +80–150 Elo step. Latency must be budgeted *in the contract*: every capacity increase pays 1.8ms→X ms per eval, and §1's scaling curve (~30/doubling) prices that trade. A net that is +100 Elo at equal evals but 3× slower is 100 − 30·log₂3 ≈ **+51 net** (arithmetic corrected in verification; first pass said +45, implying an unstated ~35/doubling slope) — still good, but measure both axes.
5. **Underpromotion logits.** Give N/B/R promotions their own policy slots (or share queen slot only for quiet promotions). Small Elo, occasional game-saver; also removes a systematic prior-zero that FPU/selection must waste visits overcoming.
6. **Distillation track (parallel decision, §10 Phase 3).** Distill transformer policy+value into an incremental NNUE (HalfKAv2_hm-style features, accumulator, i8 FT à la SF20) and build/extend an AB search around it. This is the only identified path to 3100+ at 1 core, because it changes eval cost by ~100×, not ~2×. The archive's `lily-nnue` research notes (HalfKAv2_hm + staged training + SPRT selection) are the starting blueprint. Treat as a new engine core sharing board/training/data infrastructure — months, not weeks.

---

## 9. Measurement protocol (so the roadmap stays honest)

- **Primary ruler:** equal-clock fastchess SPRT (pentanomial) vs frozen anchors — Blunder 8.5.5 (2695 @40/15, ~2662 Blitz-equivalent — label the TC every time) for the 2700s, Ethereal 12.25 for the 3300s stretch goal — at the `concurrency=4` setting your scripts already use (8 physical cores; conc 8 SMT-drags AVX-512 evals asymmetrically). Fix `SEARCH_MODE` default first (Bug 5) so runs measure what you think they measure.
- **Secondary (paired deltas only):** SF-limited @50ms match_fast with draw-corrected paired Elo. Good for detecting ±20 Elo between Lily builds; never quote as absolute Elo.
- **Tertiary (sanity):** puzzles @fixed budgets (catches search regressions), Nf6 regression suite (expand it: every Bug-1/4/6 scenario becomes a position + expected move class), perft suite (new — cozy is trusted, but the *wrapper* identity/repetition logic is not).
- **Budget curves, not point estimates:** report Elo at ≥3 budgets (e.g. 64/128/256/400) for any search change. Lily's flat game scaling (~31/doubling) vs steep puzzle scaling is exactly the trap point-estimates hide.
- **Sample sizes:** ±20 Elo needs ~800–1500 games pentanomial SPRT; n=100 runs (several in the current record) only resolve ±75+. Label every number with n and TC. The 65%-vs-Blunder claim (n=86) and 0/38-vs-Ethereal claim are *directional*; re-baseline after Phase 0 at n≥400.
- **Equal-evals *and* equal-time for net changes** (§8.4). Search changes: equal-time primary, equal-evals secondary (a search that wins only by spending more evals is a time-management change, say so).

---

## 10. Phased roadmap to 3100–3200

Elo expectations are cumulative estimates with wide error bars; gates are pass/fail, not vibes. “Days” assume one focused developer; the net phases assume training-data availability from the existing archive pipelines.

### Phase 0 — Correctness (days). Exit: ~2700–2800 (wide bars), trustworthy ruler.

1. Bug 1 (terminal encoding) + hm=99 regression tests in all four searches.
2. Bug 2 (scalar softmax slice) + forced-scalar parity test.
3. Bug 6a/b/c/d (identity fields, EP-capturable repetition key, mate-before-fifty ordering, dead-position draws, saturating counters) + perft suite.
4. Bug 4 (solver-aware root) + synthetic proven-Win test.
5. Bug 5 (script default → `c`, PGO bin fix) + re-baseline vs Blunder n≥400.
6. Bug 3 quick wins: remove/raise 1024 clamp (deadline-guarded), saturating budget math, single-step `go` parser honoring `searchmoves`.

Gate: all regression tests pass; puzzles parity (±0.3% @400); Blunder re-baseline published with n/TC. Expected Elo: +0–20 (mostly AB/script path; Mode C gains are in *won games no longer drawn*).

### Phase 1 — Speed + grounding (1–3 weeks). Exit target: ~2850–2900.

1. §5 items 1–6 (scratch reuse, lazy hashes, mate-probe prefilter/memo, cache widening, fast hash, deferred movegen).
2. Exact SEE (§7.1) → qsearch grounder/veto (§7.2) validated on Nf6 suite *without* breaking puzzles.
3. History priors (§7.4) in AB/B; correction-history analogue (§7.5) prototyped behind a flag.
4. TB root filter (§7.8), book (§7.9), contempt/draw knob (§7.3), budget-escalation TM (§7.7) + proper `stop`/`infinite` (Bug 3 remainder).

Gate: each item SPRT-gated individually (Blunder anchor, n≥800 for keeps); cumulative **≥+70** vs Phase-0 baseline at equal clock (raised in verification: the first-pass ≥+40 gate could pass ~45 Elo *below* the ~2850–2900 exit target from a ~2770 baseline — gate and exit target must be consistent). Kill criteria: any item that wins puzzles but loses matches at n≥800 is reverted (the AB2-tight-gate precedent).

### Phase 2 — Net v3 (weeks–months, data-bound). Exit target: ~2950–3050.

1. History/50mr/repetition inputs (§8.1).
2. Threat features (§8.2) — the big one.
3. Sharp-position training (§8.3) + underpromotion logits (§8.5).
4. Capacity/data scale-up (§8.4) with latency contract (measured by `infer --bench`). **Sizing warning (verification):** naive FLOPs scale as ~(256/192)²·(12/8) ≈ 2.7× for d256×12 ⇒ ~4.8ms/eval at current kernel efficiency — a ≤2.5ms target at those dims requires kernel/quantization wins or smaller dims, not an assumption. State dims *and* measured ms/eval in the gate; the equal-time SPRT is the arbiter either way.

Gate: SPRT vs lily_v2 at equal evals *and* equal time, n≥1000; Nf6 regression must flip or demonstrably narrow (Q-gap closure in root telemetry counts as progress signal, not a pass). Expected: +80–150 if features+data land; +30–60 if only one of the two does.

### Phase 3 — The 3100+ decision (months). Exit target: 3100–3200 *rated*.

At ~3000, the transformer's cost structure is the binding constraint (§6.2–6.3): even heroic tuning of Phase 1–2 items buys doublings at ~30 Elo each, and +300 Elo needs **~10 doublings (~1000×)** (correcting first-pass "30 doublings", which misstated the gap 3×) — not available from a 550 evals/sec start at fixed quality. Choose explicitly:

- **(a) AB+NNUE core (recommended for rated 3100+).** Distill/replace the eval with an incremental NNUE (SF20 blueprint: K32H3-style PSQ or HalfKAv2_hm, threats, factorized layer stacks, i8 FT), keep cozy board + training data + solver lessons, build the SF/Ethereal-style AB stack (TT, histories, SEE, pruning with §3 guards, qsearch, Lazy SMP) around μs evals. This is a new engine core; reuse rates/scaling laws from §1 to sanity-check progress (expect the familiar “first 2700 in weeks, next 300 in months of tuning” curve — Ethereal/Blunder/SF all show it).
- **(b) Cheaper transformer.** Distill to a ~0.3–0.5ms net (batched leaves (§7.10) add ~0 at 1 core sequentially — the gain must come from the smaller net itself, not batching), accept a likely ~3000–3100 ceiling at 1 core. Lower risk, keeps the current search/solver investments, probably insufficient for 3200.
- **(c) SMP/batching for unrated strength.** Threads option + parallel sections (§5.9). Buys real strength on your machine, **zero** on 1-core rated pools. Do only if the goal is local/TC play, and say so in claims.

**Rating-pool honesty:** “3100–3200 Elo” is meaningless without a pool/TC/core-count. CCRL-style ratings are 1-core; Lichess-bot/rapid pools are effectively multi-core with different TC distributions. State the target pool before Phase 3, or the phase cannot be gated.

---

## 11. Risks and open questions

- **Cozy-chess as permanent ground truth** is a strength (legality) and a ceiling (clone-per-move, no incremental state access for SEE/TT tricks). Phase 3(a) may need an internal bitboard layer *beside* cozy (attack generation for SEE) without replacing legality — budget for the impedance mismatch (Bug 6a identity fields are the seam).
- **Training data is the long pole** for Phase 2/3. SF-scale data (billions of SF-scored positions) is not reproducible casually; the archive's existing corpora + blunder-harvest pipeline determine what's achievable. Audit data assets *before* committing to Phase 2 scope.
- **Puzzles ≠ Elo** at Lily's scale specifically (984/1000 @400 coexists with ~2800). Every phase gate above therefore requires match SPRTs; treat puzzle regressions as blockers, puzzle improvements as weak evidence.
- **Guard transplants fail silently.** SF20 reverted an NMP improvement for mate-score breakage (#7379); Ethereal/Blunder both ship admitted fifty-move bugs. Every §7 transplant needs its guard list copied *and* a targeted regression position (mate-score, zugzwang, hm≈100, proven-Win root) in the suite before the SPRT, not after.
- **Concurrency in measurement:** fastchess conc=4 on 16 HT threads is the current calibration; changing machine/concurrency changes measured Elo (AVX-512 partner drag). Record hardware + concurrency + TC with every published number, as in §1.

---

## Appendix A. Reproduce the key measurements

```sh
# Lily net latency / batching (this machine, 2026-12-10)
cd /mnt/data/LiNN && ./target/release/infer nets/lily_v2.bin --bench
# → run 1: B=1 1.79ms · B=8 seq 1.82ms/board · B=8 par 1.51ms/board
# → verifier rerun: B=1 1.81ms · B=8 seq 1.92ms/board · B=8 par 1.61ms/board (load-dependent; direction identical)

# Reference node rates (same box)
/home/vedant/sf-src/src/stockfish bench 1 1 8 default depth   # 170,218 nodes exact; 1.36–1.52M nps across runs
/tmp/opencode/Ethereal-src/src/Ethereal bench                  # 4,555,163 nodes; ≈3.15M nps

# SF20-dev without touching the SF19 checkout (NOTE: clone is grafted/shallow —
# `log edb0d9d..feb944e2` prints 1 commit locally; the "161 commits" count and
# per-commit SPRT labels require the GitHub compare/commit API, see §3.2)
git -C /home/vedant/sf-src log --oneline edb0d9d..feb944e2 | head
git -C /home/vedant/sf-src show feb944e2:src/nnue/network.cpp | sed -n '130,150p'  # layer_stack()

# Blunder (binary-only locally; source clone from this audit)
printf 'uci\nquit\n' | /tmp/opencode/blunder-8.5.5/linux/blunder-8.5.5-avx2
ls /tmp/opencode/blunder-src-check   # engine/search.go, docs/testing.md, README.md rating table

# Lily UCI behavior probes (Bug 3): go depth / go infinite / stop currently unsupported
printf 'uci\nisready\nposition startpos\ngo nodes 200\nquit\n' | ./target/release/uci   # (run from repo root)
```

## Appendix B. File map for follow-up work

| Area | Lily files | Reference implementations |
|---|---|---|
| Terminal/encoding (Bug 1) | `src/fast_search.rs:46-54,353-355,473-476,614-620,694-695,1133` | Blunder `search.go:328-331` (mate trumps Rule50) |
| Net forward (Bug 2, §5.1) | `src/pawn_net.rs:445-762` (scalar attn `:607-647`) | — (Lily-original kernels) |
| UCI/TM (Bug 3) | `src/bin/uci.rs:59-120,150-257` | SF `timeman.cpp`, Ethereal `time.c:122-135`, Blunder `time_mangager.go` |
| Root/solver (Bug 4) | `src/fast_search.rs:1329-1364,1530-1597` | SF forgottenMate rollback `search.cpp:505-547` |
| Identity/repetition (Bug 6) | `src/board.rs:23-151`, `fast_search.rs:1158-1183,1368-1427` | Ethereal `move.c:168-178`, `board.c:293-320`; cozy `hash_without_ep()` |
| SEE (real) | replace `fast_search.rs:73-92` | SF `position.cpp:1389-1492`; Ethereal `search.c:690-782` |
| Qsearch grounding | legacy `src/search.rs:495-540` (off by default) | Ethereal `search.c:623-660`; SF `search.cpp:1652-1883`; Blunder `search.go:643-726` |
| Histories/corrections | new tables beside `fast_search.rs` DAG | SF `history.h:70-252`, `search.cpp:85-131,1957-2058`; SF20-dev commits §3.2 |
| TB | new module + UCI `SyzygyPath` | Ethereal `syzygy.c:53-114`; SF `search.cpp:922-973` |

---

*Measurement note: Elo anchors in §1 are prior LiNN match records (OpenLMlib findings `fnd-01604032fc59`, `fnd-b4783f623b11`, `fnd-f4ce256169be`, `fnd-91e976fa499a`, plus `fnd-a2701bfa2de6` for the paired @64→128 delta and `fnd-0da213b98a57` for the AB-era 2.56ms/eval figure) — n=38…400, wide bars as stated. This doc's analysis finding is `fnd-3302d18b6133`; the doc itself `fnd-5ebcedc95e92`. Engine-internal Elo labels quoted from Ethereal (11.80-era) and Blunder's testing docs are historical/internal estimates, directional only. Bench and code facts were measured/read 2026-12-10 on the Ryzen 7 7840HS dev box, and independently re-verified the same day (bench reruns within load noise; Bug 1 reproduced live in A/B/AB/solver-off-C; SF20 SPRT/arch claims checked against grafted-tree end-states + GitHub API/patches — items that could not be re-verified are marked UNVERIFIABLE inline rather than asserted).
