# Lily v4 — Deep Research & Out-of-the-Box Blueprint for 3300+ Elo

**Date:** 2026-12-12  
**Companion docs:** [v4-plan-2026-12-12.md](file:///mnt/data/LiNN/docs/archive/v4-planning/v4-plan-2026-12-12.md) (shard/pipeline audit & data mix) · [v4-search-research-2026-12-12.md](file:///mnt/data/LiNN/docs/archive/v4-planning/v4-search-research-2026-12-12.md) (Mode C diagnostics).  
**Goal:** Synthesize SOTA chess AI papers, open-source engines, mathematical formulations, and out-of-the-box architectures into a concrete, realistic engineering blueprint to take Lily from ~2750–2850 Blitz to **3300+ Elo**.

---

## 0. Design Principle: Keep Lily Uniquely Lily

Lily (`LiNN`) already has a distinctive architecture that is **not** a Stockfish or Lc0 clone:
- **Backbone:** `PAWN` — 64 square tokens + `n_think=4` register tokens, **GAB** (Geometric Attention Bias via pooled square features → 16 templates), **ValueResidual**, and **MARSMuon** training with AVX-512 VNNI INT8 inference in pure Rust.
- **Heads:** Bilinear `pq·pk` policy (+ underpromotions), **Dueling non-positive `Q(s,a)`** anchored to **64-bin HL-Gauss `V_sf`**, separate **3-way `WDL`**, **`err_hat`**, and **`MLH`**.
- **Search:** **Mode C** — a persistent **transposition DAG (`CTree`)** with **recursive `q_backed` propagation**, **mate-distance `SolverC` proofs**, **mate-1/3 oracles**, and **`Dueling-Q` FPU**.

The goal of v4 is **not** to discard Lily's identity or turn her into an Alpha-Beta NNUE clone. We study other papers/engines strictly for **first-principles math and failure-mode insights**, then solve them natively inside `PAWN` + `Mode C`.

---

## 1. Lessons from External Research (Translated to Lily's Native Architecture)

External benchmarks clarify the physics of 3300+ Elo — especially *why* intuition alone plateaus and how neural MCTS engines bridge the tactical gap without becoming Alpha-Beta clones:

| System / Paper | Key Finding | How It Translates Natively to Lily (Without Cloning) |
|---|---|---|
| **DeepMind *Searchless Chess*** (Ruoss et al., 2024) | A **270M-param** transformer predicting $Q(s,a)$ on ChessBench reached **2895 Lichess Blitz Elo** with 0 search. | Even at 85× Lily's parameter count (`3.16M`), searchless transformers plateau around ~2900 Blitz. Lily's `PAWN + Mode C` design is the right bet — v4 must make Mode C deeper and eliminate leaf/prior blindspots. |
| **Lc0 BT4 / *Chessformer*** (ICLR) | Bilinear `source × target` policy + dynamic attention bias (**Smolgen** ≈ Lily's **GAB**) + **WDL / MLH** + **Optimistic Policy Head** + training against **$Q$** (`q_ratio`). | Lily already has GAB, bilinear policy, WDL, and MLH! The missing piece Lily can adopt natively is an **Optimistic Policy Head** (or sharp-surprise upweighting) for sacrifices + **training value/Q on trajectory targets**. |
| ***Gumbel MuZero / AlphaZero*** (Danihelka et al., ICLR 2022) | Replaces root `PUCT` with **Sequential Halving**, optimizing **simple regret** instead of cumulative regret at low simulation budgets (`200–800` evals). | Directly fixes Mode C's `20.Nf6+` gate exclusion and `30.b4` root starvation *inside* Mode C without abandoning MCTS/DAGs. |
| **KataGo** (Daniel Wu) | Spatial auxiliary targets, **forced playouts + target pruning**, and **uncertainty-weighted playouts**. | Lily already has `err_hat` and `aux_sq`! Weighting Mode C backups inversely by uncertainty (`err_hat` / HL-spread) and adding square-level tactical/survival aux targets fits Lily's architecture directly. |
| **Monte-Carlo Graph Search (MCGS)** (*CrazyAra*, Czech et al.) & **Ceres** | Formal DAG transposition search + **uncertainty boosting** + **dual-scale evaluation cascades**. | Validates Lily's `CTree` DAG + `q_backed` recursive backup; motivates formalizing subtree-wide decay, BFS compaction, and **test-time looped thinking blocks** inside `PAWN`. |
| **PN-MCTS** | Proof-Number search bias inside MCTS for forced tactical/mating lines. | Complements Lily's existing `SolverC` mate-distance engine to accelerate narrow mating-net discovery (`34...Qh1`). |
| **Threat-Aware Chess Nets** (*PlentyChess* / SF19 `FullThreats`) | Injecting direct piece-attack/defense state at **Layer 0** dramatically cuts tactical blunders vs. forcing layers to recompute ray attacks. | Giving `PAWN`'s `encode_board` **pin-aware** bitboard attack/defense/king-ring features lets Lily's GAB + transformer layers focus on deep plans rather than basic 1-ply captures. |

---

## 2. What a 3300-Elo Chess Model Actually Needs to Know

To stop throwing games to tactics, king marches, and positional squeezes, a v4 model must explicitly learn **six chess concepts** — through **inputs**, **data/negatives**, **losses**, and **auxiliary maps**:

### 2.1 Pin-Aware Layer-0 Threats & GHI-Safe State (`src/pawn_net.rs`)
Currently `PawnV3Transformer` feeds only `(piece, square, castle, ep)`. Layers 1–3 burn capacity just figuring out rook/bishop rays, pins, and whether a piece is defended.
- **Pin-Aware Bitboard Threat Features (`encode_board` in <5 µs):**
  - **STM & Opponent LVA (Least Valuable Attacker)** on each square (`None, P, N, B, R, Q, K`), **masking pinned pieces strictly to their pin ray** so a pinned piece is never counted as a valid off-ray defender.
  - **Pin-masked Attacker vs. Defender balance:** `(att_opp > att_stm)` / hanging-piece flag / defended-by-pawn flag.
  - **King-Zone Geometry:** Chebyshev ≤2 ring around *both* kings (`own_kring`, `opp_kring`), open/semi-open file flags near each king.
  - **Passed / Backward / Isolated Pawn** & **Outpost** structural flags.
- **GHI-Safe `hm_bucket` & `rep_state`:** Because [`CTree`](file:///mnt/data/LiNN/src/fast_search.rs#L1257-L1271) caches nodes by `hash_without_ep` + `same_position` (ignoring clocks/history), never feed `hm_bucket` or `rep_state` into the cached trunk without either (a) applying draw shrinkage post-trunk per arrival or (b) splitting `CTree` keys on `(hash_without_ep, rep_state > 0, hm >= 60)`.

### 2.2 Dynamic Piece Value (Beyond `[1, 3, 3, 5, 9]`)
Static material misleads engines on sacrifices, trapped pieces, bishop pairs, and opposite-colored bishops:
- **Training-only Aux Heads (KataGo-style, 0 µs at inference):**
  1. **Square-Control / Ownership Map (`64 × 3`):** Who controls each square (`own`, `contested`, `opp`) 3–4 plies down SF's PV?
  2. **Piece-Survival / Dynamic Worth (`64 × 1`):** From SF's PV continuation, is the piece on square `sq` captured unfavorably, traded, or actively dominating (e.g., dominant knight on `d5` vs. bad bishop trapped behind pawns)?
  3. **King-Danger Asymmetry:** Predict SF's king-safety eval differential / mate-threat likelihood.

### 2.3 Contrastive "Good vs. Bad Move" Knowledge (Smooth Margin + Trajectory Consistency)
Why v3 blunders confidently (`30.b4` prior `0.30`, `20.Nf6+` prior `0.69`):
- **Smooth-L1 Negative Policy Margin Loss (`L_neg_pol`):** On verified negative moves (`>= 20k`-node SF, grouped ChessBench, or `Rating >= 1800` / high-prior puzzle blunders — **never** `1.5k`-node SF which misses sacrifices):
  $$\delta_i = \text{ReLU}\big(\ell_\pi(a_i^-) - \ell_\pi(a^*) + m(\Delta_i)\big), \qquad \mathcal{L}_{\text{neg\_pol}} = \mathbb{E}\big[\text{smooth\_l1}(\delta_i;\, \beta=0.5)\big], \qquad m(\Delta) = \text{clamp}(4.0 \cdot \Delta,\; 1.0,\; 2.8)$$
  Capping $m \le 2.8$ with Smooth-L1 avoids exploding gradients against real sacrifices.
- **2-Step Bellman / Transition Consistency (`(s, a) -> s'`):** Train on **linked parent-child pairs** from self-play (using **imbalanced high-entropy UHO/8moves opening books**, `+0.7` to `+1.5` pawns) & puzzles:
  $$\hat{Q}(s, a) \approx 1 - \hat{V}(s'), \qquad \text{and supervise } \hat{V}(s'^-) \text{ directly with deep SF (40k–100k nodes)}$$
  This kills the `34...Qh1` pathology where $s'^-$ (`wp = 0.942`) contradicts $\hat{Q}(s, a^-)$.

### 2.4 Optimistic Policy Head (For Sacrifices & Sharp Attacking Play)
Following **Lc0 BT4**: train a second lightweight policy projection (`pq_opt`, `pk_opt`, 0 extra trunk cost) weighted by **positive surprise**:
$$w_{\text{opt}}(s) = \sigma\Big(\frac{\text{wp}_{\text{deep}}(s) - \hat{V}_{\text{shallow}}(s) - \delta}{\tau}\Big)$$
Positions where deep SF found a crushing sacrifice or tactical shot that looks initially dubious get upweighted in the optimistic head, giving v4 sharp sacrificial instincts (`Nf6+` when it *works*, suppressed by $\mathcal{L}_{\text{neg\_pol}}$ when it *doesn't*!).

### 2.5 Exact Endgame & Game-State Grounding
- Train on **Syzygy ≤6-piece DTZ/WDL** (and drop **`shakmaty-syzygy`** directly into `Mode C` search for exact ≤6-piece cutoffs at zero NN cost!) + **capped (8–10%) Lichess puzzles** (`Rating >= 1800` or `lily_v3_prior >= 0.05` on `Moves[0]` so we avoid tactical hallucination bias) + **deep SF (50k–100k nodes)** on quiet endgame transitions.

### 2.6 Lily-Unique Feature: Role-Specialized `<think>` Registers (Solving the `val.bin` Outlier Audit)
Today `PawnV3Transformer` uses `n_think = 4` register tokens, then averages them (`xn[:, 64:].mean(1)` in [model_v3.py](file:///mnt/data/LiNN/training/model.py#L254)) into one vector `xn_th` before feeding `v1 -> vh`.
- **Measured audit on `val.bin` (`n=11,314` near-equal `|v_cp| < 150` rows):** `v_sf_mean` SD is `267.7 cp`, `v_wdl` is `273.1 cp`, and `val_scalar` is `273.2 cp`, all sharing **~2.4% extreme `>800 cp` outlier hallucinations** (`10.1%` `>400 cp`) — confirming `v_sf_bins` mean readout is not the bug (median/mode give `452.9 / 778.1 cp` due to sharp bimodal distributions); the bottleneck is all heads sharing one `64-dim vh` bottleneck on the trunk.
- **Upgrade:** Keep `n_think = 4` and **specialize each register** by concatenating (`4 * dim -> dedicated per-head projections`) and routing losses cleanly:
  - `think_0`: static evaluation & `V_sf` (HL-Gauss)
  - `think_1`: game-outcome / fortress `WDL` & drawishness
  - `think_2`: king-danger & tactical volatility (`err_hat`, `aux_flag`)
  - `think_3`: conversion horizon (`MLH`) & dynamic compensation

---

## 3. Lily-Unique Innovations & Math Inside `PAWN + Mode C`

### Innovation 1: Latent 2-Ply Refutation Cross-Attention (`RefuteHead`)
Every engine either predicts a blind 1-step `Q(s, a)` from `(src, dst)` or pays a full network forward pass to evaluate child `s'`. Since `PAWN` already computes final 64-square embeddings `H ∈ ℝ^(B, 64, D)` and `reply_idx` is already in `REC_DT_V2`:
- Select only the **top-$K$ policy candidates** ($K = 4..6$, `~3%` extra FLOPs):
  - Candidate query: $q_k = W_q \big[H[\text{src}_k] \,\|\, H[\text{dst}_k] \,\|\, \text{move\_flags}_k\big] \in \mathbb{R}^{d_r}$ ($d_r = 64$ or $96$).
  - 1-layer multi-head cross-attention over all 64 square tokens $H$:
    $$Z_k = \text{CrossAttn}\big(Q=q_k,\, K=W_k H,\, V=W_v H\big)$$
  - Read out **both** the opponent's sharpest counter-move $b^*(s, a_k)$ (bilinear over $Z_k$ vs. $H$, supervised by `reply_idx` on PV1 and SF-labeled children on candidate moves) **and** a **post-refutation action value** $\hat{Q}_{\text{refute}}(s, a_k)$!
- **Why it is uniquely Lily:** Gives Lily an explicit neural 2-ply counter-move check inside the *same* forward pass ("if I play `Re6`, which enemy piece wakes up?") before spending a single child tree eval.

### Innovation 2: Test-Time Looped Deep-Think Blocks (Scale UP, Not LayerSkip Down)
Instead of `LayerSkip` early-exit (which fails on confidently-wrong traps like `34...Qh1` at `wp = 0.942` and breaks uniform GPU batching), flip the paradigm to **test-time latent recursion**:
- Split `PAWN` into **`6` base transformer layers + a `2`-layer shared "Deep Think" block** (with learned loop-step embedding $e_{\text{loop}}[t]$, $t \in \{1, 2, 3\}$).
- Quiet/routine leaves always run `t = 1` (**`6 + 2 = 8` effective layers** — never weaker than baseline!).
- Root nodes, PV lines, high-`err_hat`, and high-`deception(s, a)` nodes loop the 2-layer block `t = 2` or `3` times (**10 or 12 effective layers**) at the exact same parameter footprint.
- **Transposition-safe in `CTree`:** Store `loop_depth: u8` on `NodeC` so a `t = 1` cached eval upgrades cleanly to `t = 2..3` if the node enters the PV.

### Innovation 3: Sibling Refutation Transfer ("Neural Killer Moves" in `CTree`)
Alpha-Beta gets huge tactical leverage from transferring refutation moves across siblings (killers/countermoves). Standard MCTS only backs up scalars (`Q`, `N`), throwing away the *move* discovered under a sibling:
- Whenever Mode C discovers a surprise refutation `b*` under one move (`ΔQ > 0.15` with `N >= 8`), cache `b*` in a tiny per-node refutation slot on the parent.
- Whenever a sibling move `a_2` is expanded under that parent and `b*` is still legal on `play(board, a_2)`, automatically give `b*` a **prior floor boost** (`max(p(b*), 0.08)`). Zero extra NN cost, zero heuristic contamination.

### Innovation 4: Move-Specific `deception(s, a)` Head (Horizon-Trap Detector)
`err_hat` only scores board-level volatility, not *which* candidate move hides a trap. Train a tiny per-move head alongside `Dueling-Q` on DAgger/self-play trajectory pairs:
$$\text{deception}(s, a) = \max\Big(0,\; \hat{V}_{\text{shallow}}(s') - V_{\text{deep}}(s')\Big)$$
High `deception(s, a)` tells Mode C not to trust 1–2 visit optimism on that edge, triggering extra verification or extra Deep-Think loop iterations on `s'` specifically for deceptive moves.

### Innovation 5: Adaptive Root Racing + Confidence-Ramped Backup + Safe Correction Table
- **Entropy-Triggered Adaptive Top-$K$ Racing + Gumbel `completedQ`:** Instead of rigid `25%/30%/45%` Sequential Halving (which clashes with tree reuse, dynamic clock, and `16–32`-visit trap recovery at `B=400`), count total (`reused + fresh`) visits, trigger racing only on high-entropy roots, prune a candidate only after `≥ 24–32` visits when its LCB trails the leader by `> margin`, and **re-open pruned moves** if finalists drop `> 0.06 wp`.
- **Uncertainty-Weighted & Confidence-Ramped Asymmetric Backup:** Weight child edges by KataGo-style confidence $c_e = \frac{1}{1 + \gamma(\hat{e}^2 + \sigma_{\text{HL}}^2)}$, and ramp $\beta_{\text{eff}}(e) = \beta_0 \min(1, \frac{N_e - 1}{15})$ **only at opponent nodes with `N_e >= 4`** (`0` at `N_e = 1`).
- **Safe Online Correction History inside `CTree`:** Key by `(pawn_hash, material_sig, own_king_bucket, opp_king_bucket)` so king-safety changes never leak across sibling lines, and update **only from quiet, low-`err_hat` (`< 0.12`), low-`deception` nodes with `N >= 32`**.

---

## 4. Lily's Native Path to **3300+ Elo** (Without Copying Other Engines)

Staying true to Lily's unique **`PAWN` + `Mode C` Neural DAG** architecture, breaking the **550 evals/sec** wall on 1T CPU happens inside Lily's own stack:

### Track 1 (Primary High-Elo Target): **TensorRT + CUDA Graph Async GPU-Batched Mode C (RTX 4060)**
- Eager `libtorch`/Python at `B=16..32` stalls around ~4k–8k evals/sec on kernel launch & PCIe overhead.
- **How to hit 20,000–35,000+ evals/sec on the RTX 4060:**
  1. **TensorRT FP16/INT8 + CUDA Graphs:** Capture the full `PAWN` trunk as a **single CUDA Graph launch** per batch (`B = 16..32`).
  2. **Async Double-Buffered Ping-Pong Batches:** Pinned host memory; CPU executes virtual-loss `CTree` selection for batch `t+1` while GPU runs CUDA Graph batch `t`.
  3. **Early Batch Flush:** Flush partial batches immediately when virtual-loss collisions spike in narrow forcing lines.
- **Result:** Keeps 100% of Lily's unique `PAWN + Mode C` architecture while pushing PV depth to **19–21+ ply** (~25×–50× throughput), entering **3200–3400+ Elo** territory.

### Track 2 (Pure CPU Acceleration — Still 100% `PAWN + Mode C`):
- **CPU Kernel Fusion:** Fuse `RMSNorm + absmax + INT8 quantize` (`-11.5%` bottleneck), share GAB across layer pairs, eliminate per-forward scratch allocs.
- **Multi-Thread Shared-DAG Mode C (`Threads > 1`):** Parallelize attention/norms/GAB in `forward_batch_par` and run shared-DAG virtual-loss PUCT across 4–8 cores of the Ryzen 7840HS (`3×–5×` CPU throughput), combined with **Test-Time Looped Deep-Think (`t=1..3`)**.

---

## 5. Tightened Execution Order (Strict Stage Gates)

1. **Stage A — Fix Broken Data + Loss Baseline (`192/8L` `PAWN2`, zero arch changes):**
   - Fix `prep_v2_bag.rs` FEN grouping + filtered HF MultiPV ≥ 3 + capped (8–10%) / filtered (`Rating >= 1800` or `prior >= 0.05`) Lichess puzzles + UHO/8moves DAgger trajectories + fixed `wdl_game` + Smooth-L1 `L_neg_pol` (`m <= 2.8`, no 1.5k SF) + un-detached value calibration.
   - **Exit Gate:** Near-equal SF SD `< 220 cp`, `>800 cp` outlier rate `< 1%`, strong `match_fast` multi-engine SPRT over `lily_v3`.
2. **Stage B0 — Zero-Risk Mode C Search Wins (test each behind a flag on `lily_v3` / Stage A):**
   - Subtree-wide decay + BFS compaction, `shakmaty-syzygy` probing, dynamic stability-aware clock, visited-policy-scaled `q_fpu`, and **Sibling Refutation Transfer**.
3. **Stage B1/B2 — `PAWN3/4` Architecture (ablate one group at a time on 10M rows):**
   - **B1:** Pin-aware Layer-0 threats + `mlp_mult=1.5` + **role-specialized `<think>` registers** + concept aux heads.
   - **B2:** Ablate **`RefuteHead`**, **`deception(s,a)`**, **Optimistic Policy Head**, and **Looped Deep-Think Blocks (`6+2t`)** individually for exact Elo-per-ms.
4. **Stage C — Full Scale-Up + Throughput Wall:**
   - Train full `100M–150M+` v4 run with WSD + INT8 QAT cooldown, then deploy **TensorRT + CUDA Graph async ping-pong GPU Mode C** (RTX 4060) alongside CPU norm+quantize fusion and multi-thread shared-DAG Mode C.
