# Search Research for Lily v4 — Fixing Mode C Selection & Breaking the Depth Wall

**Date:** 2026-12-12  
**Context:** Code and measurement audit of [`search_c`](file:///mnt/data/LiNN/src/fast_search.rs#L3124-L3670), [`PawnNet`](file:///mnt/data/LiNN/src/pawn_net.rs#L690-L1104), [`uci.rs`](file:///mnt/data/LiNN/src/bin/uci.rs#L134-L186), [modec-profile-2026-12-11.md](file:///mnt/data/LiNN/docs/archive/2026-12-v3-investigations/modec-profile-2026-12-11.md), [search-depth-brainstorm.md](file:///mnt/data/LiNN/docs/search-depth-brainstorm.md), and [root-choice-blindness-investigation.md](file:///mnt/data/LiNN/docs/archive/2026-12-v3-investigations/root-choice-blindness-investigation.md) (§§14–19).  
**Companion doc:** [v4-plan-2026-12-12.md](file:///mnt/data/LiNN/docs/archive/v4-planning/v4-plan-2026-12-12.md) (data, loss, and `PAWN3` architecture).

---

## 0. Key Takeaways

1. **Search overhead in Mode C is NOT the bottleneck (<0.5% of runtime):** [modec-profile-2026-12-11.md](file:///mnt/data/LiNN/docs/archive/2026-12-v3-investigations/modec-profile-2026-12-11.md) proved **99.5%** of wall time sits inside `PawnNet::forward_batch_impl` (~1.80 ms/board on 1 CPU thread ≈ **550 evals/sec**). Micro-optimizing tree structs yields <1 Elo.
2. **Mode C underuses v3's heads and suffers from four specific tree pathologies:**
   - `Dueling-Q` (`q_init`) evaporates after **1 visit**, letting shallow leaf noise override it.
   - `v_wdl` `[W, D, L]` and `v_sf_bins` spread are collapsed to a scalar, and `mlh_head` is stripped at export.
   - Global softmax backup (`β=4, 6`) fixes hard tactics (`hard263` 25→34) **but loses `-8.5 pts/60` in calibrated SF matches** because noisy 1-visit leaves hijack softmax backups.
   - Low-prior tactical replies (`34...Qh1`, prior `0.0018`) die in a **1-visit trap**; `robust-Q` (`root_mode=1`) excludes solid #2 moves (`20.Nf6+`); tree reuse only decays the root node and wipes the entire tree above 200k nodes; clock allocation is position-blind.
3. **To challenge SF3000–3300 while keeping Lily uniquely `PAWN + Mode C`:**
   - **Gumbel-style Sequential Halving at Root + Persistent `Dueling-Q` + Uncertainty-Weighted MCGS + Confidence-Ramped Asymmetric Backup** directly fix Mode C's starvation, gate-exclusion, and backup-dilution flaws without turning Lily into an Alpha-Beta clone.
   - Reaching **3200–3300+** also requires breaking the **550 evals/sec** wall inside Lily's native neural architecture — via **GPU-batched Mode C on the local RTX 4060** (15k–30k+ evals/s at `B=16..32`), **LayerSkip adaptive depth inside `PAWN`**, and **CPU norm+quantize fusion + multi-thread shared-DAG Mode C (`Threads > 1`)**.

---

## 1. Code-Verified Pathologies in Current Mode C (`src/fast_search.rs`)

| Issue | Exact Code Mechanism | Measured Failure / Symptom |
|---|---|---|
| **`q_init` vanishes after 1 visit** | [`select_edge_c`](file:///mnt/data/LiNN/src/fast_search.rs#L1835-L1850) applies `edge_fpu = min(fpu, q_hat - 0.05)` only when `visits == 0 && child.is_none()`. Once visited, [`edge_q_c`](file:///mnt/data/LiNN/src/fast_search.rs#L1897-L1922) ignores `q_init`. | In Exhibit B, `Be6` beat `Re6` on both `dueling_q` (`0.554 > 0.504`) and `prior` (`0.392 > 0.214`), yet starved at `243v` vs. `3550v` after shallow child evals favored `Re6`. |
| **1-visit trap on low-prior refutations** | Soft policy tempering (`T=1.4..2.2`) failed (§19): boosting `34...Qh1` from `0.0018` to `0.0162` bought 1 visit, whose poisoned static leaf (`0.058` Black) stopped PUCT from revisiting it. | Only `16–32` forced visits bootstrapped `Qh1` (`recQ = 0.822`); uniform tactical floors (`opp_tact_floor_k` at all opp nodes) diluted backed means (`Kg2` Q rose). |
| **Global `β>0` softmax backup hurts normal play** | [`recompute_q_backed_c`](file:///mnt/data/LiNN/src/fast_search.rs#L1987-L1994) weights every visited edge by `N_e * exp(β * (v - v_max))` regardless of `N_e`. | `β=4` improved `hard263` (`25→33`) **but dropped SF5000 match score `0.450 → 0.308`** (`-8.5 pts/60`) and regressed `a1d1`/`e4d5` in `blindspots35`. Low-visit optimistic spikes get amplified. |
| **WDL / HL-spread / MLH discarded** | [`forward_batch_impl`](file:///mnt/data/LiNN/src/pawn_net.rs#L1016-L1031) reduces `[W, D, L]` to `W + 0.5*D`; `PawnForward` stores neither `wdl` nor `v_sf_bins` variance; `mlh_head` is stripped in [`export_v3.py`](file:///mnt/data/LiNN/training/export_v3.py#L56). | Engine cannot distinguish a dead-drawn rook endgame (`D=0.96`) from a chaotic double-edged attack (`W=0.5, D=0, L=0.5`), nor prefer clean mates/conversions when `Q > 0.80`. |
| **Gate exclusion & root-only reuse decay** | [`pick_best_c`](file:///mnt/data/LiNN/src/fast_search.rs#L2176-L2179) (`root_mode=1`) cuts off any move with `< 0.5 * max_visits` using *cumulative* counts. [`decay_root_visits`](file:///mnt/data/LiNN/src/fast_search.rs#L2243-L2250) decays `root` only; trees `> 200_000` nodes are dropped wholesale ([line 3152](file:///mnt/data/LiNN/src/fast_search.rs#L3152)). | `20.Nf6+` (v2): `Rxe1` (`1287v`, higher `Q=0.528`) excluded by 47 visits vs. `Nf6+` (`2669v`, `Q=0.513`). Reused subtrees have skewed `sqrt(N_parent)` at depth ≥1 and sudden tree wipes mid-game. |
| **Position-blind clock management** | [`clock_budget_ms`](file:///mnt/data/LiNN/src/bin/uci.rs#L134-L153) spends `remaining/22 + 0.75*inc` identically on forced recaptures and critical sacrifices. | Wastes budget on trivial plies while under-allocating on unstable/falling-eval middlegame positions. |
| **Throughput wall (1T CPU)** | `1.80 ms/eval`: `40.7%` INT8 linears, `34.4%` attention, `6.3%` RMSNorm, `5.2%` quantize, `~6.4%` GAB+SwiGLU. `forward_batch_par` barely scales because attention/norms/GAB are sequential. | ~550 evals/sec ⇒ PV depth `9–12` @400 evals vs. SF19 depth `19–22+` at ~1.4M nps. |

---

## 2. Research Track 1 — Making v4's Heads Fully Useful in Mode C

### 2.1 Persistent `q_init` Regularization (Fixing 1-Visit Evaporation)
Once v4 trains `Q(s, a)` cleanly on grouped ChessBench + Lichess puzzles + trajectory consistency (see [v4-plan-2026-12-12.md](file:///mnt/data/LiNN/docs/archive/v4-planning/v4-plan-2026-12-12.md) §4.2):
- **Bayesian / Pseudo-Visit `Q` Blending:** Instead of throwing `q_init` away after visit 1, test blending it with backed `Q` via a small prior weight $k_q$ (e.g., $k_q \in \{1.0, 2.0\}$):
  $$Q_{\text{eff}}(e) = \frac{N_e \cdot Q_{\text{backed}}(e) + k_q \cdot q_{\text{init}}(e)}{N_e + k_q}$$
  *(Applied only when $N_e > 0$ and `e.child` is not solver-proven; `edge_fpu` still handles $N_e = 0$.)*
  - **Why it helps:** Smooths the 1-visit trap (one bad or lucky shallow leaf doesn't instantly dominate) and preserves `q_init`'s tactical warning/boost over the first ~2–5 visits.
- **Asymmetric Optimism & Policy-Mass FPU Coupling:** Note that [`select_edge_c`](file:///mnt/data/LiNN/src/fast_search.rs#L1746-L1747) already scales base `fpu` by `visited_prior_sum.sqrt()` (`est - fpu_reduction * visited_prior_sum.sqrt()`), **but** `use_q_fpu` (`fpu.min(q_hat - 0.05)`) overrides that scaling with a flat `0.05` offset regardless of how little policy mass has been explored. Scale `q_fpu_offset` by `(0.5 + 0.5 * visited_prior_sum.sqrt())` so early exploration isn't choked when <15% of policy mass is visited while becoming strict once >80% is explored. And if v4 relaxes `Dueling-Q`'s `+0.05` cap on verified positives, allow `q_init(s, a) > est(s) + 0.03` to lift unvisited FPU slightly.

### 2.2 Using Full `[W, D, L]`, HL-Gauss Variance, and `MLH`
Expose `wdl: [f32; 3]`, `sf_std: f32` (std-dev of `v_sf_bins`), and `mlh: f32` in `PawnForward` / `EvalOut`:
1. **Sharpness-Aware Exploration (`c_puct` & `fpu`):** Use `sf_std` + `1 - D` (decisiveness) + `err_hat`:
   - In high-draw, low-spread positions (`D > 0.80, sf_std < 0.05`), lower `c_puct` slightly and trigger early clock stop.
   - In low-draw, high-spread tactical positions (`D < 0.25, sf_std > 0.12`), boost exploration (`c_puct` +15–25%).
2. **Draw Contempt:** Score leaf utility as `W + (0.5 - contempt) * D` when playing weaker opponents or trying to avoid premature draws, or dynamically negative contempt (`>0.5 * D`) when defending a clearly worse position (`Q_root < 0.35`).
3. **Bounded `MLH` Tie-Break:** In `pick_best_c` and leaf evaluation, add a bounded `±0.008 wp` adjustment from `MLH(child)` **strictly when `Q > 0.80` (prefer faster wins) or `Q < 0.20` (prefer longer defense)** — disabled in `[0.20, 0.80]` so it never encourages premature trades in equal middlegames.

---

## 3. Research Track 2 — Fixing Mode C Backup, Selection & Tree Management

### 3.1 Confidence-Gated Asymmetric Backup (Fixing Global `β>0` Regressions)
Global `β=4` failed because 1-visit outlier leaves hijacked `exp(β * (v - v_max))`. Test two principled replacements:
1. **Visit-Confidence Discounted Softmax Backup:**
   Compute the softmax weight using an LCB-adjusted child value and minimum-visit gate:
   $$v_{\text{conf}}(e) = v(e) - \frac{c_{\text{conf}}}{\sqrt{N_e}}, \qquad \text{wt}(e) = N_e \cdot \exp\Big(\beta(N_e) \cdot (v_{\text{conf}}(e) - v_{\text{max}})\Big)$$
   where $\beta(N_e) = \beta_0 \cdot \min(1, N_e / 16)$ (zero softmax leverage at `N_e = 1`, ramping smoothly to minimax weighting only once a refutation has `N_e >= 8..16` real visits).
2. **Opponent-Node-Only Asymmetric Minimax:**
   When `node.board.side_to_move() != root_stm` (opponent's turn to refute our candidate move), opponent blunders shouldn't dilute their best refutation (`H9` effect), whereas at our own nodes mean/LCB is safer. Test gating the confidence-adjusted $\beta$ **only at opponent nodes** (or principal opponent nodes `N >= 16`).

### 3.2 Breaking the 1-Visit Trap Without Global Dilution
In §19 of `root-choice-blindness-investigation.md`, uniform policy temperature failed because it boosted all 35+ junk moves alongside `Qh1`. Test two targeted alternatives:
1. **Selective Tactical Prior Floor at Expansion (`expand_node_c`):**
   Keep normal moves' priors untouched (`T = 1.0`). Only for moves flagged `tactical` (`gives_check` OR `queen_adj_king`, already computed in [`expand_node_c`](file:///mnt/data/LiNN/src/fast_search.rs#L1701)) or positive-SEE captures (`see_approx_cp > 0`), enforce a small minimum prior `p >= p_tact_floor` (e.g. `0.015–0.025`), renormalizing the rest. Unlike forcing `opp_tact_floor_k = 16` unconditionally on every node, a small prior floor **still respects PUCT's Q+U balance** while ensuring a `0.0018` tactical move isn't mathematically invisible.
2. **2-Ply Check/Mate Extension & Cheap Leaf Sanity Gate:**
   `expand_node_c` already runs a `0.8 µs` mate-in-1 oracle. Test two ultra-cheap extensions (<5 µs):
   - **Root & Principal-Node Mate-in-2 Oracle** (at nodes with `depth ≤ 6` or `visits >= 16`): checks-only mate-in-2 costs ~2–10 µs and terminates tactical loops cleanly.
   - **Targeted Tactical Leaf Verification (No Allocation Contamination):** Remember `Draft B` failed because cheap heuristic values *steered tree allocation* (consuming 399/400 evals on draft lines). Instead, when a **high-visit candidate (`N_root_edge >= 64`) suddenly spikes/drops** OR at `80%` budget on the top-2 moves (`ΔQ < 0.06`), run a **pure-tactical 1–2 ply capture/check check** (using `see_approx_cp` or `PAWN` verification of the sharpest capture/check reply!) — letting **the NN** evaluate the forced tactical reply rather than trusting a crude PST score.

### 3.3 Root Selection, Sibling Refutation Transfer, Syzygy, Compaction & Clock
1. **Entropy-Triggered Adaptive Top-$K$ Racing + Fresh-Visit LCB (`pick_best_c`):**
   - Replace cumulative `visits * 2 >= max_visits` (`root_mode=1`) with **fresh-visit delta LCB (`root_mode=5` with `σ₀` floor)**, OR an **Adaptive Top-$K$ Racing Bandit** (counting total *reused + fresh* visits, activating only on high-entropy roots, pruning a candidate only after `≥ 24–32` visits when its LCB trails the leader by `> margin`, and re-opening pruned moves if the surviving leader drops `> 0.06 wp`).
2. **Sibling Refutation Transfer ("Neural Killer Moves" in `CTree`):**
   - When Mode C uncovers a surprise refutation `b*` (`ΔQ > 0.15` with `N >= 8`) under one root/internal move `a_1` (e.g., `34...Qh1` discovered under `34.Kg2`), cache `b*` on the parent node. Whenever a sibling move `a_2` is expanded under that parent and `b*` is legal on the child board, give `b*` an automatic prior floor boost (`max(p(b*), 0.08)`). Zero NN cost, pure DAG tactical transfer.
3. **Direct `shakmaty-syzygy` ≤6-Piece Probing in `Mode C`:**
   - Probe exact WDL/DTZ at `≤ 6` pieces inside `expand_node_c` / `search_c` root (zero NN cost, exact endgame solver cutoffs, `+40–80` Elo in endgames).
4. **Subtree-Wide Decay & BFS Compaction (`c_tree`):**
   - Replace root-only [`decay_root_visits`](file:///mnt/data/LiNN/src/fast_search.rs#L2243) with **BFS subgraph decay** across all nodes reachable from the new `root` (preserving Q means) so depth-1+ `U` terms aren't distorted by stale parent visits.
   - When `tree.nodes.len() > 200_000`, **compact** the reachable subgraph (keep nodes with `visits >= 2` or within depth 8 of `root`, remap indices and `table`) instead of discarding the entire tree!
5. **Asymmetric Cycle/Perpetual Semantics:**
   - Currently [`search_c`](file:///mnt/data/LiNN/src/fast_search.rs#L3346-L3362) applies up to 8 tabu retries on path cycles regardless of score. When the mover is clearly worse (`est_wp01() < 0.42`), **disable tabu masking on checking cycles** so PUCT can discover perpetual-check saves; keep tabu masking when winning (`est_wp01() > 0.55`).
6. **Dynamic Stability-Aware Clock Allocation (`uci.rs`):**
   - Checkpoints inside `search_c` at **40%**, **75%**, and **100%** of nominal `clock_budget_ms`:
     - **Early exit (at ≥40% budget):** if top move holds `> 85%` of total/fresh visits, `ΔQ(top1, top2) > 0.08`, no best-move flip, and `err_hat < 0.15` → stop early and bank time.
     - **Extension (up to `1.8×–2.2×` nominal, capped at `remaining / 6`):** if best move changed in the last 30% of sims, `ΔQ(top1, top2) < 0.03`, or root `Q` fell by `> 0.04` vs. previous ply (`fallingEval`).

---

## 4. Research Track 3 — Breaking the 550 Evals/Sec Wall (Critical for 3200–3300+)

Even with a much stronger v4 net and clean Mode C fixes, **~550 evals/sec on 1 CPU thread** caps reachable tactical depth (`9–12` PV ply in `0.75s`). There are three concrete ways to break this ceiling, with very different engineering/fairness tradeoffs:

### Option A: TensorRT + CUDA Graph Async GPU-Batched Mode C on RTX 4060
- **Why naive GPU batching stalls:** Eager `libtorch` / Python at `B=16..32` on a 3–5M transformer is bottlenecked by kernel launch and PCIe round-trip overhead (~4k–8k evals/sec, far below training's `6.6k` pos/s at `B=1024`).
- **How to actually hit 20,000–35,000+ evals/sec on the 4060:**
  1. **TensorRT FP16/INT8 + CUDA Graphs:** Capture the entire `PAWN` forward as a **single CUDA Graph launch** per batch (`B=16` / `B=32`).
  2. **Async Double-Buffered Ping-Pong Batches:** Pinned host memory; CPU runs virtual-loss tree selection for batch `t+1` concurrently while GPU executes CUDA Graph batch `t`.
  3. **Early Batch Flush:** In narrow forcing tactical lines where virtual-loss collisions spike before reaching `B`, flush partial batches immediately rather than re-colliding on the same leaf.
- **Impact on depth:** At `EB ≈ 1.8`, jumping from `550` to `20,000` evals/sec increases PV depth from **~10 ply to ~19–21 ply** in 1 second — putting Lily directly inside Stockfish's tactical horizon while keeping 100% of `PAWN + Mode C`'s neural identity. (Keep 1T CPU Mode C as the apples-to-apples 1T baseline.)

### Option B: CPU Forward Speedup + Multi-Thread Shared-Tree PUCT (Pure Rust CPU)
From the exact breakdown in [modec-profile-2026-12-11.md](file:///mnt/data/LiNN/docs/archive/2026-12-v3-investigations/modec-profile-2026-12-11.md) §3 (`1.80 ms` B=1):
1. **Kernel & Workspace Optimizations (1-thread CPU, target ~1.25–1.40 ms/eval):**
   - **Fuse `RMSNorm + absmax + INT8 activation quantize`:** Eliminates the intermediate `f32` store/load pass (`6.3% + 5.2% = 11.5%` combined).
   - **Reduce Attention + GAB cost (`37.6%` of runtime!):** In `PAWN3`, benchmark sharing GAB across pairs of layers (4 GAB blocks instead of 8), reducing `gab_templates` (`16 → 8`), or testing attention head layout / `head_dim = 32` vs `64` SIMD unrolling, alongside `mlp_mult = 1.5` (`-25%` FFN MACs).
   - **Persistent Thread-Local Scratch Buffer:** Eliminate the 31 allocations (`1.18 MiB`) per forward.
2. **Multi-Thread CPU PUCT (`Threads` UCI option, `4–8` cores on 7840HS):**
   - Two options:
     - **Parallelized `forward_batch_par` + Virtual-Loss Batch (`B=4..8`):** First parallelize the currently-serial attention, RMSNorm, quantize, and GAB loops in `src/pawn_net.rs` across `(bi, hi)`.
     - **Lazy-SMP / Shared-Lock-Free PUCT Threads:** Multiple CPU search threads traversing `CTree` with atomic `virtual_loss` / `visits` and batched or per-thread `B=1` INT8 forwards (careful: verify L3 cache contention on 8 cores of Ryzen 7840HS — `3.2M` INT8 weights ≈ `3.2 MB` easily fits inside the 16 MB shared L3!).

### Option C: **Test-Time Looped Deep-Think Blocks inside `PAWN` (Scale UP, Not LayerSkip Down)**
- [root-choice-blindness-investigation.md](file:///mnt/data/LiNN/docs/archive/2026-12-v3-investigations/root-choice-blindness-investigation.md) §16 documented why **~1M-param mini-PAWN students / Mode D were abandoned**, and copying Stockfish-style Alpha-Beta + NNUE would abandon Lily's unique architecture.
- Also **avoid `LayerSkip` early-exit downward scaling**: confidence-gated exits fail on *confidently wrong* traps (`34...Qh1` had static `wp=0.942`), and variable exit depths break GPU batching.
- Instead, stay **100% inside `PAWN + Mode C`** by **looping upward** (**`6` base layers + `2` shared Deep-Think layers run `t ∈ {1, 2, 3}` times** with a learned step embedding):
  - Quiet/routine leaves always get the full **8-layer floor** (`t=1`), never weakened below baseline.
  - Root nodes, PV nodes, high-`err_hat`, and high-`deception(s, a)` moves loop `t=2..3` times (**10–12 effective layers**) at the same parameter footprint.
  - **Transposition-safe in `CTree`:** Store `loop_depth` on `NodeC` so a `t=1` cached node upgrades cleanly to `t=2/3` if it enters the PV.

---

## 5. Prioritized Search Experiment Matrix (For v4)

All experiments should start behind env/UCI flags and pass **every** gate (`puzzles.csv` 10k @400, `hard-misses263.csv`, `blindspots35`, and paired `match_fast --sf-nodes` / clock `fastchess` SPRT with `n ≥ 400`):

| Priority | Experiment | Target Pathology | Kill Criterion |
|---:|---|---|---|
| **1** | **Subtree-wide decay + BFS compaction + `shakmaty-syzygy`** | Stale depth-1+ UCB counts; 200k wipe cliff; endgame precision | Neutral/negative on warm-game SPRT or overhead `> 1%` |
| **2** | **Dynamic clock + Sibling Refutation Transfer ("Neural Killers")** | Position-blind clock; thrown-away refutation discoveries | Fails `10+0` / `2+0.05` multi-engine SPRT (`n ≥ 400`) |
| **3** | **Fresh-visit LCB / Adaptive Top-$K$ Racing (`mode 5` + `σ₀`)** | `robust-Q` gate exclusion (`20.Nf6+`), starvation (`30.b4`) | Regresses `full-10k` puzzles or loses multi-engine gauntlet |
| **4** | **Persistent `q_init` + `[W, D, L]` sharpness + `MLH` + `deception(s,a)`** *(v4 net)* | `q_init` 1-visit evaporation; draw/horizon-trap blindness | Fails Stage-A/B v4 SPRTs vs. `q_init`-FPU baseline |
| **5** | **Confidence-ramped asymmetric backup (`β(N_e)`) + Safe Correction Table** | Mean-backup dilution without `β=4` spikes or sibling bleed | Repeats `β=4` regressions or leaks across king placements |
| **6** | **Selective tactical prior floor + Mate-in-2 oracle + `RefuteHead`** | `34...Qh1` 1-visit trap / low-prior tactical starvation | Hurts `full-10k` or loses calibrated multi-engine match |
| **7** | **Looped Deep-Think (`6+2t`), CPU norm+quant fuse, TensorRT+CUDA Graph GPU Mode C** | `550 evals/sec` depth ceiling (~9–12 ply vs. SF 19–22+ ply) | Loop/GPU batching latency penalty exceeds net Elo gain |
