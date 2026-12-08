# Lessons from `d3xvn/pawn` & Adapting `Zeno / LODTransformer` for Chess and Tactical Checks

> **Scope:** Forensic comparison between [`d3xvn/pawn`](https://github.com/d3xvn/pawn) ([Hugging Face](https://huggingface.co/d3xvn/pawn)) and `/mnt/data/LiNN`, followed by a concrete architecture and training blueprint for adapting `/mnt/data/LOD code model` (`Zeno` / `LODTransformer`) into a unique, check-aware chess model.

---

## 1. What `d3xvn/pawn` Actually Built (and Why It Works)

`pawn` is a **0.94M-parameter** searchless chess transformer trained from scratch in ~10 hours on an Apple M4 Pro (MLX) using public Stockfish evaluations. With **zero search** (one forward pass per move, legal moves masked at inference), it achieves:

* **74.6% (7,464 / 10,000)** exact-sequence solve rate on DeepMind's 10,000-puzzle benchmark (`puzzles.csv`, with all puzzle positions excluded from training).
* **53.96%** exact best-move match (`val_acc = 0.5396`) over all 4,096 move logits on held-out Lichess evaluation positions (`results/train_180m.jsonl`).
* **~2109 Elo** vs Stockfish 19 (`UCI_LimitStrength`, 50 ms/move, 600 games) — with `results/matches.md` explicitly noting that Elo is inflated by threefold-repetition draws when limited-strength Stockfish fails to convert winning positions.

### Exact `pawn` Stack (`pawn/model.py`, `pawn/board.py`, `prep.py`, `train.py`)

| Component | Exact Configuration | Why It Matters |
|---|---|---|
| **Input representation** | `boards`: `uint8[64]` (13 piece tokens, side-to-move canonical via `sq ^ 56`) + `aux`: `uint8[2]` (castling `0..15`, en-passant file `0..8`) | **66 bytes/position**; zero history planes; 180M positions fit in ~15 GB of `.npz` shards. |
| **Backbone** | 8 pre-norm Transformer blocks, `dim=96`, `heads=4`, `head_dim=24`, QK-RMSNorm, SwiGLU (`mlp_mult=2.0`, `hid=192`), zero-init residual projections | Every layer has global 64-square visibility; narrow/deep (`8×96`) beats wide/shallow (`5×128`) at ~0.94M params. |
| **Geometric Attention Bias (GAB)** | Per-layer board compression (`gab_pool=4` → `256 → 32 → 4×16` with GELU+LayerNorm) mixing a **shared bank of 16 learned `64×64` bias templates** | Attention follows position-dependent chess geometry (diagonals, files, pins, knight jumps). **+10.7 pp** on 2M-position puzzle ablation (`39.9% → 50.6%`). |
| **Policy head** | Bilinear `pq(x) @ pk(x).T * 32**-0.5` (`policy_dim=32`) | Full **4,096** `(from, to)` interaction logits for only ~6K params (under-promotions share queen-promo slot). |
| **Value head** | `x -> Linear(96, 8) -> flatten(512) -> Linear(512, 64) -> Linear(64, 1)` | Auxiliary `BCEWithLogits` loss (`weight=0.5`); used only by `--avoid-repetition` when `sigmoid(v) > 0.6`. |
| **Targets** | Top-5 Stockfish MultiPV lines → Lichess win probability `1 / (1 + exp(-0.00368208 * cp))` (mate = `1.0`/`0.0`) → `softmax((wp - wp_best) / 0.02)` | Smooth in won/lost positions, razor-sharp around equal positions (`wp ~ 0.5`), exact on mates. |
| **Loss** | Full **4,096-way** `logsumexp` cross-entropy + `0.5 * BCE(value, wp_best)` | Every suboptimal and illegal `(from, to)` pair sits in the softmax denominator on every training sample. |
| **Optimizer & Precision** | **Muon** (`lr=0.02`) on 2D matrices in `blocks` + **AdamW** (`lr=3e-3`) on embeddings/norms/heads; `blocks`+`templates` in `bf16`, embeddings+heads in **`fp32`** | Policy logits exceed `100` (where `bf16` loses integer/fractional resolution and silently breaks training — documented in `results/train_60m_bf16_failed.jsonl`). |
| **Data schedule** | **180M unique positions**, **1 pass (1 epoch)**, batch `1024`, 500-step warmup + linear decay over last 25% | Zero overfitting; validation loss and puzzle accuracy still rising from 60M (`71.9%`) → 180M (`74.6%`). |

---

## 2. Post-Mortem: What `LiNN` Was Doing Wrong

Across [`HANDOVER.md`](file:///mnt/data/LiNN/HANDOVER.md), [`training/`](file:///mnt/data/LiNN/training/model_nano.py), [`experiments/sf-chain-distill/`](file:///mnt/data/LiNN/experiments/sf-chain-distill/README.md), [`experiments/s1s2/`](file:///mnt/data/LiNN/experiments/s1s2/RESULTS.md), and [`experiments/rl_bestmove_reward/`](file:///mnt/data/LiNN/experiments/rl_bestmove_reward/RESULTS.md), `LiNN` diagnosed several of these issues locally—especially in [`cond_nano.py`](file:///mnt/data/LiNN/experiments/sf-chain-distill/cond_nano.py) and [`RESEARCH.md`](file:///mnt/data/LiNN/experiments/sf-chain-distill/RESEARCH.md)—yet the shipped models kept hitting five compounding bottlenecks:

### 2.1 Additive `F[from] + T[to]` Policy Head (Rank-1 Bottleneck)
In [`model_nano.py`](file:///mnt/data/LiNN/training/model_nano.py#L9-L12) and [`model_micro.py`](file:///mnt/data/LiNN/training/model_micro.py#L49-L52), move logits are computed as `F[from] + T[to] + P[promo]`. As noted in [`cond_nano.py`](file:///mnt/data/LiNN/experiments/sf-chain-distill/cond_nano.py#L4-L6), an additive head has **no pairwise `(from, to)` interaction**: every move leaving square `f` shares `F[f]` and every move landing on `t` shares `T[t]`. It physically cannot express *"Qxb4 blunders, Qe2 wins"* or distinguish two different pieces targeting the same square. Even after building `CondDepthNano`, the shipped [`ship-s1.bin`](file:///mnt/data/LiNN/experiments/s1s2/S1_DESIGN.md#L72-L81) reverted to plain additive `Nano`.

* **Fix:** `pawn`'s bilinear `pq(x) @ pk(x).T` (`dim=32`) gives rank-32 `(from, to)` expressiveness for ~6K parameters.

### 2.2 Local 3×3 CNN Instead of Global Attention + GAB
A 6-layer `3×3` SE-ResNet ([`Nano`](file:///mnt/data/LiNN/training/model_nano.py#L55-L85)) or 8-layer CNN ([`Micro`](file:///mnt/data/LiNN/training/model_micro.py#L23-L55)) must propagate pins, skewers, x-rays, and back-rank mates hop-by-hop across local receptive fields. [`RESEARCH.md`](file:///mnt/data/LiNN/experiments/sf-chain-distill/RESEARCH.md#L104-L132) explicitly identified a 64-square ViT + GAB as the right next bet, but it was never implemented. `pawn`'s ablation shows GAB alone adds **+10.7 pp** puzzle accuracy (`39.9% → 50.6%`) at ~1M parameters.

### 2.3 100× Input Bloat Choked Data Scale (2.2M × 6 Epochs vs. 180M × 1 Epoch)
[`dataset.py`](file:///mnt/data/LiNN/training/dataset.py#L13-L27) encoded every row as `[104, 8, 8]` `uint8` (**6,656 bytes/row**)—where planes `12–95` (7 history frames) were all zeros in supervised data, and planes `12–17` were zeroed in `ship-s1` ([`S1_DESIGN.md`](file:///mnt/data/LiNN/experiments/s1s2/S1_DESIGN.md#L77-L87)). That caused repeated OOMs and 17 GB checkpoint bottlenecks, capping `ship-s1` at **2.24M rows repeated for 6 epochs** (`ex5.ep3`), where extra epochs repeatedly overfit quiet chains at the expense of tactics ([`RESULTS.md`](file:///mnt/data/LiNN/experiments/s1s2/RESULTS.md#L150-L153), [`S1_DESIGN.md`](file:///mnt/data/LiNN/experiments/s1s2/S1_DESIGN.md#L68)).

* **Fix:** Stream `uint8[64]` + `aux[2]` (66 bytes/row) directly from `lichess_db_eval.jsonl.zst` and do **1 pass** over tens of millions of unique positions.

### 2.4 Candidate-Subset Loss (`neg_n=2`) + `cp/200` Targets
* **Missing negatives:** In [`s1_probe.py`](file:///mnt/data/LiNN/experiments/s1s2/s1_probe.py#L154-L222), `candidate_ce_loss` only normalized over **5–7 moves** (top-3/5 positives + 2 distractors). Most legal moves received zero direct push-down gradient per position, keeping `neg%` at `8.5%–13.1%` and capping `ship-s1` WAC@0 at `64/300` (`21.3%`). `pawn`'s full 4,096-way `logsumexp` pushes down every bad move simultaneously.
* **Wrong scale:** `softmax(cp / 200)` treats a 100 cp gap at `0.00` identically to a 100 cp gap at `+10.00`, forcing manual hacks (`tol_cp=15`, `RankNet`). Win-probability space (`tau = 0.02`) solves this automatically.

### 2.5 Premature Complexity (MCTS, 8% Teacher Self-Play, GRPO, S2 Heuristics) Before S1 Convergence
League self-play (`HANDOVER.md`), GRPO ([`rl_bestmove_reward/RESULTS.md`](file:///mnt/data/LiNN/experiments/rl_bestmove_reward/RESULTS.md#L20-L37)), S2 forced-evidence vetoes ([`S2_DESIGN.md`](file:///mnt/data/LiNN/experiments/s1s2/S2_DESIGN.md#L41-L63)), and L0/L1/L2 memory retrieval ([`MEMORY_DESIGN.md`](file:///mnt/data/LiNN/experiments/s1s2/MEMORY_DESIGN.md#L25-L44)) were stacked onto a 0.5M CNN with blind values (`cpmAE ~150–270`) and collapsed priors (e.g. `Qxh8+`, `Bd2`, `Qc1+` in [`HANDOVER.md`](file:///mnt/data/LiNN/HANDOVER.md#L156-L157)). As [`experiments/s1s2/README.md`](file:///mnt/data/LiNN/experiments/s1s2/README.md#L6) summarized, `8% teacher quota -> blind-leading-blind loop` cannot compensate for a weak single-pass S1 model.

---

## 3. Why `Zeno / LODTransformer` (`/mnt/data/LOD code model`) Fits Chess — With What to Keep vs. Cut

Looped recurrence (`Core × K`) actually makes **more** sense in searchless chess than in `47M Zeno`: in `Zeno`, prefix-only `K=4` loops failed during autoregressive decode because decoding dropped back to `K=1` mid-function, whereas searchless chess is a single fixed 64-square bidirectional pass where looping `Core` acts as iterative ray propagation and multi-ply calculation.

However, **do not port 1D code-LM overhead blindly** onto a 64-square chess encoder. Keep only what earns its throughput:

| `LODTransformer` Feature | Code Location | Keep or Cut for Chess? | Reason |
|---|---|---|---|
| **Bidirectional attention mode** | `paradigm="masked_diffusion"` ([`model.py`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L569-L576)) | **KEEP** | Full all-to-all visibility across 64 squares (no causal mask). |
| **Asymmetric `Prelude -> Core × K -> Coda`** | [`_forward_asymmetric`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L817-L980) | **KEEP (Track-dependent)** | Buys `2–3×` effective depth for 0 extra params (best with `K=1` early → `K=3/4` late-stage anneal so data throughput isn't starved). |
| **`ValueResidual` (per-stage anchored `v0`)** | [`GQAAttention`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L396-L403) | **KEEP** | Basically free (`+5` params, `~1%` overhead); pins raw piece identities across deep loops. |
| **`<think>` register tokens** | [`model.py`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L766-L783) | **KEEP (`4–8` tokens)** | Clean global scratchpad slots for value head and tactical state with negligible seq-len cost. |
| **`QK-RMSNorm` + `SwiGLU` + `Taper`** | [`GQAAttention`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L404-L406), [`compute_taper_widths`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L227-L254) | **KEEP** | Proven stability with Muon and high learning rates. |
| **`Muon` / `MARSMuon`** | [`optim.py`](file:///mnt/data/LOD%20code%20model/src/lod_model/optim.py#L33-L77) | **KEEP** | Same optimizer family `pawn` uses, plus variance-reduced `MARSMuon` already wired. |
| **`AuxThinkHeads` + `strip_aux_heads()`** | [`model.py`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L603-L627), [`strip_aux_heads`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L698-L701) | **KEEP** | Supervises exact check/pin bitboards during training with **zero inference cost**. |
| **1D / 2D `RoPE`** | [`RotaryEmbedding`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L257-L293) | **CUT** | `square_emb` + `GAB` already encode arbitrary fixed `8×8` geometry; axial RoPE forces translation-invariant decay where edges ≠ center. |
| **`CanonLayer` / `3×3 Conv2d`** | [`CanonLayer`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L163-L224) | **CUT** | 1D `Conv1d` wraps across rank boundaries; `Conv2d` adds `(B,64,D)↔(B,D,8,8)` layout churn + `<think>` slicing every loop for local ops GAB already handles. |
| **`AttnGate`** | [`GQAAttention`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L454-L456) | **CUT** | Proved to be a wall-clock tax in `Zeno` (`~7%` slower, slightly worse CE alone). |
| **GQA (`n_kv_heads < n_heads`)** | [`GQAAttention`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L340-L355) | **CUT → use MHA** | Zero KV cache in a 64-token bidirectional board encoder; halving KV heads saves almost nothing while nerfing expressiveness. |
| **`L_ctr` synthetic counterfactuals** | [`NEXT_GEN_ARCHITECTURE_SPEC.md`](file:///mnt/data/LOD%20code%20model/research/NEXT_GEN_ARCHITECTURE_SPEC.md#L239-L242) | **CUT** | Synthetic 1-square edits lack Stockfish labels in `lichess_db_eval` and inject ungrounded OOD boards. |

---

## 4. Choosing Your Target Constraint (1M Param Record vs. Max Elo Under `<15 MB` & 10h 4060)

Before picking hyperparameters, lock the primary constraint—because it dictates whether `Core × K` helps or hurts:

* **Track A — Beat `pawn` under ~1M parameters (Parameter-Efficiency Record):**
  * Use weight-tied **`Core × K`** (e.g. `1` Prelude + `4` Core looped + `1` Coda at `d_model=96` or `128`) to buy `2–3×` effective depth for zero extra weights.
  * Avoid looping `K=4` from step 0 (which cuts `pos/s` ~3× and starves unique positions): train at **`K=1` for the first 70–80%** of your 10h budget to stream massive unique position volume, then **anneal to `K=3` or `4` for the final 20–30%** with per-loop supervision.
* **Track B — Max Elo under `LiNN`'s `<15 MB` cap in one ~10h RTX 4060 run:**
  * A clean, **non-looped `2.5M–4M` `pawn`-style transformer** (still `<8 MB` in `bf16` / `<4 MB` in `int8`) streams positions at full speed without the ~3× loop throughput penalty and will likely beat a looped 1.2M net at equal wall-clock time.
  * Pit **Track A (looped ~1.2M, `K=1→4`)** vs **Track B (non-looped ~3M)** head-to-head at equal RTX 4060 wall-clock hours in Stage 2b.

### Minimal, Zero-Bloat Chess Architecture Spec

1. **Input Tokens (`64 + M` tokens, `M = 4..8` `<think>` registers):**
   * Squares `0..63`: `piece_emb(boards) + square_emb + castle_emb(c)[:, None] + ep_emb(e)[:, None]` (`66` bytes/position on disk).
   * Registers `64..64+M-1`: learnable `<think>` embeddings attending bidirectionally to all 64 squares (for global tactical state and value head).
2. **Clean Attention + MLP Block:**
   * Standard **MHA (`n_kv_heads = n_heads`)**, `QK-RMSNorm`, **no RoPE**, **no `CanonLayer`**, **no `AttnGate`**, **SwiGLU**, **GAB** (`16` shared `64×64` bias templates mixed from the 64 square tokens and added to the `64×64` attention sub-matrix), plus **`ValueResidual`** (`v0` reset at Prelude, each Core loop, and Coda).
3. **`fp32` Bilinear Move Head + Value Head:**
   * Run `Prelude` / `Core` / `Coda` in `bf16`, but keep embeddings, `final_norm`, `pq`, `pk`, and `value_head` in **`fp32`** (`pawn/model.py:115`).
   * Policy logits over the 64 square tokens: `pol = pq(x[:, :64]) @ pk(x[:, :64]).transpose(-1, -2) * (policy_dim ** -0.5)` → `(B, 4096)`.
   * Value head pools the `M` `<think>` registers (or `x[:, :64]`) → `wp_best` logit (`BCEWithLogits`).

---

## 5. High-Signal Check & Tactical Upgrades (Zero Extra Stockfish Calls)

### Upgrade 1: Rust-Generated Check, Pin & King-Safety `AuxThinkHeads` (Zero Inference Cost)
Supervising exact check and pin geometry on the 64 squares during training—and removing the heads afterward via [`strip_aux_heads()`](file:///mnt/data/LOD%20code%20model/src/lod_model/model.py#L698-L701)—directly cures searchless tactical blindness at **zero inference latency**:

* **Generate bitboards in Rust (`cozy-chess`), not Python:** Computing attack/pin masks in `python-chess` over 50M–180M rows will bottleneck prep. Using [`cozy-chess`](file:///mnt/data/LiNN/Cargo.toml) bitboards, each position's masks compute in microseconds and pack as **4 `u64` bitboards (`32` bytes/position)** alongside the `66`-byte board record (`98` bytes total vs. `LiNN`'s old `6,656` bytes).
* **4 Per-Square Bitboard Targets (on the 64 square tokens):**
  1. `gives_check_sq` (`u64`): squares from which a legal move delivers check.
  2. `is_pinned_sq` (`u64`): pieces pinned to either king.
  3. `king_zone_escape_sq` (`u64`): safe vs. controlled escape squares around either king (mating-net geometry).
  4. `unsafe_check_sq` (`u64`): squares where delivering check leaves the checker en prise (cures blind spite-checks).
* **Global `<think>` Targets:** `side_in_check`, `opp_has_check_reply`, `best_move_is_check` (skip `mate_in_1_exists` on the first pass—testing every check for zero legal evasions is slower than pure bitboard ops, and `wp_best == 1.0` with mate-in-1 is already in the Lichess metadata).

### Upgrade 2: Adaptive `Core × K` with Per-Loop Supervision
For adaptive test-time exit (`K=1` on quiet positions, `K=3/4` when checks, king-zone pressure, or tight top-2 logit margins fire), **intermediate `K=1` logits must be calibrated**.
* **Rule:** Do not apply the loss only at the final loop `K_max`. Compute policy CE + value BCE **at `K=1` and at `K=K_max`** (or at every loop step `k = 1..K` with weighted loss), so `K=1` is a valid standalone predictor and extra loops strictly refine difficult checking positions.

### Upgrade 3: Optional `Q(s, a)` Action-Value Head on Existing MultiPV-5 Labels (No Stockfish Calls)
Do **not** query Stockfish for arbitrary distractors or spite-checks outside the Lichess shard. Every Lichess eval shard already stores Stockfish's `wp` for up to **5 MultiPV moves** per position:
* If spite-check blunders still persist after `AuxThinkHeads`, attach a lightweight bilinear/MLP `Q(s, a)` head predicting `wp(s, a)` directly for the **MultiPV-5 moves already in the shard** (same zero-extra-Stockfish principle as DeepMind's searchless action-value setup), optionally paired with cheap `cozy-chess` rule features (like post-move legal evasion count).

---

## 6. Tightened Build Order for `/mnt/data/LiNN`

1. **Stage 0 & Stage 1 — Exact `pawn` Baseline First (Zero Fancy Extras):**
   * Build the `66`-byte streaming shard prep from `lichess_db_eval.jsonl.zst` (using Rust/`cozy-chess` if also packing the 32-byte bitboards) excluding DeepMind `puzzles.csv` FENs.
   * Reproduce `pawn` exactly in PyTorch (`0.94M`, `8×96`, standard MHA, `square_emb + GAB`, `fp32` bilinear move head + value head, full `4096`-way `logsumexp`, `Muon + AdamW`, `torch.compile`).
   * **Gate:** Verify `>70%` on DeepMind's 10k `puzzles.csv` and benchmark `pos/s` on RTX 4060 (should exceed M4 Pro's `5,000 pos/s` with `torch.compile`).
2. **Stage 2a — Zero-Inference-Cost Check/Pin Upgrade (10M–30M Ablation):**
   * Add **`ValueResidual` + `4–8 <think>` registers + Rust-generated `AuxThinkHeads` (4 bitboard masks, stripped at inference)** on the exact same 10M–30M budget.
   * Measure the delta on `puzzles.csv` (specifically `2000–2799` bands and check/mate themes) and `WAC 300`.
3. **Stage 2b — Looping vs. Scaling at Equal Wall-Clock Hours:**
   * Pit **Track A** (`~1.2M` `Core × K`, trained `K=1` for 75% → annealed to `K=3/4` with per-loop loss) against **Track B** (non-looped `~2.5M–4M` clean transformer) at **equal RTX 4060 wall-clock time**. Ship whichever wins on `puzzles.csv` + Stockfish matches.
4. **Stage 2c (Only If Needed) — MultiPV-5 `Q(s, a)` Head:**
   * Add only if spite-checks/tactical traps remain after `AuxThinkHeads`.
5. **Stage 3 — Rust Export (`src/net.rs`) + Hybrid Search:**
   * Port the winning model to [`src/net.rs`](file:///mnt/data/LiNN/src/net.rs), verify parity against [`cozy-chess`](file:///mnt/data/LiNN/src/board.rs), and compare **searchless** vs. **16–50 sim PUCT+qsearch** ([`src/search.rs`](file:///mnt/data/LiNN/src/search.rs)).

---

## 7. Data Research: What to Train On, How to Clean It & How to Store It

### 7.1 Primary Dataset Choice

| Dataset | Size & Volume | Why Use / Skip |
|---|---|---|
| **`lichess_db_eval.jsonl.zst`** (`https://database.lichess.org/#evals`) | **~17 GB** compressed (`~80 GB+` raw JSONL), **418M+ unique FENs** (typical Stockfish depths `20–40+`, multiple PVs grouped per FEN) | **Primary training source (95–100%).** Each line already groups MultiPV `pvs` together for a unique FEN—ideal for `pawn`-style streaming without joining/grouping across 300M+ rows. |
| **`mateuszgrzyb/lichess-stockfish-normalized`** (Hugging Face) | **~7 GB** across 10 Parquet files, **316,072,343 unique FENs** | Good fallback/cross-check if you want Parquet, though single-PV-per-row normalization drops sibling MultiPV soft policy distributions unless re-evaluated. |
| **`lichess_db_puzzle.csv.zst`** (Lichess Puzzles, *excluding* the 10k eval set) | Millions of tactical positions | **Optional 2–5% enrichment only** (1 pass, never oversampled). Sharpens forcing checks, pins, and mating nets where user-analyzed eval games skew toward openings. |
| **Self-play / `rl_v1` / 300-node Stockfish** | Small / shallow | **Skip during pretraining.** `LiNN` S0 probes already proved shallow 300-node labels trade tactical accuracy for quiet-move tolerance; wait until the supervised transformer clears `>70%` on `puzzles.csv`. |

### 7.2 Mandatory Cleaning, Filtering & Decontamination Rules

1. **Zero-Leakage Decontamination (Hard Gate):**
   * Build an exclusion `HashSet` of 4-field `fen_key` strings (`board + stm + castling + ep`, ignoring move clocks) covering:
     * **All positions** along every solution line of DeepMind's 10,000 `puzzles.csv` (not just the root FENs—same rule as `pawn/prep.py`).
     * All positions in `WAC 300`, `blindspots 9`, and `mini 10` (`/mnt/data/lily/tactics/`).
     * Your held-out validation split (`100k–250k` unique FENs).
2. **Eval Selection & Quality Floor:**
   * When a position has multiple `evals`, pick `max(evals, key=lambda e: (e["depth"], len(e["pvs"])))`.
   * Filter out ultra-shallow noise (`depth < 14` or `depth < 16` depending on how much of the 418M dump you consume).
   * **Keep single-PV rows (`len(pvs) == 1`):** Unlike `sf-chain-distill` (which dropped single-PV rows), full `4096`-way cross-entropy still learns from `pol_p = [1.0, 0, ...]` because all 4,095 other `(from, to)` pairs remain in the softmax denominator, and the value head still receives a clean `wp_best` target.
3. **Castling & Side-to-Move Canonicalization:**
   * Normalize Lichess king-captures-rook castling (`e1h1/e1a1/e8h8/e8a8` when a king sits on `e1`/`e8`) to standard square-pair UCI (`e1g1/e1c1/e8g8/e8c8`), matching [`parquet_to_chains.rs`](file:///mnt/data/LiNN/src/bin/parquet_to_chains.rs#L70-L79).
   * Always mirror Black-to-move boards (`sq ^ 56`, swap own/opp pieces, flip castling `KQkq`, invert `wp -> 1 - wp`) so the model always plays "up the board."
4. **Target Conversion (Win-Probability Space, Not Raw Centipawns):**
   * Centipawn → win probability: `wp = 1 / (1 + exp(-0.00368208 * cp))` (`mate > 0 → 1.0`, `mate < 0 → 0.0`).
   * MultiPV policy weights (`K = 5`): `w_i = exp((wp_i - wp_best) / 0.02)`, normalized `pol_p = w / sum(w)`.
   * **Why WP `tau=0.02` beats `cp/200`:** A `50 cp` error at equality (`wp = 0.50 → 0.454`) is `2.3τ` (heavily penalized), whereas a `50 cp` difference at `+7.00` (`wp = 0.929 → 0.916`) is `0.65τ` (model doesn't waste capacity micromanaging already-won moves).

### 7.3 Rust Streaming Binary Format & Local Disk Budget

Building a dedicated Rust streamer in `/mnt/data/LiNN/src/bin/` (using `cozy-chess` + `rayon` + `zstd`) avoids Python's `python-chess` bottleneck and computes all 4 `AuxThinkHeads` bitboards in microseconds per board—streaming straight from `curl ... | zstd -dc` without ever saving the 80 GB raw JSONL to disk.

**Per-Position Packed Record (`121` bytes uncompressed, `~85–95` bytes `zstd`-compressed):**

| Field | Dtype & Shape | Bytes | Contents |
|---|---|---:|---|
| `boards` | `uint8[64]` | 64 | `0` empty, `1..6` own `PNBRQK`, `7..12` opp `PNBRQK` (STM-mirrored) |
| `aux` | `uint8[2]` | 2 | `[castle_4bit, ep_file_0_to_8]` |
| `pol_idx` | `uint16[5]` | 10 | `from * 64 + to` (`65535` pad) |
| `pol_p` | `float16[5]` | 10 | Normalized WP-softmax weights (`tau=0.02`) |
| `value` | `float16` | 2 | `wp_best` in `[0.0, 1.0]` |
| `aux_masks` | `uint64[4]` | 32 | Rust `cozy-chess` bitboards: `gives_check_sq`, `is_pinned_sq`, `king_zone_escape_sq`, `unsafe_check_sq` |
| `aux_flags` | `uint8` | 1 | Bitflags: `side_in_check`, `opp_has_check_reply`, `best_move_is_check` |

**Local Storage Math (Current machine: `/mnt/data` has `14 GB` free, `/` has `28 GB` free):**
* **60M positions** (`~7.2 GB` raw / `~5.5 GB` compressed): fits easily on `/mnt/data` or `/`.
* **100M positions** (`~12.1 GB` raw / `~9 GB` compressed): fits cleanly on `/` (`/home/vedant`).
* **180M+ positions** (`~21.8 GB` raw / `~16 GB` compressed): store shards on `/` (`28 GB` free) or an external drive, or stream in rolling `20M`-position shard batches (delete consumed shards or stream directly from `.jsonl.zst` via a Rust feeder FIFO) if disk space is shared with other runs.

---

## 8. Training Recipe for Track B (`~3.1M` Non-Looped Transformer on RTX 4060 8 GB)

### 8.1 Recommended Track B Config (`Zeno-Chess-3M`)
Scaling `pawn` (`8×96`, `0.94M`) to `2×` width (`8×192`) keeps the exact 8-layer global depth while quadrupling hidden representational capacity and staying **~6.3 MB in `bf16` (~3.2 MB in `int8`)**:

* `dim = 192`, `layers = 8`, `heads = 6` (`head_dim = 32`, standard **MHA**, `n_kv_heads = 6`)
* `mlp_mult = 2.0` (`SwiGLU` hidden `384`)
* `gab = True` (`16` shared `64×64` templates, `gab_pool = 4`, `gab_hidden = 32`)
* `ValueResidual = True` (`v0` anchored at layer 0, learnable `λ` per layer `1..7`)
* `n_think_tokens = 4` (or `8`) attending bidirectionally to the 64 squares (`seq_len = 68` or `72`)
* `policy_dim = 32` (`pq @ pk.T`, `4,096` logits), zero-init residual output projections (`proj`, `down`)
* **Total parameters:** `~3.15M` (during training + `~0.1M` `AuxThinkHeads`, deleted at inference via `strip_aux_heads()`)

### 8.2 Precision, Loss Function & Auxiliary Balance

1. **Mixed-Precision Split (Mandatory):**
   * Run Transformer blocks and GAB template mixing in **`torch.bfloat16`** (fast on RTX 4060 Ada Lovelace, no `GradScaler` needed).
   * Keep **embeddings** (`piece`, `square`, `castle`, `ep`, `<think>`), **`final_norm`**, **`pq`**, **`pk`**, **`value_head`**, and **`AuxThinkHeads`** in **`torch.float32`** (master optimizer weights also in `fp32`). Policy logits grow past `100`, where `bf16` quantizes to whole integers and stalls training.
2. **Composite Loss:**
   $$\mathcal{L} = \mathcal{L}_{\text{pol}} + 0.5 \cdot \mathcal{L}_{\text{val}} + \lambda_{\text{aux}}(t) \cdot \left(\mathcal{L}_{\text{sq\_bb}} + 0.25 \cdot \mathcal{L}_{\text{global\_flags}}\right)$$
   * **$\mathcal{L}_{\text{pol}}$:** Full **4,096-way** `log_softmax` cross-entropy against `pol_p` over `pol_idx`.
   * **$\mathcal{L}_{\text{val}}$:** `F.binary_cross_entropy_with_logits(v_logit, wp_best)`.
   * **$\mathcal{L}_{\text{sq\_bb}}$:** Mean per-square `BCEWithLogits` across the 4 Rust bitboard targets (`gives_check_sq`, `is_pinned_sq`, `king_zone_escape_sq`, `unsafe_check_sq`).
   * **Aux weight schedule `λ_aux(t)`:** Keep `λ_aux = 0.08` during the stable phase and **decay `λ_aux → 0.01` during the final 25% cooldown** so late-stage gradients maximize pure policy & value precision rather than bitboard reconstruction.

### 8.3 Optimizer, Width-Scaled LR & WSD Schedule

Reuse `MuonHybrid` from [`optim.py`](file:///mnt/data/LOD%20code%20model/src/lod_model/optim.py#L33-L77):
* **Muon** (`momentum=0.95`, `nesterov=True`, `ns_steps=5`, `weight_decay=0.0` for single-pass streaming): applied to all **2D hidden weight matrices** inside the 8 Transformer blocks (`qkv`, `proj`, `SwiGLU` `gate/up/down`).
  * **LR scaling:** `pawn` used `0.02` at `dim=96`. At `dim=192` (`width_mult = 2.0`), set **`muon_lr = 0.012–0.015`** (consistent with the `muon_lr / width_mult` transfer verified in [`LOD code model/README.md`](file:///mnt/data/LOD%20code%20model/README.md#L113) — sweep `{0.01, 0.015, 0.02}` on a quick 2M-pos run before the overnight launch).
* **AdamW** (`betas=(0.9, 0.95)`, `weight_decay=0.0`): applied to embeddings, norms, GAB MLPs, `templates`, `pq/pk`, `value_head`, and `AuxThinkHeads`, with **`adam_lr = 3e-3`**.
* **Batch Size & VRAM:** `batch = 1024` (or `2048` if faster under `torch.compile`) — `1024 × 68` tokens is only `~70k` tokens/batch, fitting comfortably in **`~2–3 GB` VRAM** on the 8 GB RTX 4060.
* **WSD Schedule (Warmup-Stable-Decay):**
  * **Warmup:** `500` steps (`0 → peak LR`).
  * **Stable:** Constant LR for `75%` of total planned positions (save checkpoints every `20M` positions so you can branch a decay from `60M`, `100M`, or `180M` without restarting).
  * **Decay:** Linear decay to `0.0` over the final `25%` of steps (same schedule `pawn` used, with WSD's resumability).
* **DataLoader / GPU Throughput:**
  * Keep shard arrays in `uint8`/`float16` on host, transfer `uint8` batches via `pin_memory=True` + `non_blocking=True` prefetch, and cast to `int32`/`bf16`/`fp32` on-GPU.
  * Compile the forward+backward step with `torch.compile(..., mode="max-autotune")` (fixed static tensor shapes `(B, 64)` → zero recompiles).
  * **Epoch policy:** **1 pass (no repeats)** across shuffled shards, shuffling inside large shard windows (`10M–20M` positions in RAM at a time: `20M × 121 B = 2.4 GB` RAM!).

---

## 9. Evaluation & Anti-Illusion Protocol

Track four orthogonal gates—never judge by training loss or Stockfish-Elo alone:

1. **Held-Out Eval Metrics (every `2,000` steps on `100k–250k` excluded FENs):**
   * `val_pol` (4096-way CE), `val_acc` (full 4096-way argmax == SF #1), `val_value` (BCE).
2. **DeepMind 10,000-Puzzle Benchmark (`puzzles.csv`, every `10,000` steps & final):**
   * Exact-sequence match (any checkmate also counts), broken down by **rating band** (`400–799` through `2400–2799`) and **tactical tag** (`mate`, `fork`, `pin`, `skewer`, `discoveredAttack`) to isolate whether `AuxThinkHeads` specifically lifts check/pin solve rates.
3. **LiNN Tactical Suites (`WAC 300`, `blindspots 9`, `mini 10`):**
   * Measure **searchless (`@0`)** first, then **`@16` / `@50` sims** in Rust (`cozy-chess` MCTS + qsearch) to verify search adds clean Elo on top of the transformer instead of fighting bad priors.
4. **Stockfish 19 `UCI_LimitStrength` Matches + Repetition Audit:**
   * Play paired-color matches at `1600 / 1900 / 2200 / 2500` with and without `--avoid-repetition` (`v > 0.6`).
   * **Mandatory honesty check (from `pawn/results/matches.md`):** evaluate every repetition-draw final position with full-strength Stockfish `d16` to separate genuine defensive holds from opponent-gifted repetition draws in losing positions.

---

## 10. Rust Port Status & Fast Non-MCTS Hybrid Search Spec

### 10.1 Implemented Pure-Rust Port (`trackb1`, Verified)

* **Exporter ([`training/export_pawn.py`](file:///mnt/data/LiNN/training/export_pawn.py)):** Calls `model.strip_aux_heads()` and exports `PAWN1` fp32 (`nets/trackb1.bin`, `12.64 MB`, 151 tensors / `3,159,560` params) and `PAWN2` per-row int8 (`nets/trackb1-int8.bin`, `3.40 MB`, 49 `i8` + 102 `fp32` tensors).
* **Inference Engine ([`src/pawn_net.rs`](file:///mnt/data/LiNN/src/pawn_net.rs)):** Pure-Rust `PawnNet` + `Model` unified dispatcher (`LINN1`/`LINN2` and `PAWN1`/`PAWN2`) using `cozy-chess` and [`net::move_slots`](file:///mnt/data/LiNN/src/net.rs) with AVX2+FMA 4×4 `matmul_nt`, scalar fallback, and batched inference (`forward_batch`, `forward_batch_seq` zero-rayon path, `forward_batch_par`).
* **Wired Binaries:** [`src/bin/infer.rs`](file:///mnt/data/LiNN/src/bin/infer.rs), [`src/bin/tactics.rs`](file:///mnt/data/LiNN/src/bin/tactics.rs), [`src/bin/selfplay.rs`](file:///mnt/data/LiNN/src/bin/selfplay.rs), and [`src/search.rs`](file:///mnt/data/LiNN/src/search.rs) (`cargo test --lib`: `59/59` green, `0` build warnings).
* **PyTorch Parity (8 normalized FENs across White/Black STM, legal EP, castling, promotion, tactics):**
  * `PAWN1`: `max_all_diff <= 2.1e-5`, `val_diff <= 4e-6`, `100%` top-1 match.
  * `PAWN2`: `max_legal_diff <= 0.218`, `val_diff <= 0.070`, `100%` top-1 match.
  * *Gotcha:* `python-chess` `Board.fen()` strips pseudo-EP squares lacking an adjacent attacker, whereas `cozy-chess::Board::from_fen` preserves them.
* **Current Tactics Baselines (`nets/trackb1.bin`, CPU):**
  * Searchless (`--s1`): `WAC 300 = 102/300 (34%)` (`trackb1-int8.bin`: `103/300`), `lily-mini = 9/10 (90%)`.
  * MCTS+qsearch (`@sims=16 --qdepth=3 --qweight=0.7`): `WAC 300 = 117/300 (39%)`.
  * MCTS+qsearch (`@sims=50 --qdepth=3 --qweight=0.7`): `WAC 300 = 145/300 (48%)`, `lily-mini = 9/10 (90%)`, `blindspots = 5/9 (55%)`.

### 10.2 Measured CPU Batch Scaling (`trackb1.bin --bench`, `m = B × 68`)

Because `t_len = 64 + n_think = 68` already feeds dense matrices into the transformer linears (`qkv`, `proj`, `up`, `down`, `pq`, `pk`) at `B = 1`, batching primarily removes `GAB` / value-head `m = 1` matvecs and `rayon` synchronization barriers:

| Mode | `B = 1` | `B = 4` (`per_board` / ratio) | `B = 8` (`per_board` / ratio) |
|---|---:|---:|---:|
| **`seq`** (`forward_batch_seq`, `0`-rayon, 1 thread/worker) | **`10.21ms`** (`min 9.37ms`) | `38.87ms` (`9.72ms/bd`, **`3.81x`**) | `77.87ms` (`9.73ms/bd`, **`7.62x`**) |
| **`par`** (`forward_batch_par`, multi-thread `rayon`) | **`6.71ms`** (`min 5.84ms`) | `21.61ms` (`5.40ms/bd`, **`3.22x`**) | `40.65ms` (`5.08ms/bd`, **`6.06x`**) |

**Architectural Consequence:**
* For 400-game matches, run **8 parallel single-thread workers** (`RAYON_NUM_THREADS=1` / `forward_batch_seq`): aggregate throughput is **`~785 evals/s`** (`8 / 10.2ms`). At **3–6 NN evals/move amortized**, 400 games finish in **~2–4 minutes** (vs. multi-hour 50-sim sequential MCTS).
* Because `B = 4` sequential is **`3.81x`** `B = 1` (~5% savings/board, not ~2.2×), **never pad batches with low-prior junk moves**. Always use **adaptive tight batching (`B = 1..3`)** so every NN call evaluates a genuine contender.

### 10.3 Anti-Patterns to Avoid (`trackb1` ~2400 Base Net)

1. **No Naive Material/PST Alpha-Beta PV Filtering:** Running a shallow material/PST Negamax to pick surviving PVs lets a ~1400 material counter decide which moves survive and how the opponent replies—burying real positional sacrifices before `PawnNet` ever evaluates a leaf.
2. **No Material/QSearch Cp Vetoes:** Hard-vetoing moves that drop `>= 120–150 cp` in captures-only qsearch overrides sound 2400-level sacrifices and degrades positional play into scared material hoarding.
3. **Do Not Conflate 1-Ply `-V(s_i)` with 2-Ply Minimax:** Evaluating root children `s_i` gives 1-ply value plus opponent policy `P(s_i)`, not 2-ply minimax over opponent replies.
4. **Do Not Blindly Trust High Root Priors (`p1 >= 0.70`) Under Check/Capture Threats:** Transformers often stay overconfident on automatic recaptures/patterned checks even when a sharp refutation exists.

### 10.4 Shared Search Infrastructure (`src/fast_search.rs`, Implemented)

Both candidate search algorithms below must share these four exact, zero-false-positive primitives:

1. **Iterative-Deepening Check-Extension Mate Oracle (`< 0.5ms` worst case):**
   * Search `mate-in-1`, then `mate-in-2`, then `mate-in-3` over **checks and evasions only**, enforced by a **hard node cap (`1,000–2,000` nodes)** so open Queen+Rook endgames cannot spike latency.
   * **Root rule:** If a forced mate exists for STM, return it immediately (`0` NN evals). For any candidate root move that allows an opponent forced mate-in-1/2/3, **hard-veto it** (zero false positives on real sacrifices).
2. **Winning Threefold-Repetition Guard:**
   * Pass game `HistoryBoard` into search. When `wp_root > 0.65` (calibrated NN value clearly ahead), penalize or avoid candidate moves that trigger 2-fold/3-fold repetition unless all non-mated alternatives lose.
3. **Bounded Stateless Zobrist NN Cache (`board.hash()`):**
   * Cache **only raw `PawnNet` outputs** (`val_logit` + top-K `(Move, logit)` pairs, or raw policy/value), **never backed-up search Q-values** (prevents Graph History Interaction bugs since `board.hash()` excludes repetition history).
   * Fixed cap (`4,096–8,192` entries, direct-mapped or ring overwrite) to keep memory strictly bounded.
4. **Zero-Cost Forced-Node Fast-Forward:**
   * Any node with `legal_moves.len() == 1` (single forced evasion/reply) or terminal state (`checkmate`, `stalemate`, `50-move`, `3-fold`) advances immediately for **`0` NN evals**.

### 10.5 The Two Searches (Implemented & Raced, 2026-12-09)

Wire both into [`tactics.rs`](file:///mnt/data/LiNN/src/bin/tactics.rs) and a lightweight UCI / parallel Stockfish match binary (logging full **W/D/L, threefold-repetition draw %, avg NN evals/move, and Stockfish `d16` audit of repetition draws**):

* **Search A — Tight Batched 1→2 Ply Surprise-Gated Beam (`forward_batch_seq`)**
  1. **Root (`B = 1` or `0ms` TT hit):** Run the exact mate oracle. Fast-forward single-legal-move boards (`0` evals). Early exit after 1 eval only if `p1 >= 0.85` AND tactical check/capture threat triggers stay quiet.
  2. **Pass 1 (`B = 1..3` dynamic, unpadded):** Evaluate only top genuine contenders (e.g., top-`K <= 3` by prior logit margin / cumulative mass) to obtain 1-ply value verification `1 - wp(s_i)` and opponent policy `P(s_i)`. Early stop if the root #1 move holds a clean margin without a negative value surprise vs `wp_root`.
  3. **Pass 2 (`B = 2..6` dynamic, surprise/close lines only):** Expand the top `2` (at most `3`) surviving candidates `s_i` with the opponent's **top-2 NN policy replies PLUS the opponent's single sharpest non-policy `cozy-chess` check or positive-SEE capture** `s_{i,j}` (plugging learned-prior blind spots without material bias). Fast-forward forced `1`-legal-move grandchildren, batch-eval surviving leaves, and select `argmax_i min_j wp(s_{i,j})` (subject to the exact mate oracle and winning repetition guard).

* **Search B — Tiny Batched Best-First PUCT + Exact Minimax Backup (`12–16` NN evals max)**
  1. **Selection:** Use PUCT with mild virtual loss solely to select frontier leaves (`B = 1..3` adaptive per batch — never padding empty batch slots with low-prior junk).
  2. **Forced-Chain Depth Extension:** Fast-forward `legal_moves.len() == 1` and terminal nodes for `0` NN evals so `12–16` NN calls can still punch `5–8` plies deep along forcing check sequences (`Qxh7+ Kxh7 Rh3+ Kg8 Rh8#`).
  3. **Exact Negamax Minimax Backup (Critical Fix):** Never average `Q` across visits or pick `argmax(visits)` at `12–16` nodes (which misses a 3-ply `-0.90` trap behind two `+0.80` visits). Back up **exact negamax minimax values** from evaluated leaves to parents and pick the root move by **backed-up minimax value** (breaking ties by root prior), guarded by the exact mate oracle and winning repetition guard.

**Acceptance Gate:** Compare **Searchless (`--s1`)**, **Search A**, **Search B**, and **50-sim MCTS (`145/300` WAC baseline)** across `WAC 300`, `lily-mini`, `blindspots`, CPU `ms/move`, and paired 400-game matches against Stockfish (testing both `UCI_LimitStrength` and fixed-node/time-controlled baselines).

**Race results (2026-12-09, `trackb1.bin` CPU, `tactics --fast=`, `match_fast` 400 games/mode at SF 2200/2500/2800/3000, 50 ms):**

| Mode | WAC 300 | mini | blind | avg NN/move | ms/move | vs2200 | vs2500 | vs2800 | vs3000 | MLE raw=coded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Searchless (`--s1`) | 102 | 9/10 | 3/9 | 1.0 | ~7 | .450 | .295 | .075 | .035 | 2265 → **2263** |
| **Search A** | **146** | 9/10 | **7/9** | 7.2–8.7 | ~96 | .595 | **.555** | **.160** | .060 | **2442** |
| Search B | **164** | 9/10 | **7/9** | 14.3 | ~176 | **.615** | .450 | .080 | .020 | 2375 |
| **Search AB** (λ=0.03) | **168** | **10/10** | **7/9** | 14.1 | ~160 | **.780** | **.620** | .140 | **.120** | **2533** |
| MCTS@50+q3 (ref) | 145 | 9/10* | 5/9* | 50 sims | ~330† | — | — | — | — | — |

\* §10.1 baselines. † WAC run 98 s/300 positions. Repetition audit (SF19 depth16):
**0 lost** (−300 cp) among A's 56 and B's 25 threefold draws (searchless 1/37) —
corrected MLE = raw here, unlike the python searchless match (§9.4 caveat).
**Search AB** (A Pass-1 → triggered B escalation, root `V + λ·logP` anchor
λ=0.03, damped backup 0.35·V_self+0.65·V_child on single-visit swings >0.12):
WAC 168 (λ sweep .02→166, .04→168), mini 10/10, blind 7/9; matches .780/.620/
.140/.120 → raw=coded **2533** (audit: 0/49 threefolds lost), avg 14.1 NN/move
at ~160 ms (triggers fire often — cost is B-like, not A's ~96 ms).
Verdict: **AB is the strongest search and ships where latency allows** (+91 Elo
over A, +268 over searchless, beats MCTS@50 on tactics and games at ~1/3 sims);
A remains the cheap option (~96 ms). B alone loses to A in games despite WAC —
exact minimax over NN values is too pessimistic (2500: .450 vs A's .555).
SEE is a one-ply approximation (victim − mover value if any recapture exists).
Match dumps: `/mnt/data/linn-match-race/matches-rust-*.jsonl`.
