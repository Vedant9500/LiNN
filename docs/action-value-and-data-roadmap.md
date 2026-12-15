# Action-Value Supervision ($Q(s,a) + V(s)$) & Dataset Upgrade Roadmap for LiNN (v2.2 — Frozen Spec)

**Date:** 2026-12-11  
**Context:** LiNN (`nets/lily_v2.bin` / `PawnTransformer` / Mode C PUCT), building on [top-engines-comparison-and-3100-roadmap.md](top-engines-comparison-and-3100-roadmap.md), [modec-profile-2026-12-11.md](archive/2026-12-v3-investigations/modec-profile-2026-12-11.md), and the archived Track B trainer (`training/train_pawn.py`, `training/model_pawn.py`, `docs/10_TRACK_B.md`).

---

## 1. Executive Summary

Your idea combines two synergistic upgrades:
1. **Rich per-move + state supervision:** Train the model to predict both the current position's evaluation $V(s)$ **and** the post-move evaluation $Q(s, a)$ of candidate/PV moves.
2. **Higher-quality training data:** Move beyond the current Lichess eval dump (`shards-hf60m`) toward cleaner, engine-grade datasets (action-value corpora + Stockfish/engine self-play + exact endgame/tactical data).

**Three foundational rules locked into this v2.1 design:**

1. **$V(s)$ and $Q(s, a)$ are training *targets* (outputs/losses), never model *inputs*.**  
   At game time (`src/bin/uci.rs`, `src/fast_search.rs`), LiNN has no Stockfish oracle. Feeding evals as inputs during training causes label leakage and total collapse at inference. As supervised targets, $V(s) + Q(s,a)$ is the core paradigm behind DeepMind's *Searchless Chess* (Ruoss et al. 2024).
2. **Do not train LiNN on raw Stockfish NNUE `.binpack` files as-is.**  
   SF NNUE has no policy head and searches ~1.5M nps with alpha-beta/qsearch, so standard `.binpack` files (T80, DFRC, etc.) are single-PV and heavily quiet-filtered (dropping captures/checks). LiNN searches ~550 evals/sec in Mode C and relies critically on **policy priors + tactical value accuracy**.
3. **Do not grind 100M local SF MultiPV labels from scratch on one 8-core laptop.**  
   Deep multi-move SF labeling costs ~35k–60k nodes/position (~200 pos/sec at 10–12M total nps on this Ryzen 7 7840HS = ~6 days per 100M rows). Use **public action-value corpora** (e.g., ChessBench / Lc0 / cleaned HF) for bulk volume, and spend local CPU hours strictly on **high-leverage targeted data**: blunder-mined `lily` games, sharp tactical positions, and real move-history repetition lines.

---

## 2. Diagnosis: What the Current Track B Pipeline Loses

In the archived Track B pipeline (`training/train_pawn.py`, `training/pawn_board.py`, `docs/10_TRACK_B.md`), each row is a 121-byte `REC_DT` record from `Lichess/chess-position-evaluations`:

- **Policy target (`pol_idx[5]`, `pol_p[5]`):** Top-5 MultiPV moves converted to `wp` via `1 / (1 + exp(-0.00368208 * cp))`, then frozen through softmax (`tau = 0.02`).
- **Value target (`value`):** Scalar `wp_best` trained with `BCEWithLogitsLoss`.

Key signal lost today:

| Limitation in Current Pipeline | Concrete Failure Mode |
|---|---|
| **Softmax (`tau=0.02`) erases absolute scale & fails in decisive positions** | `+5.00/+4.98` looks like `+0.10/+0.08`; worse, `wp` saturates past `±4` pawns, so `-5.0` vs `-9.0` (`wp` `0.015` vs `0.001`) gives the queen hang massive target mass under `tau=0.02`. |
| **Low MultiPV density (`mean_pvs` 1.51–2.25 in HF shards)** | Over half the positions lack 5 PVs; single-PV rows collapse to 1-hot imitation (`[1,0,0,0,0]`) with zero runner-up contrast. |
| **Zero supervision on non-PV / losing moves** | Unannotated legal moves (~25–35 per board) all share implicit target `0`—treating a `-0.15` quiet inaccuracy identically to hanging a queen (`-9.00`). |
| **Scalar `wp_best` throws away draw rate (`D`) & uncertainty** | `+0.5` in a dead-drawn rook endgame (`W=0, D=1, L=0`) and `+0.5` in a sharp middlegame (`W=0.5, D=0, L=0.5`) collapse to the exact same `wp = 0.50` scalar. |
| **Static dataset biases & missing game outcomes** | Human Lichess games over-represent narrow openings and omit `wdl_game` grounding on fortresses/endgames. |

---

## 3. Refined Model Architecture: Dual Value Heads, Dueling $Q$, & Aux Heads

### 3.1 Dual Value Heads ($\hat{V}_{\text{sf}}$ vs $\hat{V}_{\text{wdl}}$)

Never force one head to satisfy two conflicting ground truths:
- $Q(s, a)$ labels come from **pure Stockfish search evals** (plus ChessBench SF win-probs).
- Blended state value targets (`λ * wdl_sf + (1 - λ) * wdl_game`) include **game outcomes** that disagree with shallow SF on fortresses and blocked endgames.

Give the mean-pooled `<think>` registers (`n_think = 4` in `PawnTransformer`) two lightweight value heads:
1. **$\hat{V}_{\text{sf}}(s)$ (64-bin HL-Gauss over `wp_sf ∈ [0, 1]`):** Trained strictly against pure SF eval (`v_cp`). Provides rich gradient conditioning and the state anchor for Dueling $Q$.
2. **$\hat{V}_{\text{wdl}}(s)$ (3-way `[W, D, L]` softmax):** Trained against `λ * [W_sf, D_sf, L_sf] + (1 - λ) * one_hot(wdl_game)` (`λ = 1.0` when `wdl_game == 255`), computed uniformly on GPU for **all** rows via `win_rate_model(v_cp, material)` (since ChessBench is inverted back to SF centipawns at import).

*(In Mode C inference, $\hat{V}_{\text{wdl}}$ drives leaf/root evaluation `p_W + 0.5 * p_D` and draw/contempt logic; $\hat{V}_{\text{sf}}$ anchors Dueling $Q$.)*

---

### 3.2 Dueling Non-Positive Advantage ($\hat{Q} = \hat{V}_{\text{sf}} + \hat{A}$) & Legal-Move Gather

Do **not** predict raw $\hat{Q}(s, a)$ from an unanchored low-rank bilinear product `qq @ qk^T`—it wastes capacity re-learning global board eval across 4096 entries. And do **not** try to add scalar logits directly to 64 HL-Gauss histogram bins.

#### Clean Option A — Scalar Dueling $Q$ with Non-Positive Regret (Default for Stage 0/1, ~0.5–1 µs/board)
Compute the state logit anchor cleanly from HL-Gauss expectation (clamped and detached so extreme `0`/`1` logits never destabilize HL-Gauss backprop):

$$v_{\text{anchor}} = \text{logit}\Big(\text{clamp}\big(\mathbb{E}[\hat{V}_{\text{sf}}],\; 10^{-4},\; 1 - 10^{-4}\big)\Big).\text{detach}()$$

In chess, $\max_a Q(s, a) = V(s)$ means true move advantage is **non-positive** ($\le 0$ up to small SF search noise $\epsilon_A \approx 0.05$ in logit space). Bake that minimax invariant directly into the advantage head:

$$r(s, a) = \frac{\text{aq}[f] \cdot \big(\text{ak}[t] + \text{promo\_q}[pr]\big)}{\sqrt{q\_\text{dim}}}, \qquad \hat{A}(s, a) = \epsilon_A - \text{softplus}\big(-r(s, a)\big)$$

$$\text{logit}\big(\hat{Q}(s, a)\big) = v_{\text{anchor}} + \hat{A}(s, a)$$

**Why this is decisive:**
- $\hat{Q}(s, a) \le \sigma(v_{\text{anchor}} + \epsilon_A)$ holds **by construction for every legal move**, including unsupervised ones—no unvisited move can hallucinate `+0.95` on a `0.30` board.
- `aq`/`ak` spend 100% of their rank on move-level tactical regret.
- In Rust (`src/pawn_net.rs`), `PawnNet::legal_logits` already loops only over `cozy-chess` legal moves via `net::move_slots(flip, board, m) -> (f, t, pr)`. Evaluating $\hat{A}$ on ~35 legal moves takes ~0.5–1 µs.

#### Option B — Distributional Legal-Move Gather MLP (Optional Stage 2+ Upgrade, ~5–10 µs/board)
If you want full 64-bin HL-Gauss or 3-way `[W, D, L]` per move instead of scalar $\hat{Q}$:
- Gather `[xn[f], xn[t], promo_emb[pr], h_think_pooled]` **only** for the `M=12` labeled/hinge moves on GPU (training) or the ~35 legal moves in Rust (inference).
- Passing `h_think_pooled` into the gather MLP (`2*d + p_dim + d_think -> 64 -> B_bins`) gives it the global $V_{\text{sf}}$ state anchor directly without materializing `(B, 4096, 64)`.

---

### 3.3 Explicit Underpromotion Indexing (Both Policy & $Q$)

Per `src/net.rs:706-738`, `move_slots` emits `promo_idx ∈ {0: none, 1: N, 2: B, 3: R, 4: Q}`. Mapping `4 -> 0` yields a 2-bit `promo_code ∈ {0: none/Q, 1: N, 2: B, 3: R}`:

- **In `REC_DT_V2` (`q_idx: u16`):** Pack `(from * 64 + to) | (promo_code << 12)`. Bits `0..11` index `0..4095`; bits `12..13` encode `promo_code` with zero extra bytes.
- **Symmetric `reply_idx` (Plain 4096-way):** Because `reply_idx` is in the **current board's** STM coordinates, the opponent promotes on rank 2 → rank 1 (`f ∈ 8..15, t ∈ 0..7`), not rank 7 → rank 8 (`48..55 -> 56..63`). Do **not** pass `reply_idx` through the `4288` player-underpromotion formula (that would produce negative indices). Since the reply head is stripped at export and opponent underpromotions are <0.02% of replies, train the aux reply head as plain **`4096`-way** `(reply_idx & 0x0FFF)` (`f * 64 + t`).
- **In Python Policy Training (`4288` logits = `4096 + 3 * 64`):**  
  In STM-canonical coords, promotions always move from rank 7 (`f ∈ 48..55`) to rank 8 (`t ∈ 56..63`). Compute the `192` underpromotion logits (`promo_code ∈ {1,2,3}`) via three tiny `8x8` bilinear slices `pq[:, 48:56] @ pk_under[pr][:, 56:64].T * scale` and **concatenate them onto the `4096` base logits during training** (`torch.cat([pol_4096, pol_under], dim=-1)` -> `(B, 4288)`).
  - Mapping for any underpromotion `(f, t, pr)` (`pr ∈ {1,2,3}`): `slot = 4096 + (pr - 1) * 64 + (f - 48) * 8 + (t - 56)`.
  - Every `q_idx` with `pr > 0` maps deterministically to `[4096..4287]` in `log_softmax` CE, and `PawnNet::legal_logits` gathers the exact matching slot at inference.

---

### 3.4 High-Leverage Auxiliary Heads (Zero or Tiny Cost in Rust)

1. **Opponent-Reply Aux Head (`reply_idx: u16`, 0 µs at inference):**  
   Store the 2nd ply of Stockfish's best PV (`reply_idx`, packed in **current board's STM coordinates** `f_reply*64 + t_reply`, castling-normalized e.g. `e8h8 -> e8g8`, or `65535` if unavailable / mate-in-1). Train a lightweight `4096`-way auxiliary bilinear head to predict the opponent's counter-move, then strip it at export (`strip_aux_heads()`). Following Lc0 BT4, forcing the square tokens to predict the opponent's best reply bakes 1-ply lookahead (recaptures, intermezzos, desperados) into the backbone at **zero runtime cost**.
2. **Detached Value-Error Head ($\hat{e}(s)$, ~1 µs at inference):**  
   A tiny 1-scalar head (`sigmoid`) on `h_think` trained against **pure SF error** (never noisy `wdl_game`!) using Huber/BCE on normalized absolute error (avoiding quartic vanishing gradients near small errors):
   $$\text{err}_{\text{target}} = \text{clamp}\Big(2 \cdot \big|\text{wp}_{\text{sf}} - \text{sg}(\mathbb{E}[\hat{V}_{\text{sf}}(s)])\big|,\; 0,\; 1\Big)$$
   Predicts "how likely am I to mis-evaluate this exact position?"—replacing HL-Gauss variance (which tends to collapse toward the fixed target smoothing width $\sigma$). *(Monitor calibration on `val` so single-pass vs multi-epoch error doesn't diverge.)*
3. **Moves-Left Head (`plies_left: u1`, ~1 µs at inference):**  
   A 1-scalar head predicting `plies_left / 100.0` with Huber loss, **masked strictly to `plies_left != 255`** (populated from engine self-play games and exact mates—not mates alone, so the head doesn't confuse "short game" with "winning"). In Mode C, use `MLH(child)` **only** as a small bounded tie-break (`±0.005–0.015 wp`) when `Q` is decisively won/lost (`Q > 0.80` or `Q < 0.20`), never in equal middlegames.

---

### 3.5 Unified Loss Function (Single `cp/mate` Pipeline, Policy-Clean)

$$\mathcal{L} = w_{\text{sharp}} \Big(\mathcal{L}_{\text{pol}} + \lambda_Q \mathcal{L}_Q\Big) + \lambda_{V_{\text{sf}}} \mathcal{L}_{V_{\text{sf}}} + \lambda_{V_{\text{wdl}}} \mathcal{L}_{V_{\text{wdl}}} + \lambda_{\text{hinge}} \mathcal{L}_{\text{hinge}} + \lambda_{\text{err}} \mathcal{L}_{\text{err}} + \lambda_{\text{mlh}} \mathcal{L}_{\text{mlh}} + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}}$$

1. **Overflow-Safe, Monotonic Score Mapping (`s`-space):**  
   Because ChessBench `win_prob` is inverted back to `cp` at import (`cp = round(logit(clamp(wp, 1e-6, 1-1e-6)) / 0.00368208)`), **every row uses one identical GPU scoring path**:
   - **Normal range (`|cp| <= 4000`):** Clamp `cp` to `[-4000, +4000]` before calling SF's `win_rate_model(cp, material)` -> `(W, D, L)` so `exp((a + cp)/b)` never overflows `float32`. Set `s = clamp(logit(W + 0.5*D), -11.5, 11.5)`.
   - **Syzygy DTZ wins/losses (`4001 <= |cp| <= 29000`):** Keep `(W, D, L)` saturated at `(1, 0, 0)` / `(0, 0, 1)`, and preserve DTZ ranking in `L_pol` via `s = sign(cp) * (11.5 + (|cp| - 4000) / 50000.0)` ∈ `(11.5, 12.0]`.
   - **Generic unknown-distance mate (`±29001`, e.g., ChessBench `1.0`/`0.0`):** `s = ±12.05`.
   - **Exact mate (`29002 <= |cp| <= 30000`, `ply = 30000 - |cp|`):** `s = sign(cp) * (12.1 + 2.0 / ply)` ∈ `[12.102, 14.1]` so `M1 > M2 > generic mate > Syzygy DTZ > +4000 cp` cleanly with zero overlap.
2. **Policy Loss ($\mathcal{L}_{\text{pol}}$) Strictly Over Guaranteed Top-$K$ PVs (`0..num_pvs`):**  
   - When `num_pvs == 0`: skip $\mathcal{L}_{\text{pol}}$ (value-only row).
   - When `num_pvs == 1` (single-PV row): 1-hot CE on slot `0` (no hinge, `w_sharp = 1.0`).
   - When `num_pvs >= 2`: compute `softmax(s[0..num_pvs] / tau_pol)` **only over `0..num_pvs`**—NEVER over `0..num_scored` (which includes sampled hard-negative moves). Run full `4288`-way `log_softmax` CE against those normalized PV targets.
3. **Value Losses ($\mathcal{L}_{V_{\text{sf}}}, \mathcal{L}_{V_{\text{wdl}}}$):**  
   - $\mathcal{L}_{V_{\text{sf}}}$: 64-bin HL-Gauss CE against `wp_sf = W_sf + 0.5 * D_sf` (`1.0`/`0.0` for `|cp| > 4000`).
   - $\mathcal{L}_{V_{\text{wdl}}}$: 3-way KL-divergence against `λ * [W_sf, D_sf, L_sf] + (1 - λ) * one_hot(wdl_game)` (`λ = 1.0` whenever `wdl_game == 255`).
4. **Action-Value Loss ($\mathcal{L}_Q$) Over All Scored Moves (`0..num_scored`):**  
   Supervised BCE (Option A) or gather-HL-Gauss (Option B) across **both** MultiPV lines and sampled hard-negatives (`0..num_scored`).
5. **Free MultiPV-$K$ Upper-Bound Hinge Loss ($\mathcal{L}_{\text{hinge}}$):**  
   Strictly when `num_pvs >= 2` (complete MultiPV-$K$), use **`q_cp[num_pvs - 1]`** (the $K$-th PV move—**never** `q_cp[num_scored - 1]`) as the upper bound $Q_{\text{bound}}$:
   - For slots `num_scored..12` holding sampled unscored legal non-PV moves (`q_cp == -32767`), apply:
     $$\mathcal{L}_{\text{hinge}} = \text{ReLU}\Big(\hat{Q}(s, a) - Q_{\text{bound}} - \epsilon\Big)^2, \qquad \epsilon \approx 0.02\text{ wp}$$
6. **Only-Move / Regret Loss Weighting ($w_{\text{sharp}}$):**  
   Replace the step-threshold `sharp_alpha` (which in `train_pawn.py` defaulted single-PV rows to `gap=1.0`) with smooth gap weighting **strictly when `num_pvs >= 2`** (neutral `1.0` otherwise):
   $$w_{\text{sharp}} = 1 + \alpha \cdot \text{clamp}\big(\text{wp}_1 - \text{wp}_2,\; 0,\; 0.5\big) \quad (\text{if } \text{num\_pvs} \ge 2 \text{ else } 1.0)$$
   concentrating gradient budget on the ~15% of critical positions where the 2nd-best move drops significant equity.

---

## 4. Mode C Search Integration (`src/fast_search.rs`)

1. **Pessimistic $Q$-FPU (Blunder Brake, NOT Exploration Bonus):**  
   $$\text{FPU}_{\text{init}}(s, a) = \min\Big(\text{FPU}_{\text{parent}},\; \hat{Q}(s, a) - c_q\Big) \quad \text{or} \quad (1-\alpha)\,\text{FPU}_{\text{parent}} + \alpha\big(\hat{Q}(s,a) - c_q\big)$$
   Prevents unvisited mediocre moves from out-scoring visited PV lines and blowing up search width at ~550 evals/sec.
2. **Do NOT stack hard prior-gating in the same stage as $Q$-FPU:**  
   Ship pessimistic $Q$-FPU first so high-prior sacrifices (`Nf6+`) still earn visits once the parent grows; SPRT prior-gating separately.
3. **Sharpness & Conversion Signals:**  
   - Use **value-error head $\hat{e}(s)$** and **only-move gap** $\hat{Q}(s, a_1) - \hat{Q}(s, a_2)$ to modulate `c_puct` / budget escalation.
   - Use **Moves-Left Head ($\widehat{\text{mlh}}(\text{child})$)** as a tiny tie-break (`±0.005–0.015 wp`) only when `Q` is decisively won (`Q > 0.80`) or lost (`Q < 0.20`)—never in equal middlegames (`0.20..0.80`) so it doesn't incentivize reckless simplifications.

---

## 5. Dataset Pipeline, Budget, & Free Multipliers

### 5.1 Hybrid Data Allocation (Respecting 8-Core CPU Reality)

On Ryzen 7 7840HS (~10–12M nps total), full MultiPV-6 + `searchmoves` runs ~200 pos/sec (~14h per 10M rows, ~6 days per 100M). Allocate compute where it buys the most Elo:

| Source | Share | Protocol & Guardrails |
|---|---|---|
| **Public Action-Value / MultiPV Corpora (ChessBench decontaminated + HF MultiPV $\ge 3$)** | ~70–80% | Bulk coverage. Ruoss et al. ChessBench `win_prob` uses the static Lichess curve (`1 / (1 + exp(-0.00368208 * cp))`), so invert to `cp` at import (`cp = round(logit(clamp(wp, 1e-6, 1-1e-6)) / 0.00368208)` clamped to `[-29000, +29000]`; exact `1.0`/`0.0` -> `±29001`, `plies_left = 255`). When `n_legal > 12`, pack **top-8 moves (`num_pvs = 8`) + 4 sampled losing/blunder moves (`8..12`, `num_scored = 12`, `q_mask` bits `8..11` set)** instead of top-12! Force `wdl_game = 255`. |
| **Strong Engine Self-Play + DFRC (`8moves_v3` / SF / Leela)** | ~10–15% | Sample 1–3 de-correlated plies/game; **never quiet-filter out captures/checks**; reliable `wdl_game ∈ {0,1,2}` and exact `plies_left`. |
| **Targeted Local SF Labeling (`blundermine.py`, sharp tactics, rep lines)** | ~10–15% | High-leverage failure modes (`lily_v2` blunders, `Nf6+`-style sacs, real repetition history). |

### 5.2 Critical Labeling & Augmentation Rules
1. **History-aware SF repetition labeling:** Whenever `rep_state > 0` or a repetition line is reachable, pass `position fen <last_irreversible_fen> moves <...>` to SF—never a bare FEN!
2. **Exact UCI mate-to-ply conversion:** Stockfish `score mate +N` = `2*N - 1` plies (`+1 -> +29999`, `+2 -> +29997`); `score mate -N` = `2*|N|` plies (`-1 -> -29998`, `-2 -> -29996`). Reject `upperbound`/`lowerbound` fail-low/high `searchmoves` scores.
3. **Strict `wdl_game` guard:** Force `wdl_game = 255` on all human Lichess and blunder-mined rows.
4. **Syzygy exact $\le 6$-piece labels:** Replace shallow SF search labels on $\le 6$-piece positions with exact Syzygy WDL/DTZ best moves (respecting `halfmove_clock` for cursed-win/blessed-loss 50-move draws). Encode Syzygy DTZ-ranked wins cleanly in `[4001..25000]` (e.g., `±(25000 - 10 * dtz)`), which preserves exact DTZ ordering inside Section 3.5's `s`-space (`(11.5, 12.0]`) without saturating `L_pol` or colliding with `±29001..30000` mates/MLH.
5. **Horizontal mirror augmentation (`a <-> h`):** On the fly during training whenever `castle == 0 && ep == 0`, randomly mirror files `sq ^ 7` across `boards`, `q_idx`, `reply_idx`, **and all 4 `masks` bitboards** (SWAR byte bit-reversal on each `u64` mask). Checked against `check_prep_parity.py:122-132`: `flags` bits `0..2` (`is_check`, `opp_has_check_reply`, `best_gives_check`) are 100% file-symmetric—giving a free **2×** data multiplier in endgames and late middlegames!

---

## 6. Aligned Binary Record Spec (`REC_DT_V2`, 160 Bytes/Row, Verified)

Every multi-byte field (`u64`, `u16`, `i16`) is naturally aligned, and every record is **32-byte aligned**:

```python
# Special i16 sentinel encodings for v_cp and q_cp:
#   [-4000, +4000]   : normal STM centipawns (clamped before win_rate_model on GPU)
#   ±(4001..29000)   : Syzygy DTZ-ranked wins/losses ±(25000 - 10 * dtz) or inverted extreme cp
#   ±29001           : generic unknown-distance mate (e.g. ChessBench 1.0 / 0.0)
#   +29002..+30000   : exact mate in +(30000 - val) plies for STM (M1 = +29999, M2 = +29997)
#   -30000..-29002   : exact mated in -(30000 + val) plies for STM (-M1 = -29998, -M2 = -29996)
#   -32767           : UNSCORED_NON_PV (sampled legal non-PV move -> hinge loss only)
#   -32768           : PAD (ignore)

REC_DT_V2 = np.dtype([
    ("boards",     "u1", (64,)),   # 0..64   : STM-canonical piece tokens (0..12)
    ("masks",      "<u8", (4,)),   # 64..96  : aux bitboards (gives_check, unsafe, escape, pins)
    ("q_idx",      "<u2", (12,)),  # 96..120 : (from*64 + to) | (promo_code << 12); 65535=pad
    ("q_cp",       "<i2", (12,)),  # 120..144: STM cp/mate, -32767=hinge-only legal, -32768=pad
    ("v_cp",       "<i2"),         # 144..146: root SF cp/mate (STM-relative)
    ("q_mask",     "<u2"),         # 146..148: bitmask: bit m=1 iff slot m is sampled hard-negative
    ("reply_idx",  "<u2"),         # 148..150: opponent best reply (f*64+t in current STM), 65535=none
    ("aux",        "u1", (4,)),    # 150..154: [castle(0..15), ep_eff(0..8), hm_bucket, rep_state(0..2)]
    ("wdl_game",   "u1"),          # 154..155: 0=L, 1=D, 2=W, 255=unavailable (disable WDL blend)
    ("flags",      "u1"),          # 155..156: existing aux flags (verified file-symmetric bits 0..2)
    ("num_pvs",    "u1"),          # 156..157: 0=value-only, 1=single-PV (no hinge/sharp), >=2=MultiPV-K
    ("num_scored", "u1"),          # 157..158: 0..num_scored have SF cp; num_scored..12 are hinge/pad
    ("source_id",  "u1"),          # 158..159: 0=lichess, 1=chessbench, 2=selfplay, 3=blunder, 4=syzygy
    ("plies_left", "u1"),          # 159..160: clamped plies to game end/mate (0..254), 255=unavailable
])
assert REC_DT_V2.itemsize == 160
```

---

## 7. Architecture Sizing & Training Multipliers for RTX 4060 (8 GB)

Before locking Stage 4 (`dim=256`):
1. **Test narrower FFNs (`mlp_mult = 1.5` vs `2.0`):** `PawnTransformer` currently uses `mlp_mult = 2.0` (60% of block linear FLOPs under SwiGLU) and `n_think = 4` register tokens. Lc0 transformer scaling showed chess transformers gain little from wide FFNs; trimming to `mlp_mult = 1.5` (`hid = 384` at `dim = 256`, keeping `hid % 16 == 0` for `swiglu512` in `src/pawn_net.rs`) cuts FFN FLOPs ~25% and lets you reinvest into heads/layers at equal CPU latency (`infer --bench`).
2. **SWA / Cosine EMA over WSD cooldown:** Average checkpoints across the final 15–25% WSD decay tail (validating the EMA weights directly) for free Elo with zero inference overhead.
3. **Cooldown QAT matched to `QuantLinear` (`src/pawn_net.rs`):** During the final 10–15% cooldown, apply STE fake-quantization **strictly matching LiNN's AVX-512 VNNI kernels**: per-output-channel symmetric INT8 (`absmax / 127`) on the 4 block linears (`qkv/proj/up/down`) and per-token dynamic symmetric INT8 on their input activations—leaving norms, GAB, attention, embeddings, and heads in fp32/bf16.

---

## 8. Phased Validation Plan (Isolated Variables, SPRT-Gated)

1. **Stage 0 — Loss & Dueling-$Q$ Proof (10M slice, existing `lily_v2` inputs):**
   - Prep 10M HF MultiPV $\ge 3$ + sampled non-PV hinge slots into `REC_DT_V2`.
   - Compare baseline `train_pawn.py` vs. **Dual $V_{\text{sf}}/V_{\text{wdl}}$ + Dueling non-positive $Q$ (stripped) + `reply_idx` aux + `win_rate_model` logit policy + non-PV hinge + `a<->h` mirror** (MLH disabled here since HF lacks game lengths).
   - **Gate:** Val loss + DeepMind 10k puzzles + equal-evals `fastchess` SPRT (`n >= 400–800`).
2. **Stage 1 — Live Mode C Dueling-$Q$ + Pessimistic FPU + Error Head:**
   - Export Dueling-$Q$ and $\hat{e}(s)$ into `PAWN2` / `src/pawn_net.rs`.
   - Test pessimistic $Q$-FPU + $\hat{e}$ escalation in `src/fast_search.rs`.
   - **Gate:** Equal-time AND equal-evals SPRT vs `nets/lily_v2.bin` (`n >= 800`), plus `infer --bench`.
3. **Stage 2 — Hybrid Data Pilot + MLH (10M–20M rows):**
   - Compare Stage-1 architecture on old `shards-hf60m` (10M) vs. ChessBench (top-8 + 4 sampled blunders) + engine self-play (`wdl_game` + `plies_left` for MLH!) + Syzygy $\le 6$-piece + `blundermine`/rep-history mix (10M), plus MLH tie-break in Mode C.
4. **Stage 3 — Net v3 Input Feature & FFN Ratio Ablation (10M slice BEFORE scale-up):**
   - Test halfmove clock, `rep_state`, effective EP, threat maps, underpromotion slots, and `mlp_mult=1.5` vs `2.0` on a **10M run first** (with Python/Rust parity checks) before launching the big run.
5. **Stage 4 — Full Net v3 Scale-Up (60M–150M+ positions):**
   - Combine all verified pieces with WSD + tactical/blunder cooldown + SWA/EMA + INT8 QAT.
   - **Final Gate:** Equal-clock `fastchess` pentanomial SPRT (`n >= 1000`) vs frozen `nets/lily_v2.bin` and Blunder 8.5.5, plus the full regression suite.
