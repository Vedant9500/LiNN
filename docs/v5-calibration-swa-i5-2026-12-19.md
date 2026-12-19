# Lily v5 — calibration, checkpoint averaging, and I5+attack-counts (2026-12-19)

Follow-up experiments testing three non-data levers against the `c-l8-ffn128` 10M hard-label control, the `s3-mix-10m` distilled baseline, and the `v5` Flash (`lily_v5_flash.bin`) lineage.

**Summary:** None of the four tested levers produced a meaningful Elo gain (all neutral or negative under multi-thousand-game / timed Mode C gates). Distillation calibration fixes are retained as monitoring/hygiene improvements; `policy_temp` stays `1.0`; `I5` + attack counts remain default-off. The standout signal in the diagnostics was **data/supervision**: `sp512` (50k self-play + SF20 labels) slashed `AV-100k` `pol_nll` by `−0.0496` (`1.65578 → 1.60617`) and `HF-100k` `pol_nll` by `−0.0276` (`1.48586 → 1.45829`) over `v5_tail`.

---

## 1. Mode C policy-prior temperature sweep (`nets/lily_v5_flash.bin`)

`src/fast_search.rs::temper_probs` was updated to support both sharpening (`0 < T < 1`) and flattening (`T > 1`) in `f64` with `p_max` normalization (identity for `T=1`, non-positive, `NaN`, or all-zero inputs).

- **Puzzles (`puzzles_fast --mode=c`):**
  - `hard-misses263` @ 400 evals: `T=0.55` `26.24%`, `0.65` `30.04%`, `0.75` `31.18%`, `0.85` `32.70%`, `1.00` `32.32%`, `1.25` `36.50%`, `1.50` `38.78%`, `1.75` `40.68%`, `2.00` `41.44%`.
  - `DM10k` (first 1,000) @ 64 evals: `0.55` `93.10%`, `0.65` `93.80%`, `0.75` `94.40%`, `0.85` `94.90%`, `1.00` `95.20%`, `1.25` `95.30%`, `1.50` `95.10%`, `1.75` `95.10%`, `2.00` `95.30%`.
- **Games (`fastchess`, `8moves_v3.pgn`, `4+0.04`, `1T`, paired openings):**
  - `T=0.75` vs `1.00` (200g): `50–68–82`, **`−56.07 ± 42.41` Elo (`LOS 0.40%`)** — clearly worse.
  - `T=1.25` vs `1.00` (100g): `32–37–31`, **`+3.47 ± 50.86` Elo (`LOS 55.36%`)** — tied.
  - `T=1.50` vs `1.00` (200g): `55–80–65`, **`−17.39 ± 36.74` Elo (`LOS 17.55%`)** — inconclusive, leans negative.
  - `T=2.00` vs `1.00` (100g): `32–35–33`, **`−3.47 ± 54.49` Elo (`LOS 44.99%`)** — tied.
- **Decision:** keep `policy_temp = 1.0` default. NLL-optimal sharpening (`T=0.75`) hurts PUCT clearly.

---

## 2. Distillation calibration audit & fixes (`s3-mix-10m-calfix`)

New diagnostic: `training/eval_calibration.py` (FP32 GPU eval of `REC_DT_V2` shards for `POL(4288)`, `POL(legal)`, `V_WDL`, `V_SF(HL)`, `V_SCALAR`, `DUEL_Q`, `ERR_HEAD`, and policy-miss cascade AUROCs).

Pre-fix baseline findings on existing checkpoints:
- All 7 audited checkpoints are underconfident in 1-pass policy (`T*_pol ≈ 0.70–0.75` HF, `0.65–0.69` AV; ECE drops `0.10–0.14 → 0.03–0.07`), while `V_WDL` is near-calibrated (`T* ≈ 1.00`, `ECE ≈ 0.005–0.016`).
- `err_head` detects value errors well (`AUROC(|dv|>=0.15) = 0.90–0.93`) but is blind to policy misses (`AUROC = 0.43–0.49`); `1 - pmax` detects policy misses at `AUROC = 0.71–0.77`.
- Pre-fix distilled runs (`s3-mix-10m`, `d-b-pretail-10m`, `d-c-tail-10m`) had `leg_mass = 0.69–0.76%` (untrained illegal logits), `V_SF(HL)` KL `1.80–1.86` (`T* = 1.37–1.52`), and `ERR_HEAD` bias `−0.10`.

Fixes in `training/distill.py` and `training/train.py` (tests in `training/test_v5.py`):
- Extended `trunc_mode="residual"` (now default) to `visit_prop` and `search_q` (including `fallback_forward`).
- Legal-masked `compute_acc` over `stored_m` instead of raw 4288-way argmax.
- Added `sf_hl_mix: float = 0.50` (`--distill-sf-hl-mix`) blending `hl_sf` with `hl_teacher` on rows where `sf_v_cp > CP_PAD`.
- Added `err_use_sf: bool = True` (opt out via `--distill-err-teacher`) using `wp_sf` as `err_target` reference on `sf_v_cp > CP_PAD` rows.

Exact 10M A/B (`s3-mix-10m-calfix` vs `s3-mix-10m`, `9,765` steps, `24.7 min`, `0` thermal pauses):
- **In-run EMA val:** `ema_pol 7.1890 → 1.7470`, `ema_acc 3.46% → 48.40%`, `ema_vsf 2.7183 → 2.0948`, `ema_vwdl 0.4317 → 0.4297`, `ema_q 0.4303 → 0.4304`, `ema_err 0.1046 → 0.0713`, `ema_puz 70.57% → 70.39%`.
- **Calibration (HF 50k/5k legal):** `leg_mass 0.70% → 99.85%`, `POL(4288)` top1 `3.50% → 48.68%` (`NLL 6.9916 → 1.5716`), `V_SF(HL)` KL `1.7968 (T*=1.369) → 1.2038 (T*=0.806)`, `ERR_HEAD` bias/ECE `−0.1009/0.1009 → −0.0264/0.0290` (`AUROC 0.9033 → 0.9112`). (`sf_hl_mix=0.50` slightly over-widens bins; `0.25–0.35` may sit closer to `T*=1.0`.)
- **Puzzles (Stage-1 INT8):** `DM10k s1` `70.20%` vs `70.40%`; `hard-misses263 @ 400` `77/263 (29.28%)` vs `75/263 (28.52%)`.
- **Games (`calfix` vs `s3-mix-10m`):**
  - Searchless `match_h2h` (500g): `+179 =119 -202`, score `0.477`, **`−16 ± 14` Elo (`HOLD`)**.
  - Mode C `fastchess` (200g, `4+0.04`, `1T`, `8moves_v3.pgn`): `62–71–67`, `48.75%`, **`−8.69 ± 34.31` Elo (`LOS 30.92%`)**.
- **Verdict:** hygiene/monitoring win only — not an Elo win at 10M (inference already legal-masks policy, Mode C reads expected `wp` not `v_sf_bins` tails, and `err_head` defaults off for `err_cpuct_scale`/`raw_err_gamma`).

---

## 3. SWA / checkpoint averaging (`training/swa_merge.py`)

New utility supporting linear, `--norm-match`, and `--slerp` merging with strict arch/key validation and optional Stage-1 INT8 export.

### Basin compatibility
- `cyc2-40m` (`ema_cycle0` vs `ema_final`): `cos = 0.9044`, `relL2 = 0.723` (norms `443.5` vs `660.1`).
- `cyc2-final` vs `b1-final`: `cos = 0.2095` — diverged (50/50 linear collapsed to `38.81%` on DM10k).
- `d-b-pretail-10m` vs `d-c-tail-10m`: `cos = 0.2208` — diverged.
- `v5-main250m` (`best`/`ema_final`) / `v5-main250m-tail` / `sp512` (`lily_v5_flash`) / `sp131k` / `sp2048`: `cos = 0.999972–1.000000` (`relL2 = 0.0002–0.0075`), identical 192 keys.

### `cyc2-40m` SWA (`ema_cycle0` 20M + `ema_final` 40M)
- **DM10k Stage-1 INT8:** `cyc2-final` `74.46%`, `cyc2-c0` `72.53%`, `b1-40m` `75.06%`.
  - Linear `c0=0.10/0.20/0.30/0.40/0.50`: `74.17% / 73.99% / 73.83% / 73.62% / 73.35%`.
  - SLERP `c0=0.20/0.35/0.50`: `74.16% / 73.73% / 73.50%`.
- **Searchless `match_h2h` vs `cyc2-final`:**
  - `cyc2_lin_0.20` (`n=2,000`, seeds 42–45): `+812 =433 -755`, score `0.5142`, **`+9.9 ± 6.9` Elo (`z=+1.44`)**.
  - `cyc2_slerp_0.35` (`n=500`, seed 42): `+173 =120 -207`, score `0.466`, **`−24 ± 14` Elo**.

### `v5` 250M + tail + self-play soups
- **DM10k Stage-1 INT8 (FP32 in parens):** `v5-main250m` `78.07%`, `v5-tail` `77.76%` (`77.81%`), `lily_v5_flash (sp512)` `77.99%`, `tail+sp512 (0.5/0.5)` `78.11%` (`77.81%`), `v5_soup4` (`0.15*v5_end + 0.20*v5_tail + 0.45*sp512 + 0.20*sp131k`) `78.24%` (`77.94%`), `sp512+sp131k (0.5/0.5)` `77.97%`, `main_best+end+tail (25/25/50)` `78.02%` (`77.90%`).
- **FP32 holdout val (`eval_calibration.py`, 100k rows):**

  | Model | HF `pol_nll` | HF `top1` | HF `wdl_kl` | HF `vsf_kl` | HF `q_top1` | AV `pol_nll` | AV `top1` | AV `wdl_kl` | AV `vsf_kl` | AV `q_top1` |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `v5_end` | 1.48763 | 51.40% | 0.22175 | 0.99879 | 57.11% | 1.65845 | 49.85% | 0.12249 | 0.77503 | 49.27% |
  | `v5_tail` | 1.48586 | 51.42% | 0.22136 | 0.99813 | 57.20% | 1.65578 | 49.97% | 0.12217 | 0.77371 | 49.40% |
  | `sp512` (`v5_flash`) | **1.45829** | **51.57%** | 0.22494 | 1.00765 | 57.25% | **1.60617** | **50.38%** | 0.11818 | 0.76376 | 49.48% |
  | `sp131k` | 1.45979 | 51.55% | 0.22498 | 1.00827 | 57.27% | 1.60961 | 50.37% | **0.11804** | **0.76255** | **49.51%** |
  | `v5_mbt_w` | 1.48545 | 51.41% | 0.22146 | 0.99831 | 57.17% | 1.65607 | 49.94% | 0.12214 | 0.77379 | 49.35% |
  | `v5_tsp_50` | 1.47080 | 51.49% | 0.22271 | 1.00178 | 57.20% | 1.62914 | 50.21% | 0.11992 | 0.76778 | 49.45% |
  | `v5_sp2_50` | 1.45900 | 51.56% | 0.22494 | 1.00788 | **57.29%** | 1.60789 | 50.37% | 0.11810 | 0.76314 | **49.51%** |
  | `v5_soup4` | 1.46740 | 51.52% | 0.22334 | 1.00372 | 57.21% | 1.62345 | 50.27% | 0.11926 | 0.76575 | 49.47% |

- **Games vs `nets/lily_v5_flash.bin`:**
  - `v5_soup4` searchless `match_h2h` (`n=4,000`, seeds 42–49): `+1578 =881 -1541`, score `0.5046`, **`+3.2 ± 4.9` Elo (`z=+0.66`)** (seed 42 alone was `+28 ± 14`, regressed to flat). Also vs `v5-tail` (500g): `−1 ± 13`; vs `v5-main250m` (500g): `+3 ± 13`.
  - `v5_soup4` Mode C `fastchess` (200g, `4+0.04`, `1T`, `8moves_v3.pgn`): `58–87–55`, `50.75%`, **`+5.21 ± 33.63` Elo (`LOS 61.97%`)**.
  - `v5_sp2_50` searchless `match_h2h` (`n=2,000`, seeds 42–45): `+756 =433 -811`, score `0.4863`, **`−9.6 ± 6.9` Elo (`z=−1.39`)**.
- **Verdict:** flat. Existing `v5` checkpoints are too close (`cos >= 0.99997`) for super-additive gains, while `cyc2-c0` is 1.93 pp behind `cyc2-final`. Keeping `nets/lily_v5_flash.bin`.

---

## 4. In-forward `I5` pawn structure + geometric attack counts (`i5-att-10m`)

Added behind default-off flags (`--pawn-struct`, `--attack-counts`, `+2,304` params → `742,365` stage-1, still under Flash v4's `742,795`):
- Python: `compute_isolated_pawns` and bool/integer `compute_attack_counts` in `training/geometry.py`; zero-init `ps_{own,opp}_{passed,iso}` and `ac_{own,opp}` embeddings in `training/model.py`; CLI flags in `training/train.py`. Reuses `att` from `geo_maps` when `los4_att2` is enabled (zero extra ray work).
- Rust: matching `compute_pawn_struct`, `compute_attack_counts_from_att`, and strict all-or-nothing loader validation in `src/pawn_net.rs`.
- Verification: `pytest training/test_v5.py -q` (`24 passed`), `cargo test --lib pawn_net` (`18 passed`), and Python↔Rust sanity check on `fp.bin` matched across startpos, a passed/isolated-pawn endgame, and a Scholar's Mate defense.

Matched 10M A/B (`i5-att-10m` vs `c-l8-ffn128`, seed `0`, `9,765` steps, `26.5 min`, `0` thermal pauses, peak `86.0°C`, `~7,080 pos/s`). All 6 new embedding tables learned non-trivial norms (`rms 0.104–0.217`, on par with `mask_pinned` `0.200` / `mask_escape` `0.155`).

| Metric | `c-l8-ffn128` | `i5-att-10m` | Delta |
|---|---:|---:|---:|
| `ema_pol` | **1.7625** | 1.7661 | +0.0036 |
| `ema_acc` | 47.88% | **48.03%** | +0.15 pp |
| `ema_vsf` | **1.9770** | 1.9821 | +0.0051 |
| `ema_vwdl` | **0.4385** | 0.4409 | +0.0024 |
| `ema_q` | **0.4296** | 0.4302 | +0.0006 |
| `ema_err` | **0.0736** | 0.0746 | +0.0010 |
| `ema_puz` (2k) | **70.46%** | 70.39% | −0.07 pp |
| `DM10k s1` INT8 / FP32 | **70.40%** / **70.37%** | 70.21% / 70.14% | −0.19 / −0.23 pp |

- **Searchless `match_h2h` (`n=6,000`, seeds 42–53):** `+2321 =1402 -2277`, score `0.5037`, **`+2.5 ± 3.9` Elo (`z=+0.65`)** (seed 42 alone was `+31.4` and first 2,000g leaned `+11.8 ± 6.8`, then regressed to flat).
- **Verdict:** reject for default config (keep flags default-off). On top of `los4_att2 + rel_gab + pe2`, the trunk already sees exact ray/attack edges, so ply-0 counts/pawn flags add no net strength at 10M.

---

## Next highest-leverage directions

Across all four experiments, micro-tweaks at fixed data/depth sit within noise while new supervision (`sp512`) drove large `HF`/`AV` loss gains. Better candidates to test next:
1. Teacher-forced PV decoder / forcing-gated ply 3–4 (requires shard/data-gen work to store plies 3–4).
2. More unique boards / additional SF20 self-play or Mode-C distillation rounds.
3. Weight-tied looped depth (`--loop-block`) trading compute for tactical horizon.
