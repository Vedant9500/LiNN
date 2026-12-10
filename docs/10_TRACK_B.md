# Track B — Non-Looped 3M Pawn-Style Transformer (docs/09 §8)

Implements docs/09 build order starting at **Track B** (§4/§8): clean,
non-looped ~3M transformer for max Elo under the <15 MB cap in one ~10 h
RTX 4060 run. No `Core × K` looping (that's Track A), no Rust search port yet
(Stage 3 in docs/09 §6).

## Files

| File | Role |
|---|---|
| `training/pawn_board.py` | STM-canonical encoding (port of upstream `pawn/board.py`, MIT) + parity helpers |
| `training/model_pawn.py` | `PawnTransformer`: GAB + QK-RMSNorm + SwiGLU + ValueResidual + think registers + fp32 bilinear/value heads + strippable AuxThinkHeads |
| `src/bin/prep_pawn.rs` | Streaming prep: `lichess_db_eval.jsonl.zst` → 121 B records (boards/aux/pol/value + 4 aux bitboards + flags), puzzle/EPD decontamination, val exclusion |
| `training/train_pawn.py` | Trainer: full-4096 CE (WP τ=0.02) + 0.5·BCE + λ_aux=0.08→0.01 aux loss; `MARSMuon+AdamW` default (`--optimizer mars_muon`); WSD schedule; mixed-shard prefetch; checkpoint/resume; periodic val + puzzle eval |
| `training/optim_pawn.py` | `MARSMuon` (arXiv:2510.21800) + `AdEMAMix` (arXiv:2409.03137) ported from `Zeno / LOD` |
| `training/eval_pawn.py` | Searchless legal-masked move choice + DeepMind exact-sequence puzzle protocol (+ rating bands, Lichess themes) |
| `training/test_pawn.py` | Gates: param counts, shapes, encode parity, overfit smoke |
| `training/check_prep_parity.py` | Rust records vs independent python-chess recompute (all fields) |

## Config (docs/09 §8.1, `trackb_config()`)

`dim=192, layers=8, heads=6 (head_dim 32), mlp_mult=2.0, GAB 16 templates
(gab_pool=4, gab_hidden=32), policy_dim=32, n_think=4, ValueResidual=True`
(layer-0 V anchored; λ=sigmoid(logit) per layer 1..7, init 0.5, LOD semantics),
`use_aux=True` (stripped at inference). Zero-init `proj`/`down`.
**Measured: 3,160,911 params (6.32 MB bf16, ~3.16 MB int8)** — under the
15 MB cap with room. `pawn_config()` reproduces upstream pawn exactly:
**942,057 params** (matches the upstream ablation table) — the replication gate.

Precision: embeddings + final norm + pq/pk + value/aux heads fp32 (heads run
under autocast-disabled in-model; policy logits exceed 100 where bf16 breaks);
backbone (blocks+templates incl. residual stream) bf16 — the upstream pawn
split via PyTorch autocast. Eager fp32-residual was profiled 2.4× slower
(cast-copy churn) and rejected.

Optimizers: **`MARSMuon`** (default `--optimizer mars_muon`, lr 0.012,
momentum 0.95, gamma 0.025, nesterov, ns5, wd 0, `sqrt(max(1, out/in))`
scaling) on 2D block matrices (`qkv/proj/up/down`) + **`AdamW`** (lr 3e-3,
betas 0.9/0.95, wd 0) on everything else (embeddings, norms, GAB MLPs,
templates, pq/pk, heads). `--optimizer muon` (`torch.optim.Muon + AdamW`)
and `--optimizer mars` (`MARSMuon + AdEMAMix`, only safe at lower `adam-lr`)
are also available. WSD: 500-step warmup → constant → linear decay over final
25%. Batch 1024.

## Data

- Source (actual, 2026-12-08): official HF dump
  `Lichess/chess-position-evaluations` (de-normalized rows
  fen/line/depth/knodes/cp/mate, 1,003M rows / 416M positions, 20×2.2 GB
  parquet). Downloaded files 0000/0007/0014 (spread) at ~6 MB/s/conn;
  `prep_pawn_parquet` regroups rows per fen (deepest group wins) into the
  identical 121 B records. 155.9M rows → 56.54M train + 200k val in 81 s.
  Ruled out: `mateuszgrzyb/lichess-stockfish-normalized` (316M deduped)
  has **no move column** (fen/depth/cp/mate only — value-only, unusable
  for policy); direct `database.lichess.org` download measured
  0.34–1.25 MB/s (per-IP throttle, IPv6 worse) — 930 MB partial remains
  at `/mnt/games/linn-trackb/lichess_db_eval.jsonl.zst`, resumable but
  no longer needed. No better corpus found: Lc0 MCTS-visit datasets are
  the only qualitatively different teacher, at much higher pipeline cost.
  Castling-flag bug found+fixed during parquet validation (cozy encoding
  is king-takes-rook; flags now parse either spelling; pol_idx unchanged).
- Record: 121 B/position (docs/09 §7.3). Decontamination key = placement +
  side-to-move + castling (ep field ignored — over-excludes, never leaks;
  ep conventions differ between producers). Covers every solution-line
  position of DeepMind `puzzles.csv` (10,000) + WAC 300 + blindspots 9 +
  mini 10 EPD suites. First 200k surviving rows = `val.bin`, excluded from train.
- Filters: deepest eval by (depth, #PVs); `--min-depth 16` (default);
  single-PV rows kept. Measured skip rate ≈ 2% on a 2.1M-line slice.
- Storage: shards on `/mnt/games/linn-trackb/` (258 GB free at start;
  `/mnt/data` has only ~14 GB — 60M records ≈ 7.3 GB raw would nearly fill it).
- Aux bitboard semantics: documented in `src/bin/prep_pawn.rs` header
  (gives/unsafe are origin squares; escape = unattacked king-neighbor squares
  not own-occupied; pins against either king).

## Commands

```bash
# build prep (release)
cargo build --release --bin prep_pawn

# prep from a (possibly partial) download snapshot; prep is ~600k lines/s
target/release/prep_pawn snapshot.zst /mnt/games/linn-trackb/shards-60m \
  --puzzles /mnt/games/linn-trackb/data/puzzles.csv \
  --exclude-epd /mnt/data/lily/tactics/wac.epd,/mnt/data/lily/tactics/blindspots.epd,/mnt/data/lily/tactics/lily-mini.epd \
  --val-pos 200000 --max-pos 60000000 --min-depth 16

# overnight Track B run (~10h at compiled throughput; checkpoints every eval)
cd training
python3 train_pawn.py --data /mnt/games/linn-trackb/shards-60m \
  --positions 60000000 --batch 1024 --compile --compile-mode default \
  --puzzles /mnt/games/linn-trackb/data/puzzles.csv \
  --out runs/trackb1
# resume after interruption (optimizer must match ckpt; trackb1 was trained
# with plain Muon, so it needs --optimizer muon under the new default):
python3 train_pawn.py ... --optimizer muon --resume runs/trackb1/last.pt

# puzzle gate on a checkpoint
python3 eval_pawn.py runs/trackb1/best.pt --puzzles /mnt/games/linn-trackb/data/puzzles.csv
```

Trainer data order (post-`f1ef772`): shuffled multi-shard interleaving
(`--mix-shards 8`, sorted indices within each shard for memmap IO, 2-slot
pinned-memory background prefetch + GPU bitboard unpacking) with
hash-strided `val.bin` sampling in `prep_pawn` (`--val-stride 0` auto).
*(Original `trackb1` ran shard-sequentially before this fix, which caused a
temporary `val_pol` bump at shards 14–16 where `mean_pvs` dipped 2.25→1.51.)*

## Measured gates (this machine, RTX 4060 Laptop 8 GB)

- [x] Param counts: pawn preset 942,057 exact; Track B 3,160,911 (6.32 MB bf16 < 15 MB)
- [x] `training/test_pawn.py` all pass (shapes, encode parity 101 boards, overfit 8.67→0.35)
- [x] `cargo test --bin prep_pawn` 5/5 (startpos quiet, mate-in-1 origin, pin, fool's-mate check flag, f16)
- [x] `training/check_prep_parity.py`: 400 fixture records, every field incl.
      bitboards/flags, matches independent python-chess recompute
- [x] Prep throughput: ~617k lines/s (2.1M lines in 3.5 s incl. aux bitboards)
- [x] Throughput eager: Track B 2,366 pos/s; pawn-size 5,712 pos/s (Stage-1 gate >5,000 ✓ for pawn size)
- [x] Throughput `torch.compile(mode="default")`: Track B **~5,700–6,000 pos/s**, VRAM 4.6 GB
      (requires `triton` pip package — not bundled in this env's torch; installed 3.9.0)
- [x] Throughput `mode="max-autotune"`: not adopted — bench autotune exceeded its
      time budget for an SM-limited marginal gain; `default` compile is the
      sanctioned setting (revisit only if a future bench completes quickly)
- [x] Real-data smoke train (2M positions, compiled): val_pol 2.92→1.76,
      val_acc 22.5%→46.7%, aux loss 0.148→0.059, ~4,950 pos/s end-to-end;
      **DeepMind 10k puzzles 56.17%** (bands: 400–799 91.1%, 800–1199 81.6%,
      1200–1599 61.3%, 1600–1999 35.4%, 2000–2399 18.3%, 2400–2799 7.1%) —
      already above upstream pawn's 2M-position ablation (52.3%);
      checkpoint best/last/final + resume verified (step 1953→2050)
- [ ] 10M–30M ablation vs pawn preset at equal positions (sanity: Track B ≥ pawn)
- [x] Full-run launch (2026-12-08): 56.54M HF positions, `--positions 56541000`,
      compiled-default, log `/mnt/games/linn-trackb/runs-trackb1.log`,
      checkpoints `training/runs/trackb1/` (best/last every 2000 steps)
- [x] Full run finish (2026-12-08): **val_acc 54.46%, val_pol 1.4791,
      DeepMind puzzles 76.27%** (full 10k) — beats pawn 180M (53.96% / 74.64%)
      at 56.5M positions, in every rating band (400–799: 98.7%, 800–1199: 94.5%,
      1200–1599: 86.0%, 1600–1999: 67.8%, 2000–2399: 40.0%, 2400–2799: 15.0%).
      Champion filed: `nets/trackb1.pt` (+sha256/provenance; H2H gate pending)
- [x] Optimizer A/B (2026-12-08, 2.048M positions on `shards-hf60m`, `--seed 0 --mix-shards 8 --compile`, full 10k puzzles):
      - `muon` (`Muon + AdamW`): `val_pol 1.7884`, `val_acc 45.05%`, `val_aux 0.0592`, puzzles **54.76%**, `4,042 pos/s`
      - `mars` (`MARSMuon + AdEMAMix`): `val_pol 2.1049`, `val_acc 37.24%`, `val_aux 0.3136`, puzzles **36.71%** (AdEMAMix slow-EMA destabilized value/aux heads at `adam_lr=3e-3` during decay at step 1600)
      - **`mars_muon` (`MARSMuon + AdamW`, new default):** `val_pol 1.7832`, `val_acc 45.18%`, `val_aux 0.0585`, puzzles **54.91%** (`1600–2799`: `36.6% / 18.6% / 6.9%` vs `35.3% / 17.5% / 6.3%`), `4,114 pos/s`
- [x] Rust export + search gates (docs/09 §10): PAWN1/PAWN2 parity verified;
      Search AB races documented in docs/09 §10.5. **Trackb2 curriculum done
      (2026-12-10)**: champion = stage-2 checkpoint (`nets/trackb2.pt`):
      puzzles searchless 80.56% / +AB 91.24%, WAC s1 153 / +AB 191,
      AB match MLE 2536 raw=coded (audit 0/53 lost). Stage-3 depth≥30
      cooldown rejected (puzzles 79.68/90.20, WAC-AB 195) — see
      `nets/trackb2.pt.provenance.txt`.
- [x] Stockfish 19 limited-strength matches + repetition audit (docs/09 §9.4),
      2026-12-08 (`play_pawn_vs_sf.py`, 400 games, 50 ms/move, avoid-repetition on):
      vs 1600 .915 (86/11/3) · 1900 .840 (77/14/9) · 2200 .685 (54/29/17) ·
      2500 .615 (39/45/16) → raw MLE **2399** (SF scale; pawn reported ~2109).
      **Audit** (`audit_repetitions.py`, SF19 depth16 on 84 threefold draws):
      49 lost (58%, many forced mates), 28 equal, 3 better → repetition-corrected
      MLE **2313**. Report both numbers; the gap is the pawn-caveat inflation.

At compiled-default 5,707 pos/s a 10 h run sees ~205M positions — data
(60–100M slice), not compute, is the binding constraint; plan the run length
around the downloaded slice and use checkpoint-branching (WSD decay can be
restarted from `last.pt` at a shorter horizon if the slice completes early).

## Deviations from docs/09 (recorded deliberately)

1. Exclusion key drops the ep field (3 fields, not 4) — see Data above.
2. Trainer mixes across `--mix-shards 8` shuffled shards (not a single global permutation over all 56M+ rows).
3. `backbone_bf16` residual stream (upstream MLX block dtype) instead of
   fp32-residual autocast — profiled faster; heads remain fp32.
4. Muon LR 0.012 fixed (docs/09 sweep range 0.01–0.015); re-sweep only if the
   10M check shows instability.
5. Aux heads are direct linear probes (~1.4k params), not hidden MLPs —
   total stays 3.16M; supervision signal goes straight into the tokens.
