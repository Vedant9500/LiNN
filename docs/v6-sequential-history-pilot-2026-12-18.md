# V6 sequential-history pilot — design + verification brief (2026-12-18)

**Purpose.** Test whether giving the PAWN transformer attention over the last
12 played moves (history tokens) improves next-move prediction and searchless
gameplay, training on *sequential game data* (Lc0 self-play games) instead of
static per-position rows. This doc is written for an independent verifier:
§7 is a checklist of the specific logic risks to audit. **No full training
has been launched yet** — this doc + code are the pre-launch review artifact.

**Hypothesis / decision rule.** History tokens let squares attend to recent
moves (plan continuation, repetition state — the board input carries neither:
`rep_state`/`hm_bucket` are degenerate in the static shards). SF-best-move
labels are Markovian by construction, so we *expect* any gain to be
concentrated in repetition/plan coherence rather than raw best-move accuracy;
literature history gains (+1.4pp Chessformer, +5.2pp Otter) are for human-move
prediction and may not transfer. Promotion criterion for the history arm:
paired held-out legal-gather accuracy delta > 0 with |z| > 2 **and** Python
searchless games vs twin not worse than −10 Elo. Either metric alone is not
sufficient (puzzles≠games dissociation is established in this repo).

**Pilot shape.** Twin experiment: identical data/order/optimizer/architecture,
one arm with `--history-moves 12`, one with `--history-moves 0`. ~10M
positions single-pass. Primary comparison is twin-vs-twin; `c-l8-ffn128`
(the b1-architecture 10M model, 70.40% INT8 / 70.52% FP32 on DM-10k) is a
secondary reference only (different data mix/labels; not re-evaluated in
Python because its `pe2` input masks aren't wired in the pilot eval).

---

## 1. Data source: Lc0 self-play training archives

- **Origin:** `https://storage.lczero.org/files/training_data/test91/`
  (run3/test91, live hourly tars, ~30–54MB each). 44 latest tars requested.
  Many hourly tars are 10KB placeholders (pruned) — conversion skips <1MB files.
  Yield measured on a 15MB prefix probe: **71,502 positions / 604 games
  (~118 plies/game, ≈4,800 positions/MB)** → 44 tars ≈ 5–10M positions
  depending on stub fraction; top up from `test80/` tars if short of 10M.
- **Labels:** original chunks carry Lc0 MCTS records (binary protobuf `.gz`
  per chunk). We do **not** parse chunks directly. The `lc0-rescorer` tool
  (built from the `LeelaChessZero/lc0` repo, meson option `-Drescorer=true`)
  converts chunks to Stockfish NNUE `.plain` text, **rescoring positions with
  SF NNUE**: per position it emits the NNUE best move and best score.
- **Rescorer build note (external, not in repo):** upstream lc0 aborts with
  `FAILED TO LOAD SYZYGY` when no tablebase path is configured. Local patch
  (one hunk in `src/trainingdata/rescorer.cc`, equivalent to Pawitt's
  `rescorer-optional-syzygy.patch` which no longer applies cleanly): replace
  the early `return` after the failed `tablebase.init(...)` with a warning
  and continue. Downstream probe sites already guard by
  `count <= tablebase->max_cardinality()` (0 when unloaded ⇒ probes skipped).
  Binary at `/tmp/opencode/lc0-build/rescorer` (not committed).

Plain block format (one per position, games back-to-back, `ply` resets):

```
fen <fen>
move <NNUE best move, UCI>     <- NOT the played move (verified on probe:
                                  ply0 move=d2d4 while ply1 fen shows Nf3 played)
score <cp int, side-to-move perspective>
ply <int>
result <-1|0|1>                <- side-to-move perspective outcome
e
```

Conversion driver: `/tmp/opencode/convert_tars.sh` (extract tar → rescorer
`rescore --nnue-plain-file=... --nnue-best-score=true --nnue-best-move=true
--deblunder=false --threads=16` → delete chunks). Outputs to
`/mnt/games/lily_v6seq/plain/*.plain`; raw tars in `/mnt/games/lily_v6seq/raw/`.

## 2. Prep: `training/prep_seq.py` (new)

Input: `.plain` files. Output: `train.npz` / `heldout.npz` in target dir.

1. **Parse** blocks; split games where `ply` is non-increasing.
2. **Derive played moves** by FEN diff: for consecutive rows, find the legal
   move whose resulting `(board_fen, turn, castling_xfen)` equals the next
   row. **Any failed link drops the whole game** (conservative; 9/300 games
   dropped in smoke).
3. **Encode board** with the existing `pawn_board.encode_fen` (unchanged):
   STM-canonical piece codes 0–12 (own 1–6, opp 7–12; black-to-move ⇒ squares
   `^56`, colors swapped), aux `[castle_bits, ep_file]` with castle bits
   `ownK|ownQ<<1|oppK<<2|oppQ<<3` STM-relative.
4. **Targets:** `best_idx` = rescorer best move mapped to STM frame
   (`sq_uci_to_idx(..., flip)`), queen-frame `from*64+to` (underpromotion
   best moves collapse to the queen slot — pawn convention; the specific promo
   is kept in `best_promo`). `score_wp = sigmoid(0.00368208 * clip(cp,±1500))`
   (pawn's `cp_to_wp`). `outcome_wp = (result+1)/2` (stm perspective).
5. **History** `hist[N,12,3]` int16 `[from,to,promo]`: slot 0 = move played
   1 ply ago … slot 11 = 12 plies ago; squares flipped by the *current row's*
   `flip`; promo codes `0 none, 1 N, 2 B, 3 R, 4 Q`; padding slots
   `from=to=64`. Games starting mid-game (shouldn't happen in test91
   self-play) simply have shorter histories.
6. **Decontamination:** drop rows whose `pos_key3` (placement+stm+castling)
   appears anywhere along DM puzzle solutions (`puzzles.csv`, 56,488 keys in
   smoke). **Split by game:** `blake2b(gid) % 50 == 0` → heldout (~2%),
   so no game straddles train/heldout (positions can still collide across
   games via transposition — accepted, standard).
7. **Filters:** Chess960 games dropped (castling field ∉ KQkq−); games with
   any broken FEN link dropped entirely.

Output schema per split: `boards u8[N,64]`, `aux u8[N,2]`,
`best_idx i32[N]`, `best_promo u8[N]`, `score_wp f32[N]`, `outcome_wp f32[N]`
(unused by pilot loss; stored for analysis), `ply u8[N]`, `hist i16[N,12,3]`.

Smoke result (300-game probe plain, 71,502 positions available):
291/300 games kept → train 32,801 rows, heldout 177 rows (small-sample hash
variance; full run ≈2%). *Fixed during review prep:* row-count print used
first-game length (print-only bug; data was correct).

## 3. Model changes: `training/model.py` (modified, backward compatible)

All gated on new `PawnV3Config.history_moves: int = 0`:

- **New params (only if `history_moves > 0`, legacy checkpoints unaffected):**
  `hist_from`/`hist_to` embeddings `(65, d/2)` (index 64 = pad),
  `hist_proj` `Linear(d,d)` **zero-init**, `hist_promo` `(5,d)`,
  `hist_age` `(K,d)`. Token = `proj(cat[from,to]) + promo + age[slot]`.
  Zero-init projection ⇒ history arm starts functionally ≈ twin (age/promo
  embeddings are small-random to break slot symmetry). Cost at d=96,K=12:
  +17k params (smoke: 763,813 vs 746,629 at `input_masks=none`).
- **`forward_backbone(..., history=None)`:** after appending the 4 think
  tokens, appends K history tokens → sequence length 68+K (80). Attention
  bias (GAB/geo) is computed on the 64 square tokens and zero-padded to
  `(64+K+4)²` by the existing `F.pad` path (3D SDPA) / triton path (T≤128) —
  history tokens get **zero geometry bias** (content-only attention).
- **`forward(..., history=None)`** passes through. Value pooling changed from
  `xn[:,64:]` to `xn[:,64:64+n_think]` — identical when K=0, think-only when
  K>0 (history reaches the value head only via attention into think/square
  tokens).
- Unmodified: square embeddings, geo maps, GAB, policy/value heads, export
  (`training/export.py` untouched — **no Rust parity for history model in
  this pilot**; export would need hist tensors handled).

## 4. Trainer: `training/train_seq.py` (new)

- Config cloned from `c-l8-ffn128` checkpoint (`dim=96, L=8, heads=6,
  mlp_hid=128, rel_gab, geo_pack=los4_att2 decoupled`) with
  **`input_masks="none"`** (deviation: pe2 needs per-board mask computation
  in Python prep; dropped for both arms) and `history_moves` per arm.
- Loss (identical both arms): hard CE on `pol[:4096]` vs `best_idx` +
  `0.5 * BCE(val, score_wp)`. No Q/hinge/err/MLH aux losses (pilot
  simplification, pawn-style CE+value).
- Optimizer: AdamW lr 3e-3, betas (0.9,0.95), wd 0, warmup 200, cosine→5%,
  single epoch, batch 1024, `torch.compile` (fallback graceful), grad-clip 5.
  (Deviation from b1's MARSMuon split — identical for both arms; isolation of
  the history variable is the point.)
- Data resident on GPU as uint8 boards / int16 hist, cast per batch
  (an int64 materialization at 10M rows ≈ 8GB would OOM the 8GB card —
  fixed pre-review). `ThermalGuard` imported from `training/train.py`
  (pause ≥103°C junction / resume <98°C), `check(step)` per step.
- Held-out monitored every 500 steps by global-argmax top-1 on first 8192
  held-out rows (monitoring only; final metric is legal-gather, §5).

## 5. Eval: `training/eval_seq.py` (new, Python-only)

- **`heldout`:** legal-gather accuracy on prep held-out rows. Boards are
  reconstructed in STM frame from packed codes (`board_from_packed`: own =
  White, castle bits → K/Q/k/q in STM order, ep file → rank-6 square) so
  legal-move indices are directly comparable to `best_idx`. Underpromotions
  dropped (queen slot only, pawn convention). Reports per-model accuracy and
  paired discordant counts (McNemar z) for 2 checkpoints.
- **`puzzles`:** DM-10k solve loop batched lockstep. Protocol: apply
  `Moves[0]` (opponent), then model must match odd-indexed solution moves;
  any checkmating model move counts as solved (DM convention). History fed
  to the model = moves played so far in the puzzle (empty at start).
- **`games`:** Python searchless match, both checkpoints in-process,
  lockstep batches: temp-0.5 sampling for first 8 plies (per-arm, split by
  opening boundary), argmax after, python-chess `claim_draw=True`
  adjudication, 400-ply cap. No hand repetition guard (pure learned play —
  the guard is what the pilot is testing the net *learning*). History tokens
  updated from the actual game move list each ply.

## 6. Already landed earlier (context, NOT part of this pilot's diff)

- `55e2d86` history-aware searchless *inference* (server HA/HS protocol,
  `scripts/david_match.py --history`, game-gate default): +34 Elo vs David
  from the hand-coded repetition guard alone. The pilot asks whether the
  net can learn equivalents end-to-end.
- `6cb992f` game-gate (`scripts/game_gate.py`) — promotion decisions are
  game-based. Pilot evals are Python-side because the history model has no
  Rust export yet.

## 7. Verification checklist for the reviewer

Correctness risks, in rough priority order:

1. **STM-frame consistency end-to-end.** `encode_fen` flip semantics vs
   `sq_uci_to_idx` (best_idx, hist) vs eval's `board_from_packed` inverse.
   Test suggested: for random black-to-move FENs, packed→reconstructed board
   legal indices == `legal_move_indices(board, flip)` mapped indices.
2. **Rescorer label semantics.** Confirm `move` is NNUE-best (not played) and
   `score`/`result` are side-to-move perspective on black-to-move rows
   (spot-check a decisive game end-to-end).
3. **History slot alignment.** Slot 0 = 1 ply ago, flipped by *current* row
   flip (not the flip at the time the move was played). Off-by-one here
   silently corrupts the experiment.
4. **Played-move derivation.** `connecting_move` ignores ep/halfmove in the
   match key — any castling/EP ambiguity? Whole-game drop on failure is the
   safety net; check drop rate on full data (smoke: 3%).
5. **Triton attention with T=80 and 64×64 bias.** Existing think tokens
   already exercise T=68; confirm the triton kernel pads bias the same way
   the SDPA path does (`F.pad(..., (0,T-64,0,T-64))`), or force SDPA in a
   parity check (same weights, both paths, max logit diff).
6. **Pooling slice change** (`xn[:,64:64+n_think]`): identical output for
   K=0 vs old code? (Covered by `test_model.py` passing, but confirm the
   think_concat branch too — pilot cfg has think_concat=False.)
7. **Twin fairness (FIXED pre-handoff, re-verify):** hist modules are
   created after `think` but before blocks/heads, so naive construction
   would shift the RNG stream for shared weights between arms. Fixed by
   wrapping hist init in `torch.random.fork_rng` + fixed seed 12345
   (CPU only; modules are created on CPU). Verified 2026-12-18: with
   `manual_seed(0)` both arms, all shared weights are bit-identical
   (`twin_init_check.py` in the session log). Confirm the fork actually
   covers every RNG consumer in the hist block (embedding/Linear creation
   consume RNG at construction; `zero_init` after the fork is deterministic
   anyway).
8. **Loss masking:** CE over all 4096 slots (illegal included) matches pawn
   training convention, but held-out *monitoring* acc is global-argmax while
   reported acc is legal-gather — don't confuse the two in logs.
9. **Underpromotion targets:** rescorer best move with promo letter →
   queen-slot target; `best_promo` stored but unused in loss (by design).
10. **Decontamination/split leakage:** transpositions across games can put
    the same position in train and held-out (different games) — bounded,
    accepted. Puzzle-key exclusion uses pos_key3 (no ep) — over-drops
    slightly, safe direction.
11. **`board_from_packed` castling/ep reconstruction** vs aux semantics
    (castle bits STM-relative; ep rank-6 in STM frame). Covered by (1).
12. **Games eval:** opening temp sampling RNG consumption order (both arms
    share one RNG stream sequentially — deterministic given seed, but the
    two arms' samples interleave; acceptable). `finished()` re-checked
    before every push (the bug that crashed the first David driver).
13. **Puzzles eval protocol** vs Rust `puzzles_fast --mode=s1` (DM exact
    sequence, mate shortcut): index parity (`turn` starts 1, +=2) and the
    "solution exhausted without mate ⇒ fail" branch.
14. **GPU memory:** boards uint8 + hist int16 resident (≈1.4GB @10M) +
    activations; aux/best cast to int64 resident (small). Confirm batch
    casts (`.long()`) are the only materializations.
15. **Prep speed:** `process_game` re-parses `chess.Board` per row and tries
    all legal moves per link — ~90k games × ~118 rows; smoke (300 games)
    completed in well under the time budget; extrapolate before full run.

Already-verified sanity (run 2026-12-18): `training/test_model.py` ALL
PASSED; `training/test_v5.py` OK (1 pre-existing skip: missing
`dump_distill` binary); history-forward smoke (shapes/params/finite,
K=0 and K=12 on GPU); prep smoke (300 games → 32,801 train rows);
trainer smoke both arms (8,192 positions, checkpoints saved);
eval smoke (heldout paired / puzzles / 20-game match all execute).
Two bugs found & fixed during smoke: prep row-count print (cosmetic) and
`eval_seq.heldout` undefined `dev` variable; one pre-emptive fix:
uint8/int16 GPU residency in trainer (§4).

## 8. Run plan (after verification sign-off)

```
# 1) downloads: 44 latest test91 tars -> /mnt/games/lily_v6seq/raw/  (running)
# 2) convert:   /tmp/opencode/convert_tars.sh   -> plain/*.plain  (~4,800 pos/MB)
# 3) prep:      python training/prep_seq.py plain/*.plain --out /mnt/games/lily_v6seq/data
# 4) twins:     python training/train_seq.py --data .../data --history-moves 0  --out .../nohist.pt
#               python training/train_seq.py --data .../data --history-moves 12 --out .../hist.pt
# 5) evals:     eval_seq.py heldout hist.pt nohist.pt --cap 200000
#               eval_seq.py puzzles hist.pt ; eval_seq.py puzzles nohist.pt
#               eval_seq.py games hist.pt nohist.pt --games 500
```

Top up with `test80/` tars if conversion yields <10M positions. If the
pilot gates pass, follow-ups (separate projects): Rust parity for history
tokens (export + `pawn_net.rs` + server move-list → tokens), Lc0-scale
data (100M+, incl. MCTS visit targets parsed from chunks directly),
restore pe2/MARSMuon/mirror-aug to match b1 recipe.

## 9. Known limitations (accepted for the pilot)

Python-only (no Rust export — games are Python-batched, not the Rust gate);
single-best-move targets (no MultiPV soft distribution, no Q targets);
rescorer NNUE scores are shallow-search labels (weaker than dump depth-20+
labels — twins share them); pe2 input masks and mirror augmentation dropped;
AdamW instead of MARSMuon; Lc0 test91 self-play distribution (engine games,
not human). None of these differ between arms.
