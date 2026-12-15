# Lily v5 — tactical-geometry attention pack (2026-12-15)

Status: **proposal + Phase-0 audit complete; no code yet.** Pilots not yet run.
Goal: close the searchless gap to TinyPawn David while staying at/under the
Flash v4 size claim (742,795 stage-1 params) and keeping Mode C strength
(96.8% @400 on puzzles-1000) and speed (~0.52 ms/eval, 1 thread).

Thesis: give the tiny model *exact* tactical geometry (line-of-sight, x-ray,
attack relations, attack counts) as zero/near-zero-param attention bias and
input features, instead of spending parameters. This is orthogonal to, and
stacks with, the distillation lever from the external v5 plan (distil the
3.16M v4-large teacher into Flash-size student). Geometry pack first because
it needs no new training plumbing; distillation plumbing is the gating
engineering for the training-side lever.

---

## 1. The competitor, verified

Source: HF `xaviertardy/tinypawn` card + `david-float/config.json` +
repo `train/model.py` / `docs/ARCHITECTURE.md`, fetched 2026-12-15.

| | TinyPawn David | TinyPawn Goliath | Lily Flash v4 | Lily v4-large |
|---|---|---|---|---|
| Params | 880,538 | 6,172,410 | **742,795** stage-1 | 2,752,620 stage-1 |
| Shape | d96 L8 H4 mlp2.0 | d192 L16 H6 | d96 L7 H6 mlp1.5 | d192 L8 H6 mlp1.5 |
| DeepMind 10k searchless | 77.5% fp / 77.1% int8 | 83.7 / 83.6 | 74.56% fp / 74.34% int8 | 81.64% pre-tail / 81.69% tail (int8) |
| Training | 418M Lichess evals, **distilled from Goliath** | 418M Lichess evals | ~151M effective rows, hard SF labels | same shard pool, 250M rows *seen* |
| Named trick | line-of-sight attention masks | same | — | — |
| Search | none (ESP8266, 2.82 s/move) | none | Mode C: 96.8% @400 (puzzles-1000) | Mode C@400: 981–983/1000 |

David's *shipped* config (`config.json`, not just the card):

```json
{"dim":96,"layers":8,"unique_blocks":8,"heads":4,"mlp_mult":2.0,
 "rel_gab":true,"los_masks":true,"xray":true,
 "chess_masks":false,"attack_masks":false,"attack_counts":false,
 "pieces_only":false,"value_head":"full","pos":"square",
 "gab_templates":16,"gab_hidden":32}
```

**What David does not ship** (flags exist in their `model.py`, all off):
attack-mask channels, attack-count input embeddings, static chess masks,
pieces-only tokens, looped blocks. Those are unclaimed — the opening for v5.

No LOS ablation Δ is published anywhere (card/architecture docs give none;
the pawn reference 74.6% confounds LOS+xray+rel-GAB+distillation+data).
EV estimates for the pack below are therefore *priors to be measured by
pilot*, not borrowed numbers.

David's edge decomposition (vs Flash): +19% params, +1 layer, wider MLP
(2.0 vs 1.5), ~2.8× positions (and unique, not repeats), a teacher 6.2pt
above his result, rel-GAB, LOS+xray masks. Flash v5 now has a teacher too
(v4-large) — that was the missing piece on the training side.

## 2. Phase-0 audit (verified against checkpoints/logs, 2026-12-15)

Answers to the external plan's open questions:

- **Pre-tail teacher checkpoints exist for both runs.** v4-large:
  `/mnt/games/lily_v4flash/runs/v4-main1/{ema_final.pt,main-ema.bin}` (pre-tail)
  and `v4-main1-tail/{ema_final.pt,tail-ema.bin}` (tail). Flash likewise
  (`full1/` + `full1-tail/`). The distill B-vs-C pilot (pre-tail vs tail
  teacher) needs no retraining.
- **Flash used EMA + tail.** WSD schedule: warmup 500, constant LR to 75%
  (`decay_start=109,863/146,484`), linear decay to `lr_min=0.05`; EMA
  (decay 0.995) accumulated over the final-25% decay phase only
  (`train.py`); then a separate 10M-position cooldown tail, LR 0.05→0,
  EMA again. Published Flash = **tail EMA**. v4-large used the identical
  pattern (250M + 10M tail).
- **Wall times on this 4060:** Flash main 150M in **243.0 min** (~10.6k pos/s,
  `full1.log`), tail 20.8 min. v4-large 250M at 6,580 pos/s (clock-locked)
  ≈ 10.6 h + ~25 min tail. A 50M Flash pilot ≈ 75–80 min; a 10M pilot ≈ 15 min.
- **Head-reallocation lever is dead (two independent reasons).**
  Audited from `full1/final.pt` tensors: train total 749,747 = stage-1
  742,795 + aux/rep heads 6,887 + `mlh_head` 65 (stripped at export).
  Stage-1 breakdown: blocks 7×90,049 = 630,342 (85%), GAB templates 69,632,
  embeddings ~10.2k, and **all v3 heads together only 20,068**
  (`pk_under` 9,312; `v_sf_bins` 4,160; `aq`/`ak` 3,104 ea; `v_wdl` 195;
  `promo_q` 128; `err_head` 65). And every one is consumed by *default*
  Mode C: `use_q_fpu=true` (dueling-Q FPU reads `aq/ak` + `v_anchor` from
  `v_sf_bins`), `err_cpuct_scale=0.5` (`err_hat` modulates c_puct,
  `fast_search.rs:1939`), `v_wdl` overrides the scalar value (`wps_override`
  in `pawn_net.rs`), `pk_under`/`promo_q` feed underpromotion logits inside
  the action-Q gather. Only `mlh_head` (65 params) is dead, and it's already
  stripped. Deleting everything frees <¼ of one block (90,049) and breaks
  default search paths. **Do not spend pilot slots here.** (The one big
  non-block item is the GAB templates tensor — see §4, rel-GAB.)
- **"Scale data to ~250M unique" needs new boards, not a longer schedule.**
  The v4 mix's unique pool is 150,782,122 rows (HF-mpv3-110M ×1 + AV-full ×1
  + puzzles ×6 of 56k + selfplay ×2; `full1.log` header, 151,103,100
  effective). v4-large's "250M positions" were rows *seen* ≈1.66 passes over
  that same pool. 250M unique ⇒ ~100M new positions. SF MultiPV labeling at
  that scale is a CPU project; but a distillation substrate needs **no SF
  labels** (the teacher labels any board), so Lichess-eval boards are the
  cheap expansion path if unique-count matters. No hidden spare pool exists
  on disk (`shards-hf-mpv3-full` is an 8.3G subset of the 17G 110M shards).
- **Decontamination is already handled** by the existing prep
  (`--exclude-eval-canonical` against puzzles.csv 10k + hard-misses263 +
  blindspots.epd + CB bag). Any new substrate (mined/Lichess/distill boards)
  must reuse it; DeepMind-10k positions must never enter training.

## 3. Tier 1 — tactical-geometry pack (the proposal)

All channels are computed **inside `forward` from the board tokens**
(never precomputed in shards — this makes the existing horizontal-mirror
augmentation in `loss.py` automatically correct, and keeps one code path
for train/infer). Channels enter through the existing GAB machinery:
GAB `mix` predicts per-head coefficients for learned templates *and* fixed
channels; bias = `templates(z_learned) + Σ_m z_fixed[h,m]·mask[m]`
(TinyPawn `model.py` GAB). Our GAB already has exactly this shape
(`blocks.*.gab.mix`, shared `templates` Linear); the change is
`mix_out = heads × (gab_templates + n_channels)` and adding the fixed term.

Our encoding is token-identical to TinyPawn's (STM-canonical: own PNBRQK =
1–6, opp = 7–12, black-to-move flipped `sq^56`, always "up the board"), so
their mask code ports near-verbatim. Reference implementations to port
(`train/model.py` in Xtardy/tinypawn): `build_rays`, `los_masks`,
`build_leaper_masks`, `attack_matrix`.

### 3.1 Graded LOS + xray channels (6)

For each ordered pair (i,j) on a common ray (orthogonal or diagonal), let
n = pieces strictly between i and j (occupancy only). Channels:

| ch | condition |
|---|---|
| 0 | orthogonal, n = 0 (clear ray, first blocker included) |
| 1 | diagonal, n = 0 |
| 2 | orthogonal, n = 1 (x-ray through one piece) |
| 3 | diagonal, n = 1 |
| 4 | orthogonal, n ≥ 2 |
| 5 | diagonal, n ≥ 2 |

David ships ch0–3 only; ch4–5 (double-screen batteries) are the extension.
Computation (their trick): rays table `(64,8,7)`; occupancy gathered along
rays `(B,64,8,7)`, `before = cumsum − self` gives n per target; indexed
assignment into `(64,65)` then slice `:64`. Symmetric, zero params.

*Why it should help:* "is j visible from i, and through how many pieces" is
a per-pair board-content fact that pooled GAB features cannot represent and
attention otherwise needs multi-layer circuits to derive — at 7 layers /
d96 those circuits compete with tactics. Giving it exact in every block
(L0 especially) is the LOS hypothesis; David's adoption is evidence it
survives actuation, magnitude unknown.

### 3.2 Attack-mask channels (2) — not in David

`att[i,j] = 1` iff the piece on i attacks j under its own move rules
(sliders stop at first piece, included), built as
`los_orth·[i∈{R,Q}] + los_diag·[i∈{B,Q}] + leapers·[type matches]`
with leaper channels for knight / king / own-pawn-capture / opp-pawn-capture
(pawn directions are canonical-frame constants — static tables).
Channels: `att` and `attᵀ` (attacked-by vs attacks). Pins are represented
implicitly: a pinned piece still "attacks" along its ray up to the blocker,
and the king-ray channel (§5.1) marks the line itself.

### 3.3 Attack-count input embeddings (1,536 params) — not in David

Per square j: `n_own = Σ_i own(i)·att[i,j]`, `n_opp = Σ_i opp(i)·att[i,j]`,
clamped 0–7, embedded with two tables `Embedding(8,d)` and added to the
input embedding alongside piece/square/castle/ep. This puts SEE-adjacent
facts (hanging pieces: own piece with `n_opp>0, n_own=0`; king-zone pressure;
defended vs undefended) in the residual stream from layer 0, for both
policy and all value/Q heads. Cost at d96: 2·8·96 = 1,536 params.

### 3.4 Pack cost and integration constraints

- Params: mix growth per block = `32·heads·n_ch` weights (+bias). Pack =
  LOS6 + attack2 = 8ch → per block 32·6·8 = 1,536 (+48 bias) ×7 ≈ **+11.1k**;
  + attack-counts 1,536 ⇒ stage-1 ≈ **757k** (still < David 880k; see §4 to
  get back under 742,795).
- `norm2` in GAB normalizes over `templates+channels` jointly per head —
  mirror TinyPawn exactly (coupled normalization is part of the recipe).
- Bias applies to the 64×64 square submatrix only; think tokens get zero
  fixed-channel bias (pad as today). Both attention paths (Triton hd32 and
  SDPA hd16) consume the summed bias unchanged — cast to Q dtype as today.
- INT8: channels are *computed*, not stored; the enlarged `gab.mix.weight`
  is a `blocks.*` 2D tensor and quantizes per-row under the existing rule.
- Rust (`pawn_net.rs`): compute channels **once per forward** from the
  `(B,64)` board tokens (ray walks: 64×8×7 steps + attack matrix; trivial
  vs matmuls), reuse across all blocks with per-block coefficients.
  Loader must derive `n_fixed = mix_rows/heads − gab_templates` from tensor
  dims (the .bin carries no cfg) and keep loading legacy bins with
  `n_fixed = 0` — regression-test v2/v3/Flash bins still load and score
  bit-identically.
- Python parity gate (required before any pilot is trusted): mask tensors
  from Python vs Rust equal on random boards; mirrored-board property
  (`masks(mirror(b)) == mirror(masks(b))`); end-to-end logit parity
  Python↔Rust on a fixed checkpoint through the existing test harness.
- Training-speed gate: mask computation must cost ≤15% pos/s at batch 1024
  (measure in smoke; the indexed-assignment trick is bandwidth-bound).

## 4. Tier 2 — rel-GAB funds the pack (and more)

Our templates Linear is `16 → 4096` (65,536 + 4,096 bias = 69,632).
Relative GAB (David's): `16 → 225` (15×15 relative offsets `dr,dc ∈ [−7,7]`),
bias gathered by a static `(64,64)` rel-index table: **3,825 params,
frees 65,807.** Absolute-square bias information is still available via the
square embedding and the board-pooled GAB coefficients; David's results are
evidence rel loses little at this scale (not proof for our recipe — pilot).

Stage-1 param arithmetic (pack ≈ +12.6k incl. attack-counts):

| Combo | Change | Stage-1 params |
|---|---|---|
| S (smallest) | rel-GAB + pack, L7 mlp1.5 | **~691k** — smaller than Flash |
| M (under cap) | S + mlp 1.5→1.75 (+48,384) | ~736k — under 742,795 |
| B (biggest < David) | S + 8th block (+90,049) | ~778k — still < 880k |

Rust cost of rel-GAB: templates matmul emits 225/template; bias construction
gathers via rel table. Touches the AVX512/VNNI templates kernel
(`templates_t`/`templates_q` layouts in `pawn_net.rs`) — winner-only work,
after the pack pilots prove the channels.

## 5. Tier 3 — extensions beyond the TinyPawn menu

5.1 **King-ray pin/skewer channels (2ch, ~+2.8k mix params).** Xray-1
masks further masked to pairs where one endpoint is a king (own-king line,
opp-king line). `att` cannot express "piece between slider and king"
because the pinned piece blocks the attack edge; this channel marks the
pin line / check ray / skewer directly. ~5 lines on top of §3 machinery,
both sides. Pilot P3 only if P2 > P1.

5.2 **In-check evasion channel (1ch).** When the STM king is in check by a
slider, squares on the ray between checker and king, plus the checker
square, as a broadcast bias channel. Puzzles over-represent in-check /
forcing positions, so this may show a puzzle-metric effect larger than its
game effect — read it on both (§7 gates games too).

5.3 **Ray-mixing stem (deferred).** Pre-attention aggregation of tokens
along rays before block 0. The expensive version of §3.1; only if Tier 1
shows ray information is valuable and bias channels saturate.

## 6. Parked (second wave, not v5 scope)

- **Looped blocks + step embeddings** (TinyPawn flag, also off in David):
  fewer unique blocks × more passes. Compare at *equal compute*, not equal
  positions — a looped×2 pilot doubles train time per position.
- **Deep supervision**: policy/value heads applied at intermediate blocks
  during training only; zero inference cost. Moderate refactor of
  `model.forward`.
- **Pieces-only tokens**: skip empty squares in attention. Real inference
  speedup potential in middlegame, but a variable-length rewrite of the
  Rust forward — speed lever, not accuracy; revisit only if eval
  throughput binds Mode C.
- **Ternary/BitNet blocks**: deployment is already INT8; accuracy risk at
  our scale, no claim to chase.

## 7. Pilot plan (geometry first, distillation second)

All pilots: Flash config (d96 L7 H6 mlp1.5, `split_vh=False`), current
`train.py` loss flags (`--pol-include-negs` etc. as in `full1`), same
data slice/seed, `--compile`. Eval: Rust `puzzles_fast s1` **full-10k**
(SE ≈0.5pt at p≈0.65, n=10k; puzzles-1000 SE ≈1.5pt is too noisy for
sub-point effects — use 1000/hard263 only as secondary reads).

| Pilot | Change | Cost | Gate to proceed |
|---|---|---|---|
| A0 (control, exists) | `ab10m-h6`, 10M pos | — | 65.14% full-10k (verify flags match current recipe; rerun if not) |
| P1 | + LOS-graded 6ch, 10M | ~15–20 min | ≥ A0 +1.0pt |
| P2 | P1 + attack masks(2) + attack counts, 10M | ~15–20 min | ≥ P1 +0.5pt |
| P3 | P2 + king-ray(2ch), 10M | ~15–20 min | only if P2 > P1 |
| P4 | winner + rel-GAB swap, 10M then 40M | ~20 / ~65 min | rel ≥ absolute −0.3pt ⇒ take the 65.8k savings |

Before P1: Python flags (`--los-channels 6`, `--attack-masks`,
`--attack-counts`, all default-off for Flash/v4 parity) + Rust channel
computation + parity tests (§3.4) + pos/s smoke. Rust-first is deliberate:
screening 4 pilots in Python (legal-move puzzle eval) is slower than
implementing the masks once in Rust, which shipping requires anyway.

Full-run gates (unchanged from the external plan, endorsed): searchless
full-10k float+int8 reported separately; Mode C@400 puzzles-1000 and
hard263; SF fixed-node ladder + searchless h2h vs Flash v4 (games, not
puzzles alone — v4's tail lesson: +0.05 puzzle pts, −42±29 Elo h2h);
ms/eval 1T; exact stage-1 params. **Kill the whole direction if searchless
10k or h2h regresses even if hard263 rises.**

## 8. Stacking with distillation (training-side lever, unchanged)

Geometry (architecture) and distillation (training signal) are orthogonal:
the v5 student can be distill-trained *with* the pack. Sequencing matters
for attribution — do not stack both into the first full run.

- Distill pilot design (from external plan, endorsed with corrections):
  A hard-label control vs B distill-from-v4-pre-tail vs C distill-from-
  v4-tail (soft policy over legal moves + WDL + action-Q), same 40–60M
  slice. Pre-tail vs tail is the key question: puzzle-tied, but pre-tail
  held up in games (teacher game strength is what transfers).
- **Correction to the external plan:** no distillation path exists in
  `train.py`/`loss.py` today (hard labels only). The gating work is
  teacher-label generation: legal-move enumeration for KL targets is the
  expensive substrate step in Python. Cheapest robust route: precompute
  top-k (k=8–16) teacher labels with a batched GPU teacher forward over
  shard boards (boards already stored; legal top-k via factorized
  pq·pk logits), decontaminated by the existing canonical exclusion.
  Pilot-slice labels generated once, reused across B/C/D variants.
- If distill pilot B does not beat control A by ≥+0.8pt at pilot scale,
  debug temperature/label format before scaling (external plan's kill
  criterion, endorsed). If the full run lands <76% searchless, say David
  still leads searchless; the Mode C + speed + smaller-size story remains
  ours (David has no search at all).

## 9. Risks and honest unknowns

- LOS/xray gain at our recipe is **unmeasured**; GAB's board-pooled bias
  may already capture the coarse part. The pack's value is the pair-specific
  blocker information pooled features structurally cannot carry — but only
  the pilot (§7) decides. Everything here is cheap to falsify (~1 h GPU).
- Attack counts could interact with mirror augmentation or INT8 mix
  quantization unexpectedly — parity + int8-drop gates catch both.
- Rel-GAB may cost absolute-square bias (center control, king zones) that
  square embeddings only partly replace. P4 is gated at −0.3pt tolerance
  precisely because the 65.8k saving is worth a small loss.
- Puzzle metrics saturate at the top (v2 978 / v4 981–983 /1000 @400 Mode C)
  and decouple from game strength (Flash: hard263 92 vs v3 25, yet −89±43
  Elo equal-clock). No architecture change ships on puzzles alone.

## 10. Sources

- TinyPawn HF card + David config: https://huggingface.co/xaviertardy/tinypawn
- TinyPawn code (model flags, LOS/xray/attack implementations, GAB):
  https://github.com/Xtardy/tinypawn (`train/model.py`, `docs/ARCHITECTURE.md`)
- Lily Flash provenance + param counts: `nets/lily_v4_flash.bin.provenance.txt`,
  `docs/v4-flashlite-2026-12-13.md` (10M A/B control 65.14%, full-run log refs)
- v4-large gates (81.69/81.64, Mode C 981/983, hard263 116, h2h tail/pre-tail):
  `docs/v4-readiness-2026-12-14.md` + run artifacts under
  `/mnt/games/lily_v4flash/runs/{v4-main1,v4-main1-tail}/`
- External v5 plan (2026-12-15, user-supplied): distillation-first lever
  ranking, pilot-then-full-run structure, kill criteria — adopted in §7–8
  with the two corrections in §2.

## 11. Addendum: external survey — SF, Lc0, KataGo, GM cognition (2026-12-15)

Follow-up survey for "instinct" features: things a searchless tiny net
cannot calculate but can be *told* exactly, cheaply. Design rule that
emerged: **compute new features inside `forward` from board tokens**
(stencils, rays, king offsets — no shard regeneration), except features
already stored in every shard record (the aux masks + halfmove bucket).

### 11.1 Stockfish NNUE (SFNNv10–v20) — the idea is validated at the top

- **HalfKA king buckets** (`HalfKAv2_hm`, core since 2020; `K32Q2`/`K32H3`
  in v18/v19): features are indexed by *own king square* (32 buckets after
  horizontal mirroring), i.e. everything is king-relative. Our square
  embedding is absolute — the net must re-learn every pattern for all 64
  king positions. → candidate I4 below.
- **FullThreats** (SFNNv10, Nov 2025; retained through SFNNv20): input
  features are *typed attack pairs* — (attacker type+color, attacked
  type+color, from-square, to-square) for every pseudo-legal attack, with
  redundancy dedup (e.g. rook-attacks-queen ⇒ queen-attacks-rook dropped).
  This is our attack-mask channel (§3.2) made *typed*. Stockfish-scale
  evidence: typed pairs beat untyped in their ablation-driven development.
  → candidate I3 (typed/grouped attack channels) if plain att (§3.2) works.
- **SFNNv14 "opposed-pawn features"** added to FullThreats; **SFNNv20**
  adds pawn-layout (`PP_3Wide`) layer-stack selection and phase/material
  routing. Pawn-structure features arrived *late*, after the net saturated
  on piece features — i.e. passed/opposed pawn status is exactly the kind
  of fact a small net struggles to derive from piece tokens alone.
  → candidate I5.
- Queen-presence buckets (v18): material-composition conditioning of
  feature interpretation. Our GAB mix is board-conditioned already; the
  cheap analog is material-count scalars in the input (skip unless pilots
  suggest phase confusion).

### 11.2 Lc0 — input-localization and target lessons

- 112 planes = 8 history boards × 12 piece planes + aux planes. Two aux
  choices worth copying: **castling localized to the rook squares**
  (newer formats mark the actual rook squares holding rights, vs our
  global castle embedding broadcast to all 64 tokens) → candidate I7
  (zero params); **hectoplies plane** (halfmove clock ÷100 as a scalar
  plane) → our `hm_bucket` aux[2] already exists in shards, **but measured
  degenerate**: HF shards are ~100% bucket 0 (mean 0.0/20k sampled; AV and
  puzzles ≈0.02–0.03; only selfplay carries signal, mean 0.2). Rule50
  input is data-blocked on the static shards — deprioritized unless shards
  are regenerated with real clocks.
- Repetition-count planes are global scalars in Lc0; ours must stay
  stateless (Mode C owns repetition in search). Skip.
- Canonicalization transforms (flip/mirror chosen by castling rights) +
  history-stop-early: we already stm-canonicalize and mirror-augment
  (conservatively, castle/ep-free only). No change.
- **Policy targets are MCTS visit fractions**, value targets are
  search+outcome WDL, plus an MLH (moves-left) head. Our SF-MultiPV labels
  are the supervised analog of visit targets. A *Mode C visit* distillation
  variant (§8) is the Lc0-faithful version — costed there, phase-2.

### 11.3 KataGo — decompose the target, localize credit

- Auxiliary **ownership + score-belief** heads: ablation in *Accelerating
  Self-Play Learning in Go* (Wu et al.) prices them at **1.65× learning
  efficiency** (and game-specific features 1.55×, global pooling removal
  1.60×). The stated mechanism: predicting sub-events of the outcome
  localizes gradient credit assignment ("which region was mispredicted")
  instead of guessing from a binary result.
- Our `aux_sq` head is already this pattern (per-square BCE on 4 tactical
  bitboards). The v5 strengthening is to feed those bitboards as **inputs**
  (I1), making the sub-events usable rather than merely predicted.
- Short-term value heads (λ-averaged future values at ~6/16/50-ply horizons)
  are the Go analog of multi-horizon value targets; our shards have no
  horizon labels (SF cp now + game WDL blended). Phase-2 distill variant.
- KataGo explicitly *augments* symmetries but refuses to hard-enforce
  equivariance (constraint worsens optimization). We already mirror-augment
  without constraining — keep it that way; do not tie weights by symmetry.

### 11.4 Human GM cognition — recognition first, candidates from patterns

- De Groot (1946), Gobet & Simon (1996, Kasparov simul at ~30 s/move loses
  only slightly vs tournament conditions), Connors (2011 replication):
  **expert skill is predominantly recognition, not look-ahead breadth.**
  GMs and weaker masters examine a similar *number* of candidate moves
  (~2–4); what differs is the candidate quality and evaluation, driven by
  a pattern library.
- Template theory (Gobet & Simon): chunks evolve into templates — a core
  pattern plus *slots* for variable piece/feature values — accessed through
  a perceptual discrimination net testing simple features, and linked to
  candidate moves, plans and tactical motifs (pins, batteries, weak squares).
- Translation for a searchless net: it *is* a recognition machine; there is
  no search to compensate. Precomputed perceptual features (attack maps,
  pins, checking squares, king-relative offsets, pawn structure) play the
  role of the discrimination-net tests and template slots — exact answers
  to questions 7×d96 layers would otherwise spend capacity approximating.
  "Instincts" to encode are precisely the GM's forcing-move reflexes:
  checks/captures/threats first (candidate generation), capture-vs-trap
  discrimination (SEE/de Fendedness), king safety (escape squares, pawn
  shield), passed-pawn ambition.
- Known failure analog: the Einstellung (set) effect — a familiar pattern
  fixates attention and blocks the better move (Bilalic et al.). Our search
  already fights the net-side version (prior starvation mitigations in
  Mode C); no new feature here, noted to avoid over-teaching priors (§11.5 I9
  is gated on games for this reason).

### 11.5 Instinct pack — ranked candidates beyond §3–5

Measured data status (20k-row samples from all four shard sources,
2026-12-15): aux masks populated everywhere — `gives_check` nonzero in
46–70% of rows, `pinned` 14–27%, `unsafe_check` 37–64%, `escape` ~100%.
`hm_bucket` degenerate on static shards (above). `rep_state` nonzero only
in selfplay.

| # | Candidate | Source | Params | Data/eng status | Rust inference cost |
|---|---|---|---|---|---|
| I1 | **Aux masks as inputs**: embed the 4 stored bitboards per square (`gives_check` = squares with a checking legal move; `unsafe_check` = checking-from squares whose landing square is attacked after; `pinned` = absolute pins, both colors; `escape` = safe king-flight squares, both kings). Note asymmetry: first pair is STM-relative, second both-colors absolute. | ours (prep already computes); KataGo decomposition logic | ~768 (4×Embedding(2,d)) | **zero data work** — masks in every record; Python: pass `masks_u8` into forward (already unpacked for aux loss); mirror aug already flips them | recompute at encode time via refactored prep helpers from cozy Board (legal-move plays for gives/unsafe_check — measure; gate ≤10% eval-time overhead). `pinned`/`escape` are bitboard-cheap |
| I4 | **King-relative offsets**: per square, factorized (Δrank, Δfile) embeddings to own king and to opp king (15+15 per king) | SF HalfKA king buckets; GM king-safety | ~5,760 (4×15×d) | in-forward from tokens (argmax king codes); mirror-safe (recomputed post-mirror) | trivial (find kings in token array) |
| I2 | **Tiered attack counts**: attacker-class counts (P/N/B/R/Q × own/opp = 10 channels, clamped) projected at input, replacing/augmenting plain counts (§3.3) | SF FullThreats typing; GM exchange instinct ("capture or trap") | ~1,056 (Linear 10→d) | needs att matrix from §3.2 (same machinery) | rides attack-matrix compute |
| I5 | **Passed-pawn flags**: own/opp pawn with no enemy pawn ahead on same+adjacent files (canonical "up"); optionally isolated-pawn flag | SFNNv14 opposed pawns, v20 pawn layout | ~384–768 (binary embeddings) | in-forward via cumsum over pawn grids; no shard change | trivial loops over tokens |
| I7 | **Castling localized**: apply castle embedding only at king/rook squares holding rights (rook squares per right), not broadcast to all tokens | Lc0 castling planes | 0 (same table, selective add) | in-forward from boards+castle aux | selective add in token loop, trivial |
| I3 | **Typed attack channels**: §3.2 split by attacker class (6ch) | SF FullThreats | ~+8k mix (7 blocks) | rides §3.2 machinery | rides attack-matrix compute |
| I9 | **Forcing-move search prior** (no retrain): env-gated Mode C prior modulation by move class at expansion (capture/check computed Rust-side from Board) | GM candidate generation | 0 | Rust-only experiment on existing Flash net; gate on matches, never puzzles (Einstellung risk: double-counting policy) | per-expansion flags, ~free |
| I8 | **SEE-at-gather**: static-exchange value per legal move as additive policy/Q term | SF search core; GM capture-vs-trap | ~0 (1–2 learned weights) | **phase-2**: needs legal-move + SEE substrate (Rust distill-label generation); Python-batch SEE is the blocker | cheap in Rust (board present) |
| — | Rule50/halfmove input | Lc0 hectoplies | — | **blocked**: hm_bucket ≈ constant 0 on static shards (measured) | — |

### 11.6 Revised pilot order (instincts interleaved with §7)

I1 is the cheapest experiment in the whole plan (data ready, ~15 min @10M)
and I4 needs no mask machinery — run both first, in parallel with the
§3.4 Rust mask work:

1. **I1** @10M vs A0 — masks-as-inputs. Gate ≥ +1.0pt.
2. **I4** @10M vs A0 — king-relative offsets. Independent, can stack.
3. **P1/P2** (§7) — LOS-graded, then +attack channels; **I2** replaces
   plain attack counts in P2 if P1 shows the att matrix earns its compute.
4. **I5** flags on the winner; **I7** as a zero-param micro-pilot whenever
   a slot is free; **I9** env-gated on Flash any time (no training).
5. **P4** rel-GAB (§4) on the accumulated winner.

Everything else unchanged: Rust parity gates, full-10k reads, games-based
full-run selection, kill criteria (§7). The instinct pack and the geometry
pack are the same bet from two directions — SF (FullThreats + king buckets),
KataGo (aux decomposition), Lc0 (localized aux planes), and GM cognition
(recognition-dominant templates) all point at *exact tactical perception*
as the thing small nets cannot afford to re-derive.

## 12. Will it actually work here? Probes, interactions, removals (2026-12-15)

Probe evidence first (executed; script `training/probe_tactical.py`):
linear probes on frozen tokens, 16,384 HF-shard rows, per-square targets.
Flash = `full1-tail/ema_final.pt`, v4 = `v4-main1-tail/ema_final.pt`.

| target (prevalence/sq) | Flash L0in → blk1 → final (lin) | v4-large L0in → blk1 → final (lin) |
|---|---|---|
| gives_check (0.9%) | .988 → .981 → .986 | .989 → .990 → .981 |
| unsafe_check (0.7%) | .987 → .991 → .985 | .990 → .993 → .978 |
| pinned (0.3%) | .829 → .939 → .798 | .905 → .977 → .835 |
| escape (8.1%) | .840 → .983 → .896 | .842 → .994 → .890 |
| opp_attacks_sq (47%) | .806 → .981 → .956 | .806 → .995 → .942 |
| own_attacks_sq (47%) | .811 → .988 → .940 | .812 → .995 → .949 |
| passed_own_pawn (2.9%) | .991 → .992 → .970 | .990 → .994 → .957 |

MLP probes on Flash *final* tokens: pinned .991 (occupied-only .978),
opp_attacks .997, gives_check .995 (occupied-only .983).

**Reading:** at both scales the backbone computes the tactical facts
essentially exactly by block 1–2, and retains them at the final layer in
nonlinear form. The linear-probe drop at the final layer is an encoding
rotation for the heads, not information loss. Consequences:

1. Input/bias injection is **not new knowledge** for this architecture
   (unlike NNUE, whose single FT layer genuinely cannot derive attack
   pairs — the SF FullThreats result does not transfer quantitatively).
   Expected mechanisms of any gain: (a) sample efficiency — gains at 10M
   pilots will *overstate* 150M gains; (b) capacity freed in early blocks;
   (c) linear persistence to the shallow heads (pq/pk are linear maps;
   pinned is only .64 linear-AUC among occupied squares at the final layer
   despite .98 MLP-AUC).
2. Decision pilots must run at **40M+** with a same-scale control; a 10M
   win is a screening signal only.
3. Bigger net ⇒ smaller expected gain (v4 block-1 probes ≥ Flash everywhere).
   Features are a *student-size* lever. Distillation across architectures
   is legal (teacher need not share the student's features), so featureless
   v4-large can teach a featured Flash student.

### 12.1 Architecture fit — where each feature belongs

- **Pair facts → attention bias** (LOS/xray/attack/king-ray). Blockers and
  attack relations are (i,j) facts; input embeddings are per-square and
  cannot express them except through the rank-32 `pq·pk` head. Conversely
  square facts in the bias would waste the 64×64 structure.
- **Square facts → input embeddings** (masks, attack counts, passed-pawn,
  king-relative offsets). Added to the residual stream; early blocks can
  still transform them (probe: L0in linear decodability is already high for
  gives_check/passed — those facts are mostly piece+square determined).
- **Global facts → think tokens** (phase/material/rule50): value reads the
  mean of think tokens; broadcasting globals to all 64 squares dilutes.
- **Zero-init gating for every injection** (embedding tables initialized
  at/near zero, TinyPawn looped-model `inj_scale` pattern): the pilot model
  starts identical to control; gradients decide usage. This makes features
  safe-by-construction and attributes gains cleanly. Non-zero random init
  of count embeddings at d96 scale can swamp piece identity early in
  training — a real harm path for §3.3-style plain counts.
- **GAB coefficient bottleneck:** mix predicts `heads×(16+n_ch)` coeffs
  from a 32-dim `z`. At n_ch=8 (Tier-1 pack) that's 144 outputs from 32
  dims per block — workable; at n_ch≥20 (typed attack + king-ray + …) coeff
  prediction noise grows and `norm2` (over templates+channels jointly)
  dilutes learned-template coefficients. Alternative for fixed channels:
  **static per-head scalars** (board-independent, `n_ch×heads` params per
  block, no mix involvement) — one pilot cell to compare board-dependent
  (TinyPawn) vs static.
- **Attention paths:** bias addition is path-identical for Triton (hd32,
  v4/H3) and SDPA (hd16, Flash H6; compiled training hides its cost).
  Mask computation is once per forward, einsum per block. Gate: ≤15%
  pos/s training overhead, ≤10% Rust eval overhead (legal-move plays for
  `gives_check`/`unsafe_check` recompute is the only non-trivial cost;
  pinned/escape/attack/LOS are bitboard/token-cheap).
- **Rank-32 pair bottleneck:** `pq·pk` and `aq·ak` are rank-32 bilinear
  forms. Even perfect pair bias in the backbone must pass pair decisions
  through a 32-dim dot product at the head. `policy_dim` 32→48 costs
  ~3k params (Flash) — a removal/expansion ablation candidate (§12.3),
  orthogonal to features.

### 12.2 Flash vs full model

| | Flash (d96 L7 H6 hd16) | v4-large (d192 L8 H6 hd32) |
|---|---|---|
| Probe headroom (blk1→final lin) | larger (pinned .94→.80) | smaller (.98→.84) |
| Expected feature gain @equal data | moderate | small |
| 40M pilot cost | ~65 min | ~1.7 h (6.6k pos/s) |
| GAB templates share | 69,632 = 9.4% (rel-GAB matters) | 2.5% (rel-GAB minor) |
| Mask recompute overhead in Rust | ~fixed µs vs 0.52 ms eval — gate ≤10% | same µs vs 1.26 ms — negligible |
| Role in v5 | **the product** — pilot here | teacher (featureless OK); one confirmation pilot only if a future full run is planned |

### 12.3 Interactions: merge, duplicate, oppose

**Merge (shared machinery, complementary homes — stack freely):**
LOS + attack + king-ray channels (one rays/attack computation feeds all);
attack counts derived free once the attack matrix exists; masks-as-inputs
(square home) + LOS/attack bias (pair home) — same board, different
questions, no duplication.

**Duplicate (same fact, two channels — factorial-test, don't stack blind):**
pinned-as-input (I1) vs king-ray bias channel (§5.1): same pin fact at
square and pair level — plausible complement, plausible redundancy.
`gives_check` mask (I1) vs in-check evasion channel (§5.2): related but
different players' perspective; evasion channel is about the *defender*.
Absolute square embedding vs king-relative offsets (I4): overlapping
position codes — cell {square only} × {king-rel only} × {both} required;
"both" may just slow learning (double-described position).

**Oppose / mutual harm (design around):**
- **Masks-as-inputs ⇒ aux_sq loss becomes trivial.** The aux head can copy
  the input bit; its gradient vanishes and the 0.08-weight aux term turns
  into dead compute + a false sense of supervision. I1 pilots *must* be
  2×2 {masks-in × aux-loss on/off}; expect aux-off ≥ aux-on when masks are in.
- **Many fixed channels vs norm2 + 32-dim mix bottleneck** (§12.1): cap
  Tier-1 at 8 channels until the static-scalar variant is compared.
- **Count embeddings at random init** can dominate piece embeddings early
  (counts take ~half the squares' signal). Zero-init gating (§12.1) removes
  this failure mode by construction.
- **Hard attention restriction** (masking out non-LOS pairs) would fight
  GAB's learned global bias and think-token communication — soft additive
  bias only, as designed.
- **Puzzle-metric traps:** forcing-move features (I9, evasion channel) can
  raise puzzle accuracy while degrading game play (prior overconfidence →
  Mode C smart-pruning interactions). Games gates (§7) already cover this;
  I9 additionally gates on h2h only.

### 12.4 Remove / tune-down candidates (things possibly confusing the model now)

Cheap train-only ablations (no inference change), each one 10M cell:
- `aux_sq` loss when masks are inputs (above); also `aux_w` 0.08→0.01
  schedule without masks-in (is the current aux weight pulling capacity?).
- `rep_q/rep_k` reply aux (`w_reply=0.15`, 6,208 train params): helps or
  steals? Ablate off.
- Castle broadcast → localized (I7, zero params, already queued).
- Square embedding (6,144) under king-rel factorial (§12.3).
- Absolute GAB templates under LOS channels: once exact geometry channels
  exist, learned absolute templates may be the redundant component —
  rel-GAB swap (P4) becomes *more* attractive stacked, not less.
- `policy_dim/q_dim` 32→48 widening (+~3k): tests the rank bottleneck (§12.1).
- `v2` scalar head: dead at inference when `v_wdl` present (Rust overrides
  wp), trained at weight 0.5 — 65 params, negligible; leave.
- EP embedding: ep≠∅ in only 0.2% of sampled rows — table is mostly
  undertrained; harmless, leave.

### 12.5 Data audit per feature (measured where noted)

| Feature | Source | Coverage | Mirror | Rust inference |
|---|---|---|---|---|
| aux masks (I1) | stored in every record (rec[64..96]) | all 4 sources; nonzero 14–100% by mask | loss mirror flips masks ✓ | recompute from Board at encode (prep helpers) |
| LOS/xray/attack/kings (Tier1/3) | computed in-forward from tokens | boards everywhere ✓ | recomputed post-mirror ✓ | token loops in forward |
| attack counts / tiered (I2) | from attack matrix in-forward | ✓ | ✓ | ✓ |
| king-relative (I4), passed pawn (I5), castle-local (I7) | in-forward from tokens/aux | castle≠0 in 41% sampled rows | ✓ recomputed | ✓ trivial |
| halfmove/rule50 | aux[2] stored | **degenerate ≈0 static shards** | n/a | board clock ✓ but data-blocked |
| SEE (I8) | not stored; needs legal-move gen | — | — | Rust-only; phase-2 distill substrate |

### 12.6 Revised experimental design

- **Stage A (10M screening, ~15 min/cell):** I1 × {aux on, aux off};
  I4 {square, king-rel, both}; static-vs-board-dependent channel coeffs
  on P1 if P1 screens positive. Treat wins as provisional (sample-efficiency
  inflation, §12 preamble).
- **Stage B (40M decision):** control @40M (does not exist — run it,
  ~65 min) vs stacked winner. Gate: ≥+0.8pt full-10k *and* no Mode C /
  games regression. This is the first result allowed to influence the
  full-run recipe.
- **Stage C:** rel-GAB swap on the Stage-B winner; policy_dim widening
  cell; one dim192 confirmation pilot *only* if a successor full run is
  actually planned (teacher-side features otherwise unnecessary).
- Zero-init gating on all injections (§12.1) in every cell, so each pilot
  differs from control by one gated pathway.

## 13. Previously parked variants revisited: think-concat + layer-0 threats

Both were specified in earlier sessions (`v4-readiness-2026-12-14.md` §
"Still off in the base recipe", `v4-flashlite-2026-12-13.md` §4,
`v4-3300-research-and-blueprint.md` B1) and **not** counted in §11–12 of
this doc. Corrected here.

### 13.1 Layer-0 pin-aware threat inputs — counted, but adopt the original definitions

Original lean set (readiness §2): **pin-masked attacker/defender counts**,
**hanging** (own piece attacked more than defended — count comparison, no
SEE), **Chebyshev≤2 king-zone flags for both kings**. Explicitly *not*
pawn-structure flags in v5a. Rationale stated then and confirmed by §12
probes: transformer can learn rays; the win is *depth saved*, largest for
long-range pins and the king ring. Original implementation plan: single
source of truth in Rust prep (`prep_v2.rs` already computes `pinned_both` /
`king_zone_escape` into every record; extend for counts, augment shards
once or REC v3, reuse same functions in inference `encode_board`), parity
gate on battery / EP-pin / Chess960 cases before training.

Mapping to this doc's candidates: I1 (stored masks as inputs) covers
pinned + escape ⊂ king-zone; I2 (tiered counts) is the counts item but
*unmasked* — adopt **pin-masked counts** (attackers in the pinned mask do
not count; definition to freeze before the pilot, EP/battery cases in the
parity gate); hanging is then a derived comparison the count embeddings
can represent (or an explicit flag, §5/I5-style). King-zone Cheb≤2 flags
broader than `escape`: add zone-membership binary embeddings for own-king
and opp-king (2×~192 params) to the I5 cell. `gives_check`/`unsafe_check`
as inputs (§11 I1) go beyond the original lean set — free from stored
masks, keep, but they are the reason I1 is not *identical* to layer-0
threats.

Implementation-route decision: original = Rust-prep single source +
shard augmentation (offline pass over 151M rows, bitboard-cheap, no SF
relabeling; hours-scale parallel) vs §12's in-forward GPU compute (pilot
fastest; third copy of the logic to keep in parity). Recommendation stands:
pilot in-forward behind parity tests; if a feature ships, prefer the
Rust-prep single source for the *stored-mask* features (already true for
I1) and keep in-forward only where parity tests are cheap (tokens→counts).

### 13.2 Think-concat — not counted; add as value-head ablation

Current: `xn_th = xn[:,64:].mean(1)` → shared `v1: d→64` → scalar/WDL/err/
SF-bins heads. Motivation (v3 neuron audit, fnd-a9761ea06fcf): think
tokens specialize (t2 reads danger at 0.556 where t0 reads 0.979 on the
same child) and **mean pooling dilutes the wary token**. Readiness design:
concat 4 think tokens → per-head `Linear(4d→64)` for scalar/WDL/err via
the (already Rust-supported) `split_vh` plumbing, no hard-wired register
specialization (supersedes blueprint B1's "role-specialized registers").
Evidence against a big effect: frozen-feature pooling probe in classft1
(fnd-5dbe3260fbe5) was negligible (concat MSE 0.0059 vs mean 0.0063) —
but that probes retrained heads on frozen v3 features for one blindspot
pattern, not a from-scratch training ablation. Readiness gate was a 10M
dim192 ablation + Rust dump parity; for the Flash student use dim96.

Costs: shared-concat variant (concat into existing shared `v1`):
Flash `v1` 96×64 → 384×64 = **+18,368 params**; v4-large +36,864.
Per-head variant (3 projections): Flash ≈ +67k over current — needs
rel-GAB savings (§4) to stay under David. Rust: pooled-vector construction
(mean → concat copy) + loader must accept `[64, 4·dim]` projection shapes
(loud shape-validation failure until updated — the readiness note's point).
Interaction with §12: concat is the value-side analog of the linear-readout
gap — it gives WDL/err/SF-bins heads per-token linear access instead of a
mean. Independent of the feature pack (different pathway: pooling, not
inputs); stackable, test as its own cell.

### 13.3 Updated pilot queue (additions only)

- **T1** shared think-concat @10M dim96 vs A0 (screen), then @40M if
  positive. Per-head variant only if shared shows signal.
- **I2′** pin-masked tiered counts (replaces plain counts in P2) +
  king-zone Cheb≤2 membership embeddings added to the I5 cell.
- Everything in §12.6 otherwise unchanged. Layer-0 threats as originally
  scoped = I1 + I2′ + king-zone flags + hanging derivation — i.e. the
  instinct pack *is* the layer-0 threats program, plus gives/unsafe-check
  inputs and the §3 geometry channels; think-concat is the one genuinely
  separate item recovered here.

## 14. External review adjudication (2026-12-15)

Review by a second model, adjudicated point-by-point against measured
local numbers. Verdicts: **accept** / **partial** / **reject**, with the
doc/pilot changes each causes.

### 14.1 Probe class-imbalance — reviewer right; corrected numbers executed

Eligible-squares-only linear AUC/AP (Flash, cache from §12 probes;
eligible = own pieces for gives/unsafe_check, occupied for pinned, own
pawns for passed, king-adjacent empties for escape):

| target (eligible prev) | L0in AUC/AP | block1 AUC/AP | final AUC/AP |
|---|---|---|---|
| gives_check (5.6%) | .922/.443 | .940/.538 | .931/.393 |
| unsafe_check (4.3%) | .930/.474 | .909/.362 | .917/.296 |
| pinned (0.7%) | .464/.006 | .878/.157 | .621/.014 |
| escape (77.5%) | .643/.858 | .709/.851 | .778/.921 |
| opp_attacks (47%) | .807/.789 | .982/.982 | .956/.957 |
| passed_own_pawn (37%) | .828/.725 | .841/.727 | .751/.625 |

Revised reading (supersedes §12 preamble's "essentially exactly"):
attacks and gives_check are genuinely computed by block 1. **Pinned,
escape, and passed-pawn have real headroom**: block-1 eligible AUC is
.878/.709/.841, and passed-pawn at L0in (.828) is barely improved by
block 1 (.841) — the net mostly rides the piece+rank prior. Pinned's
final-layer linear readout is genuinely weak (.621, AP 2× base) despite
MLP .978. This *strengthens* the case for I1/I5/king-zone specifically,
and for the attention-skip (§14.2 S1) which targets exactly the
linear-readout gap. All-squares AUCs in §12 should be read as inflated;
layer *comparisons* survive.

### 14.2 Pushbacks

1. **Probe mirage — ACCEPT** (above). §12 numbers corrected by this table;
   pilot gates unchanged (40M decision).
2. **David gap decomposition — ACCEPT.** Geometry prior +0.8–1.5pt at full
   scale (→ ~75.5–76.2% alone); distillation + unique boards carry the
   rest. Already the §1/§9 framing; §12.6 Stage-B gate (+0.8pt @40M) is
   calibrated to this.
3. **Drop ch4–5; decouple norm2 — ACCEPT.** Default pack = LOS ch0–3 +
   att/attᵀ = 6 channels; n≥2 channels become an optional add-on cell
   only. Fixed-channel coefficients get a decoupled variant (separate
   norm, or unconstrained zero-init linear from `z`) tested against the
   coupled TinyPawn design in the same pilot slot.
4. **Rust tax on gives_check recompute — PARTIAL.** Measure first: gate is
   ≤10% eval overhead using the *existing* prep helpers (single source,
   §13.1). The suggested bitboard ray-intersection shortcut is incomplete
   as stated — discovered checks (moved piece uncovers a slider) and
   knight/pawn check-givers are not king-ray intersections; a correct
   bitboard version must reproduce the prep definition exactly and keep
   parity. Optimize only if the measurement demands it.
   **Combo arithmetic — ACCEPT with exact numbers:** rel-GAB frees 65,807;
   8 blocks at mlp1.25 (hid120, block = 83,137) → 46,646 non-block +
   665,096 blocks + 9,504 (6ch mix growth ×8) + ~2.5k feature embeddings
   ≈ **724k**, under the 742,795 cap with ~19k spare (mlp1.33 lands
   ~742k — too tight once embeddings count). Depth-via-8-blocks is
   affordable under cap; whether depth beats width is a pilot cell (§14.3),
   not an assumption.

### 14.3 Suggestions

- **S1 Attention-to-policy skip — ACCEPT (new pilot T2, high priority).**
  Last block's pre-softmax logits `(H,64,64)` (QK + GAB bias incl. any
  LOS/att channels) weighted per-head (zero-init, 6 params policy + 6 Q;
  24 for last-2-blocks variant as a cell) added to pq·pk policy logits
  and aq·ak Q logits. Directly bypasses the rank-32 bottleneck (§12.1)
  and the final-layer linear-readout gap (§14.1). Python cost: last block
  needs explicit QK^T+bias (SDPA/Triton don't expose logits) — one block
  of manual attention, measure pos/s. Rust cost: scores already
  materialize per-row in `attn_head_*` scratch before in-place softmax
  (`pawn_net.rs:1893+`); accumulate `w_h·scores` into a (64,64) buffer
  for tapped blocks, attach to the forward output for the legal/Q gather.
  Feasible, moderate plumbing, zero-init safe.
- **S2 LVA / en-prise flags — ACCEPT as I2b, merged into the counts cell.**
  Min-attacker-class per square from the att matrix (masked-min over
  attackers, pin-masked per §13.1) + `attacked_by_lesser` /
  `undefended_attacked` × both colors, zero-init embeddings (~0.4–0.8k).
  Correction to the claim: this is *not* ~90% of SEE (no recapture chain);
  it captures hanging + lesser-attacker facts. It overlaps tiered counts
  (counts-by-class ⊃ LVA implicitly) — pilot cell is {counts} vs
  {counts+LVA flags} vs {LVA flags only}, not a blind stack.
- **S3 Mode-C shallow-search distillation — PARTIAL, pilot-gated.**
  Direction accepted (search-backed labels on a mined sharp subset is our
  structural advantage over TinyPawn); reviewer's throughput is optimistic
  against measured numbers: sustained T4 = 7,126 evals/s (8-thread
  heat-soaks; §AGENTS) → 16-node ≈ 445 boards/s → 10M boards ≈ 6.2 h
  (32-node ≈ 12.5 h), not ~4 h. Bigger concern is label quality: at
  16 nodes over ~35 legal root moves the visit distribution is
  noise-dominated. Required pilot before any overnight run: same mined
  slice (e.g. 2M boards from the labeling pass), labels = {v4-large
  forward} vs {ModeC@32 visits+Q} vs {forward + search-relabel only where
  they disagree}, distill pilots at equal student compute. Base pass cost
  check: 250M forward-only boards at batch 2048 — measure pos/s first
  (training does 6.6k/s *with* backward; forward-only should be several×
  that; "couple of hours" is plausible but unmeasured). Needs a Rust
  label-dump tool (root visits/Q at fixed nodes over a board list) —
  moderate eng, reuse `fast_search`. Decontamination per §2 applies to the
  Lichess substrate.
- **S4 Single-block loop (B3 twice) — ACCEPT as Stage-C cell, ranked below
  the funded distinct 8th block.** +192 params (2-step embedding), +14%
  compute (0.52→0.59 ms). But rel-GAB already funds a *distinct* 8th
  block under cap (§14.2.4); a looped block is the fallback if params are
  needed for width instead. Cells: (a) 8 distinct mlp1.25 rel-GAB,
  (b) 7 mlp1.5 rel-GAB + B3 loop. David ships no looping (unique=layers).
- **S5 H=4 hd24 after LOS — PARTIAL, one cell.** Corrections: hd24 does
  **not** take the Triton path (requires hd==32, `model.py` Block) —
  training falls back to compiled SDPA (Flash H6-hd16 precedent: 11.1k
  pos/s compiled, acceptable); Rust QK flops are head-split-invariant
  (only bias traffic drops ~33%, mix saves ~7–10k params, not a speed
  lever). The capacity question (4 wider heads + exact geometry vs 6
  heads that had to self-learn rays) is legitimate and cheap: one @40M
  cell after the pack lands.

### 14.4 Updated pilot queue

- **Stage A (10M screening):** T1 think-concat (shared), **T2 attn-skip**,
  I1 masks×{aux on/off}, I4 king-relative {square/king-rel/both}.
  (T2 joins T1 as first-class: both target head bottlenecks, zero data work.)
- **Stage B (40M decision):** control@40M vs stacked winner; pack cell =
  LOS4+att2 with {coupled norm2 vs decoupled coeffs}; counts cell =
  {pin-masked tiered counts} × {±LVA flags}; passed-pawn + king-zone cell.
- **Stage C:** rel-GAB depth cells (a) 8-block mlp1.25 / (b) B3-loop;
  H=4 cell; policy_dim cell.
- **Distill track (parallel):** forward-labels pilot B/C (§8) first;
  search-label variant gated on the §14.3-S3 equal-compute pilot.
  Geometry expectations reset per §14.2.2: pack alone landing ~75.5–76.2%
  is success, not failure — distillation is the remaining gap.

## 15. Review round 2 — pilot-metric corrections (2026-12-15)

Second external review; all three catches accepted and baked into the
pilot specs. Verified against `loss.py`/`model.py` where noted.

### 15.1 T1 (think-concat) must not be screened on searchless policy

Verified: think-concat changes only the pooled vector feeding
`v1 → {scalar val, v_sf_bins, v_wdl, err, mlh}` (+ Q through the
`v_sf_bins` anchor). The policy path (`pq/pk` on square tokens) is
untouched except via trunk gradients, so `puzzles_fast s1` (pure policy
argmax) can false-negative a real value-side win. **T1 screening metrics:**
held-out `val_vsf` + `val_vwdl` from the standard eval block (primary),
with the `err` loss added to `evaluate()` output as part of the T1 pilot
implementation (it is computed per training batch — `loss` metrics
`"err"` — but not currently in the eval log line or `run_sum`), then a
ModeC@400 puzzles-1000/hard263 check if value metrics move (err_hat feeds
`err_cpuct_scale=0.5` by default; SF-bins anchor feeds Q). `s1` reported
as sanity only. Same caution applies to any future value-pooling variant.

### 15.2 T2 (attention-skip) implementation details

- **Tap A and Aᵀ:** per tapped block, weights = fwd×{policy,Q} +
  rev×{policy,Q} per head = 4·H = 24 params (H=6). Attention direction is
  not symmetric (a head may naturally flow to→from); the transposed tap
  costs one extra weighted add of the same buffer — in Rust the same
  scores loop scatter-adds `w_rev[h]·score[i,j]` into `[j,i]`.
  Python: `w_f·A + w_r·Aᵀ` per head-set, both zero-init.
- **Row-centering (adopted over the reviewer's monitor-only suggestion):**
  attention logits are invariant to per-row constants `c[i]` (softmax over
  keys), but the global (from,to) policy softmax is not — raw taps inject
  uncontrolled row offsets scaled by QK/bias magnitudes. Center each
  tapped head's logits over the 64 square keys (`A − mean_j A`) before
  the weighted add: removes the nuisance exactly, keeps pair structure.
  The uncentered "urgency prior" variant is noted as an ablation only if
  centered T2 wins. Smoke gate: first-500-step loss curve smoothness vs
  control (grad-norm spikes = reject uncentered, keep centered).

### 15.3 I1 Plan B: pinned+escape subset if Rust latency bites

Evidence (eligible probes, §14.1): `gives_check` is already .922 AUC at
L0in and `unsafe_check` AP *drops* L0in→block1 (.474→.362), while pinned/
escape carry the headroom. But marginal input value ≠ probe AUC, so decide
by measurement: Stage A runs **I1-full (4 masks)** and **I1-pe2
(pinned+escape)** cells in Python (mask-subset flag; both free in
training). Ship rule: if I1-full Python ≈ I1-pe2, or if full-mask Rust
recompute breaches the ≤10% eval-overhead gate (§14.2.4), ship pe2 —
`pinned_both`/`king_zone_escape` are pure bitboard ops with no
legal-move playback, single-source from existing prep functions. The
gives/unsafe recompute (legal plays) is the only expensive part and is
dropped only on measured evidence, per §14.2.4.

### 15.4 S3 (Mode-C distillation) budget/target fixes

Adopted: concentrate the same CPU budget — **64 nodes × ~2M sharpest
mined boards** (≈128M evals ≈ 5 h at measured 7,126 evals/s T4; 128-node
variant ≈ 10 h, only if the 64-node pilot shows label quality still
node-starved) — instead of 16 nodes × 10M. Targets: **softmax(Q_root/T)**
primary (backed-up root Q stabilizes far earlier than visit proportions;
T≈0.05 wp units as pilot start), visit distribution as secondary arm.
Mining unchanged (err_hat spike / policy entropy / disagreement with
Lichess SF best during the forward labeling pass). Equal-compute pilot
gate from §14.3-S3 stands: search labels must beat forward labels per
mined board before any full-budget run.

## 16. Review round 3 — centering order, Q-space, Leela BT evidence (2026-12-15)

Third external review; all three points verified and adopted.

### 16.1 T2: center BEFORE transpose (pinned specification)

For tapped head `h`, square submatrix `A[h] ∈ R^{64×64}` of pre-softmax
logits (keys = first 64 of T=68 scores):

```
A_c[h] = A[h] − mean_j A[h,i,j]        # row-center over keys FIRST
skip   = Σ_h w_fwd[h]·A_c[h] + w_rev[h]·A_c[h]ᵀ
```

Centering after transposing centers over the wrong axis: the row
nuisance `c[i]` becomes a column offset and survives. Center-then-
transpose removes `c[i]` from both taps (each transposed element carries
its source row's centering with it). Rust: per row `i`, center
`scores[0..64]`, then scatter-add `w_fwd·s` to `[i,j]` and `w_rev·s` to
`[j,i]` in the same loop — **before** `softmax_exp512` overwrites the
scratch in place. Implementation trap: both attention paths
(`attn_head_avx512` packed-row kernel and the scalar fallback) must
accumulate identically; parity-test the skip contribution on both paths.

### 16.2 S3: Q-space verified + entropy-calibrated temperature

Mode C values are win probabilities in `[0,1]`, STM-at-node
(`fast_search.rs:14,1226`; root edge Q is parent-STM wp in `[0,1]`), so
§15.4's `T≈0.05` is in wp units — the feared 2× swing only bites if
[-1,1] were assumed. Still adopt the calibration procedure: on the pilot
slice, grid `T` and pick the value whose target entropy matches the
teacher forward policy's mean entropy (prevents near-one-hot collapse
into hard labels at low node counts). Assert Q range ∈ [0,1] in the
labeler (loud failure if a future backup change alters the space).

### 16.3 Leela BT3/BT4 evidence (primary source checked)

Lc0 transformer blog (Monroe & Chalmers, Feb 2024; BT4 = Chessformer,
ICLR 2026): (a) "very little performance gain from increasing the FFN
expansion ratio from 1× to 4×"; (b) best with small head depths —
improvement up to hd=8 with smolgen on (BT3/BT4 shipped hd32 only because
many heads train faster); (c) smolgen (dynamic per-head attention bias
from a compressed board vector — the direct analog of our GAB + fixed
channels) ≈ +2% policy accuracy, "plays as if 50% larger"; its static
predecessor logit-gating added knight/bishop/rook-reachability biases —
the same lineage as our LOS/attack channels; (d) BT3's global-board
input embedding (flattened 64×12 board → per-square projection,
concatenated pre-embedding) ≈ "15% larger" at +5% latency.

Scale caveat: BT models are d768–1024, L15, 100–200M params trained by
self-play MCTS — transfer to d96/L7 supervised is a prior, not proof.
Implications adopted: (i) Stage-C `8L @ mlp1.25` prior strengthened —
FFN width is the documented-safe place to take params from;
(ii) H4/hd24 cell demoted — Lc0 evidence + our H6>hd32-H3 @10M result
favor keeping many small heads (H6 hd16) once geometry channels exist;
(iii) new Stage-C candidate noted: low-rank global-board input embedding
(832→32→96 ≈ 29k params Flash-scale, zero-init gated) — the BT3-embedding
analog, only if Stage A/B leave budget/headroom questions open.

