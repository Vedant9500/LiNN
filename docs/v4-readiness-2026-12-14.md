# v4 (3.16M-class) launch readiness audit — 2026-12-14

Pre-flight check before training the large v4 model on the proven Flash recipe
at dim192. Every item below was re-verified by execution on 2026-12-14, not
carried over from Flash documentation. Verdict first, evidence after.

## Verdict: READY TO LAUNCH (base recipe)

No code changes are needed for the base v4 run (`split_vh=False`, mean think
pooling, H6, mlp1.5 — the exact proven Flash stack at dim192/L8).
Two variants are **not** launch-ready and must not be enabled without
separate implementation work: think-token concat, layer-0 threat inputs.
(`split_vh` for wdl/err is in fact export-ready end-to-end — see correction
under "Not launch-ready variants" below — but remains off in the base recipe
because there is no upside evidence for it.) Known residuals (calibration
SD, INT8 parity gap at smoke scale) are documented below and accepted as
v5-fix items. Independent verification (2026-12-14, read-only subagent
re-deriving every claim from primary sources): READY-WITH-CAVEATS, all
claims confirmed except the original `split_vh` rationale, corrected here.

## The launch recipe this audit covers

```
--dim 192 --layers 8 --heads 6 --mlp-mult 1.5     (2,766,388 train / 2,717,192 stripped params)
--batch 1024 --compile --seed 0
--pol-include-negs --w-neg-pol 0.2 --neg-pol-min-gap 0.12 --neg-pol-max-margin 2.8
--tau-pol 0.25 --sharp-alpha 1.0 --w-v-scalar 0.5 --w-mlh 0.05
(split_vh off, q_anchor_grad_scale 0.0 — defaults; mirror aug on)
--data shards-hf-mpv3-110m,shards-av-full,shards-puzzles-v4clean*6,shards-selfplay-v4clean*2
--eval-every 4000 --puzzle-limit 2000   (interim; final gates on Rust full-10k)
then: --resume last.pt --tail-positions 10000000 --tail-lr-start 0.05
```

Position count is the owner's call; at the measured 7.4k pos/s steady state:
200M ≈ 7.5h, 250M ≈ 9.4h, 300M ≈ 11.3h of pure training (plus eval pauses).
250M = 1.65 effective passes over the 151.1M eff-row mix
(HF 1.65 epochs, AV 1.65, puzzles ~9.9, selfplay ~3.3 presentations).

## Correction to the Flash record (found during this audit)

The mix weights line in `docs/v4-flashlite-2026-12-13.md` §3 ("AV ×3 →
~73.5M eff/pass") does **not** match the actual full run. `full1.log` header
arithmetic is exact: unique 150,782,122 + 5×56,266 (puzzles ×6) +
1×39,648 (selfplay ×2) = eff 151,103,100 — i.e. **AV ×1** in the proven
recipe. The launch `--data` string above uses AV with no multiplier to
replicate it. (The dim192 smoke run during this audit accidentally used
AV×3; its speed/parity results below remain valid, its quality numbers are
not recipe-representative.) §3 line corrected alongside this audit.

## Verified by execution (2026-12-14)

| Check | Result |
|---|---|
| Tree state | clean at `5382445` |
| `training/test_v3.py` | ALL PASSED (seeded overfit smoke acc=1.00) |
| `cargo test --release --lib prep_v2` | 11/11 passed |
| Data shards | 78 train files; HF 110,000,000 + AV 40,686,208 + puzzles 56,266 + selfplay 39,648 unique rows (160B records); `val.bin` present in every slice; 122G free on `/mnt/games` |
| dim192 smoke (2M pos, compiled) | steady 7.4k pos/s on RTX 4060 (Triton hd32 path, H6); DONE clean; EMA puz@2000 56.77% (2M only — quality not indicative) |
| Stage-1 INT8 export of smoke | strict load OK, eps_adv assert OK, 2,752,620 params / 3.10MB |
| Rust infer bench (candidate shape) | 1.26 ms/eval B=1 (v2/v3 mlp2.0 shapes: 1.42ms) |
| Rust `puzzles_fast s1` on smoke bin | runs, 54.70% @2000 (see parity note below) |
| UCI Mode C on smoke bin | `bestmove d2d4`, no errors |
| Resume + cooldown tail mechanics | verified on smoke checkpoint (resume at step 2048, 1024 tail steps, DONE clean; header eff_rows=151,103,100 matches Flash exactly) |
| Loss code inspection | neg-pol (Smooth-L1, β=0.5) and u64 `aux_mask_targets` fix present in `loss_v3.py`; defaults match Flash locked recipe |

## Not launch-ready variants (hard constraints)

- **`split_vh=True`** — export-ready for wdl/err end-to-end (CORRECTED
  2026-12-14 after independent verification refuted this audit's first-pass
  claim): stage-1 export keeps `v_wdl_in`/`v_err_in`, and `src/pawn_net.rs`
  loads and applies them when present (`gelu(pooled @ W + b)`, else shared
  `vh`); a synthetic split checkpoint exported and dumped in Rust reproduced
  the base logit bitwise when projections were copied from `v1`. Only
  `v_mlh_in`/`mlh_head` are dropped, and Rust has no MLH consumer for any
  net, so eval is unaffected. Still off in the base recipe: no upside
  evidence (StageA-10m bundled split-vh with worse calibration), and a
  dump-parity check on the first *trained* split checkpoint is advised
  before ever enabling it.
- **Think-token concat** — not implemented (`xn[:, 64:].mean(1)`,
  `model_v3.py:279`). Needs config flag + Rust parity.
- **Layer-0 pin-aware threat inputs / PAWN3** — not implemented (backbone
  consumes piece/square/castle/ep only). Needs prep↔Python↔Rust parity work.
- **H12 (hd16)** — trainable, but SDPA-fallback training path and slower Rust
  inference (Flash evidence); H6/hd32 at dim192 is on the fast Triton path.

## Known residuals (accepted, v5-fix candidates)

1. **Calibration SD gate (<220cp) is not met by any existing net**, Flash
   included. Near-equal audit on `shards-hf-mpv3-110m/val.bin`
   (|v_cp|<150, n=108,840, pred cp = 400·logit(wp)): Flash sf-head SD
   **317.6cp** vs v3 **306.8cp**; >800cp outliers 3.91% vs 3.88%. (The older
   268cp v3 figure used hf60m-val — protocol/val-set dependent; both are
   far above 220.) DAgger holdout (n=2143) is mixed: Flash `prior_bad`
   0.185 < v3 0.201 and `avoid_bad` 74.5% ≈ 73.4%, but `mse_sf` 0.0599 >
   v3 0.0556. Data fixes did not cure value noise; likely a label-noise
   floor in the HF targets themselves.
2. **INT8 parity gap at smoke scale**: Rust s1 54.70% vs Python EMA 56.77%
   @2000 on the 2M smoke (−2.07pt; Flash smoke2 gap was −1.0pt). The shipped
   artifact is the `.bin`, and all promotion gates run on it, so this is a
   watch item at the first full-run checkpoint evals, not a launch blocker.
3. **Puzzle-slice repetition**: ~9.9 presentations of the 56k puzzle slice
   at 250M positions. Contamination is zero by construction (Flash audit);
   memorization would show as Rust full-10k divergence from interim
   Python @2000 — check at each 50M eval.
4. **AV expansion deferred**: only 64/812 chess-av-mates files downloaded
   (40.7M positions). Sufficient to replicate the proven recipe; expanding
   is a v4.1/v5 data upgrade, not a prerequisite.

## Gates after launch (unchanged from Flash discipline)

Interim Python puz@2000/val_pol every 4000 steps → export EMA **and** final
(Stage-1 INT8) → Rust searchless full-10k, puzzles-1000 + hard263 @400
Mode C, blindspots35 → `match_fast` vs SF19 2500/5000 fixed-node **and**
equal-clock vs frozen v2/v3 (≥400g) before any default-net switch.
`strict=True` export + eps_adv assert are already in-path.

## Second pass (deeper audit, same day) + independent verification

An independent read-only subagent re-derived every claim above from primary
sources: **READY-WITH-CAVEATS**, all confirmed except the first-pass
`split_vh` rationale (corrected above). A deeper main-thread pass over the
long-run mechanics then found and fixed two risks in `training/train_v3.py`
(+12/−2 lines, the only code change):

1. **No non-finite-loss guard** — a NaN would have poisoned weights and
   overwritten `last.pt` at the next eval. Now: fail-fast `RuntimeError` on
   non-finite total loss before `backward()`; `last.pt` save skipped when
   `val_pol` is non-finite (`best.pt` was already NaN-safe by comparison).
2. **Non-atomic checkpoint writes** — crash mid-`torch.save` could corrupt
   the only resume copy. Now: write to `<path>.tmp<pid>` + `os.replace`.

Verified after the fix: `test_v3.py` still ALL PASSED; a 512-step dim192
smoke (`/tmp/opencode/pass2-smoke`, DONE clean, checkpoints written with no
tmp leftovers) exports strict-clean (2,752,620 params, bench 1.30–1.31ms).
Also confirmed in pass 2: grad clip 1.0 present; resume restores
model+optimizers+EMA+loader state; `last.pt` cadence = every eval
(4000 steps ≈ 10 min at launch settings); interim puzzle-eval head toggling
restores `use_v3_heads` in a `finally` and the model has no dropout/BN, so
eval/train mode cannot drift; Threads=4 UCI plays legally on the candidate
shape; DAgger slices on disk are small (focus 3,138 + anchor 3,182 rows —
tail-mix garnish, not a bulk slice, and they have no `val.bin`, fine as
non-first `--data` entries).

**Final verdict stands: READY-WITH-CAVEATS to launch the base recipe.**
Remaining caveats are the documented residuals (calibration SD, smoke-scale
INT8 parity gap, puzzle repetition, AV expansion deferred) — all accepted
as v5-fix items, none blocking. Uncommitted at audit close:
`docs/v4-readiness-2026-12-14.md` (new), `docs/v4-flashlite-2026-12-13.md`
(§3 correction), `training/train_v3.py` (hardening above).

## Agreed v5 sequencing for the deferred variants (owner + Gemini review)

After base v4 passes its gates, ablate one at a time, in this order:

1. **Think-concat first** (small, loud-failure Rust change): concat the 4
   think tokens → per-head `Linear(4*dim -> 64)` projections for
   scalar/WDL/err (reusing the proven `split_vh` plumbing in both Python and
   Rust), **no hard-wired register specialization** — let the projections
   learn the routing. Per-head projections from the 768-dim concat also
   answer the bottleneck concern: no shared 64-dim crush point. Rust work =
   pooled-vector construction + accepting `[64, 4*dim]` projection shapes;
   loader shape validation fails loudly until then. Gate: 10M dim192
   ablation vs base, then dump parity.
2. **Layer-0 threats second** (the real capacity swing at 8 layers — noting
   a transformer *can* learn rays, unlike NNUE accumulators; the win is
   depth saved, largest for long-range pins and the king ring):
   lean feature set only — pin-masked attacker/defender counts, hanging
   (count comparison, no SEE), Chebyshev≤2 king-zone flags for both kings.
   No pawn-structure flags in v5a. **Single source of truth in Rust at prep
   time** (not PyO3, not Python bitboards): `prep_v2.rs` already computes
   pin/king-zone masks into every record (`pinned_both`,
   `king_zone_escape`); extend those functions for attack counts, augment
   shards once (or a REC v3), and reuse the same Rust functions in the
   inference `encode_board`. Batteries/EP pins are handled by defining raw
   pin-masked counts consistently, not by heuristic SEE logic. Parity gate:
   prep↔inference dump comparison on battery, EP-pin, and Chess960 cases
   before any training run.


## Launch thermal / clock config

Dev-machine GPU thermal limits and the measured clock-lock sweetspot for
overnight runs are documented in the owner's global agent config
(`~/.config/opencode/AGENTS.md`, non-public) — not duplicated here.
In-repo mechanism: `training/train_v3.py --thermal-guard`
(pause >=103C / resume <98C VRAM junction via NVAPI; step logs carry
`junc/edge/pwr`). The v4 run launched 2026-12-14 evening with that guard
plus the machine's clock locks; see `runs/v4-main1.log` (`[thermal]` lines)
for its pause history.
