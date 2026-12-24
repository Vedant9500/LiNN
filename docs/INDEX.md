# LiNN docs index

Organized 2026-12-15. **Nothing was deleted** — completed investigations
and superseded plans moved under `archive/` (git history follows renames).
Dated filenames are kept: they are records of runs as they happened.

## Active

- [v5-tactical-geometry-2026-12-15.md](v5-tactical-geometry-2026-12-15.md) —
  **v5 design rationale.** Phase-0 audit, [filtered control](v5-tactical-geometry-2026-12-15.md#21-reproduce-the-control),
  [corrected probes](v5-tactical-geometry-2026-12-15.md#12-what-can-a-linear-probe-read)
  and the [pilot queue](v5-tactical-geometry-2026-12-15.md#7-pilot-queue)
  (executed — see the pilots log). For the shipped v5 Flash start from
  `nets/lily_v5_flash.bin.provenance.txt` / the HF model card instead.
- [v5-pilots-2026-12-15.md](v5-pilots-2026-12-15.md) — v5 implementation
  summary, Python↔Rust parity/throughput gates, and 10M pilot results (T2).
  Closed pilot log through 2026-12-17 (Stage-C winner → 40M confirmation →
  distillation screens → cyclic pilot).
- [v5-selfplay-2026-12-18.md](v5-selfplay-2026-12-18.md) — 10k-game
  SF19-labelled self-play dataset record behind the `sp131k` fine-tune
  variant. (The installed default v5 Flash, `sp512`, came from a separate
  50k-game SF20 run — see `nets/lily_v5_flash.bin.provenance.txt`.)
- [v5-policy-ranking-2026-12-18.md](v5-policy-ranking-2026-12-18.md) —
  pq/pk policy-ranking pilot vs the pre-FT tail; both variants rejected
  (its "retain the original" decision predates the `sp512` default change).
- [v5-calibration-swa-i5-2026-12-19.md](v5-calibration-swa-i5-2026-12-19.md) —
  calibration audit + Mode C `policy_temp` sweep, distill calibration fixes,
  post-hoc SWA/soup averaging, and `I5` pawn-struct + attack-count 10M pilot.
  (Verdict there: keep `nets/lily_v5_flash.bin` as-is.)
- [v6-sequential-history-pilot-2026-12-18.md](v6-sequential-history-pilot-2026-12-18.md) —
  **complete** sequential-history pilot (§10 results): history tokens help
  held-out prediction (+0.30pp vs constant control) but hurt greedy games;
  direct games vs b1-10M included. No Rust parity port justified.

## Current-model records (v4 generation, still shipped)

- [v4-flashlite-2026-12-13.md](v4-flashlite-2026-12-13.md) — Flash v4
  (742,795 params): data mix, locked config, training recipe, gates.
  Canonical v4 Flash provenance; linked from README. (Previous Flash
  generation — current default v5 Flash is `sp512`, see Active above and
  `nets/lily_v5_flash.bin.provenance.txt`.)
- [v4-readiness-2026-12-14.md](v4-readiness-2026-12-14.md) — 3.16M-class
  launch audit (recipe verified by execution; think-concat and layer-0
  threats deferred there, revived in the v5 doc §13).
- [v4-flash-opt-2026-12-13.md](v4-flash-opt-2026-12-13.md) — Flash
  inference optimization measurements (AVX512/BF16/INT8 gates).
- [searchless-elo-2026-12-14.md](searchless-elo-2026-12-14.md) — measured
  searchless game strength (SF ladder MLEs per net).
- [smooth-tm-smart-pruning-2026-12-14.md](smooth-tm-smart-pruning-2026-12-14.md) —
  reuse-aware Smooth TM + root_mode smart pruning (shipped Mode C defaults).

## Reference

- [action-value-and-data-roadmap.md](action-value-and-data-roadmap.md) —
  $Q(s,a)+V(s)$ supervision + dataset spec (v2.2 frozen spec; basis of the
  current loss/data pipeline).
- [top-engines-comparison-and-3100-roadmap.md](top-engines-comparison-and-3100-roadmap.md) —
  Lily vs Stockfish/Ethereal/Blunder audit, bug list, 3100 roadmap.
  **2026-12-10/11 v2-era snapshot** — §2 code/performance description is no
  longer current; historical audit record (see its status note).
- [search-depth-brainstorm.md](search-depth-brainstorm.md) — Mode D
  (student AB) design; referenced from `src/fast_search.rs`.

## Archive

Completed investigations and superseded plans. Historical records —
numbers were true when measured, conclusions may since be superseded.

### `archive/2026-12-v3-investigations/` — v3 blindspot chain (closed 2026-12-12)

`root-choice-blindness-investigation` → `root-choice-replay` →
`v3-weight-audit` → `wdl-pilot`, `dagger1`, `classft1`, `lily-evolution`,
plus `modec-profile-2026-12-11` (Mode C perf audit that opened the chain).

### `archive/v4-planning/` — v4 design docs (executed Dec 13–15)

`v4-plan-2026-12-12` (data/loss/architecture plan),
`v4-search-research-2026-12-12` (Mode C diagnostics),
`v4-3300-research-and-blueprint` (out-of-the-box blueprint).
Outcomes landed in v4-flashlite / v4-readiness above.
