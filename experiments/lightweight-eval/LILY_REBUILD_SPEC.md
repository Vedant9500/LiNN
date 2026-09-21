# Lily rebuild specification (from `ab-proto` measurements)

Source of truth: `experiments/lightweight-eval/proto/` on `main` (`df6c2fa`).
Every number below was measured there; citations are `file:line` or PROGRESS
entries. Anything the sources don't support is marked **OPEN**.
This spec rebuilds the *classical line only* (tapered linear eval + AB search);
lily's NNUE/personality/psyche work (HANDOVER v10) is untouched and out of scope.

## 0. Goal + non-goals

- Goal: 1–2 s/move at d12–14 in complex middlegames; human-beating classical
  engine (~2100–2300); interpretable linear eval (48 params max, every term
  hand-checkable in cp). Budget split, §6: 16x selectivity x 6x NPS x 5x SMP.
- Non-goals: GM/engine level (needs b_eff~1.5–2 + NNUE ordering; SF19 does
  6.1M NPS and d12–14 in ms — PROGRESS 2026-09-21 scalebench); beating lily-NNUE;
  any net training; changing lily's UCI/personality surface.

## 1. Measured baseline (copy, do not re-derive)

Bench (release, P2-full, fresh TT per depth; PROGRESS 2026-09-21 scalebench):
| pos | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|---|---|---|
| startpos nodes | 50 | 570 | 2476 | 9707 | 28690 | 80980 | 255363 | 548585 |
| startpos ms | 0.1 | 0.2 | 1.3 | 4.7 | 12.7 | 41.4 | 137.0 | 290.4 |
| kiwipete nodes | 4412 | 10536 | 34025 | 174531 | 1092270 | 2195341 | 5356292 | 12000260 |
| kiwipete ms | 4.0 | 8.4 | 24.9 | 128.5 | 785.5 | 2029.1 | 7759.3 | 17586.9 |

NPS ~1.9M (startpos) / ~0.7M (kiwipete, qsearch-heavy). b_eff=(n_d/n_{d-2})^.5:
startpos d3–d8 7.04/4.13/3.40/2.89/2.98/2.60; kiwipete 2.78/4.07/5.67/3.55/2.21/2.34;
last-step b 2.60/2.34. Extrapolation (last-step b): startpos d12 ~25M ~13 s,
d14 ~170M ~90 s; kiwipete d12 ~359M ~9 min, d14 ~2.0B ~50 min. P1b clocked line:
1 s clock -> d4 score 62 (Nc3), 480256 nodes, 200 ms used <= 200 ms max.
P1-parity (plain AB, release startpos; PROGRESS P1b): d1 40/868319 NPS,
d2 510/2410481, d3 5706/2827170, d4 51844/2955807 — Phase 1 bench reference.
Pre-evasion-fix P1 was d4 42560 nodes; the fix added ~22% nodes (README).
Startpos scores oscillate ~74cp odd/even (d1..d4 = -12/62/-12/62 — PROGRESS P1b).
Eval startpos = +62 (tempo 12 + pair 50, phase 24; README).

Elo gates (all release, seeded book, 2M node rail, strict color alternation):

| gate | score | Elo | verdict |
|---|---|---|---|
| P2-full(d4) vs P1-parity(d3), 100g | +38=57-5, 66.5% +/-5.6 | +119 +/-22 | PASS (fixed-depth, ~2.25x nodes) |
| P2-full(d3) vs P1-parity(d3), 100g | +22=65-13, 54.5% +/-5.8 | +31 +/-21 | PASS (marginal; 0.586x nodes) |
| P1(d4) vs P2-full(d4), 100g | +16=64-20, 48.0% +/-5.9 | -14 +/-21 | FAIL nominal = wash (P2 ~4x fewer nodes) |
| P2-full(d6) vs P2-full(d4), 100g | +62=35-3, 79.5% +/-5.4 | +235 +/-29 | PASS (healthy scaling) |

ACPL anecdote: d6-vs-d4 +235 rules it line noise, not a scaling pathology —
**OPEN**: the originating ACPL numbers are not in PROGRESS (only the verdict line).
P3 ceiling: linear val clip-MAE ~129–132cp floor; 30-param MSE -3.6% / MAE +2.5%,
48-param MSE -4.9% / MAE +2.2%; gates 46.8% (-23 +/-14) and 46.5% (-24 +/-14) —
tuned vectors statistically tied with DEFAULT, NOT promoted (`promoted: false`
in both `p3/tuned_2026-09-*.json`). SPSA pilot (P4a): 10 iters x 20g d3, plus
10/9/9.5/10/10.5/10.5/11/10.5/12.5/8.5, drift 0->2.99 c-units, no bound hit;
verify vs DEFAULT 51.0% +/-4.8% (+7 +/-17) = wash, NO promotion.

## 2. Eval spec (spec baseline = DEFAULT; tuned values reference-only)

`proto/src/eval.rs`. Output: stm-relative i32 cp. Taper:
`score=(mg*phase+eg*(24-phase))/24` (`eval.rs:515`); phase=4x(N+B)+2xR+Q cap 24
(`eval.rs:414-426`); tempo/pair added pre-taper (`eval.rs:508-514`).
Sign convention: piece loop signs by `cc==stm` (`eval.rs:481-483`); pawn/mob/rook/
safety terms are white-minus-black differentials signed by `s=+1/-1`
(`eval.rs:493-500`).

48 params (name mg/eg, units cp unless noted; DEFAULT first):

| # | param | DEFAULT | bounds | notes |
|---|---|---|---|---|
| 0-1 | pawn | 100/100 | 80-130 | tuned-ref 80/130 |
| 2-3 | knight | 325/325 | 280-360 | ref 280/360 |
| 4-5 | bishop | 325/325 | 280-360 | ref 289/360 |
| 6-7 | rook | 500/500 | 450-550 | ref 450/541 |
| 8-9 | queen | 975/975 | 900-1050 | ref 909/1050 |
| 10,30 | tempo | 12/0 | 0-30 | stm-relative, tapered |
| 11,31 | bishop_pair | 50/0 | 0-100 | iff stm has 2+ bishops |
| 12,32 | rook_open | 0/0 | 0-60 | per rook, no pawns either side on file |
| 13,33 | rook_half | 0/0 | 0-60 | per rook, own file empty only |
| 14-15 | passer_add | 0/0 | -30-60 | x white-minus-black passed count |
| 16,34 | mob_n | 6/6 | 0-12 | cp/safe-attack-sq; ref 6/12 |
| 17,35 | mob_b | 5/5 | 0-12 | ref 12/10 |
| 18,36 | mob_r | 4/4 | 0-12 | ref 12/4 |
| 19,37 | mob_q | 2/2 | 0-12 | ref 4/4 |
| 20 | king_shield | 0 | 0-30 | own pawns one rank ahead of king, king-file +/-1 |
| 21 | king_center_eg | 0 | 0-6 | `14-(\|2f-7\|+\|2r-7\|)` |
| 22-27 | pst_pawn/knight/bishop/rook/queen/king | 0 x6 | +/-5 | 10%/unit amplitude (`t*(100+10s)/100`) |
| 28,38 | isolated | -20/0 | MG -50-0 | per afflicted pawn; ref -28/0 |
| 29,39 | doubled | -15/0 | MG -40-0 | per afflicted pawn; ref -16/0 |
| 40-41 | king_safety | 0/0 | 0-8 | /8 x SAFETY_TABLE (0..500cp S-curve, `eval.rs:580-583`) |
| 42-43 | king_storm | 0/0 | 0-16 | x advanced enemy pawns on king files, cap 4 |
| 44-45 | passer_file | 0/0 | 0-20 | x PASSER_FILE_W a..h 0,1,2,3,3,2,1,0 |
| 46-47 | passer_ownking/foeking_eg | 0/0 | 0-16 | EG only; (7-chebyshev) support / front-sq blockade |

Fixed (untunable): KING_CP=20000 guard; PST tables Michniewski-style MG + EG rows
(`eval.rs:277-356`; N/B/R/Q use MG table both phases, pawn+king split);
passer ramp by own-relative rank 2-8 MG {0,2,15,22,64,166,284} /
EG {0,38,36,50,81,184,269} (`eval.rs:52-53`); knight-by-own-pawn +8,
exposed-minor -12 (`eval.rs:67-70`); attack weights N/B=2,R=3,Q=5, gate >=2
attackers or queen (`eval.rs:626-657`).
Features: pawn struct (isolated = no friendly pawn adjacent files; doubled =
shares file; passed = no enemy pawn ahead same/adjacent files; `eval.rs:813-911`);
mobility = pseudo-attacks minus own-occupied minus enemy-pawn-attacked
(`eval.rs:928-978`); safety = zone (king+8 neighbours) attack units + S-curve +
storm-lite (`eval.rs:607-678`).
Pitfalls (all pinned by tests): PST-knob truncation — 1%/unit is dead for
|t|<100 (max table 80); fix 10%/unit + bounds +/-5 (`eval.rs:82-88`); stm-vs-white
sign (differentials white-relative, signed at `eval.rs:493`); structkey-split for
val (md5(structkey)%100, NOT by-game — P3b deviations); pawn cache bypassed for
non-DEFAULT params or tuner reads go stale (`eval.rs:757-793`); king PST test FEN
must drop the enemy queen (symmetric truncation cancels).

## 3. Search spec (per-component contract)

Movegen/make-unmake: `cozy-chess` `generate_moves` + `play_unchecked` on clones
(`search.rs:91-98`); perft is movegen-only. AB: negamax, full-window root,
fail-soft; legacy `negamax`/`search_best_move` (`search.rs:227-289`) frozen as
parity oracle. Quiescence: stand-pat + tactical-only (captures incl. ep, promos,
checks; `search.rs:72-89`); NO stand-pat in check, all evasions searched
(`search.rs:169-198`); `Q_MAX_PLY=16` (`search.rs:15`); deep-evasion cap
`Q_EVASION_FULL_PLY=2` — at qply>=2 in check search captures/promos only, static
leaf when none (`search.rs:178-192`, P2c: 69–166M-node queen-endgame blowups ->
~10k nodes). Quiescence excluded from TT (`tt.rs:13-17`). ID: 1..=max,
prior-best-first reorder, bench mode never truncates (`search.rs:638-800`).
Aspiration: delta0=25cp, widen failed side only `delta+=delta/4+2`, 3 fails ->
full-window fallback; only fallback counts as fail-hi/lo for stability
(`search.rs:704-745`); d1 full window. Easy-move: single legal move = instant
return (depth_reached 0); else same move K=3 iters + same-parity
|s_d-s_{d-2}|<=25cp + no fallback + (mate or elapsed>=optimum/4), d>=3
(`search.rs:769-778`); fail-low >=50cp grants ONE extra iteration (`search.rs:782`).
TT: 16MB default pow2 slots, {key,u8 depth,bound,value,best}, full-key probe,
depth-preferred replace (empty/same-key/depth>=), mate adjust by ply at
store/probe boundary (`tt.rs:48-68`, MATE_BOUND=Q_MATE-100); probe: Exact cut,
Lower/Upper tighten (`search.rs:1228-1248`); store skipped when cap hit and root
store only when exact (no NMP/LMR) (`search.rs:1348-1353,1477-1481`).
PVS: first move full window, rest null (-alpha-1,-alpha); LMR fail-high ->
full-depth null re-search, then PVS research in-window (`search.rs:1278-1332`).
NMP: R=2 (R=3 depth>=6); guards depth>=3 + not-in-check (via `null_move` None) +
non-PV + material (any pawn else 2+ minor/major; `search.rs:1173-1186`);
fail-soft, no verification. LMR: index>=3, depth>=3, quiet (not noisy/check),
not killer/TT-move, never the first/PV move; reduce 1 (2 if depth>=6) + research
(`search.rs:1289-1296`); killers 2/ply under `use_lmr` only (quiet cutoffs;
keeps p1_parity bit-exact, `search.rs:1032-1036`). Time: base=time/20+inc/2,
optimum=base(>=1), maximum=min(time,4xoptimum) (`timeman.rs:43-46`); poll every
1024 nodes, abort to prior-iteration best (`search.rs:444-453`); clock max_depth 64
safety bound; FixedDepth optimum/maximum = MAX (never stops, `timeman.rs:73-81`).
Node-cap rail: 2M/move via `search_p2_capped` (best fully-completed root move,
first-ordered fallback score 0, FORFEIT line, aborted subtrees never touch TT,
checks before every negation so ABORT=i32::MIN is never negated;
`search.rs:1390-1402`). Draws: root None on fifty-clock>=100 or insufficient
(KvK, K+minor v K; `search.rs:102-134`); moveless+status mate/stalemate;
sparring adjudication adds threefold (hash counts) + 300-ply cap by eval
(|white-rel eval|>200cp wins, `sparring.rs:20-21,50`).

## 4. Correctness suite to port (FENs from proto tests)

perft startpos 20/400/8902 (`search.rs:338-343`); mate-in-1
`rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2` d2 = Qd8-h4#
(`search.rs:346-361`, also stops ID<=2); eval symmetry: stm-flip and
color-mirror sums == 2*TEMPO+pair-bonus on 4 FENs (`eval.rs:1078-1102`) +
endgame `4k3/8/8/8/8/8/5NPP/5K2 w - - 0 1` tapered-tempo bound (`eval.rs:1104-1121`);
legacy pins 62/83/12/231/-310/183 on 6 FENs (`eval.rs:1135-1175`); pawn tuples
(-20,0)/(-68,38)/(44,81)/(146,184)/(-44,-81)/(0,0) (`eval.rs:1177-1218`);
mobility (48,48)/(36,36)/(56,56) (`eval.rs:1274-1302`); agreement: PVS==AB
move+score 6 FENs (startpos/kiwipete/sicilian/italian/KP/KR endgames,
`search.rs:1490-1495`) + p1_parity==legacy move+score+NODES + warmed-TT fewer
nodes + TT-hit same move+score; TT determinism: store/probe, mate roundtrip,
depth-preferred-collision (`tt.rs:170-244`); no-stand-pat-in-check
`4k3/8/8/8/1b6/8/8/4K3 w - - 0 1` q>stand (`search.rs:393-403`); recapture
`rnb1kbnr/pppp1ppp/8/4p3/4P3/8/PPPPqPPP/RNBQKBNR w KQkq - 0 3` q>stand+500
(`search.rs:363-378`); fifty/insufficient root None
`4k3/8/8/8/8/8/8/4K3 w - - 100 1` + `... 0 1` (`search.rs:380-391`); 300-ply +
FORFEIT rails in sparring; TEST_SERIAL mutex for all NODES-touching tests
(`search.rs:306-316`).

## 5. Lily Phase 0–1 work plan (start NOW)

Note: lily has no Phase 0–1 of this shape (its docs use V1-scope gates in
`docs/05_V1_SCOPE.md` + a spent "Phase 1" perf pass in `docs/06_PERFORMANCE.md`);
phases below are new, numbered to not collide: implement under `src/` alongside
existing `eval.rs/search.rs/quiet.rs/see.rs/tt.rs/uci.rs/tune.rs` (adapt to
conventions, e.g. lily's `quiet.rs` already owns QS — put the evasion cap there).
Proto->lily file map (adapt, don't dictate): `proto/src/eval.rs` -> lily
`src/eval.rs` (behind the classical flag next to `evaluate_nnue`; keep
`tune.rs` Texel hooks compiling against the 48-vector); `search.rs` AB core ->
`src/search.rs` (lily already has negamax+PVS/LMR/NMP per HANDOVER — port the
guards/conditions, not the scaffolding); `qsearch` evasion cap -> `src/quiet.rs`
(lily already does QS first-ply quiet checks + SEE ordering per HANDOVER log —
keep those, add only the qply>=2 noisy-only rule); TT entry/replace/mate-adjust
-> `src/tt.rs` (compare with lily's existing replacement policy, keep full-key
match); time manager -> UCI `go` handling in `src/uci.rs` (optimum/maximum +
node poll; lily has no proto-style TimeManager yet — OPEN: verify); ordering
victim*10-attacker/32 vs lily's SEE-ordered captures (HANDOVER: SEE-ordering
saved 8% nodes; dropping QS SEE-prune was reverted for sac blindness — keep
lily's, do NOT port proto's lack of SEE).
- Phase 0 (board guards + perft parity + draw rules). Port: movegen wrapper,
`terminal_value` (fifty>=100, KvK/K+minor, moveless+status), perft. Exit:
perft 20/400/8902, drawn-root-None (both FENs §4), stalemate-avoidance gate in
05_V1_SCOPE still green. Files: `src/board.rs` (new; lily currently wraps
cozy-chess inline) or extend existing movegen owner — adapt, don't dictate.
- Phase 1 (tapered eval + plain AB + quiescence). Port: §2 DEFAULT table +
taper/phase, §3 legacy negamax + quiescence WITH `Q_EVASION_FULL_PLY=2` from day
one (do not reproduce the P2c blowup), MVV-LVA victim*10-attacker/32. Exit:
all §4 eval/search pins green (legacy scores 62/83/12/231/-310/183, mate-in-1
d2, evasion/recapture tests) + bench d4 nodes within 2x of proto d4 (51.8k P1 /
9.7k P2-full startpos) at comparable NPS. Keep lily UCI + `go depth` working;
`cargo test` green throughout.

## 6. Later-phase roadmap (entry/exit each; do not start in Phase 0–1)

- Selectivity suite (TT 16MB + PVS + NMP + LMR + killers + aspiration/ID/
easy-move, §3 verbatim incl. parity flags). Entry: Phase 1 exit. Exit: warmed-TT
fewer nodes, PVS==AB agreement, gates >= d3-equal (+31) shape; target
b_eff<2.0 (from 2.3–2.6) = ~16x nodes-per-depth by d12.
- Incremental eval (pawn-hash 1024-entry + attack-map reuse; measured -6.2% NPS
cost, within 10% budget — PROGRESS P2a). Entry: selectivity exit. Exit: eval
<10% of search, pins bit-identical. Target 6x NPS (1.9M->~6M w/ cheaper nodes +
compiler/ordering wins; SF19 ref 6.1M).
- SMP (lily HANDOVER already has Lazy SMP vocabulary — reuse it, not proto's
single-threaded NODES global which must become sharded). Entry: incremental
exit. Exit: ~5x on 16 cores, determinism pins keep passing single-threaded.
- SPSA (p4/spsa.py as-is: Spall a=0.5/(k+1+10)^0.602, c=c_base/(k+1)^0.101,
c_base=5%-or-half-width floor 1, normalized-phi update, d3 PLUS/MINUS pairs,
seed family 24680). Entry: SMP exit. Exit: 200+ games CI clear of 50% + zero
forfeit regression + P3-style agreement sanity; needs margin, pilot's 51% is not it.
Target table: b_eff 2.5-><2.0, NPS 1.9M->~6M, SMP 5x; d12-in-2s = 16x x 6x x 5x
(~480x vs today's kiwipete-d12 ~9 min).

## 7. Open questions

1. Teacher-label depth for any future tuning: deep chain labels (med d27) hit
the linear ceiling (MSE gains, MAE regresses); what teacher (self-play shallow?
game results = SPSA) fits a 48-param linear model? OPEN — P3 closed negative.
2. League-gate adaptation: AB proto can't join `training/league.py` (no .pt/.bin,
no eval-server protocol, nets/ EMPTY) — adapted gate (200+g CI>50%, no-forfeit,
agreement sanity, EPD runner deferred to P4b) proposed in PROGRESS P4a but NOT
run past the 100g wash. Status: proposed, unexecuted.
3. Promotion bars: eval needs MAE >5cp better AND gate >=50% (P3b-retry rule);
search needs Elo gate + tactics-no-regress (league philosophy). Unchanged.
4. Equal-node calibration: +/-10% parity unreachable by flags/depth (d3 0.43x,
d4 ~2.3x — PROGRESS P2d); any future claim must use calibrated configs. OPEN method.
5. ACPL originating numbers (§1) unsourced — locate or drop the anecdote.
6. K-minor endgame NMP exemption vs zugzwang at deeper reductions — untested
beyond d6. OPEN.
