# Handover — LiNN G1 League (read this first in new session)

New assistant: read in order `docs/08_SELFPLAY.md` → `docs/03_EVOLUTION.md` → `docs/04_PIPELINE.md` Stage B/C → `docs/06_ROADMAP.md` → `src/bin/selfplay.rs` → `src/search.rs` → `training/league.py`. This file is the live checkpoint.

## Project
LiNN: laptop-first policy+value chess net (Nano 0.5M / Micro 2.5M) playing via PUCT-MCTS in Rust (`src/search.rs`, `src/bin/selfplay.rs`) with batched GPU eval (`training/eval_server.py`). Supervised pretrain done (`~/lily-data/linn/micro-g2.pt` Micro 2.5M, 50ep). Self-play league next. ` /mnt/data/lily` and ` /mnt/data/NNUE` are **READ ONLY** — never edit. Work dir ` /mnt/data/LiNN`.

## Binding spec (08_SELFPLAY R1-R10)
- R1 fixed compute: `SIMS_MAX=50` cap. Per-move `sims_used <= sims_max`. Deep-rescore quota 8% deducts from same forwards budget. Server logs `forwards` as cross-check. **Shrinking ratchet (user rule, added 2026-09-15):** CAP stays 50 (score-gated R2: 50→100→200 only on passed gates). *Efficiency budget* `avg_sims_budget` shrinks ×0.9 per passed tournament (floor 10), wall window ×0.9 (floor 4h). `rescore_quota` is a % so it shrinks absolutely. G0 anchor = `min(SIMS_MAX, dry-run mean)` fixed at 3c sign-off (48.59). Failed tournament → HOLD (never relax). Promotion requires `avg_sims <= budget`.
- R2 depth curriculum score-gated, puzzle sprinkle easy→medium→deep, cap 15% per batch.
- R3 learned allocation: top-k quiet (k=16, 8-24 evolvable, tactical checks/captures/promos never pruned), early-stop (top1≥70% + low entropy + |Q−V|<0.1, after N_min=20, min coverage ≥1 visit/candidate), classical quiescence free but identical code.
- R4 terminal truth: WDL on game result, distill on mix50-40/SF d≥16, NEVER shallow MCTS Q.
- R5 selective rescore: flag top2 within 15% or |V_shallow−V_teacher|>0.3 or puzzle-miss; teacher 400-800 sims or SF d12; overwrites move+cp, NEVER result; provenance `teacher={none,sf12,...}`.
- R6 diversity: 30% book, 26 ECO lines, Dirichlet 0.3, temp 1.0→0.2 anneal first 20 plies.
- R7 anti-forgetting: archive 15, PFSP-hard (sample opp ∝ win-rate vs main), 1-2 exploiters (dragon Scotch) train only vs main.
- R8 adjudication: only deep teacher |cp|>800 x4 adjudicates won; HistoryBoard handles draws; PGN headers `{gen, SimsUsedAvg, TeacherQuotaUsed, Seed, BookLine}` — no header → excluded.
- R9 promotion: ALL hold — +100 Elo H2H 95CI>0 (60 games paired 15 openings×2 colors×2), tactics no-regress at current sims, handicap candidate@50 vs champ@200 ≥40%, Pareto (Elo, params, ms/move, avg-sims). Loss/MAE never promotes.
- R10 reproducibility: seeds logged, game-disjoint train/val (mirror pairs + transpositions never split — 2c 91.5% inflated val lesson), `.sha256 + .provenance` per net.

## Git state
Commit `431e30a` (2026-09-15): "G1 variety + data + perf: seed diffusion, prelude/contempt, 3153-line book, entropy bonus, eval throughput" (14 files) + uncommitted: `src/policy.rs` RNG → splitmix, `src/search.rs` qsearch+resign+visits, `src/bin/selfplay.rs` prelude/contempt/book-file/qdepth/resign, `src/bin/tactics.rs` qdepth, `training/{league,rescore,dataset,aug,pgn_to_rows,train_nano}.py` (π-soft, warm-start, replay, cross-mix, tactics qdepth), `docs/08_SELFPLAY.md` R3.4/R5b/R8b. Clean to commit next. `HANDOVER.md` untracked.

## G0 dry run (proven, 2026-09-15)
36 games (`~/lily-data/linn/g0dry/`), 4 clones c_puct 1.5/2.0/2.5/3.0 @50 sims + 50-vs-200 handicap proof. All 36 headers correct, `cap_ok=True`, uncertain 4.5% (within 8% quota), clones-only mean 48.59 → G0 budget 48.59 (`g0dry/budget.json`, G1 must ≤43.73). Pace ~23k games/day.

## G1 pop (locked, option A)
`~/lily-data/linn/league-g1/` (league dir, init 2026-09-15):
| m1 (champ) | main | micro-g2 | c_puct 1.5 |
| m2 | main | micro-g2 | 2.0 |
| m3 | main | micro-g2 | 2.5 |
| e1 | exploiter (dragon 3/Scotch 12 vs m1 only, book-only) | micro-g2 | 2.0 |
Budget `league-g1/budget.json` = 48.59. `league-g1/league.json` gen 0, archive empty (PFSP → 100% self first gen correct).

## R3.4 quiescence (landed, uncommitted)
User: net plays top-3 until ~move 16 then shuffles/hangs pieces. Root causes:
(1) NO quiescence existed (spec'd, never built — `grep quiesc src/` empty);
leaves got one static net eval = 1-ply horizon. (2) Value blindness (WAC@5 >
WAC@50 already proved). (3) Visit collapse onto delta priors.
Fix: `qsearch` in `src/search.rs` (tactical-only negamax, MVV-LVA, stand
pat, mate-aware) blended into backed-up values at `--qweight`; `net_v`
stays pure-net. `--qdepth/--qweight` through selfplay+tactics+league
(defaults 3/0.7). A/B on m1 @50: q3/w0.7 WAC 239 (+16/−10), mini 3/10,
blind 8/9 hold; w1.0 → 249 but value head unused (rejected, needs H2H).
`league-g1` tactics_baseline bumped 233→239. 32 tests green (3 new qsearch).
PROVENANCE NOTE: G0 datagen runs q0 (old binary); tournament onward q3/0.7.

## Live state — G1 5k datagen v3 DONE (exit 0, 2026-09-15)
Ran `pty_d63fa8fc` 5000/5000: m1 132-137-981, m2 136-148-966, m3 171-175-904, e1 336-296-618; variety 1241/1243/1241/1085; cap_ok max sims 50; server ~9.8M forwards. PGNs on disk PRE-π/old binary (G1 retrain falls back to hard targets). Provenance: v1 dupes overwritten, lesson kept in /tmp/probe*.pgn.

## G1 tactics + promote (2026-09-15, all FAIL — correctly)
Tactics @50 q3/0.7: m1 76/8/6, m3 76/8/6 (SAME weights — select copied
post-retrain m1→m3), m2 250/3/8, e1 250/3/8 (pristine micro-g2).
ROOT CAUSE (proven by `infer` live probe): retrain FLATTENED the policy —
startpos P(1.g3) 0.988→0.16, top move Nf3 0.29. 1241 unique book lines +
hard played-move targets + ent-coef 0.01 taught "every move playable" in
45 steps (weight drift diffuse L2=23, no NaN, data clean: 0 illegal rows,
4.2% sf12 one-hots, balanced WDL). WAC needs sharp first moves → crater;
REAL PLAY INTACT (same net: tournament Elo 83-113, 1st/2nd). Metric≠play
divergence per our own doctrine. m3 carries the same flat weights.
Promote m3: FAIL all quantitative gates (H2H −40.7, handicap 0.15,
tactics regress, budget 50.67>48.59) — gate working as designed. m1's
59.81 avg_sims is handicap-champ-move misattribution (join counts 200-sim
champ moves to m1); needs standard-conditions-only audit before promote
means anything. Baseline 239 STANDS (loop must earn it back).
NEXT: select DONE (2026-09-16 gen1→2: bottom m2 fit=-1091 copies champ m1 + temp 0.9, m2 elo reset 0) → G2 datagen (NEW binary logs visits
→ soft π targets preserve confident sharpness; consider ent-coef 0.01→0.003).

## Select gen1→2 DONE (2026-09-16)
`select --seed=7`: fitness m1 -936.8, m2 -1091.0, m3 -857.6, e1 -1034.4 → bottom=m2 (Pareto-dominated) copies m1 weights + mutate temp 0.9; gen=2, champ m1. m2 provenance parent=m1-g1, sha matches m1.

## Live state — G2 datagen KILLED (disconnect 2026-09-16, safe to relaunch)
PTY `pty_f1c27646` dead (`pty_list` empty); no `selfplay`/`league.py`/`eval_server` procs; GPU idle; `g2/` EMPTY (selfplay writes PGN/JSONL only at completion — 227 in-memory games lost, nothing partial to clean). `league.json` untouched: gen 2, champ m1. Eval-server log `/tmp/league-srv-9876.log` ends ~1.6M forwards (stale).
Last live line: `[227/1250] game 1129: 1-0 W78 B68 D81 R0 (515s)` into m1.
RESUME (fresh session): `python3 training/league.py datagen /home/vedant/lily-data/linn/league-g1 --games=1250 --sims=50 --book-frac=0.3 --ports=9876 --book-file=/mnt/data/LiNN/training/book_lichess.txt --exploiter-book=/mnt/data/LiNN/training/book_dragon_scotch.txt` → writes `g2/` Gen=G2, workers 8, q3/w0.7, resign-streak 4, visits logging. Expect ~3h for 5k.

## Live state — G1 (updated 2026-09-15 ~17:45: tournament G0 DONE)
- `league-g1/league.json`: gen 1, champ m1. Tournament Elo: m1 +67.9,
  e1 +49.4, m2/m3 −58.6. Handicap 0.0 across (all candidates held 0% vs
  champ@200). Tactics recorded for m1 only. budget.json still gen 0
  (no promotion advanced it). g0/tournament/ has all 6 pair PGNs + 3 hc.
  NOTE: handicap 0.0 needs a look before trusting promote gates.
- Two eval servers (9881 m1.pt, 9882 m2.pt) appeared ~17:4x — NOT spawned
  by this session (tactics/next-tournament in another shell?). Do not kill.
- SF-vs-MCTS bench (same 12 mids, /tmp/bench_fens.txt): SF d4/d6 ~1ms,
  d8 2ms, d10 4ms, d12 14ms; MCTS+GPU 10/50/100/200/400 sims =
  25/121/232/454/901ms; MCTS-CPU 50 sims 7.55s (65x GPU gap); q0→q3 +7%.
  50-sims move ≈ 8x SF-d12. Scratch bin removed; GPU was free during bench.

## Why v1 was killed (2026-09-15, the dupe-collapse lesson)
v1 (m1/m2/m3 done, e1 ~55%) produced **2 distinct games per member**: 872/872
byte-identical startpos games + 26 book lines ×~20 copies. m1 "white edge"
(890W-20B) = its one collapsed line (1.g3…Qa6#) repeated; m3 92% draws and
e1 100% draws = theirs. Two stacked causes, both fixed:
1. `src/policy.rs` `XorShift64::new` used `seed.max(CONST)` — every game seed
   (< CONST) collapsed to ONE constant → identical sampling + Dirichlet
   streams every game. Now SplitMix64 finalizer (same seed → same stream, R10 kept).
2. micro-g2 policy is near-delta (`infer` m1.bin startpos: P(1.g3)=0.988) —
   temp/Dirichlet cannot diversify a delta. Harness-level fixes:
   `--prelude=6` uniform-random plies after book (`src/bin/selfplay.rs`,
   seeded per game → unique by construction, occasionally one-sided);
   `--contempt=0.2` terminal-draw −0.2 in search backup (`src/search.rs`,
   net evals/labels untouched per R4); temp 1.0 (0.5 *sharpened* visits²).
   Learning-side: `--ent-coef=0.01` entropy bonus in `training/train_nano.py`
   (wired in `league.py retrain`).
Verified before restart: 20-game probe → 20/20 unique 8-ply prefixes,
W5-B0-D15 at 10 sims (was 20/20 identical, W20). `cargo test` 29 green.
v1 PGNs are OVERWRITTEN by v2 (same paths). Old lesson data kept in
`/tmp/probe*.pgn`.

## What to do when tournament exits
PTY `pty_bf35b101` will emit `<pty_exited>` with exit code. Then:
1. `pty_read id=pty_bf35b101` — grab Elo table, handicap scores, avg_sims/ms, variety lines
2. Verify: `ls -lh ~/lily-data/linn/league-g1/g0/tournament/*.pgn; wc -l ~/lily-data/linn/league-g1/g0/tournament/*.jsonl` + `tail /tmp/league-srv-98*.log`
3. Next league steps (in order):
   - `python3 training/league.py tactics ~/lily-data/linn/league-g1 --member=m1 --sims=50` (repeat for each; baselines now WAC 239/300 mini 3/10 blind 8/9 @50 q3/0.7)
   - `python3 training/league.py promote ~/lily-data/linn/league-g1 --candidate=<best>` (checks all R9 gates; exit 1 = FAIL is expected at G0)
   - `python3 training/league.py select ~/lily-data/linn/league-g1 --seed=7` (PBT: bottom copies champ + mutates hyperparams only)
   - `python3 training/league.py retrain ~/lily-data/linn/league-g1 --member=<name> --epochs=10 --puzzles=/mnt/data/lily/tactics/wac.epd --ports=9881` (warm-start + replay window + cross-mix + hard targets on v3 PGNs)

## Code map (3d++)

## Code map (3d)
- `src/search.rs`: `SearchOptions{top_k,n_min,entropy_thresh}`, `SearchStats`, `flag_uncertain_teacher`, `is_tactical`, quiet-only narrowing, early-stop
- `src/bin/selfplay.rs`: JSONL per move (sims_used, entropy, top1/2, stop, uncertain, ms), PGN headers, --w-sims/--b-sims (travel with player on swaps), --opp-net/--opp-server (cross-net, alternating colors+budgets), --book-frac/--book-only, --top-k/--n-min/--entropy-thresh/--dir-alpha/eps/--c-puct
- `src/bin/tactics.rs`: bm solve + am avoid, --misses-out
- `training/pgn_to_rows.py`: PGN → rows with G=id (always tagged for disjointness)
- `training/filter_policy.py --allow-no-cp`: for pre-rescore league rows
- `training/aug_policy.py`: mirrors keep source G, TAG+G survive
- `training/split_games.py`: groups + overlap reported, --strict-fen
- `training/dataset.py`: +G column (fnv1a), planes+labels; `train_nano.py --val-prefix` disjoint val path
- `training/rescore.py`: raw rows + JSONL + misses → sf12 tags, 8% quota, nodes vs datagen_sims
- `training/budget.py init/advance/check/show`: ratchet ×0.9, floors 10/4h
- `training/g0_dryrun.sh`: G0 dry run + budget anchor wiring
- `training/league.py`: init/datagen/tournament/tactics/promote/select/retrain, Elo iterative, PFSP, Pareto, fitness Elo−50·ln(params)−2·ms/move + Elo/1k, per-member ms/avg_sims via PGN-side join

## How to talk to user
- Be short, concise, factual, no superlatives/emojis. Use `file:line` citations.
- Verify by execution; read files before claiming.
- Report hypotheses + evidence.
- When PTY is silent, check `tail /tmp/league-srv-9876.log` + `nvidia-smi` + `ls` before declaring stuck.
- User prefers verbose streaming — every new PTY spawn must print live progress.

## AZ fixes (landed uncommitted 2026-09-15, second agent; reviewed live 2026-09-15)
- Fix 4: tournament/handicap `--dir-alpha=0 --dir-eps=0 --greedy-after=0` (eval hygiene); datagen keeps 0.3/0.25/20. NOTE: greedy-0 + pair-shared book + currently-identical weights ⇒ duplicate games in the FIRST tournament; Elo ≈ 0 for all, CIs decorative. Revisit hygiene when nets diverge (watch tournament variety lines).
- Fix 1: R5b visit-distribution targets (`visits` in JSONL → `PI=` rows → soft CE, pfrac logged). REVIEWED LIVE: new binary logs visits; 8-game probe → pgn_to_rows attached PI 488/488 → encode carries PIF/PIT/PIP/PIW → 1-epoch warm train pfrac=1.00, checkpoint saved. v3 PGNs predate `visits` → G1 retrain falls back to hard targets (expected).
- Fix 2: warm start (`--init-from`, strict) + FIFO replay (`assemble_replay`, `--replay-gens=3`) + cross-mix (`--cross-frac=0.2`, mains only, G-preserved). First real consumer: G1 retrain. Code reviewed, paths coherent.
- Fix 3: R8b resignation (`--resign-streak=4` default in datagen+tournament, 10th-game audit). v3 ran without it; first R-counts vs audit from tournament. Watch false positives on the weak value net.
- Fixes' drive-bys verified by reading: R5 join off-by-one REAL (old (G,ply) join: even row plies vs odd JSONL plies could never match the flagged row; new (G,ply+1,uci) proven by 488/488 live attach) + `dataset.py --workers=N` crash fixed.
- `cmd_tactics` qdepth/qweight intact (false alarm from diff-reading). 35 cargo tests green (29 lib + 3 tactics + rest). v3 datagen DONE exit 0 — 5000/5000 verified (m1 132-137-981, m2 136-148-966, m3 171-175-904, e1 336-296-618; variety 1241/1243/1241/1085; cap_ok max sims 50).

## Prompt to resume
Paste: "Read HANDOVER.md and `docs/08_SELFPLAY.md` then `pty_list` and check `~/lily-data/linn/league-g1/` — continue G1 where HANDOVER left off."
