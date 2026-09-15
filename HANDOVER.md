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
Commit `707e464` (2026-09-15): "Phase 3 league: G0 harness + dry run + 3d loop (R1-R10)" — 20 files. Working tree (uncommitted): streaming fixes (`src/bin/selfplay.rs`, `training/league.py:240`) + dupe-collapse fixes (`src/policy.rs` RNG, `--prelude/--contempt` in selfplay+search, temp 1.0, `report_variety`, `--ent-coef` in train_nano) + big book (`training/book_lichess.txt` 3153 + `book_dragon_scotch.txt` 101 + `make_book.py`, `--book-file` in selfplay/league) + perf pass (`search.rs` tactical-memoize/sqrt-hoist/ServerEval scratch+nodelay, `eval_server.py` zero-copy/non-blocking/avg-batch log, `league.py` hash-shared servers, workers 8/6 — all take effect at NEXT spawn, v3 pace untouched) + spec R6/R6a/R6b/RNG (`docs/08_SELFPLAY.md`). `HANDOVER.md` untracked.

## G0 dry run (proven, 2026-09-15)
36 games (`~/lily-data/linn/g0dry/`), 4 clones c_puct 1.5/2.0/2.5/3.0 @50 sims + 50-vs-200 handicap proof. All 36 headers correct, `cap_ok=True`, uncertain 4.5% (within 8% quota), clones-only mean 48.59 → G0 budget 48.59 (`g0dry/budget.json`, G1 must ≤43.73). Pace ~23k games/day.

## G1 pop (locked, option A)
`~/lily-data/linn/league-g1/` (league dir, init 2026-09-15):
| m1 (champ) | main | micro-g2 | c_puct 1.5 |
| m2 | main | micro-g2 | 2.0 |
| m3 | main | micro-g2 | 2.5 |
| e1 | exploiter (dragon 3/Scotch 12 vs m1 only, book-only) | micro-g2 | 2.0 |
Budget `league-g1/budget.json` = 48.59. `league-g1/league.json` gen 0, archive empty (PFSP → 100% self first gen correct).

## Live state — G1 5k datagen v3 (1250 games each, 5000 total, big book)
PTY: `pty_d63fa8fc` (title "G1 datagen v3 bigbook", timeout 6h, notifyOnExit true)
Cmd: `python3 training/league.py datagen .../league-g1 --games=1250 --sims=50 --book-frac=0.3 --ports=9876 --prelude=0 --contempt=0.2 --book-file=training/book_lichess.txt --exploiter-book=training/book_dragon_scotch.txt`
v2 killed at m1 187/1250 (exit 0 on SIGTERM; no orphans, ports free). Its
W16-B16-D155 (17% decisive) confirmed the RNG/prelude fix direction, but
user opted for curated lines over random chaos — v3 restarts from m1,
overwrites same paths. prelude=0 (lines already unique; post-book play
diverges via fixed RNG + temp 1.0).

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

## What to do when datagen exits
PTY will emit `<pty_exited>` with exit code. Then:
1. `pty_read id=pty_ea35fcfd` — grab final per-member summaries
2. Verify: `ls -lh ~/lily-data/linn/league-g1/g0/*.pgn; wc -l ~/lily-data/linn/league-g1/g0/*.jsonl; tail /tmp/league-srv-9876.log`
3. Next league steps (in order, each logs):
   - `python3 training/league.py tournament ~/lily-data/linn/league-g1 --games-per-pair=50 --sims=50 --handicap-games=10 --ports=9881` (needs per-member servers; handled internally)
   - `python3 training/league.py tactics ~/lily-data/linn/league-g1 --member=m1 --sims=50` (repeat for each; baselines WAC 233/300 mini 3/10 blind 8/9 @50)
   - `python3 training/league.py promote ~/lily-data/linn/league-g1 --candidate=<best>` (checks all R9 gates; exit 1 = FAIL is expected)
   - `python3 training/league.py select ~/lily-data/linn/league-g1 --seed=7` (PBT: bottom copies champ + mutates hyperparams only)
   - `python3 training/league.py retrain ~/lily-data/linn/league-g1 --member=<name> --epochs=10 --puzzles=/mnt/data/lily/tactics/wac.epd --ports=9881` (does pgn_to_rows → rescore (SF d12, (G,ply) join on RAW rows) → filter --allow-no-cp → balance → aug → split_games game-disjoint → dataset → train_nano --val-prefix → export + provenance)
   Full pipeline proof already done on /tmp/gdis; league just orchestrates it per-member.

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

## Prompt to resume
Paste: "Read HANDOVER.md and `docs/08_SELFPLAY.md` then `pty_list` and check `~/lily-data/linn/league-g1/` — continue G1 where HANDOVER left off."
