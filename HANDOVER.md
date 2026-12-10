# Handover — LiNN G1 League (read this first in new session)

New assistant: read in order `docs/08_SELFPLAY.md` → `docs/03_EVOLUTION.md` → `docs/04_PIPELINE.md` Stage B/C → `docs/06_ROADMAP.md` → `src/bin/selfplay.rs` → `src/search.rs` → `training/league.py`. This file is the live checkpoint.

## Live state — TRACK B STARTED (2026-12-07, docs/09 §7-§9 + docs/10_TRACK_B.md)
New line of work (does not disturb G1 league): non-looped ~3M pawn-style transformer
`training/model_pawn.py` (dim192 L8 H6, GAB, ValueResidual, 4 think, fp32 bilinear/value
heads, strippable AuxThinkHeads) = 3,160,911 params / 6.32MB bf16; `pawn_config()` preset
= 942,057 exact upstream replication gate. Rust prep `src/bin/prep_pawn.rs`: lichess_db_eval
-> 121B records (+4 aux bitboards/flags), ~617k lines/s, parity vs python-chess verified
(400 fixture records, all fields). Trainer `training/train_pawn.py` Muon+AdamW WSD,
full-4096 CE tau0.02 + aux loss; compiled-default 5,707 pos/s on 4060 (needs pip triton,
installed 3.9.0), VRAM 4.6GB. Data: lichess CDN throttles this IP to ~1.25MB/s (parallel
ranges same aggregate) -> 22.5GB full file ~5h background at /mnt/games/linn-trackb/;
60M slice needs first ~3.3GB. puzzles.csv downloaded (10k). Smoke shards (2M train/50k val)
prepped at /mnt/games/linn-trackb/shards-smoke. NEXT: real-data smoke train + resume check,
then snapshot-prep 60M and launch overnight run; gates in docs/10_TRACK_B.md.
SMOKE DONE (2026-12-07): 2M positions -> val_acc 46.7%, DeepMind 10k puzzles 56.17%
(2M ablations upstream: pawn 52.3%); resume verified; trainer bugs fixed (as_tensor
non_blocking, duplicate final eval, bf16-backbone CPU contract). Compiled throughput
~5,700-6,000 pos/s, VRAM 4.6GB. Download at ~848MB and crawling (0.34-1.25MB/s
variable); HF parquet mirror measured ~6.2MB/s per conn (hard-target rows).
DATA ROUTE RESOLVED (2026-12-08): official HF `Lichess/chess-position-evaluations`
denormalized parquet (files 0000/0007/0014 spread, ~6MB/s) -> prep_pawn_parquet
(shared prep_common lib; castling-flag bug fixed+tested) -> shards-hf60m
56.54M train/200k val. Normalized HF set ruled out (no move column).
FULL RUN LAUNCHED 2026-12-08 ~18:02 IST: train_pawn pid via nohup, log
/mnt/games/linn-trackb/runs-trackb1.log, ckpts training/runs/trackb1/,
--positions 56541000 compile-default, evals every 2000 steps, puzzles(1k)
every 10000. ETA ~2.8h. Monitor: tail log + runs/trackb1/log.jsonl.
Resume if killed: same cmd + --resume runs/trackb1/last.pt (positions must
stay 56541000). Smoke artifacts: shards-smoke/ + training/runs/smoke2m.
OPTIMIZER UPDATE (2026-12-08, user commits f1ef772+f116b09): default is now
mars_muon (MARSMuon+AdamW, optim_pawn.py) after 2M A/B (puzzles 54.91% vs muon
54.76%, tie; AdEMAMix rejected 36.71%). Resume asserts optimizer match —
trackb1 ckpt is muon, resume it with --optimizer muon. Also in f1ef772:
PV sort, stratified val, mix-shards prefetch trainer.
TRACKB1 RESULT (2026-12-08, done): val_acc 54.46%, val_pol 1.4791, DeepMind 10k
puzzles 76.27% (pawn 0.94M/180M: 53.96%/74.64% — beaten at 56.5M pos, every band).
Decay phase gave +2.6pp val_acc (51.8%@41M -> 54.46%). Champion nets/trackb1.pt
(+provenance; puzzle-gate promotion, H2H/SF-match pending). Next levers ranked
in docs/10: more data (180M), bigger model under 15MB, Rust export+search.
SF MATCH (2026-12-08, play_pawn_vs_sf.py 400 games): raw MLE 2399 on SF19
UCI_Elo scale (1600:.915 1900:.840 2200:.685 2500:.615); repetition audit
(SF16 on 84 threefold draws: 49 lost) -> corrected MLE 2313. Match dump:
/mnt/games/linn-trackb/matches-trackb1.jsonl.
§10 PORT DONE (2026-12-09): src/fast_search.rs (mate oracle, rep guard, NN
cache, forced fast-forward) + Search A (batched 1->2 ply beam) + Search B
(tiny PUCT, exact minimax, <=16 NN) wired into tactics --fast=a|b and
match_fast (parallel UCI runner). RACE: WAC s1 102 / A 146 / B 164 / MCTS50
145 (confirmed); blindspots s1 3/9, A=B 7/9. Matches 400/mode @2200/2500/
2800/3000: raw MLE searchless 2265, A 2442, B 2375; SF16 audit: 0 lost
threefolds for A/B -> corrected=raw. Ship A. SEE one-ply approx. WARNING:
/mnt/games NTFS mount broke 2026-12-08 (I/O errors) — HF parquets + hf60m
shards + python match dump currently inaccessible; match_fast outputs in
/mnt/data/linn-match-race/. Check disk/remount (dual-boot chkdsk) before
relying on /mnt/games data.
SEARCH AB (2026-12-09): A Pass1 -> triggered B escalation (tactical/
disagree/tight-sharp), root V+lambda*logP (lambda .03; sweep WAC .02=166
.03=.04=168), damped backup. WAC 168, mini 10/10, blind 7/9. Matches
@2200/2500/2800/3000: .780/.620/.140/.120 raw=coded MLE 2533 (audit 0/49
lost), avg_nn 14.1 ~160ms/move. AB strongest; A cheap fallback. Code:
search_ab in fast_search.rs, tactics --fast=ab, match_fast --mode=ab.
AB2 tight-gate variant: wash (MLE 2542, avg_nn unchanged ~14.5 - tight
top2 fires almost everywhere). Not shipped; --fast=ab2 kept opt-in.
TRACKB2 CURRICULUM (launched 2026-12-09, Balanced ~5.5h @7.3-7.8k pos/s
after perf commit 4d23d0b): S1 depth>=10 pool shards-tb2-s1 (200M recs,
cap) seen 100M -> S2 strict depth>=20 pool shards-tb2-phase1 (74.4M,
depth20+knodes10k+multipv3+decided/opening drops) seen 40M -> S3 depth>=30
pool shards-tb2-phase2 (11.8M) seen all. Prep filters are opt-in PrepOpts
in prep_common (--min-pvs/--min-knodes/--decided-drop/--opening-drop);
trainer --sharp-alpha 1.0 upweights wp-gap>0.15 forks 2x (policy loss).
Stage transitions MUST use cumulative --positions (S2: 140M, S3: 151.8M)
or resumed step >= total_steps trains nothing; LR via --muon-lr/--adam-lr
args (S2 0.006/0.0015, S3 0.0025/0.0006), optimizer mars_muon throughout.
S1 log: /mnt/games/linn-trackb/train-tb2-s1.log, ckpts runs/trackb2-s1.
TRACKB2 DONE (2026-12-10): S1 puzzles 77.30% -> S2 80.56% (champion,
nets/trackb2.pt) -> S3 79.68% (rejected; WAC-AB 195 vs S2 191 not enough).
Champion gates: WAC s1 153/AB 191, mini 9/10, blind 7/9, DeepMind puzzles
s1 80.54% / AB 91.24%, AB match MLE 2536 raw=coded (audit 0/53).
Searchless match (Rust, 2200-3000): raw 2301 / corrected 2296
(audit 3/40 lost) vs trackb1 searchless 2265/2263 -> +36/+33 Elo.
AB budget scaling (trackb2-s2, 200g @2500/2800): budget16 .665/.130
-> budget64 .795/.315 (perf +116/+195), avg_nn 14.1->46.8, ~494ms/mv,
audit 0/44 lost. Budget128 test is the obvious next lever.
AB2 tight-gate: wash (2542 on trackb1). Soup sweep abandoned (s1 WAC
154/153/156, no endpoint gain). Next levers: INT8 VNNI kernel, AB2-style
trigger redesign (drop tight-top2), more data (pool exhausted at strict
floors), bigger net under 15MB.
SF binary: /home/vedant/sf-src/src/stockfish (built from sf_19 tag;
GitHub release CDN stalls from this network, /tmp copies get wiped).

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

## Live state — G2 datagen attempt-2 DIED mid-m2 (2026-09-15 22:24 IST, silent)
Relaunched (rebuilt binary logs `visits`; added explicit `--prelude=6` — HANDOVER resume line omits it but `league.py:800` default is 0). m1-self DONE 1250/1250 (~51min): avg 48.4 sims/move (cap ok, ≤48.59 budget), uncertain 12.9% (ABOVE 8% rescore quota — watch rescore), early-stops 10123, resigned 0, variety 1247/1250, Gen=G2 headers, visits+q present. m2-self froze at [303/1250] — log stale, procs gone, GPU idle, no traceback; m2 partial lost (in-memory writes), m1 files intact. m3/e1 never started. `league.json` still gen 2.
RESUME-3 (per-member, preserves m1): `/tmp/g2-resume.sh` — m2 seed 5100, m3 seed 5200, e1-vs-main seed 5300 vs m1; servers 9876 (m1/m2/m3 shared weights) + 9877 (e1); detached setsid+nohup → `/tmp/g2-resume.log`. Do NOT rerun full datagen (would waste m1's good 1250).

## Live state — G2 datagen DONE 5000/5000 (2026-09-16 00:47 IST, RESUME-EXIT=0)
m1-self 1250 (avg 48.4 sims, uncertain 12.9% OVER 8% quota, variety 1247/1250) + m2-self 1250 (variety 1248) + m3-self 1250 (variety 1248) + e1-vs-main 1250 (avg 47.3 sims cap-ok, uncertain 7.6% in-quota, early-stops 13998, resigned 0, W480-B457-D313 white-rel, variety 1228/1250). All Gen=G2, visits+q logged. `league.json` still gen 2 (resume only appended e1 results). Procs reaped, GPU idle.
NEXT: ~~retrain each member (`league.py retrain --epochs=10 --puzzles=/mnt/data/lily/tactics/wac.epd`; note hardcoded `--ent-coef=0.01` at `training/league.py:767` — HANDOVER flagged 0.003)~~ → tournament → tactics → promote → select → G3.

## Live state — G2 retrain m1 DONE (2026-09-16 09:44→09:52 IST, 8min, exit 0)
Pipe (`/tmp/g2-retrain-m1.log`): rows own=91103 +x-m2/x-m3 → cross-mix +18220 (20%) = 109323 → SF-d12 rescore flagged=rescored 8745/8745 (exactly 8.0% quota; bad_teacher=0; sf_nodes 227M vs datagen_sims 25.9M) → filter 89% → balance 87441 → replay {g0,g2} 113322 → puzzle top-up +303 = 113625 → aug ~2x 226644 → split train 203820/val 22824 (groups 6499/666, fen_overlap 236, game-disjoint ok) → encode train pi=76.6% val pi=79.5% (R5b soft targets live) → 10ep warm-start lr 0.003→0: loss 3.28→1.51 (pol 2.88→1.51, wdl 0.81→0.03, dst 0.14→0.04), val top1 40.5→35.7% (flat-ish: π-soft rows teach distributions, not argmax), wdl 55.7→52.8%, matMAE ~3.0→3.2. Net `m1.pt/.bin` updated (sha 9b45…, provenance self-g2-expert-iteration gen 2 ep 10).
Tactics m1 post-retrain @50 (league.json): WAC 55/300 (was 76), mini 6/10 (was 8), blind 6/9 (same). Baseline still 239 (G1 flat-retrain level). m1 now SHARP at startpos (`infer`: g1f3 0.332 top, vs old flat Nf3 0.29).
BUGS FOUND (both real, fix before m2/m3/e1 retrain):
1. `league.py:750-756` puzzle top-up reads the file RAW (`open(puzzles)` lines appended directly). `--puzzles=/mnt/data/lily/tactics/wac.epd` fed raw EPD (`bm g3g6; id…`) → `aug_policy` dropped all 303 (`bad_in=303`). Correct input is `puzzle_mix.py` ROWS (`FEN|MOVE|1.0|puzzle`, e.g. `~/lily-data/linn/puz.txt`, 300 rows). Previous G1 retrain used the same wrong path (HANDOVER's own resume line says `--puzzles=.../wac.epd`) → G1 net got ZERO puzzle pressure. m1-G2 also got zero puzzles. Fix: use `--puzzles=~/lily-data/linn/puz.txt`.
2. `train_nano.py:244` saves LAST epoch, not best-val. m1's val top1 peaked ep1 (40.5%) → saved ep10 (35.7%). With flat-ish val curves this ships ~5pts below peak. Per doctrine (loss/MAE never promotes) H2H/tactics decide, but consider `--save-every` + best-val pick, or fewer epochs.
NEXT: retrain m2, m3, e1 with `--puzzles=~/lily-data/linn/puz.txt` → tournament → tactics → promote → select → G3.
FIXES LANDED (2026-09-16, uncommitted): `league.py::load_puzzle_rows` fail-fast (raw EPD aborts with fix hint; verified: puz.txt 300 rows ok, wac.epd rejected); `train_nano.py` ships best-val epoch (keeps -last.pt; marks BEST per epoch).
G2 retrain m2 RUNNING (detached pid=7614, `/tmp/g2-retrain-m2.log`, puz.txt fix active).

## Live state — G2 retrain m2 DONE (2026-09-16 ~10:06 IST, exit 0)
Pipe (`/tmp/g2-retrain-m2.log`): own=89214 +cross-mix m1/m3 +17842 = 107056 → SF-d12 rescored 8564/8564 (exactly 8.0%; bad_teacher=0) → filter 89.7% → balance 83817 → replay "gen 2 only" (m2 has NO g0 snapshot — copied from m1 post-G1-select, so `replay/m2/` empty; trains G2-only + cross-mix) → puzzle top-up +300 REAL this time (`bad_in=0`, first puzzles any net has seen) → aug 168234 → split train 151260/val 16974 (groups 3962/419, game-disjoint ok) → encode pi=97.9%/98.3% (pfrac 0.98 — m2's π coverage near-total vs m1's 0.77; replay-mix absence means fewer legacy hard rows).
Train 10ep: loss 3.36→1.88, val top1 peaked ep2 42.1% (BEST marker working) → shipped ep2, -last.pt holds ep10 (37.6%). Net updated (sha 914b…, provenance self-g2 gen 2 ep 10).
Tactics m2 post-retrain @50 (league.json): WAC 165/300 (was 250 pristine — expected: sharp micro-g2 priors → trained net; still far above m1's 55), mini 7/10, blind 7/9. Startpos sharp-ish: g3 0.237 / Nf3 0.196 (vs m1's Nf3 0.332 — m2 kept more of the g3 prior).
OPEN Q: m2's pi=98% vs m1's 77% — same binary, same flags. Candidate cause: m2 retrain rows carry PI through filter/balance at higher rate (m1 had replay g0 hard-target rows diluting). Not a bug per se, watch m3.
NEXT: G4 datagen (gen 4, champ m1, 5000 games ~3h) → retrain with `g3/blunders.txt` + NEW lichess puzzle mix → tournament → promote → select → G5.

## Live state — G3 BLUNDERS MINED (2026-09-16, exit 0)
330 tournament games → `g3/blunders.txt` 2185 rows (1779 decay + 406 mates, delta_max 34.0, median 18.9, ~20min @threads=4). Encodes 2185/2185 (cp/pi 100%). Staged for G4 retrains via `--blunders`.

## Live state — G3 TOURNAMENT DONE (2026-09-16, exit 0, 330 games)
6 pairs x50 + 3 hc x10. Elo (cumulative): m3 45.7, m1 11.4, m2 -25.5, e1 -31.6. Handicap: m2 0.20, m3 0.30, e1 0.15 (ALL below 0.40 bar — G2's 0.35/0.40/0.35 REGRESSED; champ@200 outguns everyone harder post-retrain). Variety 48/50 all pairs. Avgs ~49 all members (hc-excluded audit; still marginally over 48.59 budget).
G3-ONLY H2H (/50): e1 30.5–m1 19.5, m2 37.5–m1 12.5, m3 32–m1 18, e1 27.5–m2 22.5, m3 28.5–m2 21.5, e1 27.5–m3 22.5. STORY: champ m1 loses to EVERYONE again (worse than G2); e1 (weakest tactics WAC 94!) goes unbeaten (2 wins + draw) — exploiter lines + m1-copy weights punch up in H2H while tactics say otherwise. Metric≠play AGAIN, now inverted: tactics-king m3 (170) loses to tactics-pauper e1 (94) head-to-head.
Promote m3: FAIL (H2H 38.8<100 though CI>0 now; tactics 170<239; handicap 0.30; budget 48.93>48.59; pareto pass).
Select gen3→4 DONE (seed 7): bottom=e1 (PARETO-DOMINATED this time) copies champ m1 + temp 0.9; gen=4, champ m1. e1 back to m1 weights AGAIN (2nd gen running) — exploit focus purely by role/book.
SIDE JOB: lichess puzzle DB downloaded (`/mnt/games/lichess_db_puzzle.csv.zst` 291MB) → decompressing → filter by rating/theme → `puzzle_mix.py` → versioned puzzle files for G4 (fixes same-300 + 0.3%-vs-10% shortfall).

## Live state — G3 retrain e1 TACTICS (2026-09-16): WAC 94 (was 127), mini 8/10 (was 6), blind 6/9 (was 8). Net live (sha 21d3…, self-g3 gen 3).
G3 FINAL SCORECARD (@50 q3/0.7): m1 106/9/8 | m2 155/7/7 | m3 170/8/7 | e1 94/8/6. Baseline 239 stands. e1 weakest (expected — exploiter on narrow book lines, no cross-mix).

## Live state — G3 retrain e1 DONE (2026-09-16, exit 0). ALL 4 G3 RETRAINS DONE.
Pipe (`/tmp/g3-retrain-e1.log`): own=92952 (no cross-mix, exploiter) → SF-d12 7436/7436 (8.0%; bad_teacher=0; misses consumed) → filter 89.7% → balance 69390 → replay 2 gens {g2,g3} 135075 → +300 puzzles → +2201 blunders → aug 275152 → train 247560/val 27592 (fen_overlap 2218 — dragon/Scotch book repeats, disjoint ok) → pi 92%. Train: loss 3.48→1.70, val top1 BEST ep1 36.1% shipped. Net updated (self-g3 gen 3). Tactics probing.
G3 SCORECARD: m1 WAC 106/mini 9/blind 8 | m2 155/7/7 | m3 170/8/7 | e1 pending.

## Live state — G3 retrain m3 DONE (2026-09-16 ~17:12 IST, exit 0)
Pipe: own=90255 +cross-mix m1/m2 +18051 = 108306 → SF-d12 8664/8664 (8.0%; bad_teacher=0) → filter 90% → balance 87681 → replay {g2,g3} 165738 → +300 puzzles → +2201 blunders → aug 336478 → train 302798/val 33680 (disjoint ok) → pi 98%. Train: loss 3.17→1.98, val top1 BEST ep1 44.8% shipped. Net updated (sha 93d0…, self-g3 gen 3).
Tactics m3 @50: WAC 170 (was 182 — dip like m2's; mini 8/10 UP from 7, blind 7/9 hold). Startpos: Nf3 0.319 / g3 0.195.
G3 SCORECARD: m1 WAC 106/mini 9/blind 8 | m2 155/7/7 | m3 170/8/7. WAC dips on m2/m3 vs G2 (165→155, 182→170) while m1 jumped 55→106: pattern = blunder/puzzle rows help the weakest most; m2/m3 val-top1 also lower this gen (44.8-45 vs m1 49). Watch H2H — tactics ≠ strength per doctrine.

## Live state — G3 retrain m2 DONE (2026-09-16 ~16:59 IST, exit 0)
Pipe: own=93319 +cross-mix m1/m3 +18663 = 111982 → SF-d12 8958/8958 (8.0%; bad_teacher=0) → filter 89.8% → balance 91842 → replay 2 gens {g2,g3} 175659 (m2 still no g0 snapshot) → +300 puzzles → +2201 blunders → aug 356320 → train 320676/val 35644 (disjoint ok) → pi 98%. Train: loss 3.15→2.00, val top1 BEST ep1 45.0% shipped. Net updated (sha 3424…, self-g3 gen 3).
Tactics m2 @50: WAC 155 (was 165?? — slight dip, but G2-m2 ran WITHOUT blunders/puzzles-replay... wait, G2-m2 HAD puzzles. 165→155 within noise + different val draw; mini 7/7 blind hold). Startpos: Nf3 0.215 / e4 0.209 split — less sharp than m1's d4 0.517.
G3 SCORECARD so far: m1 WAC 106/mini 9/blind 8 | m2 155/7/7.
DECISION (2026-09-16): G4 blunders mined from tournament PGNs only (greedy = real weaknesses), NOT datagen (temp/Dirichlet exploration noise would teach avoiding told-to-explore lines). G2 recipe stands.

## Live state — G3 retrain m1 DONE (2026-09-16 ~16:42 IST, exit 0). FIRST BLUNDER-TRAINED NET.
Pipe (`/tmp/g3-retrain-m1.log`): own=100137 +cross-mix m2/m3 +20027 = 120164 → SF-d12 9613/9613 (8.0% exact; bad_teacher=0; misses file consumed) → filter 89.8% → balance 91191 → replay 3 gens {g0,g2,g3} 204513 → +300 puzzles (bad_in=0) → +2201 blunders (cap 7%, ~1% of mix) → aug 414028 → split train 372622/val 41406 (groups 10709/1071, fen_overlap 1000 — biggest window yet, disjoint ok) → encode pi=86.7%/84.7%. Train: loss 2.92→1.71, val top1 BEST ep1 49.0% shipped (vs G2-m1 ep1 40.5% — bigger replay window + blunder/puzzle pressure showing). Net updated (sha adb5…, provenance self-g3 gen 3 ep 10).
Tactics m1 @50: WAC 106/300 (was 55 — nearly doubled, first dividends of puzzles+blunders), mini 9/10 (was 6), blind 8/9 (was 6). Baseline 239 still stands but the gap is closing fast. Startpos: d4 0.517 top (new favorite — was Nf3 0.332; book/diversity pressure reshaping priors).

## Live state — G3 DATAGEN DONE 5000/5000 (2026-09-16 ~16:21 IST, RESUME-EXIT=0)
m1-self 1250 (pre-crash, verified) + m2-self 1250 (pre-crash, verified) + m3-self 1250 (avg 49.1 sims cap-ok, uncertain 14.8% OVER 8% quota, early-stops 5632, variety 1248/1250) + e1-vs-main 1250 (avg 49.2 sims, uncertain 11.5% over quota, early-stops 5178, variety 1228/1250). All Gen=G3, visits+q logged. `league.json` gen 3 (resume appended e1 results only). Procs reaped, GPU idle.
WATCH: m3/e1 uncertain 14.8%/11.5% both over the 8% rescore quota — rescore will truncate to quota (uncertain-first priority), overflow uncertain rows train hard. Same pattern as G2 (m1 12.9%).

## Live state — G3 DATAGEN CRASH + RESUME (2026-09-16 ~14:39 IST)
Machine crash (/tmp wiped incl. `/tmp/g3-datagen.log`; procs gone). m1-self + m2-self SURVIVED + VERIFIED on disk: 1250/1250 each, Gen=G3 headers, visits+q logged, full game ranges 1-1250, variety 1247/1248. m3 partial lost (in-memory writes), m3/e1 never completed. `league.json` still gen 3 champ m1.
Resume `/tmp/g3-resume.sh`: m3-self seed 5200 (c_puct 1.5/temp 0.9, lichess book) → e1-vs-main seed 5300 (c_puct 1.5/temp 0.9, dragon/Scotch book vs m1) — seeds/flags mirror `league.py cmd_datagen` defaults (m1=5000/m2=5100 already done). NOTE: e1 hyper is post-select m1-copy (1.5/0.9), script matches. m1's 2500 good games preserved, not rerun.

## Live state — COMMITTED + G3 LAUNCHED (2026-09-16)
Commit `c13c79c`: R5c blundermine (mate-quota), puzzle fail-fast, best-val ship, hc-audit fix, HANDOVER G2 log (4 files, +343/-6). Tree clean at launch. G3 datagen streaming (m1-self [13/1250] at 45s, all 4 eval servers up — weights fully diverged now).

## Live state — R5c BLUNDERMINING v2: MATE-QUOTA + 7% CAP (2026-09-16, tested, uncommitted)
`blundermine.py --mate-quota=500` (default): TWO leaderboards — top-N cp-decay + closest mate-threats (mate distance asc, dedup by FEN with mate priority). Full G2 mine: 330 games → `g2/blunders.txt` 2201 rows (1722 decay + 479 mates), ~20min @threads=4, encodes 2201/2201 (cp/pi 100%). `retrain --blunders` cap 5%→7% (2201 rows = 1.9-2.6% of G2-scale mixes — cap not binding yet).
Recall verdict: Bd2's position IS in the file via mate-quota (teacher Ke1-d1 @-831 — SF12's pick, same defense class as Bd2: don't allow mate). Qc1's position (black already mating) correctly absent — nothing to teach the mating side. User's demand ("don't miss the mate-threat") satisfied structurally: 479 mate-threat rows.
Supersedes: single-leaderboard v1 (2000 rows, cutoff 16.2, Bd2 drowned at 6.8) + `/tmp/g2-miss.txt` handlist (still valid, but blunders.txt now covers it — copy to `/tmp/wac_miss.txt` before G3 retrains EITHER WAY so rescore `--misses` also sees Bd2/Qc1/Qxh8).
Honest note: mate-threat keys on SF announcing mate+ in the after-query — ducked mates (e1 replied Bc4 not Qc1) still count (threat was real). Replies the opponent fails to punish score low — correctly, the game didn't punish it.

## Live state — G2 tournament DONE (2026-09-16 ~10:53 IST, exit 0, 330 games)
6 pairs x50 (book_lichess, greedy, q3/w0.7) + 3 hc x10 (candidate@50 vs champ@200). Elo (CUMULATIVE matrix incl. G1 + 1250 G2 e1-vs-main datagen games): m3 60.5, m1 38.4, m2 -41.6, e1 -57.4. Handicap: m2 0.35, m3 0.40, e1 0.35. Variety 48-49/50 all pairs. Procs reaped, GPU idle.
G2-ONLY H2H (g2/tournament PGNs, member-relative /50): e1 37–m1 13, m2 34–m1 16, m3 34.5–m1 15.5, m2 28–m3 22, e1 25–m2 25, m3 25.5–e1 24.5. Champ m1 crushed by everyone G2-only. Prime suspect: m1 retrained BEFORE the best-val fix → shipped ep10 (val 35.7%, overfit) while m2/m3/e1 shipped best-val ep2/ep2/ep1. Cumulative Elo masks it (G1 history + datagen bulk).
BUG (real, fixed): eff audit globbed `*.pgn` INCL. hc games despite its own "standard conditions" comment. Worse, the (file,game,side) join misattributes under parallel-worker completion reordering — G2 proof: e1-hc attributed e1 avg 101.2 max 200, but candidate NEVER searches >50 (sims travel with player, `src/bin/selfplay.rs:671,699` — games/scores valid, only audit wrong). Stored m1 60.53 etc. was fiction. Fix: skip `-hc-` files in `cmd_tournament` audit. Patched league.json pairs-only: m1 49.21/113.39ms, m2 48.87/112.89, m3 48.99/112.01, e1 49.17/111.68. NOTE: G1 stored avgs (m1 59.81…) same pollution, left as history. Residual: ALL members marginally OVER 48.59 budget even corrected (greedy tournament kills early-stop savings vs datagen-anchored budget) — budget gate currently fails everyone; anchor-vs-conditions mismatch to revisit, NOT fudged.
Promote m3: FAIL (strength 29.0<100 CI crosses 0; tactics 182<239; budget 48.99>48.59; handicap 0.40 pass; pareto pass) — gates working.
Select gen2→3 DONE (seed 7): fitness m1 -925.3, m2 -1004.3, m3 -900.5, e1 -1017.7 → bottom=e1 copies champ m1 (sha matches, provenance parent=m1-g2, temp 0.9), e1 elo reset 0. NOTE: exploiter is now an m1-weight copy — dragon/Scotch focus continues by role (book-only vs main) but from main weights; watch whether exploit pressure survives.
CASE STUDY (user-spotted, 2026-09-16): m3-vs-e1 G2T, move 25 Qd4 — Qxh8+ wins rook, m3 played 25.Qf2. Probed exact FEN on m3 weights (`/tmp/qxh8.epd`): policy delta Qg7 0.80, Qxh8 outside top-5; value scores +6 position as cp -0.42; tactics 0/1 at sims 50 AND 200 AND 400. Miss = prior collapse + value blindness, NOT depth — search can't fix what priors won't visit and value scores wrong.
CASE STUDY 2 (user-spotted, same game): m3 26.Bxh8?? instead of 26.Bd2 (SF16: Bd2 best, -7.4 already lost but delays; SF16: ...Qc1+ mates in 2, e1 missed it too). Probed BOTH sides: m3 priors h6 0.982 (!!), Bd2 ~0; e1 priors gxh5 0.934 (!!), Qc1 ~0; Bd2 tactics 0/1 @50+200, Qc1 tactics 0/1 @50+200. Hardest evidence yet for the user's thesis: BOTH nets put 93-98% prior mass on a NEARBY IRRELEVANT PAWN PUSH (h6 / gxh5) and never visited the only critical moves; even 4x search can't recover. Root cause candidate: policy trained only on played moves (π-soft is new this gen) + puzzle rows policy-only with no defensive-mate content → priors encode "push flank pawns" as the universal busy move. Fed to G3: `/tmp/g2-miss.txt` (Bd2, Qc1, Qxh8 + WAC.001 anchor) via rescore `--misses` — wire path exists (`league.py:739` reads `/tmp/wac_miss.txt`; copy there before G3 retrains). Net must SCORE Bd2/Qc1 rows even if it never PLAYS them in self-play — that's the R5 mechanism for exactly this.

## Live state — G2 retrain e1 DONE (2026-09-16 ~10:31 IST, exit 0). ALL 4 RETRAINS DONE.
Pipe: own 77944 (no cross-mix — exploiter by design) → SF-d12 5411/6235 (6.9%, UNDER quota — fewer uncertain flags on book-only lines; bad_teacher=0) → filter 90% → balance 65685 (black-heavy: 1.0 22k / 0.5 22k / 0.0 26k — e1 loses more as exploiter) → gen-2-only → +300 puzzles → aug 131970 → train 118702/val 13268 (fen_overlap 562, highest of four — dragon/Scotch book lines repeat; disjoint ok, moved_to_train=0) → pi 91%. Train: loss 4.31→1.59 (highest start — pristine micro-g2 init vs warm mains), val top1 best ep1 38.4% shipped. Net updated (sha 847e…).
Tactics e1 @50: WAC 127 (was 250 pristine), mini 6/10, blind 8/9.
G2 RETRAIN SCORECARD (@50, q3/0.7): m1 WAC 55 / mini 6 / blind 6 | m2 165/7/7 | m3 182/7/8 | e1 127/6/8. Baseline 239 stands — loop must earn it back, but this gen trained π-soft for the first time (m1 excepted: 77% π + zero puzzles).

## Live state — G2 retrain m3 DONE (2026-09-16 ~10:18 IST, exit 0)
Pipe: own=90089 +cross-mix m1/m2 +18017 = 108106 → SF-d12 8648/8648 (8.0%; bad_teacher=0) → filter 89% → balance 78057 → replay gen-2-only (same no-g0-snapshot asymmetry as m2) → +300 puzzles (bad_in=0) → aug 156714 → train 140930/val 15784 (disjoint ok) → pi 98%. Train: loss 3.35→1.89, val top1 best ep2 41.4% shipped (fix working). Net updated (sha 5fc6…).
Tactics m3 @50: WAC 182 (best of the three retrained), mini 7/10, blind 8/9. Sharpest startpos yet: Nf3 0.526 (m1 0.332, m2 g3 0.237/Nf3 0.196) — same data mix, different init trajectory (m3 = G1-flat weights vs m2 = champ-copy; sharpness lottery still on).
OPEN Q answered: m3 pi=98% like m2 (m1's 77% was the replay-g0-hard-rows dilution — confirmed pattern).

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
