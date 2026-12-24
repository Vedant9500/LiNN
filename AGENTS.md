# LiNN — agent notes

## Engines & nets on this machine (check here first — don't download/search)

- **Stockfish 19** (already built, do NOT download another):
  `/home/vedant/sf-src/src/stockfish` — source tree `/home/vedant/sf-src`,
  NNUE nets `nn-*.nnue` sit in that same `src/` dir. It is **not on PATH**
  (`which stockfish` fails — that is expected, not missing). Run it with
  cwd `/home/vedant/sf-src/src`, or set `EvalFile`/`EvalFileSmall` to the
  absolute `.nnue` paths. Pristine tarball: `/home/vedant/sf19/sf.tar.gz`.
- **Lily v3 net**: `nets/lily_v3.bin` in this repo (moved 2026-12-11 from
  `/mnt/games/lily_v3/runs/s2-tail/lily_v3_s2_tail.bin`; Stage-1 PAWN2 INT8
  export with v3 heads — `training/export.py --stage1 --int8`).
  `nets/*.bin` is gitignored → the file is local-only; see
  `nets/lily_v3.bin.provenance.txt`. Champion remains `nets/lily_v2.bin`
  (the UCI default). Pick v3 via UCI `Net` option / `LINN_NET` /
  `--net=nets/lily_v3.bin`.
- **v4 Flash net (published)**: `nets/lily_v4_flash.bin` (gitignored) is
  public at https://huggingface.co/vedant95/lily-v4-flash (MIT; SHA256 in
  `nets/lily_v4_flash.bin.sha256`, verified identical on download).
  Anyone can fetch it there instead of training; select via UCI `Net` /
  `LINN_NET` / `--net=nets/lily_v4_flash.bin`.
- **v5 Flash net (default v5, published)**: `nets/lily_v5_flash.bin`
  (gitignored) is public at https://huggingface.co/vedant95/lily-v5-flash
  (MIT; SHA256 in `nets/lily_v5_flash.bin.sha256`, verified identical on
  download 2026-12-24; provenance in `nets/lily_v5_flash.bin.provenance.txt`).
  Stage-1 INT8 export of the 250M+10M b1-recipe tail fine-tuned on 50k
  SF-labelled self-play games (last block + heads, 512 steps). It is the
  canonical v5 Flash net and the game-gate anchor
  (`scripts/game_gate.py`); select via UCI `Net` / `LINN_NET` /
  `--net=nets/lily_v5_flash.bin`. Not the UCI default (v2 remains
  champion pending Mode C gates).
- **v3 training runs** (checkpoints, logs, exported variants):
  `/mnt/games/lily_v3/runs/{s0-10m,s2-full,s2-tail}/` (`best.pt`,
  `ema_final.pt`, `final.pt`, `lily_v3_s*.bin`, `metrics.jsonl`),
  logs `/mnt/games/lily_v3/runs-s*.log`.
- ⚠️ `/mnt/data/lily/` is a **different, older Lily codebase** (own engine +
  its own `lily-v3-40.bin`). It is not this repo's v3 net — don't conflate.
- **Overnight training thermals/clocks on the dev machine**: see the global
  agent config (`~/.config/opencode/AGENTS.md`, non-public) for the measured
  clock-lock sweetspot and limits — do not duplicate hardware details here.
  In-repo: `training/train.py --thermal-guard` (pause ≥103°C / resume
  <98°C VRAM junction) and step logs carry `junc/edge/pwr`.

## This engine

- UCI binary: `cargo build --release --bin uci` → `target/release/uci`
  (default net `nets/lily_v2.bin`, default search Mode C).
- Clock play (`go wtime/btime ...`): Mode C defaults to **reuse-aware Smooth TM +
  `root_mode=1` visit-impossibility smart pruning**
  (`SearchCOptions.smooth_tm=true`, `smart_pruning_factor=1.6`), compatible with
  `Threads > 1` (`run_search_c_threaded`). `EvalCtx.tm` tracks `sims_per_ms`,
  post-decay `tree_reuse_factor` (4-move half-life, init `0.25`, cap `0.48`),
  and `timeuse_factor` (10-move half-life, init `0.70`, floor `0.30`), updated
  only on real `wtime`/`btime` clock searches, with a `20 ms` move-overhead
  reserve and a `1 ms`/1T scramble path below `50 ms`/`8 ms`. Opt out via
  `LINN_C_SMOOTH_TM=0`, tune via `LINN_C_SMART_PRUNE_FACTOR` (`<=0` disables
  smart pruning), legacy checkpoints via `LINN_C_SMART_CLOCK=1` (1T only).
  `LINN_C_SUBTREE_DECAY=1` stays default-off (`-17.39±21.75` Elo in 400g
  `4+0.04` Flash `Threads=4` SPRT). Measured on Flash `Threads=4` (`8moves_v3`):
  SmoothTM `1.0` vs Base `+24.36±17.64` Elo (`10+0.1`, 400g, `99.67%` LOS),
  `1.3` vs `1.0` `+18.26±17.99` (`10+0.1`, 400g, `97.70%` LOS), `1.6` vs `1.3`
  `+10.43±21.94` (`4+0.04`, 400g, `82.47%` LOS), `10+0` 80g post-fix `0`
  timeouts, and Flash `SmoothTM 1.6` vs `v3` Base (`Threads=4`, `10+0.1`, 240g)
  **`+62.93±30.21` Elo (`100.00%` LOS)**. Still **no fixed depth or fixed
  time-per-move cap**; don't impose one from a runner.
- Mode C streams UCI `info depth/seldepth/score cp/nodes/nps/time/pv ...`
  lines (plus `lily_sims/lily_tree/lily_hits/lily_q` extras; `score cp` is
  `400*logit(Q)` of the root edge, `nodes` = NN evals this move,
  `depth` = PV depth). `LINN_C_DEBUG_ROOT=1` dumps per-root-move
  visits/Q/prior to stderr; `LINN_UCI_STATS=1` adds a per-move stats line.
- Mode C default includes **recursive-mean backup (β=0)**
  (`SearchCOptions.recursive_backup=true`): edge/root Q read children's
  backed values, not frozen visit-means. Opt out
  `LINN_C_RECURSIVE_BACKUP=0`; β>0 softmax via `LINN_C_BACKUP_BETA`
  (experimental, blindspot regressions). Hard gate asset:
  `regression/hard-misses263.csv` (263 puzzles default misses @400).
- **Mode D** (`Search=d` UCI option / `LINN_SEARCH=d`, `--mode=d` in
  puzzles_fast/match_fast): iterative-deepening PVS student AB
  (`search_d` in `src/fast_search.rs`), 1 PAWN eval at root for ordering.
  Student eval is currently the material+PST placeholder
  (`student_eval_cp`); the trained mini-PAWN (dim96/L6 run
  `/mnt/games/lily_v3/runs/mini96-l6`, log `runs-mini96.log`) drops in via
  `LINN_D_STUDENT=1` with the mini net loaded as the engine net.
  `LINN_D_NODES` caps student nodes. Mode C remains the default/champion.
- PAWN forward is AVX512-heavy with measured gates
  (`docs/v4-flash-opt-2026-12-13.md`): wide-QK attention + PV-8 blocks,
  BF16 QK/PV via dpbf16 (`LINN_NO_BF16=1` disables; hd%16==0, t_len≤80),
  exp2-poly exp512 (~1e-5 rel, not bit-exact), GAB templates/compress +
  pq/pk/aq/ak heads on INT8 VNNI (fp32 copies freed at load when VNNI
  path runs; `LINN_NO_INT8=1` = full fp32 fallback). v4 seq B=1
  ~0.52 ms/eval (~1920/s), v3/v2 ~1.42 ms. Section timers:
  `LINN_SECTIONS=1` prints per-section µs per forward.
  Mode C has an experimental shared-tree threaded path (`Threads` UCI
  option / `LINN_THREADS`, default 1 = classic loop bit-identical):
  T workers × B=1 leaves behind one coarse `Mutex<CTree>`, NN evals
  outside the lock, virtual-mean (default) / virtual-loss in-flight
  edges (`LINN_C_VL=loss`, `LINN_C_VL_VALUE`). Measured on 7840HS:
  T=4 = 7,126 evals/s single-search (3.92×, 98% eff.), puzzles@400
  identical solves T=1/T=4, equal-clock match delta vs anchors
  +146±84 Elo over Flash T=1 and +57±85 over v3 T=1 (n=32, SF2500
  tier). Batched leaves (`B>1` seq) are slower per board for Flash
  (L2 eviction) — always T×B=1. 8 threads heat-soak; 4 is sustained.
- Stockfish-vs-Lily watchable match (10-min rapid etc.):
  `scripts/stockfish_vs_lily.py` (stdlib web UI + UCI runner, see its
  `--help`). Defaults: Lily White, Stockfish 19 at the path above,
  1 thread each.
