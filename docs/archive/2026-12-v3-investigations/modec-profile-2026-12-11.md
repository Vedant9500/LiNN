# Mode C performance profile — §5 audit, measured

**Date:** 2026-12-11
**Subject:** `search_c` (Mode C, UCI default) on HEAD `ea008c6` + the
working tree's pre-existing uncommitted probes (`pv_depth`,
`forward_batch_seq_layers`; neither touches the Mode C hot path beyond an
8-step `Option` check per forward). Net: `nets/lily_v2.bin`.
**Machine:** Ryzen 7 7840HS (AVX-512F + VNNI), all timings pinned to one
core (`taskset -c 2` / `sched_setaffinity`), 1 user, load avg ~1.
**Question (roadmap §5):** is there an AB-era-style "~30% overhead over raw
forward" inside Mode C, and which of §5's ten items are worth fixing first?

## TL;DR

**No. Mode C overhead over a raw sequential forward is ≤ ~2% (≤ ~35 µs per
1.8 ms eval), i.e. ≤ ~1 Elo at the measured ~30 Elo/doubling. The AB-era
2.56 ms/eval figure does not transfer to Mode C.** Four independent
measurements agree:

1. **End-to-end:** cold `search_c` costs 1.79–1.81 ms per NN miss at every
   budget from 100 to 25,600 (perfectly linear), vs raw
   `forward_batch_seq` B=1 medians of 1.77–1.83 ms across runs. Warm
   persistent-tree play: 1.805 ms/miss. Fresh-ctx-per-ply: 1.790 ms/miss.
2. **Ablations:** `use_mate1=false` and `use_solver=false` change cold
   `@400` wall time by <1.5% (within run noise; identical trees/moves).
3. **Sampling profiler** (in-process LD_PRELOAD SIGPROF sampler, 9,958
   samples over a 20 s UCI search): 99.5% of samples are inside
   `forward_batch_impl`; all search machinery combined (selection, backup,
   solver, expansion bookkeeping, mate oracle, movegen, hashes, cache) is
   <0.5% leaf time.
4. **Microbenchmarks:** every §5 mechanism costs individually between
   ~10 ns and ~1 µs per expansion (details below).

Consequence for the roadmap: §5 items 1–6 are **not** a Phase-1 speed lever
in their current framing. Their combined ceiling is ~2% (≈ +0.9 Elo). The
1.8 ms lives inside the forward itself (INT8 linears ~41%, attention ~34%,
norms ~6%, activation quantization ~5%, GAB ~4%, SwiGLU ~3% — fresh sample
vs the stale pre-`7e9f071` split, §3 below). Speed work should target the
forward kernels/sections, or accept the net cost and spend effort on
eval/search quality per eval (§7/§8 tracks), where the Elo actually is.

The one genuinely new structural finding: **in persistent-tree Mode C the
NN cache is almost perfectly dead** (1 hit in 4,200 evals over a 21-ply
warm line). That is structural, not a sizing problem — an expanded node is
never re-expanded in the same tree, and frontier nodes are by construction
unevaluated. Enlarging/re-associating the cache (§5.5) would gain ~nothing
for Mode C play. (With reuse OFF the same line gets 1,129 free cache-hit
expansions — 21% of expansions at identical wall time and miss budget.
Whether reuse-off is *stronger* per miss is a search-quality question, not
a speed one; prior puzzle screening found reuse-decay ≈ neutral,
949 vs 948 @64. Flagged, not decided, here.)

## 1. Headline numbers

| Measurement | Result |
|---|---|
| Raw forward B=1 (`infer --bench`, seq, median of 20) | 1.77–1.83 ms/board across 4 runs (min 1.76–1.81) |
| Raw forward B=8 seq / par | 1.75–1.92 / 1.85–1.99 ms/board (batching ≈ 0×, par ≈ 0–1.19× load-dependent — confirms §2.5) |
| Cold `search_c` @1600 (fresh ctx, history=None, 3 positions × 3 runs) | 2.88–2.89 s → **1.800 ms/miss**, run-to-run ±0.3% |
| Cold `search_c` @100–1600 (`probe_cdepth`) | 1.75–1.80 ms/miss; sims = expansions = misses on normal positions |
| UCI `go nodes` scaling (kiwipete, Nf6) | 1.805 / 1.800 / 1.799 ms per node-budget at 1600 / 6400 / 25600 |
| Warm persistent game line (21 plies @200, history=Some) | 1.805 ms/miss, 4,208 expansions, **1 cache hit** |
| Warm reuse-OFF same line | 1.807 ms/miss, 5,336 expansions, 1,129 hits (21.2%) |
| Fresh ctx each ply | 1.790 ms/miss, 0 hits |
| Solver-terminating positions (matey/endgame UCI) | early stop; free sims ≈ 0.8 µs/sim (13,372 free sims ≈ 11 ms @1600) |

End-to-end overhead bound: (1.805 − 1.77) ms ≈ **≤2%**, and the two
numbers come from different binaries/harnesses, so the true overhead is
probably ~0–1%. Removing *all* of it would be worth
30·log₂(1.02) ≈ **0.9 Elo** at the measured budget slope. The roadmap's
hypothetical "~30% ⇒ ~15 Elo" (§5 aggregate) is falsified for Mode C.

## 2. §5 item-by-item verdicts

Each item: hypothesis → measurement → verdict. Micro costs are
kiwipete (43 legal) unless noted, single core, median of rounds.
Caveat on the smallest micros (clone/play ~ns): results that a compiler
could in principle elide were cross-checked against the ablations and the
sampler; all are ≤1 µs by any reading, so elision ambiguity cannot change
conclusions.

### §5.1 Per-forward allocation churn — REAL but ~0.5%, not "several %"

Counting-allocator probe (`src/bin/probe_modec_profile.rs`, kept in tree):
one B=1 forward = **31 allocations, 1,212,821 B alloc'd (= freed)** —
the "~1 MB/eval" estimate is confirmed (1.18 MiB). But allocator traffic
is not time: zeroing 1 MiB costs **8.8 µs** hot (≈120 GB/s, scratch lines
are cache-warm from the previous eval and glibc hands back the same bins),
so all scratch zeroing ≈ 10 µs/eval ≈ **0.55%**; 31 alloc/free pairs add
~2–3 µs. During a warm `search_c@400`: 47.1 allocs/miss total, of which
forward is 31 — search-side allocs are ~16/miss but only ~5 KiB/miss
(edges/ranks/order/legal/path/CachedEval-logits vecs).
*Workspace reuse ceiling ≈ 0.6–0.8% ≈ 0.3 Elo.* Worth doing only as
hygiene alongside kernel work, not as a Phase-1 item. (Sampler leaf
`spec_from_elem`/memset attributed to callers: ≤0.1% directly + part of
the 3.6% forward-body bucket, consistent.)

### §5.2 Mate-in-1 probe per expansion — measured ~0.8 µs/probe; ablation Δ≈0

`find_forced_mate_nodes(board,1)` on kiwipete (0 checking moves): **774 ns**.
On the matey regression position (52 legal, 3 checking moves): **889 ns**.
Root mate-in-3 oracle: 2.4 µs (kiwipete) / 0.75 µs (mate found at n=1).
Cozy movegen+play+in_check is ~15 ns/move, so the feared "play all 43
moves" costs under a microsecond. End-to-end ablation
(`use_mate1=false`, identical trees): wall Δ = −0.0% / +1.6% / −0.9% /
+0.5% across 4 positions (noise; if anything the OFF runs are sometimes
slower). Sampler: `mate_in` leaf 6/9958 samples (0.06%).
*Verdict: prefilter/memoization (§5.2 fixes) would save ≤0.05%. Do not do
for speed. Keep for correctness/coverage reasons only if wanted.*

Note the probe *does* regenerate the legal list the node already stores
(`mate_in` calls `legal_moves(board)` fresh) — worth ~140 ns. Irrelevant.

### §5.3 Child hashes for all edges at expansion — 523 ns/expansion (0.03%)

Play+`hash_without_ep` sweep over all 43 kiwipete legals: **523 ns**
(12 ns/move). Even ×3 on a 100-legal chaos position: ~1.5 µs ≈ 0.08%.
Lazy child-hash computation saves ≤0.03% and adds a correctness risk
around the on-path cycle check that consumes `child_hash`. *Skip.*

### §5.4 Board/legal clones around eval — negligible (<0.01%)

`board.clone()` ~ng (stack-copy class), `legal.to_vec()` 7 ns (43 moves),
miss-board clone in `eval_batch` 1 board. `eval_one` MISS (fresh ctx,
incl. `EvalCtx::new` measured separately at 4.5 µs) = 1.784 ms vs raw
forward 1.768 ms on the same probe build: **everything** around the
forward — clones, `legal_logits` (346 ns), softmax (~115 ns @43), cache
get/put, align(n/a on miss) — sums to ≤ ~16 µs ≤ 0.9%, within inter-run
noise of the forward alone. *Skip.*

### §5.5 NN-cache economics — structurally dead in persistent Mode C

Cold single search: **0 hits in every position/budget tested** (by
construction: each node expands once). Warm persistent line: **1 hit /
4,200 misses**; tree arena resets occasionally (reroot miss) yet still
~0 hits afterward, because a rebuilt tree re-expands *frontier* (never
evaluated) positions first. Reuse-OFF: 21% hit rate — the cache only pays
when trees are rebuilt (reuse off, >200k-node discard, A/B/AB repeated
candidate evals). Hit-path cost: 88 ns (`eval_one` hit, small legal) —
`align` O(L²) at L=43 is ~1–2 µs worst case against a 1.8 ms miss;
softmax re-derivation on hit ~0.1–0.3 µs.
*Verdict: default 8192 slots / direct-mapped is not costing Mode C
anything measurable. Do not widen for Mode C. (For AB-mode screening runs
the cache matters more; profile AB separately before touching it there.)*
The interesting reuse-off datum (+27% expansions at equal misses/wall) is
a search-allocation question for the §9 protocol, not a speed fix.

### §5.6 SipHash HashMap + per-sim path Vec — <0.1% combined

Sampler leaves: `HashMap::insert` 2 samples (0.02%), `NodeC::new` 3,
`play_unchecked` 4, `recompute_solver_c` 4, sort ~1–2. Per-sim
selection+backup+solver+create-child leaves do not register at 2 ms
sampling resolution (bound ≲0.1% total). Allocator counts (§5.1) bound
the path-Vec cost inside the ~16 non-forward allocs/miss.
*Verdict: FxHash/smallvec path would save ≲0.05%. Skip for speed.*

### §5.7 Repeated CPU-feature detection — ≤0.5 µs/eval (est.)

~150 cached detections per forward (`avx512f_available()` ~5/layer,
`vnni_available()` per `matmul_block`, `is_x86_feature_detected!` per
`dot_f32` in `legal_logits`/value head). std caches each in an atomic:
~2–5 ns each ⇒ ≤0.5 µs ≈ 0.03%. No sampler leaves. Resolve-at-load is
tidy hygiene; book **0 Elo**.

### §5.8 Quantization tax at load — ~23 ms once, 0/move

Whole UCI process (startup + net load incl. INT8 packing + `go nodes 1`):
23 ms wall. *Verdict: irrelevant to play strength; gating on VNNI saves
milliseconds at startup.*

### §5.9 Sequential sections block thread scaling — true, and quantified

Fresh leaf split (§3): only ~41% (INT8 linears) is in the parallelizable
matmul kernels; attention (34%), norms (6%), activation quantization
(5%), GAB small matmuls/loops (~4%), SwiGLU (3%) run as sequential loops
even under `forward_batch_par`. Measured B=8 par gain today: ~0–1.19×
(load-dependent; this session's reruns: par ≈ seq). *Verdict: confirms
the doc — any SMP/batched-leaf plan must parallelize attention/norms/
quantize first; expected 1-core rated gain remains ~0.*

### §5.10 NodeC::new movegen per created child — 0.01%

Created nodes ≈ expansions in cold searches (arena size = nn count at
every budget ≤1600 on normal positions), each paying `legal_moves`
(139 ns @43 legal) + terminal/insufficient scan. Deferred movegen saves
~0.2 µs/expansion. *Skip.*

## 3. Where the 1.8 ms actually goes (fresh profile)

Sampler leaf attribution, 9,958 samples, UCI Nf6 `go nodes 25000`,
20 s window (~11k misses). ±~1% statistical (95% CI ≈ ±1–2 pts on the big
buckets); inlined code inside `forward_batch_impl` (encode/embed, split +
QK-norm copies, residual adds, VR blend, GAB gelu/norm loops, memset)
collapses into one 3.6% bucket, so GAB/norm sub-shares are lower bounds.

| Leaf | Share | Stale §2.5 split (pre-`7e9f071`) |
|---|---|---|
| `matmul_quant_avx512` (block linears QKV/proj/up/down) | 40.7% | INT8 linears 44% (0.84 ms) |
| `attn_head_avx512` | 34.4% | attention 35% (0.64 ms) |
| `rms_norm512` + `rms_norm_row` | 6.3% | norms+split ~7% |
| `quantize_rows_avx512` (INT8 activation quantize, per matmul) | 5.2% | (inside linears?) |
| `forward_batch_impl` body (encode, split, residuals, VR, gelu loops, memset) | 3.6% | — |
| `matmul_tn512` (GAB template mix) | 3.2% | GAB total was 12% (0.21 ms) |
| `swiglu512` | 3.2% | — |
| `matmul_nt_avx2` (fp32 heads pq/pk/value + GAB compress/mix) | 1.6% | heads ~1% |
| `_mm512_extractf32x8_ps` (inlined intrinsic) | 0.8% | — |
| `pool512` (GAB pool) | 0.3% | — |
| **All non-forward search code** | **<0.5%** | — |

Read: the stale split is broadly confirmed except GAB (~5–6% attributable
today vs 12% claimed; some GAB loop time sits in the body bucket) and
activation quantization is a distinct ~5% that any linear-layer speedup
must address (it's per-`matmul_block`, B=1 rows=68). If forward speed is
pursued, the order is: INT8 linears → attention kernels → quantize+norms
fusion → body loops. A 2× forward speedup ≈ +30 Elo at measured slope;
a 1.2× ≈ +8 Elo — real, but kernel work, not search plumbing.

## 4. What about the AB-era 2.56 ms/eval?

Not re-profiled here (out of scope: Mode C was asked for, and AB is no
longer the script default). Facts established: the 2.56 ms figure came
from an 8-worker `match_fast` run (`fnd-0da213b98a57`), and Mode C
single-threaded shows no such gap. Plausible contributors (hypotheses,
not measured): 8-way SMT/AVX-512 partner contention inflating effective
per-eval time; AB's per-candidate mate vetoes (`allows_forced_mate` =
mate-in-3 oracles) and A/B-specific repeated evals not counted the same
way; timing accounting in `model_ms/move`. If AB-mode work resumes,
profile it the same way (ablations + sampler) before booking any
overhead number.

## 5. Recommendations (for the Phase-1 decision)

1. **Drop §5.1–§5.6 as speed items.** Combined measured ceiling ≈2%
   (≈0.9 Elo). Do them only if bundled as zero-risk hygiene with kernel
   work (workspace reuse is the only one above noise, ~0.5%).
2. **Redirect speed effort into the forward** (§3 order: quantize+norms
   fusion candidates inside `matmul_block`/`rms_norm_row`, attention
   kernels). Every 10% there ≈ +4 Elo at current slope, and it compounds
   with any future net change.
3. **Treat the cache finding as a search-design datum, not a bug:**
   persistent Mode C gets ~0 free expansions from the cache; reuse-off
   gets +27% expansions/miss at equal wall. Decide reuse policy by §9
   match/puzzle SPRT, not by cache tuning.
4. **Solver/mate-heavy endgames** run at ~0.8 µs/free-sim — the
   `max_sims = 8·budget + 1024` cap, not per-sim cost, is what binds
   there. No action.
5. Keep probe (`src/bin/probe_modec_profile.rs`) and this doc with the
   tree; rerun after any forward-kernel change (expectations: wall/miss
   tracks raw forward to within ~2%; if it ever drifts >5%, something
   new entered the hot path — that is the regression tripwire).

## 6. Method & caveats

- **Pins:** all runs `taskset -c 2` (or `sched_setaffinity` in-process);
  UCI timing scripts pin the child directly. Load avg ~1 throughout;
  repeat-run spread on the headline number is ±0.3% (@1600, ×3 runs) to
  ±3% (bench medians across separate processes — freq/boost states).
- **Counting allocator** adds 3 relaxed atomics per alloc/free
  (~31–47/eval): <0.5 µs/eval distortion, counted in both numerator and
  denominator comparisons only where noted.
- **Sampler:** LD_PRELOAD lib installs `SIGPROF` (2 ms) in-process —
  `ptrace_scope=1` blocks gdb/eu-stack here and there is no sudo. Leaves
  are first-in-binary frames from `backtrace()` (return-address
  attribution, ±1 frame at the top; LTO inlining blurs sub-kernel
  splits). Mode C search thread only (main thread excluded by tid).
  Source: `/tmp/opencode/sampler.c` (+ `sampler.so`,
  `run_sampled_search.py`, `resolve_samples.py`); reproduced in
  Appendix A because `/tmp` is ephemeral.
- **Ablations** change dynamics in principle; observed trees/moves were
  identical on all 4 ablation positions (mate1/solver never fired
  differently), so Δwall is attributable to the toggled mechanism.
- **Positions:** startpos-after-e4, kiwipete, a middlegame, Nf6
  regression, matey regression, pawn endgame, mate-in-1 root; budgets
  100–25,600. Forward cost is position-independent by construction
  (68 tokens always); selection-side costs scale with legal count —
  bounded by the per-move sweeps (~12–15 ns/move) even at 100+ legals.
- **Not profiled:** scalar/AVX2 fallback paths (slower forward ⇒ search
  overhead fraction even smaller; absolute overheads unchanged ~µs),
  ARM, A/B/AB modes, multi-thread configs, PGO builds.
- Code state: HEAD `ea008c6` plus pre-existing dirty `pv_depth` /
  layer-slicing probe edits (verified byte-identical diff before/after;
  lib sources were never modified for this profile — no worktree/in-place
  instrumentation was needed given ablation+sampler agreement).

## Appendix A. Reproduce

```sh
cd /mnt/data/LiNN
cargo build --release --bin infer --bin uci --bin probe_cdepth --bin puzzles_fast --bin probe_modec_profile

# raw forward (expect B=1 ~1.77-1.83 ms, B=8 seq ~same/board)
taskset -c 2 ./target/release/infer nets/lily_v2.bin --bench

# cold Mode C scaling (expect ~1.80 ms/miss, hits=0)
taskset -c 2 ./target/release/probe_cdepth

# allocator counts, micros, mate1/solver ablations, warm line
taskset -c 2 ./target/release/probe_modec_profile forward
taskset -c 2 ./target/release/probe_modec_profile micro
taskset -c 2 ./target/release/probe_modec_profile ablate
taskset -c 2 ./target/release/probe_modec_profile warm

# UCI fixed-budget scaling (expect ~1.80 ms/node to 25600)
python3 /tmp/opencode/uci_timing.py   # pins child to core 2 itself
```

Sampler (`/tmp/opencode/sampler.c`, build `gcc -shared -fPIC -O2 -o sampler.so sampler.c`,
run UCI with `LD_PRELOAD=... SAMPLER_OUT=...`, resolve with `nm`+maps base —
full scripts were used from `/tmp/opencode/{run_sampled_search.py,resolve_samples.py}`):

```c
// LD_PRELOAD sampling profiler: SIGPROF every 2ms in-process.
// Records return-address stacks for non-main threads; dumps counts at exit
// to $SAMPLER_OUT (default /tmp/opencode/samples.txt). Addresses resolved
// offline against the pie base recorded in the dump header.
#define _GNU_SOURCE
#include <execinfo.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#define MAXS 100000
#define MAXF 24
static void *stacks[MAXS][MAXF];
static int nframes[MAXS];
static long tids[MAXS];
static volatile long nsamples = 0;
static long main_tid = 0;
static long gettid_(void) { return (long)syscall(SYS_gettid); }
static void handler(int sig) {
    (void)sig;
    long tid = gettid_();
    if (tid == main_tid) return;
    long i = __sync_fetch_and_add(&nsamples, 1);
    if (i >= MAXS) return;
    tids[i] = tid;
    int n = backtrace(stacks[i], MAXF);
    if (n > MAXF) n = MAXF;
    nframes[i] = n;
}
__attribute__((constructor)) static void init(void) {
    main_tid = gettid_();
    signal(SIGPROF, handler);
    struct itimerval it;
    it.it_interval.tv_sec = 0; it.it_interval.tv_usec = 2000;
    it.it_value.tv_sec = 0;    it.it_value.tv_usec = 2000;
    setitimer(ITIMER_PROF, &it, NULL);
}
__attribute__((destructor)) static void fini(void) {
    const char *path = getenv("SAMPLER_OUT");
    if (!path) path = "/tmp/opencode/samples.txt";
    FILE *f = fopen(path, "w");
    if (!f) return;
    FILE *m = fopen("/proc/self/maps", "r");
    if (m) {
        char line[512];
        fprintf(f, "# maps:\n");
        while (fgets(line, sizeof line, m)) {
            if (strstr(line, "uci") || strstr(line, "libc")) fprintf(f, "# %s", line);
        }
        fclose(m);
    }
    long total = nsamples;
    if (total > MAXS) total = MAXS;
    fprintf(f, "# samples=%ld main_tid=%ld\n", total, main_tid);
    for (long i = 0; i < total; i++) {
        fprintf(f, "tid=%ld n=%d", tids[i], nframes[i]);
        for (int j = 0; j < nframes[i]; j++)
            fprintf(f, " %p", stacks[i][j]);
        fprintf(f, "\n");
    }
    fclose(f);
}
```
