# Lily Evolution

Read the [experiment history and proposed next steps](../../docs/archive/2026-12-v3-investigations/lily-evolution.md) for the 50-generation results, promotion checks and research options.

This standalone experiment evolves a Lily PAWN2 policy through head-to-head chess. The engine, its default net and the supplied ancestor stay untouched. The Rust arena links to the repository's search as a library. Python handles mutation, rounds and records.

## V4 behavioral evolution

Run from `experiments/evolution/` with Cargo, Python 3.10+, NumPy and python-chess. The example uses the [balanced opening sampler](#balanced-starts-after-1012-full-moves) with local Stockfish 19. Give each run a fresh output directory.

```sh
python3 v4.py --out out/v4-next --balanced --generations 12 --interval 3 \
  --pairs 2 --probes 192 --openings 8 --promotion 128 --guard 32 --holdout 100 \
  --budget 0 --transfer 8 --seed 842
python3 v4.py --verify out/v4-next
```

Use `python3 v4.py --resume out/v4-next` after an interruption. Verification regenerates the tournament book, probe positions, move choices and weights, then checks saved fixtures and replays the games into `games.pgn`. Resume reuses completed stages. Use the same runner for creation, resume and verification. Run `python3 -m unittest test_robust test_v4` for the tests.

**Admission.** Each of three populations draws `--pairs` directions per generation, with two signs per direction. The frozen base samples a separate set of positions after 16–64 plies, excluding forced moves, repeated hashes and tournament starts. Every child and its own parent choose moves on these positions at the selection budget. The default range of `--min-change .02 --max-change .05` requires 4–9 different moves on 192 probes.

**Mutation size.** Each sign starts at `--sigma .01` per projection. Too few changes double the size up to `--max-sigma .08`. Too many changes or exceeding `--max-drift .12` from the ancestor shrink it. Once both bounds are known, retries bisect the interval along the same direction. After `--retries 4` additional attempts, a child outside the limits skips the tournament. A population with no eligible child keeps its parent.

**Local selection.** All admitted children face the same fixed anchor (v2 by default) on the same openings with colors reversed. The score population keeps its top scorer. Among children within `--style-slack .05` of the local best score, the forcing population prefers the most checks or captures on the probes and the quiet population prefers the fewest. A checking capture counts once. Score breaks style ties, then candidate order breaks remaining ties. The chosen child reproduces even after a losing match. Each population keeps its own lineage through successful and failed champion challenges.

**Champion selection.** Every `--interval` generations, distinct non-champion leaders play a paired round robin on fresh openings. The highest scorer challenges the champion on a new set. Ties follow population order (score, forcing, quiet). A single eligible leader advances directly. The [promotion and guard rules](#how-selection-works) apply, with alpha divided by the number of scheduled challenges, rounded down from generations / interval. Any remaining generations only breed locally. The final holdout stays unused unless a promotion occurs. Style has no weight in these matches.

**Records.** See `probes.json`, `*-moves.json` and `g*-decision.json` for each try, admission, score and lineage. The final population parents are `score.bin`, `forcing.bin` and `quiet.bin`. Only a successful promotion changes `champion.bin`. The [pilot results](../../docs/archive/2026-12-v3-investigations/lily-evolution.md#v4-behavioral-evolution) include an independent style check.

## Earlier runner for comparison

Run from `experiments/evolution/`. Requires Cargo, Python 3 and NumPy. Verification additionally requires python-chess. The runner builds its own arena. Use a fresh output path for each experiment.

```sh
python3 robust.py --out out/next --generations 5 --pairs 4 \
  --openings 12 --probe-sigma .02 --sigma .005 \
  --promotion 100 --guard 24 --budget 0 --transfer 8 --holdout 100 --seed 419
python3 robust.py --verify out/next
```

After interruption use `python3 robust.py --resume out/next`. Resume reads the saved settings and reuses completed stages. An interrupted stage starts over. Keep the original binaries, code and environment fixed. Verification regenerates openings and candidate weights, checks every fixture, replays games with python-chess and rebuilds promotion decisions and PGN. Run `python3 -m unittest test_robust` for synthetic checks. The earlier `evolve.py` and `verify.py` remain available for the original format.

### Balanced starts after 10–12 full moves

Add `--balanced` to a new `v4.py` or `robust.py` run. This requires python-chess and Stockfish. The example uses the local Stockfish 19 build at `/home/vedant/sf-src/src/stockfish`. Use `--stockfish PATH` for another installation. Keep its NNUE files accessible from the binary's directory.

```sh
python3 robust.py --out out/balanced-next --balanced --max-cp 30 --sf-nodes 20000 \
  --generations 20 --pairs 4 --openings 16 --promotion 128 --guard 32 \
  --holdout 100 --probe-sigma .02 --sigma .005 --budget 0 --transfer 8 --seed 722
python3 robust.py --verify out/balanced-next
```

The frozen starting net samples 20, 22 or 24 plies using its top five legal moves at each turn. Stockfish gets a fresh single-threaded search per candidate position. The defaults keep evaluations from −30 through +30 centipawns at 20,000 nodes and discard mate scores. The runner starts up to `--workers` Stockfish processes while building the book. The score only determines which positions enter the book. Later play and promotion use the same rules as before.

Every match plays each position twice, swapping colors and replaying the same full move history. The book records moves, a board hash and `white_cp` for each start. Screening, promotion, guards and final holdouts use disjoint starting hashes. Resume reuses the saved book. Verification regenerates it with the recorded Stockfish binary and settings. Without `--balanced`, the runner keeps the original five-full-move sampler.

### How selection works

1. **Common opponents.** Each signed mutation plays the same paired openings against the parent, original v3, a fixed anchor (v2 by default), and up to two earlier promoted parents. Identical nets count once. The first generation's screen costs 2 × directions × opponents × openings × 2 games. A generation receives a new set of openings even when the parent survives.
2. **Proposal.** In ES mode, for each direction take the difference in total points between the positive and negative probes. Sum their signed half-differences in weights, weighted by that contrast divided by the sum of absolute contrasts. Scale by sigma / probe-sigma. This bounds the relative update per projection by sigma. Tied directions contribute zero. With no contrast the parent stays. The alternative `--strategy winner` sends the top individual to the match and requires equal probe and step sizes. The maximum allowed drift from the original is 5% per matrix by default.
3. **Promotion.** Challenge the parent on disjoint openings with both colors. Default requirements are at least 52% and a one-sided paired randomization p-value at most 0.05 / planned generations. For each opening, take the candidate's two-game score minus one and enumerate all possible sign flips of these margins by dynamic programming. Zero margins contribute no evidence. This test assumes exchangeable signs across independent opening pairs under the null. Related opening lines can violate independence. The adjustment covers one planned run, not repeated runs or tuning across seeds.
4. **Guards.** On another set of openings require at least the parent's aggregate points against the non-parent panel and at least 50% head-to-head against the parent at the transfer budget when different. These are rejection checks, not independent proof of superiority. The final champion is compared with the original on untouched holdouts only if the weights changed.
5. **Outputs.** Each stage JSON records players, hashes, fixtures and moves. Each decision records the proposal hash and scores. Only accepted weights receive a generation checkpoint. `summary.json` and `champion.bin` record the final state. If no candidate passes, the champion is the unchanged ancestor. The seed controls both opening sampling and mutation generation. Do not use old holdouts to choose winners across runs.

### Validation on this machine

The original 50-generation run replaced its parent 43 times. Those challengers scored 60.85% head-to-head on selection openings and 49.61% on the following six openings. The new runner was tested on three matched three-generation runs (seed 418, three directions, eight screen openings, 48 promotion pairs, 12 guard pairs, 0.5% maximum step). Each used the same book. Results below are exploratory.

| Local run in out/ | Proposal | Probe radius | Distinct trajectories summed over screens (576 games) | Promotion scores by generation |
|---|---|---:|---:|---|
| robust-pilot | weighted | 0.5% | 131 | 47.4%, 50.5%, 51.0% |
| robust-winner | top individual | 0.5% | 131 | 48.4%, 49.5%, 52.1% |
| robust-wide | weighted | 2% | 293 | 47.9%, 54.2%, 52.1% |

No candidate passed all checks. The wide generation 2 proposal passed the searchless test on six nonzero pairs (p = 0.015625). Both nets scored 12/24 against v2. The proposal lost the eight-evaluation match 9/24. A separate searchless audit with 100 new pairs (seed 40917 excluding the full source book) scored 74 wins, 46 draws and 80 losses. Files for this diagnostic are in `out/robust-wide/audit/`. Only eight of the 100 pairs had unequal scores. Prefer more opening pairs when most pairs tie. A larger probe radius gave more distinct trajectories here, with no demonstrated increase in playing strength.

## First runs

Two lineages started independently from `nets/lily_v3.bin` on 2026-12-12. Each generation included the parent and four children. The last winner of each lineage played original v3 on reserved openings. Results are from the descendant's perspective, with ½ point per draw.

| Selection | Generations | Test pressure | W | D | L | Score |
|---|---:|---|---:|---:|---:|---:|
| 4 evaluations | 3 | 4 evaluations | 5 | 4 | 11 | 35% |
| 4 evaluations | 3 | 8 evaluations | 10 | 2 | 8 | 55% |
| Searchless | 6 | Searchless | 15 | 13 | 12 | 53.75% |
| Searchless | 6 | 8 evaluations | 13 | 15 | 12 | 51.25% |
| Same frozen searchless winner, additional openings | — | Searchless | 80 | 49 | 71 | 52.25% |

The searchless lineage retained the ancestor in generation one. Its next five winners were g002.2-, g003.2+, g004.2+, g005.2- and g006.2-. The last won 19½ points out of 32 during selection. The separate 200-game retest gives a rough 95% interval of 47.25% to 57.25% by resampling its 100 opening pairs together (100,000 bootstrap samples, NumPy seed 123). An even score is plausible. Opponents share a common ancestor, and openings come from that ancestor. These results don't establish Elo or performance against other engines. The runs also differ in seed, mutation size, openings and length, so they cannot isolate the effect of search pressure.

## Reproduce

Run from `experiments/evolution/` with Cargo, Python 3, NumPy and python-chess. The driver builds the arena automatically. Use a fresh output directory every time. The following commands reproduce the settings in the table. For a new run replace the output names throughout.

```sh
python3 evolve.py --out out/pilot
python3 verify.py out/pilot

python3 evolve.py --out out/instinct --budget 0 --transfer 8 --generations 6 --openings 4 --holdout 20 --seed 812 --sigma 0.02
python3 verify.py out/instinct

python3 rematch.py out/instinct --out out/retest --budget 0
```

To try another pressure on an existing frozen winner, run e.g. `python3 rematch.py out/instinct --out out/deeper --budget 32 --holdout 20 --seed 9001`. A rematch excludes all openings in the source run. Use different seeds for successive rematches, which are independent of one another. To continue a lineage, pass its `champion.bin` as `--base` and use a new seed. Tests in the new run compare against that starting parent.

## Rules

- Two random rank-one perturbations per direction, one for each FP32 matrix `pq.weight` and `pk.weight`. Each sibling gets the same perturbations with opposite signs. Each change has Frobenius norm `sigma` times that of its parent matrix (default 0.04). Other tensors and the file layout are preserved. No Stockfish, gradients, puzzle rewards or game-result labels enter selection.
- `--pairs k` means 1 + 2k players. Every competitor plays every other on every opening as both colors. In a population of N that costs N × (N − 1) × openings games per generation. A win scores 1, a draw ½. Highest total becomes the next parent. Ties favor the incumbent, then candidate order. A tournament winner can be weaker than the ancestor.
- A seeded sampler draws ten plies from the frozen ancestor's top five legal policy moves, weighted by policy. Repeated positions within a line and duplicate final board hashes are rejected. Each generation uses fresh openings. The final tests reuse the same held-out pairs across budgets.
- Positive budgets set Mode C's per-move NN evaluation allowance. Zero uses Lily's searchless policy with its usual repetition guard, generally one forward pass. Both sides have the same allowance. Each game starts with two new search contexts. Threefold, fifty-move, material and terminal outcomes follow LiNN's HistoryBoard. Ongoing games at ply 400 count as draws.
- Each output folder contains configuration, opening lines, standings and UCI moves. A training run saves each selected parent and `champion.bin`. Losing mutants are temporary. `verify.py` rebuilds the selected weights, checks the schedule, results and moves, and writes `games.pgn`. Keep the original base file available at the path in config.json. Byte-exact reconstruction can depend on NumPy and platform. The pilot used NumPy 2.5.1.
- Generated files in `out/` are local. To play the second descendant from the repository root, use `target/release/uci --net=experiments/evolution/out/instinct/champion.bin`.

## Checksums

- Original v3: `a72af4ba5d2316535b8202ef6451d97b9dd3ad191f4e2c8a800062aea2f13554`
- Pilot: `900c9ad9711cdd07237e30c8308d9c7e12840d77f031de466a46dea43674aa4e`
- Instinct: `0c3d052706ba1cdbf4af110fea0a68203d394a34b1e8cef2967716093dd77005`
