# Lily Evolution — experiments and next steps

Research log · 2026-12-12 · [Runner instructions](../../../experiments/evolution/README.md)

**Can Lily improve through competitive play alone?** We tested whether small changes to Lily v3’s move probabilities could improve searchless play and carry over when we restored search. So far, we have **no reliable evidence of a strength gain**. We did learn how to spot a misleading tournament win. Across 43 parent replacements, the winners scored **60.85% against their parents on selection openings and 49.61% on fresh openings**.

The [V4 pilot](#v4-behavioral-evolution) tested behavioral diversity and independent populations. Just over half the promotion pairs produced a winner. Both challengers fell short. A larger comparison with fixed mutation sizes would help isolate the effect of adapting the size to each child.

## What evolves

Every lineage started from `nets/lily_v3.bin`. We changed two matrices in the policy head, `pq.weight` and `pk.weight`, which jointly score moves from a source square to a destination square. The rest of the network, including the value heads, stayed fixed. The experiment runs separately from [the targeted weight edits](v3-weight-audit-2026-12-12.md) and [WDL fine-tuning](wdl-pilot-2026-12-12.md). It uses game results for selection without Stockfish labels or gradient training.

For each random direction, we generated two siblings by adding and subtracting the same rank-one perturbation in each matrix. A 2% mutation means the change has 2% of the parent matrix’s Frobenius norm. It does not mean we changed 2% of the entries.

The frozen ancestor sampled ten opening plies from its five highest-probability legal moves at each turn. Every matchup played each opening twice with colors reversed. A win earns one point and a draw earns half. Searchless play uses the policy and Lily’s repetition guard. Positive budgets count neural evaluations per move in Mode C. These limits approximate computational pressure without tying results to machine speed.

## First tournaments

The [original runner](../../../experiments/evolution/evolve.py) put the parent and all siblings in a round robin. The highest scorer reproduced, with ties favoring the parent. Each new generation got fresh openings. We then froze the last parent and played it against the original v3 on reserved openings.

| Lineage | Selection settings | Final test | Wins / draws / losses | Score |
|---|---|---|---:|---:|
| Pilot, 3 generations | 4 evaluations, 4% mutations | 4 evaluations | 5 / 4 / 11 | 35.00% |
| Pilot | Same descendant | 8 evaluations | 10 / 2 / 8 | 55.00% |
| Instinct, 6 generations | Searchless, 2% mutations | Searchless | 15 / 13 / 12 | 53.75% |
| Instinct | Same descendant | 8 evaluations | 13 / 15 / 12 | 51.25% |
| Instinct retest | Same descendant, 100 new pairs | Searchless | 80 / 49 / 71 | 52.25% |

These runs totaled 920 games including selection. The retest’s approximate 95% interval was 47.25–57.25%, resampling whole opening pairs. An even score remained plausible. Several settings differed between lineages, so these results cannot isolate the effect of search pressure.

## What went wrong over 50 generations

In `out/evolution50`, nine competitors played six openings per generation, giving each player 96 games. That sounds substantial, but those games began from just **six distinct positions**. The run used 2% mutations, searchless selection and seed 279. It played 21,600 selection games and 200 final test games.

| Searchless checkpoint against original v3 | Gen 10 | Gen 20 | Gen 30 | Gen 40 | Gen 49 | Gen 50 |
|---|---:|---:|---:|---:|---:|---:|
| Score on the same 50 opening pairs | 52.5% | 50.5% | 43.5% | 47.5% | 44.0% | 45.0% |

The last descendant scored 44.5% with 16 evaluations. The five earlier checkpoint comparisons were retrospective diagnostics. Reusing those openings makes them unsuitable for selecting a new champion and claiming an independent test.

We also replayed all 43 successful challengers against their immediate parents on the next six opening pairs. Of those 516 games, the challengers earned 256 points. **Nineteen challengers won their rematch, nineteen lost, and five tied.** That explains how apparently successful generations could accumulate without improving against the ancestor.

By generation 50, the two matrices differed from the original by 13.03% and 13.19%. A rough independent random-walk estimate, 2% × √43, gives 13.11%. The similarity is consistent with drift. The fresh-opening results provide stronger evidence that selection was unreliable.

## How the revised runner makes decisions

The [revised runner](../../../experiments/evolution/robust.py) separates proposing a change from accepting it.

1. **Screen every sibling against common opponents.** The panel includes the current parent, original v3, v2 as a fixed reference and up to two earlier promoted parents. Identical nets count once.
2. **Combine the evidence.** The evolution-strategy option weights each paired mutation direction by the difference in sibling scores. A tie contributes nothing. The alternative advances the best individual. A wider probe radius lets us explore larger changes while keeping the inherited step small. The default maximum step is 0.5% per matrix, with a 5% cumulative limit relative to the ancestor.
3. **Require an independent win.** A challenger plays the parent on unused opening pairs. It needs at least 52% and a one-sided paired randomization p-value no greater than 0.05 divided by the planned generation count. Reversing both colors of one opening together preserves the pairing. Equal pair scores add no directional evidence.
4. **Check for regressions.** On a separate set of openings, the challenger must match or beat the parent’s aggregate score against the rest of the panel and score at least 50% against the parent at the transfer budget.
5. **Preserve the parent on failure.** Only promoted candidates become checkpoints. A changed final champion plays the ancestor on untouched holdouts. An unchanged champion skips the redundant match.

The statistical threshold assumes exchangeable signs across independent opening pairs. Related openings can weaken that assumption. The adjustment covers one planned run. It cannot account for repeatedly trying settings and reporting the best run.

## What the revised pilots showed

Three matched three-generation runs used seed 418, three mutation directions, eight screening openings, 48 promotion pairs, 12 guard pairs and a 0.5% maximum update. Each screen used searchless play. The transfer check used eight evaluations.

| Proposal | Probe radius | Distinct move sequences across 576 screening games | Promotion scores, generations 1–3 |
|---|---:|---:|---|
| Weighted directions | 0.5% | 131 | 47.4%, 50.5%, 51.0% |
| Best individual | 0.5% | 131 | 48.4%, 49.5%, 52.1% |
| Weighted directions | 2% | 293 | 47.9%, 54.2%, 52.1% |

Wider probes produced **2.24 times as many distinct games** at the same screening cost. We counted distinct opening and continuation combinations within each generation, then summed the counts. Greater variety gave us more behavior to compare. Its effect on strength remains open.

The second wide-probe challenger passed the promotion threshold with 52/96 points. Only six opening pairs had unequal scores. Both models scored 12/24 against v2. The challenger then lost the transfer match 9/24, so the parent stayed. A separate 200-game searchless audit on new openings returned 74 wins, 46 draws and 80 losses (48.5%). The three pilots and audit totaled 2,864 games. No challenger passed every check.

### Completed 20-generation run

In `out/evolution_v2` (seed 721), all 20 proposals failed the searchless promotion test. The final net matched the original v3 checksum. This gave us 20 separate attempts to improve the same parent. We never reached the historical or eight-evaluation checks, and the runner skipped the final self-match.

Each attempt tested four mirrored directions at 2% on 16 screening openings against v3 and v2. The proposed update was capped at 0.5% per policy matrix. Each challenger then faced v3 on 128 fresh opening pairs. Of 15,360 games, 10,240 were screening games and 5,120 were promotion games.

| Promotion pair outcome | Pairs | Share |
|---|---:|---:|
| Identical moves through the end of both games | 1,909 | 74.57% |
| Different moves, same points for both players across the pair | 369 | 14.41% |
| Challenger won the pair | 140 | 5.47% |
| Parent won the pair | 142 | 5.55% |

I checked the moves and recomputed all 20 paired tests from the saved promotion logs. The challengers collectively scored 2,567/5,120 (50.14%, +1,900 =1,334 −1,886). Eleven challengers finished above 50%, eight below and one level. A descriptive 95% interval for the mean challenger score was 49.64–50.63%, resampling whole generations 100,000 times with seed 721. This estimates the proposal method’s performance across these attempts, not the strength of any one net.

Only generation 2 reached 52% (52.15%, paired p = 0.02094 against the planned cutoff of 0.0025). Among the 651 pairs that diverged, the median first difference came after 39 identical plies beyond the ten-ply opening. Just 282 of 2,560 pairs supplied directional evidence. The strongest reason to try behavioral diversity next is that the small inherited updates rarely changed a game. A useful experiment would vary the step cap while fixing the probe radius and opening schedule, measure divergence during screening, then keep the existing promotion criteria on untouched openings.

### Balanced opening pairs

The original arena already swapped colors after five full moves. We added `--balanced` to [the revised runner](../../../experiments/evolution/README.md#balanced-starts-after-1012-full-moves) and tested a later start. The frozen v3 policy generated positions after 10, 11 or 12 full moves. Stockfish 19 screened them at 20,000 nodes, keeping evaluations within ±30 centipawns. The book contained 83, 85 and 88 starts at those lengths respectively. Both players received the same move history.

We froze the rejected generation 2 challenger from `robust-wide` and played it against v3 without search. Each sampler used seed 90831 and produced 256 distinct positions. The samplers generated different positions, so this comparison measures the combined change in length and filtering. We then rechecked both books at 100,000 Stockfish nodes without changing the matches.

| Measure | Original starts | Balanced starts |
|---|---:|---:|
| Median absolute evaluation at 100,000 nodes | 35 cp | 15.5 cp |
| Positions within ±30 cp at 100,000 nodes | 113/256 | 218/256 |
| Positions within ±50 cp at 100,000 nodes | 170/256 | 253/256 |
| Identical continuations after swapping colors | 204/256 | 200/256 |
| Pairs won by either model | 27/256 | 24/256 |
| Challenger wins / draws / losses | 182 / 147 / 183 | 193 / 129 / 190 |
| Challenger score | 49.90% | 50.29% |
| Lily evaluations during play | 50,226 | 44,669 |

The later starts were closer to equal on the deeper check. With this challenger, the two models still played identical moves in 78% of the balanced pairs. The 11% reduction in Lily evaluations excludes opening generation and Stockfish screening. All 1,024 games passed replay checks.

A separate one-generation pilot using the new book played 256 games with seed 418, two directions, eight screen openings and 64 promotion pairs. The proposal scored 51.56% with ten unequal pairs (p = 0.2666). The ancestor stayed. Verification regenerated the book and replayed all games.

## V4 behavioral evolution

[The V4 runner](../../../experiments/evolution/v4.py) measures actual move changes, adjusts mutation size and maintains three separate populations. This lets a locally selected child reproduce even when its population is temporarily weaker than the champion. Each population can also drift away from useful play. The global champion still has to pass the paired match and regression checks.

The pilot used `python3 v4.py --out out/v4-pilot --balanced --generations 6 --interval 3 --pairs 2 --probes 192 --openings 5 --promotion 48 --guard 12 --holdout 24 --seed 841 --workers 8`. All games were searchless. Stockfish screened the opening book. The 192 fixed probe positions were separate from the match starts, with 103 positions for White and 89 for Black.

At the initial 1% step, only 20 of 72 mutations changed the required 4–9 decisions relative to their own parent. **52 needed resizing.** All 72 eventually qualified at sizes between 1% and 8%. Across 151 measurements, 74 changed too few moves and five changed too many. Each selected parent reproduced within its population. The pilot played 720 screening games against v2, 60 games between population leaders and 192 promotion games against the champion.

| Generation | Nominee | Score | Pairs with a winner | Identical continuations | One-sided paired p |
|---|---|---:|---:|---:|---:|
| 3 | Score | 51.56% | 22/48 | 10/48 | 0.3817 |
| 6 | Forcing | 47.40% | 27/48 | 1/48 | 0.7733 |

Both failed the 52% and p ≤ 0.025 requirements. Generation 4 still used the three generation 3 leaders as parents. The eight-evaluation guard and final holdout never ran. The champion matched the original v3 checksum.

**49 of 96 pairs (51.0%) produced a winner**, compared with 282 of 2,560 (11.0%) in the earlier 20-generation run. This comparison spans different opening books, opponents, step sizes, selection methods and numbers of generations. It cannot establish which change mattered or whether the models became stronger.

The forcing and quiet preferences changed three of twelve specialist selections relative to picking the top scorer from the same children. A separate check used 512 new positions (seed 5841, excluding both books). The original v3 chose a check or capture 162 times, the score leader 166 times and each specialist 161 times. The forcing and quiet leaders differed from v3 on 31 and 27 moves respectively. The two specialists showed no separation on this measure outside the selection probes.

## Further experiments

The runner supports fixed selection and transfer budgets. V4 tests some of the ideas below. A staged search curriculum, a diversity archive and training on specialized position sets remain open.

### 1. Curriculum evolution — does intuition survive search?

Evolve one lineage through searchless play and then 4, 8, 16 and 64 evaluations per move. Keep a second lineage at a fixed budget as a control. At each transition, freeze the parent and test both lineages at the old and new budgets. Use the same opening pairs for the comparison and new ones for the next decision.

**Success criterion:** improvement at the target search budget on untouched games without losing the original searchless advantage. Match total neural evaluations across lineages and report game counts too. Otherwise the more expensive schedule gets a hidden compute advantage.

### 2. Behavioral diversity — can we get more evidence per game?

Measure how often siblings choose different moves on a fixed set of positions, how many distinct games they produce, and how many opening pairs break even. When two probes behave almost identically, try another direction before spending a full tournament on them. Keep a small archive of strategically different opponents for screening.

**Success criterion:** more informative opening pairs per thousand evaluations and stronger fresh-opening scores. Use diversity to choose what to test. Award promotions on chess results so that unusual losing moves cannot earn a survival advantage.

### 3. Co-evolving specialists — do different environments teach transferable skills?

Maintain separate populations for tactical attacks, difficult defenses, simplified endgames and general play. Start games from curated positions with history where available. Alternate specialist rounds with cross-population matches and preserve the best historical opponents. Pair colors and compare each candidate with its parent on identical positions so a favorable starting side cannot decide the tournament.

**Success criterion:** gains on unseen positions from the specialist’s domain that survive a general-play regression check. Split positions by source game before sampling to keep adjacent positions from leaking into evaluation. Test specialists as opponents before considering any weight merging or distillation.

## Where to find the evidence

See the [experiment README](../../../experiments/evolution/README.md) for commands, dependencies, replay verification and resume instructions. The following paths are relative to `experiments/evolution/out/`. These generated files are local and ignored by Git.

- `pilot/`, `instinct/`, `retest/` — first tournaments, checkpoints and PGNs.
- `evolution50/results.jsonl` and `evolution50/parent-rematches.csv` — generation standings and paired rematches.
- `robust-pilot/`, `robust-winner/`, `robust-wide/` — stage records, decisions, verified PGNs and summaries.
- `robust-wide/audit/` — the rejected challenger and its independent retest.
- `evolution_v2/` — completed 20-generation run, including the promotion game logs and summary.
- `balanced-comparison/` — comparison script, paired match logs, PGNs and 100,000-node rechecks. The weights are in `robust-wide/audit/candidate.bin`.
- `balanced-pilot/` — one generation with Stockfish-screened openings.
- `v4-pilot/` — six generations, move probes, population weights, verified PGN and `style-audit.json`.

The experiment has left the original nets and production engine defaults unchanged.
