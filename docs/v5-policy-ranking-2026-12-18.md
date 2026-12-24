# v5 Flash policy ranking pilot · 18 December 2026

**Status note (2026-12-24):** completed pilot; both variants were rejected
and the then-default (pre-FT v5 tail, the "original" below) retained *at
that time*. The default v5 Flash has since changed to the `sp512`
fine-tune (`nets/lily_v5_flash.bin`, public at
https://huggingface.co/vedant95/lily-v5-flash) — see its provenance.
Measurements below are unchanged historical results vs the pre-FT tail.

The original v5 Flash tail model scored 42.0% against TinyPawn David in 1,000 searchless games with history. I tested whether giving the better move more weight in near-equal positions could improve game play while keeping a single inference per turn. The most accurate variant gained 65 first choices on 25,037 held-out positions. Keep the existing model as the default until a game test establishes a gain.

## Training

[The pilot](../training/tune_policy.py) starts from the tail EMA and trains only the weights and biases of `pq` and `pk` (6,208 parameters). I verified all other tensors against the parent. Re-exporting the starting checkpoint reproduced the original Stage 1 INT8 binary byte for byte. No changes to move selection, history handling, model architecture or search are needed.

Both arms saw the same 512,000 clean positions, order and mirror draws. The sampler verifies the original holdout index and samples disjoint rows from the checkpoint's first source, the HF MultiPV training shards. Half the sample was drawn from eligible positions and half was unfiltered replay including tactical positions. In total 291,562 rows qualified. Each arm ran 1,000 AdamW steps at batch 512, with 20 steps of warmup, peak LR 0.00015 and linear decay over the last quarter.

- **Control** continues the parent loss on this data.
- **Ranked** applies the [optional target mix](../training/loss.py) to positions with at least two scored principal variations, at least 48 units of non-king material, first evaluation within ±30 cp and a top-two gap of 0–99 cp. Any scored mate or tablebase value disqualifies the row. The new distribution uses softmax over sigmoid(0.00368208 × cp) divided by 0.02. The pilot blends it 50/50 with the old distribution inside the existing PV mass. Hard-negative probabilities stay fixed. The default mix is zero.
- **Delta** adds the ranked update minus the control update to the parent. I tried this after both direct fine-tunes lost puzzle accuracy. It is an exploratory way to cancel changes shared by the two runs, including changes from sampling a different data mix. It requires no additional training.

## Results

I used the exported INT8 models for all metrics. The close-position test uses 25,037 eligible validation rows after excluding the 12,000 rows initially sampled for diagnosis. Top one means matching the first recorded move among legal moves. The pair column counts how often that move outranked the recorded runner-up. Equal centipawn scores are included and can have multiple good moves.

| Model | Top one | Pair | DM10k puzzles | Fixed openings vs David, W/D/L | Score |
|---|---:|---:|---:|---:|---:|
| Original | 41.20% | 62.25% | 77.76% | 109/138/153 | 44.50% |
| Control | 41.12% | 61.98% | 76.94% | 99/146/155 | 43.00% |
| Ranked | 41.43% | 62.23% | 77.00% | 109/140/151 | 44.75% |
| Delta | 41.46% | 62.44% | 77.83% | 102/139/159 | 42.88% |

For gaps of 20–39 cp, Delta improved top-one accuracy from 52.91% to 53.49% on 3,799 positions. For gaps of 40–99 cp the difference was only four additional matches across 2,783 positions. A stronger preference for a labeled move does not guarantee a stronger continuation.

I also revisited 227 positions from the original games where Flash and David disagreed on moves 5–10. On 18 of those boards the earlier offline Stockfish 19 check favored David's move by more than 20 percentage points of expected score (6,500 nodes per resulting position). Both new policies repeated the original choice on 16 of those 18 boards, including 6.Qxb7 in seed 42, zero-based game 4. This is a small diagnostic sample. It suggests targeting high-cost errors in a follow-up, with independent games for evaluation.

The fixed-opening experiment starts after eight full moves. I shuffled the first 1,500 games of the local 8moves_v3 book with seed 1729, deduplicated by the position after 16 plies, skipped the first 150 positions used in earlier experiments and used the next 200. Each model played both colors against David with deterministic moves and Flash's existing repetition guard. The estimated changes against the original were +2 Elo for Ranked (95% paired bootstrap interval −29 to +33) and −11 for Delta (−36 to +13). Resampling units were whole openings with both colors.

### Original sampled openings

I repeated the original David protocol with the two candidates, using 500 games per seed, temperature 0.5 for the first eight plies and the existing repetition guard. The original numbers come from the two archived runs. All four new runs reported zero history fallbacks.

| Model | Seed 42 | Seed 43 | Combined W/D/L | Score | Elo vs David |
|---|---:|---:|---:|---:|---:|
| Original | 41.6% | 42.4% | 227/386/387 | 42.00% | −56 |
| Ranked | 37.5% | 35.2% | 170/387/443 | 36.35% | −97 |
| Delta | 41.9% | 41.6% | 260/315/425 | 41.75% | −58 |

Delta converted some draws into decisive results, with 33 more wins and 38 more losses in aggregate. Its estimated change was −2 Elo against the original (95% bootstrap interval −40 to +38). Ranked lost about 41 Elo (−84 to −0.4). The bootstrap groups games by the board after eight plies across both models. Identical seeds can produce different opening positions when policy logits change. These estimates apply to the sampled-opening protocol. The fixed-opening experiment above bypasses that phase.

**Decision** — Retain the original. The small increase in first-move accuracy did not improve game results. The next test should focus on costly early errors using separately collected positions and stronger move labels, with both opening protocols kept for evaluation.

## Reproduction

Run from the repository root with the original local checkpoint, shards and holdout index available. Use a fresh output directory. The pilot enables the repository's thermal guard on CUDA and also accepts `--device cpu` for small smoke runs.

```bash
out=target/v5-policy-repro
python training/tune_policy.py /mnt/games/lily_v5flash/runs/v5-main250m-tail/ema_final.pt "$out"
for arm in control ranked delta; do
    python training/export.py "$out/$arm.pt" "$out/$arm.bin" --stage1 --int8
    target/release/puzzles_fast "$out/$arm.bin" /mnt/games/linn-trackb/data/puzzles.csv --mode=s1 --workers=4
done
for arm in ranked delta; do
    for seed in 42 43; do
        python scripts/david_match.py --history --games 500 --seed "$seed" --net "$out/$arm.bin" --out "$out/$arm-$seed.jsonl"
    done
done
```

The local checkpoints, Stage 1 INT8 networks and checksums are in `training/runs/v5-policy-512k/`. I kept the raw game logs and diagnostic scripts in `target/v5-policy-512k/`. The fixed-opening driver is `gate.py` and the held-out move comparison is `more.py` in that directory. The starting INT8 SHA256 is `acfb3a99ae8d14660412780e87fd7b7823d79bd0e00600a600553e4772244718`. Delta is `91721b468730009eea63fb769ba09d176d76e470f194713e6f1e4570eeb2a7a7`.
