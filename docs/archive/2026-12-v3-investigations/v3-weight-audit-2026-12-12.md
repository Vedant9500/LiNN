# Lily v3 weight audit and policy edit, 2026-12-12

The experimental net `nets/lily_v3_edit.bin` reproduces three desired decisions
in the two [replay games](root-choice-replay-2026-12-12.md) at the specified
budgets. Keep it experimental. The edits use two examples from those games,
so the replays measure targeted behavior. They cannot establish a strength gain.

## Weight integrity

I re-exported `/mnt/games/lily_v3/runs/s2-tail/final.pt` with
`training/export_v3.py --stage1 --int8`. It matched `nets/lily_v3.bin`
byte for byte. All 164 tensors and 18,944 quantization scales were finite,
all scales positive, and no matrix rows entirely zero. The same finite-value
and zero-row checks passed for the edited v3 and the 151 tensors of v2.

I also exported the same checkpoint with `--stage1` only. In the Rust engine
the Qh1 prior was 0.205% in FP32 and 0.183% in INT8. Immediately after Qh1,
White's static expected score was 0.943 and 0.942 respectively. Both are
severely overoptimistic. On the first 600 puzzle positions after the opponent's
move, the mean absolute expected-score difference was 0.0048 and the top
policy move differed 6 times. Quantization alone cannot explain this miss.

## Training bug

The generator and `src/prep_v2.rs` store the result from the side to move's
perspective as 0 loss, 1 draw, 2 win, 255 missing. The training code used the
byte directly as an index into [win, draw, loss]. That reversed the 20% game
component in both the WDL target and the scalar expected score. For a neutral
teacher and a win, the scalar target used to be 0.4 and should be 0.6.

I corrected the mapping in `training/loss_v3.py` and tested all four cases
through the record unpacker in `training/test_v3.py`. Existing shards need
no conversion for this change. The local self-play training shard contains
15,663 losses, 8,542 draws and 15,820 wins, all with valid teacher scores.
The 31,483 decisive rows are affected by the old loss. The SF-only, Q and
policy targets do not directly use this blend. No causal link to these games
has been established. The existing checkpoint and the policy edit have not
been retrained with this correction. Swapping model output classes would
also reverse the correctly ordered 80% teacher contribution.

## Weight edit

I used the Rust INT8 trunk's normalized square activations. The two target
moves are a1h1 after 34.Kh3 and h4h5 before 30.b4. No move lookup is needed
in the engine. For each target I constructed one rank-one update per policy
matrix. For a source or destination activation x, the input direction was
(C + λI)⁻¹x normalized to have dot product 1 with x. C is the uncentered
second moment over corresponding legal move slots and λ is 0.0005 times
the mean diagonal. Calibration used positions from ply 40 onward in the
two games and the final 1,800 puzzles after the first move, excluding the
four replay roots from the game sample. Underpromotions were omitted.

For each update I chose a shared unit output direction minimizing the mean
squared first-order change in legal logits on that sample, using the lowest
eigenvector of the response second moment. I solved the quadratic for the
amplitude to raise the isolated target logit by 6.9 for Qh1 and 6 for h5.
The two updates were summed before rounding to FP32. The frozen factors in
`nets/lily_v3_edit.json` reproduce the binary with `training/apply_v3_edit.py`.
Relative Frobenius norms of the changes were 1.198 for pq and 0.509 for pk.
These are substantial changes despite the low rank. All other tensors are
unchanged. Value, error, SF anchor and legal Q outputs matched exactly on
605 tested boards. The top policy move changed on 13 of the 600 puzzles.

## Measured results

Current Mode C defaults, fresh processes with game history, NN evaluation
budgets. No forced visits or search overrides.

| Decision | Budget | Base | Edited |
|---|---:|---|---|
| Game 1 move 30 | 6,400 | b4 | h5 |
| Game 2 move 31 | 4,000 | Re6 | c5 |
| Game 2 move 32 | 3,000 | Kg2 | Qf1 |

Qh1 prior rose to 40.67%. Starting at move 32 it received 848 visits and
Black Q 0.780. The Qh1-only variant also chose c5 and Qf1 at these budgets.
The combined net still chose Re6 at 400 evaluations, switching to c5 at
1,600 and 2,985. The h5 prior rose from 12.52% to 95.44%. At 12,000
evaluations h5 won on visits (11,143 vs 695) despite a lower Q than b4
(0.269 vs 0.389). This is a policy intervention. The endgame evaluation
remains suspect.

Using `target/release/puzzles_fast` on `/mnt/games/linn-trackb/data/puzzles.csv`:

- Mode C, first 200, 400 evaluations, 8 workers. Base 195, edited 194.
  The extra miss was zero-based index 149. No gains.
- Searchless mode s1, rows 601–2600 (one-based, excluding header).
  Both solved 1,540/2,000 with 25 gains and 25 losses.

No match or Elo estimate. For the next comparison, isolate the corrected
training loss from the policy edit by starting from the original checkpoint.
