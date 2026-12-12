# Where Lily loses the two exhibition games

Follow-up to [the investigation](root-choice-blindness-investigation.md), especially §§15–17. I used revision `f26b1da`, Mode C defaults with `nets/lily_v3.bin`, and the PGNs ending in `175849` and `181949`. Each replay started in a fresh process with the recorded moves through the preceding ply. Fixed NN budgets isolate the decisions from clock and tree reuse. They cannot reconstruct the original live tree. Stockfish 19 scores below are White-relative centipawns, and Q is Lily's expected score for the player making the move. These scales differ.

## Game 2 — one Black move changes two White decisions

Stockfish 19, one thread, fresh hash per position, gave the following comparisons.

| Position | Depth | Moves compared |
|---|---:|---|
| Before 31.Re6 | 21 | Be6 −14, c5 −21, Be4 −27, Re6 −107 |
| After 31.Re6 Qa1+ | 21 | Qf1 −108, Kg2 −529, Re1 −834 |
| After 32.Kg2 Nf5 | 20 | Be4 −550, Kh3 −610, Qf1 −615 |
| After 33.Be4 Nh4+ 34.Kh3 | 20 | Qh1 −604, Qg1 0, Qg7 0 |

The first row restricts MultiPV to those four moves. The others use unrestricted MultiPV 3. **32.Kg2 costs much more than 31.Re6.** White can still exchange queens with 32.Qf1 Qxf1+ 33.Kxf1 cxd5 34.Rxd6. In the game the queen stays on and reaches h1, threatening …Qg2+. 33.Be4 was Stockfish's first choice in an already lost position.

Lily initially gives Be6 the highest policy probability (39.2%). After 4,000 evaluations, Re6 has 3,467 visits and Q 0.570 against 258 and 0.432 for Be6. Removing the half-visits gate cannot make Be6 win this comparison. Follow the actual line deeper.

```text
31.Re6 Qa1+ 32.Kg2 Nf5 33.Be4 Nh4+ 34.Kh3
5r1k/1p5p/p1p1R1p1/8/1PP1Bp1n/P2Q1P1K/5P1P/q7 b - - 7 34
```

Lily reached this position 104 times from move 31, 490 times from move 32, and 2,919 times from move 33 (budgets 4,000 / 3,000 / 2,900). **Zero visits to 34…Qh1 in each search.** Even starting here as Black with 3,000 evaluations, Lily chose Qg7 and never tried Qh1.

The net puts Qh1 15th by prior (0.001828), with initial action value 0.0251. In `select_edge_c` the default unvisited estimate is at most max(0, 0.0251 − 0.05) = 0. The tiny exploration bonus has to beat moves already scoring well for Black. The first evaluation after Qh1 also gives White 0.942. This explains why simply trying each move once can fail.

### Controlled replay

In a temporary build, at the position above only, I returned the index of a1h1 at the start of `select_edge_c` when its visit count was below a chosen minimum and the edge was outside the cycle mask. All later selections, evaluations, backups and root decisions were normal. The minimum comes out of the same total budget.

| Minimum visits to Qh1 | White at 31 (4,000 evals) | White at 32 (3,000 evals) | Qh1 visits and Black Q from move 32 |
|---:|---|---|---|
| 0 | Re6 | Kg2 | 0, unseen |
| 1 | Re6 | Kg2 | 1, 0.058 |
| 8 | Re6 | Kg2 | 8, 0.226 |
| 32 | c5 | Qf1 | 836, 0.822 |

With the 32-visit minimum, the search from move 31 continued to 86 visits on Qh1 and scored it 0.900 for Black. Re6 fell to 0.399. A separate test just swapping the priors of Qh1 and Nf5 at that same Black node also produced c5 and Qf1. This isolates a missed reply inside the tree. Finding such replies without advance knowledge is still open. A general minimum of 32 on every move would quickly exhaust the budget.

## Both endings — the picker plays an unexamined move

| Replay | Budget | Simulations | NN evaluations | Actual bestmove | Longer defense per SF depth 14 |
|---|---:|---:|---:|---|---|
| Game 1, move 45 | 2,000 | 136,192 | 39 | Qa8 Qh1# | Kh4, mate in 3 |
| Game 2, move 47 | 400 | 33,792 | 33 | Qd4 Qg3# | Qe1 or Qh8+, mate in 3 |

Both replays reproduce the recorded final move. Every visited child was a proven Black win. The simulation cap fired while some moves were still unvisited. In `src/fast_search.rs` the interaction is as follows.

1. `select_edge_c` keeps spending simulations on solved children. Their exploration bonuses can still beat unvisited moves.
2. `expand_node_c` checks for mate in one only when the child is expanded. The untouched children have no solver result.
3. `pick_best_c` removes the proven losses. With no visits left in the pool it picks the highest prior among the untouched moves. Qa8 and Qd4 each had **zero visits**. The debug table normally hides these rows below the top 12. The printed PV started with Kh4 and Kg4 respectively.

To target this failure, check all legal opponent mates in one before accepting an unexamined finalist. If every move loses, retain defenses that delay mate. Skipping already solved children while unknown alternatives remain would also address simulation waste. Regression tests should require avoiding immediate mate when possible and cover a position where every legal move permits mate. This change would extend these games, with no evidence of a saved point.

## Game 1 — the race to control f5

Stockfish 19 restricted to b4 and h5 (MultiPV 2) also preferred b4 at depth 1 (+49 vs +26). At depth 10 it preferred h5 (−48 vs −126), and at depth 22 the gap was −14 vs −259. UCI depth 1 can include tactical continuations. It is a separate measurement from a single Lily evaluation.

After 30.h5 Ke6, **31.g4 controls f5**. At depth 20 Stockfish gave g4 −51, b3 −308 and Kf1 −311. After 30.b4 Ke6 31.b5, Black gets to f5 first. Stockfish gave 31…Kf5 −335. Lily's PV instead expected 31…Bc5, when Stockfish found 32.g4 at −33 in a separate search. These are estimates from different roots.

Lily at 6,400 evaluations ranked b4 first (5,679 visits, Q 0.425), h5 second by visits (176, Q 0.341). She tried …Ke6 4,794 times under b4. After 31.b5 she tried …Kf5 188 times and scored it 0.415 for Black. She also tried 31.g4 45 times after h5 Ke6. Two controls isolate the problem.

- Starting separately after b4 and h5 with 3,200 evaluations each, Lily chose Ke6 in both. Black Q was 0.571 after b4 and **0.728 after h5**. Equal search budgets still favored b4 for White.
- Forcing the first 1,600 selections of …Kf5 at the node after b4 Ke6 b5 within the 6,400 budget raised its Black Q to 0.501. Lily still chose b4. Prioritizing g4 after h5 Ke6 as well left b4 ahead 0.462 to 0.397.

Here both underestimating the king march and underrating the defense matter. I have not isolated a single missed reply that reverses the result in this game.

## Replay instructions

Build with `cargo build --release --bin uci`. For the move 32 baseline, run the following from the repository root with python-chess installed. The final path row prints the zero visits for a1h1. For move 31 change the ply count to 60, prepend `e1e6,f6a1,` to the path and use 4,000 nodes. For the endings use 88 plies of the first PGN and 92 of the second, with the budgets above and an empty path. To see all rows in a diagnostic build, remove `.take(12)` from the debug root print loop.

```python
import os, subprocess
import chess.pgn

with open("games/stockfish_vs_lily_20261211-181949.pgn") as f:
    moves = list(chess.pgn.read_game(f).mainline_moves())[:62]
env = dict(os.environ, LINN_C_DEBUG_ROOT="1", LINN_UCI_STATS="1",
           LINN_C_DEBUG_SUBTREE="g1g2,d6f5,d5e4,f5h4,g2h3,a1h1")
with subprocess.Popen(["target/release/uci", "--net=nets/lily_v3.bin"],
                      env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      text=True) as p:
    print("position startpos moves", *moves, file=p.stdin)
    print("go nodes 3000", file=p.stdin, flush=True)
    for line in p.stdout:
        if line.startswith("bestmove"):
            print(line.strip())
            break
    print("quit", file=p.stdin, flush=True)
```

## Resolution (2026-12-12, later same day)

Both findings above were independently re-verified on revision `f26b1da` (baselines, SF scores, and the Qh1 32-visit intervention reproduce bit-identically), then acted on:

1. **Picker bug — fixed and committed (`5a4baee`).** `select_edge_c` now skips proven-Win children while a selectable unproven sibling exists; `SolverC` is `Win(u8)`/`Loss(u8)` with mate-distance propagation (`Win = 1+min(child Loss)`, `Loss = 1+max(child Win)`), and `pick_best_c` takes the fastest mate when winning and the **longest** mate when everything is proven lost; zero-visit finalists are mate-in-1 audited before being played. Both endings now pick the longest defense (`45.Kh4`, `47.Qe1`) and terminate in ~50 sims once the root is proven, instead of 136,192/33,792 sims for 39/33 NN evals. See investigation doc §18 for gates (lib tests 111→113 with the §19 additions, puzzles subset misses identical to HEAD, hard-263 +3 paired).
2. **Qh1 follow-up — swept, nothing defaulted (`46b4d51`, investigation §19).** Two corrections/updates to the framing here: (a) `34…Qh1` is **not a check** (python-chess `gives_check=False` — queen lands h1 two squares from Kh3 with a pawn on h2 between), so the tactical class is *queen landing within Chebyshev 2 of the enemy king*, not checks only. (b) Soft fixes do not bootstrap it: policy temperature ≤2.2, `LINN_C_Q_ALPHA` 0/0.3, and log-c_puct alone/combined leave Qh1 at 0 visits (best combo: 1 visit, then starved on the 0.058 leaf). A tactical-reply visit floor at principal opponent nodes (depth≥4, ≥50% parent share) + β4 softmax backup flips `32.Kg2→32.Qf1` organically (Qh1 641v, recQ 0.734), and β4 alone flips it with Qh1 still at 0 visits; `31.Re6` never flips (closest margin 0.474 vs 0.467). However β4 is **match-negative** (calibrated SF5000 60g paired-seed: 0.308 vs 0.450 baseline) with the known β-family blindspot regressions (a1d1/e4d5), despite hard-263 gains (33 vs 25 @400) and neutral full-1000 (976). Per the §15 adoption discipline, β>0 and the floor ship env-gated only (`LINN_C_BACKUP_BETA`, `LINN_C_OPP_TACT_K/_MINV/_MINDEPTH`, `LINN_C_POLICY_TEMP`, `LINN_C_CPUCT_LOG`); defaults unchanged. Finding 3 (b4) stands as written — no allocation rule flips it; the remaining lever is directed training data (DAgger-style cooldown).
