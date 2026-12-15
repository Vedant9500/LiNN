# Regression case: Nf6+ sacrifice blindness (2026-12-10)

Quality regression marker — a position where the lily_v2 net +
Mode C search systematically talks itself into a losing sacrifice.
Use it to judge future nets/search changes (does the move flip to
Rxe1 without breaking puzzles/match results?).

## Position (White to move, move 20)

```
FEN: r1q2bk1/2pb1ppp/2nn4/p2N2B1/P7/1pPB1NQ1/1P3PPP/2KRr3 w - - 0 20
```
```
r . q . . b k .
. . p b . p p p
. . n n . . . .
p . . N . . B .
P . . . . . . .
. p P B . N Q .
. P . . . P P P
. . K R r . . .
```

Game prefix (C400-rootQ White vs Stockfish3000 @650ms, seed777;
19...Rxe1 just captured the e1 rook):

```
1. e4 e5 2. Nf3 Nf6 3. d4 exd4 4. e5 Ne4 5. Qxd4 d5 6. exd6 Nxd6
7. Nc3 Nc6 8. Qa4 Be7 9. Bf4 Bd7 10. O-O-O O-O 11. Nd5 Re8
12. Bd3 Bf8 13. Bg5 Qc8 14. Qf4 Re6 15. Qg3 a5 16. a3 b5
17. Rhe1 b4 18. a4 b3 19. c3 Rxe1 20. Nf6+ gxf6 21. Bxf6+ Bg4 ...
```

## Expected vs actual

- **Stockfish (depth 22): `20.Rxe1` (d1e1), +116cp.** After
  `20.Nf6+ gxf6 21.Bxf6+`, SF's best defense is `21...Bg4!`
  (d7g4, interposes on the queen's g-file vs the discovered check),
  +416cp for Black.
- **LiNN Mode C (lily_v2): `20.Nf6+` (d5f6)** — knight sacrificed
  for a pawn; loses ~421cp (SF depth 18: +111 -> -310). Reproduces
  in isolation at budgets 400, 1600, and 4000 (fresh UCI process,
  `position fen ...`, `go nodes N`), so it is not reuse/history.

## Root-move telemetry (LINN_C_DEBUG_ROOT=1)

```
nodes 400:   d5f6  visits=324  Q=0.579  prior=0.6930  chosen
             d1e1  visits= 66  Q=0.540  prior=0.2228
nodes 4000:  d5f6  visits=2669 Q=0.513  prior=0.6930  chosen
             d1e1  visits=1287 Q=0.528  prior=0.2228
```

Diagnosis (2026-12-10): policy prior 0.69 on the sac (net pattern:
knight sac + bishop recapture opens Qg3's g-file discovered check);
leaf values after `...Bg4` still ~0.51 for White vs SF −416cp, so
search cannot out-vote the net — a value/policy blindness, not
movegen/pin blindness (`...gxf6` is legal in-tree). Secondary:
robust-Q eligibility (≥½ max visits) excludes Rxe1 at 4000 despite
its higher Q (1287 < 1334 needed).

## Tracking test

`fast_search::tests::regression_nf6_sac_blindness` is `#[ignore]`d
and asserts the *correct* move (d1e1). Run with
`cargo test --release --lib regression_nf6_sac_blindness -- --ignored`
to check status; un-ignore it when a future net/search passes.

## Status update (2026-12-11, root-choice investigation)

- **Update later same day: recursive-mean backup (β=0) became the default**
  after the §15 gates (blindspots 22/35 clean, full-1000 977, hard-set
  22/263 solves, calibrated matches +8.5pts/120g pooled). Default search
  (robust-Q mode 1 + recursive backup, 4000 nodes, v2 net) now **picks
  `d1e1`** — verified on the rebuilt release binary; opt-out
  `LINN_C_RECURSIVE_BACKUP=0` restores the sac. The ignored test above
  (budget 400) also still fails by design: at 400 nodes the sac's Q is
  genuinely higher (0.579 vs 0.540), so no pool rule can flip it there.
  (Earlier same-day state, for the record: default picked the sac.)
- At 4000 nodes the correct move's Q *is* higher (0.528 vs 0.513) and is
  excluded only by the half-max pool gate (1287 < 1334 visits). Root
  modes 2 (absolute visit floor), 3 (top-3 pool), 4 (minimax re-scoring)
  and 5 (LCB on fresh-visit deltas) all flip it to `d1e1` under
  `go nodes 4000` (env `LINN_C_ROOTQ=2|3|4|5`).
- The cheap material-AB veto (`LINN_CHEAP_VETO=1`, threshold 100cp) also
  flips it at default mode 1: cheap scores Rxe1 −55cp vs sac −260cp at
  depth 5 (margin 205cp).
- Modes 2/5, the floor, and the veto remain non-default experiments:
  full-1000 puzzle gate + paired matches showed no aggregate gain for
  them (see `docs/archive/2026-12-v3-investigations/root-choice-blindness-investigation.md` §14–15). The
  test stays ignored until a default config passes it at its stated
  budget *and* clears the puzzle/match gates (the 400-node budget is
  the blocker, not the 4000-node behaviour, which now passes).
- Related: on the predecessor engine's `blindspots.epd` avoid-move set
  (35 positions), default LiNN v3 @4000 nodes avoids the annotated bad
  move in only 21/35 — blindspot behaviour is broader than this one
  position; see investigation doc §14. The experimental package
  (mode5 LCB + floor + veto@100) avoids 24/35 there (flips 5, regresses
  2) — directional only, not gated.
