# Regression case: Nf6+ sacrifice blindness (2026-12-10)

Quality regression marker — a position where the trackb2-s2 net +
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
- **LiNN Mode C (trackb2-s2): `20.Nf6+` (d5f6)** — knight sacrificed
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
