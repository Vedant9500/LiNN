# 01 — Guarded design: the net never learns the rules, it obeys them

Principle: **rules are code, strategy is learned.** Nobody in SOTA trusts the
net for legality (AlphaZero, Lc0, CrazyAra, Chessformer all mask). Sequence-only
nets need 35M params to hit 99.99% legal — we get 100% with 0 params by masking.

## Ground truth

- Movegen: `cozy-chess 0.3.x` (600M nps, magic/PEXT bitboards).
  `RUSTFLAGS="-C target-cpu=native"`. Fallback `shakmaty` only for FEN edge cases.
- Caller guarantees legal input to eval; `expect()`s are loud guards.
- UCI strings are never emitted by the net — only square pairs from the
  legal-move list.

## Input encoding (side-to-move oriented)

Copy AlphaZero/Lc0, trimmed for laptop:

- 12 piece planes × 8 history (current + last 7) = 96 planes.
- + side-to-move (all-ones/zeros), castling rights (4), 50-move count (1),
  repetition count (2: 1x/2x), en-passant file (1) = ~9 aux.
- Total **8×8×112** float (or int8). History gives repetition detection and
  the only "memory" a Markov game needs (ablation: −50–100 Elo without it).

No piece-square tables hand-fed; no material counts. Net learns those.

## Policy head (1968, not 4672)

- AlphaZero 4672 = 56 queen-slides + 8 knight + 9 underpromo.
- LiNN uses the **1968 enumeration** (all from-to + promo piece, illegal
  combos never indexed): smaller last layer (1968 × 256 = 0.5M vs 1.2M).
- Forward: logits[1968] → gather legal indices → softmax over legal only →
  sample/argmax. Loss = cross-entropy over legal moves only.
- Value head: WDL 3-way (win/draw/loss) + moves-left scalar (stabilizes value,
  copied from Lc0/CrazyAra). Loss = MSE on game result + CE on WDL.

## Auxiliary heads (the "tactics + memory" pressure, via gradient)

- `legal-KL` head (optional, from Plynder 2025): predict legal-move
  distribution; 7.7× faster rule convergence, dense signal every ply.
- `material-count` + `moves-left`: cheap, +tactics stability.
- Repetition/50-move heads: the explicit "memory" pressure — net must predict
  draw-by-repetition from history planes.

## Metrics (always logged)

- `illegal-attempts` (top-1 pick illegal before mask), target <0.1%.
- `fallback-rate` (had to play random legal because top-k all illegal).
- `repetition-detection acc`, `castling-rights acc` on holdout.

## Phase 0 acceptance

Masked-random policy (uniform over legal) + `cozy-chess` plays 100 full games
vs itself with 0 illegal moves, 0 panics, PGN archived. No weights needed.
