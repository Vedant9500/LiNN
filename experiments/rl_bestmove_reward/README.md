# RL Best-Move Reward — Goal (Formula A)

Teach the policy Stockfish best-move taste, not just loss avoidance.
Grounding: `src/policy.rs:51` masked policy, `src/board.rs:67-72`
cozy-chess legality, `training/blundermine.py` SF-d12 blunder rows.

## Properties (must hold)
- P1 anti-slop: 2–3 blunders or a loss = net negative episode.
- P2 anti-draw-hack: win / brilliant >> good-enough draw.

## Formula A (per episode)
```
R = clip(Σ r_move, -4, +4) + R_term
R_term: win +4.0 / draw +0.2 / loss -4.0; mate-delivered +1.0 extra
```

## Move tiers (cp-drop vs pinned SF best; mate overrides)
| tier | condition | r_move |
|---|---|---|
| best | drop ≤ 15cp | +1.0 |
| good | 15–50cp | +0.3 |
| inaccuracy | 50–100cp | -0.1 |
| mistake | 100–200cp | -0.5 |
| blunder | ≥ 200cp | -2.0 |
| mate-allowed | was-winning → lets mate escape | -3.0 |
| mate-delivered | plays mate | +2.0 |
| brilliant | SF PV sac/sharp kept ≤ 25cp (cap 2/game) | +1.5 bonus |

## Checks
- Loss + 0 blunders: 0 + (-4.0) < 0. Loss + 2 blunders: -4 - 4 < 0.
- 3-blunder draw: -4 (capped) + 0.2 < 0. Draw-hack blocked.
- Win + brilliant: ~+4 + 1.5 >> clean draw ~+0.2 + small Σ.
- Bare win (+4) >> draw (+0.2). Brilliant is bonus, not requirement.
- 2 blunders (-4) + win (+4) = 0; 3 blunders (-6 capped -4) + win = net negative

## Scope
- Research docs only. No src/tests/CI edits. Depths/pins per METHODS.md.

## Next steps (folded from NEXT_STEPS.md)
- Build order: sf_spar.py scorer first, then replay+KL+canary, EWC, LoRA nightly, TB drills last.
- sf_spar.py: SF-d6 dense + SF-d12 sparse 8% quota, pins depths/threads/hash, mirrors rescore.py.
- Cost: ~2ms/move amortized, 1-2h/night canary+retrain; docs-first, no src edits.
- Status 2026-09-25: all built (RESULTS.md). GRPO loop iters 1-6 done,
  H2H -76 -> -47 plateau ~-20, tactics pinned. Next: anti-draw pressure,
  then P2-hybrid retrain.
