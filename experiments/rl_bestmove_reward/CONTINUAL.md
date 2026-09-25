# RL Best-Move Reward — Continual (Shadow-Learner)

Champ stays frozen and keeps playing; learner trains in the shadow.
Precedent: HANDOVER G2 retrain pipe (cross-mix → rescore 8% →
filter → balance → replay → puzzle/aug → split → warm-start).

## Roles
- **Champ (frozen):** plays league/H2H games only. Never trains.
- **Shadow learner:** trains on champ + own games; never plays rated.
- **Curriculum vs SF:** champ-vs-SF spar games depth 4 → 12 as
  learner H2H climbs (see ROBUSTNESS Elo-curriculum).

## Learner memory (anti-forget)
- **Ring buffer 20k** recent positions (own + champ games, G-tagged).
- **EWC λ=1e3–1e4:** Fisher on anchor (champ) weights; sweep log-scale,
  keep smallest λ that holds tactics (WAC/mini/blind per R9.2).
- **LoRA rank-8:** policy/value adapters only; base frozen. Nightly
  merge test: merged vs adapter H2H must be Elo-neutral.
- **Replay keep=3:** `--replay-gens=3` (`league.py assemble_replay`);
  G2 lesson — members copied without snapshots train gen-only
  (HANDOVER: m2 `replay/m2/` empty). Snapshot before first train.

## Promotion (only via R9)
Per `docs/08_SELFPLAY.md` R9 + GOAL.md: H2H +100 Elo (60-game paired,
95CI>0) + tactics no-regress + handicap ≥40% + Pareto + budget.
Loss/MAE never promotes. Learner replaces champ only on ALL-green.

## Robustness extras (folded from ROBUSTNESS.md, ranked)
1. Tactics ladder: WAC/blind/mini every gen, blocks solver drift.
2. Fortress relabel: SF-d12 decisive→draw overturn relabels R_term.
3. Brilliance bonus: +1.5 cap 2/game keeps sharp gradient vs draw satisfice.
4. Opening diversity: track BookLine exits, entropy floor vs line-collapse.
5. Anti-stall: repetition-seeking when losing -0.5, no draw credit when lost.
6. TB drills: KPK/KQK slice with TB truth as R_term override, tiny share.
7. Elo-curriculum: spar depth 4→12 + handicap proof gates each step.
8. Time-management: sims/ms ratchet, reward scaled by cap_ok, over-budget 0 to mean.
