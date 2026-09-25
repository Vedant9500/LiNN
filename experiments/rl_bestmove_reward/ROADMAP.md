# RL Best-Move Reward — Roadmap

Formula A: `R=clip(sum r_move,-4,+4)+R_term`, win+4/draw+0.2/loss-4/mate+1.
GRPO K=8 first, PPO fallback; SF-d6 dense + SF-d12 sparse 8% quota.

## P0 Baseline (night 1)
Pin SF version/depths/threads/hash; record H2H + WAC/blind/mini scores.
Gate: harness green, no src/tests/CI edits.

## P1 Reward + SF scorer
Build `sf_spar.py`: d6 every move (~1ms) + d12 flagged 8%; README tiers.
Verify P1/P2 props: 3-blunder draw<0, win+brilliant>>draw.
Gate: scorer repro + 2ms/move amortized.

## P2 Hybrid data
Self-play 55-60 / cross 15-20 / LTC-elite 15-20 / C-distill 5-8, puzzles<=15
blunders<=7; G-id disjoint + R4 truth + filter/balance (see Appendix).
Gate: split overlap 0, wdl-weights correct.

## P3 Continual shadow
Frozen champ plays; LoRA-r8 learner + EWC 1e3-1e4 + replay keep=3 + 20k ring.
Curriculum spar depth 4->12 as H2H climbs. Promotion only via R9.
Gate: H2H 95CI>0, merged-vs-adapter Elo-neutral.

## P4 Robustness (ranked 8)
Tactics ladder, fortress relabel, brilliance+1.5 cap2, book entropy floor,
anti-stall -0.5, TB KPK/KQK drills, Elo-curriculum, sims/ms ratchet.
Gate: WAC no-regress + handicap>=40% + budget.

## Gates / Costs / Risks
Gates: H2H CI paired 60-game; WAC no-regress; budget/sim cap_ok.
Cost: RTX4060 ~1-2h/night (canary+retrain); docs-first.
Risks: draw-hack (blocked by +0.2), self-grade (never own-eval), line
collapse (entropy floor), forgetting (EWC+replay), solver drift (ladder).

## Appendix — DATA.md folded (file removed for 5-path budget)
Self-play 55-60% selfplay.rs; cross 15-20% league.py --cross-frac=0.2;
LTC/elite 15-20% scale2c.sh; distill 5-8% T~150-200cp; puzzles<=15%
puzzle_mix.py TAG==puzzle wdl0; blunders<=7% blundermine.py d12.
Invariants: G-id disjoint split_games.py; R4 PGN truth; filter then
balance thirds (puzzles passthrough); replay-gens=3, snapshot bal.txt.
