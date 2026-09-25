# RL Best-Move Reward — Methods

## Algorithm order
1. **GRPO first (K=8):** group of 8 rollouts per opening line
   (`src/openings.rs`, `training/make_book.py` lines). Advantage =
   (R_i - mean) / std within group. No critic needed; fits 8GB.
2. **PPO second:** only if GRPO plateaus on credit assignment across
   long games. Clipped surrogate ε=0.2, same reward, critic = v_rl.
3. **RLVR puzzle slice:** verifiable win/loss on `training/puzzle_mix.py`
   rows (≤15% of batch, see DATA.md); binary reward, GRPO groups of 8.

## Reward oracles (never own-eval as reward)
- **Dense:** SF depth-6 every move (~1ms, local). cp-drop vs SF best
  → README tiers. Pinned thread/hash; log version in provenance.
- **Sparse:** SF depth-12 (~14ms) on flagged moves only, 8% quota
  (precedent: `training/rescore.py`, `training/g0_dryrun.sh`
  `rescore_quota=8%`, HANDOVER G2 8745/8745 exactly 8.0%).
- **Rule:** reward comes from SF or game result only. Own net eval
  (`src/net.rs` value, `v_cp`) NEVER enters R (self-grading hack).

## KL + value head
- KL penalty β=0.02 vs supervised anchor; target KL 0.02–0.05/move.
  Breach (>0.1 sustained) → halve LR, then rollback to anchor.
- `v_rl` head: scalar baseline for PPO/advantage only; trained on
  bootstrapped R, detached from reward computation.

## Hygiene
- Depths pinned per run; one change per iteration (GOAL.md guardrails).
- Greedy-eval hygiene per HANDOVER Fix 4 (`--dir-alpha=0 --dir-eps=0
  --greedy-after=0` for tournaments, not datagen).
