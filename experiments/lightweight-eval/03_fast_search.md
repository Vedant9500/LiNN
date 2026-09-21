# Fast Search + Lightweight Eval (summary of search_draft.md)
LiNN has (2026-09-21): src/search.rs PUCT-MCTS (~1280 lines, DAG on Board::hash, Dirichlet noise, top-k guard, contempt, Wdl/CpTanh, qsearch tactical-only MVV-LVA victim*10-attacker/32 + stand-pat); src/net.rs Nano 104 planes, 6xSE-ResNet(64) (~151ms fwd, remote batch only); policy.rs legal-softmax; board.rs HistoryBoard. No negamax/AB/PVS/NMP/LMR/ID/aspiration/killers/history/TT-bounds. Net cost = bottleneck -> minimize net calls.

## Ranked stack (toy, Elo/effort)
1. ID + TT (depth/bound EXACT/LOWER/UPPER, best-move, 16-64MB, depth-preferred replace) + ordering (TT-move > MVV-LVA captures > killers 2/ply > history/countermove > policy-prior quiets). Biggest gain +150-250 Elo, 1-2 days; TT-move alone +50-100; ordering +100+ vs random. ID overhead <5% w/ TT; gives time control + always-ready move.
2. PVS (full window PV, null [a,a+1) rest + research; ~20 lines): +30-60 Elo once ordering good.
3. NMP (R=2-3 adaptive; guards: no-check, material, low depth): +50-80 Elo, ~10 lines.
4. LMR (late quiets move#>3-4, depth>=3, not check/cap/promo/killer/PV; reduce 1-2 via log table + research): +60-100 Elo, gate on ordering.
5. Aspiration (+-25-50, widen 25->100->inf): ~10-20% speedup w/ ID (~15 lines); widen fast (noisy net).
6. Quiescence (keep + harden): tactical-only + stand-pat + delta/SEE prune + capped check evasions (1 ply); net only at quiet leaves, qnodes cheap static. +100-200 Elo vs none.

## Why not PUCT here
Net per expansion vs AB net-only-at-quiet-leaves (10-100x fewer calls/ply). MCTS needs 800 sims + strong policy/value (AZ/TPU scale); Nano tiny + value maturing; no depth/mate guarantee. Keep PUCT for ablation; production = negamax+AB w/ net prior ordering + WDL/cp leaf (early-SF+NNUE pattern).

## Depth/NPS model (laptop CPU)
qnodes ~1e5-1e6/s; net nodes ~10-1e3/s local (server 10-100x). Net calls ~= b_eff^D / QS-absorption(2-4x); b_AB~6-8, b_PVS+NMP+LMR~3-5. D=4: 1e2-1e3 calls (s local, ok batched); D=6: 1e3-1e4 (needs server). Targets: local D=3-4+q4; server D=5-7. Metric: net_calls/move, not NPS. Skip v1: futility/razoring/singular/multi-cut/SMP.

## Sources
CPW AB/Negamax/PVS/TT/ID/Ordering/MVV-LVA/Killer/History/NMP/LMR/Aspiration/QS/Horizon/SEE/PUCT; Stockfish search.cpp; Silver et al. AlphaZero 2017 (800 sims); Heinz 1999 adaptive NMP; Romstad/Tord LMR.
