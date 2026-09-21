# Lightweight Eval Pack — Index
Date: 2026-09-21. Unit: centipawns (100 = 1 pawn), tapered MG/EG.
Source drafts in /tmp/opencode/: eval_params_draft.md, tuning_draft.md, search_draft.md, sequence_draft.md.

## Files
- 01_eval_params.md — classical params to replace NNUE (values, PSTs, ranked features, weights).
- 02_tuning_to_stockfish.md — Texel/SPSA/WDL/distillation pipeline for tens of params.
- 03_fast_search.md — AB stack for slow-net toy engine (ID+TT+ordering, PVS, NMP, LMR, aspiration, qsearch).
- 04_sequence_history.md — tempo/rep/quiescence/history-heuristic/king/pawn-lever, proposals E1–E3.

## Build order
Params (01) → tune (02) → search (03) → sequence (04). Eval budget: <10% of search time.
