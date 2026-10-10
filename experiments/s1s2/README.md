# S1S2 — GM-style selective search (System-1 propose, System-2 verify)

Goal: replicate GM behaviour — fast candidate selection (1-3 moves, 95% best-move hit) + narrow deep verification (20-30 ply on 1 line) + reject-and-try-next on collapse at depth 4-5. No exhaustive breadth search.

## Why (league flatline)
- League @G3/G4 ~800 Elo, flat. Diagnosed causes: (1) policy trained on exploration noise -> diffuse priors, (2) value blind (WDL ~coinflip) -> System-2 cannot reject, (3) 8% teacher quota -> blind-leading-blind loop. See HANDOVER.md.
- Magnus recall (names historical games) = explicit chunk/episodic memory, not search. League has no retrieval — 2.5M params is the whole memory.

## Non-goals / guards
- Docs + isolated prototypes only. No `src/`, `training/league.py`, `nets/` edits in this phase.
- `cozy-chess` stays ground truth for any prototype search. lily/NNUE READ ONLY.
- All artifacts under `./out/` (untracked data ignored).

## Plan (to discuss before implementing)
1. S1 policy: sharp top-k candidate generator (distill SF MultiPV + human elite, not self-play noise).
2. S2 verifier: narrow PV search + value gate; reject rule at depth 4-5, try candidate #2/#3.
3. Memory: explicit chunk store (blundermine + puzzle + opening recall) alongside params.
4. Gates: best-move hit-rate @k=3, reject precision, WAC minis, H2H vs league champ @50 sims.

## Files (next)
- `README.md` (this) — spec.
- `DESIGN.md` — S1/S2 interface + reject rule + memory design (to write).
- `out/` — probe artifacts only.
