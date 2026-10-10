# S1-memory — retrieval design (System-1 recall, not reasoning)

## Soundness split (binding)
- MOVES transfer only across exact / transposed / mirrored positions. A move
  from a merely-similar position is unsound as a candidate (wrong squares).
- EVALS transfer across similar positions: neighbor cp mean is a legitimate
  value prior (same idea as book evals, generalized).
- Therefore two tiers: L0 exact store (FEN -> move) for proposal, L1 similarity
  store (structure key -> cp stats) for value grounding. S2 still verifies both.

## Keys
- L0: normalized FEN (board + stm + castling + EP; clocks stripped) + mirror
  twin. Covers openings, repetitions, transpositions.
- L1: (stm, material signature, pawn-file mask 8+8). Hashable, <2ms dict
  lookup. Embeddings deferred (needs training + ANN index, breaks budget).
- Corpus: existing lichess chains (191k local; 5M-scale when games drive
  returns). Values: SF top-1 stm_cp (mates capped), depths recorded.

## Integration (later, not this probe)
- L0 hit -> inject move into S1 candidate set with fixed prior mass (S2 verifies).
- L1 -> value prior blended like quiescence (same slot as qsearch blend).
- Poisoning contained by construction: S2 verification kills bad proposals;
  L1 blend weight small and gated by neighbor count/agreement.

## Verdict (mem_probe, 191k lichess chains, seed-7 split)- L0 exact: 0.04% hits, mirror +0.26%. DEAD outside openings (book covers those).
  Move-proposal retrieval killed.
- L1 pooled: neighbor MAE 131 vs net ~130 — tie, would fail the bar.
- L1 deep-neighbor-only (raw>=50) on deep-val: MAE 184 vs net pooled ~236
  (d50~162/d60~273), ~22% better, coverage 92%, 0.44ms/query. CLEARS the bar
  exactly where the net is blindest.
- BUILD: L1 value prior as S2 input (blend slot like quiescence, weight gated
  by neighbor count/agreement). L0 stays dead. Scales used: mate-cap 2000,
  max-32 neighbors, min-depth 50 — all in mem_probe.py for the S2 build.

## L2 motif-class: descriptive yes, prescriptive no (motif_probe + class_reweight)
- 16-motif bitmask (tactics richness, hanging, files, passers, bishops, shield,
  phase): 3300 masks, 99.2% val coverage, 0.03ms/query.
- Move-class top1 34.9% vs 21.8% base: motifs DO carry what-kind-of-move logic.
  Smoothed (a=20) log-loss 1.838 vs global 2.199: calibrated too.
- BUT reweighting S1 candidates by the class prior HURTS monotonically
  (top1 40.7->37.3->35.4->33.1 at beta 0->2; KL 0.46->1.02). Net already knows
  it; coarse prior double-counts and boosts common-class negatives.
- L2 killed as inference tweak. Untested variant: motifs as INPUT planes in
  retraining (representation, not reweighting) — deferred, needs Rust motifs.
