# Searchless Elo (measured 2026-12-14)

**Status note (2026-12-24):** snapshot of the v4-generation nets only;
Flash v5 is not on this SF ladder. For v5 searchless head-to-heads see
`nets/lily_v5_flash.bin.provenance.txt` (+51 Elo vs Flash v4 pooled
1,000g; −36 vs TinyPawn David pooled 1,000g, history-aware).

First game-strength measurement of Lily's searchless mode (1 PAWN forward
pass per move, policy argmax). Until now searchless play was only measured
on puzzles (Flash 74.34%, v3 77.7%, v2 80.4% on DeepMind 10k).

## Protocol

- Runner: `match_fast --mode=searchless` (`src/bin/match_fast.rs`),
  `searchless_move` in `src/fast_search.rs` — pure argmax over legal-move
  logits plus the winning-repetition guard (`wp > 0.6` only). Exactly 1 NN
  eval per model move (measured avg_nn/move 0.94–0.98, rest from cache /
  forced moves).
- Opponent: Stockfish 19 (`/home/vedant/sf-src/src/stockfish`),
  `UCI_LimitStrength` at nominal Elo levels 1800 / 2000 / 2200 / 2400,
  `go movetime 50` per SF move, 1 thread, Hash 16.
- Games: first 8 plies temperature-sampled (temp 0.5) on the model side for
  opening variety; model colors balanced (alternating by game index);
  `--workers=8`; threefold draws count as draws (raw MLE, no repetition
  audit — threefold rate 5.5–7.0%).
- Estimator: logistic MLE over per-level scores (the runner's estimator),
  95% profile-likelihood CI, Fisher SE. Scale is Stockfish's nominal
  `UCI_Elo` scale — **not** the Blunder-anchored Blitz-equiv scale used for
  the with-search figures (v3 ≈2770, Flash ≈2680). Cross-scale subtraction
  is approximate until cross-calibrated.
- Nets: `nets/lily_v4_flash.bin` (SHA256 `a4be1203…` ✓ matches
  `nets/lily_v4_flash.bin.sha256`), `nets/lily_v3.bin`, `nets/lily_v2.bin`.
- Raw games: `experiments/searchless-elo-2026-12-14/*.jsonl` (local-only;
  `experiments/**/*.jsonl` is gitignored like other match outputs; durable
  copies in `/mnt/games/lily_v4flash/runs/searchless-elo-2026-12-14/`).

Reproduce (from `/home/vedant/sf-src/src` so SF finds its NNUE nets):

```sh
cargo build --release --bin match_fast
/mnt/data/LiNN/target/release/match_fast /mnt/data/LiNN/nets/lily_v4_flash.bin \
  --mode=searchless --levels 1800 2000 2200 2400 --games=100 --workers=8 \
  --stockfish=/home/vedant/sf-src/src/stockfish --movetime-ms=50 --seed=42 \
  --out=/tmp/opencode/flash-searchless-main.jsonl
```

## Results

| Net | Searchless MLE (SF scale) | 95% CI | Games | Scores vs SF 1800 / 2000 / 2200 / 2400 |
|---|---:|---|---:|---|
| Flash v4 (0.74M) | **1973** | [1944, 2001] | 800 (2 seeds: 1975 + 1971) | .527 / .465 / .323 / .168 |
| v3 (3.16M) | **2102** | [2063, 2142] | 400 | .670 / .660 / .380 / .300 |
| v2 (3.16M, champion) | **2150** | [2110, 2190] | 400 | .675 / .635 / .465 / .430 |

Pilot (Flash, seed 0, levels 1500–2700, 100g) gave MLE 2100 with a wide CI
[1999, 2201]; pooled with the main ladders (900g) Flash is 1982
[1955, 2010]. Colors are even (Flash pooled: .374 White / .367 Black).

## Reading the numbers

- **Ordering matches puzzle accuracy**: v2 (80.4%) > v3 (77.7%) > Flash
  (74.34%) searchless on DeepMind 10k, and searchless Elo follows the same
  order with deltas v3−Flash = +129, v2−Flash = +177, v2−v3 = +48
  (statistical SE ≈25–29 for the differences).
- **Systematic dominates statistical**: per-level performance ratings rise
  with opponent level for every net (Flash pooled perfs 1819 / 1976 / 2071
  / 2121 across SF1800→2400), i.e. SF's LimitStrength labels are compressed
  at the top / the logistic model fits imperfectly. Level-window subsets
  spread ~70–130 Elo (Flash: 1948 on 1800–2200 vs 2040 on 2000–2400).
  Quote searchless Elo as ≈1975 (Flash) / ≈2100 (v3) / ≈2150 (v2) on the
  SF scale, ±~30 statistical, ±~70 systematic.
- **Search is worth roughly 700 Elo**: with-search anchors are Flash
  ≈2680 / v3 ≈2770 Blitz-equiv (Blunder/SF-fixed-node ladder, pre-SmoothTM
  1T). Subtracting the searchless SF-scale numbers is cross-scale and
  approximate, but both scales target absolute Elo, so Mode C + threads is
  worth on the order of +650–750 Elo over the raw policy for these nets.
- The Dec 8 predecessor searchless MLE of 2265 (SF2200–3000 levels,
  different net) is not comparable — upper level windows inflate MLEs here
  too, and it was a different net/protocol.

## Files

- `experiments/searchless-elo-2026-12-14/flash-searchless-main.jsonl`
  (seed 42, 400g), `flash-searchless-rep.jsonl` (seed 7, 400g),
  `flash-searchless-pilot.jsonl` (seed 0, 100g),
  `v3-searchless-main.jsonl` (400g), `v2-searchless-main.jsonl` (400g).
