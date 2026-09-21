# Tuning Small Parametric Eval to Stockfish, no NN (summary of tuning_draft.md)
Goal: tens of params (valuesx5, PST shape, mobilityx4, pair, rook-file, king-shieldx3, tempo). Success: low MAE vs SF fixed-depth + Elo over baseline at fast TC. Ceiling: ~30-80 cp MAE floor.

## 1. Texel (logistic fit on results)
E=mean(R-sigma)^2; sigma=1/(1+10^(-K*q/400)); R in {1,0.5,0}; q=static+QS (white-relative, deterministic); K fit once on init eval, frozen. Data: ~64k fast games (Osterlund 1s+0.08s, 8.8M pos); strip book/mates. Minimize via local search +-1, or Gauss-Newton/CG then local polish. Regen data on drift. Ref: ~100 Elo over 7 iters; keep noisy/tactical pos (+39 Elo lesson).

## 2. SPSA / Stockfish method (game Elo directly)
Kiiski 2011: perturb all params by gaussian delta (1-3 Elo), play 30k-100k ultrafast games, theta+=eta*delta*sign; 7-35 params; non-convergent, gate externally. PSTs via bias+amplitude knobs, not 64 squares. SPSA (Spall 1998): g=(y(+)-y(-))/2cD, theta-=a*g; a=a/(k+A)^0.602, c=c/k^0.101; 2 measures/step any dim; needs UCI params + book + 200-500 iters x 5k-20k games. Pick Texel for eval weights (hours, 1 machine); SPSA for search-coupled/non-diff terms. Hybrid: Texel then SPSA +-5-10 Elo.

## 3. WDL/sigmoid
P(win|q)=1/(1+10^(-qK/400)); Elo(q)~4qK; 100cp~150-170 Elo (K~1). Fit K once. NNUE-era: fit WDL target (w+d/2)/(w+d+l), CE loss. Distill: SF cp->sigma, MSE/CE on probs; avoids +1000cp outliers. Anchor: 100cp~64%, 200cp~76%.

## 4. Dataset (quiet, QS-filtered)
0.5-2M pos enough for 20-60 params (min 200k/50k train/val). Sources: (a) self-play 1s+0.1s, (b) elite/CCRL, (c) SF-annotated distillation (LiNN pick: SF16/mix50-40 depth 8-12). Filters: drop plies 1-16, mates, in-check; quiet |static-qsearch|<150-200cp, no SEE>0 capture; stride 8-16 plies. Balance color/phase/result; hold out 10-20% by GAME. Format: FEN,SF_cp,phase TSV.

## 5. Guards + taper + distillation
Hold-out by game (val E + val MAE must both improve); L1/L2 lam~1e-4-1e-3 or early-stop; mirror PSTs; bounds P 80-130, N/B 280-360, R 450-550, Q 900-1050, PST +-150cp; Elo gate 2k-10k games + tactics. Taper: N=B=1,R=2,Q=4, /256 mix; taper only K,P (+1 N/B shape), rest single-phase or eg=mg+offset. ~30-param vector: values mg+eg (10)+tempo+bishop-pair (2)+rook open/half (2)+passer base/scale (2)+mobility slopes (4)+shield mg+king-center eg (2)+6 PST anchors ~=29. Distill: teacher SF fixed depth/nodes, 1 thread, doc static-vs-search; Huber/MAE clip +-1000 or sigma-MSE; Adam then int hill-climb; expect <60cp median MAE; track MAE AND Elo; <30cp unreachable w/ 30 params.

## 6. Minimal laptop pipeline (<1 day)
DATA 1-2h: 200k-500k quiet FENs, SF@depth10 annotate (~50-200 pos/s), 85/15 split. MODEL ~100 lines: q=theta.f w/ taper, f32 fit, round i32. LOSS: sigma-MSE (K frozen) + 3e-4||theta||^2; log clip-MAE. OPT: Adam lr 0.01, batch 4k-16k, 20-50 epochs; int +-1-2 polish on VAL. VALIDATE: train/val E, MAE, calibration plot, 2000 games @10+0.1 + tactics; promote iff Elo>=+10 and no tactic regress. Iterate Texel-round every 2-3 changes.

## Sources
Osterlund 2014 / Ballicora 2009; Kiiski 2011; Spall 1998 + zamar/spsa; Fruit/Crafty/SF taper; Zurichess txt + Leorik 2022 + texel_zugblitz; Hoffmann 2021; CPW Pawn-Advantage.
