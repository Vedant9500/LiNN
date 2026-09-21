# Classical / Lightweight Eval Parameters (summary of eval_params_draft.md)
Date: 2026-09-21. Unit: cp, tapered MG/EG. Phase: 4x(N+B)+2xR+Q, cap 24; score=(mg*phase+eg*(24-phase))/24.

## 1. Material (start here)
P=100, N=B=325, R=500, Q=975, king=20000 (mate/SEE guard). Kaufman: B=N=3.25 w/ pieces, ~2.5 bare endings; Q=R+N+1.5; exchange (R vs minor) ~1.75 pawns. Bishop pair +50 MG, +60-70 EG. Pawn-count tweak: N +=~6 per own pawn above 5 (-6 below); R -=~12 above 5. Rook-pawn ~15% weaker. Passer bonus must dominate by rank 6-7.

## 2. PSTs (best Elo/line after material)
Tapered MG/EG; baseline: PeSTO tables verbatim, then Texel-retune. Fallback: Michniewski Simplified Eval. Split queen MG/EG PSTs (~+10 Elo, Texel).

## 3. Ranked features (cost: free/cheap/moderate)
1. Material + bishop pair + taper (~free incremental).
2. Pawn hash (cheap, >95% hit): doubled -10..-20 MG, isolated -15..-30, backward -40..-60, connected/phalanx by rank; passed ramp MG {0,2,15,22,64,166,284}, EG {0,38,36,50,81,184,269} ranks 2-8 + file/king terms.
3. Mobility per piece (cheap w/ attack maps): SF MobilityBonus rows; excl. pawn-attacked squares; knight-defended-by-pawn micro-bonus; undefended-minor penalty.
4. Rook open/semi file + 7th (cheap): open +15..+50, semi +10, 7th bonus, Tarrasch R-behind-passer small +.
5. King safety x enemy material (moderate, shared attack pass): shield missing f/g/h -20..-40, storm discount, Q-tropism, attacker count x weight -> S-curve danger + safe-check Q bonus ~+100-200; scale ~0 w/o queens.
6. Outposts + bad bishop (cheap): N/B hole +20..+40; bad bishop -15..-30; trapped N corner penalty.
7. Tempo/development (cheap): tempo +10..+20; undeveloped/uncastled/early-queen penalties, small.
8. Threats/hanging (moderate): hanging minor -30..-60; keep light (QS+SEE cover most).
9. Space (cheap, MG only): SF evaluate_space, +5..+15 typical, gated on heavies.

## 4. Tune order
A: material+PST+taper baseline. B: +pawn-hash (largest jump after PST). C: +mobility, rook files. D: +king safety, outposts/space/tempo/threats. Texel-tune each; game-validate (2000+ games); keep eval <10% search.

## Sources
CPW Eval/PST/Pawn/King-Safety/PeSTO; Kaufman 1999/2012 (3.25, pair +0.5, exch 1.75); Osterlund Texel 2014 (K=1.13); SF 11-15 evaluate/pawns/material (#4674); Michniewski Simplified Eval; Friederich PeSTO.
