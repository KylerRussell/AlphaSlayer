# Fight-search target quality by room type (11-05, logs/tgt/fq.sh + fq_an.py)
it0, lp_b's setup, search in every room, 8 paired worlds per search, 96 runs: 21,402 searched fight decisions. CONTROL's
target (legacy, 2 worlds, tau 0.01) rebuilt from worlds 0-1 and scored on worlds 2-7 (same leaf).

| room    | rows   | share | move  | gain (1e-4) | gain/move (1e-3) | flip | flip right | split-half agree | tie  |
|---------|--------|-------|-------|-------------|------------------|------|------------|------------------|------|
| Monster | 14,327 | 0.67  | 0.052 | +7.6 ± 0.6  | +14.7            | 0.029| 0.966      | 0.993            | 0.80 |
| Elite   | 2,909  | 0.14  | 0.041 | +10.2 ± 1.3 | +25.0            | 0.031| 0.908      | 0.991            | 0.79 |
| Boss    | 4,166  | 0.19  | 0.056 | +22.9 ± 2.7 | +41.0            | 0.048| 0.969      | 0.991            | 0.67 |
Monster act 1 alone: gain/move +4.2 (tie 0.86). Push split (mass the legacy target moves off unsimulated choices vs tilt
within the simulated ones): Monster 0.026 / 0.029, Elite 0.013 / 0.030, Boss 0.007 / 0.050.

Findings
1. Normal-room targets are NOT noise: their flips are 97% right on held-out worlds, split-half agreement 99%.
2. They are low value per push: a third of a boss row's gain per unit of policy movement, and half their push is the legacy
   target's sharpening (probability removed from choices the search did not simulate), not a search preference.
3. Distillation is a mean over all searched rows, so mo_b's normal rooms (67% of rows) cut the weight on each boss and
   elite row ~3x. mo_b lost about what removing fight distillation loses (-0.019 vs -0.016 boss win), consistent with
   diluting the boss/elite signal (hypothesis; untested). Leaf bias in hallway fights is not measured here.

## Live test of the fix (11-05, seed B, CRN vs lp_b and mo_b, it6/8/10 pooled)
| arm  | change vs lp_b                                                        | vs lp_b boss win | vs mo_b boss win |
|------|-----------------------------------------------------------------------|------------------|------------------|
| mc_b | normal rooms searched; their rows at 0.25 ON TOP (boss/elite keep full weight) + cq target there | -0.017 (-4.2 SE) | +0.002 (+0.5 SE) |
Dilution is NOT the cause: with boss/elite rows at lp_b's weight and no sharpening, normal-room search still loses as
much as mo_b. mc_b drifted like lp_b (anchor KL 0.062 at it5 vs mo_b 0.086), so drift is not the cause either.
mw_b (weight fix without cq) was stopped at it0 as uninformative. m0_b (normal rooms searched and played from the
target, weight 0) separates "normal-room distillation" from "acting from search in normal rooms".
| m0_b | normal rooms searched and PLAYED from the target, weight 0 (no distillation of them) | -0.011 (-3.1 SE) | +0.008 (+2.0 SE) |
m0_b - mc_b +0.006 (1.7 SE). Of mo_b's -0.019, about -0.011 comes from playing searched moves in normal rooms (no learning
from them at all) and about -0.008 from distilling them; both grow with iterations (m0_b vs lp_b: it6 -0.003, it8 -0.012,
it10 -0.018). Likely mechanism for the first (untested): training runs reach elites/bosses in states the raw network
does not reach at eval (search-played hallways), and the value/critic targets learn search play, not the policy's.
Verdict: no normal-room search, in any form tried.
