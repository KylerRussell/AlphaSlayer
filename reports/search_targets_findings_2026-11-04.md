# Where the learning comes from: search targets (2026-11-02 .. 11-04)

## Question
After loop 2 (+0.012 boss win per 10 iterations, 2 seeds), nothing else sped up learning. Is the limit the noise of the
learning signal, the update, or the signal itself?

## Offline (logs/upd2, one update from it0 on ~6,100 dumped runs, 2 minibatch orders, CRN vs it0)
- Update settings (lr, epochs, accum, clip, KL, entropy, run weight, adv centring, distill weight) and 4x data: one update
  gains ~+0.01 boss win whatever they are.
- Gradient consistency (grad_snr.py): the trainer's gradient is ~95% signal at 6k runs, ~50% at one live iteration.
- Credit estimators (lambda, lam_step 0, act-cleared MC, no fight potential): direction changes, gain does not.
- Policy gradient off: no loss. Run distillation only (no PG, no fight distillation): +0.011 over control (2 draws).

## Live (seed B, 10 iterations, CRN of EMA snapshots it6/8/10 paired vs lp_b = CONTROL + boss restarts + loop 2)
| arm   | change vs lp_b                         | boss win          | progress          |
|-------|----------------------------------------|-------------------|-------------------|
| nr_b  | PG off + no fight distillation         | -0.016 (-3.3 SE)  | -0.011 (-2.9 SE)  |
| nf_b  | no fight distillation (PG on)          | -0.016 (-3.2 SE)  | -0.011 (-2.6 SE)  |
| dc_b  | distillation weight x2                 | -0.004 (-1.1 SE)  | -0.005 (-1.4 SE)  |
nf_b - nr_b = -0.001: the policy gradient is inert live too. nf_b = nr_b = cb_b (loop 1): without fight distillation,
loop 2's gain disappears. Without fight distillation the policy sharpens ~3x faster (entropy 0.42 vs 0.54 at it3).

## Findings
1. The network learns by distilling the fight search; the PG step contributes nothing measurable (offline or live).
2. More distillation weight does not help: the targets, not their weight, limit learning.
3. Offline one-update screens do not predict live results (they favoured nr_b's configuration and called fight
   distillation harmful). Decide with live arms; use the offline testbed for diagnostics only.

## Next (11-04)
- More targets: fight search in normal rooms (--search-rooms Monster,Elite,Boss; today ~16% of decisions searched).
- Better targets: more worlds per search (--search-samples), wider candidate sets (--search-k).
- Cheaper live runs: PG off (--pg-kinds none), fewer/no restarts, run search only if it pays live.

## Queue results (11-05)
| arm   | change vs lp_b                                | boss win          | progress          |
|-------|-----------------------------------------------|-------------------|-------------------|
| mo_b  | fight search in normal rooms too              | -0.019 (-4.5 SE)  | -0.013 (-4.1 SE)  |
mo_b searched 49.5% of combat decisions (2x lp_b's targets) and drifted from it0 faster (anchor KL 0.15 vs 0.10 at it10);
its deficit grows by iteration (-0.011 it6, -0.020 it8, -0.026 it10). Iterations cost +33% wall. More targets of the
normal-room kind make learning worse, not faster.
| rf_b  | run search on 25% of run decisions            | -0.006 (-1.7 SE)  | -0.009 (-3.3 SE)  |
rf_b took 13.7 min per iteration vs lp_b's ~21.5 (-36% wall). At equal wall time (rf_b it10 = 137 min vs lp_b it6 =
129 min) rf_b is level: boss win +0.006 (1.1 SE), progress +0.001. Per iteration it learns slightly less (progress -3.3 SE).
| s4_b  | 4 worlds per fight search (bosses keep 4/8)   | -0.007 (-1.7 SE)  | -0.005 (-1.4 SE)  |
s4_b: no gain (22 min/it, ~lp_b's cost). Fits logs/tgt/fq: at 2 worlds the target's argmax already agrees 99% between
independent world pairs, so more worlds cannot sharpen it.
| ra_b  | card_reward + shop run-searched in every act  | -0.001 (-0.1 SE)  | +0.001 (+0.2 SE)  |
ra_b: level with lp_b at every checkpoint (it6 +0.003, it8 -0.001, it10 -0.004), ~25 min/it vs ~21.5 (+15-20%). Later-act
card/shop targets neither help nor hurt over 10 iterations; they give those decisions a search signal in a from-scratch
run at that cost.

## Summary (11-06)
- Normal-room fight search: hurts (mo_b -0.019); neither the weight/denominator fix nor the cq target recovers it (mc_b
  -0.017); acting from search alone costs -0.011 (m0_b). Drop. Details: search_targets_findings_2026-11-05_fq.md.
- More worlds per fight search (s4_b): no gain; 2-world targets already agree 99% split-half.
- Run search on 25% of decisions (rf_b): -36% wall, level per unit compute, -0.009 progress per iteration. Candidate.
- Run search in all acts (ra_b): neutral, +15-20% wall.
None of these beat lp_b per iteration.
