# AlphaSlayer stall: synthesis of the two diagnostic reports

Oct 26, 2026 · @Kyler

## Bottom line

Both reports reach the same diagnosis: the stall comes from how each update is assembled, not from PPO or model capacity. Near-tie distillation targets (44% of the step) and value/aux gradients (37%) swamp the policy-gradient terms (15%), and bosses get no policy gradient at all.

Report A is *Root-Cause Diagnosis and Sample-Efficient RL Architecture*; Report B is *Why the Slay the Spire 2 agent is stuck*. They agree on most fixes and split on how far to trust v7/v9/v10. B is right that those deltas are unreplicated.

The quoted 3, 4.8 and 7 SE are evaluation SEs on single training trajectories. Your ±0.02–0.03 checkpoint swing puts between-run variance at the size of the effects. So the first spend is the offline diagnostics plus a seed-replicate null, not a bundled training run.

Four points neither report makes change the plan:

1. **Determinise before you gate.** If targets are clairvoyant, a ΔQ gate keeps the states where knowing the draw makes one line look clearly better. If the 2–8 samples share the restored RNG, their spread is near zero and a z-gate passes almost anything.
2. **The gate has a winner's curse.** The same samples pick a state and set its target, so gated-in ΔQ is biased upward. Select on half the samples, estimate on the other half, and use t critical values (df = 1–7), not z.
3. **The global clip is not what crowds fight PG.** A global-norm clip scales every loss component by the same factor within a step, so the 44/37/12/3 split survives it. Under AdamW the trunk's shared second-moment estimate shrinks fight PG's effective step; per-component clipping helps only as reweighting, and gating the noisy term is the real fix.
4. **PPG does not separate run decisions from fights.** It detaches value from policy, but v10's fight loss is a run-side change leaking into fights through one trunk. Your earlier two-network plan (combat 5–15M, run 20–50M) is the direct test and belongs in Stage 1 as an arm.

## Where the reports agree

On ten components the reports reach the same verdict. The merged spec takes the tighter version from each and adds the corrections from the bottom line.

| Component | Shared verdict | Merged spec |
| --- | --- | --- |
| Global grad-norm clip (1.0, fires on 80% of steps) | Replace | Clip or budget each loss component separately (A's starting values: distill 0.3, PG 1.0). Treat it as reweighting; measure shares in AdamW-preconditioned space, not raw norms. |
| Value/aux gradients in the trunk (37%) | PPG-style decoupling | Detach value/aux at the trunk in the policy phase. Aux phase every 4 iterations, 2 epochs, BC-KL weight 1.0 to the pre-phase policy. |
| Fight-search distillation (44%) | Redesign, don't drop | Completed-Q target at a fixed scale with min-max rescaling off. Gate on a paired t-statistic over determinised samples, sample-split, weight about 0.25. Keep the potion signal. |
| FightCritic leaves | Drop | Confounded by between-fight correlations (potions held, enemies alive). |
| Leaf value | Run-value currency | P̂(win fight) × Φ\_run(projected post-fight state) with explicit HP, potions, max HP and gold. Project HP with the remaining-HP aux head, clamped. Learn potion value in Φ\_run; A's "1 potion ≈ 8–15 HP" is a prior, not a measurement. |
| Run-value memorisation | Fix the sampling, not the capacity | HL-Gauss or two-hot heads; 1–2 room-entry states per run per epoch; down-weight restarted segments. A's 20% entity-token dropout is optional. |
| Boss policy gradient (currently zero) | Enable | Cheapest: PPO on boss decisions with the existing within-fight TD(λ=0.5) shaping (A). Higher SNR: grouped boss-entry restarts (B). |
| Evaluation core | EMA weights plus paired CRN | Evaluate EMA weights (decay 0.9–0.95 per iteration) on paired CRN seeds plus a fixed bank of mid-run saves. Judge arms on slope over ≥6 checkpoints, never one checkpoint. |
| Fixed KL anchor to the start policy | Replace | EWMA or previous-policy proximal anchor (PPO-EWMA). Sequence it after the noise fixes. |
| Ascension | Condition and auto-advance | Feed Ascension/20 to the network; advance on measured win rate; keep some lower-level runs to prevent forgetting. |

## Disagreements, adjudicated

Report B wins most disputes on evidence. Report A has the better spec on determinisation mechanics, advantage normalisation and the ascension trigger.

| Issue | Report A | Report B | Verdict |
| --- | --- | --- | --- |
| Trust in v7/v9/v10 | Treats the 3–7 SE deltas as established; builds failure mode 1 on v10 | Unreplicated; needs a seed-replicate null | **B.** Eval SEs exclude training-seed variance. Run the replicate before any mechanism story is acted on. |
| Run search | Drop; reallocate the 35–50% of CPU it uses | Redesign as fixed-budget paired CRN forks; keep the "worse than greedy" veto | **Neither yet.** A's CPU share is asserted, not measured. Profile first; keep the veto either way (validated at −0.13 acts). |
| Restart seeding | 24 saves × 4 siblings, same RNG seed | 24 boss-entry saves × 8, distinct seeds, played to run end | **Nested:** per save, 2 seeds × 4 siblings. It measures ρ while training. Leave-one-out baseline; no division by group std (Dr. GRPO). |
| Restart targeting | Frontier archive across Act 1–3 entry states with 15–70% win | Boss-entry saves | **B now, A later.** Bosses get no gradient today. Act-3 boss-entry continuations are the cheapest and have the highest p(1−p). |
| Refitting Φ each iteration | "Violates" potential-shaping invariance | Any fixed Φ is invariant; refits change only advantage bias and variance | **B.** Devlin & Kudenko address Φ changing within an episode. Add: if Φ\_k is fit on the batch it then scores, the baseline is in-sample. Cross-fit it. |
| KL anchor as a cause | One of four failure modes | Prior 0.03: KL reached 0.31 despite it | **B on cause.** Both replace it; do it after noise fixes so drift isn't released. |
| Determinisation | Phase 2, rank 7; permute the unseen pile and reseed | Stage 1; "reseed the shuffle and AI RNG" | **B on timing, A on mechanics.** Reseeding the shuffle RNG doesn't reorder a pile already in the restored state. |
| Per-kind advantage normalisation | A cause; replace with damped pooled normalisation | Not treated as a cause | **Adopt A's fix.** B's null-advantage control is the test. |
| Rollout | Deploy changes 1–4 together | Stage each with a kill criterion | **Hybrid.** Diagnostics choose components; bundle vs baseline with replicates; then leave-one-out. |
| The 384-run arm | Fewer noisy steps; scale LR by √4 | No detectable per-game change at equal LR | **Compatible.** Under Adam both predict similar learning per run. See Predictions for the reading that discriminates. |
| Ascension trigger | Advance at 75% A0 EMA win; 70/30 frontier mix | Move up at ≥90% A0; keep training win in 30–70% | **A's trigger.** It fits B's own p(1−p) argument: above \~70%, information per run falls. |
| Replay and V-trace | Phase 2: 8-iteration replay with V-trace | Not needed until reanalyse | **B for now.** Revisit as value-head replay inside the aux phase. |

Single-report proposals worth keeping:

- **A only:** a run-summary token, boss-ID conditioning of card and shop heads, map-DAG reachability features. Stage 2; cheap; benefit unpriced.
- **A only:** the composite progress index, as a secondary eval metric validated against win rate. Never as a reward.
- **B only:** a hazard-factorised value V = Π(1 − h) over remaining fights. Speculative; it has its own kill test.
- **B only:** playout-cap randomisation (1.37× in KataGo's ablation) and a fixed boss-entry probe set that separates fight skill from run-level selection.

## Errors and overclaims

Report A carries most of the problems: its effect sizes are unpriced and several mechanisms are stated as fact. Report B's problems are narrower and mostly about mechanics.

**Report A**

- **Completed-Q "vanishes" only at a fixed scale.** mctx's completed-by-mix-value transform has a `rescale_values` option, on by default, that divides by (max\_q − min\_q) ([mctx docs](https://deepwiki.com/google-deepmind/mctx/3.3-qtransforms)). On a 0.003 spread that stretches noise to the full \[0, 1\] range. B flags this; A's guarantee holds only with it off.
- **Effect sizes are not from the cited papers.** "+0.03–0.05 in 20 iterations", "3× faster convergence", ">35% skip rate" and "3.5× SNR" for the composite index have no source. Treat them as unpriced.
- **The clip mechanism.** "The largest losses scale down the effective learning rate of smaller ones" is a within-step claim. A global clip rescales all components equally within a step; the shared AdamW second moment does the crowding.
- **EMA jitter factor.** √((1−β)/(1+β)) ≈ 0.16 assumes i.i.d. jitter around a fixed point. A random-walking policy's EMA still drifts; it shrinks neighbour-to-neighbour differences, not drift.
- **Slope SE.** The numbers are right (Σ(t−t̄)² = 70 for t = 0, 2, …, 10), but the closed form drops the centring term. More important, it uses eval SE only. It ignores training-seed variance and the shared iteration-0 reference, which correlates every paired residual.
- **Probe selection.** Tier-B saves picked for 25–40% baseline win will regress toward the mean if selection and measurement share rollouts. Measure the baseline on fresh rollouts.
- **Clairvoyance test on all states.** Top-1 agreement below 80% fires from near-ties alone, since \~80% of states are near-ties. Restrict it to sharp states.
- **Prior-work table.** Slay-I is a fight-outcome predictor trained on human fights, not a run-playing agent. Bottled AI's "\~1–5% A0" conflicts with its README's 52% Watcher figure.
- **Citations.** V-trace is attributed to "Otto et al., 2024, arXiv 2403.04453"; I could not resolve that ID. Cite Espeholt et al. 2018 (arXiv 1802.01561). The "Imani & White, 2018" JMLR link is real but is the 2026 journal paper by Imani, Luedemann, Scholnick-Hughes, Elelimy and White ([JMLR 27](https://jmlr.org/papers/v27/24-0260.html); arXiv 2402.13425).

**Report B**

- **Reseeding is not determinisation.** A restored state already holds an ordered draw pile. Permute the unseen cards explicitly, keep positions the player knows (cards placed on top by effects), and keep the current turn's displayed intents.
- **z > 2 with 2–8 samples.** At n = 2 the one-sided 5% t critical value is 6.31 (df = 1), so z = 2 is far too permissive. Use t critical values or pool variance across states.
- **Its own clairvoyance test** (agreement within vs across seeds) is confounded by near-ties in the same way as A's. Restrict it to sharp states.
- **Ascension tension.** "Move up at ≥90%" conflicts with its own 30–70% information band.
- **Source quality.** Bot results come from READMEs, indexers and simulator runs, which it acknowledges. The October 2026 preprints it cites (2610.01566, 2610.12596) are days old.

## Hypothesis register (pre-registered)

Priors are mine: the probability that each mechanism dominates the stall. They sum to 1 and are meant to be scored after the diagnostic battery. Mechanisms are not exclusive; the stall itself (slope −0.00015 ± 0.0004 over 100 iterations) is not in doubt.

| ID | Mechanism | Prior | Reports | Test | Falsified if |
| --- | --- | --- | --- | --- | --- |
| H1 | Update crowding: noisy distillation and value/aux set the AdamW-preconditioned step; fight PG is starved | 0.28 | A: failure mode 1; B: H1 (0.35) | D1, D2 | Adding distill and value/aux to a batch leaves the fight-PG component of the step unchanged within 2 SE |
| H3 | Search-target pathology: near-tie noise, clairvoyance, FightCritic confounding | 0.20 | A: mode 2; B: H3 (0.15) | D3 | Clairvoyant-target rate on sharp states <5% and distilling only sharp states doesn't lower held-out KL |
| H2 | Sample noise on run decisions at 96–384 runs | 0.18 | A: part of mode 3; B: H2 (0.25) | D2 (noise scale by kind) | Run-decision B\_noise below \~400 runs |
| H4 | Value/aux interference in the shared trunk | 0.10 | A: mode 1; B: H4 (0.10) | D4 | Detaching value/aux leaves fight-PG step direction and held-out policy loss unchanged |
| H5 | Per-kind normalisation turns near-zero run signal into full-size steps | 0.07 | A: mode 3; B: — | D1, D6 | Damped pooled and per-kind normalisation give the same cross-batch gradient cosine |
| H6 | Critic non-stationarity or an in-sample Φ baseline | 0.05 | A: mode 4; B: H5 (0.06) | D5 | Advantage rank correlation ≥0.9 across refits, and cross-fitting changes nothing |
| H7 | Pipeline bug: advantage sign, masking, credit routing | 0.05 | Neither | D0 | A planted advantage moves the planted action's logit at the predicted rate |
| H8 | Static anchor lock-in | 0.03 | A: mode 4; B: H8 (0.03) | D7 | KL-term share of the step <5% |
| H9 | Off-policy staleness | 0.02 | B: H7 (0.03) | D6 | PPO clip fraction <5% by epoch 2 |
| — | Other, unmodelled | 0.02 | — | — | — |

A separate hypothesis covers the ablations, not the stall. I put P ≈ 0.5 on v10's fight loss shrinking below 2 between-run SDs on a fixed boss-entry probe. If it does, Report A's v10 mechanism (lost anchor regularisation on the trunk) has nothing left to explain.

## Diagnostic battery

D0–D2 and D4–D7 run offline on saved buffers in about 2 hours of GPU time. D3, D9 and D10 need the simulator; D8 is the only expensive item (\~9 h) and queues behind the 384-run arm.

| # | Test | Decides | Cost | Decision rule |
| --- | --- | --- | --- | --- |
| D0 | **Planted advantage.** Add +δ to the advantages of one neutral action kind in a stored batch; take one update | H7: sign, masking or credit bugs | 10 min GPU | The planted action's held-out logit must rise. If not, stop and debug before anything else. |
| D1 | **Null-advantage control.** Same batch, real vs within-kind-permuted advantages | Is the update signal or noise (H1, H2, H5) | 15 min GPU | Real must beat permuted on held-out log-lik of high-advantage actions by >2 SE; otherwise the update is noise. |
| D2 | **Update anatomy in preconditioned space.** Per-component share of the AdamW step after clipping, with and without each other component; split-half cosine; B\_noise per decision kind | H1 vs H2 | 20 min GPU | Crowding if the fight-PG step shrinks >2× when the other components are present. |
| D3 | **Clairvoyance on sharp states** (ΔQ ≥ 0.02). Fixed-seed argmax vs expected-value argmax over ≥32 determinisations; spread of the current 2–8 samples vs reseeded spread | H3; whether any z-gate is meaningful | 25–40 min sim | Clairvoyant-target rate >10%, or near-zero current spread, means determinise before gating. |
| D4 | **Trunk detach.** Fight-PG step and held-out policy loss with vs without value/aux backprop into the trunk, same optimizer state | H4 | 15 min GPU | Interference if held-out policy loss improves by >2 SE with the detach. |
| D5 | **Critic stability.** Advantage rank correlation, critic t−1 vs t, on one batch; in-sample vs cross-fitted Φ | H6 | 10 min | Act if rank correlation <0.8 or cross-fitting shifts advantages materially. |
| D6 | **Normalisation and staleness.** Cross-batch PG cosine per kind, per-kind vs damped pooled; PPO clip fraction per epoch | H5, H9 | 20 min GPU | Adopt damped pooling if it raises cross-batch cosine. Rule out staleness if <5% clipped. |
| D7 | **Anchor share.** KL-term share of the step | H8 | 5 min | Deprioritise the anchor if <5%. |
| D8 | **Replicate null.** Rerun v7 and v10 with fresh training seeds; score fights on a fixed boss-entry probe | Whether the ablation deltas are real; fight skill vs run-level selection | \~9 h sim | If v10's fight loss is <2 between-run SDs, retire A's v10 mechanism. |
| D9 | **CRN correlation.** 50 saves × 2 seeds × 4 siblings | Whether shared seeds beat distinct seeds | ≤1 h sim | Use shared seeds only if within-seed outcome correlation clearly exceeds between-seed. |
| D10 | **Profile one iteration.** CPU share of run search; GPU utilisation during collection | Drop vs redesign run search; whether GPU reanalyse is free | 1 iteration | Act on run search only if it takes ≥\~25% of CPU; keep the veto regardless. |

Build the fixed boss-entry probe bank and a held-out confirmation seed set before D8. Seeds used to pick a winning arm are never the seeds used to report its effect.

## Staged plan

Stage 1 is a bundle chosen by the diagnostics, tested against the D8 replicates, then dissected by leave-one-out. Add-one-in would mislead here: gating changes the very second-moment estimate that PPG and per-component clipping protect.

&#91;embedded content: staged plan · 2 gates, 7 steps\]

A "no" at either gate stops the plan instead of adding components. G1 is the gate Report A's bundle-first rollout skips.

**Stage 1: break the stall**

| Component | Spec | Gated in by | Kill criterion |
| --- | --- | --- | --- |
| 1a Update | PPG detach plus aux phase every 4 iterations; per-component clipping as reweighting; damped pooled advantage normalisation, σ\_min set near the median fight-advantage magnitude | D1, D2, D4, D6 | Fight-PG share of the preconditioned step and held-out policy loss don't improve within 5 iterations |
| 1b Targets | Determinised fight search (permute the unseen pile, reseed AI and card RNG, CRN across candidates); completed-Q at fixed scale; sample-split t-gate; post-fight leaf; FightCritic dropped | D3 | Held-out fight-probe win no better within 10 iterations: keep distillation for potion decisions only |
| 1c Signal | Boss PG via within-fight TD(λ) shaping; nested grouped restarts (2 seeds × 4) with a leave-one-out baseline; Φ refit slowly and cross-fitted | D5, D9 | Boss-decision split-half gradient cosine <0.1: raise K or drop the grouping |
| 1d Split networks (optional arm) | Separate combat and run networks, optionally sharing entity embeddings | D8 | Fight probe no better than the shared trunk at equal compute: keep the shared trunk |
| 1e Anchor | EWMA or previous-policy anchor, after 1a and 1b land | D7 | None; adopt once the noise fixes are in |

**Stage 1 test.** Control is the two D8 v7 replicates. Treatment is the bundle at 2 seeds, 20 iterations each (\~8.7 h). Pass gate G1 if the EMA-weight slope beats control by >2 SE using between-replicate variance, and held-out fight KL doesn't rise without gain (the random-walk signature).

Then run leave-one-out: three arms dropping 1a, 1b or 1c, one seed each (\~13 h), judged against the bundle replicates' spread.

**Stage 2: keep climbing** (only after G1)

| Component | Spec | Kill criterion |
| --- | --- | --- |
| Value heads | HL-Gauss heads; hazard-factorised V = Π(1 − h) as the candidate run potential and leaf | Must beat the logistic critic's held-out log-loss on unseen runs, split by run |
| Run-decision credit | Fixed-budget paired CRN forks on \~10% of card, path, shop and rest decisions, if D10 keeps run search | <10% of forks resolve at 2 SE: rely on the value heads instead |
| Representation | Run-summary token, boss-ID conditioning, map-DAG reachability features | Card-skip rate and Act-2-clear-given-Act-1 unchanged on fixed seeds: drop |
| Throughput | Playout-cap randomisation: full search and a recorded target on \~25% of elite and boss decisions | No gain at equal wall clock: drop |
| Ascension | Mix in A1+ once A0 EMA win passes \~75% | Schedule, not a kill test |

## Predictions to score

Probabilities are mine. The Result column is for you to fill as data arrives.

| # | Prediction | From | P(true) | Scored by | Result |
| --- | --- | --- | --- | --- | --- |
| P1 | 384-run arm at √4 LR: EMA slope per 1,000 runs within 2 SE of the 96-run baseline | A and B | 0.65 | Slope per 1,000 runs, replicate-based SE |  |
| P2 | 384-run arm at the base LR: learning and checkpoint jitter per collected run both roughly halve | Mine (Adam noise model) | 0.5 | Neighbouring EMA-checkpoint jitter per 1,000 runs |  |
| P3 | Removing the global clip changes fight PG's share of the preconditioned step by <20% | Mine | 0.7 | D2 |  |
| P4 | Fight PG's preconditioned step shrinks >2× when distillation and value/aux are present | A, B | 0.6 | D2 |  |
| P5 | Clairvoyant-target rate on sharp states >10% | A, B | 0.55 | D3 |  |
| P6 | Spread of the current 2–8 samples is under half the reseeded spread | Mine | 0.6 | D3 |  |
| P7 | v10's fight loss vs v7 shrinks below 2 between-run SDs on the fixed probe | B | 0.5 | D8 |  |
| P8 | Within-seed sibling outcome correlation at boss-entry saves exceeds between-seed by >0.2 | A's same-seed design | 0.5 | D9 |  |
| P9 | Gating drops >70% of distillation samples and distillation falls below 15% of the step | A, B | 0.7 | First 1b iteration |  |
| P10 | Stage-1 bundle reaches an EMA slope ≥ +0.003 per iteration in Act-3 win within 20 iterations | A (implied) | 0.3 | Gate G1 |  |
| P11 | D0 passes: no pipeline bug | Mine | 0.9 | D0 |  |

**Reading the 384-run arm** (speculative). In the noise-dominated regime, AdamW's step size is set by gradient noise. At a fixed LR, 4× accumulation then halves both the signal displacement and the noise random walk per collected run; √4 LR scaling restores both. Near a locally good policy, noise costs performance quadratically while signal gains linearly.

So, at the base LR:

- **Slope per run turns positive:** the flat baseline was real signal cancelled by noise damage. Weight H1, H2 and H5 up.
- **Slope stays flat while jitter halves:** little usable signal reaches the step. Weight H3 and H7 up.
- **Slope falls:** no mechanism here predicts it. Check against replicate variance before reading anything into it.

## Strategic open questions (speculative)

These don't change Stage 1, but they decide what "climbing" means afterwards.

- **Greedy net or search at inference?** The headline metric is greedy win rate, which bets on distilling combat into the network. The StS1 record says combat resists that (sts-rl-agent's six negative results), and every strong bot keeps search at inference. Track "net + fight search" as a second headline; if it already wins far more, fight distillation becomes optional.
- **Run decisions are the ceiling.** Your Aug–Sep result that scripted heuristics beat the net on boss-reach rate agrees with v10's Act-2 gain when run PG stopped. At B\_noise ≈ 3,000–4,400 runs and \~430 runs/h, one noiseless run-decision step costs \~7–10 h of collection. Only variance reduction (CRN groups, factorised values) changes that.
- **Shared or split trunk?** Earlier planning set separate combat (5–15M) and run (20–50M) networks; the current agent shares an 18.5M trunk. Much of both reports' interference story is a cost of that choice, which is why 1d is in Stage 1.
- **Compute.** Both reports assume one RX 7900 XT, 60 GB RAM and 32 simulator threads. If a second machine can run simulator workers, replicate arms run in parallel instead of \~4.3 h each in series.
- **The target.** \~100% A0 is plausible by StS1 analogy but unverified for StS2's early-access balance, which still shifts between patches.

## Sources

**Opened for this synthesis**

- [mctx QTransforms](https://deepwiki.com/google-deepmind/mctx/3.3-qtransforms): `rescale_values` in the completed-by-mix-value transform.
- [Liu et al. 2025, Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783), arXiv 2503.20783: removes GRPO's std normalisation.
- [Imani et al. 2026, Investigating the Histogram Loss in Regression](https://jmlr.org/papers/v27/24-0260.html), JMLR 27; arXiv 2402.13425.

**Cited from the two reports, not re-opened**

- [Cobbe et al. 2020, Phasic Policy Gradient](https://arxiv.org/abs/2009.04416), arXiv 2009.04416
- [Danihelka et al. 2022, Policy improvement by planning with Gumbel](https://openreview.net/forum?id=bERaNdoegnO), ICLR 2022
- [Grill et al. 2020, MCTS as Regularized Policy Optimization](https://arxiv.org/abs/2007.12509), arXiv 2007.12509
- [Farebrother et al. 2024, Stop Regressing](https://arxiv.org/abs/2403.03950), arXiv 2403.03950
- [Hilton, Cobbe & Schulman 2022, Batch size-invariance for policy optimization](https://arxiv.org/abs/2110.00641), arXiv 2110.00641
- [McCandlish et al. 2018, An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162), arXiv 1812.06162
- Malladi et al. 2022, On the SDEs and Scaling Rules for Adaptive Gradient Algorithms, NeurIPS 2022
- [Shao et al. 2024, DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300), arXiv 2402.03300
- [Schulman et al. 2015, TRPO (vine procedure)](https://arxiv.org/abs/1502.05477), arXiv 1502.05477
- [Kazemnejad et al. 2024, VinePPO](https://arxiv.org/abs/2410.01679), arXiv 2410.01679
- [Espeholt et al. 2018, IMPALA (V-trace)](https://arxiv.org/abs/1802.01561), arXiv 1802.01561
- [Wu 2019, Accelerating Self-Play Learning in Go (KataGo)](https://arxiv.org/abs/1902.10565), arXiv 1902.10565
- [Schaul et al. 2022, The Phenomenon of Policy Churn](https://arxiv.org/abs/2206.00730), arXiv 2206.00730
- [Antonoglou et al. 2022, Planning in Stochastic Environments with a Learned Model](https://openreview.net/forum?id=X6D9bAHhBQ1), ICLR 2022
- Ng, Harada & Russell 1999, Policy invariance under reward transformations, ICML; Devlin & Kudenko 2012, Dynamic potential-based reward shaping, AAMAS
- [sts-rl-agent (Jialeiv)](https://github.com/Jialeiv/sts-rl-agent): learned non-combat policy plus negative results on learned combat

**Added here from prior knowledge, not re-opened**

- [Ahmadian et al. 2024, Back to Basics (RLOO leave-one-out baseline)](https://arxiv.org/abs/2402.14740), arXiv 2402.14740
- van Hasselt 2010, Double Q-learning, NeurIPS: the rationale for sample splitting in the gate
