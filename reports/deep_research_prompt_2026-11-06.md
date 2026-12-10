# Deep research prompt: learning faster toward ~100% win rate (2026-11-06)

Paste everything below the line into the deep research tool.

---

## Role and goal

You are advising a solo researcher training a reinforcement learning agent to play **Slay the Spire 2** (StS2), a single-player roguelike deckbuilder. It has stochastic draws, hidden future content and three acts, each ending in a boss. The long-term goal is a network that, **with no search at play time**, wins close to 100% of runs at Ascension 0. That is what top human players manage; the average player wins about 16%.

The goal of this research is to find where to look next so the agent **learns faster per run played and per hour of wall-clock time**. We have tested many ideas over the past two weeks, listed below with measured results. Please use that evidence: explain what it implies, point to the methods from the literature (and from practice in similar games) most likely to move the needle, and rank them by expected gain per unit of effort and compute.

## Hard constraints (not negotiable)

1. **No search at play time.** Evals and real play use the raw network only, because the agent is meant to advise a human mid-run. Search, rollouts and simulators are allowed only as **training-time** tools: teachers, targets or critics.
2. **Learn from full runs only.** Don't propose isolated boss or fight curricula, scenario training or targeted replays of specific encounters, even though they work. One such curriculum did break an earlier plateau, and it was rejected on principle. Restarting a run from its own boss entry ("boss restarts") is allowed, because that is still play within full runs. Flag separately any idea that uses external knowledge (human replays, LLM priors, hand-written heuristics), because it may conflict with this goal.
3. **The final run starts from random weights.** Every decision type needs a live learning signal that works from scratch. A recipe that only looks fine because today's checkpoint inherited skill from earlier training is not acceptable.
4. **One machine:**
   - one AMD RX 7900 XT (20 GB, ROCm) for compute; a second 7900 XT drives the display and is unstable for compute
   - a 16-core/32-thread CPU
   - 60 GB RAM
   - one experiment at a time

## System as it stands

**Engine**
- Training runs in a custom C# re-implementation of the game. It is replay-verified against the real game on about 2,000 runs: 99.9% of runs reproduce exactly.
- Live play costs about 0.35–1 ms per decision. A fight-state clone costs 0.06 ms, so search is cheap on the game side.
- The bottleneck is the Python policy server: GPU forward latency per batch.

**Model**
- One unified transformer-style network: width 512, 18.5M parameters, a looped core (run 2 passes, the "loop 2" setting) and one model for every decision.
- Decision kinds: combat card/target/potion play; card reward pick; card selection prompts; events; rest sites; shop; map travel (route); potion-use gates.
- Heads: policy, P(win run) value, a fight-level value, and auxiliary heads.
- Objective: win only (V = P(win)), plus continuous potential-based shaping.

**Training loop**
- PPO-style updates with a KL anchor to the previous policy.
- Each iteration plays 384 full runs plus 192 boss-restart runs. Updates use gradient accumulation ×4, an EMA of weights (0.9) and about 22 minutes of wall time per iteration.
- Credit: lambda 0.5 per decision within fights, plus a small logistic run-level critic. Big neural run-level win critics memorised runs and failed: decisions within a run are near-duplicates.

**Fight search (teacher)**
- Turn-level search in Elite and Boss rooms only, with 4 candidate lines (8–16 at bosses).
- Leaves are scored by a learned FightCritic: a fight-win/HP value.
- Search averages over 2 paired random worlds (4 at bosses, 8 at act-3 bosses).
- The target is π′ ∝ π·exp(q/τ) with τ = 0.01, distilled into the policy by cross-entropy on searched rows.

**Run search (teacher)**
- Used for card reward (act 1 only), card selection, events, potion gates, rest, shop (acts 1–2) and travel.
- From a decision point, rollouts re-roll the hidden future. They play 2 floors, or teleport to the act boss and play it several times. Leaves are scored by a learned value model refit online.
- It keeps the policy's choice unless an alternative beats it by z = 3 paired standard errors, then distils.

**Evaluation**
- Paired, common-random-numbers evaluation: about 660 starts from acts 1, 2 and 3, the same worlds for both arms, greedy raw-network play.
- Arms are compared on 10-iteration live runs, pooling snapshots at iterations 6, 8 and 10. Sensitivity is about ±0.004 boss-win rate (1 SE).

## Current performance (best recipe, iteration 10)

- Full-run win rate during training: about 1%.
- Act 1 cleared: 0.78. Act 2 cleared: 0.17.
- Boss win rate by start act: act 1 0.71, act 2 0.34, act 3 0.04.
- Boss win rate on the hardest bosses: Queen 0%, Aeonglass 10%, Test Subject 5%, Knowledge Demon 35%, Insatiable 40%.
- Learning speed: 10 iterations (3,840 runs plus restarts) improve boss win rate by +0.044 over the starting checkpoint (6.6 SE). That is real but far too slow for the gap to ~100%.

## Evidence from experiments

All live results are paired against the current best recipe (lp_b) unless stated otherwise. Effects are in boss win rate.

**What helped**

| Change | Result |
|---|---|
| 4× runs per update (96 → 384) | First recipe to beat the starting checkpoint on the full game; removed an act-2 decline |
| Loop 2 (two passes through the core at train and play time) | +0.012 (3.1 SE, two seeds); learned, not play-time depth; about 1.7× the per-iteration gain of 1 pass; +15% wall time |
| Boss restarts (24 boss entries × 8 replays per iteration) | +0.008 (1.8 SE); kept because it costs nothing |

**Where the learning comes from (live ablations)**

| Change | Result | Implication |
|---|---|---|
| Policy-gradient off | No change | The PG term contributes nothing; game outcomes currently teach the network nothing directly |
| Fight-search distillation off | −0.016 (3.2 SE) | Distillation carries the gain; without it the policy also sharpened about 3× faster |
| Distillation weight ×2 | −0.004 (null) | More weight on the same targets doesn't help |

**Diagnostics on the policy gradient**
- A 96-run update is about 97% noise.
- Critical batch size: fights 70–120 runs; travel about 60; card reward 160–320; shop about 210; events 800–6,000. Rest, potions and card selection show no detectable signal at any size measured.
- On a fixed dataset of about 6,100 runs, no update setting changed one update's gain:
  - learning rate, epochs, clip, KL, entropy
  - GAE lambda, group baselines
  - advantage estimators (act-cleared credit, win-only Monte Carlo, removing fight potential)
- One update's gain did not grow with 4× more data.

**Target quality (fight search), measured with 8 worlds and held-out scoring**
- Targets are already reliable: two independent world pairs agree on the argmax 99% of the time, and flips are right 97% of the time.
- Normal (hallway) rooms make up 67% of searched rows. Each unit of policy shift they cause is worth 15, versus 25 in Elite rooms and 41 at Bosses; in act 1 hallways it is 4. About half the shift is sharpening toward near-ties.

**More or better targets (live)**

| Change | Result |
|---|---|
| Fight search in normal rooms too | −0.019 (4.5 SE), worsening with iterations; +33% wall |
| Normal rooms with their distill weight fixed (no dilution) and completed-Q targets (no sharpening) | −0.017 (4.2 SE) |
| Normal rooms searched and played from the search, but not distilled | −0.011 (3.1 SE) |
| 4 worlds per fight search instead of 2 | −0.007 (null) |
| Card reward and shop run search in all acts | −0.0005 (null); +15–20% wall |

The third row means acting from search in rooms the raw network then has to play itself costs about −0.011 by itself. The likely cause is a mismatch between the data distribution and the policy.

**Cheaper iterations**
- Run search on 25% of eligible decisions: −0.006 per iteration (1.7 SE), but 36% less wall time. It is level at equal wall time.

**Nulls and losses**
- A bundle of Gumbel-style gated completed-Q targets, phasic policy gradient (PPG), an EWMA anchor, distillation 0.25 and projected leaves: null.
- Hard-state restarts (resume lost or low-HP fights): null over two seeds.
- Replaying earlier iterations' rows for weak-signal kinds: −0.005.
- Pretrained text embeddings of card and relic text: +0.004 (null).
- Offline one-update screens on fixed data did not predict live results. The offline winner (run-search distillation only, PG off) lost live, −0.016.

**Historical**
- Run-level search as a play-time teacher clearly improved act 1 and act 2 clear rates when used at play time: act 1 0.83 → 0.95, act 2 0.28 → 0.43. Distilling it gives much smaller gains.
- Earlier, an isolated act-2/3 combat curriculum gave 4× act-2 clears, the only large jump ever seen. It is now disallowed.

## What we think the evidence says (challenge this)

- Learning is almost entirely **imitation of fight search in Elite and Boss rooms**, plus run-search distillation for deck decisions. Search is a fixed-budget teacher: its targets are reliable but low-value outside high-stakes fights.
- **Win/loss outcomes are wasted.** The policy gradient is inert at this batch size, and big run-level value networks memorise rather than generalise.
- Adding targets where they are cheap but low-value hurts, and the actor/learner distribution mismatch appears to matter.
- Bosses in acts 2–3 are the bottleneck. Learning there is slow, and those states are rare: only about 17% of runs reach act 3.

## Research questions

1. **Sample efficiency of search distillation.** What makes expert-iteration and AlphaZero/MuZero-style training learn faster per game played?
   - Candidates include reanalyse (recomputing search targets on stored data with the newer network), Gumbel MuZero policy improvement, EfficientZero-style tricks, value-prefix and consistency losses, and prioritised replay.
   - Which of these fit a stochastic, single-player, hidden-information game whose final policy must be search-free?
   - Why might our completed-Q and Gumbel-style targets have been null here?
2. **Making the outcome signal count.** Given PG is inert and run-level critics memorise, what works in long-horizon, sparse, win-only settings?
   - Candidates include return decomposition (RUDDER), hindsight credit assignment, distributional or ensemble critics, critics trained with run-level grouping or regularisation against memorisation, advantage-weighted regression and other value-based or off-policy alternatives, and search-derived per-decision Q values used as advantages.
   - What batch sizes or variance-reduction tricks do comparable projects use?
3. **Where to spend compute.** Given a fixed GPU budget, what does the literature say about trading search budget per decision against number of games, and how should search be allocated adaptively (by uncertainty × stakes) across decisions?
   - Specifically: should we search more of the rare, high-stakes states (act 2–3 bosses and elites, deck decisions late in runs), and how without an isolated curriculum?
4. **Distribution mismatch between search policy and raw policy.** Why might acting from search in easy rooms hurt the raw network? Known remedies include mixing actor policies, off-policy corrections and acting with the raw network while only distilling.
5. **Generalisation and representation.**
   - Does scaling width or depth, using looped/recurrent-depth transformers further, or using auxiliary and self-supervised objectives (state prediction, card-effect prediction, contrastive run embeddings) speed RL learning in card games?
   - Our text embeddings were null at 10 iterations: is that expected, or is it a horizon issue?
6. **Starting from scratch.** What bootstrap schedule gets every decision kind a usable signal from random weights fastest? For example: random-policy search targets, short-horizon proxy rewards annealed out, or self-play population methods. Which give the fastest time to competence without violating "learn from full runs only"?
7. **Wall-clock engineering.** Which actor-learner architectures (IMPALA/APPO/SEED-style async, V-trace) and inference-batching strategies fit one GPU plus a fast CPU simulator? Collection is latency-bound on the Python policy server, not CPU-bound.
8. **Experiment methodology.** Our live 10-iteration A/B tests take about 4–8 hours each and detect about ±0.01; offline screens mispredicted. How do other RL projects screen ideas cheaply but reliably? Options include proxy metrics that predict live gains, smaller-scale replicas and learning-curve extrapolation.
9. **Prior art in deckbuilders and card games.** What has worked for:
   - Slay the Spire 1 bots, e.g. Bottled AI (20–52% via turn-level search at play time) and any RL agents
   - Hearthstone, Legends of Code and Magic, Magic: The Gathering, Dominion, Balatro, Monster Train
   - other roguelikes such as NetHack and its challenge winners
   
   Focus on what made those agents learn draft/deck-building and long-horizon run strategy efficiently.

## Output wanted

1. A **ranked shortlist of 5–8 concrete next experiments** for this system. For each, give:
   - the mechanism, and how it addresses one of the gaps above
   - expected effect size, or evidence from the literature
   - implementation cost (days)
   - compute cost (wall time per iteration)
   - how to test it with a paired 10-iteration live comparison
   - how it behaves from random weights (constraint 3)
2. A short section on **what the evidence above rules out or makes unlikely**, so we stop testing it.
3. A **reading list**, with links, of the most relevant papers and codebases, each with one line on why it matters here.
4. Clearly separate ideas that conflict with the constraints, if you think they are still worth knowing about.
