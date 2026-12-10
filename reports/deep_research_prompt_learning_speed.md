# Deep research prompt: faster learning toward a >90% win-rate Slay the Spire 2 agent

## Goal

Find methods that would let a reinforcement-learning agent for **Slay the Spire 2** (a single-player roguelike deckbuilder) reach a **90%+ win rate at Ascension 0**. The rate must come from the trained network alone, with **no search or lookahead at play time**. The target is a few weeks of wall-clock training on one workstation.

I want two things:
1. A faster **learning rate per game played**: sample efficiency and signal quality.
2. A faster **wall-clock time per game played**: throughput.

The agent will be used to **advise a human player** on their own runs. Its decisions and per-option evaluations must therefore come from the raw network: a policy over options plus a value estimate per option. A human can't run simulations mid-game, so a system that only wins with play-time search (MCTS, rollouts, beam search) doesn't meet the goal.

Search, rollouts and simulators are allowed as **training-time** tools, for example as teachers, targets or data generators.

## Hard constraints

- **No play-time search.** Evaluation and real use are greedy or sampled play from the network.
- **Learn from full runs.** The agent must learn from playing full runs, not from hand-built curricula or separate training on specific fights. For example, no dedicated boss-fight training set. Some allowed variations:
  - Restarting a run from a saved state at a boss entrance is allowed, because it's still the agent's own run play.
  - Changing how credit is assigned within runs is allowed.
- **One workstation:**
  - CPU: AMD Ryzen 9 9950X3D, 16 cores / 32 threads.
  - RAM: 60 GB, with a 4 GB swap. The trainer process grows to 30–40 GB during training.
  - GPUs: 2× AMD Radeon RX 7900 XT, 20 GB each, using ROCm/HIP and PyTorch. Plan for **both** GPUs doing compute.
  - One GPU also drives the desktop display. A first attempt to run compute on it caused GPU memory-access faults and once crashed the desktop compositor (Hyprland on Wayland), so it needs stabilisation work. That GPU's memory use was only 8 GB of its 20 GB when it faulted, so running out of memory wasn't the cause.
  - On the other GPU, which has no display, a similar fault came from eager forward passes on a side stream racing CUDA-graph replays in another thread. It's fixed, but one rare fault remains (about 1 per 8 hours).
  - Compute kernels are launch-latency-bound. We already use CUDA/HIP graph capture and `torch.compile`.
- **No human gameplay data is available** for imitation learning. Methods that need it should be marked as such, and say what they would need.

## Current system

### Game engine
- A fast C#/.NET reimplementation ("sim") of the game, verified decision-for-decision against the real game, at about **1.3 ms per decision**.
- Save and restore of a game state takes about 1.5 ms. That makes branching, restarts and "common random numbers" (replaying the same random seeds for paired comparisons) cheap.
- We run 80–100 sim processes at once.

### Model
- One unified transformer: d=512, 8 heads, about 18.5M parameters, with a layer layout of 1 prelude / 2 core / 1 coda.
- Its input is the full game state: cards, enemies, powers, relics, potions, map, and candidate actions as tokens.
- Outputs:
  - a policy that scores each candidate action;
  - a value head estimating the probability of winning the run;
  - auxiliary heads.
- The same model handles every decision type: combat (card plays and targets), map pathing, card rewards, shop, rest sites, events, potions and card selection.

### Training algorithm
PPO with:
- a win-only terminal reward plus continuous potential-based shaping;
- per-decision-kind advantage centring;
- a KL anchor;
- an exponential-moving-average snapshot of the weights;
- a fitted run-level critic, a value-refit model and a within-fight temporal-difference critic.

### Iterations
- Each iteration plays 384 full runs (5 characters), plus training-time search: fight search, and run-level search that rolls each option out to the act boss and scores it with a learned value.
- One iteration takes about **24 minutes**: about 20 minutes collecting and 4–5 minutes on the update.
- Collection is limited by GPU inference latency, not CPU or the Python GIL.

### Evaluation
- Paired common-random-number comparisons: each checkpoint is compared with a baseline from the same about 660 start states and the same random worlds, using greedy play with no search.

## Current performance (raw network, no search)

- **Full-run win rate:** about **0.5–1%**.
- **Act clear rates:** act 1 about 0.80; act 2 given act 1 about 0.22.
- **Act-3 bosses:** rarely beaten.
- **Boss fights are the bottleneck.** Earlier measurements:

| Boss | Win rate |
|---|---|
| Queen | 3.5% |
| Aeonglass | 7% |
| Kaiser Crab | 24% |

- **Human reference:** top players win close to 100% at A0 and about 60% at A10. The average player wins about 16%.

## What we have measured and tried

- **Improvement rate:**
  - A 10-iteration PPO run (3,840 runs) improves act-boss win rate by about +0.02.
  - The gain levels off by about iteration 8.
  - A longer earlier run showed a flat trend from iteration 20 to 100 on the full game.
- **Gradient noise:**
  - At 96 runs per update, about 97% of the policy-gradient update is noise.
  - The batch size where updates stop being noise-dominated is about 100 runs for fights and about 250 for card rewards and shops. Events, rest sites and potion use need more than 1,000 runs, or show no learnable signal at all.
  - Four times larger batches helped: +0.036 boss win at equal games.
- **Distilling search into the network** (expert-iteration style) **hurt**:
  - Distilling fight-search results made fight play worse, causing about 60% of an observed decline.
  - Search value estimates were biased, especially for potion use.
  - Learned value leaves used in search inherited the critics' biases.
- **Run-level search:**
  - Its value estimate is right when it says an option is worse than the default.
  - It gives no gain when it says an option is better.
  - Only about 2–3% of searched decisions produce a confident target.
- **Run-level win critics** overfit.
- **A bundle of training-stability tricks had zero effect.** It included:
  - confidence-gated search targets for fights;
  - phasic policy gradient (PPG);
  - per-kind policy gradient;
  - an EWMA anchor;
  - a projected search leaf;
  - lower distillation weight.
- **Grouped boss-entry restarts help modestly, and the gain grows with training.** Each restart replays a boss fight from the same entry state with several sibling attempts across a few random worlds. Measured over two seeds:

| Iteration | Boss-win gain vs control |
|---|---|
| 6–10, pooled | +0.008 (1.8 standard errors) |
| 10 | +0.011 (2.1 standard errors) |

- **Throughput work already done:**
  - CUDA graphs, `torch.compile`, a batched policy server and an asynchronous leaf valuer.
  - Collection time went from 1,209 s to about 620 s per iteration.
  - Moving from the real game to the sim gave a 20x or greater speedup.

## Research questions

For each method, give evidence from published work or credible open-source projects, including games similar in structure:
- other deckbuilders and roguelikes;
- card games such as Hearthstone, Legends of Runeterra, MTG Arena and Dominion;
- imperfect-information games;
- long-horizon sparse-reward tasks such as NetHack, Dota 2, StarCraft, Gran Turismo and AlphaStar's league training.

Also give an estimated effect size, implementation cost, and whether it fits the constraints above.

### 1. Sample efficiency for long-horizon, sparse-win roguelikes

A run has about 50 floors and thousands of decisions, and the win rate is about 1%. Which methods most improve learning per game?
- Credit assignment over very long horizons:
  - return decomposition and RUDDER;
  - hindsight methods;
  - learned or potential-based shaping that stays policy-invariant;
  - per-subgoal critics (fight, act, run).
- Off-policy and replay-based actor-critic methods (V-trace/IMPALA, Retrace, MuZero Reanalyse, replay with importance correction) instead of on-policy PPO.
- Distributional or win-probability critics, and how to stop them overfitting when wins are rare.
- Start-state distribution methods:
  - Go-Explore;
  - restarting from states where the agent struggles;
  - prioritised level replay;
  - "reverse curriculum" from boss entries.

  These must stay within the agent's own runs.

### 2. Using a fast simulator for training without play-time search

- Expert iteration and AlphaZero-style policy improvement, where the network must stand alone at test time. Why does distilling search sometimes hurt the raw policy, and how do successful systems avoid it? Relevant ideas include:
  - Gumbel MuZero / policy improvement by planning with Gumbel;
  - Sampled MuZero;
  - visit-count vs Q-value targets;
  - bias in learned-value leaves;
  - search over chance nodes, and stochasticity.
- How to make simulator rollouts cheap, unbiased teachers for **strategic** decisions (card picks, pathing, shop), where outcomes play out 10–50 floors later.
- Policy distillation and DAgger-style data aggregation from a stronger but slower teacher.

### 3. Scaling laws and batch and model size

- Evidence on model size, batch size and data scale for RL in complex games: OpenAI Five, AlphaStar, the Gran Turismo Sophy agent, NetHack agents, and "scaling laws for single-agent RL". Given about 1 GPU-week, what should we expect?
- The critical batch size per decision type, given our measured noise. How do large-batch systems keep learning efficient per sample?
- Population, league or self-play methods. These are less relevant to single-player play, but quality-diversity or population-based training may still apply.

### 4. Wall-clock throughput on two latency-bound GPUs

- How best to split the work across two GPUs on one machine. Options include inference vs learning, actors vs learner, policy server vs search/value server, and data-parallel learning.
  - In our earlier test, both GPUs serving inference gave about 15–20% more throughput than one, limited by a single-threaded Python main loop.
- How to run reliable compute on a GPU that also drives a Wayland desktop under ROCm. Cover:
  - causes of memory-access faults and ring timeouts;
  - compute/graphics queue priority;
  - isolating or limiting compute queues;
  - driver and kernel settings;
  - known amdgpu/ROCm bugs with concurrent graph replays across streams and threads.
- Architectures for actor/learner separation on one machine, such as Sample Factory, SEED RL, EnvPool and PufferLib.
- Inference batching at high frequency with small batches: graph capture, persistent kernels, smaller "actor" models distilled from the learner.
- Learning while collecting (asynchronous PPO or APPO, IMPALA-style lag correction) versus stop-the-world iterations.
- Practical AMD ROCm limits and tricks for this setup, for example multi-process service equivalents, stream priorities and avoiding GPU faults from concurrent streams.

### 5. Representation and architecture for deckbuilders

- Set and transformer encoders for cards, relics and enemies; candidate-action scoring architectures; handling a large card and relic vocabulary that changes with game patches.
- Auxiliary and self-supervised objectives that speed RL in card games: predicting the next state, damage taken, fight length, or deck strength.
- Is one unified model for combat and strategic decisions better or worse than separate specialised networks with a shared value?

### 6. Advice-quality targets

- Methods that make a policy's per-option probabilities and per-option values calibrated and trustworthy for human advice, not just high-winning. Examples: calibration of win-probability heads, uncertainty estimates, explaining option values.
- How to measure "advice quality" without play-time search.

### 7. Prior work on Slay the Spire specifically

Cover Slay the Spire 1 and 2: published papers, theses, blog posts, open-source bots (for example "bottled AI" and any RL or MCTS bots), and community tools. What win rates did they reach, with which methods, and did any work without play-time search?

## Desired output

1. A **ranked list of the 10 most promising methods** for our situation. For each:
   - mechanism;
   - evidence;
   - expected effect on learning per game and on wall clock;
   - implementation effort (days);
   - risks;
   - how to test it cheaply with a paired evaluation of 10 iterations or fewer.
2. **A realistic projection:** with the best combination, how many games or GPU-hours might reaching 90% A0 take, and what is the dominant uncertainty? If 90% looks unreachable on this hardware, say so and give the best realistic target.
3. **A suggested 2–4 week experimental plan,** ordered so early experiments decide later ones.
4. Citations, with links, for every claim. Mark clearly what is established, what is speculative, and what is extrapolated from different domains.
