# AlphaSlayer: handoff (2026-12-02)

This is written for whoever (human or model) picks up the project next. It covers the goal and the rules the owner
(Kyler) has set, what the system is, where training stands, everything tried in the last ~2 months with its measured
result, and the open problem. Numbers are from paired evaluations unless marked otherwise. Nothing since commit
38282b8 is committed (see section 9).

---

## 1. Goal and rules

**Goal.** Train a network that wins Slay the Spire 2 runs (A0, all characters) from full runs alone, and learns
**fast**: Kyler's target is ~100% win in under a day of training. Top human players win ~100% at A0 and ~60% at A10.
The average-player figure of 16% is not the target. **Where we are: ~2% full-run wins, 84% act-1 clears, 23% act-2
clears** (lp_b_ema10, sim, raw network, 480 runs). That is far from the goal, and the last month of experiments has
not moved it.

**Rules from Kyler (all deliberate, please keep them):**
1. **Learn from full runs only.** No isolated boss or fight curricula, no scenario training, no targeted replay. An
   act-2/3 combat curriculum once worked, and it was still rejected because it defeats the point.
2. **No search at play time.** Evals and real use go through the raw network only, because Kyler wants advice a
   human can follow mid-game. Search is fine as a training tool, as a teacher or for targets.
3. **The final run starts from random weights.** Every decision kind (combat, travel/route, card_reward, shop,
   event, rest, card_select, potion use) needs a live learning signal. A recipe that only looks fine because the
   starting checkpoint inherited a skill is not acceptable.
4. GPU over CPU. Use the CPU only for tiny correctness tests.
5. One experiment on the GPU at a time. Diagnose slow things small first (one game, a short probe), never by
   batching A/Bs.
6. Verify delivery, not just execution: assert that requested quantities were actually delivered, and prove a test
   bites by reintroducing the bug.
7. Commit or push only when asked. Never send the user's email anywhere.

---

## 2. System overview

**Engine.**
- `sim/` is a C# reimplementation of the game rules (sts2-sim, adapted). It is the training engine because it is
  ≥20x faster than the real game.
- `sim/simserve` (SimServe.dll) speaks the same newline-JSON protocol as the real-game probe mod (`probe/`).
- Fidelity: 1999/2000 recorded runs replay exactly; observations and legal lists are identical on 354k decisions.
- The real game (Godot headless + `probe/` mod) is the reference. Use it for recordings and real-game evals only.
- Every sim change is logged in `sim/CHANGES.md`.

**Model** (`python/alphaslayer/unified/net.py`).
- One network for every decision: wide and shallow, d512, prelude/core/coda 1/2/1, ~18.5M params.
- Loop 2: the core is applied twice (`--loop-policy 2`). Adopted after a 2-seed result: +0.012 boss win, 3.1 SE.
- Heads: policy per decision kind, plus value and aux heads (P(win), act clear, per-fight win, remaining hp).
- Objective: win-only, with potential-based shaping (acts cleared plus per-fight win probability).

**Training** (`python/train_unified.py`, about 1,800 lines).
- Launch: `logs/s1/run.sh NAME CONTROL ITERS [flags]`. Flag sets are in `logs/s1/flags.sh` (BASE + CONTROL).
- Start checkpoint: `logs/s1/it0_hp.pt`. Every arm since November starts there.
- **Current baseline, lp_b** = CONTROL + `--boss-restarts 24 --loop-policy 2` on seed prefix `B_`.
  - 384 runs plus 192 boss restarts per iteration, ~22 min per iteration on one 7900 XT.
- Signal sources per iteration:
  - **Fight search** at Elite/Boss rooms: k=4 candidates, 2–8 paired worlds, FightCritic leaf. Distilled into the
    policy. **This is the only measured source of learning** (section 4).
  - **Run search** (`python/alphaslayer/unified/runsearch.py`, SimServe `RunSearch.cs`) on card_reward, shop,
    event, rest, travel, potion_gate, card_select.
    - Leaf: walk 2 floors, then a learned value model V (`value_ft.pt` + online refit).
    - Uses `--run-z 3 --run-toward-greedy`, so it can only move a sampled option **toward the network's own greedy
      pick**. It never teaches "better than greedy".
  - **PPO policy gradient** on every kind, with lambda per floor and per step plus a logistic run critic. Measured
    inert (section 4).

**Evaluation.**
- **CRN paired eval**, the main gate: `python/crn_eval.py`, wrapper `logs/crn/crn.sh`, analysis `logs/crn/crn_an.py`.
  - At sampled decisions, both policies continue from the same save in the same re-rolled worlds to the act boss.
    The difference is exactly 0 where they agree.
  - Must use `--fp32`.
  - ~660 starts take ~13 min and give SE ~0.005 on boss win.
- Arm vs arm: `logs/upd2/arm_cmp.py X lp_b [its]` pairs two arms' CRN files cell by cell, pooled over
  iterations 6/8/10 (EMA snapshots).
  - **Caveat: its SE is evaluation noise only.** Training-trajectory noise between two runs of the same recipe is
    not measured yet. See section 6.
- Full-run eval: `python/search_eval.py --engine sim` (raw network when no search flags are given).

**Automation used in December.**
- `logs/tgt/driver.sh` pops arms from `logs/tgt/arms.txt` (`name|loop|flags`).
  - Trains each arm to it6 and runs CRN; stops a loser at ≤ −1.5 SE; otherwise trains to it10, runs CRN at
    ema10/ema8, and pools.
  - Results go to `logs/tgt/driver_results.txt`.
- Stop it with `touch logs/tgt/STOP`. **STOP is currently set; delete it to resume.**
- Parked arms that never ran are in `logs/tgt/arms_hold2.txt` (lp2_b, wm_b, l3_b).

---

## 3. Where performance stands

| checkpoint | full-run win | act 1 clear | act 2 clear | note |
|---|---|---|---|---|
| it0_hp (start of every Nov/Dec arm) | — | — | — | CRN boss win ~0.52 at sampled starts |
| lp_b_ema10 (10 iterations, ~3.7 h) | 0.023 | 0.840 | 0.233 | +0.037 boss win vs it0 (5 SE) |

- Every recipe gains about +0.02 to +0.04 CRN boss win over it0 in 10 iterations, then flattens. Earlier long runs
  (M13, 100 iterations) were flat on the full game.
- Win rates from before 2026-10-27 are inflated by a Test Subject fake-win bug, fixed.
- Act-3 bosses are the wall:
  - Queen ~3.5% (400 hp, 99-stack debuffs).
  - Aeonglass ~7%.
  - Act-2 Kaiser Crab ~24%.

---

## 4. What is established (the important findings)

1. **Learning = distillation of fight search. The policy gradient is inert.**
   - Live arms vs lp_b:
     - PG off + no fight distill: −0.016 boss win (3.3 SE).
     - No fight distill, PG kept: −0.016. Identical, so PG adds nothing.
     - Distill weight ×2: null.
   - Offline gradient studies: run-decision PG adds nothing (real vs permuted advantages are the same).
   - Critical batch sizes are ~100 runs for fights, 160–320 for card_reward and shop, and 800–6,000+ for events.
     rest, potion_gate and card_select show no detectable signal at all.
2. **Search targets are the lever, and more of the same targets hurts.**
   - Searching Monster (hallway) rooms too: −0.019 (4.5 SE). The cause is acting from search in hallways, a
     distribution shift.
   - More samples per search: null. Normal-room targets are already 97–99% reliable but carry little value per
     push.
3. **Run search cannot teach past greedy.**
   - Verdict test (10-22): walked to the end of the run, the leaf is right when it says an option is *worse* than
     greedy (−0.13 acts, SE 0.02). Its *better* verdicts are worth +0.01 (SE 0.03).
   - Hence `--run-toward-greedy`. In lp_b only ~2.8% of searched run decisions change a pick.
   - **From scratch, route/deck/event decisions therefore have no improve-past-greedy signal** (rule 3).
4. **Today (12-02): neither run-search leaf beats the network at play time.** Diagnostic `logs/tgt/rsdiag.sh` used
   the same 480 seeds, lp_b_ema10, deck decisions (card_reward, shop, card_select) in acts 1–2, overrides allowed at
   z 3, and no fight search in any arm. Analysis: `logs/tgt/rsd_an.py`.

   | arm | win | a1 | a2 | vs R (paired) |
   |---|---|---|---|---|
   | R raw network | 0.023 | 0.840 | 0.233 | — |
   | T teleport leaf (deck jumps to the act boss, 8 plays) | 0.008 | 0.844 | 0.252 | a1 +0.004±0.016, a2 +0.019±0.018 (+1.0 SE), win −0.015±0.006 (−2.3 SE); progress +0.008±0.027; 40x slower |
   | V training leaf (2 floors + refit V) | 0.013 | 0.840 | 0.237 | a1 +0.000±0.016, a2 +0.004±0.021, win −0.010±0.007 (−1.5 SE); progress −0.006±0.029; 15x slower |

   - Both leaves override deck picks (T 7%, V 16%) and gain nothing on act clears. Both lean negative on full-run win,
     but that rests on only 4–11 wins per arm.
   - In October the teleport leaf gave +0.09 act-1 clears over a much weaker network. Against today's network its
     overrides add nothing measurable: the network has caught up with what the leaf can see.
5. **Noise scale.**
   - A single "is option A slightly better than B" call is unaffordable. The per-decision walked-value SD is
     ~0.36 acts, so detecting a 0.02 effect needs ~1,300 pairs.
   - Checkpoints swing ±0.02 boss win per iteration. Pool iterations, and never judge on one checkpoint.
6. **Offline one-update screens do not predict live results.** Example: run-distillation-only won offline and lost
   live by 3.3 SE. Only trust live arms.

---

## 5. What has been tried (live arms vs lp_b unless stated; boss win, pooled it6/8/10)

| arm | change | result |
|---|---|---|
| lp_b | loop 2 (vs cb_b) | **+0.012 (3.1 SE, 2 seeds): adopted** |
| hd_*, kr_*, tx_* | hard boss restarts / replay of event-rest-potion rows / text embeddings | null / −1.1 SE / null |
| lp4_b, lp8_b | loop 4 / 8 | stopped, no gain |
| nr_b, nf_b | PG off + no fight distill / no fight distill | −0.016 each |
| dc_b | distill weight ×2 | −0.004 (null) |
| mo_b, mc_b, m0_b | Monster-room fight search (various weights) | −0.019 / −0.017 / −0.011 |
| s4_b | 4 search samples | −0.007 (null) |
| rf_b | run search on 25% of decisions | −0.006 per it, −36% wall: level at equal wall time |
| ra_b | card_reward+shop searched in all acts | −0.0005 (null), +15–20% wall |
| da_b | DAgger-style acting from search 50% | −0.0036 (−1.0 SE) |
| bs_b | boss-restart search | −0.0051 (−1.5 SE), +17% wall |
| rs_b | restart search | −0.0066 (−1.8 SE) |
| S1 bundle | cq-gate targets, PPG, EWMA anchor, projected leaf, distill 0.25 | = control |

**Suspicion:** da_b, bs_b and rs_b all match lp_b at it6 and trail by ~0.005–0.01 at it10, each with the same gain
over it0. lp_b's own trajectory may have been a lucky draw. **lp2_b (lp_b repeated, flags empty) was queued to
measure this and never ran.** Run it before reading any more ±0.005 differences.

---

## 6. The open problem (what Kyler asked for last)

- **12-02 request 1:** "see if there is a way that route, deck and event decisions can get learning signal and can
  improve on the networks choices."
- **12-02 request 2:** "reliably tell if something is slightly better, that way the model can actually approach good
  decisions rather than just moving away from bad decisions."

Current state of that line:
- Neither existing leaf is a teacher past greedy (section 4.4).
- Per-decision verdicts are too noisy (section 4.5).
- PG on run decisions is inert at today's batch sizes (section 4.1).

**Ideas designed but not run** (my recommendations, unvalidated):

1. **Planted-improvement benchmark** (built and bite-tested, never run).
   - What it does: at searched decisions, the greedy option is played plain and again with a small change of known
     sign (`max_hp:3`, `gold:20`, `upgrade:1`, `remove_strike:1`, `hp:6`) in the same worlds.
   - Estimators: TEL (teleport), V2 (training leaf), ACT (walk to the act boss), FULL (walk to the end of the run).
   - It measures each leaf's power (effect in noise units d, and worlds needed for a 2-SE call) and its bias per
     channel. It tells you which leaf can see "slightly better", and how much it costs.
   - Script `logs/tgt/plantq.sh`, analysis `logs/tgt/plant_an.py`.
   - Needs the sim build in `sim/simserve/bin/plant` (`ALPHASLAYER_SIMSERVE`; training uses `bin/Release`). Code:
     `Spec.Plant`/`ApplyPlant` in `sim/simserve/RunSearch.cs` and `ServeSource.cs`; `--run-plants` in
     search_eval/runsearch/runenv.
   - About 4–6 h.
2. **Ungated learning from unbiased noisy values.** Instead of a z=3 verdict per decision, use all-action / vine
   policy updates.
   - Every option at a decision gets a paired rollout value, the advantage is used directly, and noise averages
     out over many decisions.
   - This is how small improvements accumulate. It requires a leaf that is unbiased, even if noisy (FULL or ACT
     walks; idea 1 says which).
3. **Variance reduction without bias.**
   - AIVAT-style luck correction at chance nodes: subtract a learned baseline's expected value of each random
     outcome (card draws, rewards, encounters). DeepStack reported ~85% variance cuts.
   - Paired worlds (CRN) are already used inside rollouts.
4. **Fight-gauntlet leaf.** Score a deck by playing the run's upcoming elites, hallway fights and boss on shared
   seeds with HP carried between them. Planned only if T beat R; it did not, so it is lower priority now.
5. **A stronger external prior for non-combat decisions.** An LLM teacher was considered on 10-30 and deferred.
   Kyler leaned toward a recent Gemini model for its StS2 knowledge. Whether this fits rule 1 is Kyler's call.

**A blunt assessment for the next owner.**
- Learning is bounded by the quality of fight-search targets, and run-level decisions have no working teacher.
- The 100%-in-a-day goal needs a different signal source, not tuning. Every tuning arm since November is within
  ±0.01 of lp_b.
- The most promising unexplored direction, in my view, is section 6 idea 2 on top of whichever leaf idea 1 shows is
  unbiased.
- An expert-iteration design with a learned dynamics-free value (AlphaZero-style MCTS over run decisions,
  distilling visit counts) has not been tried at the run level either. The cost per run decision is the obstacle:
  ~3–10 s each today.

---

## 7. Operational gotchas (these cost days)

- **GPU.**
  - Compute runs on the headless 7900 XT: `HIP_VISIBLE_DEVICES=1 HSA_ENABLE_SDMA=0`.
  - The display card's ring timeouts take down the desktop.
  - Check the SMU before each launch: `journalctl -k -b | grep -c "SMU is in hanged"` must be 0. Use `grep -c`,
    not `-q`, because with pipefail `-q` misreads a hit. A launch onto a hung SMU ends in an unkillable D state.
  - Rare GPU page faults abort the trainer (exit 134, multi-GB core dump). `run.sh` resumes from the last snapshot.
- **Environment for every launch:** `PYTHONHASHSEED=0` (run-policy token hashing),
  `XDG_DATA_HOME=$(./headless_home.sh)`, `python/.venv7`.
- **Memory.** 60 GB RAM; earlyoom runs with `-m 10 -s 10`; trainer RSS scales with `--pool`; `/tmp` is RAM.
- **Run search** needs `--slots` > `--max-live`, or it deadlocks.
- **Never edit a running bash script.** Bash reads by offset. Edit a copy.
- **Stopping a run:** kill the `run.sh` retry loop as well as the trainer, or it relaunches. Kill by PID; never
  `pkill -f` a pattern that matches your own shell.
- **CRN must be `--fp32`.** bf16 flips near-ties: 12% of A-vs-A pairs differ.
- Sim engine rejects game-only flags (`--probe-unlocks=all`, `--probe-block-wait`). `search_eval.py` filters them.
- The final summary line of `search_eval.py` prints "searched decisions 0" with the sim engine. Cosmetic: the
  per-batch "run search: N decisions, changed X/Y" line is the real count.

---

## 8. Where things live

| what | where |
|---|---|
| design docs | `docs/UNIFIED_MODEL_DESIGN.md`, `docs/CAPABILITIES.md`, `docs/RESEARCH_BRIEF.md` (older) |
| reports | `reports/` (search-target findings 11-04/05, stall synthesis, deep-research prompts) |
| trainer / model / search | `python/train_unified.py`, `python/alphaslayer/unified/{net,ppo,collector,search,runsearch,critic,valuefit}.py` |
| run pool (engine driver) | `python/alphaslayer/runenv.py` (RunPool) |
| sim + server | `sim/sts2-sim`, `sim/simserve` (`RunSearch.cs`, `ServeSource.cs`), `sim/CHANGES.md`, fidelity tools `sim/tools` |
| real-game mod | `probe/src` |
| checkpoints | `logs/s1/*.pt` (it0_hp, lp_b and arms, `_emaN`/`_snapN`), `*.pt.value.pt` (run value model state) |
| results logs | `logs/tgt/driver_results.txt`, `logs/tgt/*.out`, CRN files in `logs/crn/`, `logs/s1/crn_*` |
| play-time diagnostics | `logs/tgt/rsdiag.sh`, `rsd_an.py`, `logs/eval_runs/rsd_*_g.json`, dumps `logs/tgt/rsd_*.jsonl` |
| planted benchmark (unrun) | `logs/tgt/plantq.sh`, `plant_an.py` |

Fuller history is in the previous assistant's notes (outside the repo, at
`~/.claude/projects/-home-kyler-Documents-AlphaSlayer/memory/`, one file per finding).

---

## 9. State at handoff

- No training or eval is running. The driver is stopped (`logs/tgt/STOP`). The planted benchmark was cancelled
  before it started.
- `logs/tgt/arms_hold2.txt` holds the unrun arms: lp2_b (lp_b replicate, **run this first**), wm_b
  (`--search-mass 1.0`), l3_b (loop 3).
- Uncommitted: everything since 38282b8 (probe, python, sim, logs). The sim plant build is in
  `sim/simserve/bin/plant`; `bin/Release` is the training build.
