"""Greedy fixed-seed evaluation WITH one-step lookahead search in fights (probe FightSearch).

At every combat decision in the searched room types, the game restores the fight, simulates
each legal choice (draw pile shuffled with a search-only RNG), and sends the resulting
positions here; each is valued with the training potential

    phi = P(win this fight) * (w_act * (act + 1) + w_hp * hp%)        (ppo.potential)

(a won fight: P = 1 at its final hp; a lost one: 0), and the decision takes the choice with
the highest value. Everything else is the plain greedy policy. Plays the same EV_ seeds as
train_unified's evaluation, so the per-run file pairs with any greedy eval (pair_evals.py).

    PYTHONPATH=. .venv7/bin/python search_eval.py --ckpt unified_m4_td2_it50.pt --rooms Boss,Elite
    PYTHONPATH=. .venv7/bin/python search_eval.py --ckpt unified_m4_td2_it50.pt --rooms ""  # no search
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.runenv import RunPool
from alphaslayer.unified import features as FT
from alphaslayer.unified import search as SR
from alphaslayer.unified.runsearch import RunSearcher, parse_kind_acts
from alphaslayer.unified.critic import RunCritic
from alphaslayer.unified.collector import load_net, make_greedy_actions, make_policy

HERE = os.environ.get("ALPHASLAYER_HERE") or os.path.dirname(os.path.abspath(__file__))
CHARS = ["IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"]   # = train_unified.CHARS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rooms", default="Boss,Elite", help="room types to search ('' = none)")
    ap.add_argument("--mode", choices=["ply", "turn"], default="ply",
                    help="ply: every choice one step deep; turn: the policy's top-k choices, each "
                         "played to the end of the turn by the policy, in --samples sampled worlds")
    ap.add_argument("--cands", type=int, default=12, help="ply: choices valued per decision")
    ap.add_argument("--k", type=int, default=4, help="turn: max candidates (by the policy's prior)")
    ap.add_argument("--mass", type=float, default=0.95, help="turn: stop adding candidates at this prior mass")
    ap.add_argument("--samples", type=int, default=2, help="turn: sampled worlds per candidate")
    ap.add_argument("--run-search", default="", help="run decisions to search, e.g. card_reward,shop,travel,event")
    ap.add_argument("--run-k", type=int, default=3, help="run search: options valued (the policy's top k)")
    ap.add_argument("--worlds", type=int, default=4, help="run search, routes: sampled worlds per option")
    ap.add_argument("--boss-plays", type=int, default=2, help="run search, routes: boss playouts per world")
    ap.add_argument("--deck-plays", type=int, default=8,
                    help="run search, card reward/shop: boss playouts straight after the option")
    ap.add_argument("--max-live", type=int, default=6, help="run search: slots playing live runs")
    ap.add_argument("--w-dmg", type=float, default=0.5,
                    help="run search: a lost boss playout's value per unit of boss hp removed, x a win's")
    ap.add_argument("--z", type=float, default=1.0, help="run search: paired t to override the policy")
    ap.add_argument("--verify", action="store_true",
                    help="run search: only check that a rollout's replay lands on the live decision")
    ap.add_argument("--verify-drop-last", action="store_true",
                    help="negative control for --verify: replay one logged answer short; must mismatch")
    ap.add_argument("--run-dump", default=None, help="run search: jsonl, one line per searched decision")
    ap.add_argument("--run-acts", default="1",
                    help="run search horizon in act bosses (1 = the next act boss; 2 = through the "
                         "next act to its boss; the final boss always ends it); comma list = per "
                         "act of the decision, e.g. 1,2")
    ap.add_argument("--run-compare-acts", type=int, default=0,
                    help="horizon test: also value every option at this horizon (dumped only)")
    ap.add_argument("--run-rounds", type=int, default=1,
                    help="sequential playouts: up to this many rounds per decision, stopping when "
                         "the leader beats every option by z or cannot at the full budget")
    ap.add_argument("--run-final-margin", type=float, default=0.0,
                    help="run search: a final-boss win is worth 1 - m + m x hp fraction left")
    ap.add_argument("--run-final-plays", type=int, default=0,
                    help="run search: boss playouts per round for final-act deck decisions (0 = deck plays)")
    ap.add_argument("--run-kind-acts", default="",
                    help="run search: kind:acts,... searches that kind only in those act indices (e.g. event:0/1/2)")
    ap.add_argument("--run-min-act", type=int, default=0, help="run search: only search decisions from this act index on")
    ap.add_argument("--run-alt-leaf", default="",
                    help='run search dump: also value every rollout with these leaf settings, e.g. {"final_margin": 0}')
    ap.add_argument("--run-value-model", default="",
                    help="run search: a learned run-state value (train_value.py) valuing where walks stop (--run-floors)")
    ap.add_argument("--run-compare-floors", action="store_true",
                    help="run search dump: also value every floor-horizon arm by a full walk to the boss")
    ap.add_argument("--run-floors", type=int, default=0,
                    help="run search with --run-value-model: walked rollouts stop after this many map steps")
    ap.add_argument("--run-path-out", default="",
                    help="run search: append every walked rollout\'s map-step states and outcome here (value training data)")
    ap.add_argument("--run-reseed", action="store_true",
                    help="run search: walked rollouts re-roll randomness from (world, floor) at every room")
    ap.add_argument("--run-compare-reseed", action="store_true",
                    help="run search dump: also play every walked arm with reseeding flipped")
    ap.add_argument("--run-teleport-deck", action="store_true",
                    help="run search: value deck changes by teleporting the deck straight to the act boss "
                         "(one boss fight) instead of walking there (the default)")
    ap.add_argument("--run-compare-walk", action="store_true",
                    help="run search dump: also value every deck decision the other way (teleport vs walk)")
    ap.add_argument("--run-death-leaf", action="store_true",
                    help="run search: a death before the horizon is worth w_dmg x fatal-fight damage x P(win) at its entry (needs the critic)")
    ap.add_argument("--run-min-units", type=int, default=0,
                    help="run search: no option is called better on fewer paired units (worlds/playouts)")
    ap.add_argument("--run-futility", type=float, default=1.0,
                    help="run search: before --run-min-units, stop only if t*sqrt(budget/used) < z*this")
    ap.add_argument("--run-deck-worlds", type=int, default=4,
                    help="deck changes with --run-acts > 1: worlds per round")
    ap.add_argument("--run-critic", default=None,
                    help="value leaf: a RunCritic state (e.g. unified_m4_m10.pt.critic.pt)")
    ap.add_argument("--deadline", type=float, default=7200)
    ap.add_argument("--rollout-ckpt", default="", help="run search rollouts play this (small, distilled) net")
    ap.add_argument("--compare-rollout-ckpt", default="", help="rollout-policy test (needs --rs-threads, --run-dump): a second arm plays every option in the same worlds with this net")
    ap.add_argument("--rs-threads", type=int, default=0, help="answer run-search rollout decisions on this many worker threads")
    ap.add_argument("--trainer-cpus", default="", help="pin the server here and the games elsewhere (as train_unified)")
    ap.add_argument("--graph-compile", default="",
                    help="torch.compile mode for the captured inference graphs ('' = eager kernels; "
                         "'default' halves a pass, 'max-autotune-no-cudagraphs' more, slower to compile)")
    ap.add_argument("--batch-timeout", type=float, default=0.001,
                    help="server: seconds to wait for more requests before a network pass")
    ap.add_argument("--timer-suspend", action="store_true",
                    help="search polls on a 1 ms timer (the old, slower replay) instead of per frame")
    ap.add_argument("--no-graphs", dest="graphs", action="store_false",
                    help="eager bf16 policy passes instead of replaying recorded GPU graphs (graphrun.py)")
    ap.add_argument("--no-fuse", action="store_true",
                    help="one network pass per request type (the server before fusing; A/B)")
    ap.add_argument("--probe-arg", action="append", default=[],
                    help="extra game flag, e.g. --probe-arg=--probe-search-test-retry (tests)")
    ap.add_argument("--search-yield-every", type=int, default=0,
                    help="game waits per real frame while searching (0 = as in live play)")
    ap.add_argument("--engine", choices=["game", "sim"], default="game",
                    help="game: the headless game with the probe (the reference); sim: SimServe (--mode turn only)")
    ap.add_argument("--game", default="data/sts2_testgame")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--runs-per-env", type=int, default=4)
    ap.add_argument("--seed-prefix", default="EV", help="run seeds are <prefix>_<iter>_<i>...: a different prefix, different seeds")
    ap.add_argument("--eval-iters", type=int, default=5)
    ap.add_argument("--loud", action="store_true", help="game stdout/stderr to this process (native crashes)")
    ap.add_argument("--only-runs", default="", help="comma-separated run ids to play (repro one seed)")
    ap.add_argument("--job", default="", help="repro training runs: SEED:CHARACTER,... (ids 1..n)")
    ap.add_argument("--sample", action="store_true", help="live runs sample the policy (repro training)")
    ap.add_argument("--loop", default="1", help="core passes the live and rollout policies play with (a model trained "
                                                "with --loop-policy N)")
    ap.add_argument("--run-toward-greedy", action="store_true",
                    help="run search only moves a pick TO the policy's greedy option (as training); off: overrides")
    ap.add_argument("--run-plants", default="",
                    help="planted-improvement benchmark: ';'-separated plants (sim Spec.Plant, e.g. 'max_hp:3;gold:15;"
                         "upgrade:1;remove_strike:1'); each searched decision plays the greedy option plain and planted")
    ap.add_argument("--run-plant-worlds", type=int, default=0, help="benchmark: worlds per arm (0 = the leaf's own)")
    ap.add_argument("--run-leaf-progress", action="store_true",
                    help="run search leaf = bosses beaten + horizon boss damage share (no model; with --run-acts 3: "
                         "a walk to the end of the run)")
    ap.add_argument("--run-frac", type=float, default=1.0, help="run search: fraction of eligible decisions searched")
    ap.add_argument("--run-value-state", default="",
                    help="run search: load this refit value state (a trainer's OUT.value.pt) into --run-value-model")
    ap.add_argument("--pick", choices=["argmax", "margin", "prior"], default="argmax",
                    help="argmax: highest leaf value; margin: override the policy only by > --margin; "
                         "prior: argmax log pi + q / --tau")
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--w-hp", type=float, default=0.1)
    ap.add_argument("--w-act", type=float, default=1 / 3)
    ap.add_argument("--w-fight", type=float, default=1.0)
    ap.add_argument("--leaf", choices=("head", "projected"), default="head",
                    help="fight search leaf (search.make_search): projected = hp still to lose taken off (aux "
                         "fight_hp_loss, trained on the remaining-hp label)")
    ap.add_argument("--name", default=None, help="per-run file name (default from ckpt + rooms)")
    ap.add_argument("--out", default="/tmp/alphaslayer_search_")
    ap.add_argument("--dump", default=None, help="jsonl: one line per searched decision (diagnostics)")
    a = ap.parse_args()

    if os.path.realpath(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")) == \
            os.path.realpath(os.path.expanduser("~/.local/share")):
        # the private game data dir with Steam Workshop mods disabled (as exp_m4.sh); without it
        # the user's Workshop mods load into the headless games and every fight fails at setup
        os.environ["XDG_DATA_HOME"] = subprocess.run([os.path.join(HERE, "..", "headless_home.sh")],
                                                     capture_output=True, text=True, check=True).stdout.strip()
    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    vocab = FT.Vocab(json.load(open(os.path.join(HERE, "vocab_m1.json"))))
    net = load_net(a.ckpt, dev)
    graphs = None
    if a.graphs:
        from alphaslayer.unified.graphrun import GraphRunner
        graphs = GraphRunner(net, dev, compile_mode=a.graph_compile or None)
    greedy = make_policy(net, vocab, dev, True, a.loop, lambda *x: None, greedy=not a.sample, graphs=graphs)
    picks = collections.Counter()
    dump = open(a.dump, "w") if a.dump else None

    def pick(q, lp, g):
        """The searched choice: q = leaf values (-1e9 = not simulated), lp = policy log-probs,
        g = the greedy choice."""
        q = np.asarray(q, dtype=np.float64)
        if q[g] < -1e8:              # the policy's choice was past the search cap: keep it
            return g
        if a.pick == "argmax":
            return int(np.argmax(q))
        if a.pick == "margin":       # keep the policy's choice unless the search clearly beats it
            best = int(np.argmax(q))
            return best if q[best] - q[g] > a.margin else g
        # "prior": pi'(a) ~ pi(a) exp(q(a) / tau), the KL-regularised improvement of the policy
        sc = lp[:len(q)] + np.where(q > -1e8, q, -np.inf) / a.tau
        return int(np.argmax(sc)) if np.isfinite(sc).any() else g

    def policy(kinds, obs, legal, idxs, qs=None, rolls=None, q_samples=None):
        racts = None
        if rolls:                            # rollout choices in the same network pass
            acts, racts = greedy(kinds, obs, legal, idxs, rolls=rolls)
        else:
            acts = greedy(kinds, obs, legal, idxs)
        if rsr is not None:                  # run search: shop, card reward, route
            for j, q in enumerate(qs or []):
                if q is not None and kinds[j] != "combat":
                    acts[j] = rsr.pick(q, acts[j])
        js = [j for j, q in enumerate(qs or []) if q is not None and kinds[j] == "combat"]
        if js:
            lps = SR.log_prior(net, vocab, dev, [obs[j] for j in js], [legal[j] for j in js])
        for r, j in enumerate(js):
            q, lg, g = qs[j], legal[j], acts[j]
            lp = lps[r][:len(lg)]
            best = pick(q, lp, g)
            picks["searched"] += 1
            picks["changed"] += int(best != g)
            if dump:
                dump.write(json.dumps({"n": len(lg), "greedy": g, "best": best,
                                       "gk": lg[g].get("kind"), "bk": lg[best].get("kind"),
                                       "q": [round(x, 6) if x > -1e8 else None for x in q],
                                       "qs": q_samples[j] if q_samples is not None else None,
                                       "act": obs[j].get("act"), "room": obs[j].get("room_type"),
                                       "turn": obs[j].get("turn"),
                                       "p": [round(float(np.exp(x)), 4) for x in lp],
                                       "kinds": [x.get("kind") for x in lg]}) + "\n")
                dump.flush()
            acts[j] = best
        return (acts, racts) if rolls else acts
    policy.takes_q = True
    policy.takes_q_samples = bool(a.dump)
    policy.takes_rolls = greedy.takes_rolls

    # answers the probe's search requests with the same network; rollouts play the greedy policy
    search = SR.make_search(net, vocab, dev,
                            lambda obs, legal: greedy(["combat"] * len(obs), obs, legal, [0] * len(obs)),
                            w_hp=a.w_hp, w_act=a.w_act, w_fight=a.w_fight, leaf=a.leaf,
                            graphs=None if graphs is None else GraphRunner(net, dev, compile_mode=a.graph_compile or None))

    if a.no_fuse:
        policy.takes_rolls = False
        del search.eval_prior
    extra = SR.probe_args(a.rooms, a.mode, a.k, a.mass, a.samples, a.cands, a.search_yield_every,
                          frame_suspend=not a.timer_suspend)
    extra += a.probe_arg
    if a.engine == "sim":
        # the game's flags for what the sim always does (all unlocks; block-wait is a game timing fix), as crn_eval
        extra = [x for x in extra if x not in ("--probe-unlocks=all", "--probe-block-wait")]
    rsr = None
    critic = None
    if a.run_critic:
        critic = RunCritic()
        critic.__dict__.update(torch.load(a.run_critic, weights_only=False))
    if a.run_search:
        # rollouts may play a small distilled net (distill_rollout.py); live play keeps net
        rnet = load_net(a.rollout_ckpt, dev) if a.rollout_ckpt else net
        rgraphs = graphs
        if a.rollout_ckpt and a.graphs:
            from alphaslayer.unified.graphrun import GraphRunner
            rgraphs = GraphRunner(rnet, dev, compile_mode=a.graph_compile or None)
        rsr = RunSearcher(net, vocab, dev,
                          make_greedy_actions(rnet, vocab, dev, True, a.loop if not a.rollout_ckpt else "1", rgraphs),
                          kinds=a.run_search.split(","), k=a.run_k, worlds=a.worlds,
                          boss_plays=a.boss_plays, deck_plays=a.deck_plays, max_live=a.max_live, w_hp=a.w_hp, w_act=a.w_act,
                          w_dmg=a.w_dmg, z=a.z, verify=a.verify, dump=a.run_dump, drop_last=a.verify_drop_last,
                          acts=[int(x) for x in a.run_acts.split(',')], compare_acts=a.run_compare_acts or None, rounds=a.run_rounds,
                          deck_worlds=a.run_deck_worlds, min_units=a.run_min_units, futility=a.run_futility, death_leaf=a.run_death_leaf, final_margin=a.run_final_margin,
                          final_plays=a.run_final_plays or None, min_act=a.run_min_act, kind_acts=parse_kind_acts(a.run_kind_acts),
                          alt_leaf=json.loads(a.run_alt_leaf) if a.run_alt_leaf else None,
                          walk_deck=not a.run_teleport_deck, reseed=a.run_reseed, compare_reseed=a.run_compare_reseed, path_out=a.run_path_out or None,
                          value_net=load_net(a.run_value_model, dev) if a.run_value_model else None,
                          floors=a.run_floors, compare_floors=a.run_compare_floors, compare_walk=a.run_compare_walk, critic=critic,
                          toward_greedy=a.run_toward_greedy, frac=a.run_frac,
                          plants=[x for x in a.run_plants.split(";") if x], plant_worlds=a.run_plant_worlds,
                          leaf_progress=a.run_leaf_progress)
        if a.run_value_state:
            rsr.value_net.load_state_dict(torch.load(a.run_value_state, map_location=dev, weights_only=False)["model"])
            rsr.value_net.eval()
        if a.rs_threads > 0:
            # rollout decisions answered on worker threads, each with its own graphs and stream
            from alphaslayer.unified.graphrun import GraphRunner
            # the interpreter lock passes between the server loop and the rollout threads at most
            # every switch interval (default 5 ms, a rollout pass is ~2 ms): shorten it
            sys.setswitchinterval(float(os.environ.get("ALPHASLAYER_SWITCH_INTERVAL", sys.getswitchinterval())))
            rsr.policy_workers = [make_greedy_actions(rnet, vocab, dev, True, a.loop if not a.rollout_ckpt else "1",
                                                      GraphRunner(rnet, dev, compile_mode=a.graph_compile or None)
                                                      if a.graphs else None)
                                  for _ in range(a.rs_threads)]
            if a.compare_rollout_ckpt:
                # rollout-policy test: arm 1 plays the same options/worlds with this net
                cnet = load_net(a.compare_rollout_ckpt, dev)
                rsr.compare_policy = True
                rsr.policy_workers = [[f, make_greedy_actions(cnet, vocab, dev, True, "1",
                                                              GraphRunner(cnet, dev, compile_mode=a.graph_compile or None)
                                                              if a.graphs else None)]
                                      for f in rsr.policy_workers]
        extra += [x for x in rsr.probe_args() if x not in extra]
    for d in glob.glob(a.out + "*"):
        if os.path.isdir(d):
            for f in glob.glob(os.path.join(d, "search_*.json")):
                os.remove(f)
    per_run, res_all = [], []
    t0 = time.time()
    game_cpus = None
    if a.trainer_cpus:                 # as train_unified: the server on its own cores, games elsewhere
        mine = {int(c) for c in a.trainer_cpus.split(",")}
        os.sched_setaffinity(0, mine)
        game_cpus = sorted(set(range(os.cpu_count())) - mine)
    if a.engine == "sim" and a.rooms and a.mode != "turn":
        raise SystemExit("--engine=sim searches fights in turn mode only (--mode turn)")
    with RunPool(engine=a.engine, n_envs=a.slots, game_dir=os.path.abspath(a.game), out_dir=a.out, act_cap=3, cpus=game_cpus,
                 extra_args=extra, recycle_runs=25, batch_timeout=a.batch_timeout, quiet=not a.loud) as pool:
        for e in range(1, a.eval_iters + 1):
            jobs = [{"run": e * 100000 + r * 1000 + i, "seed": f"{a.seed_prefix}_{e}_{i}{e * 1000 + r}",
                     "character": CHARS[i % len(CHARS)]}
                    for r in range(a.runs_per_env) for i in range(a.envs)]
            if a.job:
                jobs = [{"run": e * 100000 + n + 1, "seed": j.rsplit(":", 1)[0], "character": j.rsplit(":", 1)[1]}
                        for n, j in enumerate(a.job.split(","))]
            if a.only_runs:
                jobs = [j for j in jobs if str(j["run"]) in a.only_runs.split(",")]
                if not jobs:
                    continue
            by_run = {j["run"]: j for j in jobs}
            pool.run(jobs, policy, deadline_s=a.deadline, search=search, run_search=rsr,
                     on_restart=lambda i: None)
            rr = list(pool.results)
            res_all += rr
            per_run += [{"seed": by_run[r.run]["seed"], "character": by_run[r.run]["character"],
                         "won": bool(r.won), "act": int(r.act), "floors": int(r.floors)}
                        for r in rr if r.run in by_run]
            n = max(1, len(res_all))
            rs_line = ""
            if rsr is not None:
                st = pool.rs_stats
                rs_line = (f" | run search: {st['searched']} decisions, {st['rollouts']} rollouts "
                           f"({st['rollouts_failed']} failed), {st['search_s'] / max(1, st['searched']):.0f}s "
                           f"each, changed {rsr.picks['changed']}/{rsr.picks['searched']}, rollout decisions "
                           f"{st['rollout_decisions']}, extra rounds {st['extra_rounds']}; rollout policy "
                           f"{st['rollout_policy_s']:.0f}s in {st['rollout_policy_calls']} calls "
                           f"({1000 * st['rollout_policy_s'] / max(1, st['rollout_policy_calls']):.1f} ms, "
                           f"{(st['rollout_decisions'] - pool.prof['fused_roll_n']) / max(1, st['rollout_policy_calls']):.1f} decisions each)"
                           + (f", verify {rsr.verified}" if a.verify else "")
                           + (f"; leaf {dict(rsr.leaf_stats)}" if rsr.leaf_stats else ""))
                ap = collections.Counter()
                for f in [rsr.policy] + list(getattr(rsr, "policy_workers", None) or []):
                    for g in (f if isinstance(f, list) else [f]):
                        ap.update(g.prof)
                if ap["calls"]:
                    rs_line += (f"; rollout act: encode {1000 * ap['encode_s'] / ap['calls']:.2f} ms, "
                                f"net {1000 * ap['net_s'] / ap['calls']:.2f} ms per call (thread cpu "
                                f"{1000 * ap['cpu_s'] / ap['calls']:.2f} ms, gpu {1000 * ap['gpu_s'] / ap['calls']:.2f} ms)"
                                + (f", graphs {graphs.stats}" if graphs is not None else ""))
            print(f"batch {e}: {len(rr)} runs, lost {len(pool.lost)}, leaf evals {pool.leaf_evals}; "
                  f"cumulative win {sum(r.won for r in res_all) / n:.3f} "
                  f"a1 {sum(r.act >= 1 or r.won for r in res_all) / n:.3f} "
                  f"a2 {sum(r.act >= 2 or r.won for r in res_all) / n:.3f} | {time.time() - t0:.0f}s"
                  + rs_line, flush=True)
            for lab, tms in (("game timing", pool.timings), ("rollout game timing", pool.roll_timings)):
                if not tms:
                    continue
                tm = {k: sum(t[k] for t in tms) for k in ("wall_s", "wait_s", "cpu_s", "decisions", "frames")}
                print(f"  {lab} ({len(tms)} runs): wall {tm['wall_s']:.0f}s, waiting on the server "
                      f"{tm['wait_s']:.0f}s ({100 * tm['wait_s'] / max(1e-9, tm['wall_s']):.0f}%), process cpu {tm['cpu_s']:.0f}s, "
                      f"{tm['decisions']} decisions ({1000 * tm['wait_s'] / max(1, tm['decisions']):.1f} ms wait, "
                      f"{1000 * (tm['wall_s'] - tm['wait_s']) / max(1, tm['decisions']):.1f} ms other per decision), "
                      f"{tm['frames'] / max(1, tm['decisions']):.1f} frames/decision, "
                      f"{tm['frames'] / max(1e-9, tm['wall_s'] - tm['wait_s']):.0f} frames/s outside waits", flush=True)
                mem = [t for t in tms[-200:] if "rss_mb" in t]
                if mem:
                    print(f"  {lab} memory (last {len(mem)} runs): rss {np.mean([t['rss_mb'] for t in mem]):.0f} MB "
                          f"(max {max(t['rss_mb'] for t in mem)}), gc heap {np.mean([t['gc_heap_mb'] for t in mem]):.0f} MB, "
                          f"gc committed {np.mean([t['gc_committed_mb'] for t in mem]):.0f} MB", flush=True)
            pf = pool.prof
            print("  server loop: " + ", ".join(f"{k} {pf[k + '_s']:.0f}s ({pf[k + '_batches'] or pf['batches']} passes)"
                                                for k in ("select", "read", "eval_prior", "roll", "live"))
                  + f" | msgs: rolls {pf['roll_n']} ({pf['fused_roll_n']} in the live pass), priors {pf['prior_n']}, "
                    f"leaves {pf['eval_n']}, live {pf['live_n']}; {pf['batches']} server steps"
                  + (f"; graphs {graphs.stats}" if graphs is not None else ""), flush=True)
    from alphaslayer.unified import features as FT_
    if FT_.VERIFY_ENC:
        vs = FT_.VERIFY_STATS
        print(f"probe encoding check: {vs['checked']} decisions, {vs['mismatched']} differ from encode_one", flush=True)
        for ex in vs["examples"][:5]:
            print("  ", json.dumps(ex)[:1500], flush=True)
    if rsr is not None and rsr.mismatches:
        print("verify mismatches (first 3):", json.dumps(rsr.mismatches[:3])[:3000], flush=True)
    stats = collections.Counter()
    for f in glob.glob(a.out + "*/search_*.json"):
        for k, v in json.load(open(f)).items():
            stats[k] += v
    n = max(1, len(res_all))
    print(f"{a.ckpt} rooms={a.rooms or 'none'} run_search={a.run_search or 'none'}: runs={n} "
          f"win={sum(r.won for r in res_all) / n:.3f} "
          f"a1={sum(r.act >= 1 or r.won for r in res_all) / n:.3f} "
          f"a2={sum(r.act >= 2 or r.won for r in res_all) / n:.3f} | searched decisions "
          f"{picks['searched']} (changed the greedy choice {picks['changed']}) | probe {dict(stats)} | "
          f"{time.time() - t0:.0f}s", flush=True)
    name = a.name or (f"search_{os.path.basename(a.ckpt).split('.')[0]}_{(a.rooms or 'none').replace(',', '-')}"
                       + (f"_turn_k{a.k}s{a.samples}" if a.mode == "turn" else "")
                       + f"_{a.pick}" + {"argmax": "", "margin": f"{a.margin:g}", "prior": f"{a.tau:g}"}[a.pick]
                       + (f"_run-{a.run_search.replace(',', '-')}" if a.run_search else ""))
    os.makedirs(os.path.join(HERE, "..", "logs", "eval_runs"), exist_ok=True)
    with open(os.path.join(HERE, "..", "logs", "eval_runs", f"{name}_g.json"), "w") as fh:
        json.dump(per_run, fh)


if __name__ == "__main__":
    main()
