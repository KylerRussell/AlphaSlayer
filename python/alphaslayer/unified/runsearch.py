"""Run-level search (probe RunSearch): shop purchases, card rewards and route choices, valued
by playing each option out to the next act boss and playing that boss several times.

RunPool.run(run_search=RunSearcher(...)) parks a live decision that carries the probe's
"ctx", queues rollouts (option x world) on other game slots, and hands the decision back with
``q`` = each option's mean leaf value once they report. A rollout's leaf, from its terminal
"rollout" report:

    v = mean over boss playouts b of [won_b] * (w_act * (act + 1) + w_hp * hp_b / max_hp)

(the training potential after beating that act's boss; a death on the way, or a lost boss, is
0). Every option sees the SAME sampled worlds and boss seeds, so options compare paired.

``pick`` keeps the policy's choice unless another option beats it by ``z`` paired standard
errors: with ~8-16 boss playouts per option the estimates are noisy, and the first fight
search showed what an argmax over noise does.
"""
from __future__ import annotations

import collections
import json
import os
import time

import numpy as np
import torch

from alphaslayer.unified import features as FT
from alphaslayer.unified import ppo as P
from alphaslayer.unified import search as SR
from alphaslayer.unified.net import to_torch
from alphaslayer.unified.features import encode_one
from alphaslayer.unified.ppo import act_of, floor_of



def parse_kind_acts(spec: str) -> dict:
    """"event:0/1/2,rest:1/2" -> {"event": {0, 1, 2}, "rest": {1, 2}}."""
    out = {}
    for x in (spec or "").split(","):
        if x:
            k, acts = x.split(":")
            out[k] = {int(v) for v in acts.split("/") if v != ""}
    return out

class RunSearcher:
    def __init__(self, net, vocab, dev, policy, kinds=("card_reward", "shop", "travel", "event"), k=3,
                 worlds=4, boss_plays=2, deck_plays=8, max_live=6, w_hp=0.1, w_act=1 / 3, w_dmg=0.5, z=1.0,
                 verify=False, dump=None, drop_last=False, frac=1.0, acts=1, compare_acts=None,
                 rounds=1, deck_worlds=4, critic=None, compare_policy=False, min_units=0, futility=1.0, toward_greedy=False,
                 death_leaf=False, final_margin=0.0, final_plays=None, min_act=0, max_act=None, kind_acts=None, alt_leaf=None,
                 walk_deck=True, compare_walk=False, reseed=False, compare_reseed=False, path_out=None,
                 value_net=None, floors=0, compare_floors=False, v_dmg=0.0, v_future=0.0,
                 cands="topk", poor_prior=0.1, explore_eps=0.1, explore_eps0=None, cand_seed=0,
                 plants=None, plant_worlds=0, leaf_progress=False,
                 leaf_mode="default", return_mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=None,
                 target_mode="gated", vine_tau=0.02, vine_clip=0.15, vine_act_frac=0.0,
                 vine_prior_w=1.0, vine_min_spread=0.0, vine_prior_floor=0.0,
                 act_frac=None, act_walk_kinds=None, kind_floors=None):
        self.net, self.vocab, self.dev = net, vocab, dev
        self.policy = policy                   # (kinds, obs, legal) -> actions, for rollouts
        self.kinds = tuple(kinds)
        self.k, self.worlds, self.boss_plays, self.max_live = k, worlds, boss_plays, max_live
        self.deck_plays = deck_plays
        self.w_hp, self.w_act, self.z = w_hp, w_act, z
        # a lost boss playout is worth w_dmg x a win, scaled by the fraction of the boss's hp
        # it removed: early in an act EVERY option loses to the boss (a floor-2 deck died in
        # 64/64 playouts), and "how close" is what still tells options apart
        self.w_dmg = w_dmg
        self.verify = verify
        self.drop_last = drop_last           # negative control for verify: replay one answer short
        self.dump = open(dump, "a") if dump else None   # append: a resume must not wipe the run so far
        self.verified = {"match": 0, "mismatch": 0}
        self.mismatches: list = []
        self.picks = {"searched": 0, "changed": 0}
        # the fraction of eligible live decisions searched (the rest are played unsearched):
        # a full search is ~95 min per 96 runs, too slow for every training iteration
        self.frac = frac
        self.act_frac = tuple(float(x) for x in act_frac) if act_frac is not None else None
        self.act_walk_kinds = set(act_walk_kinds or ())
        self.kind_floors = {str(k): int(v) for k, v in (kind_floors or {}).items()}
        # the horizon in act bosses (RunSearch.Spec.Acts): 1 = the next act boss. A list is per
        # act of the decision (the last entry covers later acts): the horizon test found act-2
        # options rank differently at the act-3 boss than at the act-2 boss, act-1 ones do not
        self.acts = list(acts) if isinstance(acts, (list, tuple)) else [acts]
        # horizon test: also value every option at this horizon (dumped, never acted on)
        self.compare_acts = compare_acts
        # rollout-policy test: also play the acted-on arm's options in the same worlds with
        # rollout policy 1 (RunPool RollWorkers; dumped, never acted on)
        self.compare_policy = compare_policy
        # sequential playouts: up to ``rounds`` rounds of the same size, stopping once the
        # leading option beats every other by z paired SEs, or cannot at the full budget (its
        # t scaled by sqrt(rounds / rounds so far) stays under z)
        self.rounds = rounds
        # value-uncertainty allocation (small rounds): no option is declared better on fewer
        # than ``min_units`` paired units (a t of 3 on 2 worlds is chance ~10% of the time), and
        # until then a decision stops only when even the lenient projection
        # t * sqrt(budget / used) < z * futility says it cannot resolve (its first worlds show
        # every option equal, say). On the M11 dump, 2-world rounds with min_units 4 and
        # futility 0.7 cost 0.74 of M11's rollouts and kept all 33 of its resolutions.
        self.min_units = min_units
        self.futility = futility
        # toward_greedy: the search only moves a sampled option TO the policy's greedy one, never
        # away from it. The verdict test (2026-10-22, logs/verdict_test.sh, 1,360 searches, every
        # option walked to the end of the run): where the leaf says an option is worse than the
        # greedy pick (t < -3) the walk agrees (-0.13 acts, SE 0.02); where it says one is better
        # (t > 3) the walk finds no gain (+0.01, SE 0.03; 124 overrides +0.003, SE 0.03)
        self.toward_greedy = toward_greedy
        # a death before the horizon is worth w_dmg x the share of the fatal fight's enemy hp
        # removed x P(win) on entering it (critic), as a lost boss playout is, instead of 0: in
        # the M11 dump 347/1430 searched decisions had EVERY rollout die before the horizon, so
        # every option scored 0 and the search could not tell them apart
        self.death_leaf = death_leaf
        # final-act deck decisions: a deck that beats the final boss in every playout scored
        # 1.0 everywhere (no information); a win is worth 1 - final_margin + final_margin x
        # the hp fraction left, so a deck winning with room to spare outranks a narrow one
        self.final_margin = final_margin
        # ... and they get final_plays boss playouts per round (cheap: boss fights only)
        self.final_plays = final_plays
        # decisions before this act are not searched (a focused test of the late acts)
        self.min_act = min_act
        # kind -> last act index searched (M13 dump, split-half reliability: act-2/3 card_reward
        # -0.05/-0.33 and card_select +0.04/-0.48 are noise that still resolved ~30% of the time,
        # ~22% of all rollouts)
        self.max_act = dict(max_act or {})
        # kind -> the act indices searched for that kind (overrides min_act/max_act for it): the
        # M14 search-all test picks kind x act cells by split-half reliability
        self.kind_acts = {k: set(v) for k, v in (kind_acts or {}).items()}
        # dump: the same rollouts also valued with these leaf settings (a paired comparison)
        self.alt_leaf = alt_leaf
        # deck changes valued by WALKING to the act boss (the policy plays every floor between:
        # hallway fights, shops, the picks that combine with this one), the default: teleporting
        # the deck as it stands straight to the boss (walk_deck=False) values one boss fight
        # only, which is consistent but measures the wrong thing (most picks pay off through
        # how they add up over the floors, and an event's gold only through the shops after)
        self.walk_deck = walk_deck
        # paired test: also value every deck decision the other way (dumped, never acted on)
        self.compare_walk = compare_walk
        # walked rollouts re-roll their randomness from (world, floor) at every room (probe
        # Spec.Reseed): the options of a decision meet the same fights, draws, rewards and stock
        # floor by floor even after their runs diverge (a world seed alone pairs them only at
        # the start; walked values were ~noise: card rewards reliability +0.16 vs teleport +0.88)
        self.reseed = reseed
        # paired test: also play every walked arm with reseeding flipped (dumped, never acted on)
        self.compare_reseed = compare_reseed
        # walked rollouts report the run state at every map step (probe Spec.RecordPath); one
        # row per state with how that rollout ended: training data for a learned value of a run
        # state (the deck, relics, hp, gold and map ahead), the accumulation a single walk is
        # too noisy to show (train_value.py)
        self.path_out = open(path_out, "a", buffering=1) if path_out else None
        # learned leaf (train_value.py): walked rollouts stop after ``floors`` map steps and the
        # state they stop in is valued by value_net (its search-value head); a death before
        # that is 0 and a boss reached before it is valued as usual (same units)
        self.value_net = value_net
        self.value_graphs = None        # graphrun.GraphRunner over value_net (set by the trainer)
        self.vfit = None                # valuefit.ValueRefit: refits value_net on these rollouts
        # whole-run leaf (valuefit heads=True): U = A + v_dmg (1 - A) D + v_future (T1 + T2), with
        # A = P(beat this act's boss), D = share of its hp removed (partial credit when the boss is
        # rarely beaten: Queen 2%), T1/T2 = P(clear the next act / the one after: only acts that
        # exist), so a choice that builds for later acts is credited. Off until v_heads_on (the
        # heads must be refit first: value_ft.pt trained other things on them), and each head
        # only while its gate is open (v_gate: valuefit.ValueRefit.gates, held-out R2 > 0.02)
        self.v_dmg, self.v_future = v_dmg, v_future
        self.v_heads_on = False
        self.v_gate = {"D": True, "T1": True, "T2": True}
        self.floors = floors
        # paired test: also play every floor-horizon arm as a full walk (dumped, never acted on)
        self.compare_floors = compare_floors
        # deck changes valued past the first boss: worlds per round (each its own path)
        self.deck_worlds = deck_worlds
        # value at the leaf: a won horizon boss is worth the run critic's P(win) on the state
        # right after it (1 after the final boss), a lost one 0. None: the hand potential.
        self.critic = critic
        self.leaf_stats = collections.Counter()
        # which options a search plays out (MCTS-style selection: few branches, each still walked
        # the full horizon). "topk": the policy's top k. "explore": the top option and the others
        # the policy gives at least poor_prior, at most k in all; an option under poor_prior joins
        # (one, drawn by prior) on explore_eps of the searches. A decision left with one option
        # is not searched (RunPool plays it as an ordinary decision). explore_eps0: explore_eps
        # at a 0% win rate, falling linearly to explore_eps at 100% (win_rate: the trainer sets
        # it from the last iteration's fresh runs), so the search tries the policy's poor options
        # most while it is losing and mostly checks its own picks once it wins
        self.cands_mode, self.poor_prior, self.explore_eps = cands, poor_prior, explore_eps
        self.explore_eps0, self.win_rate = explore_eps0, 0.0
        self.cand_rng = np.random.default_rng(cand_seed)
        self.cand_stats = collections.Counter()
        # planted-improvement benchmark (12-02): instead of the options, a searched decision plays the policy's
        # greedy option as is (arm 0, acted on: the live run stays the raw network's) and once per plant with a
        # small change of KNOWN sign applied at that moment (sim RunSearch.Spec.Plant: "max_hp:3", "gold:15",
        # "upgrade:1", "remove_strike:1", ...), every arm in the same worlds. The dump's per-arm by_world values
        # give, per leaf setting, how often and how clearly it sees a small real improvement (logs/tgt/plant_an.py).
        # plant_worlds: worlds per arm (one round: single-option arms never take another)
        self.plants = list(plants or [])
        self.plant_worlds = plant_worlds
        # leaf = progress(rep) (bosses beaten + the horizon boss's damage share; no model): with acts=3 and no
        # floors, a walk to the end of the run, the benchmark's ground-truth-like arm
        self.leaf_progress = leaf_progress
        # Stage B VinePPO: self-value progress leaf (live 64-bin V(s) in [0,1] progress units) and
        # ungated all-action mirror-descent target pi'(a) ~ pi(a) exp(clip(Q(a)-V_mix)/tau).
        if leaf_mode not in ("default", "progress_value"):
            raise ValueError(f"leaf_mode {leaf_mode!r}")
        if target_mode not in ("gated", "vine"):
            raise ValueError(f"target_mode {target_mode!r}")
        self.leaf_mode = leaf_mode
        self.return_mode = return_mode
        self.win_bonus = float(win_bonus)
        self.floor_w = float(floor_w)
        self.act_weights = tuple(float(x) for x in act_weights) if act_weights is not None else None
        self.target_mode = target_mode
        self.vine_tau = max(1e-4, float(vine_tau))
        self.vine_clip = max(1e-4, float(vine_clip))
        self.vine_act_frac = float(vine_act_frac)
        self.vine_prior_w = max(0.0, float(vine_prior_w))
        self.vine_min_spread = max(0.0, float(vine_min_spread))
        self.vine_prior_floor = max(0.0, float(vine_prior_floor))

    def frac_for(self, m: dict) -> float:
        """Per-act macro search sampling fraction (Stage D: focus VinePPO on Act 2/3 deckbuilding)."""
        if not self.act_frac:
            return float(self.frac)
        a = act_of(m["kind"], m["obs"])
        return float(self.act_frac[min(len(self.act_frac) - 1, max(0, a))])

    def probe_args(self) -> list[str]:
        return ["--probe-fight-restore", f"--probe-run-search={','.join(self.kinds)}"]

    # ---- options -------------------------------------------------------------------------------

    def plan(self, m: dict) -> dict:
        """The arms to play out: the acted-on one first, then (compare_acts) the horizon test's."""
        # the policy's prior over every option (dumped: how sure the policy was vs whether the
        # search overturned it, the calibration of an uncertainty gate); a copy of obs, since
        # encoding consumes a probe encoding riding on it
        lp = SR.log_prior(self.net, self.vocab, self.dev, [dict(m["obs"])], [m["legal"]], kinds=[m["kind"]])[0]
        act = act_of(m["kind"], m["obs"])
        if self.plants:
            g = int(np.argmax(np.asarray(lp[:len(m["legal"])])))
            base = self._arm(m, [g], self.acts[min(max(act, 0), len(self.acts) - 1)])
            if self.plant_worlds:
                base["worlds"] = self.plant_worlds
            arms = [base] + [dict(base, plant=p) for p in self.plants]
            for a in arms:
                if a["unit"] == "world":
                    a["reseed"] = self.reseed
                    if self.floors and self.value_net is not None:
                        a["floors"] = self.floors
            return {"arms": arms, "prior": [float(x) for x in np.exp(lp)]}
        cands = self.candidates(m, lp)
        arms = [self._arm(m, cands, self.acts[min(max(act, 0), len(self.acts) - 1)])]
        if self.final_plays and act >= 2 and arms[0]["unit"] == "play":
            arms[0]["boss_plays"] = self.final_plays
        if self.compare_acts:
            arms.append(self._arm(m, cands, self.compare_acts))
        if self.compare_policy:
            arms.append(dict(arms[0], policy=1))
        for a in arms:
            if a["unit"] == "world":
                a["reseed"] = self.reseed
                a["record_path"] = self.path_out is not None
                fl_k = self.kind_floors.get(m.get("kind"), self.floors)
                if fl_k and self.value_net is not None and m.get("kind") not in self.act_walk_kinds:
                    a["floors"] = fl_k
        if self.compare_floors and arms[0].get("floors"):
            # the ground truth the floor-horizon leaf stands in for: a walk to the END of the run
            # (the final boss: acts past the last are capped by the probe), re-rolled from (world,
            # floor) so the options meet the same fights and rewards (the M14 late-pickup test)
            arms.append(dict(arms[0], floors=0, acts=3, reseed=True))
        if self.compare_reseed and arms[0]["unit"] == "world":
            arms.append(dict(arms[0], reseed=not arms[0]["reseed"]))
        if self.compare_walk and m["kind"] != "travel":
            arms.append(self._arm(m, cands, arms[0]["acts"], walk=bool(arms[0]["teleport"])))
        return {"arms": arms, "prior": [float(x) for x in np.exp(lp)]}

    def _arm(self, m: dict, cands: list, acts: int, walk: bool | None = None) -> dict:
        """How a decision is played out.

        Deck changes (card reward, shop): the option's room is finished, then the run goes
        STRAIGHT to the act boss with the deck, relics and hp as they are, and plays it
        ``deck_plays`` times in one world: "does this deck beat this boss", paired playout by
        playout across options (same boss seeds), without the path's noise.
        Routes: the path IS the decision, so each option is played along the map to the boss
        in ``worlds`` sampled worlds, ``boss_plays`` boss playouts each, paired by world.
        """
        if m["kind"] == "travel":
            return {"cands": cands, "worlds": self.worlds, "boss_plays": self.boss_plays,
                    "teleport": False, "acts": acts, "unit": "world"}
        if walk is None:
            walk = self.walk_deck
        if acts > 1 or walk:     # played like a real run (the deck keeps changing on the way, so no
            # teleport: an early deck sent straight to the act boss nearly always dies there);
            # the path is part of the outcome, so worlds are the units
            return {"cands": cands, "worlds": self.deck_worlds, "boss_plays": self.boss_plays,
                    "teleport": False, "acts": acts, "unit": "world"}
        return {"cands": cands, "worlds": 1, "boss_plays": self.deck_plays, "teleport": True,
                "acts": acts, "unit": "play"}

    def candidates(self, m: dict, lp=None) -> list[int]:
        """topk: every option if there are at most k, else the policy's top k. explore: see
        __init__ (cands)."""
        n = len(m["legal"])
        if self.cands_mode in ("topk", "diverse") and n <= self.k:
            return list(range(n))
        if lp is None:
            lp = SR.log_prior(self.net, self.vocab, self.dev, [dict(m["obs"])], [m["legal"]], kinds=[m["kind"]])[0]
        order = [int(i) for i in np.argsort(-np.asarray(lp[:n]), kind="stable")]
        if self.cands_mode == "topk":
            return order[:self.k]
        if self.cands_mode == "diverse":
            # Stage J/N: top-(k-1) by prior + 1 tail option. In shops, prioritize remove_card (50% when in
            # tail) so VinePPO evaluates card removal ~4x more often while still exploring relics/potions/cards.
            k_top = max(1, self.k - 1)
            good = list(order[:k_top])
            rest = order[k_top:]
            if rest:
                picked = None
                if m.get("kind") == "shop":
                    rem = [i for i in rest if m["legal"][i].get("kind") == "remove_card"]
                    if rem and self.cand_rng.random() < 0.5:
                        picked = int(rem[0])
                        self.cand_stats["diverse_remove"] += 1
                if picked is None:
                    picked = int(self.cand_rng.choice(rest))
                good.append(picked)
                self.cand_stats["diverse_explored"] += 1
            self.cand_stats["searches"] += 1
            return good
        p = np.exp(np.asarray(lp[:n], np.float64))
        good = [order[0]] + [i for i in order[1:] if p[i] >= self.poor_prior][:max(self.k - 1, 0)]
        poor = [i for i in order if i not in good]
        self.cand_stats["searches"] += 1
        self.cand_stats["good"] += len(good)
        if poor and self.cand_rng.random() < self.eps():
            w = p[poor] / p[poor].sum() if p[poor].sum() > 0 else None
            good.append(int(self.cand_rng.choice(poor, p=w)))
            self.cand_stats["explored"] += 1
        if len(good) < 2:
            self.cand_stats["single"] += 1
        return good

    def eps(self) -> float:
        """How often a search adds one of the policy's poor options (see __init__)."""
        if self.explore_eps0 is None:
            return self.explore_eps
        w = min(max(float(self.win_rate), 0.0), 1.0)
        return self.explore_eps0 + (self.explore_eps - self.explore_eps0) * w

    def leaf_values(self, rep: dict, death_leaf: bool | None = None, final_margin: float | None = None) -> list[float]:
        """One value per boss playout (all 0: died before the boss)."""
        if self.leaf_mode == "progress_value":
            return self._progress_value_leaf(rep)
        if self.value_net is not None and self.floors and (self.v_dmg or self.v_future) and rep.get("path") \
                and (rep.get("floors_done") or rep.get("reached_boss")):
            # every head on the state the walk stopped in (or the last map state before the boss),
            # kept on the report for the refit's TD targets
            h = self._value_heads([rep["path"][-1]["enc"]])
            h = {k: float(v[0]) for k, v in h.items()}
            rep["_heads_end"] = h
            if self.v_heads_on:
                act = int(rep["path"][-1].get("act", 0))
                g = {k: float(self.v_gate.get(k, False)) for k in ("D", "T1", "T2")}
                fut = g["T1"] * h["T1"] * (act <= 1) + g["T2"] * h["T2"] * (act == 0)
                if rep.get("floors_done"):
                    u = h["A"] + self.v_dmg * g["D"] * (1 - h["A"]) * h["D"] + self.v_future * fut
                    self.leaf_stats["model_valued"] += 1
                    self.leaf_stats["model_v_sum"] += u
                    return [u]          # ONE reading: copies would count as independent units (_diffs)
                # the boss reached inside the horizon: a win is worth 1 + the future given a win
                # (T / A, the heads' conditional), a loss the share of the boss's hp it removed
                fut_won = (g["T1"] * min(1.0, h["T1"] / max(h["A"], 0.05)) * (act <= 1)
                           + g["T2"] * min(1.0, h["T2"] / max(h["A"], 0.05)) * (act == 0))
                dmg = rep.get("boss_dmg") or [0.0] * len(rep.get("boss_hp", []))
                # a loss's partial credit: off with D's gate, so both leaf kinds score in A's units
                return [1.0 + self.v_future * fut_won if hp > 0 else self.v_dmg * g["D"] * float(d)
                        for hp, d in zip(rep.get("boss_hp", []), dmg)] or [0.0]
        if rep.get("floors_done") and self.value_net is not None and rep.get("path"):
            v = float(self._value_v([rep["path"][-1]["enc"]])[0])
            self.leaf_stats["model_valued"] += 1
            self.leaf_stats["model_v_sum"] += v
            return [v]
        if self.value_net is not None and self.floors and rep.get("reached_boss"):
            # a boss reached (within the floor horizon, or by a full-walk comparison arm): its
            # playouts in the value model's units (P(beat the act boss): won 1, lost 0)
            return [1.0 if hp > 0 else 0.0 for hp in rep.get("boss_hp", [])] or [0.0]
        if not rep.get("reached_boss"):
            v = 0.0
            if ((self.death_leaf if death_leaf is None else death_leaf) and self.critic is not None and self.critic.ready
                    and rep.get("death_obs") is not None):
                v = self.w_dmg * max(0.0, float(rep.get("death_dmg", 0.0))) * float(self._critic_v([rep["death_obs"]])[0])
                self.leaf_stats["death_valued"] += 1
                self.leaf_stats["death_v_sum"] += v
            return [v]
        if self.critic is not None and self.critic.ready:
            return self.value_leaf(rep, self.final_margin if final_margin is None else final_margin)
        top = self.w_act * (rep["act"] + 1)
        mh = max(1, rep.get("max_hp", 1))
        dmg = rep.get("boss_dmg") or [0.0] * len(rep.get("boss_hp", []))
        return [(top + self.w_hp * hp / mh) if hp > 0 else top * self.w_dmg * d
                for hp, d in zip(rep.get("boss_hp", []), dmg)]

    def value_leaf(self, rep: dict, final_margin: float = 0.0) -> list[float]:
        """Each boss playout in P(win) units, from the run critic: a win is worth P(win) on the
        run state right after it (1 after the final boss); a loss is worth w_dmg x the share of
        the boss's hp it removed x P(win) standing at the boss. Losses keep that partial credit
        because early in an act every option loses to the boss (a floor-2 deck lost 64/64) and
        "how close" is then the only thing that tells options apart."""
        hp = rep.get("boss_hp", [])
        dmg = rep.get("boss_dmg") or [0.0] * len(hp)
        obs = list(rep.get("leaf_obs") or [])
        obs += [None] * (len(hp) - len(obs))
        won = [i for i in range(len(hp)) if hp[i] > 0 and obs[i] is not None]
        if rep.get("final_act"):
            mh = max(1, rep.get("max_hp", 1))
            v_won = {i: 1.0 - final_margin + final_margin * min(1.0, hp[i] / mh) for i in won}
        else:
            v_won = dict(zip(won, self._critic_v([obs[i] for i in won]))) if won else {}
        entry = rep.get("entry_obs")
        v_entry = float(self._critic_v([entry])[0]) if entry is not None else 0.0
        out = [float(v_won[i]) if i in v_won else self.w_dmg * float(dmg[i]) * v_entry
               for i in range(len(hp))]
        self.leaf_stats["valued"] += len(won)
        self.leaf_stats["v_sum"] += float(sum(v_won.values()))
        return out

    @torch.no_grad()
    def _value_out(self, encs: list) -> dict:
        """The value model's forward on probe-encoded run states (bytes read straight into the
        batch), replayed from a CUDA graph when value_graphs is set: uses fp16 + SR.LOOP so
        sibling 3-6 floor leaves never tie under bf16's 7-bit mantissa."""
        b = FT.encode_batch([("travel", {"__enc__": FT.LazyEnc(e)}, []) for e in encs], self.vocab)
        if self.value_net.training:
            self.value_net.eval()
        if self.value_graphs is not None:
            return self.value_graphs.run(b, loop=SR.LOOP, bf16=False, half=True)
        if self.dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                return self.value_net(to_torch(b, self.dev), loop=SR.LOOP)
        return self.value_net(to_torch(b, self.dev), loop=SR.LOOP)

    @torch.no_grad()
    def _value_obs(self, obs_list: list) -> np.ndarray:
        """Evaluate raw PlayerObs dicts (e.g. post-boss leaf_obs) with value_net in fp16."""
        b = FT.encode_batch([("card_reward", o, []) for o in obs_list], self.vocab)
        if self.value_net.training:
            self.value_net.eval()
        if self.value_graphs is not None:
            out = self.value_graphs.run(b, loop=SR.LOOP, bf16=False, half=True)
        elif self.dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                out = self.value_net(to_torch(b, self.dev), loop=SR.LOOP)
        else:
            out = self.value_net(to_torch(b, self.dev), loop=SR.LOOP)
        if "value" in out:
            return out["value"].float().cpu().numpy()
        return torch.sigmoid(out["value_logit"].float()).cpu().numpy()

    def _progress_value_leaf(self, rep: dict) -> list[float]:
        """Progress-scale leaf matching our live 128-bin UnifiedNet V(s) in [0, 1] across all outcomes:
          - floors_done: live V(path[-1]) directly (fp16, SR.LOOP)
          - reached_boss: exact P.run_return(mode='progress'); for won Act 1/2 bosses with leaf_obs,
            values the healed next-act state V(leaf_obs) so permanent upgrades (SMITH) / deck strength
            are credited instead of post-boss HP (which heals to full on act transition anyway).
          - early death: exact P.run_return(mode='progress') at the floor reached (monotone partial credit)
        """
        if rep.get("floors_done") and self.value_net is not None and rep.get("path"):
            v = float(self._value_v([rep["path"][-1]["enc"]])[0])
            self.leaf_stats["model_valued"] += 1
            self.leaf_stats["model_v_sum"] += v
            return [v]
        act = int(rep.get("act", 0))
        if rep.get("reached_boss"):
            hp = rep.get("boss_hp") or []
            dmg = rep.get("boss_dmg") or [0.0] * len(hp)
            leaf_obs = rep.get("leaf_obs") or []
            mh = max(1, int(rep.get("max_hp", 1) or 1))
            final_act = bool(rep.get("final_act") or act >= 2)
            out = []
            for idx, (h, d) in enumerate(zip(hp, dmg)):
                if h > 0:
                    if final_act:
                        out.append(1.0)
                    else:
                        base = P.run_return(False, min(2, act + 1), (act + 1) * 17, 0.0,
                                            mode=self.return_mode, win_bonus=self.win_bonus,
                                            floor_w=self.floor_w, act_weights=self.act_weights)
                        lo = leaf_obs[idx] if idx < len(leaf_obs) else None
                        if isinstance(lo, dict) and self.value_net is not None:
                            nxt = dict(lo)
                            nxt["act"] = min(2, act + 1)
                            nxt["total_floor"] = (act + 1) * 17 + 1
                            nxt["hp"] = int(nxt.get("max_hp", mh) or mh)
                            v_nxt = float(self._value_obs([nxt])[0])
                            self.leaf_stats["boss_v_valued"] += 1
                            out.append(min(1.0, max(base, v_nxt)))
                        else:
                            out.append(min(1.0, base + 0.03 * min(1.0, float(h) / mh)))
                else:
                    out.append(P.run_return(False, act, (act + 1) * 17, float(d),
                                            mode=self.return_mode, win_bonus=self.win_bonus,
                                            floor_w=self.floor_w, act_weights=self.act_weights))
            return out or [0.0]
        path = rep.get("path") or []
        fl = int(path[-1].get("floor", act * 17 + 1)) if path else act * 17 + 1
        return [P.run_return(False, act, fl, 0.0, mode=self.return_mode, win_bonus=self.win_bonus,
                             floor_w=self.floor_w, act_weights=self.act_weights)]

    @torch.no_grad()
    def _value_v(self, encs: list) -> np.ndarray:
        """The value model's scalar value prediction in [0, 1] (works for both 1-bin sigmoid and 64-bin HL-Gauss)."""
        out = self._value_out(encs)
        if "value" in out:
            return out["value"].float().cpu().numpy()
        return torch.sigmoid(out["value_logit"].float()).cpu().numpy()

    @torch.no_grad()
    def _value_heads(self, encs: list) -> dict:
        """All of the value model's heads: A = P(beat this act's boss) (value_logit), D = share of
        its hp removed (aux fight_hp_loss), T1 / T2 = P(clear the next act / the one after) (aux
        act_clear / reach_act3); valuefit.HEADS."""
        out = self._value_out(encs)
        from alphaslayer.unified.valuefit import head_logits
        return {k: torch.sigmoid(v.float()).cpu().numpy() for k, v in head_logits(out).items()}

    def _critic_v(self, states: list) -> np.ndarray:
        trunc = collections.Counter()
        ds = [encode_one("card_reward", o, [], self.vocab, trunc) for o in states]
        ctx_ids = np.array([d.ctx_ids for d in ds], np.int64)
        ctx_f = np.array([d.ctx_f for d in ds], np.float32)
        act = np.array([act_of("card_reward", o) for o in states])
        floor = np.array([floor_of("card_reward", o) for o in states])
        return self.critic.predict(*self.critic.features(ctx_ids, ctx_f, act, floor))

    @staticmethod
    def progress(rep: dict) -> float:
        """How far a rollout got, from the game alone (no model): act bosses beaten on the way,
        plus at the horizon boss the mean over its playouts of 1 (won) or the share of its hp
        removed (lost). A walk to the end of the run scores 0..3 by this; the verdict test's
        ground truth, far less noisy than the win alone (~6%)."""
        hp, dmg = rep.get("boss_hp") or [], rep.get("boss_dmg") or []
        hz = float(np.mean([1.0 if h > 0 else float(d) for h, d in zip(hp, dmg)])) if hp and dmg else 0.0
        return float(rep.get("bosses_passed", 0)) + hz

    def leaf_value(self, rep: dict, death_leaf: bool | None = None, final_margin: float | None = None) -> list[float]:
        """A rollout's per-playout values (RunPool keeps them per option and world)."""
        if self.leaf_progress:
            return [self.progress(rep)]
        return self.leaf_values(rep, death_leaf, final_margin)

    def write_path(self, rep: dict, values: list, seed: str, tid: int, c, world: int):
        """One row per recorded map step: probe encoding, act, floor, map steps left before the
        rollout ended, the rollout's search value (mean over its boss playouts), its boss win
        fraction, whether it reached the boss, and the live run's seed (a group for splits)."""
        path = rep.get("path") or []
        plays = max(1, len(rep.get("boss_hp", [])))
        won = float(rep.get("boss_won", 0)) / plays if rep.get("reached_boss") else 0.0
        v = float(np.mean(values)) if values else 0.0
        rows = [f"{p['enc']}\t{p['act']}\t{p['floor']}\t{len(path) - 1 - i}\t{v:.5f}\t{won:.4f}\t"
                f"{int(bool(rep.get('reached_boss')))}\t{seed}\t{tid}\t{c}\t{world}\n"
                for i, p in enumerate(path) if p.get("enc")]
        self.path_out.writelines(rows)
        self.leaf_stats["path_rows"] += len(rows)

    def wants(self, m: dict) -> bool:
        """Is this live decision searched at all (kind_acts, min_act, max_act)?"""
        if m["kind"] == "potion_gate" and (m.get("obs") or {}).get("room_type") == "Boss":
            # A rollout cannot value it: the probe starts the walk's world at the forced answer,
            # so the boss it is about is played ONCE per world as an ordinary fight (not the
            # horizon's re-rolled boss playouts), and its rare loss is all but unsampled while the
            # value net's credit for the potions kept is the same in every world. M14 learned to
            # deny potions at 39% of act-1 bosses this way (the full walk: allow is better).
            return False
        if m["kind"] in self.kind_acts:
            return act_of(m["kind"], m["obs"]) in self.kind_acts[m["kind"]]
        if not self.min_act and m["kind"] not in self.max_act:
            return True
        act = act_of(m["kind"], m["obs"])
        return act >= self.min_act and act <= self.max_act.get(m["kind"], act)

    def combine(self, vs: list, unit: str = "play") -> "_Q":
        """An option's (world, playouts) results -> its q: the mean, carrying the playouts by
        world so pick() can pair options on the worlds they share."""
        by_world = {w: list(p) for w, p in vs if len(p)}
        return _Q(float(np.mean([np.mean(p) for p in by_world.values()])) if by_world else 0.0, by_world, unit)

    def more(self, vals: dict, arm: dict, rounds_done: int) -> bool:
        """Sequential playouts: another round for this arm? ``vals``: option -> [(world, playouts)]."""
        if rounds_done >= self.rounds:
            return False
        q = {c: self.combine(v, arm["unit"]) for c, v in vals.items() if v}
        if len(q) < 2:
            return False
        lead = max(q, key=lambda c: float(q[c]))
        for c, qc in q.items():
            if c == lead:
                continue
            d = _diffs(q[lead], qc)
            t = _tstat(d)
            early = len(d) < self.min_units
            if t >= self.z and not early:
                continue                                  # resolved
            if t * np.sqrt(self.rounds / rounds_done) < self.z * (self.futility if early else 1.0):
                continue                                  # cannot resolve within the budget
            return True
        return False

    # ---- the decision --------------------------------------------------------------------------

    def record(self, m: dict, task: dict):
        """Called by RunPool when an option set is fully played out (dump only)."""
        if self.dump:
            legal = m["legal"]

            def opts(a, key="vals"):
                return [{"i": c, "kind": legal[c].get("kind"), "id": legal[c].get("id"),
                         "q": float(np.mean([x for _, p in vs for x in p])),
                         "by_world": {str(w): p for w, p in vs},
                         # card_select: the option as shown (upgrade / enchant preview, purpose)
                         **({"opt": legal[c]} if m["kind"] == "card_select" else {})}
                        for (a_, c), vs in task.get(key, {}).items() if a_ == a and vs]
            r0 = dict((task.get("reports") or [None])[0] or {})
            r0.pop("leaf_obs", None)
            self.dump.write(json.dumps({
                "kind": m["kind"], "run": m.get("run"), "step": m.get("step"), "n": len(legal),
                "act": act_of(m["kind"], m["obs"]), "floor": floor_of(m["kind"], m["obs"]),
                "room": (m["obs"] or {}).get("room_type"),
                "ends": task.get("ends", []), "prior": task.get("prior"),
                "opts": opts(0), "unit": task["arms"][0]["unit"], "rounds": task["rounds"],
                "arms": [{"acts": arm["acts"], "unit": arm["unit"], "policy": arm.get("policy", 0),
                          "plant": arm.get("plant"), "floors": arm.get("floors", 0),
                          "teleport": arm.get("teleport"), "reseed": arm.get("reseed", False), "opts": opts(a)}
                         for a, arm in enumerate(task["arms"])],
                "opts_alt": opts(0, "vals0") if "vals0" in task else None, "alt_leaf": self.alt_leaf,
                "prog": [opts(a, "prog") for a in range(len(task["arms"]))] if "prog" in task else None,
                "planted": task.get("planted"),
                "s": round(time.time() - task["t0"], 1), "report0": r0}) + "\n")
            self.dump.flush()

    def pick(self, q: list, greedy_a: int, top: int | None = None) -> int:
        """The searched choice: the policy's, unless an option beats it by z paired standard
        errors (paired: the same world and boss seed). In 'vine' mode, defaults to DAgger acting
        from the live policy (vine_act_frac=0) so live trajectories stay on-policy while all K
        branches still supervise the policy via target()."""
        if greedy_a >= len(q) or not isinstance(q[greedy_a], _Q):
            return greedy_a
        self.picks["searched"] += 1
        if self.target_mode == "vine":
            if self.vine_act_frac <= 0.0 or (self.vine_act_frac < 1.0 and self.cand_rng.random() >= self.vine_act_frac):
                return greedy_a
            sim = [c for c, qc in enumerate(q) if isinstance(qc, _Q)]
            best = max(sim, key=lambda c: float(q[c])) if sim else greedy_a
            self.picks["changed"] += int(best != greedy_a)
            return best
        best = self._verdict(q, greedy_a, top)
        self.picks["changed"] += int(best != greedy_a)
        return best

    def target(self, q: list, p: np.ndarray) -> np.ndarray | None:
        """The searched policy as a distribution, the training target (learning from the search).

        target_mode='gated' (legacy): sample a ~ pi, then act pick(q, a) with hard t-stat gate.
        target_mode='vine' (Stage B): ungated all-action mirror-descent / VinePPO target
            pi'(a) ~ pi(a) * exp(clip(Q(a) - V_mix, -vine_clip, vine_clip) / vine_tau)
        with completed-Q (unsimulated actions get Q = V_mix, preserving their prior ratio).
        """
        p = np.asarray(p, np.float64)[:len(q)]
        if not any(isinstance(x, _Q) for x in q):
            return None
        if self.target_mode == "vine":
            sim = [c for c in range(len(p)) if isinstance(q[c], _Q)]
            if len(sim) < 2:
                self.picks["no_target"] = self.picks.get("no_target", 0) + 1
                return None
            q_sim = np.array([float(q[c]) for c in sim], np.float64)
            p_sim = p[sim]
            p_sum = float(p_sim.sum())
            v_mix = float((p_sim * q_sim).sum() / p_sum) if p_sum > 1e-12 else float(q_sim.mean())
            if float(q_sim.max() - q_sim.min()) < self.vine_min_spread:
                self.picks["no_target"] = self.picks.get("no_target", 0) + 1
                return None
            adv = np.zeros(len(p), np.float64)
            for c, qc in zip(sim, q_sim):
                adv[c] = np.clip(qc - v_mix, -self.vine_clip, self.vine_clip)
            if float(np.abs(adv).max()) < 1e-9:
                self.picks["no_target"] = self.picks.get("no_target", 0) + 1
                return None
            if self.vine_prior_floor > 0.0:
                # Stage W: decisive prior-floored mirror descent (only after vine_min_spread gate)
                # breaks stale Act-1 prior lock (e.g. rest:HEAL=99%, card_reward:pick=95%,
                # shop:remove=1%) without ever inflating entropy on ties!
                pi_s_n = (p_sim / p_sum) if p_sum > 1e-12 else np.full(len(sim), 1.0 / len(sim), np.float64)
                pi_eff = np.maximum(pi_s_n, self.vine_prior_floor)
                pi_eff /= pi_eff.sum()
                sc_sim = self.vine_prior_w * np.log(np.clip(pi_eff, 1e-12, 1.0)) + adv[sim] / self.vine_tau
                sc_sim -= sc_sim.max()
                t_sim = np.exp(sc_sim)
                t_sim /= max(float(t_sim.sum()), 1e-12)
                t = np.array(p, np.float64)
                mass_sim = p_sum if p_sum > 1e-12 else 1.0
                if p_sum <= 1e-12:
                    t[:] = 0.0
                for idx_s, c in enumerate(sim):
                    t[c] = mass_sim * t_sim[idx_s]
                t /= max(float(t.sum()), 1e-12)
                return t.astype(np.float32)
            if abs(self.vine_prior_w - 1.0) < 1e-9:
                lp = np.log(np.clip(p, 1e-12, 1.0))
                sc = lp + adv / self.vine_tau
                sc -= sc.max()
                t = np.exp(sc)
                t /= max(float(t.sum()), 1e-12)
                return t.astype(np.float32)
            # Stage K: prior-tempered mirror descent on simulated actions so stale Act-1 priors
            # (e.g. rest:HEAL=98%, shop:remove=0.5%) cannot veto clear VinePPO Q-wins, while
            # unsimulated actions preserve their exact prior mass.
            lp_sim = np.log(np.clip(p_sim, 1e-12, 1.0))
            sc_sim = self.vine_prior_w * lp_sim + adv[sim] / self.vine_tau
            sc_sim -= sc_sim.max()
            t_sim = np.exp(sc_sim)
            t_sim /= max(float(t_sim.sum()), 1e-12)
            t = np.array(p, np.float64)
            mass_sim = p_sum if p_sum > 1e-12 else 1.0
            if p_sum <= 1e-12:
                t[:] = 0.0
            for idx_s, c in enumerate(sim):
                t[c] = mass_sim * t_sim[idx_s]
            t /= max(float(t.sum()), 1e-12)
            return t.astype(np.float32)
        top = int(np.argmax(p))
        t = np.zeros(len(p))
        moved = False
        for a_ in range(len(p)):
            b = a_ if not isinstance(q[a_], _Q) else self._verdict(q, a_, top)
            moved |= b != a_
            t[b] += p[a_]
        if not moved:
            # pi' == pi: nothing to learn from the search, and the action was sampled from pi,
            # so the decision stays an ordinary PPO decision (a target zeroes its advantage)
            self.picks["no_target"] = self.picks.get("no_target", 0) + 1
            return None
        return (t / max(t.sum(), 1e-12)).astype(np.float32)

    def _verdict(self, q: list, a: int, top: int | None) -> int:
        """What replaces option ``a``: the best by z paired SEs, or (toward_greedy) the policy's
        greedy option ``top`` if it beats ``a`` by z, else ``a``."""
        if not self.toward_greedy:
            return self._best(q, a)
        if top is None or a == top or not isinstance(q[top], _Q) or not isinstance(q[a], _Q):
            return a
        d = _diffs(q[top], q[a])
        return top if len(d) >= self.min_units and _tstat(d) > self.z else a

    def _best(self, q: list, greedy_a: int) -> int:
        best, best_t = greedy_a, self.z
        for c, qc in enumerate(q):
            if c == greedy_a or not isinstance(qc, _Q):
                continue
            d = _diffs(qc, q[greedy_a])
            if len(d) < self.min_units:
                continue                                  # too few paired units to call it
            t = _tstat(d)
            if t > best_t:
                best, best_t = c, t
        return best

    def verify_decision(self, m: dict, task: dict | None):
        """A verify rollout landed: is it the live decision (observation and options)?"""
        if task is None or task.get("verified"):
            return
        task["verified"] = True
        live = task["msg"]
        same = (m["kind"] == live["kind"]
                and json.dumps(_plain(m["obs"]), sort_keys=True) == json.dumps(_plain(live["obs"]), sort_keys=True)
                and json.dumps(m["legal"], sort_keys=True) == json.dumps(live["legal"], sort_keys=True))
        self.verified["match" if same else "mismatch"] += 1
        kk = ("match:" if same else "mismatch:") + live["kind"]
        if live["kind"] == "event" and act_of(live["kind"], live["obs"]) == 0 and floor_of(live["kind"], live["obs"]) <= 1:
            kk += "@start"                                # the starting ancient (Neow)
        if (task.get("ctx") or {}).get("rewrite") is not None:
            kk += "@restart"                              # a restart's first room (re-rolled future)
        self.verified[kk] = self.verified.get(kk, 0) + 1
        if live["kind"] == "card_select" and os.environ.get("ALPHASLAYER_SELECT_LOG"):
            with open(os.environ["ALPHASLAYER_SELECT_LOG"], "a") as fh:   # test aid: options as shown
                fh.write(json.dumps({"obs_act": act_of(live["kind"], live["obs"]), "legal": live["legal"]}, default=str) + "\n")
        if not same and len(self.mismatches) < 400:
            a, b = (json.dumps(dict(x, obs=_plain(x.get("obs"))), sort_keys=True, default=str) for x in (live, m))
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            self.mismatches.append({"kind": live["kind"], "run": live.get("run"), "step": live.get("step"),
                                    "restart_room": (task.get("ctx") or {}).get("rewrite") is not None,
                                    "live": a[max(0, i - 120):i + 200],
                                    "rollout": b[max(0, i - 120):i + 200]})


class _Q(float):
    """An option's mean value that also carries its per-playout values by world."""

    def __new__(cls, mean, by_world, unit="play"):
        x = super().__new__(cls, mean)
        x.by_world = by_world
        x.unit = unit
        return x


def _plain(obs):
    """An observation without the probe encoding riding on it (features.decode_enc)."""
    return {k: v for k, v in obs.items() if k != "__enc__"} if isinstance(obs, dict) else obs


def _diffs(a: _Q, b: _Q) -> list:
    """Paired differences a - b on what the two share: whole worlds (routes, or any horizon
    past the first boss: the path is part of the outcome) or single boss playouts (a deck
    change at the next boss: each boss seed is a pair, across every world/round)."""
    common = sorted(a.by_world.keys() & b.by_world.keys())
    if a.unit == "world":
        return [np.mean(a.by_world[w]) - np.mean(b.by_world[w]) for w in common]
    # boss playouts pair one by one only where BOTH options played the boss the same number of
    # times; a world valued by the model (one reading, the walk stopped at its floor horizon) is
    # one unit. (Until 2026-10-21 a model reading was copied once per boss playout asked, so 2
    # worlds counted as 4 units: min_units 4 was met, t inflated ~1.5x, and a consistent leaf
    # bias - the value net's credit for potions kept at an act-1 boss - flipped picks.)
    out = []
    for w in common:
        xa, xb = a.by_world[w], b.by_world[w]
        if len(xa) == len(xb) > 1:
            out += [x - y for x, y in zip(xa, xb)]
        else:
            out.append(float(np.mean(xa) - np.mean(xb)))
    return out


def _tstat(d: list) -> float:
    if len(d) < 2:
        return 0.0
    d = np.asarray(d, np.float64)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() / se if se > 0 else (np.inf if d.mean() > 0 else 0.0)
