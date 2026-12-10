"""Paired policy comparison with common random numbers (CRN): is checkpoint B better than A?

A full-run eval pairs only the seed: once two policies make one different choice the game's RNG
streams diverge, and the paired outcomes correlate ~0.37 (M14 it0 vs it20), so the paired
difference is nearly as noisy as two independent evals, however similar the policies are.

Here A plays live runs (greedy) only to supply start states. At a sampled live decision (its
room-entry save + the answers since), BOTH policies continue from that same state, greedy, in
the same worlds, re-rolled per floor (--reseed: fights and rewards come from (world, floor), so
the two still meet the same fights after they diverge), to this act's boss, played --boss-plays
times. Per (start, world): Y = the probe's model-free progress (1 per boss playout won, else
the share of the boss's hp removed; 0 if dead before the boss) and the boss win fraction.
D = Y_B - Y_A is exactly 0 wherever the two policies agree on every decision, so its variance
shrinks with the policies' difference instead of staying at the full outcome variance.
First order in the policy change (performance difference lemma), the mean of D over A's own
states is J_B - J_A on the act-progress scale.

usage (python/, same env as train_unified):
  crn_eval.py --a it0.pt --b it20.pt --out ../logs/crn/x.jsonl [--start-acts 1] [--runs 96]
  --b same as --a is the determinism control: every D must be exactly 0."""
from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import subprocess
import sys
import time
import zlib

import numpy as np
import torch

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.runenv import RunPool
from alphaslayer.unified import features as FT
from alphaslayer.unified.collector import load_net, make_greedy_actions, make_policy
from alphaslayer.unified.net import to_torch
from alphaslayer.unified.ppo import act_of, floor_of
from alphaslayer.unified.runsearch import RunSearcher

HERE = os.path.dirname(os.path.abspath(__file__))
CHARS = ["IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"]


class CRNPairs(RunSearcher):
    """A RunSearcher that values nothing: at each sampled start it plays A's greedy choice, then
    arm 0 (policy A) and arm 1 (policy B) in the same worlds, and writes the paired results."""

    def __init__(self, *args, start_acts=(1,), out=None, **kw):
        super().__init__(*args, **kw)
        self.start_acts = set(start_acts)
        self.out = open(out, "a")
        self.boss_ids: dict[str, int] = {}
        self.n_starts = 0

    def wants(self, m):
        if m["kind"] not in self.kinds:
            return False
        if m["kind"] == "potion_gate" and (m.get("obs") or {}).get("room_type") == "Boss":
            return False
        return act_of(m["kind"], m["obs"]) in self.start_acts

    # The searched cells and their worlds are functions of the cell (live seed, act, floor, kind),
    # not of arrival order, so every evaluation against the same A plays the same cells in the same
    # worlds and different B's pair with each other too (RunPool's hooks).
    def _cell(self, m, job):
        return f"{job['seed']}|{job['character']}|{act_of(m['kind'], m['obs'])}|{floor_of(m['kind'], m['obs'])}|{m['kind']}"

    def cell_sampled(self, m, job):
        return (zlib.crc32(self._cell(m, job).encode()) % 100_000) / 100_000 < self.frac

    def cell_world(self, task, wi):
        return zlib.crc32(f"{self._cell(task['msg'], task['job'])}|{wi}".encode()) & 0x7FFFFFFF

    def plan(self, m):
        arm = {"cands": self.candidates(m)[:1], "worlds": self.worlds, "boss_plays": self.boss_plays,
               "teleport": False, "acts": 1, "unit": "world", "reseed": self.reseed,
               "record_path": False, "floors": 0}
        return {"arms": [dict(arm, policy=0), dict(arm, policy=1)], "prior": None}

    def candidates(self, m, lp=None):
        k, self.k = self.k, 1
        try:
            return super().candidates(m, lp)
        finally:
            self.k = k

    def more(self, vals, arm, rounds_done):
        return False

    def leaf_value(self, rep, death_leaf=None, final_margin=None):
        plays = max(1, len(rep.get("boss_hp") or []))
        boss = rep.get("boss") or ""
        bid = self.boss_ids.setdefault(boss, len(self.boss_ids))
        won = float(rep.get("boss_won", 0)) / plays if rep.get("reached_boss") else 0.0
        hp = float(rep.get("hp_at_boss", 0)) / max(1.0, float(rep.get("max_hp", 1)))
        # [progress, boss win fraction, reached the boss, hp% at the boss, boss id]
        return [self.progress(rep), won, float(bool(rep.get("reached_boss"))), hp, float(bid)]

    def record(self, m, task):
        arms = {}
        for (a_, _c), vs in task["vals"].items():
            arms[a_] = {str(w): lv for w, lv in vs}
        job = task["job"]
        self.out.write(json.dumps({"run": job["run"], "seed": job["seed"], "character": job["character"],
                                   "kind": m["kind"], "act": act_of(m["kind"], m["obs"]),
                                   "floor": floor_of(m["kind"], m["obs"]), "a": arms.get(0, {}),
                                   "b": arms.get(1, {}), "bosses": {v: k for k, v in self.boss_ids.items()},
                                   "s": round(time.time() - task["t0"], 1)}) + "\n")
        self.out.flush()
        self.n_starts += 1


BOSS_ROOM = 3      # vocab enums.room_type index of "Boss" (combat obs: room_idx; encodings: ctx_ids[2] - 1)


def _room(o):
    """A decision's room type index: rollout obs under --probe-enc-only-rollouts hold only the
    probe's encoding (read without consuming it), live obs the dict."""
    enc = o.get("__enc__") if isinstance(o, dict) else None
    if enc is not None and hasattr(enc, "b64"):
        return int(FT._batch_from_enc([base64.b64decode(enc.b64)], {k: 0 for k in FT.CAPS})["ctx_ids"][0, 2]) - 1
    return (o or {}).get("room_idx", -1)


SCOPES = {"all": lambda k, o: True,
          "combat": lambda k, o: k == "combat",
          "boss": lambda k, o: k == "combat" and _room(o) == BOSS_ROOM,
          "hall": lambda k, o: k == "combat" and _room(o) != BOSS_ROOM,
          "run": lambda k, o: k != "combat"}
SCOPES.update({f"k_{d}": (lambda d: lambda k, o: k == d)(d) for d in FT.DKINDS if d != "combat"})   # one run kind
SCOPE_STATS = {"b": 0, "a": 0, "boss_rows": 0}


def mixed_actions(act_a, act_b, scope):
    """--b-scope: arm 1 plays B's network only on the decisions in scope and A's on the rest, so
    D localises where B's change matters (e.g. B's boss-fight play inside A's runs)."""
    pick = SCOPES[scope]

    def act(kinds, obs, legal):
        sel = [pick(k, o) for k, o in zip(kinds, obs)]
        if scope in ("boss", "hall"):
            SCOPE_STATS["boss_rows"] += sum(s == (scope == "boss") for s, k in zip(sel, kinds) if k == "combat")
        out = [0] * len(kinds)
        for want, f in ((True, act_b), (False, act_a)):
            ix = [i for i, s in enumerate(sel) if s == want]
            if ix:
                for i, x in zip(ix, f([kinds[i] for i in ix], [obs[i] for i in ix], [legal[i] for i in ix])):
                    out[i] = x
            SCOPE_STATS["b" if want else "a"] += len(ix)
        return out

    act.prof = act_b.prof
    return act


POT_SCOPES = ("fight_nopot", "fight_potonly")


def potion_split_actions(net_a, net_b, vocab, dev, scope):
    """Fights only (A's network outside them). Both networks score each fight decision; where
    either one's top action is use_potion the decision is a 'potion decision'. fight_nopot: B
    plays fights but A takes the potion decisions; fight_potonly: A plays fights but B takes them.
    The two split B's fight effect into potion choices and everything else (fp32)."""

    def act(kinds, obs, legal):
        bnp = FT.encode_batch(list(zip(kinds, obs, legal)), vocab)
        b = to_torch(bnp, dev)
        with torch.no_grad():
            la = net_a(b, loop=1)["logits"].float().argmax(-1).cpu().numpy()
            lb = net_b(b, loop=1)["logits"].float().argmax(-1).cpu().numpy()
        ak = bnp["cand_ids"][:, :, 0]
        out = []
        for i, (k, lg) in enumerate(zip(kinds, legal)):
            a_, b_ = min(int(la[i]), len(lg) - 1), min(int(lb[i]), len(lg) - 1)
            if k != "combat":
                out.append(a_)
                SCOPE_STATS["a"] += 1
                continue
            pot = ak[i, a_] == FT.AKIND_IX["use_potion"] or ak[i, b_] == FT.AKIND_IX["use_potion"]
            SCOPE_STATS["boss_rows"] += int(pot)
            use_b = (not pot) if scope == "fight_nopot" else pot
            out.append(b_ if use_b else a_)
            SCOPE_STATS["b" if use_b else "a"] += 1
        return out

    act.prof = collections.Counter()
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline checkpoint (also plays the live runs)")
    ap.add_argument("--b", required=True, help="checkpoint compared with it")
    ap.add_argument("--loop-b", default="1", help="core passes B plays with (a model trained with --loop-policy N)")
    ap.add_argument("--out", required=True, help="jsonl, one line per start state (appended)")
    ap.add_argument("--kinds", default="travel", help="live decision kinds used as start states")
    ap.add_argument("--start-acts", default="1", help="act indexes of the start states (1 = act 2)")
    ap.add_argument("--frac", type=float, default=0.35, help="fraction of eligible live decisions used")
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--boss-plays", type=int, default=4)
    ap.add_argument("--no-reseed", dest="reseed", action="store_false")
    ap.add_argument("--runs", type=int, default=96, help="live runs per round")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed-prefix", default="CRN_")
    ap.add_argument("--slots", type=int, default=22)
    ap.add_argument("--max-live", type=int, default=6)
    ap.add_argument("--rs-threads", type=int, default=2)
    ap.add_argument("--trainer-cpus", default="0,1,2,3,16,17,18,19")
    ap.add_argument("--game", default="data/sts2_testgame4", help="--engine game: the game install")
    ap.add_argument("--engine", choices=("sim", "game"), default="sim",
                    help="sim (SimServe, default) or game (headless game + probe)")
    ap.add_argument("--probe-arg", action="append", default=[])
    ap.add_argument("--deadline", type=float, default=7200)
    ap.add_argument("--work", default="/tmp/alphaslayer_crn_")
    ap.add_argument("--fp32", action="store_true", help="rollout policies in fp32 (bf16 logits flip near-ties)")
    ap.add_argument("--b-scope", default="all", choices=sorted(SCOPES) + list(POT_SCOPES),
                    help="decisions arm 1 plays with B (A's network elsewhere); 'all' = plain B")
    a = ap.parse_args()

    if not os.environ.get("XDG_DATA_HOME"):
        os.environ["XDG_DATA_HOME"] = subprocess.run([os.path.join(HERE, "..", "headless_home.sh")],
                                                     capture_output=True, text=True, check=True).stdout.strip()
    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    vocab = FT.Vocab(json.load(open(os.path.join(HERE, "vocab_m1.json"))))
    net_a = load_net(a.a, dev)
    net_b = net_a if os.path.realpath(a.b) == os.path.realpath(a.a) else load_net(a.b, dev)
    # live play in fp32 too: bf16 near-ties would send A's live runs (the cells) different ways per evaluation
    live = make_policy(net_a, vocab, dev, not a.fp32, "1", lambda *x: None, greedy=True)
    # never fuse rollout decisions into the live pass: that would play arm 1 with A's network
    live.takes_rolls = False
    assert a.rs_threads > 0, "the arms' policies are only honoured on rollout worker threads"
    def arm_b():
        if a.b_scope in POT_SCOPES:
            return potion_split_actions(net_a, net_b, vocab, dev, a.b_scope)
        b = make_greedy_actions(net_b, vocab, dev, not a.fp32, a.loop_b)
        return b if a.b_scope == "all" else mixed_actions(make_greedy_actions(net_a, vocab, dev, not a.fp32, "1"), b, a.b_scope)

    crn = CRNPairs(net_a, vocab, dev, [make_greedy_actions(net_a, vocab, dev, not a.fp32, "1"), arm_b()],
                   kinds=a.kinds.split(","), worlds=a.worlds, boss_plays=a.boss_plays, max_live=a.max_live,
                   frac=a.frac, reseed=a.reseed, start_acts=[int(x) for x in a.start_acts.split(",")], out=a.out)
    if a.rs_threads > 0:
        sys.setswitchinterval(float(os.environ.get("ALPHASLAYER_SWITCH_INTERVAL", sys.getswitchinterval())))
        crn.policy_workers = [[make_greedy_actions(net_a, vocab, dev, not a.fp32, "1"), arm_b()]
                              for _ in range(a.rs_threads)]
    extra = list(a.probe_arg) + [x for x in crn.probe_args() if x not in a.probe_arg]
    if a.engine == "sim":
        # the game's flags for what the sim always does (all unlocks; block-wait is a game timing fix)
        extra = [x for x in extra if x not in ("--probe-unlocks=all", "--probe-block-wait")]
    mine = {int(c) for c in a.trainer_cpus.split(",")} if a.trainer_cpus else None
    game_cpus = None
    if mine:
        os.sched_setaffinity(0, mine)
        game_cpus = sorted(set(range(os.cpu_count())) - mine)
    t0 = time.time()
    with RunPool(engine=a.engine, n_envs=a.slots, game_dir=os.path.abspath(a.game), out_dir=a.work, act_cap=3, cpus=game_cpus,
                 extra_args=extra, recycle_runs=25, quiet=True) as pool:
        for r in range(a.rounds):
            jobs = [{"run": r * 10000 + i + 1, "seed": f"{a.seed_prefix}{r}_{i}", "character": CHARS[i % len(CHARS)]}
                    for i in range(a.runs)]
            pool.run(jobs, live, deadline_s=a.deadline, run_search=crn, on_restart=lambda i: None)
            st = pool.rs_stats
            print(f"round {r}: {crn.n_starts} starts, {st['rollouts']} rollouts ({st['rollouts_failed']} failed), "
                  f"{time.time() - t0:.0f}s; arm-1 decisions by B {SCOPE_STATS['b']} by A {SCOPE_STATS['a']}, boss-fight (or potion-decision) rows {SCOPE_STATS['boss_rows']} (--b-scope {a.b_scope})", flush=True)


if __name__ == "__main__":
    main()
