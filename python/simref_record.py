"""Reference recorder for adapting sts2-sim to the real game: plays runs in the Godot probe
(--probe=runserve, the same game training uses) and writes, per run, every decision's raw
observation, legal list and the chosen index, plus the run's terminal. The sim's replay harness
(sim/replay) replays the choices and compares states.

  python simref_record.py OUT.jsonl --runs 20 --pool 2 [--policy random|CKPT] [--seed-prefix SIMREF_]

Random policy by default (no GPU). With a checkpoint the trained model plays (greedy), which
reaches acts 2-3 so their content gets covered."""
import argparse
import json
import os
import random
import sys
import time

from alphaslayer.runenv import RunPool

CHARS = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--pool", type=int, default=2)
    ap.add_argument("--policy", default="random")
    ap.add_argument("--seed-prefix", default="SIMREF_")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--game-dir", default="data/sts2_testgame4")
    ap.add_argument("--cpus", default="", help="CPUs the games may use, e.g. 20-23")
    ap.add_argument("--p-end", type=float, default=0.05, help="random policy: P(end turn) when a card is playable")
    ap.add_argument("--allow-unsupported", dest="avoid_unsupported", action="store_false",
                    help="random policy: also take choices the sim replay cannot map yet")
    ap.add_argument("--probe-arg", action="append", default=[])
    a = ap.parse_args()

    cpus = None
    if a.cpus:
        lo, _, hi = a.cpus.partition("-")
        cpus = list(range(int(lo), int(hi or lo) + 1))
    # the real game: its act roll (Underdocks) and its non-test rules (probe RealGame)
    p_args = ["--probe-unlocks=all", "--probe-acts=random", "--probe-real-rules"] + a.probe_arg
    pool = RunPool(engine="game", n_envs=a.pool, game_dir=os.path.abspath(a.game_dir), extra_args=p_args, cpus=cpus,
                   recycle_runs=50, out_dir="/tmp/alphaslayer_simref_")
    open_runs = {}          # slot -> list of steps
    rngs = {}

    def rnd_pick(kind, ob, lg, rng):
        # choices the sim replay cannot express yet (sim/CHANGES.md): out-of-combat potions are held,
        # rest sites are never left without a choice, a treasure takes its first relic
        if a.avoid_unsupported:
            if kind == "potion_ooc":
                return len(lg) - 1
            if kind == "rest":
                ok = [i for i, l in enumerate(lg) if l.get("option") != "LEAVE"]
                return rng.choice(ok) if ok else len(lg) - 1
            if kind == "treasure":
                return 0
        if kind == "combat" and len(lg) > 1:
            # the end-turn choice: a legal entry whose kind says so (fallback: uniform)
            ends = [i for i, l in enumerate(lg) if str(l.get("kind", "")).lower() in ("end_turn", "end")]
            plays = [i for i in range(len(lg)) if i not in ends]
            if plays and (not ends or rng.random() > a.p_end):
                return rng.choice(plays)
            return ends[0] if ends else rng.randrange(len(lg))
        return rng.randrange(len(lg))

    if a.policy == "random":
        def policy(kinds, obs, legal, idxs, qs=None, rolls=None):
            acts = []
            for k, o, l, i in zip(kinds, obs, legal, idxs):
                rng = rngs.setdefault(i, random.Random(1000 + i))
                act = rnd_pick(k, o, l, rng)
                open_runs.setdefault(i, []).append({"kind": k, "obs": o, "legal": l, "a": act})
                acts.append(act)
            return acts
    else:
        # the trained model plays (sampled, bf16 on the GPU): runs reach acts 2-3. Choices the sim replay
        # cannot map yet are overridden the same way as the random policy's.
        import torch
        from alphaslayer.unified import features as FT
        from alphaslayer.unified.collector import load_net, make_policy
        dev = torch.device("cuda")
        net = load_net(a.policy, dev)
        vocab = FT.Vocab(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab_m1.json"))))
        base = make_policy(net, vocab, dev, True, "1", lambda *x: None, greedy=False)

        def policy(kinds, obs, legal, idxs, qs=None, rolls=None):
            acts = base(kinds, obs, legal, idxs)
            out = []
            for k, o, l, i, act in zip(kinds, obs, legal, idxs, acts):
                if a.avoid_unsupported:
                    if k == "potion_ooc":
                        act = len(l) - 1
                    elif k == "rest" and l[act].get("option") == "LEAVE":
                        ok = [j for j, x in enumerate(l) if x.get("option") != "LEAVE"]
                        act = ok[0] if ok else act
                    elif k == "treasure":
                        act = 0
                open_runs.setdefault(i, []).append({"kind": k, "obs": o, "legal": l, "a": act})
                out.append(act)
            return out

    fo = open(a.out, "a")
    seeds = {}
    fights = {}

    def on_fight(i, fr):
        fights.setdefault(i, []).append(fr.__dict__)

    def on_terminal(i, rr):
        steps = open_runs.pop(i, [])
        fo.write(json.dumps({"run": rr.run, "seed": seeds[rr.run]["seed"], "character": seeds[rr.run]["character"],
                             "ascension": 0, "result": rr.__dict__, "fights": fights.pop(i, []),
                             "steps": steps}) + "\n")
        fo.flush()

    def on_restart(i):
        open_runs.pop(i, None)
        fights.pop(i, None)

    if True:

        jobs = [{"run": a.first + j, "seed": f"{a.seed_prefix}{a.first + j}",
                 "character": CHARS[(a.first + j) % len(CHARS)]} for j in range(a.runs)]
        seeds.update({j["run"]: j for j in jobs})
        t0 = time.time()
        results = pool.run(jobs, policy, on_fight=on_fight, on_terminal=on_terminal, on_restart=on_restart)
        print(f"{len(results)} runs in {time.time() - t0:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
