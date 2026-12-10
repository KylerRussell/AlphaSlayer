"""Fight search, probe vs SimServe: plays recorded runs (the recording's answers at live decisions) with
--probe-search on, answers every prior/roll/eval the same deterministic way on both engines, and logs the search
traffic. Comparing the two logs checks the search end to end: candidates, sampled worlds (draw-pile shuffle, mocked
combat RNGs), the rollouts' observations and legal lists, the leaves and the q sent with the decision.

  python3 sim/tools/search_compare.py runs.jsonl OUT.jsonl --engine game|sim [--runs N] [--rooms Elite,Boss]
  python3 sim/tools/search_compare.py --diff game.jsonl sim.jsonl

The game engine needs the launch environment (XDG_DATA_HOME=$(headless_home.sh)) and the deployed probe.
"""
import argparse
import collections
import json
import os
import socket
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
SERVE = os.path.join(HERE, "..", "simserve", "bin", "Release", "net9.0", "SimServe.dll")
SKIP = {"display", "draw_order", "discard_order"}     # recorder-only keys


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in SKIP}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


def pick(legal):
    """A deterministic rollout answer that depends only on the legal list (so both engines answer alike)."""
    return zlib.crc32(json.dumps(strip(legal), sort_keys=True).encode()) % len(legal)


def play(a):
    recs = [json.loads(l) for l in open(a.runs)][a.skip:a.skip + a.n]
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    search = [f"--probe-search={a.rooms}", "--probe-search-mode=turn"]
    if a.engine == "sim":
        cmd = ["dotnet", SERVE, f"--probe-port={port}", "--probe-run-queue"] + search
        proc = subprocess.Popen(cmd, env=dict(os.environ, DOTNET_ROLL_FORWARD="Major"))
    else:
        gd = os.path.abspath(os.path.join(ROOT, "python", "data", "sts2_testgame4"))
        out = os.path.abspath(os.path.join(ROOT, "logs", "diag", "search_compare_probe"))
        cmd = [os.path.join(gd, "SlayTheSpire2"), "--headless", "--fixed-fps", "5000", "--probe=runserve",
               f"--probe-out={out}", "--probe-quit", f"--probe-port={port}", "--probe-run-queue",
               "--probe-unlocks=all", "--probe-acts=random", "--probe-real-rules", "--probe-pile-order",
               "--probe-fight-restore"] + search
        proc = subprocess.Popen(cmd, cwd=gd, env=dict(os.environ, SteamAppId="2868840", SteamGameId="2868840"),
                                stdout=subprocess.DEVNULL)
    srv.settimeout(300)
    conn, _ = srv.accept()
    f = conn.makefile("rwb")

    def recv():
        line = f.readline()
        return json.loads(line) if line else None

    def send(o):
        f.write(json.dumps(o).encode() + b"\n")
        f.flush()

    log = open(a.out, "w")
    hello = recv()
    assert hello["t"] == "hello", hello
    for ri, rec in enumerate(recs):
        m = recv()
        while m["t"] != "next_run":
            m = recv()
        send({"run": ri, "seed": rec["seed"], "character": rec["character"], "search": True})
        st, cur = rec["steps"], 0
        while True:
            m = recv()
            if m is None:
                print("connection closed", file=sys.stderr)
                return 1
            t = m["t"]
            if t == "prior":
                n = len(m["legal"])
                # a peaked prior that depends on the legal list: the k/mass cut is exercised
                p = [1.0 + ((zlib.crc32(json.dumps(strip(l), sort_keys=True).encode()) >> 3) % 7) for l in m["legal"]]
                p = [x / sum(p) for x in p]
                log.write(json.dumps({"run": ri, "t": t, "obs": strip(m["obs"]), "legal": strip(m["legal"])}) + "\n")
                send({"p": p})
            elif t == "roll":
                log.write(json.dumps({"run": ri, "t": t, "obs": strip(m["obs"]), "legal": strip(m["legal"])}) + "\n")
                send({"a": pick(m["legal"])})
            elif t == "eval":
                log.write(json.dumps({"run": ri, "t": t, "leaves": strip(m["leaves"])}) + "\n")
                send({"v": [lf["hp"] / max(1, lf["max_hp"]) + 0.01 * len(lf.get("potions", []))
                            + (1 if lf.get("end") == "enemies_cleared" else 0) for lf in m["leaves"]]})
            elif t == "decision":
                if "q" in m:
                    log.write(json.dumps({"run": ri, "t": "q", "step": m["step"], "q": m["q"]}) + "\n")
                if cur < len(st) and st[cur]["kind"] == m["kind"]:
                    send({"a": st[cur]["a"]})
                else:
                    send({"a": 0})
                cur += 1
            elif t == "terminal":
                log.write(json.dumps({"run": ri, "t": t, "outcome": m["outcome"], "steps": cur}) + "\n")
                print(f"run {ri} {rec['seed']}: {m['outcome']} after {cur} decisions", flush=True)
                break
    log.close()
    try:
        m = recv()
        send({"quit": True})
    except Exception:
        pass
    proc.wait(timeout=60)
    return 0


def diff(e, g, path, out):
    if isinstance(e, dict) and isinstance(g, dict):
        for k in set(e) | set(g):
            if k not in e or k not in g:
                out.append((f"{path}.{k}", "missing in sim" if k in e else "extra in sim"))
            else:
                diff(e[k], g[k], f"{path}.{k}", out)
    elif isinstance(e, list) and isinstance(g, list):
        if len(e) != len(g):
            out.append((f"{path}[].len", f"{len(e)} vs {len(g)}"))
        for x, y in zip(e, g):
            diff(x, y, f"{path}[]", out)
    elif e != g and not (isinstance(e, (int, float)) and isinstance(g, (int, float)) and abs(float(e) - float(g)) < 1e-9):
        out.append((path, f"game {json.dumps(e)[:80]} sim {json.dumps(g)[:80]}"))


def compare(game_path, sim_path):
    G = collections.defaultdict(list)
    S = collections.defaultdict(list)
    for path, d in ((game_path, G), (sim_path, S)):
        for l in open(path):
            m = json.loads(l)
            d[m["run"]].append(m)
    tally = collections.Counter()
    examples = {}
    same = total = 0
    for run in sorted(set(G) | set(S)):
        g, s = G[run], S[run]
        for i, (x, y) in enumerate(zip(g, s)):
            total += 1
            out = []
            if x["t"] != y["t"]:
                out.append(("type", f"game {x['t']} sim {y['t']}"))
            else:
                diff({k: v for k, v in x.items() if k != "run"}, {k: v for k, v in y.items() if k != "run"}, x["t"], out)
            if not out:
                same += 1
                continue
            for p, ex in out:
                tally[p] += 1
                examples.setdefault(p, f"run {run} msg {i}: {ex}")
            tally["RUN_PARTED"] += 1
            examples.setdefault("RUN_PARTED", f"run {run} at msg {i} ({x['t']})")
            break       # one run's traffic parts at its first difference
        if len(g) != len(s):
            tally["msg_count"] += 1
            examples.setdefault("msg_count", f"run {run}: game {len(g)} sim {len(s)}")
    kinds = collections.Counter(m["t"] for v in G.values() for m in v)
    print(f"messages identical {same}/{total}; game traffic {dict(kinds)}")
    for p, n in tally.most_common(30):
        print(f"{n:7d}  {p}  e.g. {examples[p][:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--engine", choices=["game", "sim"])
    ap.add_argument("--runs", dest="n", type=int, default=3)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--rooms", default="Elite,Boss")
    ap.add_argument("--diff", nargs=2)
    a = ap.parse_args()
    if a.diff:
        compare(*a.diff)
        return 0
    return play(a)


if __name__ == "__main__":
    sys.exit(main())
