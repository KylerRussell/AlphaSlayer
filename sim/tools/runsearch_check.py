"""Run search, end to end on one engine (and probe vs SimServe with --diff).

Plays recorded runs live with --probe-run-search on (the recording's answers), keeps the decisions that carry ctx
(a few per run), then for each:
  verify   a verify rollout (forced = the log) must land on the same decision (kind, observation, legal list);
  control  the same one answer short must NOT land there (the check bites);
  rollouts the options 0 and 1 valued under several specs (walk to the boss, teleport, floors + path, reseed), with
           a deterministic policy; every rollout decision and the terminal report are logged.

  python3 sim/tools/runsearch_check.py runs.jsonl OUT.jsonl --engine game|sim [--runs N] [--per-run K]
  python3 sim/tools/runsearch_check.py --diff game.jsonl sim.jsonl

Logs from the two engines compare rollouts message by message (their saves differ: the game's is its own save, the
sim's a replay; what a save leads to must not).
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
KINDS = "card_reward,shop,travel"
SPECS = {
    "walk": {"boss_plays": 2, "teleport": False, "acts": 1},
    "teleport": {"boss_plays": 3, "teleport": True, "acts": 1},
    "floors": {"boss_plays": 1, "teleport": False, "acts": 1, "floors": 3, "record_path": True},
    "reseed": {"boss_plays": 1, "teleport": False, "acts": 1, "reseed": True},
}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in SKIP}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


def pick(legal):
    return zlib.crc32(json.dumps(strip(legal), sort_keys=True).encode()) % len(legal)


class Engine:
    def __init__(self, engine):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        flags = [f"--probe-run-search={KINDS}", "--probe-encode"]
        if engine == "sim":
            self.proc = subprocess.Popen(["dotnet", SERVE, f"--probe-port={port}", "--probe-run-queue"] + flags,
                                         env=dict(os.environ, DOTNET_ROLL_FORWARD="Major"))
        else:
            gd = os.path.abspath(os.path.join(ROOT, "python", "data", "sts2_testgame4"))
            out = os.path.abspath(os.path.join(ROOT, "logs", "diag", "runsearch_check_probe"))
            self.proc = subprocess.Popen(
                [os.path.join(gd, "SlayTheSpire2"), "--headless", "--fixed-fps", "5000", "--probe=runserve",
                 f"--probe-out={out}", "--probe-quit", f"--probe-port={port}", "--probe-run-queue",
                 "--probe-unlocks=all", "--probe-acts=random", "--probe-real-rules", "--probe-pile-order",
                 "--probe-fight-restore"] + flags,
                cwd=gd, env=dict(os.environ, SteamAppId="2868840", SteamGameId="2868840"), stdout=subprocess.DEVNULL)
        srv.settimeout(300)
        conn, _ = srv.accept()
        self.f = conn.makefile("rwb")
        assert self.recv()["t"] == "hello"

    def recv(self):
        line = self.f.readline()
        return json.loads(line) if line else None

    def send(self, o):
        self.f.write(json.dumps(o).encode() + b"\n")
        self.f.flush()

    def job(self, job, answer):
        """One run: answer(m) gives each decision's answer (None: stop reading decisions). Returns the terminal and
        the decisions seen."""
        m = self.recv()
        while m["t"] != "next_run":
            m = self.recv()
        self.send(job)
        seen = []
        while True:
            m = self.recv()
            if m is None:
                raise RuntimeError("engine closed the connection")
            if m["t"] == "terminal":
                return m, seen
            if m["t"] in ("prior", "roll", "eval"):
                raise RuntimeError(f"unexpected {m['t']}")
            if m["t"] != "decision":
                continue
            seen.append(m)
            self.send({"a": answer(m, len(seen) - 1)})

    def close(self):
        try:
            m = self.recv()
            self.send({"quit": True})
        except Exception:
            pass
        self.proc.wait(timeout=60)


def play(a):
    recs = [json.loads(l) for l in open(a.runs)][a.skip:a.skip + a.n]
    eng = Engine(a.engine)
    out = open(a.out, "w")
    rid = 0
    for ri, rec in enumerate(recs):
        st = rec["steps"]
        term, seen = eng.job({"run": rid, "seed": rec["seed"], "character": rec["character"], "search": True},
                             lambda m, i: st[i]["a"] if i < len(st) and st[i]["kind"] == m["kind"] else 0)
        rid += 1
        ctxs = [(i, m) for i, m in enumerate(seen) if "ctx" in m]
        if not ctxs:
            continue
        # evenly spaced searched decisions, the first one included
        chosen = [ctxs[round(j * (len(ctxs) - 1) / max(1, a.per_run - 1))] for j in range(min(a.per_run, len(ctxs)))]
        print(f"run {ri} {rec['seed']}: {term['outcome']}, {len(seen)} decisions, {len(ctxs)} with ctx", flush=True)
        for si, (i, m) in enumerate(chosen):
            ctx = m["ctx"]
            base = {"restore": ctx["save"], "world": 0, "boss_plays": 1, "expect_kind": m["kind"],
                    "expect_n": len(m["legal"])}
            if ctx.get("rewrite") is not None:
                base["rewrite"] = ctx["rewrite"]
            tag = {"run": ri, "dec": si, "kind": m["kind"], "log_len": len(ctx["log"])}
            # verify: lands on the live decision
            term_v, seen_v = eng.job({"run": rid, "seed": rec["seed"], "character": rec["character"], "search": False,
                                      "rollout": dict(base, forced=ctx["log"], verify=True)}, lambda m_, k: 0)
            rid += 1
            land = seen_v[-1] if seen_v else None
            same = (land is not None and land.get("verify") and land["kind"] == m["kind"]
                    and strip(land["obs"]) == strip(m["obs"]) and strip(land["legal"]) == strip(m["legal"]))
            out.write(json.dumps(dict(tag, t="verify", ok=bool(same))) + "\n")
            # control: one answer short (an empty log has no control)
            if ctx["log"]:
                term_c, seen_c = eng.job({"run": rid, "seed": rec["seed"], "character": rec["character"],
                                          "search": False, "rollout": dict(base, forced=ctx["log"][:-1], verify=True)},
                                         lambda m_, k: 0)
                rid += 1
                land = seen_c[-1] if seen_c else None
                bad = (land is not None and land["kind"] == m["kind"] and strip(land["obs"]) == strip(m["obs"])
                       and strip(land["legal"]) == strip(m["legal"]))
                out.write(json.dumps(dict(tag, t="control", landed_same=bool(bad))) + "\n")
            # rollouts
            for name, spec in SPECS.items():
                for opt in (0, 1):
                    if opt >= len(m["legal"]):
                        continue
                    world = 1000 * ri + 10 * si + opt
                    term_r, seen_r = eng.job({"run": rid, "seed": rec["seed"], "character": rec["character"],
                                              "search": False,
                                              "rollout": dict(base, **spec, forced=ctx["log"] + [opt], world=world)},
                                             lambda m_, k: pick(m_["legal"]))
                    rid += 1
                    rep = term_r.get("rollout") or {}
                    out.write(json.dumps(dict(tag, t="rollout", spec=name, opt=opt, outcome=term_r["outcome"],
                                              report=strip(rep),
                                              decisions=[{"kind": d["kind"], "obs": strip(d["obs"]),
                                                          "legal": strip(d["legal"])} for d in seen_r])) + "\n")
                    print(f"  dec {si} {m['kind']} {name} opt {opt}: {term_r['outcome']} after {len(seen_r)} "
                          f"decisions; world_started {rep.get('world_started')} replay_error {rep.get('replay_error')} "
                          f"boss {rep.get('boss')} won {rep.get('boss_won')}/{rep.get('boss_plays')} "
                          f"steps {rep.get('steps')} path {len(rep.get('path') or [])}", flush=True)
            out.flush()
    out.close()
    eng.close()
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


def summary(path):
    c = collections.Counter()
    for l in open(path):
        m = json.loads(l)
        if m["t"] == "verify":
            c["verify_ok" if m["ok"] else "verify_FAIL"] += 1
        elif m["t"] == "control":
            c["control_landed_same(BAD)" if m["landed_same"] else "control_ok"] += 1
        else:
            r = m["report"]
            c["rollouts"] += 1
            c["replay_error"] += bool(r.get("replay_error"))
            c["world_not_started"] += not r.get("world_started")
            c[f"outcome:{m['outcome']}"] += 1
    return dict(c)


def compare(gp, sp):
    print("game:", summary(gp))
    print("sim: ", summary(sp))
    key = lambda m: (m["run"], m["dec"], m["t"], m.get("spec"), m.get("opt"))
    G = {key(m): m for m in map(json.loads, open(gp)) if m["t"] == "rollout"}
    S = {key(m): m for m in map(json.loads, open(sp)) if m["t"] == "rollout"}
    tally, examples = collections.Counter(), {}
    same = 0
    for k in sorted(set(G) & set(S)):
        g, s = G[k], S[k]
        out = []
        for i, (x, y) in enumerate(zip(g["decisions"], s["decisions"])):
            diff(x, y, "decision", out)
            if out:
                out = [(p, f"decision {i} ({x['kind']}): {ex}") for p, ex in out]
                break
        if not out:
            if len(g["decisions"]) != len(s["decisions"]):
                out.append(("decisions.len", f"game {len(g['decisions'])} sim {len(s['decisions'])}"))
            rg = g["report"]
            rs = s["report"]
            diff(rg, rs, "report", out)
            diff(g["outcome"], s["outcome"], "outcome", out)
        if not out:
            same += 1
        for p, ex in out:
            tally[p] += 1
            examples.setdefault(p, f"{k}: {ex}")
    print(f"rollouts identical {same}/{len(set(G) & set(S))} (game {len(G)}, sim {len(S)})")
    for p, n in tally.most_common(30):
        print(f"{n:5d}  {p}  e.g. {examples[p][:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--engine", choices=["game", "sim"])
    ap.add_argument("--runs", dest="n", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--per-run", type=int, default=3)
    ap.add_argument("--diff", nargs=2)
    a = ap.parse_args()
    if a.diff:
        compare(*a.diff)
        return 0
    rc = play(a)
    print(summary(a.out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
