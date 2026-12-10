"""Check SimServe against recorded probe runs: SimServe plays each recorded run (same seed and character) while this
script answers every decision with the recorded choice, and compares the decision's kind, observation and legal list
with the recording, step by step. A run stops at its first kind mismatch (the runs have parted).

usage: python3 sim/tools/simserve_check.py runs.jsonl [--runs N] [--show N]
"""
import argparse
import collections
import json
import os
import socket
import subprocess
import sys

SKIP = {"display", "draw_order", "discard_order"}     # recorder-only keys
HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "..", "simserve", "bin", "Release", "net9.0", "SimServe.dll")


def diff(e, g, path, out):
    if isinstance(e, dict) and isinstance(g, dict):
        for k in set(e) | set(g):
            if k in SKIP:
                continue
            if k not in e or k not in g:
                out.append((f"{path}.{k}", "missing in sim" if k in e else "extra in sim"))
            else:
                diff(e[k], g[k], f"{path}.{k}", out)
    elif isinstance(e, list) and isinstance(g, list):
        if len(e) != len(g):
            out.append((f"{path}[].len", f"{len(e)} vs {len(g)}"))
        for x, y in zip(e, g):
            diff(x, y, f"{path}[]", out)
    elif e != g and not (isinstance(e, (int, float)) and isinstance(g, (int, float)) and float(e) == float(g)):
        out.append((path, f"game {json.dumps(e)[:80]} sim {json.dumps(g)[:80]}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--runs", dest="n", type=int, default=0)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--asc", type=int, default=0)
    ap.add_argument("--search", default="", help="also run fight search in these rooms (e.g. Monster,Elite,Boss): "
                    "prior/roll/eval are answered (uniform prior, first legal roll, leaf value from hp) and the live "
                    "run must still match the recording")
    ap.add_argument("--enc", action="store_true", help="also check SimServe's --probe-encode bytes against the "
                    "trainer's Python encoder (run with python/.venv7)")
    a = ap.parse_args()
    FT = vocab = None
    if a.enc:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
        from alphaslayer.unified import features as FT
        vocab = FT.Vocab(json.load(open(os.path.join(HERE, "..", "..", "python", "vocab_m1.json"))))
    recs = [json.loads(l) for l in open(a.runs)]
    if a.n:
        recs = recs[:a.n]

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    env = dict(os.environ, DOTNET_ROLL_FORWARD="Major")
    proc = subprocess.Popen(["dotnet", SERVE, f"--probe-port={port}", "--probe-run-queue",
                             f"--probe-ascension={a.asc}"] + (["--probe-encode"] if a.enc else [])
                            + ([f"--probe-search={a.search}", "--probe-search-mode=turn"] if a.search else []), env=env)
    conn, _ = srv.accept()
    f = conn.makefile("rwb")

    def recv():
        line = f.readline()
        return json.loads(line) if line else None

    def send(o):
        f.write(json.dumps(o).encode() + b"\n")
        f.flush()

    tally = collections.Counter()
    examples = {}
    steps = clean = 0
    runs_clean = 0
    kinds = collections.Counter()
    search = collections.Counter()
    hello = recv()
    assert hello["t"] == "hello", hello
    for ri, rec in enumerate(recs):
        m = recv()
        assert m["t"] == "next_run", m
        send({"run": ri, "seed": rec["seed"], "character": rec["character"], "search": bool(a.search)})
        st = rec["steps"]
        cur = 0
        parted = None
        run_ok = True
        while True:
            m = recv()
            if m is None:
                print("simserve closed the connection", file=sys.stderr)
                return 1
            if m["t"] in ("fight_end",):
                continue
            if m["t"] == "prior":
                search["prior"] += 1
                send({"p": [1.0 / len(m["legal"])] * len(m["legal"])})
                continue
            if m["t"] == "roll":
                search["roll"] += 1
                send({"a": 0})
                continue
            if m["t"] == "eval":
                search["eval"] += 1
                for lf in m["leaves"]:
                    search["leaf_" + ("obs" if "obs" in lf else lf.get("end", "?").split(":")[0])] += 1
                    if "end" in lf and lf["end"].startswith("error"):
                        search[lf["end"]] += 1
                send({"v": [lf["hp"] / max(1, lf["max_hp"]) for lf in m["leaves"]]})
                continue
            if m["t"] == "terminal":
                if cur < len(st) and parted is None:
                    parted = f"sim ended at step {cur}/{len(st)} ({m['outcome']})"
                break
            assert m["t"] == "decision", m
            if "q" in m:
                search["q"] += 1
                assert len(m["q"]) == len(m["legal"]), (len(m["q"]), len(m["legal"]))
            if parted is not None or cur >= len(st):
                if parted is None:
                    parted = f"extra sim decision {m['kind']} after the recording"
                send({"a": 0})
                continue
            s = st[cur]
            if s["kind"] != m["kind"]:
                parted = f"step {cur}: game {s['kind']} sim {m['kind']}"
                send({"a": 0})
                continue
            if a.enc:
                FT.verify_enc(m["kind"], m["obs"], m["legal"], vocab, FT.decode_enc(m["enc"]))
            out = []
            diff(s["obs"], m["obs"], m["kind"], out)
            diff(s["legal"], m["legal"], "legal." + m["kind"], out)
            steps += 1
            kinds[m["kind"]] += 1
            if not out:
                clean += 1
            else:
                run_ok = False
                for p, ex in out:
                    tally[p] += 1
                    examples.setdefault(p, f"{rec['seed']} step {cur}: {ex}")
            send({"a": s["a"]})
            cur += 1
        if parted:
            tally["PARTED"] += 1
            examples.setdefault("PARTED", f"{rec['seed']}: {parted}")
            if a.show:
                print(f"{rec['seed']}: {parted}")
            run_ok = False
        runs_clean += run_ok
    m = recv()
    send({"quit": True})
    proc.wait(timeout=30)
    print(f"runs {len(recs)}, clean {runs_clean}; steps {clean}/{steps} identical; kinds {dict(kinds)}")
    if search:
        print("search:", dict(search))
    if a.enc:
        print(f"encoder: {FT.VERIFY_STATS['checked']} checked, {FT.VERIFY_STATS['mismatched']} mismatched",
              FT.VERIFY_STATS["examples"][:2])
    for p, n in tally.most_common(30):
        print(f"{n:7d}  {p}  e.g. {examples[p][:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
