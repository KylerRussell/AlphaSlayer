"""Group event-option mismatches from a replay OBS_DIFF_DUMP file by game option key and field.

usage: python3 sim/tools/evdiff.py dump.jsonl [KEY_SUBSTRING]
"""
import collections
import json
import sys

path = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else None
fields = collections.defaultdict(collections.Counter)
examples = {}
lists = collections.Counter()
for line in open(path):
    d = json.loads(line)
    if d["kind"] != "event":
        continue
    game, sim = d["game"], d["sim"]
    if len(game) != len(sim):
        lists[("len", tuple(o["key"] for o in game), tuple(o["key"] for o in sim))] += 1
        continue
    for g, s in zip(game, sim):
        for k in g:
            if g[k] != s.get(k):
                fields[g["key"]][k] += 1
                examples.setdefault((g["key"], k), (g[k], s.get(k)))

rows = sorted(fields.items(), key=lambda kv: -sum(kv[1].values()))
for key, c in rows:
    if want and want not in key:
        continue
    print(f"{sum(c.values()):5d} {key}: {dict(c)}")
    if want:
        for f in c:
            print(f"        {f}: game {examples[(key, f)][0]} sim {examples[(key, f)][1]}")
for (kind, g, s), n in lists.most_common(15):
    print(f"{n:5d} list length: game {list(g)} sim {list(s)}")
