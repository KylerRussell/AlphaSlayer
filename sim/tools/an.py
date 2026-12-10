"""Summarise a replay output: matches, then first divergences grouped by kind/field with examples.
usage: python3 an.py replay_out.jsonl [N examples]"""
import json, sys
from collections import Counter, defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
nex = int(sys.argv[2]) if len(sys.argv) > 2 else 2
st = Counter(r["status"] for r in rows)
print(f"runs {len(rows)}: " + ", ".join(f"{k} {v}" for k, v in st.most_common()))
steps = sum(r["step"] for r in rows); tot = sum(r["total"] for r in rows)
print(f"decisions replayed before the first mismatch: {steps}/{tot} ({100 * steps / max(1, tot):.0f}%)")
g = defaultdict(list)
for r in rows:
    if r["status"] == "match":
        continue
    key = r["status"] + " | " + (f"{r.get('kind')}/{r.get('field')}" if "field" in r else (r.get("error", "")[:90] + " @ " + (r.get("where") or "")[:80]))
    g[key].append(r)
for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
    print(f"\n[{len(v)}] {k}")
    for r in v[:nex]:
        print(f"    {r['seed']} {r['ch']} step {r['step']}/{r['total']} at '{r.get('at','')}' last '{r.get('last','')}'")
        if "expected" in r:
            print(f"      game {str(r['expected'])[:220]}\n      sim  {str(r.get('got'))[:220]}")
