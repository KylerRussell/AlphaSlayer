"""A learned value of a run state: what walking on from here is worth (run search's leaf).

A single walked rollout is too noisy to rank one decision's options (70-75% of its variance is
the path), but the path's outcome is a function of the state averaged over many runs, and that
expectation is learnable. Data: walked rollouts' map-step states (probe Spec.RecordPath; rows
written by RunSearcher.write_path), each labelled with how that rollout ended.

Heads (on the UnifiedNet trunk; the state is encoded like a travel decision with no options:
the deck by card/upgrade/enchant with counts, relics, potions, hp, gold, act, floor, the boss
and the map ahead):
  value_logit         -> P(beat the act boss)  (BCE on the rollout's boss win fraction, 0 if it
                         died before the boss)
  aux["act_clear"]    -> the search value       (BCE on the rollout's leaf value: P(win) after
                         the boss from the run critic, partial credit for a loss)

Validation is split by live-run seed (no run is in both). Reported: loss vs a baseline that
knows only (act, floor), and the PAIRED test that matters for search: across options of one
decision played in the same world, does V's difference on the state right after the option
predict the difference in how those rollouts ended?

    python train_value.py --train data/value/paths_train.tsv --out value_m11.pt [--init unified_m4_m11.pt]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.unified import features as FT
from alphaslayer.unified.collector import load_net
from alphaslayer.unified.net import UnifiedNet, param_count, to_torch

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("enc", "act", "floor", "left", "v", "won", "reached", "seed", "tid", "c", "world")


def read_rows(paths, limit=0):
    rows = []
    for path in paths:
        for line in open(path):
            p = line.rstrip("\n").split("\t")
            if len(p) != len(FIELDS):
                continue
            r = dict(zip(FIELDS, p))
            for k in ("act", "floor", "left", "reached", "tid", "world"):
                r[k] = int(r[k])
            r["v"], r["won"] = float(r["v"]), float(r["won"])
            r["file"] = path
            rows.append(r)
            if limit and len(rows) >= limit:
                return rows
    return rows


class Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collate(vocab):
    def collate(rows):
        b = FT.encode_batch([("travel", {"__enc__": FT.decode_enc(r["enc"])}, []) for r in rows], vocab)
        b["y_won"] = np.array([r["won"] for r in rows], np.float32)
        b["y_v"] = np.array([r["v"] for r in rows], np.float32)
        return b
    return collate


def heads(net, bt):
    out = net(bt, loop=1)
    return out["value_logit"].float(), out["aux"]["act_clear"].float()


def split(b, dev):
    y = {"won": torch.from_numpy(b.pop("y_won")).to(dev), "v": torch.from_numpy(b.pop("y_v")).to(dev)}
    return to_torch(b, dev), y


@torch.no_grad()
def predict(net, rows, vocab, dev, bs=512, workers=6):
    net.eval()
    dl = DataLoader(Rows(rows), batch_size=bs, shuffle=False, num_workers=workers, collate_fn=make_collate(vocab))
    pw, pv = [], []
    for b in dl:
        bt, _ = split(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lw, lv = heads(net, bt)
        pw.append(torch.sigmoid(lw).cpu().numpy()); pv.append(torch.sigmoid(lv).cpu().numpy())
    net.train()
    return np.concatenate(pw), np.concatenate(pv)


def bce(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def report(rows, pw, pv, base):
    """Losses vs the (act, floor) baseline, and the paired option test."""
    yw = np.array([r["won"] for r in rows]); yv = np.array([r["v"] for r in rows])
    bw = np.array([base["won"].get((r["act"], r["floor"]), base["won_all"]) for r in rows])
    bv = np.array([base["v"].get((r["act"], r["floor"]), base["v_all"]) for r in rows])
    out = {"bce_won": bce(pw, yw), "bce_won_base": bce(bw, yw), "bce_v": bce(pv, yv), "bce_v_base": bce(bv, yv),
           "r2_won": 1 - np.mean((pw - yw) ** 2) / max(1e-12, np.mean((bw - yw) ** 2)),
           "r2_v": 1 - np.mean((pv - yv) ** 2) / max(1e-12, np.mean((bv - yv) ** 2))}
    # paired: the first recorded state of each rollout (right after the option's room) for every
    # option of a decision in the same world; dV between options vs d(outcome)
    first = {}
    for i, r in enumerate(rows):
        key = (r["file"], r["seed"], r["tid"], r["world"], r["c"])
        if key not in first or r["left"] > rows[first[key]]["left"]:
            first[key] = i
    groups = collections.defaultdict(list)
    for (f, s, t, w, c), i in first.items():
        groups[(f, s, t, w)].append(i)
    dvw, dyw, dvv, dyv = [], [], [], []
    for idx in groups.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                dvw.append(pw[i] - pw[j]); dyw.append(yw[i] - yw[j])
                dvv.append(pv[i] - pv[j]); dyv.append(yv[i] - yv[j])
    def c(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 3 and x.std() > 0 and y.std() > 0 else float("nan")
    out.update(pairs=len(dvw), paired_corr_won=c(dvw, dyw), paired_corr_v=c(dvv, dyv),
               sign_agree_won=float(np.mean([np.sign(a) == np.sign(b) for a, b in zip(dvw, dyw) if b != 0])) if dvw else float("nan"))
    return out


def fmt(m):
    return (f"won: bce {m['bce_won']:.4f} (base {m['bce_won_base']:.4f}, R2 {m['r2_won']:+.3f}) | "
            f"v: bce {m['bce_v']:.5f} (base {m['bce_v_base']:.5f}, R2 {m['r2_v']:+.3f}) | paired over "
            f"{m['pairs']} option pairs: corr(dV, d outcome) won {m['paired_corr_won']:+.3f} "
            f"(sign agree {m['sign_agree_won']:.3f}), v {m['paired_corr_v']:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[], help="separately collected rows (other seeds)")
    ap.add_argument("--out", default="value_model.pt")
    ap.add_argument("--init", default="", help="start from this policy checkpoint (its trunk)")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--core", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    torch.manual_seed(0)
    vocab = FT.Vocab(json.load(open(os.path.join(HERE, "vocab_m1.json"))))
    rows = read_rows(a.train, a.limit)
    seeds = sorted({r["seed"] for r in rows})
    val_seeds = {s for s in seeds if (zlib.crc32(s.encode()) % 1000) / 1000 < a.val_frac}
    tr = [r for r in rows if r["seed"] not in val_seeds]
    va = [r for r in rows if r["seed"] in val_seeds]
    te = read_rows(a.test) if a.test else []
    print(f"rows: train {len(tr)} ({len(seeds) - len(val_seeds)} seeds), val {len(va)} ({len(val_seeds)} seeds), "
          f"test {len(te)}; boss win frac {np.mean([r['won'] for r in rows]):.3f}, v {np.mean([r['v'] for r in rows]):.4f}",
          flush=True)
    # the (act, floor) baseline, from train
    acc = collections.defaultdict(list)
    for r in tr:
        acc[(r["act"], r["floor"])].append((r["won"], r["v"]))
    base = {"won": {k: float(np.mean([x[0] for x in v])) for k, v in acc.items()},
            "v": {k: float(np.mean([x[1] for x in v])) for k, v in acc.items()},
            "won_all": float(np.mean([r["won"] for r in tr])), "v_all": float(np.mean([r["v"] for r in tr]))}

    if a.init:
        net = load_net(a.init, dev).train()
    else:
        ck = torch.load(os.path.join(HERE, "unified_m4_m11.pt"), map_location="cpu", weights_only=False)
        net = UnifiedNet(ck["sizes"], d=a.d, heads=4, prelude=0, core=a.core, coda=1, ff_mult=2).to(dev).train()
    print(f"model {param_count(net) / 1e6:.1f}M {net.cfg}", flush=True)
    dl = DataLoader(Rows(tr), batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=make_collate(vocab),
                    drop_last=True, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    total = int(a.epochs * len(dl))
    warm = min(300, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    pw, pv = predict(net, va, vocab, dev)
    print("step 0: val " + fmt(report(va, pw, pv, base)), flush=True)
    step, t0, best = 0, time.time(), None
    while step < total:
        for b in dl:
            bt, y = split(b, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lw, lv = heads(net, bt)
            loss = (F.binary_cross_entropy_with_logits(lw, y["won"])
                    + F.binary_cross_entropy_with_logits(lv, y["v"]) * 10.0)   # v is ~10x smaller
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % a.eval_every == 0 or step >= total:
                pw, pv = predict(net, va, vocab, dev)
                m = report(va, pw, pv, base)
                print(f"step {step}/{total} ({time.time() - t0:.0f}s, loss {float(loss):.4f}): val " + fmt(m), flush=True)
                score = m["bce_won"] + 10 * m["bce_v"]
                if best is None or score < best:
                    best = score
                    torch.save({"sizes": net.sizes, "cfg": net.cfg, "model": net.state_dict(), "val": m, "step": step,
                                "base": base, "heads": {"won": "value_logit", "v": "aux.act_clear"}}, a.out)
            if step >= total:
                break
    ck = torch.load(a.out, map_location=dev, weights_only=False)
    net.load_state_dict(ck["model"])
    print(f"best (step {ck['step']}): val " + fmt(ck["val"]), flush=True)
    if te:
        pw, pv = predict(net, te, vocab, dev)
        print("test (other seeds, collected separately): " + fmt(report(te, pw, pv, base)), flush=True)


if __name__ == "__main__":
    main()
