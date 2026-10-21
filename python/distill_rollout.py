"""Distils the policy into a small, fast rollout network (run search's rollout policy only).

Run search spends most of its time in rollouts, and a rollout game waits on the policy server
~65% of the time (the pass is launch-bound: kernel count, not width). A d256 net with two
layers replays in ~1.26 ms per call against the d512 1/2/1 policy's ~2.15 ms (bench_arch.py).

Data: rollout decisions recorded by RunPool's RollWorkers (ALPHASLAYER_ROLL_RECORD=path:rate;
one "kind <tab> n_legal <tab> probe encoding" per line). Targets: the teacher's policy at the
rollout's loop count, computed on the fly, so any teacher checkpoint can label the same states.
Loss: KL(teacher || student) over the legal candidates. Rollouts play greedily, so the number
that matters is top-1 agreement on held-out states (reported per decision kind).

    python distill_rollout.py --teacher unified_m4_m11.pt --train data/distill/train.tsv \
        --val data/distill/val.tsv --out rollout_student.pt
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time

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


def read_rows(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                rows.append((p[0], int(p[1]), p[2]))
                if limit and len(rows) >= limit:
                    break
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
        dec = [(k, {"__enc__": FT.decode_enc(b)}, [None] * n) for k, n, b in rows]
        b = FT.encode_batch(dec, vocab)
        b["n_legal"] = np.array([n for _, n, _ in rows], np.int64)
        b["kind"] = [k for k, _, _ in rows]
        return b
    return collate


def masked_kl(t_logits, s_logits, mask):
    """KL(teacher || student) per row over the legal candidates, and the teacher's probs."""
    neg = torch.finfo(torch.float32).min / 4
    t = t_logits.float().masked_fill(~mask, neg)
    s = s_logits.float().masked_fill(~mask, neg)
    lt, ls = F.log_softmax(t, -1), F.log_softmax(s, -1)
    pt = lt.exp()
    return torch.where(mask, pt * (lt - ls), torch.zeros_like(pt)).sum(-1), pt


def split(b, dev):
    meta = {"n_legal": b.pop("n_legal"), "kind": b.pop("kind")}
    return to_torch(b, dev), meta


@torch.no_grad()
def evaluate(teacher, student, loader, dev, loop, bf16):
    student.eval()
    agree, n, kl_sum = collections.Counter(), collections.Counter(), 0.0
    conf_agree, conf_n = collections.Counter(), collections.Counter()
    rows = 0
    for b in loader:
        bt, meta = split(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            tl = teacher(bt, loop=loop)["logits"]
            sl = student(bt, loop=1)["logits"]
        mask = bt["cand_mask"]
        kl, pt = masked_kl(tl, sl, mask)
        kl_sum += float(kl.sum())
        rows += len(meta["kind"])
        ta = tl.float().masked_fill(~mask, -1e30).argmax(-1).cpu().numpy()
        sa = sl.float().masked_fill(~mask, -1e30).argmax(-1).cpu().numpy()
        pmax = pt.max(-1).values.cpu().numpy()
        for k, nl, x, y, pm in zip(meta["kind"], meta["n_legal"], ta, sa, pmax):
            if nl < 2:
                continue
            n[k] += 1
            agree[k] += int(x == y)
            band = "teacher p>0.9" if pm > 0.9 else "teacher p<=0.9"
            conf_n[band] += 1
            conf_agree[band] += int(x == y)
    student.train()
    tot = sum(n.values())
    return {"top1": sum(agree.values()) / max(1, tot), "kl": kl_sum / max(1, rows), "rows": tot,
            "by_kind": {k: (agree[k] / n[k], n[k]) for k in sorted(n, key=lambda k: -n[k])},
            "by_conf": {k: (conf_agree[k] / conf_n[k], conf_n[k]) for k in conf_n}}


def fmt(m):
    kinds = ", ".join(f"{k} {a:.3f} ({c})" for k, (a, c) in m["by_kind"].items())
    conf = ", ".join(f"{k} {a:.3f} ({c})" for k, (a, c) in m["by_conf"].items())
    return f"top1 {m['top1']:.4f} kl {m['kl']:.4f} on {m['rows']} | {kinds} | {conf}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="rollout_student.pt")
    ap.add_argument("--init", default="", help="start from this student checkpoint")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--prelude", type=int, default=0)
    ap.add_argument("--core", type=int, default=1)
    ap.add_argument("--coda", type=int, default=1)
    ap.add_argument("--ff-mult", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--loop", type=int, default=1, help="the teacher's loop count (the rollout policy's)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=60000)
    ap.add_argument("--eval-every", type=int, default=1000)
    a = ap.parse_args()

    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    torch.manual_seed(0)
    vocab = FT.Vocab(json.load(open(os.path.join(HERE, "vocab_m1.json"))))
    teacher = load_net(a.teacher, dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    if a.init:
        student = load_net(a.init, dev).train()
    else:
        student = UnifiedNet(teacher.sizes, d=a.d, heads=a.heads, prelude=a.prelude, core=a.core,
                             coda=a.coda, ff_mult=a.ff_mult).to(dev).train()
    print(f"teacher {param_count(teacher) / 1e6:.1f}M {teacher.cfg}; student {param_count(student) / 1e6:.1f}M "
          f"{student.cfg}", flush=True)

    train = read_rows(a.train, a.limit or None)
    val = read_rows(a.val, a.val_limit or None)
    print(f"rows: train {len(train)}, val {len(val)}; kinds {collections.Counter(k for k, _, _ in train).most_common()}",
          flush=True)
    coll = make_collate(vocab)
    tl = DataLoader(Rows(train), batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=coll,
                    drop_last=True, persistent_workers=True, prefetch_factor=4)
    vl = DataLoader(Rows(val), batch_size=512, shuffle=False, num_workers=a.workers, collate_fn=coll)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.wd)
    total = int(a.epochs * len(tl))
    warm = min(500, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    m = evaluate(teacher, student, vl, dev, a.loop, True)
    print(f"step 0: val {fmt(m)}", flush=True)
    step, t0, run_loss = 0, time.time(), 0.0
    best = None
    while step < total:
        for b in tl:
            bt, _ = split(b, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tlg = teacher(bt, loop=a.loop)["logits"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                slg = student(bt, loop=1)["logits"]
            kl, _ = masked_kl(tlg, slg, bt["cand_mask"])
            loss = kl.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += float(loss.detach()) if step % 50 == 0 else 0.0
            if step % a.eval_every == 0 or step >= total:
                m = evaluate(teacher, student, vl, dev, a.loop, True)
                print(f"step {step}/{total} ({time.time() - t0:.0f}s, train kl {run_loss / max(1, a.eval_every // 50):.4f}): "
                      f"val {fmt(m)}", flush=True)
                run_loss = 0.0
                if best is None or m["top1"] > best:
                    best = m["top1"]
                    torch.save({"sizes": student.sizes, "cfg": student.cfg, "model": student.state_dict(),
                                "teacher": a.teacher, "val": m, "step": step}, a.out)
            if step >= total:
                break
    print(f"best val top1 {best:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
