"""Online refit of run search's learned leaf V (train_value.py) as the policy changes.

V(s) = P(beat this act's boss | run state s, the current policy plays on). Run search walks
each option a few floors (--run-floors) and values the state it stops in with V, so V has to
track the policy it is the value of. Every iteration adds two kinds of rows and refits V on a
window of recent iterations:

  rollout rows (TD): the map-step states a floor-horizon rollout passed through before it
      stopped, each with that rollout's leaf value: V(the state it stopped in) as valued when
      it was played, or its outcome if it reached the boss (won fraction) or died (0) first.
      This is the greedy rollout policy's own value, n-step bootstrapped; outcomes near the
      boss ground it and the refit carries them back a few floors per iteration.
  live rows (MC): every live travel decision with whether that run went on to beat the act's
      boss. The sampling policy, not the greedy one, but a real outcome at every distance from
      the boss, so V cannot drift on bootstrapping alone.

Before an iteration's rows join the window, V is scored on them (it has never seen them):
cross-entropy vs a baseline that knows only (act, floor), per row kind. That is the held-out
check that V still knows something about the current policy.

Rows are stored compactly (probe encodings as raw bytes, live observations pickled and
zlib-compressed); a rollout row reservoir caps memory per iteration.
"""
from __future__ import annotations

import base64
import collections
import pickle
import random
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from alphaslayer.unified import features as FT
from alphaslayer.unified.net import to_torch

_CANDS = ("cand_ids", "cand_f", "cand_ref", "cand_list_cards", "cand_list_toks")

# heads=True (the whole-run leaf, RunSearcher v_dmg / v_future): the value model's heads as
# A = P(beat this act's boss), D = share of the act boss's hp removed (1 if beaten), T1 / T2 =
# P(clear the next act / the one after, from this state). D and T reuse aux heads of the policy
# trunk value_ft.pt was fine-tuned from (they meant other things there: fight_hp_loss was even an
# MSE regression). At the trunk's lr (2e-6) they never moved in M13's first 20 iterations (loss
# flat, held-out R2 <= 0), so their output layers restart at the base rate (reinit_heads) and
# train at their own lr (head_lr); the search uses a head only while its held-out R2 > 0.02 (gates).
HEADS = {"A": None, "D": "fight_hp_loss", "T1": "act_clear", "T2": "reach_act3"}
HEADS_V = 2                                    # state() version: 2 = reinit + head lr + gates
_PRIOR = {"D": 0.6, "T1": 0.2, "T2": 0.07}     # base rates (M13 it1-20 held-out label means)
_GATE_ROWS = {"D": "end", "T1": "mc", "T2": "mc"}   # the held-out rows each head's gate reads


def head_logits(out) -> dict:
    return {k: (out["value_logit"] if a is None else out["aux"][a]) for k, a in HEADS.items()}


_NO = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)       # extra targets (D, T1, T2) and their masks: none


class ValueRefit:
    def __init__(self, net, vocab, dev, window=6, steps=100, batch=256, lr=2e-6, wd=0.05,
                 max_roll_rows=12000, mc_weight=1.0, seed=0, heads=False, head_lr=3e-4):
        self.net, self.vocab, self.dev = net, vocab, dev
        self.heads = heads
        self.iters = 0                                  # iterations refit (saved: resume)
        self.r2 = {}                                    # extra head -> latest held-out R2 (gates)
        self.window, self.steps, self.batch = window, steps, batch
        self.max_roll_rows, self.mc_weight = max_roll_rows, mc_weight
        hp = [p for k in HEADS.values() if k for p in net.aux[k].parameters()] if heads else []
        ids = {id(p) for p in hp}
        groups = [{"params": [p for p in net.parameters() if id(p) not in ids], "lr": lr}]
        if hp:
            groups.append({"params": hp, "lr": head_lr})
        self.opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
        self.buf = collections.deque(maxlen=window)    # per iteration: list of rows
        self.cur = []                                   # this iteration's rollout rows (reservoir)
        self.cur_seen = 0
        self.rng = random.Random(seed)
        self.stats = collections.Counter()

    @torch.no_grad()
    def reinit_heads(self):
        """D / T1 / T2 output layers to the base rate (weight 0, bias logit(prior)); their hidden
        layers keep the trunk features they had."""
        for k, a in HEADS.items():
            if a:
                last = self.net.aux[a][-1]
                last.weight.zero_()
                last.bias.fill_(float(np.log(_PRIOR[k] / (1 - _PRIOR[k]))))

    def gates(self) -> dict:
        """extra head -> usable by the search (its latest held-out R2 > 0.02: a head at chance
        must not switch on by luck)."""
        return {k: self.r2.get(k, -1.0) > 0.02 for k in _GATE_ROWS}

    # ---- rows -----------------------------------------------------------------------------
    def add_rollout(self, rep: dict, values: list):
        """A finished floor-horizon rollout: its map-step states before the one it stopped in
        (that one is the leaf itself), or all of them if the boss or a death ended it."""
        path = [p for p in (rep.get("path") or []) if p.get("enc")]
        if rep.get("floors_done"):
            path = path[:-1]
        if not path:
            return
        y = float(np.mean(values)) if values else 0.0
        kind = "td" if rep.get("floors_done") else "end"
        extra = _NO
        if self.heads:
            y, extra = self._head_targets(rep, path)
            if y is None:
                return
        for p in path:
            row = ("roll", base64.b64decode(p["enc"]), int(p["act"]), int(p["floor"]), y, kind, extra)
            self.cur_seen += 1
            if len(self.cur) < self.max_roll_rows:
                self.cur.append(row)
            else:
                j = self.rng.randrange(self.cur_seen)
                if j < self.max_roll_rows:
                    self.cur[j] = row

    def _head_targets(self, rep: dict, path: list):
        """(A target, (D, T1, T2, masks)) for a rollout's rows: bootstrapped from every head on
        the state it stopped in; at the boss, A = won share, D = mean(1 if won else hp share
        removed), T = 0 only if every playout lost (after a win the future is unknown: masked);
        a death before the boss is 0 everywhere. T2 exists from act 1 (index 0) only, T1 to act 2."""
        act = int(path[-1]["act"])
        m1, m2 = float(act <= 1), float(act == 0)
        if rep.get("floors_done"):
            h = rep.get("_heads_end")
            if not h:
                return None, None
            # D / T are not bootstrapped (masked): a head fit to its own guesses stays where it
            # started; they learn from real outcomes only (boss rows, live rows)
            return h["A"], (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if rep.get("reached_boss"):
            hp = rep.get("boss_hp") or []
            if not hp:
                return None, None
            dmg = rep.get("boss_dmg") or [0.0] * len(hp)
            won = float(np.mean([x > 0 for x in hp]))
            d = float(np.mean([1.0 if x > 0 else float(g) for x, g in zip(hp, dmg)]))
            lost_all = float(won == 0)
            return won, (d, 0.0, 0.0, 1.0, m1 * lost_all, m2 * lost_all)
        return 0.0, (0.0, 0.0, 0.0, 1.0, m1, m2)

    def live_rows(self, steps) -> list:
        """Every live travel decision with a known act outcome: (act cleared or not)."""
        rows = []
        for s in steps:
            if s.kind != "travel" or s.act_clear < 0:
                continue
            b64 = getattr(s.enc, "b64", None) if s.enc is not None else None
            # T1 / T2: the next act cleared / the one after (act index 0: act 2 = reach_act3,
            # act 3 = won; index 1: act 3 = won); D unknown live (masked)
            t1 = float(s.reach_act3 if s.act == 0 else s.won)
            t2 = float(s.won)
            extra = (0.0, t1, t2, 0.0, float(s.act <= 1 and t1 >= 0), float(s.act == 0 and t2 >= 0)) if self.heads else _NO
            if b64 is not None:
                rows.append(("roll", base64.b64decode(b64), int(s.act), int(s.floor), float(s.act_clear), "mc", extra))
            elif s.obs is not None:
                obs = {k: v for k, v in s.obs.items() if k != "__enc__"}
                rows.append(("obs", zlib.compress(pickle.dumps(obs), 3), int(s.act), int(s.floor),
                             float(s.act_clear), "mc", extra))
        return rows

    def _decs(self, rows):
        out = []
        for r in rows:
            if r[0] == "roll":
                d = FT.decode_enc(base64.b64encode(r[1]).decode())
                for f in _CANDS:                        # the state alone, as a path row encodes it
                    setattr(d, f, [])
                out.append(("travel", {"__enc__": d}, []))
            else:
                out.append(("travel", pickle.loads(zlib.decompress(r[1])), []))
        return out

    def _batch(self, rows):
        b = to_torch(FT.encode_batch(self._decs(rows), self.vocab), self.dev)
        y = torch.tensor([r[4] for r in rows], dtype=torch.float32, device=self.dev)
        w = torch.tensor([self.mc_weight if r[5] == "mc" else 1.0 for r in rows], dtype=torch.float32,
                         device=self.dev)
        ex = torch.tensor([r[6] for r in rows], dtype=torch.float32, device=self.dev)   # (B, 6)
        return b, y, w, ex

    @torch.no_grad()
    def _predict(self, rows, bs=512):
        self.net.eval()
        out = []
        for i in range(0, len(rows), bs):
            b = self._batch(rows[i:i + bs])[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hl = head_logits(self.net(b, loop=1))
            out.append(np.stack([torch.sigmoid(hl[k].float()).cpu().numpy() for k in HEADS], 1))
        return np.concatenate(out) if out else np.zeros((0, len(HEADS)))

    # ---- one iteration ----------------------------------------------------------------------
    def end_iteration(self, steps) -> str:
        """Score V on this iteration's rows (held out), add them to the window, refit."""
        self.iters += 1
        new = self.cur + self.live_rows(steps)
        line = f"vfit | rows: rollout {len(self.cur)} of {self.cur_seen}, live {len(new) - len(self.cur)}"
        self.cur, self.cur_seen = [], 0
        if new:
            line += " | held out " + self._score(new)
            self.buf.append(new)
        rows = [r for it in self.buf for r in it]
        if len(rows) >= self.batch and self.steps > 0:
            self.net.train()
            tot = 0.0
            for _ in range(self.steps):
                b, y, w, ex = self._batch(self.rng.sample(rows, self.batch))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hl = head_logits(self.net(b, loop=1))
                loss = (F.binary_cross_entropy_with_logits(hl["A"].float(), y, reduction="none") * w).sum() / w.sum()
                if self.heads:
                    # D, T1, T2: masked to the rows that have a label for them
                    for j, k in enumerate(("D", "T1", "T2")):
                        m = ex[:, 3 + j] * w
                        if m.sum() > 0:
                            loss = loss + (F.binary_cross_entropy_with_logits(
                                hl[k].float(), ex[:, j], reduction="none") * m).sum() / m.sum()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                tot += float(loss.detach())
            self.net.eval()
            line += f" | fit {self.steps} steps on {len(rows)} rows, loss {tot / self.steps:.4f}"
        return line

    def _score(self, rows, cap=4000) -> str:
        if len(rows) > cap:
            rows = self.rng.sample(rows, cap)
        ph = self._predict(rows)
        p = ph[:, 0]
        # the (act, floor) baseline from the window (this iteration excluded); fall back to its own mean
        acc = collections.defaultdict(list)
        for it in self.buf:
            for r in it:
                acc[(r[2], r[3], r[5] == "mc")].append(r[4])
        parts = []
        for kind in ("td", "end", "mc"):
            idx = [i for i, r in enumerate(rows) if r[5] == kind]
            if len(idx) < 20:
                continue
            y = np.array([rows[i][4] for i in idx])
            pk = np.clip(p[idx], 1e-6, 1 - 1e-6)
            mean = float(y.mean())
            base = np.array([np.mean(acc[(rows[i][2], rows[i][3], kind == "mc")])
                             if acc.get((rows[i][2], rows[i][3], kind == "mc")) else mean for i in idx])
            base = np.clip(base, 1e-6, 1 - 1e-6)
            ce = float(np.mean(-(y * np.log(pk) + (1 - y) * np.log(1 - pk))))
            cb = float(np.mean(-(y * np.log(base) + (1 - y) * np.log(1 - base))))
            r2 = 1 - np.mean((pk - y) ** 2) / max(1e-12, np.mean((base - y) ** 2))
            parts.append(f"{kind} n {len(idx)} ce {ce:.4f} (base {cb:.4f}) R2 {r2:+.3f}")
        if self.heads:
            # the extra heads, each on the held-out rows labelled for it: R2 against the per-act
            # label mean of the window (this iteration excluded; else this sample's mean). The
            # in-sample (act, floor) mean used before was near-exact on small groups (R2 -1e9)
            r2s = {}
            for j, k in enumerate(("D", "T1", "T2")):
                for kind in ("end", "mc"):
                    idx = [i for i, r in enumerate(rows) if r[5] == kind and r[6][3 + j] > 0]
                    if len(idx) < 20:
                        continue
                    y = np.array([rows[i][6][j] for i in idx]); pk = ph[idx, 1 + j]
                    g = collections.defaultdict(list)
                    for it in self.buf:
                        for r in it:
                            if r[5] == kind and r[6][3 + j] > 0:
                                g[r[2]].append(r[6][j])
                    base = np.array([np.mean(g[rows[i][2]]) if g.get(rows[i][2]) else y.mean() for i in idx])
                    r2 = 1 - np.mean((pk - y) ** 2) / max(1e-12, np.mean((base - y) ** 2))
                    if kind == _GATE_ROWS[k]:
                        r2s[k] = float(r2)
                    parts.append(f"{k}/{kind} n {len(idx)} mean {y.mean():.3f} pred {pk.mean():.3f} R2 {r2:+.3f}")
            self.r2 = r2s
        return ", ".join(parts) or "-"

    def state(self) -> dict:
        return {"model": self.net.state_dict(), "sizes": self.net.sizes, "cfg": self.net.cfg,
                "opt": self.opt.state_dict(), "iters": self.iters, "heads": self.heads,
                "heads_v": HEADS_V if self.heads else 0, "r2": self.r2}
