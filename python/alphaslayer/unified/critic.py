"""A small run critic: P(win | state) from a handful of run features, refit every iteration.

Why not the network's value head: a run's ~360 states are near duplicates, so a head on the
18.5M-parameter trunk memorises runs. Out of sample it scored -0.17 Brier skill, and fresh MLP
heads on frozen trunk features stayed negative even with 1,440 training runs. A logistic model
on act, floor, the 24 context features, the character and the act boss (per act) scored +0.11
on win overall and +0.29 within act 3 on held-out iterations. The act boss decides most of
it: act-3 runs facing the beatable boss won 45%, the other two 2-3% (python/offline_critic.py,
long2 rollouts).

Used as the RUN POTENTIAL (phi_run = P(win)), which with V = 0 in the TD errors is exactly
actor-critic with this critic (ppo.py module docstring). Fights keep the multiplicative
potential P(win this fight) * phi_run, with phi_run evaluated on the run state "if the fight
ended now" (fight_run_state).

Leakage: the potentials of an iteration's steps are computed BEFORE that iteration's
outcomes join the replay. A critic fit on a run's own outcome would grade the run against
itself and zero its advantages.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def carry_into_fights(v: np.ndarray, is_combat: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Within a fight, the run potential is frozen at its value on ENTERING the fight (the last
    run decision before it, in the same run); the fight head carries the in-fight dynamics.

    Evaluating the critic on in-fight states made TD credit chase its incidental within-fight
    features (energy left, block, turn): on long2 rollouts the combat gradient became very
    consistent (0.61) but pointed AWAY from the hand-potential direction (cosine -0.28).
    A fight's HP cost still lands, at the transition to the post-fight run state.
    """
    out = v.astype(np.float64).copy()
    last = None
    prev_run = None
    for i in range(len(v)):
        if run[i] != prev_run:
            last, prev_run = None, run[i]
        if is_combat[i]:
            if last is not None:
                out[i] = last
        else:
            last = out[i]
    return out


# Columns of RunCritic.features' dense block that a fight changes and the run keeps afterwards:
# hp (symlog), max hp (symlog), hp fraction, potion count. Offsets: 3 act + 1 floor, then ctx_f.
_PERSIST = [4 + 0, 4 + 1, 4 + 2, 4 + 17]


def fight_run_state(dense: np.ndarray, key: np.ndarray, is_combat: np.ndarray, run: np.ndarray):
    """For fight rows: the run state "if this fight ended now" = the features of the run
    decision that ENTERED the fight, with the current hp, max hp and potion count.

    The critic then prices a fight's HP and potion spending at every action (dense in-fight
    credit, as the hand potential gave), at the scale of the post-fight run value (so the
    boundary is continuous and dragging a fight out earns nothing), while in-fight features
    the run does not keep (energy, block, turn) cannot be chased. Evaluated raw on fight
    states, the critic made the combat gradient point away from the hand-potential direction
    (cosine -0.28 on long2 rollouts).
    """
    d, k = dense.copy(), key.copy()
    last = None
    prev_run = None
    for i in range(len(d)):
        if run[i] != prev_run:
            last, prev_run = None, run[i]
        if is_combat[i]:
            if last is not None:
                cur = d[i, _PERSIST].copy()
                d[i] = dense[last]
                d[i, _PERSIST] = cur
                k[i] = key[last]
        else:
            last = i
    return d, k


class RunCritic:
    def __init__(self, n_boss: int = 256, n_char: int = 8, window: int = 20, l2: float = 1e-3,
                 combat_keep: float = 0.15, seed: int = 0):
        self.n_boss, self.n_char = n_boss, n_char
        self.window, self.l2, self.combat_keep = window, l2, combat_keep
        self.rng = np.random.default_rng(seed)
        self.buf: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []   # (dense, boss_key, y)
        self.w = None
        self.mu = self.sd = None

    # ---- features ---------------------------------------------------------------------------

    def features(self, ctx_ids: np.ndarray, ctx_f: np.ndarray, act: np.ndarray, floor: np.ndarray):
        """dense (N, D) and a boss-x-act key (N,) into one weight table."""
        act = np.clip(act.astype(np.int64), 0, 2)
        char = np.clip(ctx_ids[:, 1].astype(np.int64), 0, self.n_char - 1)
        boss = np.clip(ctx_ids[:, 3].astype(np.int64), 0, self.n_boss - 1)
        dense = np.concatenate([np.eye(3, dtype=np.float32)[act],
                                (floor.astype(np.float32) / 50.0)[:, None],
                                ctx_f.astype(np.float32),
                                np.eye(self.n_char, dtype=np.float32)[char]], 1)
        return dense, boss * 3 + act

    # ---- fit / predict ---------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.w is not None

    def add(self, dense, key, y, is_combat):
        """One iteration's steps; combat rows thinned (they are ~80% of steps and near-repeats)."""
        keep = (~is_combat) | (self.rng.random(len(y)) < self.combat_keep)
        self.buf.append((dense[keep], key[keep], y[keep].astype(np.float32)))
        self.buf = self.buf[-self.window:]

    def fit(self, iters: int = 200):
        X = np.concatenate([b[0] for b in self.buf])
        K = np.concatenate([b[1] for b in self.buf])
        y = np.concatenate([b[2] for b in self.buf])
        if y.min() == y.max():
            return          # one outcome class only: nothing to learn yet
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.as_tensor((X - self.mu) / self.sd)
        Kt = torch.as_tensor(K)
        yt = torch.as_tensor(y)
        w = torch.zeros(X.shape[1], requires_grad=True)
        wb = torch.zeros(self.n_boss * 3, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        if self.w is not None:                      # warm start
            with torch.no_grad():
                w.copy_(self.w[0]); wb.copy_(self.w[1]); b.copy_(self.w[2])
        opt = torch.optim.LBFGS([w, wb, b], max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Xt @ w + wb[Kt] + b
            loss = (F.binary_cross_entropy_with_logits(z, yt)
                    + self.l2 * ((w * w).sum() + (wb * wb).sum()))
            loss.backward()
            return loss
        opt.step(closure)
        self.w = (w.detach(), wb.detach(), b.detach())

    @torch.no_grad()
    def predict(self, dense, key) -> np.ndarray:
        w, wb, b = self.w
        z = torch.as_tensor((dense - self.mu) / self.sd) @ w + wb[torch.as_tensor(key)] + b
        return torch.sigmoid(z).numpy()


def fight_features(a: dict, rows: np.ndarray | None = None):
    """Dense fight features from DS.pack arrays: hp%, symlog hp, block, energy, incoming/hp,
    unblocked incoming/hp, turn, alive enemies, potions (ctx_f) + enemy hp% (mean), enemy hp
    (symlog sum) and enemy block (mean) over the side-1 entities, + hp% - enemy hp%."""
    ctx = a["ctx_f"] if rows is None else a["ctx_f"][rows]
    off = np.r_[a["off_ent"], len(a["ent_ids"])]
    lo, hi = (off[:-1], off[1:]) if rows is None else (off[rows], off[rows + 1])
    enemy = (a["ent_ids"][:, 2] == 1).astype(np.float64)

    def seg(v):
        cs = np.r_[0.0, np.cumsum(v * enemy)]
        return cs[hi] - cs[lo]
    n = np.maximum(seg(np.ones(len(enemy))), 1.0)
    ehp = seg(a["ent_f"][:, 2]) / n
    dense = np.c_[ctx[:, [2, 0, 3, 4, 21, 20, 10, 22, 17]], ehp, seg(a["ent_f"][:, 0]),
                  seg(a["ent_f"][:, 3]) / n, ctx[:, 2] - ehp]
    return dense.astype(np.float32)


def fight_features_batch(b: dict):
    """fight_features on encode_batch's padded arrays (the search's leaves): the same columns."""
    ctx = b["ctx_f"].astype(np.float64)
    enemy = ((b["ent_ids"][:, :, 2] == 1) & b["ent_mask"]).astype(np.float64)
    n = np.maximum(enemy.sum(1), 1.0)
    ef = b["ent_f"].astype(np.float64)
    ehp = (ef[:, :, 2] * enemy).sum(1) / n
    dense = np.c_[ctx[:, [2, 0, 3, 4, 21, 20, 10, 22, 17]], ehp, (ef[:, :, 0] * enemy).sum(1),
                  (ef[:, :, 3] * enemy).sum(1) / n, ctx[:, 2] - ehp]
    return dense.astype(np.float32)


BOSS_ROOM_IX = 4      # ctx_ids[:, 2] (room index + 1) of a Boss room: 7741/7741 boss-fight rows in d2/it0003


# FightCritic --fight-critic-signs presets over fight_features' 13 columns
# (hp%, hp, block, energy, incoming/hp, unblocked/hp, turn, alive enemies, potions, enemy hp%, enemy hp,
#  enemy block, hp% - enemy hp%).  "decision" (2026-10-23, option B): the free critic's weights are
# between-fight correlations (potions +0.38/SD at act-1 bosses, alive enemies +1.6-2.2/SD in hallways), wrong
# for comparing moves within a fight; drop the confounded columns, force the rest to their causal sign.
_N = float("nan")
FIGHT_SIGNS = {"free": None,
               "decision": [1, 1, 1, _N, _N, -1, _N, -1, _N, -1, -1, -1, 1]}


class FightCritic:
    """P(win this fight | state) for the fight term of the potential, instead of the network's
    fight-win head (2026-10-22, logs/m14_diag_r4/fw_an.py). The head memorises fights (~40 near-
    duplicate steps share one label): within a boss fight 51-72% of its steps sit below 0.01 or
    above 0.99, and its held-out log-loss at act-2 bosses is 1.0-1.4 against a 0.61 base rate, so
    within-fight TD lands a boss fight's credit on its last few choices. A logistic model on a
    dozen fight features scored 0.44-0.49 there (early/mid/late), and spread act-1 boss credit
    (10% on the last 3 choices vs 21%).

    One weight vector per (boss fight?, act) group, an intercept per boss (or per group off
    boss fights), each fight weighted 1 in total (its steps share 1/len), L2 = l2 / fights in the
    replay (0.15 / ~1,400 fights = 1e-4 was best held-out on dump2's fights). Refit every
    iteration on a replay window; potentials are predicted BEFORE an iteration joins it."""

    def __init__(self, n_boss: int = 256, window: int = 10, l2: float = 0.15, hall_keep: float = 0.25,
                 seed: int = 0, signs=None):
        self.n_boss, self.window, self.l2, self.hall_keep = n_boss, window, l2, hall_keep
        self.rng = np.random.default_rng(seed)
        self.buf: list = []
        self.w = None
        self.raw = None
        self.mu = self.sd = None
        self.signs = None if signs is None else np.asarray(signs, dtype=np.float32)

    def _eff(self, W):
        """Weights as used: per feature column, signs 0 = free, +1 / -1 = forced >= 0 / <= 0 (softplus),
        nan = dropped (0).  signs None = all free (the original critic)."""
        s = getattr(self, "signs", None)
        if s is None:
            return W
        st = torch.as_tensor(np.nan_to_num(s, nan=0.0))
        drop = torch.as_tensor(np.isnan(s))
        free = (st == 0) & ~drop
        return torch.where(free, W, torch.where(drop, torch.zeros_like(W), st * F.softplus(W)))

    def keys(self, ctx_ids, act, boss):
        g = np.clip(act.astype(np.int64), 0, 2) + 3 * boss.astype(np.int64)        # 6 groups
        b = np.where(boss, 6 + np.clip(ctx_ids[:, 3].astype(np.int64), 0, self.n_boss - 1), g)
        return g, b

    @property
    def ready(self) -> bool:
        return self.w is not None

    def add(self, dense, ctx_ids, act, boss, fight_id, y):
        """One iteration's combat rows; fight_id groups a fight's rows (for the 1/len weight)."""
        _, inv, cnt = np.unique(fight_id, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        keep = boss | (self.rng.random(len(y)) < self.hall_keep)
        w = np.where(boss, w, w / self.hall_keep)
        keep &= y >= 0
        g, b = self.keys(ctx_ids, act, boss)
        self.buf.append((dense[keep], g[keep], b[keep], y[keep].astype(np.float32), w[keep].astype(np.float32)))
        self.buf = self.buf[-self.window:]

    def fit(self, iters: int = 200):
        X, G, B, y, w = (np.concatenate([b_[i] for b_ in self.buf]) for i in range(5))
        if y.min() == y.max():
            return
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt, Gt, Bt = torch.as_tensor((X - self.mu) / self.sd), torch.as_tensor(G), torch.as_tensor(B)
        yt, wt = torch.as_tensor(y), torch.as_tensor(w / w.sum())
        l2 = self.l2 / float(w.sum())        # w sums to ~the number of fights: L2 shrinks with data
        W = torch.full((6, X.shape[1]), 0.0 if getattr(self, "signs", None) is None else -3.0, requires_grad=True)
        c = torch.zeros(6 + self.n_boss, requires_grad=True)
        if self.w is not None:
            with torch.no_grad():
                W.copy_(self.w[0] if getattr(self, "raw", None) is None else self.raw); c.copy_(self.w[1])
        opt = torch.optim.LBFGS([W, c], max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            We = self._eff(W)
            z = (Xt * We[Gt]).sum(1) + c[Bt]
            loss = ((F.binary_cross_entropy_with_logits(z, yt, reduction="none") * wt).sum()
                    + l2 * ((We * We).sum() + (c * c).sum()))
            loss.backward()
            return loss
        opt.step(closure)
        self.raw = W.detach()
        with torch.no_grad():
            self.w = (self._eff(W).detach(), c.detach())

    @torch.no_grad()
    def predict(self, dense, ctx_ids, act, boss) -> np.ndarray:
        g, b = self.keys(ctx_ids, act, boss)
        W, c = self.w
        z = (torch.as_tensor((dense - self.mu) / self.sd) * W[torch.as_tensor(g)]).sum(1) + c[torch.as_tensor(b)]
        return torch.sigmoid(z).numpy()
