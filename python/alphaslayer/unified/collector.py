"""Rollout collection shared by the trainer and a second collector PROCESS (one per GPU).

Measured on a 24-slot RunPool: the trainer's policy callback was 75% of collection wall time
(one Python thread encodes, runs the net and samples for every decision while the games
wait). More games only queued behind it (32 slots slower than 24). A second process with its
own copy of the weights, its own GPU and its own pool doubles the policy threads.

  make_policy(...)   the batched act function both sides use; it reports every decision to a
                     ``sink`` (the trainer's RunBuffer.add, or a Recorder here)
  Recorder           a worker's per-slot event log; a completed run is returned as its exact
                     event sequence (steps, fight ends, terminal), and the trainer REPLAYS it
                     into its RunBuffer, so credit is computed in one place
  worker_main        the collector process: load weights, play the jobs it is sent, reply
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from multiprocessing.connection import Client

import numpy as np
import torch
import torch.nn.functional as F

from . import features as FT
from . import search as S
from .net import UnifiedNet, choose_loops, to_torch

_CPU_GEN = torch.Generator().manual_seed(torch.initial_seed() % (2 ** 63))   # policy sampling (see policy)
# diagnostic (logs/tgt/fq): one jsonl line per searched fight decision with the per-world leaf values, for target
# quality by room type (fq_an.py); off unless the variable names a file
_FS_DUMP = os.environ.get("ALPHASLAYER_FSEARCH_DUMP")
_FS_LOCK = __import__("threading").Lock()


_SMART_HIGH_KINDS = frozenset(("card_reward", "shop", "rest", "event", "card_select"))
_SMART_HIGH_DKIND_IX = frozenset(FT.DKINDS.index(k) + 1 for k in _SMART_HIGH_KINDS)
_COMBAT_DKIND_IX = FT.DKINDS.index("combat") + 1


def smart_loop_for(kind: str, obs: dict, hi: int = 2) -> int:
    """Per-decision loop depth for loop_policy='smart2'/'smart3'.
    Uses ``hi`` loops on Boss/Elite fights, all Act 2+ fights, and deckbuilding screens;
    1 loop on Act-1 hallway monsters, potion_gate, travel, and potion_ooc."""
    if kind == "combat":
        room = obs.get("room_type") or ""
        act = int(obs.get("act", 0) or 0)
        return hi if (room in ("Boss", "Elite") or act >= 1) else 1
    return hi if kind in _SMART_HIGH_KINDS else 1


def smart_loops_from_bnp(bnp: dict, vocab, hi: int = 2) -> list[int]:
    """Per-row smart loop depth read directly from encoded ctx_ids — works identically on live
    decisions AND enc-only FightSearch / RunSearch rollouts (no untrained loop=1 mismatch)."""
    ci = bnp["ctx_ids"]
    boss_ix = vocab.room_ix.get("Boss", -99) + 1
    elite_ix = vocab.room_ix.get("Elite", -99) + 1
    out = []
    for row in ci:
        dk, rm, ac1 = int(row[0]), int(row[2]), int(row[5])
        if dk == _COMBAT_DKIND_IX:
            out.append(hi if (rm == boss_ix or rm == elite_ix or ac1 >= 2) else 1)
        else:
            out.append(hi if dk in _SMART_HIGH_DKIND_IX else 1)
    return out


def _slice_bnp(bnp: dict, idx: list[int]) -> dict:
    ix = np.asarray(idx, dtype=np.int64)
    return {k: v[ix] for k, v in bnp.items()}


def split_groups_balanced(u_groups: list[list[dict]], n_wg: int) -> tuple[list[list[dict]], list[list[dict]]]:
    """Split intact seed groups into (worker_groups, trainer_groups) with len(worker_groups)==n_wg
    while distributing fight_search=True groups proportionally across BOTH GPUs."""
    n_tot = len(u_groups)
    n_wg = min(n_tot, max(0, int(n_wg)))
    if n_wg == 0:
        return [], list(u_groups)
    if n_wg >= n_tot:
        return list(u_groups), []
    fs_g = [g for g in u_groups if any(j.get("fight_search") for j in g)]
    pl_g = [g for g in u_groups if not any(j.get("fight_search") for j in g)]
    if not fs_g or not pl_g:
        return list(u_groups[:n_wg]), list(u_groups[n_wg:])
    frac = n_wg / n_tot
    n_fs_w = min(len(fs_g), max(0, round(len(fs_g) * frac)))
    n_pl_w = min(len(pl_g), max(0, n_wg - n_fs_w))
    if n_fs_w + n_pl_w < n_wg:
        n_fs_w = min(len(fs_g), n_wg - n_pl_w)
    return fs_g[:n_fs_w] + pl_g[:n_pl_w], fs_g[n_fs_w:] + pl_g[n_pl_w:]


def make_policy(net, vocab, dev, bf16, loop_policy, sink, ptime=None, greedy=False, search_tau=None,
                graphs=None, run_search=None, search_target=None, room_targets=None, search_act_frac=1.0,
                search_monster_act_frac: float | None = None,
                act_temp=None, act_run_temp=None, is_clip: float = 2.0, run_eps: float = 0.0,
                policy_temp=None, policy_run_temp=None,
                logit_rms_scale=None, logit_rms_run_scale=None):
    """``policy(kinds, obs, legal, idxs) -> actions``; every decision is passed to
    ``sink(idx, kind, obs, legal, act, logp, v, loop, p_fight, enc)`` (enc = its encoding).

    search_tau: the policy also takes ``qs=`` (fight search values, None where a decision was
    not searched). A searched decision acts from the search policy pi' ~ pi exp(q / tau)
    (sampled, or its argmax when greedy), and the sink gets pi' as an 11th argument.
    room_targets: {room type: SearchTarget} overriding search_target in those rooms (train_unified
    --monster-search-target).
    search_act_frac: share of fight-searched decisions that act from pi' (sampling only); the rest act from pi's
    own sample and still pass pi' to the sink (train_unified --search-act-frac: DAgger-style, the raw network
    visits its own states in searched rooms; 12-01, after m0_b's -0.011 from acting from search in hallways).
    search_target: a search.SearchTarget that builds pi' instead (from q and the per-world values,
    ``q_samples=``); where it returns None (the gate failed) the decision acts from pi, unsearched.

    rolls=(obs, legal[, kinds]): rollout choices (fight search; run search with kinds, default
    "combat") answered in the SAME forward (one network
    pass per server step instead of two): always the argmax, never passed to the sink; the
    call then returns (actions, rollout actions). Only with a fixed loop count
    (``policy.takes_rolls``).

    graphs: a graphrun.GraphRunner (kept across calls): bf16 passes with a fixed loop count are
    replayed from recorded graphs (one launch instead of ~420).

    run_search: a runsearch.RunSearcher. A run decision (shop, card reward, route) that comes
    with ``q`` acts ``run_search.pick(q, a)`` for the sampled a (the greedy one when greedy),
    and the sink gets the searched policy ``run_search.target(q, pi)`` as its 11th argument."""
    ptime = ptime if ptime is not None else collections.defaultdict(float)

    def policy(kinds, obs, legal, idxs, qs=None, rolls=None, q_samples=None):
        t_a = time.time()
        encs = []
        n_live = len(kinds)
        rows = list(zip(kinds, obs, legal))
        if rolls:
            rk = rolls[2] if len(rolls) > 2 else ["combat"] * len(rolls[0])
            rows += [(k_, o, l) for k_, o, l in zip(rk, rolls[0], rolls[1])]
        bnp = FT.encode_batch(rows, vocab, keep=encs)
        is_smart = isinstance(loop_policy, str) and loop_policy.startswith("smart")
        smart_hi = int(loop_policy[5:]) if is_smart else 1
        use_graph = graphs is not None and bf16 and loop_policy != "adaptive"
        b = None if (use_graph or is_smart) else to_torch(bnp, dev)
        t_b = time.time()
        if net.training:     # .eval() walks every submodule: ~0.8 ms a call
            net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if is_smart:
                row_loops = [smart_loop_for(k_, o_, smart_hi) for k_, o_ in zip(kinds, obs)]
                if rolls:
                    roll_bnp = _slice_bnp(bnp, list(range(n_live, len(rows))))
                    row_loops += smart_loops_from_bnp(roll_bnp, vocab, smart_hi)
                idx1 = [i for i, lp_ in enumerate(row_loops) if lp_ == 1]
                idxh = [i for i, lp_ in enumerate(row_loops) if lp_ != 1]
                def _run_sub(sub_bnp, lp_k):
                    if use_graph:
                        return graphs.run(sub_bnp, loop=lp_k, bf16=True)
                    return net(to_torch(sub_bnp, dev), loop=lp_k)
                if not idxh:
                    out = _run_sub(bnp, 1)
                    logits, values, pfight = out["logits"], out["value"], out["aux"]["fight_win"]
                elif not idx1:
                    out = _run_sub(bnp, smart_hi)
                    logits, values, pfight = out["logits"], out["value"], out["aux"]["fight_win"]
                else:
                    o1 = _run_sub(_slice_bnp(bnp, idx1), 1)
                    oh = _run_sub(_slice_bnp(bnp, idxh), smart_hi)
                    n_all, A_all = len(rows), bnp["cand_mask"].shape[1]
                    logits = torch.empty((n_all, A_all), dtype=o1["logits"].dtype, device=o1["logits"].device)
                    values = torch.empty((n_all,), dtype=o1["value"].dtype, device=o1["value"].device)
                    pfight = torch.empty((n_all,), dtype=o1["aux"]["fight_win"].dtype, device=o1["aux"]["fight_win"].device)
                    t1 = torch.tensor(idx1, dtype=torch.long, device=logits.device)
                    th = torch.tensor(idxh, dtype=torch.long, device=logits.device)
                    logits.index_copy_(0, t1, o1["logits"])
                    logits.index_copy_(0, th, oh["logits"])
                    values.index_copy_(0, t1, o1["value"])
                    values.index_copy_(0, th, oh["value"])
                    pfight.index_copy_(0, t1, o1["aux"]["fight_win"])
                    pfight.index_copy_(0, th, oh["aux"]["fight_win"])
                ks = row_loops
            elif use_graph:
                k = int(loop_policy)
                out = graphs.run(bnp, loop=k, bf16=True)
                logits, values = out["logits"], out["value"]
                pfight = out["aux"]["fight_win"]
                ks = torch.full((len(rows),), k)
            elif loop_policy == "adaptive":
                traj = net.forward_trajectory(b, 4)
                risk = 1 - torch.sigmoid(traj[0]["aux"]["fight_win"].float())
                is_c = torch.tensor([k == "combat" for k in kinds], device=dev)
                cap = torch.where(is_c & (risk > 0.2), 4, 2)
                ks = choose_loops(traj, b["cand_mask"], cap)
                logits = torch.stack([traj[int(k) - 1]["logits"][j] for j, k in enumerate(ks)])
                values = torch.stack([traj[int(k) - 1]["value"][j] for j, k in enumerate(ks)])
                pfight = torch.stack([traj[int(k) - 1]["aux"]["fight_win"][j] for j, k in enumerate(ks)])
            else:
                k = int(loop_policy)
                out = net(b, loop=k)
                logits, values = out["logits"], out["value"]
                pfight = out["aux"]["fight_win"]
                ks = torch.full((len(kinds),), k)
        # One batched sample and ONE device->host copy. A per-row loop of log_softmax /
        # multinomial / float() was 9 s of a 60 s collection (a kernel launch and a sync per
        # row). Padded candidates hold finfo.min/4 logits, so they get probability 0.
        logits_f = logits.float()
        if (not greedy) and (logit_rms_scale is not None or logit_rms_run_scale is not None
                             or policy_temp is not None or policy_run_temp is not None):
            from . import ppo as _P
            k_list = [FT.DKINDS.index(kinds[j]) if j < n_live and kinds[j] in FT.DKINDS else _P.COMBAT
                      for j in range(logits_f.shape[0])]
            a_list = [min(2, max(0, _P.act_of(kinds[j], obs[j]))) if j < n_live else 0
                      for j in range(logits_f.shape[0])]
            cm_dev = torch.as_tensor(bnp["cand_mask"], device=logits_f.device)
            k_dev = torch.tensor(k_list, dtype=torch.long, device=logits_f.device)
            a_dev = torch.tensor(a_list, dtype=torch.long, device=logits_f.device)
            logits_f, _ = _P.apply_policy_temp(logits_f, cm_dev, k_dev, a_dev,
                                               policy_temp=policy_temp, policy_run_temp=policy_run_temp,
                                               logit_rms_scale=logit_rms_scale,
                                               logit_rms_run_scale=logit_rms_run_scale)
        lp_all = F.log_softmax(logits_f, -1)
        # greedy: the top action (evaluation: removes the policy's sampling noise, so two
        # checkpoints on the same seeds differ only by what they learned)
        # Sampling draws its uniforms on the CPU (inverse CDF): torch.multinomial advances the
        # shared CUDA generator, and a rollout thread capturing a CUDA graph at the same moment
        # (RunPool RollWorkers) makes that raise "Offset increment outside graph capture" (M12)
        use_act_temp = (not greedy) and (act_temp is not None or act_run_temp is not None or run_eps > 0.0)
        is_w_t = None
        if greedy:
            a_t = lp_all.argmax(-1)
        elif use_act_temp:
            from .ppo import act_of as _act_of
            temps = [1.0] * lp_all.shape[0]
            any_scaled = False
            for j in range(n_live):
                ac = min(2, max(0, _act_of(kinds[j], obs[j])))
                if kinds[j] == "combat":
                    tj = float(act_temp[ac]) if act_temp is not None else 1.0
                else:
                    tj = (float(act_run_temp[ac]) if act_run_temp is not None
                          else (float(act_temp[ac]) if act_temp is not None else 1.0))
                temps[j] = tj
                if abs(tj - 1.0) > 1e-6:
                    any_scaled = True
            if any_scaled:
                t_dev = torch.tensor(temps, dtype=torch.float32, device=lp_all.device).clamp(min=0.05).unsqueeze(1)
                cm_dev = torch.as_tensor(bnp["cand_mask"], device=lp_all.device)
                mu_lp_all = F.log_softmax(torch.where(cm_dev, logits_f / t_dev, logits_f), -1)
            else:
                mu_lp_all = lp_all
            any_eps = False
            if run_eps > 0.0:
                # Stage M: uniform exploration floor on non-combat decisions (>=2 legal options) so
                # rare high-value macro actions (shop:remove_card, rest:SMITH, card_reward:skip) are
                # reliably sampled for full-run MC RLOO with exact bounded importance weights.
                eps_f = min(0.5, max(0.0, float(run_eps)))
                mu_p_all = mu_lp_all.exp()
                for j in range(n_live):
                    if kinds[j] != "combat":
                        nl = len(legal[j])
                        if nl >= 2:
                            any_eps = True
                            mu_p_all[j, :nl] = (1.0 - eps_f) * mu_p_all[j, :nl] + (eps_f / float(nl))
                            if nl < mu_p_all.shape[1]:
                                mu_p_all[j, nl:] = 0.0
                if any_eps:
                    mu_lp_all = mu_p_all.clamp(min=1e-12).log()
            u = torch.rand(lp_all.shape[0], 1, generator=_CPU_GEN).to(lp_all.device, non_blocking=True)
            cdf = mu_lp_all.exp().cumsum(-1)
            a_t = (cdf < u * cdf[:, -1:]).sum(-1).clamp_(max=lp_all.shape[-1] - 1)
            if any_scaled or any_eps:
                lp_a_tmp = lp_all.gather(1, a_t.unsqueeze(1)).squeeze(1)
                mu_a_tmp = mu_lp_all.gather(1, a_t.unsqueeze(1)).squeeze(1)
                is_w_t = (lp_a_tmp - mu_a_tmp).clamp(-20.0, 20.0).exp()
                if is_clip > 0:
                    is_w_t = is_w_t.clamp(max=float(is_clip))
        else:
            u = torch.rand(lp_all.shape[0], 1, generator=_CPU_GEN).to(lp_all.device, non_blocking=True)
            cdf = lp_all.exp().cumsum(-1)
            a_t = (cdf < u * cdf[:, -1:]).sum(-1).clamp_(max=lp_all.shape[-1] - 1)
        if rolls and not greedy:
            a_t[n_live:] = lp_all[n_live:].argmax(-1)       # rollouts play the greedy policy
        lp_a = lp_all.gather(1, a_t.unsqueeze(1)).squeeze(1)
        pf = torch.sigmoid(pfight.float())
        if is_w_t is None:
            is_w_t = torch.ones_like(lp_a)
        # Single stacked D2H copy (1 sync instead of 5 separate copies per batch)
        packed_out = torch.stack((a_t.float(), lp_a, values.float(), pf, is_w_t), dim=0).cpu().numpy()
        a_np, lp_np, v_np, pf_np, is_w_np = packed_out[0], packed_out[1], packed_out[2], packed_out[3], packed_out[4]
        t_c = time.time()
        ks_l = ks.tolist() if hasattr(ks, "tolist") else list(ks)
        acts = []
        lp_rows = None
        for j, kind in enumerate(kinds):
            act = min(int(a_np[j]), len(legal[j]) - 1)
            lp_j, target = float(lp_np[j]), None
            if run_search is not None and kind != "combat" and qs is not None and qs[j] is not None:
                if lp_rows is None:
                    lp_rows = lp_all.cpu().numpy()
                target = run_search.target(qs[j], np.exp(lp_rows[j][:len(legal[j])]))
                if target is not None:
                    act = run_search.pick(qs[j], act, int(lp_rows[j][:len(legal[j])].argmax()))
                    lp_j = float(lp_rows[j][act])
            elif search_tau is not None and qs is not None and qs[j] is not None:
                if lp_rows is None:
                    lp_rows = lp_all.cpu().numpy()
                lp_l = lp_rows[j][:len(legal[j])]
                st_ = room_targets.get(obs[j].get("room_type"), search_target) if room_targets else search_target
                target = (st_(lp_l, qs[j], q_samples[j] if q_samples is not None else None)
                          if st_ is not None else S.improved(lp_l, qs[j], search_tau))
                if target is not None:
                    eff_af = (search_monster_act_frac
                              if (search_monster_act_frac is not None and obs[j].get("room_type") == "Monster")
                              else search_act_frac)
                    if greedy or eff_af >= 1.0 or (eff_af > 0.0 and np.random.random() < eff_af):
                        act = int(target.argmax()) if greedy else int(np.random.choice(len(target), p=target))
                        lp_j = float(lp_rows[j][act])
                        ptime["fs_search_acts"] += 1
                    else:
                        ptime["fs_raw_acts"] += 1     # acts from pi (the sampled a), still distils pi'
                if _FS_DUMP:
                    o = obs[j]
                    rec = {"room": o.get("room_type"), "act": o.get("act"), "enc": o.get("encounter"),
                           "turn": o.get("turn"), "lp": lp_l.tolist(), "q": np.asarray(qs[j], float).tolist(),
                           "qs": [None if x is None else list(x) for x in (q_samples[j] or [])]
                           if q_samples is not None else None}
                    with _FS_LOCK, open(_FS_DUMP, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
            args = (idxs[j], kind, obs[j], legal[j], act, lp_j, float(v_np[j]),
                    int(ks_l[j]), float(pf_np[j]) if kind == "combat" else None, encs[j])
            is_w_j = 1.0 if target is not None else float(is_w_np[j])
            if use_act_temp and abs(is_w_j - 1.0) > 1e-6:
                sink(*args, target, is_w_j)
            elif target is not None:
                sink(*args, target)
            else:
                sink(*args)
            acts.append(act)
        ptime["encode"] += t_b - t_a
        ptime["forward"] += t_c - t_b
        ptime["sample"] += time.time() - t_c
        if rolls:
            racts = [min(int(a_np[n_live + r]), len(lg) - 1) for r, lg in enumerate(rolls[1])]
            return acts, racts
        return acts

    policy.ptime = ptime
    policy.takes_rolls = loop_policy != "adaptive"
    policy.takes_q = search_tau is not None or run_search is not None
    policy.takes_q_samples = search_target is not None or bool(_FS_DUMP)
    return policy


def _slim_obs(kind: str, obs: dict) -> dict:
    """Keeps only the scalar/enemy fields RunBuffer.add reads when ``enc`` is already built."""
    out = {}
    for k in ("character", "total_floor", "act", "room_type", "hp", "max_hp"):
        if k in obs:
            out[k] = obs[k]
    pl = obs.get("player")
    if isinstance(pl, dict):
        p2 = {k: pl[k] for k in ("character", "total_floor", "act", "hp", "max_hp") if k in pl}
        if p2:
            out["player"] = p2
    if kind == "combat" and obs.get("enemies"):
        out["enemies"] = [
            {"hp": e.get("hp", 0), "max_hp": e.get("max_hp", 0), "alive": e.get("alive", True)}
            for e in obs["enemies"]
        ]
    return out


def _slim_legal(kind: str, legal: list) -> list:
    if kind in ("rest", "potion_gate", "card_reward", "shop"):
        return [{k: l[k] for k in ("option", "kind") if k in l} for l in legal]
    return [{} for _ in legal]


class Recorder:
    """Per-slot event log. A slot plays one run at a time, so its open events are one run."""

    def __init__(self, slim: bool = True):
        self.slim = slim
        self.open = collections.defaultdict(list)
        self.runs: list[list] = []

    def step(self, idx, kind, obs, legal, act, logp, v, loop, p_fight, enc=None, target=None, is_w=1.0):
        if self.slim and enc is not None:
            obs = _slim_obs(kind, obs)
            legal = _slim_legal(kind, legal)
        if target is None and is_w == 1.0:
            self.open[idx].append(("step", kind, obs, legal, act, logp, v, loop, p_fight, enc))
        else:
            self.open[idx].append(("step", kind, obs, legal, act, logp, v, loop, p_fight, enc, target, float(is_w)))

    def fight(self, idx, fr):
        self.open[idx].append(("fight", fr))

    def terminal(self, idx, rr):
        self.runs.append(self.open.pop(idx, []) + [("terminal", rr)])

    def restart(self, idx):
        self.open.pop(idx, None)


def replay(runs, key, add, on_fight, on_terminal):
    """Feeds a worker's completed runs into the trainer's callbacks, in their original order.
    ``key`` is the env index the trainer files them under (one at a time, so one key does)."""
    for events in runs:
        for ev in events:
            if ev[0] == "step":
                add(key, *ev[1:])
            elif ev[0] == "fight":
                on_fight(key, ev[1])
            else:
                on_terminal(key, ev[1])


# ALPHASLAYER_PROF_GPU=1: time each rollout pass on the GPU (CUDA events; profiling only)
PROF_GPU = os.environ.get("ALPHASLAYER_PROF_GPU") == "1"


def make_greedy_actions(net, vocab, dev, bf16, loop_policy, graphs=None):
    """(kinds, obs, legal) -> the policy's top action per decision, and nothing else: the
    rollout path (run search), where make_policy's log-probs, values, fight-win estimates and
    their four device->host copies are unused. One pass, one argmax, one copy."""

    def act(kinds, obs, legal):
        t0, c0 = time.perf_counter(), time.thread_time()
        bnp = FT.encode_batch(list(zip(kinds, obs, legal)), vocab)
        t1 = time.perf_counter()
        if net.training:
            net.eval()
        e0 = e1 = None
        if PROF_GPU:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if e0 is not None:
                e0.record()
            is_smart = isinstance(loop_policy, str) and loop_policy.startswith("smart")
            if is_smart:
                smart_hi = int(loop_policy[5:])
                row_loops = smart_loops_from_bnp(bnp, vocab, smart_hi)
                idx1 = [i for i, lp_ in enumerate(row_loops) if lp_ == 1]
                idxh = [i for i, lp_ in enumerate(row_loops) if lp_ != 1]
                def _run_g(sub_bnp, lp_k):
                    if graphs is not None and bf16:
                        return graphs.run(sub_bnp, loop=lp_k, bf16=True)["logits"]
                    return net(to_torch(sub_bnp, dev), loop=lp_k)["logits"]
                if not idxh:
                    logits = _run_g(bnp, 1)
                elif not idx1:
                    logits = _run_g(bnp, smart_hi)
                else:
                    l1 = _run_g(_slice_bnp(bnp, idx1), 1)
                    lh = _run_g(_slice_bnp(bnp, idxh), smart_hi)
                    logits = torch.empty((len(kinds), bnp["cand_mask"].shape[1]), dtype=l1.dtype, device=l1.device)
                    logits.index_copy_(0, torch.tensor(idx1, dtype=torch.long, device=logits.device), l1)
                    logits.index_copy_(0, torch.tensor(idxh, dtype=torch.long, device=logits.device), lh)
            else:
                greedy_lp = 1 if loop_policy == "adaptive" else int(loop_policy)
                if graphs is not None and bf16 and loop_policy != "adaptive":
                    logits = graphs.run(bnp, loop=greedy_lp, bf16=True)["logits"]
                else:
                    logits = net(to_torch(bnp, dev), loop=greedy_lp)["logits"]
            if e1 is not None:
                e1.record()
            a = logits.float().argmax(-1).cpu().numpy()
        act.prof["encode_s"] += t1 - t0
        act.prof["net_s"] += time.perf_counter() - t1
        act.prof["cpu_s"] += time.thread_time() - c0
        if e0 is not None:
            act.prof["gpu_s"] += e0.elapsed_time(e1) / 1000
        act.prof["calls"] += 1
        return [min(int(x), len(lg) - 1) for x, lg in zip(a, legal)]

    act.prof = collections.Counter(encode_s=0.0, net_s=0.0, cpu_s=0.0, gpu_s=0.0, calls=0)

    return act


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = UnifiedNet(ck["sizes"], **ck["cfg"]).to(dev)
    net.load_state_dict(ck["model"])
    return net.eval()


def worker_main():
    """A collector process. Run as ``python -m alphaslayer.unified.collector --port P --key K``
    with HIP_VISIBLE_DEVICES selecting its GPU."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--slots", type=int, default=20)
    ap.add_argument("--engine", default="sim")
    ap.add_argument("--act-cap", type=int, default=3)
    ap.add_argument("--recycle-runs", type=int, default=50)
    ap.add_argument("--nice", type=int, default=5)
    ap.add_argument("--out-dir", default="/tmp/alphaslayer_poolw_")
    ap.add_argument("--batch-timeout", type=float, default=0.002)
    ap.add_argument("--probe-arg", action="append", default=[])
    ap.add_argument("--cpus", default="")
    ap.add_argument("--allow-display", action="store_true")
    ap.add_argument("--vram-gb", type=float, default=12.0)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--max-graphs", type=int, default=64)
    ap.add_argument("--compile-trunk", action="store_true")
    ap.add_argument("--compile-heads", action="store_true")
    ap.add_argument("--compile-all", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--loop-policy", default="1")
    ap.add_argument("--vocab", required=True)
    a = ap.parse_args()

    from alphaslayer.model import use_stable_attention
    from alphaslayer.runenv import RunPool
    from alphaslayer.gpu_guard import refuse_display_gpu
    use_stable_attention()
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    refuse_display_gpu(dev, allow=a.allow_display)
    if a.vram_gb > 0:
        tot = torch.cuda.get_device_properties(dev).total_memory
        # Always leave >= 3.5 GB headroom on display GPUs to avoid desktop OOM / ring timeouts
        max_bytes = min(a.vram_gb * 1e9, max(2e9, tot - 3.5e9)) if a.allow_display else a.vram_gb * 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_bytes / tot), dev)
    vocab = FT.Vocab(json.load(open(a.vocab)))
    conn = Client(("127.0.0.1", a.port), authkey=bytes.fromhex(a.key))
    pool_cpus = [int(c) for c in a.cpus.split(",") if c.strip()] or None
    pool = RunPool(engine=a.engine, n_envs=a.slots, act_cap=a.act_cap, recycle_runs=a.recycle_runs,
                   nice=a.nice, cpus=pool_cpus, extra_args=list(a.probe_arg),
                   batch_timeout=a.batch_timeout, out_dir=a.out_dir)
    net, graphs, loaded, prev_loop = None, None, None, None
    search_graphs, rs_val_graphs = None, None
    try:
        while True:
            msg = conn.recv()
            if msg["cmd"] == "quit":
                break
            if msg["weights"] != loaded or net is None:
                st = torch.load(msg["weights"], map_location="cpu", weights_only=False)
                if net is None:
                    net = UnifiedNet(st["sizes"], **st["cfg"]).to(dev).eval()
                    net.load_state_dict(st["model"])
                    if a.compile_trunk or a.compile_heads or a.compile_all:
                        net.compile_trunk("default", full=a.compile_all, compile_heads=a.compile_heads)
                    if a.graphs:
                        from alphaslayer.unified.graphrun import GraphRunner
                        graphs = GraphRunner(net, dev, max_graphs=a.max_graphs, share_pool=True)
                else:
                    net.load_state_dict(st["model"])
                st_iter = st.get("iter")
                del st
                loaded = f"{msg['weights']}:{st_iter}"
            if (graphs is not None and prev_loop is not None and msg["loop_policy"] != prev_loop
                    and not str(msg["loop_policy"]).startswith("smart")):
                graphs.clear()
                if search_graphs is not None:
                    search_graphs.clear()
                if rs_val_graphs is not None:
                    rs_val_graphs.clear()
                torch.cuda.empty_cache()
            prev_loop = msg["loop_policy"]
            if str(msg["loop_policy"]).isdigit():
                S.LOOP = int(msg["loop_policy"])
            elif str(msg["loop_policy"]).startswith("smart"):
                S.LOOP = int(str(msg["loop_policy"])[5:])
            S.LOGIT_RMS_SCALE = msg.get("logit_rms_scale")
            S.LOGIT_RMS_RUN_SCALE = msg.get("logit_rms_run_scale")
            S.POLICY_TEMP = msg.get("policy_temp")
            S.POLICY_RUN_TEMP = msg.get("policy_run_temp")
            greedy = bool(msg.get("greedy", False))
            eval_only = bool(msg.get("eval_only", False))
            ptime = collections.defaultdict(float)
            if eval_only:
                ev_fights = []
                pot_counts = collections.defaultdict(lambda: [0, 0])
                base_pol = make_policy(net, vocab, dev, msg["bf16"], msg["loop_policy"],
                                       lambda *x: None, ptime, greedy=greedy, graphs=graphs)
                from . import ppo as P_
                def eval_pol(kinds, obs, legal, idxs, **kw):
                    out = base_pol(kinds, obs, legal, idxs, **kw)
                    for j, k in enumerate(kinds):
                        if k == "combat" and any(l.get("kind") == "use_potion" for l in legal[j]):
                            c = pot_counts[(obs[j].get("room_type") or obs[j].get("room") or "?", P_.act_of(k, obs[j]))]
                            c[0] += 1
                            c[1] += int(legal[j][min(int(out[j]), len(legal[j]) - 1)].get("kind") == "use_potion")
                    return out
                pool.run(msg["jobs"], eval_pol, on_fight=lambda env, fr: ev_fights.append(fr),
                         on_restart=lambda i: None, deadline_s=msg["deadline"])
                g_str = (f"graphs={graphs.stats['graph']}/{graphs.stats['eager']}e/{len(graphs.graphs)}g "
                         if graphs is not None else "")
                conn.send({"results": list(pool.results), "fights": ev_fights,
                           "pot_log": {k: list(v) for k, v in pot_counts.items()},
                           "stats": pool.stats, "lost": pool.lost, "wall": pool.wall,
                           "policy_s": pool.policy_s, "g_str": g_str})
            else:
                rec = Recorder(slim=True)
                sc = msg.get("search_cfg")
                rc = msg.get("run_search_cfg")
                search_obj, s_target = None, None
                if sc is not None:
                    if a.graphs and search_graphs is None:
                        from alphaslayer.unified.graphrun import GraphRunner
                        search_graphs = GraphRunner(net, dev, max_graphs=48, share_pool=True)
                    s_target = S.SearchTarget(sc["target_mode"], sc["tau"], sc["alpha"], sc["min_gap"],
                                              min_spread=float(sc.get("min_spread", 0.0)),
                                              prior_floor=float(sc.get("prior_floor", 0.0)))
                    def _w_roll(o_, l_):
                        return make_policy(net, vocab, dev, msg["bf16"], msg["loop_policy"], lambda *x: None,
                                           greedy=True, graphs=graphs)(["combat"] * len(o_), o_, l_, [0] * len(o_))
                    search_obj = S.make_search(
                        net, vocab, dev, _w_roll,
                        w_hp=sc["w_hp"], w_act=sc["w_act"], w_fight=sc["w_fight"], half=sc["fp16"],
                        leaf=sc["leaf"], graphs=search_graphs,
                        return_mode=sc["return_mode"], win_bonus=sc["win_bonus"],
                        floor_w=sc["floor_w"], act_weights=sc["act_weights"],
                        norm_span=bool(sc.get("norm_span", False)))
                rs_obj = None
                if rc is not None:
                    from .runsearch import RunSearcher
                    if a.graphs and rs_val_graphs is None:
                        from alphaslayer.unified.graphrun import GraphRunner
                        rs_val_graphs = GraphRunner(net, dev, max_graphs=32, share_pool=True)
                    rs_obj = RunSearcher(
                        net, vocab, dev,
                        make_greedy_actions(net, vocab, dev, msg["bf16"], msg["loop_policy"], graphs=graphs),
                        kinds=rc["kinds"], k=rc["k"], worlds=rc["worlds"], deck_worlds=rc["deck_worlds"],
                        boss_plays=rc["boss_plays"], max_live=rc["max_live"], frac=rc["frac"],
                        acts=rc.get("acts", (1,)),
                        floors=rc["floors"], reseed=rc["reseed"], min_act=rc["min_act"],
                        value_net=net if rc["leaf_mode"] == "progress_value" else None,
                        leaf_mode=rc["leaf_mode"], return_mode=rc["return_mode"],
                        win_bonus=rc["win_bonus"], floor_w=rc["floor_w"], act_weights=rc["act_weights"],
                        target_mode=rc["target_mode"], vine_tau=rc["vine_tau"],
                        vine_clip=rc["vine_clip"], vine_act_frac=rc["vine_act_frac"],
                        vine_prior_w=float(rc.get("vine_prior_w", 1.0)),
                        vine_min_spread=float(rc.get("vine_min_spread", 0.0)),
                        vine_prior_floor=float(rc.get("vine_prior_floor", 0.0)),
                        cands=rc["cands"], poor_prior=rc["poor_prior"],
                        explore_eps=rc["explore_eps"], cand_seed=rc["cand_seed"],
                        act_frac=rc.get("act_frac"), act_walk_kinds=rc.get("act_walk_kinds"),
                        kind_floors=rc.get("kind_floors"))
                    rs_obj.value_graphs = rs_val_graphs
                policy = make_policy(net, vocab, dev, msg["bf16"], msg["loop_policy"], rec.step, ptime,
                                     greedy=greedy, graphs=graphs,
                                     search_tau=sc["tau"] if sc is not None else None,
                                     search_target=s_target,
                                     search_act_frac=sc["act_frac"] if sc is not None else 1.0,
                                     search_monster_act_frac=sc.get("monster_act_frac") if sc is not None else None,
                                     run_search=rs_obj,
                                     act_temp=msg.get("act_temp"), act_run_temp=msg.get("act_run_temp"),
                                     is_clip=float(msg.get("is_clip", 2.0)),
                                     run_eps=float(msg.get("run_eps", 0.0)),
                                     policy_temp=msg.get("policy_temp"),
                                     policy_run_temp=msg.get("policy_run_temp"),
                                     logit_rms_scale=msg.get("logit_rms_scale"),
                                     logit_rms_run_scale=msg.get("logit_rms_run_scale"))
                pool.run(msg["jobs"], policy, on_fight=rec.fight, on_terminal=rec.terminal,
                         on_restart=rec.restart, deadline_s=msg["deadline"],
                         search=search_obj, run_search=rs_obj)
                g_str = (f"graphs={graphs.stats['graph']}/{graphs.stats['eager']}e/{len(graphs.graphs)}g "
                         if graphs is not None else "")
                conn.send({"runs": rec.runs, "stats": pool.stats, "lost": pool.lost,
                           "wall": pool.wall, "policy_s": pool.policy_s, "ptime": dict(ptime),
                           "steps": pool.steps, "batches": pool.batches, "g_str": g_str,
                           "rs_stats": dict(pool.rs_stats) if rs_obj is not None else None,
                           "rs_picks": dict(rs_obj.picks) if rs_obj is not None else None,
                           "fs_stats": dict(s_target.stats) if s_target is not None else None,
                           "leaf_evals": int(pool.leaf_evals), "search_msgs": int(pool.search_msgs)})
    finally:
        pool.close()
        conn.close()


if __name__ == "__main__":
    sys.exit(worker_main())
