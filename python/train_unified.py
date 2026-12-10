"""M4: PPO for the unified model over whole runs, win-only (see alphaslayer/unified/ppo.py).

Starts from a distilled checkpoint (M3). Per iteration:
  1. play runs with the current model (sampled, temperature 1), recording each decision's
     log-prob, value and loop count;
  2. close each run into the buffer: win-only returns, GAE with shaping in the advantage only;
  3. PPO epochs over the iteration's decisions, replaying the RECORDED loop count of every
     decision, with a KL term toward the distilled anchor that anneals to zero;
  4. log what localises problems: per-act clears, per-decision-kind entropy and top-action share
     (collapse), win-probability calibration on this iteration's decisions, bosses and deaths.

Checkpoints every iteration (model + optimiser + iteration), and --resume continues from one.
A GPU reset therefore costs at most one iteration.

    XDG_DATA_HOME="$(../headless_home.sh)" PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES=0 \\
        HSA_ENABLE_SDMA=0 PYTHONPATH=. .venv7/bin/python train_unified.py \\
        --init unified_m3_d512_121.pt --out unified_m4.pt --iters 300 --bf16
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import gc
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import zlib
from multiprocessing.connection import Listener

import numpy as np
import torch
import torch.nn.functional as F

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.runenv import RunPool, VecRunEnv
from alphaslayer.unified import dataset as DS
from alphaslayer.unified import features as FT
from alphaslayer.unified import curriculum as CU
from alphaslayer.unified import ppo as P
from alphaslayer.unified import search as SR
from alphaslayer.unified.collector import make_greedy_actions, make_policy, replay, split_groups_balanced
from alphaslayer.unified.runsearch import RunSearcher, parse_kind_acts
from alphaslayer.unified.critic import FightCritic, RunCritic, fight_features, fight_run_state
from alphaslayer.unified.net import UnifiedNet, choose_loops, pack_host_slabs, param_count, slabs_to_device, to_torch

HERE = os.environ.get("ALPHASLAYER_HERE") or os.path.dirname(os.path.abspath(__file__))   # a dev copy elsewhere: the python/ dir
CHARS = ["IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"]


def load_net(path, dev, text_emb=None):
    """text_emb: a text_emb.py file to add to a model without text inputs (--text-emb; zero projections)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = dict(ck["cfg"])
    if text_emb and not cfg.get("text_dim"):
        cfg["text_dim"] = int(np.load(text_emb)["cards"].shape[1])
    net = UnifiedNet(ck["sizes"], **cfg).to(dev)
    if text_emb and not ck["cfg"].get("text_dim"):
        net.load_text(text_emb)
    net.load_state_dict(ck["model"])
    return net, dict(ck, cfg=net.cfg)


def run_critic_potentials(critic, packed, steps, runs, a, bootstrap, fcrit=None):
    """Replaces the hand run potential with the critic's P(win), recomputes every run's credit,
    then adds this iteration to the critic's replay and refits. Potentials are predicted
    BEFORE this iteration's outcomes join the replay (no run grades itself). Curriculum steps
    (after the runs) keep their hand potentials. Returns the log fragment."""
    n_run = sum(r["n"] for r in runs)
    st = steps[:n_run]
    act = np.array([s.act for s in st]); floor = np.array([s.floor for s in st])
    dense, key = critic.features(packed.a["ctx_ids"][:n_run], packed.a["ctx_f"][:n_run], act, floor)
    won = np.array([s.won for s in st], np.float32)
    is_c = np.array([s.kind == "combat" for s in st])
    line = "rc=warmup "
    run_of = np.repeat(np.arange(len(runs)), [r["n"] for r in runs])
    # --fight-critic: boss fights' P(win this fight) from FightCritic instead of the fight-win head
    # (predicted before this iteration joins its replay, like the run critic)
    p_fc = None
    if fcrit is not None:
        rows = np.flatnonzero(is_c)
        boss_r = np.array([st[i].boss_fight for i in rows], bool)
        fd = fight_features(packed.a, rows)
        cid = packed.a["ctx_ids"][rows]
        if fcrit.ready and a.fight_critic:      # (--search-leaf-critic alone: leaves only, not credit)
            p_fc = np.full(n_run, np.nan)
            p_fc[rows[boss_r]] = fcrit.predict(fd[boss_r], cid[boss_r], act[rows][boss_r], boss_r[boss_r])
        fcrit.add(fd, cid, act[rows], boss_r, run_of[rows] * 1000 + floor[rows],
                  np.array([st[i].fight_won for i in rows], np.float32))
        fcrit.fit()
    if critic.ready and len(critic.buf) >= a.critic_min_iters:
        # fights: the run state "if this fight ended now" (critic.fight_run_state)
        v_phi = critic.predict(*fight_run_state(dense, key, is_c, run_of))
        v, y = critic.predict(dense[~is_c], key[~is_c]), won[~is_c]
        base = ((y.mean() - y) ** 2).mean()
        sk = 1.0 - ((v - y) ** 2).mean() / base if base > 0 else float("nan")   # out of sample
        o = 0
        for info in runs:
            rs = st[o:o + info["n"]]
            for j_, (s_, vv) in enumerate(zip(rs, v_phi[o:o + info["n"]])):
                pw = s_.p_fight
                if p_fc is not None and not np.isnan(p_fc[o + j_]):
                    pw = float(p_fc[o + j_])
                s_.phi = (float((1.0 - a.w_fight * (1.0 - pw)) * vv)
                          if (s_.kind == "combat" and pw is not None) else float(vv))
            P.compute_targets(rs, bool(info["won"]), a.gamma, a.lam, bootstrap=bootstrap,
                              lam_step=a.lam_step, terminal_reward=info.get("ret"),
                              decouple_lam_step=getattr(a, "decouple_lam_step", False))
            o += info["n"]
        line = f"rc_skill={sk:+.3f} "
        if p_fc is not None:
            m_ = ~np.isnan(p_fc)
            line += f"fc_boss_rows={int(m_.sum())} "
    critic.add(dense, key, won, is_c)
    critic.fit()
    return line


def dump_steps(out_dir, it, packed, steps, runs):
    """One .npz per iteration: the encoded inputs (DS.pack arrays, prefixed "x_") plus every
    per-step scalar the credit math uses, and the run each step belongs to (runs are contiguous
    in ``steps``, in ``runs`` order; curriculum fights, if any, follow with run = -1)."""
    os.makedirs(out_dir, exist_ok=True)
    run_of = np.full(len(steps), -1, np.int64)
    o = 0
    for r, info in enumerate(runs):
        run_of[o:o + info["n"]] = r
        o += info["n"]
    f = lambda g, dt=np.float32: np.array([g(s) for s in steps], dt)
    nan = float("nan")
    # search targets pi' (rows without one stay 0), so offline_update.py can replay the update
    target = np.zeros((len(steps), max((len(s.legal) for s in steps), default=1)), np.float32)
    for j, s in enumerate(steps):
        if s.target is not None:
            target[j, :len(s.target)] = s.target
    np.savez_compressed(
        os.path.join(out_dir, f"it{it:04d}.npz"),
        **{f"x_{k}": v for k, v in packed.a.items()},
        run=run_of, kind=f(lambda s: FT.DKINDS.index(s.kind), np.int64),
        a=f(lambda s: s.a, np.int64), n_legal=f(lambda s: len(s.legal), np.int64),
        logp=f(lambda s: s.logp), v=f(lambda s: s.v), loop=f(lambda s: s.loop, np.int64),
        floor=f(lambda s: s.floor, np.int64), act=f(lambda s: s.act, np.int64),
        phi=f(lambda s: s.phi), p_fight=f(lambda s: nan if s.p_fight is None else s.p_fight),
        won=f(lambda s: s.won), act_clear=f(lambda s: s.act_clear),
        reach_act3=f(lambda s: s.reach_act3), floors_left=f(lambda s: s.floors_left),
        fight_won=f(lambda s: s.fight_won), fight_hp=f(lambda s: s.fight_hp),
        adv=f(lambda s: s.adv), ret=f(lambda s: s.ret),
        searched=f(lambda s: s.target is not None, bool), boss_fight=f(lambda s: s.boss_fight, bool),
        target=target,
        run_won=np.array([r["won"] for r in runs], np.int64),
        run_group=np.array([r.get("group", -1) for r in runs], np.int64),
        run_id=np.array([r.get("run_id", -1) for r in runs], np.int64),
        run_act=np.array([r["act"] for r in runs], np.int64),
        run_floors=np.array([r["floors"] for r in runs], np.int64))


def set_v_gates(rsr, a):
    """The whole-run leaf's heads for the next collection: none before --run-v-heads-after refit
    iterations, then each head whose latest held-out R2 > 0.02 (ValueRefit.gates)."""
    if not rsr.vfit.heads:
        return
    g = rsr.vfit.gates() if rsr.vfit.iters >= a.run_v_heads_after else {}
    rsr.v_gate = {k: bool(g.get(k)) for k in ("D", "T1", "T2")}
    rsr.v_heads_on = any(rsr.v_gate.values())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="unified_m3_d512_121.pt", help="distilled starting point")
    ap.add_argument("--anchor", default=None, help="KL anchor checkpoint (default: --init)")
    ap.add_argument("--out", default="unified_m4.pt")
    ap.add_argument("--resume", action="store_true", help="continue from --out if it exists")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--runs-per-env", type=int, default=4, help="96 runs/iter at 24 envs (long1/long2)")
    ap.add_argument("--act-cap", type=int, default=3)
    ap.add_argument("--engine", choices=("sim", "game"), default=os.environ.get("ALPHASLAYER_ENGINE", "sim"),
                    help="where runs are played: sim (sim/simserve, default) or game (the headless game + probe; "
                         "needed for search, restores and recorder flags)")
    ap.add_argument("--pool", type=int, default=0,
                    help="N persistent game processes fed from a run queue (RunPool); each "
                         "iteration plays the same envs x runs-per-env (seed, character) jobs as "
                         "the per-iteration launch would. 0 = launch --envs processes per iteration")
    ap.add_argument("--pool-nice", type=int, default=5, help="--pool: game process niceness")
    ap.add_argument("--pool-max-graphs", type=int, default=64,
                    help="--pool: max HIP graphs cached on trainer GPU (default 64, shared pool)")
    ap.add_argument("--target-steps", type=int, default=0,
                    help="if > 0, adaptively adjust distinct seeds per iter to keep ~N steps/iter (clamped by --min-runs..envs*runs_per_env)")
    ap.add_argument("--min-runs", type=int, default=192,
                    help="--target-steps: minimum runs per iteration (rounded to seed-groups x 5 chars)")
    ap.add_argument("--collector-gpu", type=int, default=-1,
                    help="--pool: run a second collector process (its own policy thread, net "
                         "copy and game pool) on this HIP device; -1 = none")
    ap.add_argument("--collector-slots", type=int, default=20)
    ap.add_argument("--collector-allow-display", action="store_true",
                    help="--collector-gpu: allow running the inference-only collector on the display GPU "
                         "(enforces --collector-vram-gb cap with >=3.5 GB desktop headroom)")
    ap.add_argument("--collector-vram-gb", type=float, default=10.0,
                    help="--collector-gpu: VRAM cap in GB for the collector process (default 10 GB)")
    ap.add_argument("--collector-max-graphs", type=int, default=64,
                    help="--collector-gpu: max HIP graphs cached by worker (default 64, shared pool)")
    ap.add_argument("--auto-balance-gpus", action="store_true",
                    help="--collector-gpu: dynamically shift seed groups between GPU 0 and GPU 1 to equalize collect wall time")
    ap.add_argument("--async-collect", action="store_true",
                    help="--collector-gpu: 1-step async pipelining (GPU 0 collects next iter's unsearched whole seed "
                         "groups while GPU 1 trains current iter)")
    ap.add_argument("--async-start-iter", type=int, default=10,
                    help="--async-collect: iteration at which 1-step async pipelining turns on (earlier iters run sync)")
    ap.add_argument("--async-worker-frac", type=float, default=-1.0,
                    help="--async-collect: fraction of unsearched seed groups routed to worker (-1 = all unsearched groups)")
    ap.add_argument("--prefetch-workers", type=int, default=2,
                    help="background CPU threads prefetching make_batch + host slabs during training (0 = sync)")
    ap.add_argument("--reserve-cpus", default="",
                    help="CPUs the --pool games must also avoid (another arm's trainer cores)")
    ap.add_argument("--trainer-cpus", default="",
                    help="pin the trainer to these CPUs (e.g. 0,1,16,17: two V-cache cores with "
                         "their SMT siblings) and keep --pool games off them")
    ap.add_argument("--recycle-runs", type=int, default=25,
                    help="--pool: restart a game process after this many runs")
    ap.add_argument("--collect-timeout", type=float, default=900.0)
    ap.add_argument("--env-restarts", type=int, default=2,
                    help="relaunch a crashed/wedged game process up to N times per iteration "
                         "for the runs it still owes (0 = drop them, the old behaviour)")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--lr-min", type=float, default=0.0,
                    help="if > 0, cosine-decay policy lr from --lr at iter 1 to --lr-min at --iters (or --lr-anneal-iters)")
    ap.add_argument("--lr-anneal-iters", type=int, default=0,
                    help="if > 0, cosine-anneal lr (and ppg_lr/distill_lr) over N iters (clamped at --lr-min) instead of --iters")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.0,
                    help="if > 0, stop PPO epochs early when an epoch's mean approx_kl exceeds this")
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--ent-coef-min", type=float, default=-1.0,
                    help="if >= 0, cosine-anneal ent_coef from --ent-coef at iter 1 to --ent-coef-min at --iters")
    ap.add_argument("--combat-ent-coef", type=float, default=-1.0,
                    help="if >= 0, separate entropy coef for combat decisions (--ent-coef applies to run decisions)")
    ap.add_argument("--combat-ent-coef-min", type=float, default=-1.0,
                    help="if >= 0, cosine-anneal --combat-ent-coef down to this minimum at --iters")
    ap.add_argument("--ent-anneal-iters", type=int, default=0,
                    help="if > 0, cosine-anneal ent_coef/combat_ent_coef/run_logit_l2 over N iters (clamped at min) instead of --iters")
    ap.add_argument("--act-ent-mult", default="",
                    help="optional 3 comma-separated floats scaling entropy coef by act (Act 1, Act 2, Act 3), e.g. 0.5,1.0,1.5")
    ap.add_argument("--act-temp", default="",
                    help="optional 3 comma-separated sampling temperatures by act for combat (and run unless --act-run-temp), e.g. 0.6,0.85,1.0")
    ap.add_argument("--act-run-temp", default="",
                    help="optional 3 comma-separated sampling temperatures by act for non-combat run decisions, e.g. 0.85,1.0,1.0")
    ap.add_argument("--is-clip", type=float, default=2.0,
                    help="max decoupled off-policy importance weight min(c, pi_old(a)/mu(a)) when --act-temp is used (0 = unclipped)")
    ap.add_argument("--run-eps", type=float, default=0.0,
                    help="uniform exploration floor mixed into sampling distribution on non-combat decisions (>=2 legal choices), with exact bounded importance weight is_w = pi/mu")
    ap.add_argument("--adaptive-temp", action="store_true",
                    help="smoothly sharpen --act-temp/--act-run-temp in Act 1/2 as greedy eval a1/a2 climb")
    ap.add_argument("--policy-temp", default="",
                    help="Stage Q exact on-policy temperature by act for combat (3 comma-separated floats, e.g. 0.25,0.22,0.20): "
                         "defines pi_tilde=softmax(z/tau) in BOTH rollout and PPO/PPG updates with is_w==1.0")
    ap.add_argument("--policy-run-temp", default="",
                    help="Stage Q exact on-policy temperature by act for non-combat run decisions (default: --policy-temp)")
    ap.add_argument("--policy-temp-target-ent", default="",
                    help="optional H_c,H_r multi-action normalized entropy targets (e.g. 0.20,0.38); "
                         "auto-tunes --policy-temp / --policy-run-temp between iterations (exact on-policy within each iter)")
    ap.add_argument("--policy-temp-start-iter", type=int, default=1,
                    help="iteration at which --policy-temp / --policy-temp-target-ent activates (earlier iters use T=1.0)")
    ap.add_argument("--policy-temp-warmup-iters", type=int, default=0,
                    help="if > 0, linearly ramp base --policy-temp from 1.0 down to target over N iters from start-iter")
    ap.add_argument("--policy-temp-min", type=float, default=0.08,
                    help="minimum effective policy temperature under --policy-temp-target-ent")
    ap.add_argument("--policy-temp-max", type=float, default=2.5,
                    help="maximum effective policy temperature under --policy-temp-target-ent")
    ap.add_argument("--policy-temp-lr-scale", type=float, default=0.0,
                    help="if > 0 (e.g. 0.5), scale policy LR by min(1.0, min_tau ** exp) to keep AdamW steps in z/tau space smooth")
    ap.add_argument("--logit-rms-scale", default="",
                    help="Stage R scale-invariant per-row centered valid-logit RMS normalization target scale by act for combat "
                         "(3 comma-separated floats, e.g. 3.8,4.0,4.2): z_eff = scale * z_c / sqrt(rms^2 + 0.15^2), exact on-policy is_w==1")
    ap.add_argument("--logit-rms-run-scale", default="",
                    help="Stage R RMS-normalized logit scale by act for non-combat run decisions (e.g. 1.6,1.6,1.6; default: --logit-rms-scale)")
    ap.add_argument("--logit-rms-start-iter", type=int, default=1,
                    help="iteration at which --logit-rms-scale activates (earlier iters use raw logits)")
    ap.add_argument("--logit-rms-warmup-iters", type=int, default=0,
                    help="if > 0, linearly ramp --logit-rms-scale from --logit-rms-init-scale to target over N iters from start-iter")
    ap.add_argument("--logit-rms-init-scale", type=float, default=1.2,
                    help="starting RMS logit scale at warmup start (default 1.2 ~ full exploration)")
    ap.add_argument("--char-focus", type=float, default=0.0,
                    help="if > 0 (e.g. 1.5), allocate extra seed groups to lagging characters based on live per-char EMA progress")
    ap.add_argument("--char-focus-min-a1", type=float, default=0.50,
                    help="minimum greedy eval a1 before --char-focus begins shifting seed groups (0.0 = start immediately once live EMA has all chars)")
    ap.add_argument("--char-focus-min-share", type=float, default=0.08,
                    help="minimum fraction of seed groups kept for leading characters under --char-focus")
    ap.add_argument("--char-focus-max-share", type=float, default=0.40,
                    help="maximum fraction of seed groups allocated to the weakest character under --char-focus")
    ap.add_argument("--char-grad-focus", type=float, default=0.0,
                    help="if > 0 (e.g. 0.5), give lagging characters a bounded extra share in char_row_weights (PPO + distill)")
    ap.add_argument("--search-char-focus", action="store_true",
                    help="dynamically prioritize FightSearch seed groups onto whichever character(s) have the lowest live progress score")
    ap.add_argument("--char-ema-alpha", type=float, default=0.25,
                    help="EMA smoothing rate for live in-run per-character weakest-link tracking")
    ap.add_argument("--val-grad-clip", type=float, default=1.0,
                    help="max grad norm clip for value_head + val_xattn params in --ppg mode (default 1.0)")
    ap.add_argument("--adam-beta2", type=float, default=0.999)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--no-decay-1d", action="store_true",
                    help="exclude 1D params (biases, norms) and embeddings from AdamW weight decay")
    ap.add_argument("--norm-ent", action="store_true",
                    help="normalise Shannon entropy by log(max(2, n_legal)) so 2-choice decisions are not starved")
    ap.add_argument("--run-uni-kl", type=float, default=0.0,
                    help="weight of KL(Uniform || pi) on non-combat decisions with >=2 legal actions "
                         "(non-vanishing gradient prevents Skip/SMITH collapse)")
    ap.add_argument("--run-logit-l2", type=float, default=0.0,
                    help="weight of centered valid-logit L2 on non-combat decisions (>=2 choices) "
                         "to prevent runaway logit saturation without diverging on dominated actions")
    ap.add_argument("--run-logit-l2-min", type=float, default=-1.0,
                    help="if >= 0, cosine-anneal --run-logit-l2 down to this minimum at --iters")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--aux-coef", type=float, default=0.25)
    ap.add_argument("--kl-coef", type=float, default=0.1, help="KL toward the anchor at iter 1")
    ap.add_argument("--kl-run-mult", type=float, default=5.0,
                    help="multiplies the anchor KL on run decisions only (combat keeps --kl-coef); "
                         "1 let run decisions random-walk in long1")
    ap.add_argument("--adv-center", choices=["half", "kind"], default="kind",
                    help="subtract each half's mean advantage, or each decision kind's. 'half' "
                         "left potion_gate a constant -0.25 that pushed allow 97%% -> 83%% in long1")
    ap.add_argument("--adv-char-norm", action="store_true",
                    help="normalise advantages per (half, character) and weight characters equally in PG "
                         "so faster-learning classes (e.g. Defect) cannot dominate the shared trunk")
    ap.add_argument("--adv-exp-beta", type=float, default=0.0,
                    help="if > 0, Stage P AWR/RWR asymmetric advantage shaping (exp(A/beta) normalized per half/char)")
    ap.add_argument("--adv-exp-max", type=float, default=8.0,
                    help="max clip weight for --adv-exp-beta (default 8.0)")
    ap.add_argument("--search-rooms", default="",
                    help="M9: fight search (probe turn search) in these room types while collecting "
                         "(e.g. Elite,Boss); searched decisions act from pi' ~ pi exp(q/tau) and the "
                         "policy is distilled toward pi' instead of a PPO step. Needs --pool and a game "
                         "with the search build (--game-dir)")
    ap.add_argument("--search-k", type=int, default=4)
    ap.add_argument("--search-samples", type=int, default=2)
    ap.add_argument("--search-mass", type=float, default=0.95)
    ap.add_argument("--search-tau", type=float, default=0.01)
    ap.add_argument("--search-target", choices=("legacy", "cq", "cq-gate"), default="legacy",
                    help="fight search target (search.SearchTarget): legacy = pi exp(q/tau) over the simulated "
                         "choices, 0 elsewhere (sharpens onto the top-k every step); cq = completed Q (choices not "
                         "simulated keep their prior); cq-gate = cq only where a sample-split paired t test says the "
                         "best choice beats the policy's mix (needs >= 4 worlds: --search-samples), else the "
                         "decision acts from pi and is a policy-gradient row")
    ap.add_argument("--monster-search-target", choices=("", "legacy", "cq", "cq-gate"), default="",
                    help="fight search target in normal (Monster) rooms ('' = --search-target): cq there stops the "
                         "legacy target's sharpening onto the simulated choices (logs/tgt/fq: half of a normal-room "
                         "row's push)")
    ap.add_argument("--monster-distill-weight", type=float, default=-1.0,
                    help=">= 0: searched normal-room fight rows distil at this weight ON TOP of the other searched "
                         "rows, which keep their weight (the distillation mean counts only them); -1 = off (every "
                         "searched row counts, so normal rooms dilute boss/elite rows: mo_b)")
    ap.add_argument("--search-act-frac", type=float, default=1.0,
                    help="share of fight-searched decisions (Elite/Boss) that ACT from the search policy pi'; the "
                         "rest act from pi's own sample and still distil pi' (DAgger-style: the raw network visits its "
                         "own states in searched rooms). 1 = act from pi' always (lp_b)")
    ap.add_argument("--search-gate-alpha", type=float, default=0.05, choices=(0.1, 0.05, 0.025),
                    help="cq-gate: one-sided significance of the gate's t test")
    ap.add_argument("--search-gate-min-gap", type=float, default=0.001,
                    help="cq-gate: the best choice's mean gain over the policy's mix must reach this (q units; "
                         "0.001 = a 0.1-logit tilt at tau 0.01); smaller consistent edges stay policy-gradient rows")
    ap.add_argument("--search-min-spread", type=float, default=0.0,
                    help="cq mode: require max(q)-min(q) >= this (in normalized leaf units) to emit a distill "
                         "target; flat near-ties keep their normal PPO step instead of diluting distill CE")
    ap.add_argument("--search-prior-floor", type=float, default=0.0,
                    help="Stage W cq mode: after passing --search-min-spread, floor simulated candidates' prior "
                         "probability (e.g. 0.06) so stale 95%% combat habits cannot veto decisive 3-ply search wins")
    ap.add_argument("--fight-hp-label", choices=("total", "remaining"), default="total",
                    help="aux fight_hp_loss label: the whole fight's hp loss on every decision of it (total), or the "
                         "hp still to lose from each decision (remaining; what --search-leaf projected reads)")
    ap.add_argument("--search-leaf", choices=("head", "projected", "value", "hybrid", "fight"), default="head",
                    help="fight search leaf: P(win this fight) x phi_run(hp now) (head), with remaining hp taken off "
                         "(projected), the learned full-run value head directly (value), 50/50 V(s)+fight_win (hybrid), "
                         "or Stage T self-consistent fight-level potential with enemies_cleared > live monotonicity (fight)")
    ap.add_argument("--search-run-frac", type=float, default=1.0,
                    help="fraction of seed groups that run fight search (e.g. 0.125 = 1 in 8 groups; keeps RLOO unbiased)")
    ap.add_argument("--search-start-iter", type=int, default=1,
                    help="iteration at which fight search turns on (earlier iters run pure fast RLOO)")
    ap.add_argument("--search-stop-iter", type=int, default=0,
                    help="if > 0, iteration at which fight search shuts off (Phase 1 bootstrap -> Phase 2 zero-search turbo)")
    ap.add_argument("--search-min-act", type=int, default=0,
                    help="fight search: only search fights with act >= N (1 = Act 2/3 only, skipping solved Act 1)")
    ap.add_argument("--search-boss-min-act", type=int, default=1,
                    help="fight search: minimum 0-based act for --search-boss-all (0 = include Act 1 bosses, 1 = Act 2/3 bosses)")
    ap.add_argument("--search-boss1-stop-a1", type=float, default=0.0,
                    help="fight search: per-character greedy Act-1 clear threshold to taper off Act-1 Boss search (0 = never taper, e.g. 0.78)")
    ap.add_argument("--search-monster-k", type=int, default=0, help="fight search: override top-k on Monster rooms")
    ap.add_argument("--search-monster-samples", type=int, default=0, help="fight search: override worlds on Monster rooms")
    ap.add_argument("--search-monster-act-frac", type=float, default=-1.0,
                    help="fight search: override --search-act-frac on Monster rooms (0.0 = distill-only, zero hallway shift; <0 = use --search-act-frac)")
    ap.add_argument("--search-boss1-k", type=int, default=0, help="fight search: override top-k on Act 1 bosses")
    ap.add_argument("--search-boss1-samples", type=int, default=0, help="fight search: override worlds on Act 1 bosses")
    ap.add_argument("--search-boss1-turns", type=int, default=0, help="fight search: rollout horizon in turns on Act 1 bosses")
    ap.add_argument("--search-boss-k", type=int, default=0, help="fight search: override top-k on Act 2+ bosses (0 = --search-k)")
    ap.add_argument("--search-boss-samples", type=int, default=0, help="fight search: override worlds on Act 2+ bosses (0 = --search-samples)")
    ap.add_argument("--search-boss3-k", type=int, default=0, help="fight search: override top-k on Act 3 bosses")
    ap.add_argument("--search-boss3-samples", type=int, default=0, help="fight search: override worlds on Act 3 bosses")
    ap.add_argument("--search-boss-all", action="store_true",
                    help="fight search: search Boss fights (>= --search-boss-min-act) on 100% of runs (Elites remain gated by --search-run-frac)")
    ap.add_argument("--search-turns", type=int, default=1, help="fight search: default rollout horizon in player turns")
    ap.add_argument("--search-boss-turns", type=int, default=0, help="fight search: rollout horizon in turns on Act 2+ bosses (0 = --search-turns)")
    ap.add_argument("--search-boss3-turns", type=int, default=0, help="fight search: rollout horizon in turns on Act 3 bosses")
    ap.add_argument("--search-mode", choices=("turn", "beam"), default="turn",
                    help="fight search algorithm: 1-ply turn rollout (turn) or Stage U batched multi-ply transposition beam search (beam)")
    ap.add_argument("--search-beam", type=int, default=12,
                    help="beam search: total beam width per world across root candidates (--search-mode beam)")
    ap.add_argument("--search-depth", type=int, default=3,
                    help="beam search: in-turn multi-card branching depth before greedy finish (--search-mode beam)")
    ap.add_argument("--search-skip-prior", type=float, default=0.0,
                    help="fight search: skip searching trivial combat decisions when max(prior) >= this (e.g. 0.90)")
    ap.add_argument("--search-leaf-norm", action="store_true",
                    help="fight search: normalize value/hybrid leaves by fight-invariant win span so search-tau is uniform across Act 1, Act 2, and Act 3")
    ap.add_argument("--collector-search", action="store_true",
                    help="allow --collector-gpu worker on GPU 0 to run --search-rooms and/or --run-search (VinePPO) asynchronously")
    ap.add_argument("--distill-phase", action="store_true",
                    help="run VinePPO + FightSearch distillation in a dedicated full-batch phase after PPO (eliminates 1-row minibatch spikes)")
    ap.add_argument("--distill-epochs", type=int, default=2, help="--distill-phase: epochs over searched rows")
    ap.add_argument("--distill-minibatch", type=int, default=64, help="--distill-phase: minibatch size for mixed macro/combat distill steps (0 = --minibatch)")
    ap.add_argument("--distill-lr", type=float, default=1.5e-4, help="--distill-phase: optimizer lr")
    ap.add_argument("--distill-kl", type=float, default=0.015, help="--distill-phase: stop early if KL exceeds this")
    ap.add_argument("--distill-macro-w", type=float, default=0.5, help="--distill-phase: balance weight on macro VinePPO vs combat FightSearch")
    ap.add_argument("--search-fp16", action="store_true",
                    help="fight search's leaf values and priors in fp16 graphs (search.eval_and_prior; 2.5-4.5x faster than "
                         "eager fp32 at 4-64 rows, |dP| ~1e-6; default fp32)")
    ap.add_argument("--distill-coef", type=float, default=1.0)
    ap.add_argument("--distill-min-den", type=float, default=1.0,
                    help="minimum denominator for inline PPO distillation mean (e.g. 4.0 damps 1-row minibatch spikes)")
    ap.add_argument("--distill-split", action="store_true",
                    help="inline PPO distill: compute macro VinePPO and combat FightSearch means separately so Boss-All combat targets never dilute macro targets")
    ap.add_argument("--distill-act-weights", default=None,
                    help="comma-separated per-act weights for --distill-split (e.g. '1.0,2.5,5.0') so Act 2/3 targets are not diluted by Act 1")
    ap.add_argument("--distill-replay-iters", type=int, default=0,
                    help="AlphaZero-style uniform sliding window of the last K full-run iterations' searched rows, replayed in a fast KL-guarded pass after PPO (0 = off)")
    ap.add_argument("--distill-replay-decay", type=float, default=0.82,
                    help="per-iteration recency weight decay for --distill-replay-iters (age=0 -> 1.0, age=k -> decay^k)")
    ap.add_argument("--distill-replay-epochs", type=int, default=1,
                    help="epochs per iteration in the --distill-replay-iters pass")
    ap.add_argument("--distill-replay-lr", type=float, default=1.2e-4,
                    help="AdamW learning rate for --distill-replay-iters")
    ap.add_argument("--distill-replay-kl", type=float, default=0.015,
                    help="KL early-stop guard (vs post-PPO logits) for --distill-replay-iters")
    ap.add_argument("--distill-replay-macro-w", type=float, default=0.5,
                    help="macro VinePPO vs combat FightSearch loss balance in --distill-replay-iters")
    ap.add_argument("--fight-distill-scale", type=float, default=1.0,
                    help="searched FIGHT rows' distillation weight relative to searched run rows (--distill-coef "
                         "scales both): the stall synthesis puts gated fight targets at ~0.25 while run-search "
                         "distillation carries the run-decision gains (battery D1)")
    ap.add_argument("--no-run-distill", action="store_true",
                    help="ablation: searched run decisions are not distilled (and get no PG step)")
    ap.add_argument("--pg-kinds", default="",
                    help="only these decision kinds take a policy-gradient step (comma list, e.g. "
                         "combat,travel,card_reward,shop); the rest keep their value/aux labels and any search "
                         "target. The 2026-10-27 battery (logs/diag/noise.log) found no detectable PG signal for "
                         "rest, potion_gate and card_select at 96-144 runs, and events need 800-6000 runs per update. "
                         "'' = every kind, 'none' = no kind (distillation and value losses only)")
    ap.add_argument("--no-run-pg", action="store_true",
                    help="ablation: run decisions (all kinds but combat) get no policy-gradient step")
    ap.add_argument("--no-fight-distill", action="store_true",
                    help="ablation: the fight search still acts while collecting, but its fight targets are not "
                         "distilled (searched fight rows get no step; run-decision targets still distil). "
                         "Live v7/v8 drifted fight play -0.03 boss win by it20, with fight distillation driving the "
                         "drift's direction offline (logs/upd/drift_attrib.py)")
    ap.add_argument("--run-search", default="",
                    help="M10: run search on these live decisions while collecting (e.g. "
                         "card_reward,shop,travel,event): options valued by rollouts to the act boss + boss "
                         "playouts; the decision acts from the searched choice and the policy is "
                         "distilled toward the searched policy (runsearch.RunSearcher.target)")
    ap.add_argument("--run-k", type=int, default=3)
    ap.add_argument("--run-cands", choices=("topk", "explore", "diverse"), default="topk",
                    help="options a run search plays out: topk = the policy's top --run-k; explore = the "
                         "top option plus those with prior >= --run-poor-prior (at most --run-k), and on "
                         "--run-explore-eps of searches one option under it (drawn by prior); diverse = "
                         "top-(k-1) by prior plus 1 uniform random remaining option (unlocks shop:remove/relic)")
    ap.add_argument("--run-poor-prior", type=float, default=0.1)
    ap.add_argument("--run-explore-eps", type=float, default=0.1,
                    help="explore cands: share of searches that add a poor option (at a 100%% win rate "
                         "when --run-explore-eps0 is set)")
    ap.add_argument("--run-explore-eps0", type=float, default=None,
                    help="explore cands: the share at a 0%% win rate; it falls linearly to --run-explore-eps "
                         "at 100%%, by the last iteration's fresh-run win rate (0 before the first)")
    ap.add_argument("--run-worlds", type=int, default=4, help="routes: sampled worlds per option")
    ap.add_argument("--run-boss-plays", type=int, default=2, help="routes: boss playouts per world")
    ap.add_argument("--run-deck-plays", type=int, default=8, help="deck changes: boss playouts")
    ap.add_argument("--run-max-live", type=int, default=6, help="slots playing live runs")
    ap.add_argument("--run-w-dmg", type=float, default=0.5)
    ap.add_argument("--run-z", type=float, default=1.0)
    ap.add_argument("--run-frac", type=float, default=1.0,
                    help="fraction of eligible live decisions searched (the rest play unsearched)")
    ap.add_argument("--run-act-frac", default="",
                    help="optional 3 comma-separated VinePPO search fractions by act (e.g. 0.01,0.08,0.25); overrides --run-frac")
    ap.add_argument("--run-act-walk-kinds", default="",
                    help="comma-separated VinePPO kinds that walk all the way to the Act Boss (floors=0) instead of --run-floors (e.g. rest,shop)")
    ap.add_argument("--run-kind-floors", default="",
                    help="per-kind VinePPO floor horizon overrides, e.g. 'rest:6,shop:5' (overrides --run-floors for those kinds)")
    ap.add_argument("--run-dump", default=None, help="jsonl: one line per searched run decision")
    ap.add_argument("--run-acts", default="1",
                    help="run search horizon in act bosses (1 = the next act boss; 2 = through the "
                         "next act to its boss; the final boss always ends it); comma list = per "
                         "act of the decision, e.g. 1,2")
    ap.add_argument("--run-compare-acts", type=int, default=0,
                    help="horizon test: also value every option at this horizon (dumped only)")
    ap.add_argument("--run-rounds", type=int, default=1,
                    help="sequential playouts: up to this many rounds per decision, stopping when "
                         "the leader beats every option by z or cannot at the full budget")
    ap.add_argument("--run-final-margin", type=float, default=0.0,
                    help="run search: a final-boss win is worth 1 - m + m x hp fraction left")
    ap.add_argument("--run-final-plays", type=int, default=0,
                    help="run search: boss playouts per round for final-act deck decisions (0 = deck plays)")
    ap.add_argument("--run-min-act", type=int, default=0, help="run search: only search decisions from this act index on")
    ap.add_argument("--run-verify", action="store_true",
                    help="run search test: each searched decision is replayed once and compared to the live one "
                         "(exactness; no option values, no targets)")
    ap.add_argument("--run-kind-acts", default="",
                    help="run search: kind:acts,... searches that kind only in those act indices, e.g. "
                         "event:0/1/2,rest:1/2 (overrides --run-min-act/--run-max-act for that kind)")
    ap.add_argument("--run-max-act", default="",
                    help="run search: kind:act,... searches that kind only up to that act index (e.g. "
                         "card_reward:0,card_select:0: their act-2/3 values are noise)")
    ap.add_argument("--run-alt-leaf", default="",
                    help='run search dump: also value every rollout with these leaf settings, e.g. {"final_margin": 0}')
    ap.add_argument("--run-value-model", default="",
                    help="run search: a learned run-state value (train_value.py) valuing where walks stop (--run-floors)")
    ap.add_argument("--run-value-refit", action="store_true",
                    help="run search: refit --run-value-model every iteration on its floor-horizon rollouts "
                         "(n-step TD) and live travel decisions (act cleared), alphaslayer/unified/valuefit.py")
    ap.add_argument("--run-v-dmg", type=float, default=0.0,
                    help="whole-run leaf: weight of the share of the act boss's hp removed when it is not beaten "
                         "(partial credit; Queen is beaten 2%%); needs --run-value-refit")
    ap.add_argument("--run-v-future", type=float, default=0.0,
                    help="whole-run leaf: weight of P(clear each later act) from the state (credits choices that "
                         "build for later acts); needs --run-value-refit")
    ap.add_argument("--run-v-heads-after", type=int, default=3,
                    help="whole-run leaf: refit iterations of the extra heads before the search uses them "
                         "(after that, each head while its held-out R2 > 0.02)")
    ap.add_argument("--vfit-head-lr", type=float, default=3e-4,
                    help="whole-run leaf: lr of the extra heads' layers (the trunk keeps --vfit-lr); at 2e-6 "
                         "they never moved (M13 it1-20)")
    ap.add_argument("--vfit-window", type=int, default=6, help="--run-value-refit: iterations of replay")
    ap.add_argument("--vfit-steps", type=int, default=100, help="--run-value-refit: gradient steps per iteration")
    ap.add_argument("--vfit-lr", type=float, default=2e-6,
                    help="--run-value-refit: 150 steps at 5e-5 overfit (held-out CE worse than frozen V); 100 at 2e-6 beat frozen")
    ap.add_argument("--vfit-mc-weight", type=float, default=1.0, help="--run-value-refit: weight of live-run rows")
    ap.add_argument("--run-compare-floors", action="store_true",
                    help="run search dump: also value every floor-horizon arm by a walk to the end of the run (reseeded)")
    ap.add_argument("--run-floors", type=int, default=0,
                    help="run search with --run-value-model: walked rollouts stop after this many map steps")
    ap.add_argument("--run-self-value-leaf", action="store_true",
                    help="run search: use the live UnifiedNet's 64-bin V(s) head (progress scale) as the --run-floors leaf")
    ap.add_argument("--run-target-mode", choices=("gated", "vine"), default="gated",
                    help="run search target: gated (legacy t-stat override) or vine (ungated all-action mirror-descent / VinePPO)")
    ap.add_argument("--run-vine-tau", type=float, default=0.02,
                    help="vine mode: temperature tau for pi'(a) ~ pi(a) exp(clip(Q-V_mix)/tau)")
    ap.add_argument("--run-vine-clip", type=float, default=0.15,
                    help="vine mode: symmetric clip bound on Q(a) - V_mix")
    ap.add_argument("--run-vine-act-frac", type=float, default=0.0,
                    help="vine mode: fraction of searched macro decisions acting from argmax Q instead of raw pi (0 = pure DAgger)")
    ap.add_argument("--run-vine-prior-w", type=float, default=1.0,
                    help="vine mode: weight on log pi(a) for simulated actions (e.g. 0.25 breaks stale Act-1 HEAL/remove prior lock)")
    ap.add_argument("--run-vine-min-spread", type=float, default=0.0,
                    help="Stage W vine mode: require max(Q)-min(Q) >= this to emit a macro distill target (0 = off; prevents entropy inflation on ties)")
    ap.add_argument("--run-vine-prior-floor", type=float, default=0.0,
                    help="Stage W vine mode: after passing --run-vine-min-spread, floor simulated options' prior (e.g. 0.12) "
                         "so stale 99%% HEAL / 95%% card-pick priors cannot veto decisive SMITH / Skip / remove_card Q-wins")
    ap.add_argument("--run-start-iter", type=int, default=1,
                    help="iteration at which --run-search / VinePPO turns on (lets V(s) warm up first)")
    ap.add_argument("--run-path-out", default="",
                    help="run search: append every walked rollout\'s map-step states and outcome here (value training data)")
    ap.add_argument("--run-reseed", action="store_true",
                    help="run search: walked rollouts re-roll randomness from (world, floor) at every room")
    ap.add_argument("--run-compare-reseed", action="store_true",
                    help="run search dump: also play every walked arm with reseeding flipped")
    ap.add_argument("--run-teleport-deck", action="store_true",
                    help="run search: value deck changes by teleporting the deck straight to the act boss "
                         "(one boss fight) instead of walking there (the default)")
    ap.add_argument("--run-compare-walk", action="store_true",
                    help="run search dump: also value every deck decision the other way (teleport vs walk)")
    ap.add_argument("--run-death-leaf", action="store_true",
                    help="run search: a death before the horizon is worth w_dmg x fatal-fight damage x P(win) at its entry (needs the critic)")
    ap.add_argument("--run-min-units", type=int, default=0,
                    help="run search: no option is called better on fewer paired units (worlds/playouts)")
    ap.add_argument("--run-toward-greedy", action="store_true",
                    help="run search: only move a sampled option to the policy's greedy one when that "
                         "beats it, never override the greedy pick (verdict test 2026-10-22)")
    ap.add_argument("--run-futility", type=float, default=1.0,
                    help="run search: before --run-min-units, stop only if t*sqrt(budget/used) < z*this")
    ap.add_argument("--run-deck-worlds", type=int, default=4,
                    help="deck changes with --run-acts > 1: worlds per round")
    ap.add_argument("--run-value-leaf", action="store_true",
                    help="run search leaf = the run critic's P(win) after the horizon boss (needs "
                         "--run-critic; it is refit every iteration, so the leaf improves with it)")
    ap.add_argument("--no-graphs", dest="graphs", action="store_false",
                    help="collection: eager bf16 policy passes instead of recorded GPU graphs (graphrun.py)")
    ap.add_argument("--rollout-ckpt", default="",
                    help="run search: rollouts play this small distilled net (distill_rollout.py), fixed during training")
    ap.add_argument("--rs-threads", type=int, default=0,
                    help="run search: answer rollout decisions on this many worker threads (0 = the server loop)")
    ap.add_argument("--probe-arg", action="append", default=[],
                    help="extra game flag, e.g. --probe-arg=--probe-encode (search_eval.py's speed flags)")
    ap.add_argument("--graph-compile", default="",
                    help="torch.compile mode for the captured inference graphs ('' = eager kernels; "
                         "'default' halves a pass, 'max-autotune-no-cudagraphs' more, slower to compile)")
    ap.add_argument("--batch-timeout", type=float, default=None,
                    help="--pool server: seconds to wait for more requests before a network pass "
                         "(default 0.001 with --search-rooms: rollouts wait on every pass; else 0.004)")
    ap.add_argument("--timer-suspend", action="store_true",
                    help="search polls on a 1 ms timer (old, slower replays) instead of per frame")
    ap.add_argument("--game-dir", default=None, help="game install for the pool (default: the Steam one)")
    ap.add_argument("--restarts", type=int, default=0,
                    help="per iteration, this many extra LIVE runs (no search) resumed from real runs' room-entry "
                         "saves (from the last --restart-pool-iters iterations' live runs, act index "
                         ">= --restart-min-act), each with a fresh hidden future; trained on like any "
                         "run, kept out of the iteration's win stats (needs --run-search: the saves "
                         "ride on its decisions)")
    ap.add_argument("--fight-critic", action="store_true",
                    help="boss fights' P(win this fight) in the potential comes from critic.FightCritic (a logistic "
                         "model on fight features, refit every iteration) instead of the network's fight-win head, "
                         "which saturates within boss fights (needs --run-critic)")
    ap.add_argument("--search-leaf-critic", action="store_true",
                    help="fight search values its leaves' P(win this fight) with critic.FightCritic (refit every "
                         "iteration, as --fight-critic) instead of the fight-win head; with the head 80%% of searched "
                         "fight decisions tie within 0.003, so pi' is pi plus noise (needs --run-critic)")
    ap.add_argument("--search-potion-price", default=None,
                    help="fight search: value the leaves' held potions from this price table (logs/upd/potion_price.py: "
                         "per potion type and act, from the run value model); needs the probe's leaf potions "
                         "(logs/.probe_potleaf.dll). Without it a held potion is worth 0 at a leaf")
    ap.add_argument("--fight-critic-init", default=None,
                    help="FightCritic state to start from (logs/upd/fit_fcrit.py on dumped iterations), so it is "
                         "ready from the first iteration; a resumed run's own .fcritic.pt wins")
    ap.add_argument("--no-boss-pg", action="store_true",
                    help="boss-fight decisions get no policy-gradient step (searched ones still distil): "
                         "the fight-win head saturates within boss fights, so their TD credit lands on the "
                         "last few choices")
    ap.add_argument("--boss-restarts", type=int, default=0,
                    help="grouped boss-entry restarts (stall synthesis 1c): per iteration, this many boss-fight entries "
                         "from recent live runs (SimServe --probe-boss-saves), each restarted in --boss-restart-worlds "
                         "re-rolled worlds x --boss-restart-siblings plays, played to the run's end, no search. Siblings "
                         "share a group: the leave-one-out baseline (ppo.seed_group_baseline, per floor and kind) "
                         "removes their shared luck, and their boss decisions take a policy-gradient step even with "
                         "--no-boss-pg (--boss-restart-pg). Kept out of the iteration's win stats")
    ap.add_argument("--boss-restart-source", choices=("boss", "hard"), default="boss",
                    help="where --boss-restarts' entries come from: boss fights, or HARD fights of any room (SimServe "
                         "--probe-fight-saves): every live fight's entry is held until it ends and kept if the run lost it or "
                         "it cost >= --hard-min-hp of max HP; entries are drawn weighted by hardness (a loss 1, else the HP "
                         "share), so the deaths that end runs get most of the restarts wherever they happen")
    ap.add_argument("--hard-min-hp", type=float, default=0.25)
    ap.add_argument("--boss-restart-worlds", type=int, default=2)
    ap.add_argument("--boss-restart-siblings", type=int, default=4)
    ap.add_argument("--boss-restart-acts", default="0,1,2", help="boss-entry saves from these act indices")
    ap.add_argument("--boss-restart-group", choices=("world", "save"), default="world",
                    help="baseline group: the siblings of one world (shared draws and AI), or all plays of the save")
    ap.add_argument("--boss-restart-search", action="store_true",
                    help="boss-restart runs search their fights (--search-rooms, fight search only, never run search) "
                         "and distil them like live rows: fresh targets from the current network on real runs' boss "
                         "entries, the rare high-stakes states (deep-research #1, 12-01). Off = no search in restarts "
                         "(the 10-21 restore mismatches were the probe's room saves; sim fight search clones the live "
                         "fight)")
    ap.add_argument("--restart-search", action="store_true",
                    help="the --restarts runs (real runs' act-2+ saves) search their fights too (fight search only, as "
                         "--boss-restart-search): fresh targets in act-2/3 elite and boss fights (12-01)")
    ap.add_argument("--no-boss-restart-pg", dest="boss_restart_pg", action="store_false",
                    help="boss-restart runs' boss decisions follow --no-boss-pg like any other")
    ap.add_argument("--restart-min-act", type=int, default=1, help="restarts: from act index >= this (1 = act 2)")
    ap.add_argument("--restart-pool-iters", type=int, default=2, help="restarts: saves kept from this many iterations")
    ap.add_argument("--anchor-eval", action="store_true",
                    help="the KL anchor is the policy at the last evaluation (reset at every --eval-every; "
                         "on a resume between evaluations, loaded from that evaluation's <out>_itN.pt)")
    ap.add_argument("--anchor-lag", type=int, default=0,
                    help="MOVING anchor: the KL is toward the policy from N iterations ago (the "
                         "start of iteration it-N; the resumed policy until N have passed) instead "
                         "of the fixed --anchor. A fixed anchor held long2/td2 at a KL equilibrium "
                         "of ~0.04-0.1 from the start, so gains could not compound. 0 = fixed")
    ap.add_argument("--accum", type=int, default=1,
                    help="minibatches per optimizer step (gradient accumulation): with K times "
                         "the runs per iteration, K keeps the steps per iteration unchanged and "
                         "averages each step over K times the decisions")
    ap.add_argument("--ppg", action="store_true",
                    help="phasic policy gradient (stall synthesis 1a): in the PPO epochs the value and aux heads read "
                         "a detached trunk (their gradients neither move it nor fill its AdamW second moments: the "
                         "2026-10-27 battery measured the policy step at 13%% of its policy-only size with them), "
                         "then an aux phase fits value + aux through the whole net with its own optimizer and a KL "
                         "toward the policy as the phase began")
    ap.add_argument("--ppg-every", type=int, default=1, help="--ppg: aux phase every N iterations (on that iteration's data)")
    ap.add_argument("--ppg-epochs", type=int, default=1, help="--ppg: aux-phase epochs")
    ap.add_argument("--ppg-bc", type=float, default=1.0, help="--ppg: weight of KL(pi_before_phase || pi) in the aux phase")
    ap.add_argument("--ppg-lr", type=float, default=None, help="--ppg: aux-phase learning rate (default --lr)")
    ap.add_argument("--ppg-aux-only", action="store_true",
                    help="--ppg: skip value/aux head forwards & updates during PPO phase; update value/aux solely in PPG phase")
    ap.add_argument("--ppg-replay-iters", type=int, default=1,
                    help="--ppg: keep a sliding ring buffer of the last N iterations' value/aux rows for PPG aux fitting (1 = current iter only)")
    ap.add_argument("--val-per-run", type=int, default=0,
                    help="if > 0, subsample at most N distinct-floor states per run for value/run-aux heads "
                         "(prevents 350-copy run memorization and speeds up PPG aux phase ~40x)")
    ap.add_argument("--anchor-ewma", type=float, default=0.0,
                    help="KL anchor = an exponential moving average of the policy's weights, updated after every "
                         "iteration with this decay (0 = off; e.g. 0.9). A fixed anchor pulls back toward the start "
                         "forever (long2/td2 held at KL 0.04-0.1); a moving one only damps iteration-to-iteration churn")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="keep an EMA of the weights (decay per iteration, e.g. 0.9), saved as <out>_ema<it>.pt with "
                         "every --snap-every snapshot: checkpoints swing +/-0.02 per iteration, an EMA less")
    ap.add_argument("--eval-ema", action="store_true",
                    help="also run greedy eval on the EMA weights at every --snap-every checkpoint (in addition to live weights)")
    ap.add_argument("--kl-anneal", type=int, default=0,
                    help="iterations for the KL to reach 0 (0 = held at --kl-coef)")
    ap.add_argument("--gamma", type=float, default=1.0, help="discount PER FLOOR")
    ap.add_argument("--lam", type=float, default=0.8,
                    help="GAE lambda PER FLOOR (credit horizon ~1/(1-lambda) floors)")
    ap.add_argument("--lam-boot", type=float, default=0.0,
                    help="if > 0, use this per-floor GAE lambda once bootstrapping turns on (keep --lam 1.0 while boot=off)")
    ap.add_argument("--lam-run-boot", type=float, default=0.0,
                    help="if > 0, separate per-floor GAE lambda for non-combat run decisions once bootstrapping turns on (e.g. 1.0 = full-run MC credit for deckbuilding)")
    ap.add_argument("--lam-step", type=float, default=1.0,
                    help="trace decay between decisions on the SAME floor (within a fight). 1 = "
                         "credit the fight's final result; <1 = TD on the fight potential "
                         "(see ppo.compute_targets)")
    ap.add_argument("--lam-step-boot", type=float, default=0.0,
                    help="if > 0, use this within-fight lam_step once bootstrapping turns on (keep --lam-step 1.0 while boot=off)")
    ap.add_argument("--decouple-lam-step", action="store_true",
                    help="do not let lam_step < 1 attenuate the cross-floor carry across fights "
                         "(prevents 0.5**25 credit collapse on run decisions and early turns)")
    ap.add_argument("--combat-local-w", type=float, default=0.0,
                    help="if > 0, blend room/act-centered per-fight outcome + HP preservation into combat advantages")
    ap.add_argument("--combat-local-off-boot", action="store_true",
                    help="turn off --combat-local-w once value bootstrapping turns on")
    ap.add_argument("--combat-local-boot-w", type=float, default=-1.0,
                    help="if >= 0, combat-local weight to keep after bootstrapping activates (overrides --combat-local-off-boot)")
    ap.add_argument("--return-mode", choices=["win", "progress"], default="win",
                    help="full-run terminal return: win (binary Act-3 clear) or progress "
                         "(monotone act/boss-dmg/floor progress + win bonus, works from random weights)")
    ap.add_argument("--win-bonus", type=float, default=2.0,
                    help="--return-mode progress: bonus weight on winning the run (R = (prog + bonus*won)/(1+bonus))")
    ap.add_argument("--floor-weight", type=float, default=0.5,
                    help="--return-mode progress: weight of floor progress term (acts + 0.5*bdmg + floor_w*floors/51)/(3+floor_w)")
    ap.add_argument("--act-weights", default="",
                    help="--return-mode progress: optional comma-separated 3 floats w1,w2,w3 weighting Act 1/2/3 clears & boss dmg (default equal 1,1,1)")
    ap.add_argument("--adaptive-return", action="store_true",
                    help="--return-mode progress: smoothly shift act_weights/win_bonus/floor_weight onto Act 2/3 & wins as greedy eval a1/a2 climb")
    ap.add_argument("--max-batch-tokens", type=int, default=0,
                    help="cap padded minibatch tokens (len(batch) * max_n_tok) to prevent OOMs on late-game states; 0 = off")
    ap.add_argument("--max-batch-quad", type=int, default=0,
                    help="cap quadratic attention budget len(batch) * n_tok * (n_tok + 64) so short combat batches can hit full minibatch while long travel batches stay safe; 0 = off")
    ap.add_argument("--run-critic", action="store_true",
                    help="run potential = P(win) from a small logistic critic refit each "
                         "iteration on past iterations' outcomes (alphaslayer/unified/critic.py), "
                         "instead of w_act*(act+1) + w_hp*hp")
    ap.add_argument("--critic-window", type=int, default=20, help="iterations of replay")
    ap.add_argument("--critic-min-iters", type=int, default=5,
                    help="iterations of data before the critic replaces the hand potential")
    ap.add_argument("--w-combat", type=float, default=0.0,
                    help="old (player hp%% - enemy hp%%) fight term; not continuous at fight "
                         "boundaries, so off by default")
    ap.add_argument("--w-hp", type=float, default=0.1, help="hp%% in the run potential")
    ap.add_argument("--w-act", type=float, default=1 / 3,
                    help="run potential per act (act+1): ~1 at act 3, matching the win reward")
    ap.add_argument("--w-fight", type=float, default=1.0,
                    help="fight potential = (1 - w*(1 - P(win this fight))) * run potential; "
                         "1 = fully multiplicative, continuous at fight boundaries")
    ap.add_argument("--bootstrap", default="auto", choices=["auto", "on", "off"],
                    help="use the value head in GAE. auto: only once its out-of-sample skill "
                         "(EMA over iterations) is positive; before that, V = 0 in every TD error")
    ap.add_argument("--skill-ema", type=float, default=0.2)
    ap.add_argument("--skill-min-iters", type=int, default=8,
                    help="iterations with a measurable skill before auto-bootstrap may switch on")
    ap.add_argument("--skill-threshold", type=float, default=0.05,
                    help="EMA skill that switches auto-bootstrap on. One lucky 48-run batch "
                         "(skill +0.49) pushed a 0 threshold over in shaped2")
    ap.add_argument("--run-weight", type=float, default=0.5)
    ap.add_argument("--kind-weight", default="flat", choices=["equal", "flat", "sqrt"],
                    help="weighting of run decision kinds within the run half of the loss; "
                         "'equal' let rare kinds random-walk in shaped3 (see ppo.group_mean)")
    ap.add_argument("--loop-policy", default="1", help="'1'..'4' fixed, 'smart2'/'smart3' per-decision, or 'adaptive'")
    ap.add_argument("--loop-switch-iter", type=int, default=0,
                    help="if > 0 and --loop-policy is > 1 or smart*, use loop=1 for iters < N and --loop-policy from iter N onward")
    ap.add_argument("--kind-replay", default=None,
                    help="comma-separated decision kinds whose PPO rows from the last --kind-replay-iters iterations join "
                         "each update (gradient accumulation across iterations for kinds below their critical batch)")
    ap.add_argument("--kind-replay-iters", type=int, default=4)
    ap.add_argument("--text-emb", default=None,
                    help="text_emb.py file: entity game-text embeddings enter beside the ID embeddings "
                         "(UnifiedNet text_dim); only when the --init model has none")
    ap.add_argument("--text-init-std", type=float, default=None,
                    help="std for text projection init (default: 0.15 for --init scratch, 0.0 for warm-start)")
    ap.add_argument("--unpool-epow", action="store_true",
                    help="unpool enemy powers into individual transformer tokens (UnifiedNet unpool_epow; --init scratch)")
    ap.add_argument("--block-type", choices=["legacy", "swiglu"], default="legacy",
                    help="transformer block architecture (--init scratch): legacy (GELU/LN) or swiglu (RMSNorm+QK-Norm+SwiGLU)")
    ap.add_argument("--val-bins", type=int, default=1,
                    help="value head bins (--init scratch): 1 = scalar sigmoid BCE, >1 (e.g. 32) = HL-Gauss distributional CE")
    ap.add_argument("--shared-text-proj", action="store_true",
                    help="share ONE BGE text_proj across all 8 entity tables (--init scratch; 8x fewer params, cross-type transfer)")
    ap.add_argument("--ent-slot-emb", action="store_true",
                    help="add learned entity-slot embeddings to ents + unpooled epows (--init scratch; disambiguates identical enemies)")
    ap.add_argument("--rel-policy", action="store_true",
                    help="post-trunk candidate-target gather + relative candidate comparison in policy head (--init scratch)")
    ap.add_argument("--loop-cond", action="store_true",
                    help="loop-step embeddings + gated loop injection in core (--init scratch)")
    ap.add_argument("--split-readout", action="store_true",
                    help="split [VAL]/[FIGHT] + 2 [REG] prefix tokens instead of single [CLS] (--init scratch)")
    ap.add_argument("--cand-attn", action="store_true",
                    help="lightweight 1-layer pairwise self-attention across candidate tokens before policy head (--init scratch)")
    ap.add_argument("--cand-xattn", action="store_true",
                    help="1-layer candidate cross-attention back to state tokens (excluding [VAL]/[FIGHT]) + candidate SwiGLU FFN (--init scratch)")
    ap.add_argument("--film-cond", action="store_true",
                    help="bounded AdaRMSNorm/FiLM conditioning of trunk blocks on [char, decision_kind, room, act] (--init scratch)")
    ap.add_argument("--mlp-num", action="store_true",
                    help="2-layer SiLU MLPs for continuous feature projections instead of 1-layer linear (--init scratch)")
    ap.add_argument("--val-xattn", action="store_true",
                    help="1-layer cross-attention value & fight readout over post-trunk tokens, detached in PPG policy phase (--init scratch)")
    ap.add_argument("--rel-attn-bias", action="store_true",
                    help="learned pairwise structural attention bias (segment pairs + enemy-power-target + card-target edges) (--init scratch)")
    ap.add_argument("--film-boss", action="store_true",
                    help="also include Act boss_emb in --film-cond conditioning (--init scratch)")
    ap.add_argument("--cand-rel-bias", action="store_true",
                    help="relational attention bias inside cand_xattn (segment/card/ent) and cand_attn (same card/ent/self) (--init scratch)")
    ap.add_argument("--d-model", type=int, default=512,
                    help="transformer model width (--init scratch; default 512)")
    ap.add_argument("--heads", type=int, default=8,
                    help="transformer attention heads (--init scratch; default 8)")
    ap.add_argument("--val-res", action="store_true",
                    help="value-residual (v_first) convex mixing from prelude[0] into deeper trunk blocks and loops (--init scratch)")
    ap.add_argument("--deck-summary", action="store_true",
                    help="add 16 GPU-native owned-deck composition aggregates (types, rarities, upgrades, cost curve, dmg/blk/draw) into ctx (--init scratch)")
    ap.add_argument("--combat-summary", action="store_true",
                    help="add GPU-native Osty-soak, per-enemy Doom-lethal, and extended class-deck aggregates into ctx/ents (--init scratch, zero protocol change)")
    ap.add_argument("--compile-trunk", action="store_true",
                    help="torch.compile only the transformer trunk (prelude/core/coda) with dynamic=True (~1.4-1.5x faster)")
    ap.add_argument("--compile-heads", action="store_true",
                    help="also torch.compile _heads_tensors (rel_policy + cand_attn + heads) without compiling _embed_tensors")
    ap.add_argument("--compile-all", action="store_true",
                    help="torch.compile embed + trunk + heads with dynamic=True (requires sync-free pack_n)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed-prefix", default="U4_")
    # ---- combat curriculum (alphaslayer/unified/curriculum.py) ----
    ap.add_argument("--curriculum-every", type=int, default=0,
                    help="every N iterations, add isolated act-2/3 fights on harvested decks, "
                         "targeted at the encounters the model loses most (0 = off)")
    ap.add_argument("--curriculum-fights", type=int, default=120)
    ap.add_argument("--curriculum-acts", default="1,2", help="0-based acts to drill")
    ap.add_argument("--curriculum-mix", default="0.6,0.25,0.15", help="boss,elite,regular")
    ap.add_argument("--curriculum-envs", type=int, default=12, help="deck-server envs per act")
    ap.add_argument("--curriculum-window", type=int, default=6000,
                    help="drill on the most recent N harvested entry decks")
    ap.add_argument("--harvest", default=None,
                    help="JSONL of harvested entry decks (default: <out>.harvest.jsonl)")
    ap.add_argument("--seed-groups", type=int, default=1,
                    help="--pool: play each seed K times per iteration (envs*runs_per_env/K "
                         "distinct seeds)")
    ap.add_argument("--group-baseline", action="store_true",
                    help="subtract the leave-one-out mean advantage of the other plays of the "
                         "same seed (ppo.seed_group_baseline)")
    ap.add_argument("--group-baseline-mode", choices=["cell", "run", "act", "floor"], default="cell",
                    help="cell = per (group, floor, kind); run = trajectory-level RLOO; act = per-act-entry RLOO; floor = per-floor LOO sibling baseline (fallback to act)")
    ap.add_argument("--seed-block", type=int, default=0,
                    help="--pool: keep a block of --block-seeds seeds for N iterations, each "
                         "played once per character per iteration (replaces envs x runs-per-env)")
    ap.add_argument("--block-seeds", type=int, default=20)
    ap.add_argument("--history-baseline", action="store_true",
                    help="subtract the mean advantage of EARLIER plays of the same seed x "
                         "character at the same floor and kind (ppo.HistoryBaseline)")
    ap.add_argument("--snap-every", type=int, default=0,
                    help="also keep the policy every N iterations (model only, *_snapN.pt): the CRN gate's checkpoints")
    ap.add_argument("--eval-every", type=int, default=50,
                    help="--pool: every N iterations, play the fixed evaluation seeds with the "
                         "current policy (no training on them) and log an 'eval' line; 0 = never. "
                         "With --seed-block it must be a multiple of the block, so an evaluation "
                         "never splits a block's replays")
    ap.add_argument("--eval-sample", action="store_true",
                    help="evaluate with the sampling policy (default: greedy, top action; "
                         "sampling made one checkpoint's act-1 rate vary by 0.03 on identical seeds)")
    ap.add_argument("--eval-iters", type=int, default=5,
                    help="evaluation size in batches of envs x --eval-runs-per-env runs (5 = 480)")
    ap.add_argument("--eval-runs-per-env", type=int, default=4,
                    help="fixed, NOT --runs-per-env, so every arm evaluates on the same seeds")
    ap.add_argument("--eval-only", action="store_true",
                    help="--pool: evaluate the starting checkpoint on the fixed seeds and exit")
    ap.add_argument("--eval-combat-from", default=None,
                    help="evaluation: combat decisions from THIS checkpoint, run decisions from the "
                         "evaluated one (a hybrid that shows which half of a change moved the result)")
    ap.add_argument("--eval-potions-from", default=None,
                    help="evaluation: every potion decision (potion_gate, and drinking in combat) from THIS "
                         "checkpoint; the rest from the evaluated one")
    ap.add_argument("--eval-search", action="store_true",
                    help="evaluation: combat decisions in --search-rooms play the fight search's pick (argmax of "
                         "pi' ~ pi exp(q / tau)) instead of the bare policy's (is the search better than what it teaches?)")
    ap.add_argument("--eval-search-leaf-from", default=None,
                    help="fight search values its leaves with THIS checkpoint's fight-win head (prior and "
                         "rollouts stay the evaluated net's); a diagnostic for --eval-search")
    ap.add_argument("--eval-alt-kinds", default="combat",
                    help="--eval-combat-from answers these decision kinds (comma list) instead of combat")
    ap.add_argument("--dump-steps", default=None,
                    help="directory: save each iteration's encoded steps + targets (.npz) for "
                         "offline credit/value analysis")
    ap.add_argument("--collect-only", action="store_true",
                    help="collect (and dump) without updating or checkpointing the model")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--infer-device", default="",
                    help="a second GPU for the run-search rollout workers (--rs-threads): their own copy of the "
                         "rollout net there, refreshed from the trained one before every collection. Collection "
                         "is GPU-bound on one card (2026-10-29). A display card is allowed here, VRAM-capped")
    ap.add_argument("--infer-vram-gb", type=float, default=10.0,
                    help="--infer-device: this process's VRAM cap there (headroom for a desktop on that card)")
    a = ap.parse_args()

    if a.seed_block and a.eval_every and a.eval_every % a.seed_block:
        raise SystemExit(f"--eval-every {a.eval_every} would split a {a.seed_block}-iteration "
                         f"seed block; use a multiple of {a.seed_block}")
    if a.search_leaf in ("projected", "fight") and a.fight_hp_label != "remaining":
        raise SystemExit(f"--search-leaf {a.search_leaf} reads the fight_hp_loss head as hp still to lose: "
                         "train it that way (--fight-hp-label remaining)")
    if a.anchor_ewma > 0 and (a.anchor_lag or a.anchor_eval):
        raise SystemExit("--anchor-ewma replaces --anchor-lag / --anchor-eval: pass one")
    if a.anchor_eval and not a.eval_every and a.kl_coef > 0:
        print("WARNING: --anchor-eval with --eval-every 0 never resets the KL anchor (stays frozen at --init)",
              flush=True)
    if a.search_target == "cq-gate" and a.search_rooms and a.search_samples < 4:
        raise SystemExit("--search-target cq-gate needs --search-samples >= 4 (2 select the best choice, "
                         "2+ test it; with 2 the gate has no degrees of freedom)")
    if (a.seed_groups > 1 or a.seed_block) and not a.pool:
        raise SystemExit("--seed-groups needs --pool (the run queue assigns seeds per run)")
    if a.ppg_aux_only and not a.ppg:
        raise SystemExit("--ppg-aux-only requires --ppg")
    def _parse3(spec: str | None, flag: str):
        if not spec or not spec.strip():
            return None
        ps = [float(x) for x in spec.split(",") if x.strip()]
        if len(ps) != 3:
            raise SystemExit(f"{flag} must be 3 comma-separated floats")
        return tuple(ps)

    act_weights = _parse3(a.act_weights, "--act-weights")
    act_temp = _parse3(a.act_temp, "--act-temp")
    act_run_temp = _parse3(a.act_run_temp, "--act-run-temp")
    policy_temp = _parse3(a.policy_temp, "--policy-temp")
    policy_run_temp = _parse3(a.policy_run_temp, "--policy-run-temp")
    logit_rms_scale = _parse3(a.logit_rms_scale, "--logit-rms-scale")
    logit_rms_run_scale = _parse3(a.logit_rms_run_scale, "--logit-rms-run-scale")
    pt_target_ent = None
    if a.policy_temp_target_ent and a.policy_temp_target_ent.strip():
        ps_e = [float(x) for x in a.policy_temp_target_ent.split(",") if x.strip()]
        if len(ps_e) != 2:
            raise SystemExit("--policy-temp-target-ent must be 2 comma-separated floats (H_combat,H_run)")
        pt_target_ent = (ps_e[0], ps_e[1])
    act_ent_mult = _parse3(a.act_ent_mult, "--act-ent-mult")
    distill_act_weights = _parse3(a.distill_act_weights, "--distill-act-weights")
    use_stable_attention()
    torch.set_float32_matmul_precision("high")
    dev = torch.device(a.device)
    refuse_display_gpu(dev)
    vocab = FT.Vocab(json.load(open(os.path.join(HERE, "vocab_m1.json"))))

    if a.init == "scratch":
        tdim = int(np.load(a.text_emb)["cards"].shape[1]) if a.text_emb else 0
        t_std = 0.15 if a.text_init_std is None else a.text_init_std
        net = UnifiedNet(vocab.sizes, d=a.d_model, heads=a.heads, text_dim=tdim, text_init_std=t_std,
                         unpool_epow=a.unpool_epow, block_type=a.block_type,
                         val_bins=a.val_bins, shared_text_proj=a.shared_text_proj,
                         ent_slot_emb=a.ent_slot_emb, rel_policy=a.rel_policy,
                         loop_cond=a.loop_cond, split_readout=a.split_readout,
                         cand_attn=a.cand_attn, cand_xattn=a.cand_xattn,
                         film_cond=a.film_cond, mlp_num=a.mlp_num,
                         val_xattn=a.val_xattn, rel_attn_bias=a.rel_attn_bias,
                         film_boss=a.film_boss, cand_rel_bias=a.cand_rel_bias,
                         val_res=a.val_res, deck_summary=a.deck_summary,
                         combat_summary=a.combat_summary).to(dev)
        if a.text_emb:
            net.load_text(a.text_emb)
        ck = {"sizes": dict(vocab.sizes), "cfg": dict(net.cfg)}
    else:
        net, ck = load_net(a.init, dev, a.text_emb)
    if a.loop_policy.isdigit():
        SR.LOOP = int(a.loop_policy)       # fight search's prior and leaves at the policy's depth
    elif a.loop_policy.startswith("smart"):
        SR.LOOP = int(a.loop_policy[5:])
    anchor = None
    if a.kl_coef > 0:
        if a.anchor is None and a.init == "scratch":
            anchor = copy.deepcopy(net).to(dev)
        else:
            anchor, _ = load_net(a.anchor or a.init, dev)
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
    def _make_adamw(lr_, exclude_prefixes=()):
        kw = dict(lr=lr_, betas=(0.9, a.adam_beta2), eps=a.adam_eps)
        named = [(n_, p_) for n_, p_ in net.named_parameters()
                 if not (exclude_prefixes and n_.startswith(exclude_prefixes))]
        if a.no_decay_1d:
            dec, nodec = [], []
            for n_, p_ in named:
                if (p_.ndim < 2 or "_emb." in n_ or "norm" in n_ or n_.startswith(("ent_slot.", "loop_step_emb."))
                        or ((logit_rms_scale is not None or logit_rms_run_scale is not None) and n_.startswith("policy_head."))
                        or n_ in ("seg", "cls", "epow_seg", "prefix_toks", "val_xattn_q", "rel_seg_bias", "cx_seg_bias")):
                    nodec.append(p_)
                else:
                    dec.append(p_)
            params = [{"params": dec, "weight_decay": 0.01}, {"params": nodec, "weight_decay": 0.0}]
        else:
            params = [p_ for _, p_ in named]
            kw["weight_decay"] = 0.01
        if dev.type == "cuda":
            try:
                return torch.optim.AdamW(params, fused=True, **kw)
            except Exception:
                pass
        return torch.optim.AdamW(params, **kw)
    opt = _make_adamw(a.lr, exclude_prefixes=("value_head.", "val_xattn_", "aux.") if a.ppg_aux_only else ())
    # PPG's aux phase has its own optimizer: its moments never mix with the policy phase's
    opt_aux = _make_adamw(a.ppg_lr or a.lr) if a.ppg else None
    opt_distill = (_make_adamw(a.distill_lr if a.distill_phase else a.distill_replay_lr,
                               exclude_prefixes=("value_head.", "val_xattn_", "aux.") if a.ppg_aux_only else ())
                   if (a.distill_phase or a.distill_replay_iters > 0) else None)
    ema = None
    if a.ema_decay > 0:
        ema = {k: v.detach().float().clone() for k, v in net.state_dict().items()}
    start = 1
    resumed_skill = (None, 0)
    steps_per_run_ema = [None]
    last_eval_stats = [None, None]
    last_eval_char_scores: dict[str, float] = {}
    last_eval_char_a1: dict[str, float] = {}
    live_char_ema: dict[str, dict[str, float]] = {}
    pt_scales = [1.0, 1.0]
    if a.resume and os.path.exists(a.out):
        st = torch.load(a.out, map_location=dev, weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if opt_aux is not None and st.get("opt_aux") is not None:
            opt_aux.load_state_dict(st["opt_aux"])
        if opt_distill is not None and st.get("opt_distill") is not None:
            opt_distill.load_state_dict(st["opt_distill"])
        if a.anchor_ewma > 0 and anchor is not None and st.get("anchor") is not None:
            anchor.load_state_dict(st["anchor"])
        if ema is not None and st.get("ema") is not None:
            ema = {k: v.to(dev) for k, v in st["ema"].items()}
        if st.get("skill_ema") is not None:
            resumed_skill = (st["skill_ema"], int(st.get("skill_n", 0)))
        if st.get("steps_per_run_ema") is not None:
            steps_per_run_ema[0] = float(st["steps_per_run_ema"])
        if st.get("last_eval_a1") is not None:
            last_eval_stats[0] = float(st["last_eval_a1"])
        if st.get("last_eval_a2") is not None:
            last_eval_stats[1] = float(st["last_eval_a2"])
        if isinstance(st.get("last_eval_char_scores"), dict):
            last_eval_char_scores.update({str(k): float(v) for k, v in st["last_eval_char_scores"].items()})
        if isinstance(st.get("last_eval_char_a1"), dict):
            last_eval_char_a1.update({str(k): float(v) for k, v in st["last_eval_char_a1"].items()})
        if isinstance(st.get("live_char_ema"), dict):
            for ch_k, ch_v in st["live_char_ema"].items():
                if isinstance(ch_v, dict):
                    live_char_ema[str(ch_k)] = {str(mk): float(mv) for mk, mv in ch_v.items()}
        if isinstance(st.get("pt_scales"), (list, tuple)) and len(st["pt_scales"]) == 2:
            pt_scales[0], pt_scales[1] = float(st["pt_scales"][0]), float(st["pt_scales"][1])
        start = st["iter"] + 1
        print(f"resumed from {a.out} at iteration {start}", flush=True)
    if a.compile_trunk or a.compile_heads or a.compile_all:
        net.compile_trunk("default", full=a.compile_all, compile_heads=a.compile_heads)
    print(f"unified net {param_count(net) / 1e6:.1f}M cfg {net.cfg}; init {a.init}; "
          f"loop policy {a.loop_policy}; compile_trunk={a.compile_trunk} compile_heads={a.compile_heads} compile_all={a.compile_all}", flush=True)

    harvest_path = a.harvest or a.out + ".harvest.jsonl"
    harvest = []
    if os.path.exists(harvest_path):
        with open(harvest_path) as fh:
            harvest = [json.loads(l) for l in fh if l.strip()][-a.curriculum_window:]
    stats = CU.EncounterStats()
    last_player = {}          # env -> player dict of its last run-level decision
    cur_acts = tuple(int(x) for x in a.curriculum_acts.split(",") if x.strip())
    cur_mix = tuple(float(x) for x in a.curriculum_mix.split(","))

    arm = os.path.basename(a.out).split(".")[0]
    game_cpus = None
    if a.trainer_cpus:
        mine_cpus = {int(c) for c in a.trainer_cpus.split(",")}
        os.sched_setaffinity(0, mine_cpus)
        reserved = {int(c) for c in a.reserve_cpus.split(",") if c.strip()}
        game_cpus = sorted(set(range(os.cpu_count())) - mine_cpus - reserved)
    pool = None
    os.environ["ALPHASLAYER_ENGINE"] = a.engine       # the collector process inherits it
    if a.engine == "sim" and not a.pool:
        raise SystemExit("--engine=sim plays through the run pool: pass --pool N (or --engine=game)")
    if a.pool:
        if a.run_search and a.collector_gpu >= 0 and not a.collector_search:
            raise SystemExit("--run-search does not support --collector-gpu without --collector-search")
        p_args = SR.probe_args(a.search_rooms, a.search_mode, a.search_k, a.search_mass,
                               a.search_samples, frame_suspend=not a.timer_suspend,
                               min_act=a.search_min_act, boss_min_act=a.search_boss_min_act,
                               monster_k=a.search_monster_k, monster_samples=a.search_monster_samples,
                               boss1_k=a.search_boss1_k, boss1_samples=a.search_boss1_samples,
                               boss1_turns=a.search_boss1_turns,
                               boss_k=a.search_boss_k,
                               boss_samples=a.search_boss_samples, boss3_k=a.search_boss3_k,
                               boss3_samples=a.search_boss3_samples, boss_all=a.search_boss_all,
                               turns=a.search_turns, boss_turns=a.search_boss_turns,
                               boss3_turns=a.search_boss3_turns, skip_prior=a.search_skip_prior,
                               beam=a.search_beam if a.search_mode == "beam" else 0,
                               depth=a.search_depth if a.search_mode == "beam" else 0)
        if a.run_search:
            p_args += [x for x in ["--probe-fight-restore", f"--probe-run-search={a.run_search}"]
                       if x not in p_args]
        p_args += [x for x in a.probe_arg if x not in p_args]
        if a.boss_restarts:
            if a.engine != "sim":
                raise SystemExit("--boss-restarts needs the sim engine (SimServe --probe-boss-saves)")
            p_args.append("--probe-boss-saves" if a.boss_restart_source == "boss" else "--probe-fight-saves")
        pool = RunPool(engine=a.engine, n_envs=a.pool, act_cap=a.act_cap, recycle_runs=a.recycle_runs, nice=a.pool_nice,
                       cpus=game_cpus,
                       **({"game_dir": os.path.abspath(a.game_dir)} if a.game_dir else {}),
                       extra_args=p_args,
                       batch_timeout=a.batch_timeout if a.batch_timeout is not None
                       else (0.001 if a.search_rooms or a.run_search else 0.004),
                       out_dir=f"/tmp/alphaslayer_pool_{arm}_")
        # Tear the pool down on any exit, including SIGTERM (earlyoom), so no game outlives us.
        import atexit
        atexit.register(pool.close)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    skill_ema, skill_n = resumed_skill          # EMA of the value head's out-of-sample Brier skill
    hist_bl = None
    hist_path = a.out + ".seedhist.pt"
    if a.history_baseline:
        if not a.seed_block:
            raise SystemExit("--history-baseline needs --seed-block")
        hist_bl = P.HistoryBaseline()
        if a.resume and os.path.exists(hist_path):
            hist_bl.__dict__.update(torch.load(hist_path, weights_only=False))
    critic = None
    critic_path = a.out + ".critic.pt"
    if a.run_critic:
        critic = RunCritic(n_boss=256, window=a.critic_window)
        if a.resume and os.path.exists(critic_path):
            critic.__dict__.update(torch.load(critic_path, weights_only=False))
            critic.window = a.critic_window       # the saved one would override the flag
            print(f"run critic resumed: {len(critic.buf)} iterations of replay", flush=True)
    fcrit = None
    fcrit_path = a.out + ".fcritic.pt"
    if a.fight_critic or a.search_leaf_critic:
        if not a.run_critic:
            raise SystemExit("--fight-critic / --search-leaf-critic need --run-critic (the critic refits there)")
        fcrit = FightCritic()
        if a.resume and os.path.exists(fcrit_path):
            fcrit.__dict__.update(torch.load(fcrit_path, weights_only=False))
            print(f"fight critic resumed: {len(fcrit.buf)} iterations of replay", flush=True)
        elif a.fight_critic_init:
            fcrit.__dict__.update(torch.load(a.fight_critic_init, weights_only=False))
            print(f"fight critic from {a.fight_critic_init}: {len(fcrit.buf)} iterations of replay", flush=True)

    ptime = collections.defaultdict(float)     # where the policy callback spends its time

    def learner_sink(buf, idx, kind, obs, legal, act, logp, v, loop, p_fight, enc=None, target=None, is_w=1.0):
        if kind != "combat":
            last_player[idx] = obs.get("player", obs)
        buf.add(idx, kind, obs, legal, act, logp, v, loop, p_fight=p_fight, enc=enc, target=target, is_w=is_w)

    graphs = None
    if a.graphs:
        from alphaslayer.unified.graphrun import GraphRunner
        graphs = GraphRunner(net, dev, max_graphs=a.pool_max_graphs, compile_mode=a.graph_compile or None, share_pool=True)       # replays read the live weights: updates need no recapture

    # M10: run search (shop, card reward, route); its rollouts play the greedy policy
    rsr = None
    vfit_path = a.out + ".value.pt"
    if a.run_search:
        if not a.pool:
            raise SystemExit("--run-search needs --pool")
        if a.run_value_leaf and critic is None:
            raise SystemExit("--run-value-leaf needs --run-critic")
        greedy_run = make_policy(net, vocab, dev, a.bf16, a.loop_policy, lambda *x: None, greedy=True,
                                 graphs=graphs)
        # rollouts may play a small distilled net (distill_rollout.py); live play keeps net
        rnet, rloop, rgraphs = net, a.loop_policy, graphs
        if a.rollout_ckpt:
            rnet, rloop = load_net(a.rollout_ckpt, dev)[0].eval(), "1"
            if a.graphs:
                from alphaslayer.unified.graphrun import GraphRunner
                rgraphs = GraphRunner(rnet, dev, compile_mode=a.graph_compile or None)
        run_act_frac = tuple(float(x) for x in a.run_act_frac.split(",")) if a.run_act_frac else None
        run_act_walk_kinds = tuple(k.strip() for k in a.run_act_walk_kinds.split(",") if k.strip()) if a.run_act_walk_kinds else ()
        run_kind_floors = ({k.strip(): int(v.strip()) for k, v in (x.split(":") for x in a.run_kind_floors.split(",") if x.strip())}
                           if a.run_kind_floors else {})
        rsr = RunSearcher(net, vocab, dev, make_greedy_actions(rnet, vocab, dev, a.bf16, rloop, rgraphs),
                          kinds=a.run_search.split(","), k=a.run_k, worlds=a.run_worlds,
                          boss_plays=a.run_boss_plays, deck_plays=a.run_deck_plays,
                          max_live=a.run_max_live, w_hp=a.w_hp, w_act=a.w_act, w_dmg=a.run_w_dmg,
                          z=a.run_z, dump=a.run_dump, frac=a.run_frac, act_frac=run_act_frac, act_walk_kinds=run_act_walk_kinds, kind_floors=run_kind_floors, verify=a.run_verify, acts=[int(x) for x in a.run_acts.split(',')],
                          compare_acts=a.run_compare_acts or None, rounds=a.run_rounds,
                          deck_worlds=a.run_deck_worlds, min_units=a.run_min_units, futility=a.run_futility, toward_greedy=a.run_toward_greedy, death_leaf=a.run_death_leaf, final_margin=a.run_final_margin,
                          final_plays=a.run_final_plays or None, min_act=a.run_min_act, kind_acts=parse_kind_acts(a.run_kind_acts),
                          max_act={k: int(v) for k, v in (x.split(":") for x in a.run_max_act.split(",") if x)},
                          alt_leaf=json.loads(a.run_alt_leaf) if a.run_alt_leaf else None,
                          walk_deck=not a.run_teleport_deck, reseed=a.run_reseed, compare_reseed=a.run_compare_reseed, path_out=a.run_path_out or None,
                          value_net=(net if a.run_self_value_leaf else (load_net(a.run_value_model, dev)[0].eval() if a.run_value_model else None)),
                          floors=a.run_floors, compare_floors=a.run_compare_floors,
                          v_dmg=a.run_v_dmg, v_future=a.run_v_future, compare_walk=a.run_compare_walk, critic=critic if a.run_value_leaf else None,
                          cands=a.run_cands, poor_prior=a.run_poor_prior, explore_eps=a.run_explore_eps,
                          explore_eps0=a.run_explore_eps0,
                          cand_seed=zlib.crc32(a.seed_prefix.encode()),
                          leaf_mode="progress_value" if a.run_self_value_leaf else "default",
                          return_mode=a.return_mode, win_bonus=a.win_bonus, floor_w=a.floor_weight, act_weights=act_weights,
                          target_mode=a.run_target_mode, vine_tau=a.run_vine_tau,
                          vine_clip=a.run_vine_clip, vine_act_frac=a.run_vine_act_frac,
                          vine_prior_w=a.run_vine_prior_w,
                          vine_min_spread=a.run_vine_min_spread,
                          vine_prior_floor=a.run_vine_prior_floor)
        if a.run_value_refit:
            if not (rsr.value_net is not None and a.run_floors > 0):
                raise SystemExit("--run-value-refit needs --run-value-model and --run-floors")
            from alphaslayer.unified.valuefit import ValueRefit
            rsr.vfit = ValueRefit(rsr.value_net, vocab, dev, window=a.vfit_window, steps=a.vfit_steps,
                                  lr=a.vfit_lr, mc_weight=a.vfit_mc_weight,
                                  heads=bool(a.run_v_dmg or a.run_v_future), head_lr=a.vfit_head_lr)
            from alphaslayer.unified.valuefit import HEADS_V
            fresh_heads = rsr.vfit.heads
            if a.resume and os.path.exists(vfit_path):
                vs = torch.load(vfit_path, map_location=dev, weights_only=False)
                rsr.value_net.load_state_dict(vs["model"])
                # a heads state from before HEADS_V (one optimizer group, heads never fit): keep
                # the model, restart the heads, their optimizer and their warmup
                if not rsr.vfit.heads or vs.get("heads_v") == HEADS_V:
                    rsr.vfit.opt.load_state_dict(vs["opt"])
                    rsr.vfit.iters = vs.get("iters", 0) if vs.get("heads") == rsr.vfit.heads else 0
                    rsr.vfit.r2 = vs.get("r2", {})
                    fresh_heads = False
                print("run value model resumed from " + vfit_path
                      + ("; extra heads restarted" if fresh_heads else ""), flush=True)
            if fresh_heads:
                rsr.vfit.reinit_heads()
            set_v_gates(rsr, a)
        if graphs is not None and rsr.value_net is not None:
            # the leaf value of every finished rollout (~25k per iteration) from a graph replay
            from alphaslayer.unified.graphrun import GraphRunner
            rsr.value_graphs = GraphRunner(rsr.value_net, dev, compile_mode=a.graph_compile or None)
        if a.rs_threads > 0:
            # rollout decisions answered on worker threads (RunPool RollWorkers), each with its
            # own graphs and CUDA stream; replays read the live weights like the main runner's
            from alphaslayer.unified.graphrun import GraphRunner
            # the interpreter lock passes between the server loop and the rollout threads at most
            # every switch interval (default 5 ms, a rollout pass is ~2 ms): shorten it
            sys.setswitchinterval(float(os.environ.get("ALPHASLAYER_SWITCH_INTERVAL", sys.getswitchinterval())))
            wdev, wnet = dev, rnet
            if a.infer_device:
                # the workers' own copy of the rollout net on the second GPU (RunSearcher.sync_workers
                # refreshes it before each collection)
                wdev = torch.device(a.infer_device)
                # allowed on a display card (Kyler 2026-10-29: the old desktop crashes were VRAM OOM; capped
                # below); the main device keeps its guard, so a swapped device order cannot train there
                refuse_display_gpu(wdev, allow=True)
                tot = torch.cuda.get_device_properties(wdev).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1.0, a.infer_vram_gb * 1e9 / tot), wdev)
                wnet = copy.deepcopy(rnet).to(wdev).eval()

                def sync_workers(src=rnet, dst=wnet):
                    with torch.no_grad():
                        for p_d, p_s in zip(dst.state_dict().values(), src.state_dict().values()):
                            p_d.copy_(p_s)
                    torch.cuda.synchronize(wdev)
                rsr.sync_workers = sync_workers
                print(f"rollout workers on {wdev} ({torch.cuda.get_device_name(wdev)}, "
                      f"VRAM cap {a.infer_vram_gb:.0f} GB)", flush=True)
            rsr.policy_workers = [make_greedy_actions(wnet, vocab, wdev, a.bf16, rloop,
                                                      GraphRunner(wnet, wdev, compile_mode=a.graph_compile or None)
                                                      if a.graphs else None)
                                  for _ in range(a.rs_threads)]
            for f_ in rsr.policy_workers:
                f_.device = wdev                 # RollWorkers: the thread's device and stream

    s_target = SR.SearchTarget(a.search_target, a.search_tau, a.search_gate_alpha,
                               a.search_gate_min_gap, min_spread=a.search_min_spread,
                               prior_floor=a.search_prior_floor) if a.search_rooms else None
    room_targets = ({"Monster": SR.SearchTarget(a.monster_search_target, a.search_tau, a.search_gate_alpha,
                                                a.search_gate_min_gap, min_spread=a.search_min_spread,
                                                prior_floor=a.search_prior_floor)}
                    if a.search_rooms and a.monster_search_target else None)

    cur_loop_policy = [a.loop_policy]
    cur_iter_ref = [start]

    def _search_active_iter(it_num: int) -> bool:
        return bool(a.search_rooms) and int(it_num) >= a.search_start_iter and (
            a.search_stop_iter <= 0 or int(it_num) < a.search_stop_iter)

    def _active_temps(it_num: int | None = None):
        rms_c_, rms_r_ = _active_logit_rms_scales(it_num)
        if rms_c_ is not None or rms_r_ is not None:
            return None, None
        pt_c_, pt_r_ = _active_policy_temps(it_num)
        if pt_c_ is not None or pt_r_ is not None:
            return None, None
        if a.adaptive_temp:
            return P.adaptive_act_temp(last_eval_stats[0], last_eval_stats[1], act_temp, act_run_temp)
        return act_temp, act_run_temp

    def _active_policy_temps(it_num: int | None = None):
        if policy_temp is None and policy_run_temp is None and pt_target_ent is None:
            return None, None
        it_ = cur_iter_ref[0] if it_num is None else int(it_num)
        if it_ < a.policy_temp_start_iter:
            return None, None
        bc = policy_temp if policy_temp is not None else (1.0, 1.0, 1.0)
        br = policy_run_temp if policy_run_temp is not None else bc
        if a.policy_temp_warmup_iters > 0:
            w_f = min(1.0, max(0.0, (it_ - a.policy_temp_start_iter + 1) / float(a.policy_temp_warmup_iters)))
            bc = tuple(1.0 + w_f * (x - 1.0) for x in bc)
            br = tuple(1.0 + w_f * (x - 1.0) for x in br)
        lo, hi = float(a.policy_temp_min), float(a.policy_temp_max)
        tc = tuple(round(min(hi, max(lo, x * pt_scales[0])), 4) for x in bc)
        tr = tuple(round(min(hi, max(lo, x * pt_scales[1])), 4) for x in br)
        return tc, tr

    def _active_logit_rms_scales(it_num: int | None = None):
        if logit_rms_scale is None and logit_rms_run_scale is None:
            return None, None
        it_ = cur_iter_ref[0] if it_num is None else int(it_num)
        if it_ < a.logit_rms_start_iter:
            return None, None
        sc = logit_rms_scale if logit_rms_scale is not None else (1.0, 1.0, 1.0)
        sr = logit_rms_run_scale if logit_rms_run_scale is not None else sc
        if a.logit_rms_warmup_iters > 0:
            w_f = min(1.0, max(0.0, (it_ - a.logit_rms_start_iter) / float(a.logit_rms_warmup_iters)))
            s0 = float(a.logit_rms_init_scale)
            sc = tuple(round(s0 + w_f * (x - s0), 4) for x in sc)
            sr = tuple(round(s0 + w_f * (x - s0), 4) for x in sr)
        return sc, sr

    def act_policy(kinds, obs, legal, idxs, buf, qs=None, rolls=None, q_samples=None):
        eff_tc, eff_tr = _active_temps()
        eff_pt_c, eff_pt_r = _active_policy_temps()
        eff_rms_c, eff_rms_r = _active_logit_rms_scales()
        return make_policy(net, vocab, dev, a.bf16, cur_loop_policy[0],
                           lambda *x: learner_sink(buf, *x), ptime,
                           search_tau=a.search_tau if _search_active_iter(cur_iter_ref[0]) else None,
                           graphs=graphs, run_search=rsr, search_target=s_target, room_targets=room_targets,
                           search_act_frac=a.search_act_frac,
                           search_monster_act_frac=(a.search_monster_act_frac if a.search_monster_act_frac >= 0.0 else None),
                           act_temp=eff_tc, act_run_temp=eff_tr, is_clip=a.is_clip, run_eps=a.run_eps,
                           policy_temp=eff_pt_c, policy_run_temp=eff_pt_r,
                           logit_rms_scale=eff_rms_c, logit_rms_run_scale=eff_rms_r)(
            kinds, obs, legal, idxs, qs=qs, rolls=rolls, q_samples=q_samples)

    # M9: the probe's search requests (prior, rollout choices, leaf values), same network
    search = None
    search_graphs = None
    if a.search_rooms and a.graphs:
        # the search's leaf / prior passes (fp16 or fp32) get their own recorded graphs: sharing the live
        # policy's budget sent them to the eager forward (11.9 ms a pass, logs/s1/prof)
        from alphaslayer.unified.graphrun import GraphRunner
        search_graphs = GraphRunner(net, dev, max_graphs=48, compile_mode=a.graph_compile or None, share_pool=True)
    if a.search_rooms:
        def _search_roll(obs, legal):
            return make_policy(net, vocab, dev, a.bf16, cur_loop_policy[0], lambda *x: None,
                               greedy=True, graphs=graphs)(["combat"] * len(obs), obs, legal, [0] * len(obs))
        search = SR.make_search(net, vocab, dev, _search_roll,
                                w_hp=a.w_hp, w_act=a.w_act, w_fight=a.w_fight, half=a.search_fp16,
                                fcrit=fcrit if a.search_leaf_critic else None,
                                price=json.load(open(a.search_potion_price)) if a.search_potion_price else None,
                                leaf=a.search_leaf, graphs=search_graphs,
                                return_mode=a.return_mode, win_bonus=a.win_bonus,
                                floor_w=a.floor_weight, act_weights=act_weights,
                                norm_span=bool(a.search_leaf_norm))
        if a.search_potion_price:
            print(f"fight search: held potions priced by {a.search_potion_price}", flush=True)
        if a.search_leaf_critic:
            print(f"fight search: leaves valued by FightCritic (ready={fcrit.ready})", flush=True)
        if a.eval_search_leaf_from:     # diagnostic: another checkpoint's fight-win head values the leaves
            search = SR.make_split_search(net, load_net(a.eval_search_leaf_from, dev)[0], vocab, dev, search.roll,
                                          w_hp=a.w_hp, w_act=a.w_act, w_fight=a.w_fight)
            print(f"fight search: leaves valued by {a.eval_search_leaf_from}'s fight-win head", flush=True)

    # ---- a second collector process on the other GPU (alphaslayer/unified/collector.py) ----
    worker = None
    if a.collector_gpu >= 0:
        if not a.pool:
            raise SystemExit("--collector-gpu needs --pool")
        key = os.urandom(16)
        lst = Listener(("127.0.0.1", 0), authkey=key)
        wenv = dict(os.environ, HIP_VISIBLE_DEVICES=str(a.collector_gpu), HSA_ENABLE_SDMA="0",
                    TRITON_CACHE_DIR=os.environ.get("TRITON_CACHE_DIR", "/tmp/alphaslayer_triton") + "_w",
                    TORCHINDUCTOR_CACHE_DIR=os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp/alphaslayer_inductor") + "_w")
        wcmd = [sys.executable, "-m", "alphaslayer.unified.collector", "--port",
                str(lst.address[1]), "--key", key.hex(), "--slots", str(a.collector_slots),
                "--engine", a.engine, "--act-cap", str(a.act_cap),
                "--recycle-runs", str(a.recycle_runs), "--nice", str(a.pool_nice),
                "--out-dir", f"/tmp/alphaslayer_poolw_{arm}_",
                "--batch-timeout", str(a.batch_timeout if a.batch_timeout is not None else 0.002),
                "--vram-gb", str(a.collector_vram_gb),
                "--vocab", os.path.join(HERE, "vocab_m1.json")]
        if a.collector_allow_display:
            wcmd.append("--allow-display")
        if a.graphs:
            wcmd += ["--graphs", "--max-graphs", str(a.collector_max_graphs)]
        if a.compile_trunk or a.compile_all:
            wcmd.append("--compile-trunk")
        if a.compile_heads:
            wcmd.append("--compile-heads")
        if game_cpus:
            wcmd += ["--cpus", ",".join(str(c) for c in game_cpus)]
        w_pargs = list(a.probe_arg)
        if a.collector_search:
            for pa_ in SR.probe_args(a.search_rooms, a.search_mode, a.search_k, a.search_mass,
                                     a.search_samples, frame_suspend=not a.timer_suspend,
                                     min_act=a.search_min_act, boss_min_act=a.search_boss_min_act,
                                     monster_k=a.search_monster_k, monster_samples=a.search_monster_samples,
                                     boss1_k=a.search_boss1_k, boss1_samples=a.search_boss1_samples,
                                     boss1_turns=a.search_boss1_turns,
                                     boss_k=a.search_boss_k,
                                     boss_samples=a.search_boss_samples, boss3_k=a.search_boss3_k,
                                     boss3_samples=a.search_boss3_samples, boss_all=a.search_boss_all,
                                     turns=a.search_turns, boss_turns=a.search_boss_turns,
                                     boss3_turns=a.search_boss3_turns, skip_prior=a.search_skip_prior,
                                     beam=a.search_beam if a.search_mode == "beam" else 0,
                                     depth=a.search_depth if a.search_mode == "beam" else 0):
                if pa_ not in w_pargs:
                    w_pargs.append(pa_)
            if a.run_search:
                for pa_ in ("--probe-fight-restore", f"--probe-run-search={a.run_search}"):
                    if pa_ not in w_pargs:
                        w_pargs.append(pa_)
        for pa_ in w_pargs:
            wcmd.append(f"--probe-arg={pa_}")
        wproc = subprocess.Popen(wcmd, cwd=HERE, env=wenv)
        worker = (lst.accept(), wproc)
        wpaths = [f"/dev/shm/alphaslayer_{arm}_weights0.pt", f"/dev/shm/alphaslayer_{arm}_weights1.pt"]

        def stop_worker():
            try:
                worker[0].send({"cmd": "quit"})
            except Exception:
                pass
            try:
                worker[1].wait(timeout=30)
            except Exception:
                worker[1].kill()
            for wp_ in wpaths:
                if os.path.exists(wp_):
                    os.remove(wp_)
        import atexit
        atexit.register(stop_worker)
        print(f"collector process on GPU {a.collector_gpu}, {a.collector_slots} slots "
              f"(graphs={a.graphs}, compile_trunk={a.compile_trunk or a.compile_all}, "
              f"vram_cap={a.collector_vram_gb:.1f}GB, allow_display={a.collector_allow_display}, "
              f"async={a.async_collect}@{a.async_start_iter})", flush=True)

    cnet = load_net(a.eval_combat_from, dev)[0] if a.eval_combat_from else None

    alt_kinds = set(a.eval_alt_kinds.split(","))

    gate_log = collections.Counter()      # (room, act, it-run choice, alt choice) at potion gates

    def hybrid_policy(run_pol, combat_pol):
        def pol(kinds, obs, legal, idxs):
            out = [None] * len(kinds)
            gj = [j for j, k in enumerate(kinds) if k == "potion_gate"]
            if gj:      # both checkpoints' choices at every potion gate (room, act): where they differ
                args = ([kinds[j] for j in gj], [obs[j] for j in gj], [legal[j] for j in gj], [idxs[j] for j in gj])
                for j, x, y in zip(gj, run_pol(*args), combat_pol(*args)):
                    gate_log[(obs[j].get("room_type"), obs[j].get("act"), int(x), int(y))] += 1
            for want, p in ((True, combat_pol), (False, run_pol)):
                js = [j for j, k in enumerate(kinds) if (k in alt_kinds) == want]
                if js:
                    for j, x in zip(js, p([kinds[j] for j in js], [obs[j] for j in js],
                                          [legal[j] for j in js], [idxs[j] for j in js])):
                        out[j] = x
            return out
        return pol

    pot_log = collections.defaultdict(lambda: [0, 0])   # (room, act) -> [combat decisions with a potion usable, potions drunk]

    def count_potions(inner):
        def pol(kinds, obs, legal, idxs, **kw):
            out = inner(kinds, obs, legal, idxs, **kw)
            qs_ = kw.get("qs")
            if qs_ is not None:
                pot_log[("searched", 0)][0] += len(kinds)
                pot_log[("searched", 0)][1] += sum(q is not None for q in qs_)
            for j, k in enumerate(kinds):
                if k == "combat" and any(l.get("kind") == "use_potion" for l in legal[j]):
                    c = pot_log[(obs[j].get("room_type") or obs[j].get("room") or "?", P.act_of(k, obs[j]))]
                    c[0] += 1
                    c[1] += int(legal[j][min(int(out[j]), len(legal[j]) - 1)].get("kind") == "use_potion")
            return out
        pol.takes_q = getattr(inner, "takes_q", False)     # --eval-search: fight search values ride in
        pol.takes_q_samples = getattr(inner, "takes_q_samples", False)
        return pol

    pnet = load_net(a.eval_potions_from, dev)[0] if a.eval_potions_from else None

    def potion_policy(main_pol, pot_pol):
        """Potion decisions from pot_pol: its potion_gate answers; in combat it decides WHETHER
        and which potion to drink (if it drinks, that is played), otherwise main_pol picks among
        the non-potion actions."""
        def pol(kinds, obs, legal, idxs):
            out = list(main_pol(kinds, obs, legal, idxs))
            js = [j for j, k in enumerate(kinds) if k == "potion_gate"
                  or (k == "combat" and any(l.get("kind") == "use_potion" for l in legal[j]))]
            if not js:
                return out
            px = pot_pol([kinds[j] for j in js], [obs[j] for j in js], [legal[j] for j in js], [idxs[j] for j in js])
            redo = []
            for j, x in zip(js, px):
                x = min(int(x), len(legal[j]) - 1)
                if kinds[j] == "potion_gate" or legal[j][x].get("kind") == "use_potion":
                    out[j] = x
                elif legal[j][min(int(out[j]), len(legal[j]) - 1)].get("kind") == "use_potion":
                    redo.append(j)      # main wants to drink, pot_pol does not: main's best non-potion action
            if redo:
                keep = {j: [i for i, l in enumerate(legal[j]) if l.get("kind") != "use_potion"] for j in redo}
                rx = main_pol([kinds[j] for j in redo], [obs[j] for j in redo],
                              [[legal[j][i] for i in keep[j]] for j in redo], [idxs[j] for j in redo])
                for j, x in zip(redo, rx):
                    out[j] = keep[j][min(int(x), len(keep[j]) - 1)]
            return out
        return pol

    inflight_async = None   # (it_num, jplan) when worker is pre-collecting next iter in background

    def evaluate(tag, update_state: bool = True):
        """Plays the FIXED evaluation seeds (EV_{e}_..., e = 1..eval_iters; never training
        seeds) with the current policy, sampling as in training, and logs one line. Every
        evaluation of every arm and checkpoint plays the same maps, so they compare paired."""
        if pool is None:
            raise SystemExit("--eval-every / --eval-only need --pool")
        if a.trainer_cpus:
            os.sched_setaffinity(0, mine_cpus)
        te = time.time()
        res, per_batch, per_run, ev_fights = [], [], [], []
        sink = lambda *x: None
        use_par_eval = (worker is not None and inflight_async is None
                        and not (a.eval_search or a.eval_combat_from or a.eval_potions_from))
        eval_wp = None
        if use_par_eval:
            eval_wp = a.out + ".eval_weights.pt"
            torch.save({"model": net.state_dict(), "iter": f"eval_{tag}_{time.time_ns()}",
                        "cfg": net.cfg, "sizes": ck["sizes"]}, eval_wp + ".tmp")
            os.replace(eval_wp + ".tmp", eval_wp)
        for e in range(1, a.eval_iters + 1):
            # run ids are labels only (unique, so a result maps back to its job); the seed
            # string is unchanged, so every evaluation still plays the same maps
            # "search": False - the evaluation measures the bare policy, even in an M9 pool
            jobs = [{"run": e * 100000 + r * 1000 + i, "seed": f"EV_{e}_{i}{e * 1000 + r}",
                     "character": CHARS[i % len(CHARS)], "search": bool(a.eval_search)}
                    for r in range(a.eval_runs_per_env) for i in range(a.envs)]
            pol = make_policy(net, vocab, dev, a.bf16, cur_loop_policy[0], sink,
                              greedy=not a.eval_sample, search_tau=a.search_tau if a.eval_search else None,
                              graphs=graphs if not (a.eval_search or a.eval_combat_from or a.eval_potions_from) else None,
                              search_target=s_target if a.eval_search else None)
            if a.eval_combat_from:
                pol = hybrid_policy(pol, make_policy(cnet,
                                                     vocab, dev, a.bf16, a.loop_policy, sink, greedy=not a.eval_sample))
            if a.eval_potions_from:
                pol = potion_policy(pol, make_policy(pnet, vocab, dev, a.bf16, a.loop_policy, sink,
                                                     greedy=not a.eval_sample))
            pol = count_potions(pol)
            if use_par_eval:
                # Split fixed eval seeds across GPU 0 (worker) + GPU 1 (pool) for ~2.5x faster evals
                n_w = min(len(jobs) - 1, max(1, round(len(jobs) * (a.collector_slots / max(1, a.collector_slots + a.pool)))))
                w_jobs, p_jobs = jobs[:n_w], jobs[n_w:]
                worker[0].send({"cmd": "collect", "weights": eval_wp, "jobs": w_jobs, "bf16": a.bf16,
                                "loop_policy": cur_loop_policy[0], "deadline": a.collect_timeout,
                                "greedy": not a.eval_sample, "eval_only": True})
                pool.run(p_jobs, pol, deadline_s=a.collect_timeout, on_restart=lambda i: None,
                         on_fight=lambda env, fr: ev_fights.append(fr), search=None)
                wrep = worker[0].recv()
                rr = list(pool.results) + list(wrep["results"])
                ev_fights.extend(wrep["fights"])
                for pk, pv in (wrep.get("pot_log") or {}).items():
                    pot_log[pk][0] += int(pv[0])
                    pot_log[pk][1] += int(pv[1])
            else:
                pool.run(jobs, pol, deadline_s=a.collect_timeout, on_restart=lambda i: None,
                         on_fight=lambda env, fr: ev_fights.append(fr), search=search if a.eval_search else None)
                rr = list(pool.results)
            by_run = {j["run"]: j for j in jobs}
            per_run += [{"seed": by_run[r.run]["seed"], "character": by_run[r.run]["character"],
                         "won": bool(r.won), "act": int(r.act), "floors": int(r.floors)}
                        for r in rr if r.run in by_run]
            res += rr
            per_batch.append(rr)
        n = len(res)
        f = lambda rs, fn: sum(fn(r) for r in rs) / max(1, len(rs))
        win, a1, a2 = (f(res, lambda r: r.won), f(res, lambda r: r.act >= 1 or r.won),
                       f(res, lambda r: r.act >= 2 or r.won))
        if update_state:
            last_eval_stats[0] = float(a1)
            last_eval_stats[1] = float(a2)
            if a.adaptive_return:
                aw_, wb_, fw_ = P.adaptive_return_params(a1, a2, act_weights, a.win_bonus, a.floor_weight)
                print(f"eval {tag} adaptive_return -> aw={aw_} win_bonus={wb_:.3f} floor_w={fw_:.3f}", flush=True)
            if a.adaptive_temp:
                tc_, tr_ = _active_temps()
                print(f"eval {tag} adaptive_temp -> combat={tc_} run={tr_}", flush=True)
        print(f"eval {tag} {'sampled' if a.eval_sample else 'greedy'} runs={n} win={win:.3f} a1={a1:.3f} a2={a2:.3f} | per batch win "
              + " ".join(f"{f(b, lambda r: r.won):.3f}" for b in per_batch)
              + f" | {time.time() - te:.0f}s", flush=True)
        ev_by_c = collections.defaultdict(list)
        for r_ in per_run:
            ev_by_c[r_["character"]].append(r_)
        if ev_by_c:
            ev_stats_c = {}
            for ch, xs in ev_by_c.items():
                w_c = sum(r["won"] for r in xs) / len(xs)
                a1_c = sum(r["act"] >= 1 or r["won"] for r in xs) / len(xs)
                a2_c = sum(r["act"] >= 2 or r["won"] for r in xs) / len(xs)
                fl_c = float(np.mean([r["floors"] for r in xs]))
                sc_c = P.char_progress_score(w_c, a1_c, a2_c, fl_c)
                ev_stats_c[ch] = {"win": float(w_c), "a1": float(a1_c), "a2": float(a2_c),
                                  "floors": fl_c, "score": sc_c}
                if update_state:
                    last_eval_char_scores[ch] = sc_c
                    last_eval_char_a1[ch] = float(a1_c)
                    prev = live_char_ema.get(ch)
                    if prev is None:
                        live_char_ema[ch] = dict(ev_stats_c[ch])
                    else:
                        # Anchor live EMA strongly toward greedy eval while preserving smooth tracking
                        live_char_ema[ch] = {k_: 0.65 * ev_stats_c[ch][k_] + 0.35 * prev[k_] for k_ in ev_stats_c[ch]}
            print("eval " + tag + " by char | " + " ".join(
                f"{ch[:4]}:w={ev_stats_c[ch]['win']:.3f}/a1={ev_stats_c[ch]['a1']:.3f}"
                f"/a2={ev_stats_c[ch]['a2']:.3f}/f={ev_stats_c[ch]['floors']:.1f}"
                for ch in sorted(ev_stats_c)), flush=True)
            w_ch = min(ev_stats_c, key=lambda c: ev_stats_c[c]["score"])
            b_ch = max(ev_stats_c, key=lambda c: ev_stats_c[c]["score"])
            ws = ev_stats_c[w_ch]
            bs = ev_stats_c[b_ch]
            print(f"eval {tag} worst_char | worst={w_ch[:4]}(w={ws['win']:.3f}/a1={ws['a1']:.3f}/a2={ws['a2']:.3f}/f={ws['floors']:.1f}) "
                  f"best={b_ch[:4]}(w={bs['win']:.3f}/a1={bs['a1']:.3f}/a2={bs['a2']:.3f}) "
                  f"| min_w={min(v['win'] for v in ev_stats_c.values()):.3f} "
                  f"min_a1={min(v['a1'] for v in ev_stats_c.values()):.3f} "
                  f"min_a2={min(v['a2'] for v in ev_stats_c.values()):.3f} "
                  f"| gap_a1={bs['a1'] - ws['a1']:+.3f} gap_a2={bs['a2'] - ws['a2']:+.3f}", flush=True)
        # fights: per act (all rooms) and per boss, so a change shows WHERE runs are won or lost
        if ev_fights:
            by_act, by_boss = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
            for fr in ev_fights:
                by_act[fr.act][0] += int(fr.won); by_act[fr.act][1] += 1
                if fr.room == "Boss":
                    by_boss[fr.encounter][0] += int(fr.won); by_boss[fr.encounter][1] += 1
            print(f"eval {tag} fights | win {sum(w for w, _ in by_act.values()) / max(1, len(ev_fights)):.3f} of "
                  f"{len(ev_fights)} | by act " + " ".join(f"a{k + 1}={w / max(1, n):.3f}/{n}" for k, (w, n) in sorted(by_act.items()))
                  + " | bosses " + " ".join(f"{e.split('_BOSS')[0]}={w}/{n}" for e, (w, n) in sorted(by_boss.items())),
                  flush=True)
        if a.search_potion_price:
            print(f"eval search potion pricing: {SR.PRICE_STATS}", flush=True)
        if pot_log:
            print("eval potion use (room, act: drunk / combat decisions with a potion usable): "
                  + " ".join(f"{r}/a{ac}={u}/{n}" for (r, ac), (n, u) in sorted(pot_log.items(), key=str)), flush=True)
            pot_log.clear()
        if gate_log:
            print("eval potion gates (room, act, evaluated ckpt, --eval-combat-from ckpt; 0 deny 1 allow): "
                  + " ".join(f"{r}/a{ac}/{x}{y}={n}" for (r, ac, x, y), n in sorted(gate_log.items(), key=str)), flush=True)
        # per-run outcomes, for paired comparisons between checkpoints (same seeds)
        os.makedirs(os.path.join(HERE, "..", "logs", "eval_runs"), exist_ok=True)
        with open(os.path.join(HERE, "..", "logs", "eval_runs",
                               f"{arm}_{tag}_{'s' if a.eval_sample else 'g'}.json"), "w") as fh:
            json.dump(per_run, fh)

    if a.eval_only:
        evaluate(f"{os.path.basename(a.resume and os.path.exists(a.out) and a.out or a.init)}@{start - 1}")
        return

    # Moving anchor: CPU copies of the policy at the start of the last anchor_lag+1 iterations;
    # the oldest is the anchor. Not saved: after a resume the anchor restarts at the resumed
    # policy (KL 0) and lags behind again from there.
    snaps = collections.deque(maxlen=a.anchor_lag + 1) if a.anchor_lag > 0 else None
    save_pool = collections.deque(maxlen=max(1, a.restart_pool_iters))   # --restarts: real runs' saves
    # --kind-replay: earlier iterations' rows of the listed kinds (Packed, targets); not kept across a --resume
    kind_replay = collections.deque(maxlen=a.kind_replay_iters - 1) if a.kind_replay else None
    ppg_replay = collections.deque(maxlen=max(1, a.ppg_replay_iters)) if (a.ppg and a.ppg_replay_iters > 1) else None
    distill_replay = collections.deque(maxlen=a.distill_replay_iters) if a.distill_replay_iters > 0 else None
    boss_pool = collections.deque(maxlen=max(1, a.restart_pool_iters))   # --boss-restarts: boss entries
    boss_acts = {int(x) for x in a.boss_restart_acts.split(",") if x.strip()}
    worker_group_frac = [a.collector_slots / max(1, a.collector_slots + a.pool)]

    def _active_char_scores() -> dict[str, float]:
        out_sc = dict(last_eval_char_scores)
        for ch_, st_ in live_char_ema.items():
            if "score" in st_:
                out_sc[ch_] = float(st_["score"])
        return out_sc

    def _active_char_a1() -> dict[str, float]:
        out_a1 = {}
        for ch_ in CHARS:
            out_a1[ch_] = max(float(last_eval_char_a1.get(ch_, 0.0)),
                              float(live_char_ema.get(ch_, {}).get("a1", 0.0)))
        return out_a1

    def _active_loop_for(it_num: int) -> str:
        return ("1" if (a.loop_switch_iter > 0 and it_num < a.loop_switch_iter
                        and (a.loop_policy.isdigit() or a.loop_policy.startswith("smart")))
                else a.loop_policy)

    def _build_pool_jobs(it_num: int, use_async: bool = False) -> dict:
        """Deterministically constructs an iteration's pool jobs and whole-group GPU split."""
        base = [(i, r) for r in range(a.runs_per_env) for i in range(a.envs)]
        n_seed_max = len(base) // a.seed_groups
        n_seed = n_seed_max
        if a.target_steps > 0 and not a.seed_block and steps_per_run_ema[0] is not None:
            des_runs = max(a.min_runs, min(n_seed_max * a.seed_groups,
                                           int(round(a.target_steps / max(1.0, steps_per_run_ema[0])))))
            raw_s = max(len(CHARS), min(n_seed_max, int(round(des_runs / a.seed_groups))))
            if n_seed_max >= len(CHARS):
                k5 = max(1, min(n_seed_max // len(CHARS), int(round(raw_s / len(CHARS)))))
                n_seed = k5 * len(CHARS)
            else:
                n_seed = n_seed_max
        n_base = (a.block_seeds * len(CHARS)) if a.seed_block else (n_seed * a.seed_groups)
        run_stride = 1000 if n_base < 500 else max(10_000, n_base + a.restarts
                                                   + a.boss_restarts * a.boss_restart_worlds * a.boss_restart_siblings + 1000)
        jobs, g_of, f_ids, r_ids, b_ids = [], {}, set(), set(), set()
        if a.seed_block:
            blk = (it_num - 1) // a.seed_block
            for s_ in range(a.block_seeds):
                for ci, ch in enumerate(CHARS):
                    rid = it_num * run_stride + len(jobs)
                    f_ids.add(rid)
                    g_of[rid] = s_ * len(CHARS) + ci
                    jobs.append({"run": rid, "seed": f"{a.seed_prefix}B{blk}_{s_}", "character": ch})
        do_search_iter = _search_active_iter(it_num) and a.search_run_frac > 0
        n_search_g = (min(n_seed, max(1, round(n_seed * a.search_run_frac)))
                      if do_search_iter and a.search_run_frac < 1.0 else (n_seed if do_search_iter else 0))
        char_scores_live = _active_char_scores()
        char_a1_live = _active_char_a1()
        focus_ready = (a.char_focus > 0 and not a.seed_block and len(char_scores_live) >= len(CHARS)
                       and (a.char_focus_min_a1 <= 0.0
                            or (last_eval_stats[0] is not None and last_eval_stats[0] >= a.char_focus_min_a1)))
        seed_chars = (P.char_seed_allocation(n_seed, CHARS, char_scores_live, a.char_focus,
                                             min_share=a.char_focus_min_share, max_share=a.char_focus_max_share)
                      if focus_ready else None)
        eff_seed_chars = [
            (seed_chars[g_] if seed_chars is not None
             else (CHARS[g_ % len(CHARS)] if a.target_steps > 0 else CHARS[base[g_][0] % len(CHARS)]))
            for g_ in range(n_seed)
        ]
        if a.search_char_focus and do_search_iter and len(char_scores_live) >= len(CHARS):
            fs_groups = P.prioritize_search_groups(eff_seed_chars, char_scores_live, n_search_g, it_num)
        else:
            fs_groups = ({g_ for g_ in range(n_seed)
                          if ((g_ - (it_num - 1) * max(1, n_search_g)) % max(1, n_seed)) < n_search_g}
                         if do_search_iter else set())
        seed_ch_cnt = collections.Counter(eff_seed_chars)
        fs_ch_cnt = collections.Counter(eff_seed_chars[g_] for g_ in fs_groups)
        focus_line = (" ".join(f"{ch[:4]}:{seed_ch_cnt[ch]}(s{fs_ch_cnt[ch]})" for ch in sorted(CHARS))
                      if (focus_ready or (a.search_char_focus and do_search_iter)) else "")
        for c_ in range(0 if a.seed_block else a.seed_groups):
            for g_, (i, r) in enumerate(base[:n_seed]):
                rid = it_num * run_stride + len(jobs)
                f_ids.add(rid)
                g_of[rid] = g_
                ch_g = eff_seed_chars[g_]
                job_d = {"run": rid,
                         "seed": f"{a.seed_prefix}{it_num}_{i}{it_num * 1000 + r}",
                         "character": ch_g}
                if a.search_rooms or a.run_search:
                    do_run_iter = bool(a.run_search) and it_num >= a.run_start_iter
                    if a.search_rooms:
                        fs_on = bool(do_search_iter and g_ in fs_groups)
                        job_d["fight_search"] = fs_on
                        if a.search_boss_all:
                            bs_on = bool(do_search_iter)
                            if a.search_boss1_stop_a1 > 0.0 and a.search_boss_min_act == 0:
                                job_d["boss_min_act"] = 1 if char_a1_live.get(ch_g, 0.0) >= a.search_boss1_stop_a1 else 0
                        elif a.search_boss1_stop_a1 > 0.0 and a.search_boss_min_act == 0:
                            # Stage M/V: Act-1 boss bootstrap only while a character's a1 < stop_a1;
                            # once cleared, drop 100%-run boss search so unsearched runs fly while fight_search groups cover Act 2/3.
                            bs_on = bool(do_search_iter and char_a1_live.get(ch_g, 0.0) < a.search_boss1_stop_a1)
                            if bs_on:
                                job_d["boss_min_act"] = 0
                        else:
                            bs_on = False
                        job_d["boss_search"] = bs_on
                        job_d["search"] = bool(do_run_iter or fs_on or bs_on)
                    else:
                        job_d["search"] = bool(do_run_iter)
                jobs.append(job_d)
        if a.restarts and save_pool:
            cands = [sv for its_ in save_pool for sv in its_]
            rng_r = random.Random(it_num)
            rng_r.shuffle(cands)
            by_run, pick = set(), []
            for sv in cands:
                if sv["run"] not in by_run:
                    by_run.add(sv["run"]); pick.append(sv)
            pick += [sv for sv in cands if sv not in pick]
            step_ = max(1, len(jobs) // max(1, min(a.restarts, len(pick))))
            r_off = 500 if run_stride == 1000 else n_base + 100
            for k_, sv in enumerate(pick[:a.restarts]):
                rid = it_num * run_stride + r_off + k_
                r_ids.add(rid)
                jobs.insert(min(len(jobs), (k_ + 1) * step_ + k_),
                            {"run": rid, "seed": f"{a.seed_prefix}R{it_num}_{k_}", "character": sv["character"],
                             "search": False,
                             "restart": {"restore": sv["save"], "world": rng_r.randrange(1 << 30)},
                             **({"fight_search": True} if a.restart_search else {}),
                             "restart_of": sv["run"]})
        b_groups, b_groups_room = {}, {}
        if a.boss_restarts and boss_pool:
            cands = [sv for its_ in boss_pool for sv in its_ if sv["act"] in boss_acts]
            rng_b = random.Random(10_007 * it_num)
            if a.boss_restart_source == "hard":
                cands.sort(key=lambda sv: -rng_b.random() ** (1.0 / max(1e-6, sv["hard"])))
            else:
                rng_b.shuffle(cands)
            b_off = 700 if run_stride == 1000 else n_base + a.restarts + 200
            for k_, sv in enumerate(cands[:a.boss_restarts]):
                for w_ in range(a.boss_restart_worlds):
                    world = rng_b.randrange(1 << 30)
                    gid = 1_000_000 + it_num * 10_000 + k_ * 100 + (w_ if a.boss_restart_group == "world" else 0)
                    for c_ in range(a.boss_restart_siblings):
                        rid = it_num * run_stride + b_off + len(b_ids)
                        b_ids.add(rid)
                        b_groups[rid] = (k_, w_, sv["act"])
                        b_groups_room[k_] = sv.get("room", "Boss")
                        g_of[rid] = gid
                        jobs.insert(min(len(jobs), (len(b_ids) * 3) % max(1, len(jobs))),
                                    {"run": rid, "seed": f"{a.seed_prefix}BR{it_num}_{k_}", "character": sv["character"],
                                     "search": False, "restart": {"restore": sv["save"], "world": world},
                                     **({"fight_search": True} if a.boss_restart_search else {}),
                                     "restart_of": sv["run"]})
        mine, theirs = jobs, []
        if worker is not None:
            # Keep every seed group intact on one GPU so RLOO siblings share one policy & search setting.
            # When --collector-search is enabled, GPU 0 can run searched seed groups too (zero-idle async search).
            if a.collector_search:
                s_jobs = [j for j in jobs if j.get("restart")]
                u_by_g = collections.OrderedDict()
                for j in jobs:
                    if not j.get("restart"):
                        u_by_g.setdefault(g_of.get(j["run"], j["run"]), []).append(j)
            else:
                s_jobs = [j for j in jobs if j.get("search", False) or j.get("restart")]
                u_by_g = collections.OrderedDict()
                for j in jobs:
                    if not j.get("search", False) and not j.get("restart"):
                        u_by_g.setdefault(g_of.get(j["run"], j["run"]), []).append(j)
            u_groups = list(u_by_g.values())
            if use_async:
                n_wg = (len(u_groups) if a.async_worker_frac < 0
                        else min(len(u_groups), max(1, round(len(u_groups) * a.async_worker_frac))))
            else:
                n_tot_g = len(u_groups) + (len({g_of.get(j["run"], j["run"]) for j in s_jobs}) if s_jobs else 0)
                frac_g = worker_group_frac[0] if a.auto_balance_gpus else (a.collector_slots / max(1, a.collector_slots + a.pool))
                n_wg = min(len(u_groups), max(1, round(n_tot_g * frac_g)))
            theirs_g, mine_g = split_groups_balanced(u_groups, n_wg)
            theirs = [j for grp in theirs_g for j in grp]
            mine = s_jobs + [j for grp in mine_g for j in grp]
        pt_c_, pt_r_ = _active_policy_temps(it_num)
        rms_c_, rms_r_ = _active_logit_rms_scales(it_num)
        return {"jobs": jobs, "mine": mine, "theirs": theirs, "group_of": g_of,
                "fresh_ids": f_ids, "restart_ids": r_ids, "boss_ids": b_ids,
                "boss_groups": b_groups, "boss_groups_room": b_groups_room,
                "active_loop": _active_loop_for(it_num), "async": bool(use_async),
                "pt_c": pt_c_, "pt_r": pt_r_, "rms_c": rms_c_, "rms_r": rms_r_,
                "focus_line": focus_line}

    def _send_worker(it_num: int, theirs: list, loop_pol: str, pt_override=None, rms_override=None):
        wp = wpaths[it_num % 2]
        torch.save({"model": net.state_dict(), "iter": it_num, "cfg": net.cfg,
                    "sizes": ck["sizes"]}, wp + ".tmp")
        os.replace(wp + ".tmp", wp)
        if a.adaptive_return and a.return_mode == "progress":
            w_aw, w_wb, w_fw = P.adaptive_return_params(
                last_eval_stats[0], last_eval_stats[1], act_weights, a.win_bonus, a.floor_weight)
        else:
            w_aw, w_wb, w_fw = act_weights, a.win_bonus, a.floor_weight
        search_cfg = None
        if a.collector_search and _search_active_iter(it_num) and (
                a.search_boss_all or any(j.get("fight_search", j.get("search", True)) or j.get("boss_search") for j in theirs)):
            search_cfg = {
                "rooms": a.search_rooms, "tau": a.search_tau, "target_mode": a.search_target,
                "alpha": a.search_gate_alpha, "min_gap": a.search_gate_min_gap,
                "min_spread": a.search_min_spread,
                "prior_floor": a.search_prior_floor,
                "act_frac": a.search_act_frac,
                "monster_act_frac": (a.search_monster_act_frac if a.search_monster_act_frac >= 0.0 else None),
                "leaf": a.search_leaf, "fp16": a.search_fp16,
                "w_hp": a.w_hp, "w_act": a.w_act, "w_fight": a.w_fight,
                "return_mode": a.return_mode, "win_bonus": w_wb, "floor_w": w_fw, "act_weights": w_aw,
                "norm_span": bool(a.search_leaf_norm),
            }
        run_search_cfg = None
        if a.collector_search and a.run_search and it_num >= a.run_start_iter:
            run_search_cfg = {
                "kinds": tuple(a.run_search.split(",")), "k": a.run_k, "worlds": a.run_worlds,
                "deck_worlds": a.run_deck_worlds, "boss_plays": a.run_boss_plays, "max_live": a.run_max_live,
                "acts": [int(x) for x in a.run_acts.split(",")],
                "frac": a.run_frac, "act_frac": (tuple(float(x) for x in a.run_act_frac.split(",")) if a.run_act_frac else None),
                "act_walk_kinds": (tuple(k.strip() for k in a.run_act_walk_kinds.split(",") if k.strip()) if a.run_act_walk_kinds else ()),
                "kind_floors": ({k.strip(): int(v.strip()) for k, v in (x.split(":") for x in a.run_kind_floors.split(",") if x.strip())}
                                if a.run_kind_floors else {}),
                "floors": a.run_floors, "reseed": a.run_reseed, "min_act": a.run_min_act,
                "leaf_mode": "progress_value" if a.run_self_value_leaf else "default",
                "return_mode": a.return_mode, "win_bonus": w_wb, "floor_w": w_fw, "act_weights": w_aw,
                "target_mode": a.run_target_mode, "vine_tau": a.run_vine_tau,
                "vine_clip": a.run_vine_clip, "vine_act_frac": a.run_vine_act_frac,
                "vine_prior_w": a.run_vine_prior_w,
                "vine_min_spread": a.run_vine_min_spread,
                "vine_prior_floor": a.run_vine_prior_floor,
                "cands": a.run_cands, "poor_prior": a.run_poor_prior, "explore_eps": a.run_explore_eps,
                "cand_seed": (zlib.crc32(a.seed_prefix.encode()) + it_num) & 0x7FFFFFFF,
            }
        eff_tc, eff_tr = _active_temps(it_num)
        eff_pt_c, eff_pt_r = pt_override if pt_override is not None else _active_policy_temps(it_num)
        eff_rms_c, eff_rms_r = rms_override if rms_override is not None else _active_logit_rms_scales(it_num)
        worker[0].send({"cmd": "collect", "weights": wp, "jobs": theirs,
                        "deadline": a.collect_timeout, "bf16": a.bf16,
                        "loop_policy": loop_pol,
                        "act_temp": eff_tc, "act_run_temp": eff_tr, "is_clip": a.is_clip, "run_eps": a.run_eps,
                        "policy_temp": eff_pt_c, "policy_run_temp": eff_pt_r,
                        "logit_rms_scale": eff_rms_c, "logit_rms_run_scale": eff_rms_r,
                        "search_cfg": search_cfg, "run_search_cfg": run_search_cfg})

    prev_active_loop = None
    for it in range(start, a.iters + 1):
        cur_iter_ref[0] = it
        iter_pt_c, iter_pt_r = _active_policy_temps(it)
        iter_rms_c, iter_rms_r = _active_logit_rms_scales(it)
        active_loop = _active_loop_for(it)
        if (prev_active_loop is not None and active_loop != prev_active_loop
                and not active_loop.startswith("smart")):
            # Free dead previous-loop HIP graph pools before capturing the new loop depth
            if graphs is not None:
                graphs.clear()
            if search_graphs is not None:
                search_graphs.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        prev_active_loop = active_loop
        cur_loop_policy[0] = active_loop
        if active_loop.isdigit():
            SR.LOOP = int(active_loop)
        elif active_loop.startswith("smart"):
            SR.LOOP = int(active_loop[5:])
        SR.LOGIT_RMS_SCALE = iter_rms_c
        SR.LOGIT_RMS_RUN_SCALE = iter_rms_r
        SR.POLICY_TEMP = iter_pt_c
        SR.POLICY_RUN_TEMP = iter_pt_r
        if pool is not None and a.eval_every and (it - 1) % a.eval_every == 0:
            ev_json = os.path.join(HERE, "..", "logs", "eval_runs", f"{arm}_it{it - 1}_{'s' if a.eval_sample else 'g'}.json")
            if it == start and start > 1 and os.path.exists(ev_json):
                print(f"eval it{it - 1}: already done ({os.path.basename(ev_json)}); not repeated on resume", flush=True)
            else:
                evaluate(f"it{it - 1}")
            if a.eval_ema and ema is not None and a.snap_every and (it - 1) > 0 and (it - 1) % a.snap_every == 0:
                ema_json = os.path.join(HERE, "..", "logs", "eval_runs", f"{arm}_it{it - 1}_ema_{'s' if a.eval_sample else 'g'}.json")
                if not (it == start and start > 1 and os.path.exists(ema_json)):
                    saved_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    try:
                        net.load_state_dict({k: v.to(saved_sd[k].dtype) for k, v in ema.items()})
                        evaluate(f"it{it - 1}_ema", update_state=False)
                    finally:
                        net.load_state_dict(saved_sd)
                        del saved_sd
        if a.anchor_eval and a.eval_every and anchor is not None:
            if (it - 1) % a.eval_every == 0:
                anchor.load_state_dict(net.state_dict())          # the policy just evaluated
            elif it == start:                                     # resumed between evaluations
                ev_ck = a.out.replace(".pt", "") + f"_it{(it - 1) // a.eval_every * a.eval_every}.pt"
                if os.path.exists(ev_ck):
                    anchor.load_state_dict(load_net(ev_ck, dev)[0].state_dict())
                    print(f"KL anchor: {os.path.basename(ev_ck)}", flush=True)
        if snaps is not None and anchor is not None:
            snaps.append({k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()})
            anchor.load_state_dict(snaps[0])
        if a.trainer_cpus:
            os.sched_setaffinity(0, mine_cpus)     # collection: our own cores, games elsewhere
        t0 = time.time()
        bootstrap = (a.bootstrap == "on"
                     or (a.bootstrap == "auto" and skill_ema is not None
                         and skill_n >= a.skill_min_iters and skill_ema >= a.skill_threshold))
        eff_lam = a.lam_boot if (bootstrap and a.lam_boot > 0) else a.lam
        eff_lam_run = a.lam_run_boot if (bootstrap and a.lam_run_boot > 0) else None
        eff_lam_step = a.lam_step_boot if (bootstrap and a.lam_step_boot > 0) else a.lam_step
        if a.adaptive_return and a.return_mode == "progress":
            eff_aw, eff_wb, eff_fw = P.adaptive_return_params(
                last_eval_stats[0], last_eval_stats[1], act_weights, a.win_bonus, a.floor_weight)
        else:
            eff_aw, eff_wb, eff_fw = act_weights, a.win_bonus, a.floor_weight
        buf = P.RunBuffer(gamma=a.gamma, lam=eff_lam, w_combat=a.w_combat, w_hp=a.w_hp,
                          w_act=a.w_act, w_fight=a.w_fight, bootstrap=bootstrap,
                          lam_step=eff_lam_step, keep_obs=False, fight_hp_label=a.fight_hp_label,
                          return_mode=a.return_mode, win_bonus=eff_wb,
                          decouple_lam_step=a.decouple_lam_step, floor_w=eff_fw,
                          act_weights=eff_aw, lam_run=eff_lam_run)
        fights = []
        boss = collections.defaultdict(lambda: [0, 0])
        deaths = collections.Counter()
        fresh_wins = [0, 0]                          # fresh runs (not restarts): won, ended
        last_fight = {}

        new_harvest = []

        def on_fight(env, fr):
            buf.end_fight(env, fr.won, fr.hp_start, fr.hp_end, fr.max_hp, fr.room)
            stats.update(fr.encounter, fr.won)
            pl = last_player.get(env)
            if a.curriculum_every and pl and pl.get("deck_cards") and fr.act >= 0:
                new_harvest.append({
                    "character": pl.get("character"), "room": fr.room,
                    "encounter": fr.encounter, "act": fr.act,
                    "cards": [c["card"] for c in pl["deck_cards"]],
                    "upgrades": [int(c.get("up", 0) or 0) for c in pl["deck_cards"]],
                    "relics": [r["relic"] for r in (pl.get("relics") or [])],
                    "hp": fr.hp_start, "max_hp": fr.max_hp, "won": bool(fr.won),
                    "player": pl})
            fights.append(fr)
            last_fight[env] = fr
            if fr.room == "Boss":
                boss[fr.encounter][0] += int(fr.won)
                boss[fr.encounter][1] += 1

        group_of = {}
        fresh_ids = set()
        boss_ids = set()

        def on_terminal(env, rr):
            buf.end_run(env, rr.won, rr.act, rr.floors)
            buf.runs[-1]["group"] = group_of.get(rr.run, -1)
            buf.runs[-1]["run_id"] = rr.run
            if rr.run in fresh_ids or (not fresh_ids and rr.run % 1000 < 500):
                fresh_wins[0] += int(rr.won)
                fresh_wins[1] += 1
            if not rr.won:
                fr = last_fight.get(env)
                deaths[f"a{rr.act + 1}-{fr.room if fr is not None and not fr.won else 'other'}"] += 1
            last_fight.pop(env, None)

        def on_restart(env):
            buf.drop_env(env)
            last_fight.pop(env, None)
            last_player.pop(env, None)

        worker_rep_meta = {}
        pool_line = ""
        focus_line = ""
        ptime.clear()
        if pool is not None:
            pool.keep_boss_saves = bool(a.boss_restarts) and a.boss_restart_source == "boss"
            pool.keep_fight_saves = bool(a.boss_restarts) and a.boss_restart_source == "hard"
            pool.keep_fight_saves_min_hp = a.hard_min_hp
            pool.keep_saves = 4 * a.restarts           # a reservoir of real runs' saves
            pool.keep_saves_min_act = a.restart_min_act
            if inflight_async is not None and inflight_async[0] == it:
                _, jplan = inflight_async
                inflight_async = None
                worker_sent = bool(jplan["theirs"])
                iter_pt_c, iter_pt_r = jplan["pt_c"], jplan["pt_r"]
                iter_rms_c, iter_rms_r = jplan["rms_c"], jplan["rms_r"]
            else:
                jplan = _build_pool_jobs(it, use_async=False)
                iter_pt_c, iter_pt_r = jplan["pt_c"], jplan["pt_r"]
                iter_rms_c, iter_rms_r = jplan["rms_c"], jplan["rms_r"]
                worker_sent = False
                if worker is not None and jplan["theirs"]:
                    _send_worker(it, jplan["theirs"], active_loop,
                                 pt_override=(iter_pt_c, iter_pt_r),
                                 rms_override=(iter_rms_c, iter_rms_r))
                    worker_sent = True
            group_of.update(jplan["group_of"])
            fresh_ids.update(jplan["fresh_ids"])
            restart_ids = jplan["restart_ids"]
            boss_ids.update(jplan["boss_ids"])
            boss_groups = jplan["boss_groups"]
            boss_groups_room = jplan["boss_groups_room"]
            focus_line = jplan.get("focus_line", "")
            mine = jplan["mine"]
            if mine:
                iter_has_search = (search is not None and _search_active_iter(it) and (
                    a.search_boss_all or any(j.get("fight_search", j.get("search", True)) or j.get("boss_search") for j in mine)))
                iter_has_rs = rsr is not None and it >= a.run_start_iter
                if iter_has_rs and a.run_self_value_leaf:
                    rsr.win_bonus, rsr.floor_w, rsr.act_weights = eff_wb, eff_fw, eff_aw
                def collect_policy(k, o, l, i, qs=None, rolls=None, q_samples=None):
                    return act_policy(k, o, l, i, buf, qs, rolls, q_samples)
                collect_policy.takes_q = iter_has_search or iter_has_rs
                collect_policy.takes_q_samples = iter_has_search and s_target is not None
                # rollout choices ride in the live pass (same net, loop count and precision)
                collect_policy.takes_rolls = (iter_has_search or iter_has_rs) and active_loop != "adaptive"
                pool.run(mine, collect_policy, on_fight=on_fight,
                         on_terminal=on_terminal, on_restart=on_restart,
                         deadline_s=a.collect_timeout, search=search if iter_has_search else None,
                         run_search=rsr if iter_has_rs else None,
                         fight_rolls_to_workers=iter_has_search and not a.rollout_ckpt)
                results = list(pool.results)
                st_ = dict(pool.stats)
                g_line = " ".join(f"{n_}={g_.stats['graph']}/{g_.stats['eager']}e/{len(g_.graphs)}g"
                                  for n_, g_ in (("graphs", graphs), ("search_graphs", search_graphs)) if g_ is not None)
                pool_line = (f"pool: {g_line} policy {pool.policy_s:.0f}s (encode {ptime['encode']:.0f} "
                             f"forward {ptime['forward']:.0f} sample {ptime['sample']:.0f}) of {pool.wall:.0f}s, "
                             f"{pool.steps / max(1, pool.batches):.1f}/batch, "
                             f"recycled {pool.stats['recycled']}, lost {len(pool.lost)}, "
                             f"read max {pool.prof['read_max_s']:.1f}s cut {pool.prof['read_cut']} ")
            else:
                results = []
                st_ = {"crashed": 0, "stalled": 0, "recycled": 0, "relaunched": 0}
                pool_line = "pool: async-0 "
            if a.boss_restarts and mine:
                boss_pool.append(list(pool.boss_saves if a.boss_restart_source == "boss" else pool.fight_saves))
                if a.boss_restart_source == "hard" and pool.fight_saves:
                    fs_ = pool.fight_saves
                    by_room = collections.Counter(sv["room"] for sv in fs_)
                    print(f"    hard fights kept: {len(fs_)} ({sum(not sv['won'] for sv in fs_)} lost) | "
                          + " ".join(f"{k}={v}" for k, v in by_room.most_common()) + " | restarted: "
                          + " ".join(f"{k}={v}" for k, v in collections.Counter(
                              boss_groups_room.get(k_, "?") for k_ in {g[0] for g in boss_groups.values()}).most_common()),
                          flush=True)
                b_res = [r for r in results if r.run in boss_ids]
                results = [r for r in results if r.run not in boss_ids]
                if b_res:
                    # D9: does a shared world make siblings' boss outcomes agree more than different worlds?
                    beat = {r.run: int(r.won or r.act > boss_groups[r.run][2]) for r in b_res}
                    cells = collections.defaultdict(list)
                    for rid_, b_ in beat.items():
                        cells[boss_groups[rid_][:2]].append(b_)
                    same = diff_ = n_same = n_diff = 0
                    by_save = collections.defaultdict(dict)
                    for (k_, w_), v in cells.items():
                        by_save[k_][w_] = v
                        same += sum(x == y for i_, x in enumerate(v) for y in v[i_ + 1:])
                        n_same += len(v) * (len(v) - 1) // 2
                    for ws in by_save.values():
                        wl = list(ws.values())
                        for i_ in range(len(wl)):
                            for j_ in range(i_ + 1, len(wl)):
                                diff_ += sum(x == y for x in wl[i_] for y in wl[j_])
                                n_diff += len(wl[i_]) * len(wl[j_])
                    print(f"    boss restarts: {len(b_res)} runs from {len(by_save)} boss entries (pool "
                          f"{sum(len(x) for x in boss_pool)}): boss beaten {np.mean(list(beat.values())):.3f}, "
                          f"win {sum(r.won for r in b_res) / len(b_res):.3f}; sibling agreement same world "
                          f"{same / max(1, n_same):.3f} vs other world {diff_ / max(1, n_diff):.3f}", flush=True)
            if a.restarts and mine:
                save_pool.append([sv for sv in pool.saves if sv["act"] >= a.restart_min_act])
                r_res = [r for r in results if r.run in restart_ids]
                results = [r for r in results if r.run not in restart_ids]
                if r_res:
                    print(f"    restarts: {len(r_res)} runs from real runs' act-{a.restart_min_act + 1}+ saves "
                          f"(pool {sum(len(x) for x in save_pool)}): win {sum(r.won for r in r_res) / len(r_res):.3f}, "
                          f"reached act 3 {sum(1 for r in r_res if r.act >= 2 or r.won) / len(r_res):.3f}", flush=True)
            if worker is not None and worker_sent:
                rep = worker[0].recv()
                worker_rep_meta = rep
                # Worker runs are complete event sequences: replay them, one at a time, under
                # an env key no learner slot uses.
                rr_w = []
                replay(rep["runs"], -1, lambda k, *x: learner_sink(buf, k, *x), on_fight,
                       lambda k, rr: (rr_w.append(rr), on_terminal(k, rr)))
                results += rr_w
                for k_ in st_:
                    st_[k_] += rep["stats"][k_]
                if a.auto_balance_gpus and not jplan.get("async") and mine and rep["wall"] > 0 and pool.wall > 0:
                    # Smoothly shift whole seed groups so GPU 0 (worker) and GPU 1 (pool) finish together
                    diff_s = rep["wall"] - pool.wall
                    if abs(diff_s) > 2.0:
                        tgt_f = worker_group_frac[0] * (pool.wall / max(1e-3, 0.5 * (pool.wall + rep["wall"])))
                        worker_group_frac[0] = max(0.35, min(0.80, 0.5 * worker_group_frac[0] + 0.5 * tgt_f))
                async_tag = "async " if jplan.get("async") else ""
                pool_line += (f"| worker({async_tag}): {len(rr_w)} runs, {rep.get('g_str', '')}policy {rep['policy_s']:.0f}s of "
                              f"{rep['wall']:.0f}s, {rep['steps'] / max(1, rep['batches']):.1f}/batch, "
                              f"lost {len(rep['lost'])} ")
            env_fail = (st_["crashed"], st_["stalled"], st_["relaunched"])
        else:
            with VecRunEnv(n_envs=a.envs, characters=CHARS, runs_per_env=a.runs_per_env,
                           seed=f"{a.seed_prefix}{it}_", ascension=0, act_cap=a.act_cap,
                           run_offset=it * 1000, restarts=a.env_restarts,
                           # per arm, so two trainers (one per GPU) never share probe logs
                           out_dir=f"/tmp/alphaslayer_runserve_{arm}_") as venv:
                venv.run(lambda k, o, l, i: act_policy(k, o, l, i, buf), on_fight=on_fight,
                         on_terminal=on_terminal, deadline_s=a.collect_timeout,
                         on_restart=on_restart)
                results = list(venv.results)
                env_fail = (venv.crashed, venv.stalled, venv.restarted)
        buf.drop_open()
        steps = buf.done
        collect_s = time.time() - t0
        if steps and results:
            spr_ = len(steps) / max(1, len(results))
            steps_per_run_ema[0] = spr_ if steps_per_run_ema[0] is None else (0.5 * steps_per_run_ema[0] + 0.5 * spr_)
        # Out-of-sample skill of the value head: these values were predicted before these runs'
        # outcomes existed. It gates bootstrapping for the NEXT iteration.
        val_tgt = "ret" if a.return_mode == "progress" else "won"
        _, _, skill = P.value_skill(steps, target=val_tgt)
        if skill == skill:                       # not NaN (needs both outcomes present)
            skill_n += 1
            sk_c = max(-1.0, skill)              # clamp extreme iter-1 random-init negative spikes
            skill_ema = sk_c if skill_ema is None else (
                (1 - a.skill_ema) * skill_ema + a.skill_ema * sk_c)
        if new_harvest:
            with open(harvest_path, "a") as fh:
                for r in new_harvest:
                    fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            harvest = (harvest + new_harvest)[-a.curriculum_window:]

        # ---- combat curriculum: isolated act-2/3 fights, loss-weighted, same objective --------
        cur_line = ""
        if a.curriculum_every and it % a.curriculum_every == 0 and harvest:
            tc = time.time()
            from alphaslayer.deckeval import VecDeckEval
            picks = CU.choose_fights(harvest, stats, a.curriculum_fights, acts=cur_acts,
                                     mix=cur_mix, rng=random.Random(10_000 + it),
                                     pools=vocab.act_pools)
            pools = {}
            try:
                for act in sorted({r["act"] for r, _, _ in picks}):
                    # At least one env per character: a pool's envs are assigned round-robin
                    # by character, and a character with no env cannot play its fights.
                    pools[act] = VecDeckEval(n_envs=max(a.curriculum_envs, len(CHARS)),
                                             characters=CHARS,
                                             seed=f"UCUR{act}_{it}_",
                                             out_dir=f"/tmp/alphaslayer_ucur{act}_",
                                             act=act, stall_timeout=90.0)
                c_steps, c_res = CU.play_fights(
                    net, pools, picks, vocab, vocab.enc_ix, dev, bf16=a.bf16,
                    credit=dict(w_combat=a.w_combat, w_hp=a.w_hp, w_act=a.w_act,
                                w_fight=a.w_fight, lam=a.lam, bootstrap=bootstrap))
            finally:
                for pl_ in pools.values():
                    try:
                        pl_.close()
                    except Exception:
                        pass
            for enc, won, *_ in c_res:
                stats.update(enc, won)
            steps = steps + c_steps
            per = collections.defaultdict(lambda: [0, 0])
            for enc, won, *_ in c_res:
                per[enc][0] += int(won); per[enc][1] += 1
            cur_line = (f"    curriculum | {len(c_res)} fights, {len(c_steps)} steps, "
                        f"{time.time() - tc:.0f}s | " + " ".join(
                            f"{e.split('_BOSS')[0].split('_ELITE')[0]}={w}/{t}"
                            for e, (w, t) in sorted(per.items(), key=lambda kv: -kv[1][1])[:8]))
        if not steps:
            print(f"iter {it}: no completed runs; skipping", flush=True)
            continue

        # ---- PPO update --------------------------------------------------------------------
        # 1-step async pipelining: launch worker on GPU 0 for iter (it+1) BEFORE GPU 1 trains
        # Skip pre-launch right before an eval iteration so evaluate() can safely use worker for parallel eval
        next_is_eval = bool(a.eval_every and it % a.eval_every == 0)
        if (worker is not None and a.async_collect and not a.collect_only
                and not a.restarts and not a.boss_restarts and not next_is_eval
                and it < a.iters and (it + 1) >= a.async_start_iter):
            jnext = _build_pool_jobs(it + 1, use_async=True)
            if jnext["theirs"]:
                _send_worker(it + 1, jnext["theirs"], jnext["active_loop"],
                             pt_override=(jnext["pt_c"], jnext["pt_r"]),
                             rms_override=(jnext["rms_c"], jnext["rms_r"]))
                inflight_async = (it + 1, jnext)
        if a.trainer_cpus and inflight_async is None:
            # When games are idle during the update, let trainer use all cores; when async worker
            # is running 96 SimServe processes on game_cpus, keep trainer on mine_cpus to avoid contention.
            os.sched_setaffinity(0, range(os.cpu_count()))
        t1 = time.time()
        records = [{"kind": s.kind, "obs": s.obs, "legal": s.legal, "enc": s.enc} for s in steps]
        packed = DS.Packed(DS.pack(records, vocab))
        pack_s = time.time() - t1
        del records
        rc_line = ""
        if critic is not None:
            rc_line = run_critic_potentials(critic, packed, steps, buf.runs, a, bootstrap, fcrit)
        if rsr is not None and rsr.vfit is not None:
            tv = time.time()
            print(f"    {rsr.vfit.end_iteration(steps)} | {time.time() - tv:.0f}s", flush=True)
            if rsr.vfit.heads:
                set_v_gates(rsr, a)
                on = [k for k, v in rsr.v_gate.items() if v]
                print(f"    run search: whole-run leaf {'on: ' + ' '.join(on) if on else 'off'} "
                      f"(dmg {a.run_v_dmg}, future {a.run_v_future}; held-out R2 "
                      + " ".join(f"{k} {v:+.3f}" for k, v in rsr.vfit.r2.items()) + ")", flush=True)
        for s_ in steps:
            s_.enc = None
        if a.dump_steps:
            dump_steps(a.dump_steps, it, packed, steps, buf.runs)
        if a.collect_only:
            n = len(results)
            print(f"iter {it:4d}/{a.iters} COLLECT runs={n} win={sum(r.won for r in results) / max(1, n):.3f} "
                  f"a1={sum(1 for r in results if r.act >= 1 or r.won) / max(1, n):.3f} "
                  f"a2={sum(1 for r in results if r.act >= 2 or r.won) / max(1, n):.3f} "
                  f"skill={skill:+.3f} steps={len(steps)} "
                  f"crash/stall/relaunch={env_fail[0]}/{env_fail[1]}/{env_fail[2]} "
                  f"collect {collect_s:.0f}s {pool_line}", flush=True)
            continue
        grp_line = ""
        if a.group_baseline or a.boss_restarts:
            # with boss restarts only their sibling groups have >= 2 runs (live runs are groups of one)
            split_cr = bool(bootstrap and eff_lam_run is not None and abs(eff_lam_run - eff_lam) > 1e-9)
            n_adj = P.seed_group_baseline(steps, buf.runs, mode=a.group_baseline_mode,
                                          bootstrap=bootstrap, lam=eff_lam, split_combat_run=split_cr)
            grp_line = f"grp_adj={n_adj / max(1, len(steps)):.2f} "
        if hist_bl is not None:
            n_adj = hist_bl.apply(steps, buf.runs, (it - 1) // a.seed_block)
            grp_line = f"hist_adj={n_adj / max(1, len(steps)):.2f} "
            torch.save(hist_bl.__dict__, hist_path + ".tmp")
            os.replace(hist_path + ".tmp", hist_path)
        # A non-finite output of one collection forward (rare and transient: kr_a it9, m4_m12 it48) made its kind's
        # normalised advantages all NaN, so every optimizer step was non-finite and skipped: the whole update lost
        # (with --kind-replay, the next ones too). Such rows, and the run's earlier rows that a NaN value reaches
        # through the TD return, now leave the update (no step, no value target, not replayed).
        def finite_row(s_):
            return (math.isfinite(s_.adv) and math.isfinite(s_.logp)
                    and (s_.target is None or bool(np.isfinite(np.asarray(s_.target, np.float64)).all())))
        bad_rows = np.array([not finite_row(s_) for s_ in steps], bool)
        for j in np.flatnonzero(bad_rows):
            steps[j].adv, steps[j].ret, steps[j].target = 0.0, float("nan"), None
        adv = P.normalise_advantages(steps, center=a.adv_center, by_char=a.adv_char_norm)
        cloc_line = ""
        if a.combat_local_w > 0:
            if bootstrap and a.combat_local_boot_w >= 0:
                if a.combat_local_boot_w > 0:
                    cloc_n = P.add_combat_local_credit(steps, adv, a.combat_local_boot_w, by_char=a.adv_char_norm)
                    cloc_line = f"cloc={cloc_n}({a.combat_local_boot_w:g}) "
                else:
                    cloc_line = "cloc=off(boot) "
            elif a.combat_local_off_boot and bootstrap:
                cloc_line = "cloc=off(boot) "
            else:
                cloc_n = P.add_combat_local_credit(steps, adv, a.combat_local_w, by_char=a.adv_char_norm)
                cloc_line = f"cloc={cloc_n} "
        if a.adv_exp_beta > 0:
            adv = P.exp_weight_advantages(steps, adv, beta=a.adv_exp_beta, w_max=a.adv_exp_max, by_char=a.adv_char_norm)
        # Per-kind advantage means. Normalisation centres each HALF (fight / run), but the loss
        # averages per KIND, so a kind whose advantages are systematically negative pushes
        # probability away from whatever it sampled, and its entropy rises. Logged every
        # iteration so that bias is visible.
        kadv = collections.defaultdict(list)
        for s_, an in zip(steps, adv):
            kadv[s_.kind].append((s_.adv, float(an)))
        adv_line = " ".join(
            f"{k}:{np.mean([x for x, _ in v]):+.3f}/{np.mean([y for _, y in v]):+.2f}"
            for k, v in sorted(kadv.items(), key=lambda kv: -len(kv[1])))
        if bad_rows.any():
            adv_line += f" | non-finite: {int(bad_rows.sum())} rows left out"
        arr = lambda f, dt=np.float32: np.array([f(s) for s in steps], dt)
        T_ = {"a": arr(lambda s: s.a, np.int64), "old_logp": arr(lambda s: s.logp),
              "adv": adv, "ret": arr(lambda s: s.ret),
              "kind": arr(lambda s: FT.DKINDS.index(s.kind), np.int64),
              "act": arr(lambda s: s.act, np.int64),
              "act_clear": arr(lambda s: s.act_clear), "reach_act3": arr(lambda s: s.reach_act3),
              "floors_left": arr(lambda s: s.floors_left), "fight_won": arr(lambda s: s.fight_won),
              "fight_hp": arr(lambda s: s.fight_hp), "loop": arr(lambda s: s.loop, np.int64)}
        isw_line = ""
        if act_temp is not None or act_run_temp is not None or a.run_eps > 0:
            isw_arr = arr(lambda s: s.is_w)
            T_["is_w"] = isw_arr
            isw_line = f"isw={float(isw_arr.mean()):.2f}[{float(isw_arr.min()):.2f},{float(isw_arr.max()):.2f}] "
        if a.adv_char_norm:
            T_["row_w"] = P.char_row_weights(
                steps,
                char_scores=(_active_char_scores() if a.char_grad_focus > 0 else None),
                focus=a.char_grad_focus)
        # M9: searched decisions learn from the search policy (distillation), not from PPO:
        # they acted from pi', so the PPO ratio against pi would be wrong
        searched = np.array([s.target is not None for s in steps], bool)
        if searched.any():
            adv = np.where(searched, 0.0, adv).astype(np.float32)
            T_["adv"] = adv
            n_c = max(len(s.legal) for s in steps)
            sp_all = np.zeros((len(steps), n_c), np.float32)
            for j in np.flatnonzero(searched):
                t_ = steps[j].target
                sp_all[j, :len(t_)] = t_
            if a.no_fight_distill:     # ablation: searched fight rows get no step at all (adv 0 above)
                fight_ = np.array([s.kind == "combat" for s in steps], bool)
                sp_all[searched & fight_] = 0.0
                T_["searched"] = searched & ~fight_
                print(f"    no fight distill: {int((searched & fight_).sum())} searched fight rows dropped "
                      f"({int((searched & ~fight_).sum())} run rows still distil)", flush=True)
            else:
                T_["searched"] = searched
            if a.fight_distill_scale != 1.0:
                fight_ = np.array([s.kind == "combat" for s in steps], bool)
                T_["searched"] = np.where(T_["searched"] & fight_, a.fight_distill_scale,
                                          T_["searched"].astype(np.float32)).astype(np.float32)
            if a.monster_distill_weight >= 0:
                mon_ = np.array([s.kind == "combat" and s.room == "Monster" for s in steps], bool)
                w_ = np.asarray(T_["searched"], np.float32)
                T_["distill_den"] = ((w_ > 0) & ~mon_).astype(np.float32)
                T_["searched"] = np.where(mon_ & (w_ > 0), a.monster_distill_weight, w_).astype(np.float32)
                print(f"    monster distill: {int(((w_ > 0) & mon_).sum())} normal-room rows at weight "
                      f"{a.monster_distill_weight:g}, uncounted; mean over {int(T_['distill_den'].sum())} other "
                      f"searched rows", flush=True)
            if a.no_run_distill:       # ablation: searched run rows get no step at all (adv 0 above)
                run_ = np.array([s.kind != "combat" for s in steps], bool)
                sp_all[searched & run_] = 0.0
                T_["searched"] = np.where(run_, 0, T_["searched"]).astype(T_["searched"].dtype)
                print(f"    no run distill: {int((searched & run_).sum())} searched run rows dropped", flush=True)
            T_["search_p"] = sp_all
        if a.pg_kinds:
            keep_k = set() if a.pg_kinds == "none" else set(a.pg_kinds.split(","))   # none = no PG step at all
            bad = keep_k - set(FT.DKINDS)
            if bad:
                raise SystemExit(f"--pg-kinds: unknown kinds {sorted(bad)} (known: {FT.DKINDS})")
            off = np.array([s_.kind not in keep_k for s_ in steps], bool)
            adv = np.where(off, 0.0, adv).astype(np.float32)
            T_["adv"] = adv
            adv_line += f" | pg off for {int(off.sum())} rows ({', '.join(sorted(set(FT.DKINDS) - keep_k))})"
        if a.no_run_pg:                # ablation: run decisions take no policy-gradient step
            run_ = np.array([s.kind != "combat" for s in steps], bool)
            adv = np.where(run_, 0.0, adv).astype(np.float32)
            T_["adv"] = adv
            print(f"    no run PG: {int((run_ & ~searched).sum())} unsearched run rows get adv 0", flush=True)
        # --no-boss-pg: boss-fight decisions take no policy-gradient step (M14 run 4's regression,
        # 2026-10-22). The fight-win head saturates per boss fight (51-72% of steps at <0.01 or
        # >0.99, uncorrelated with hp%), so within-fight TD lands ~60% of a boss fight's credit on
        # its last 3 choices whatever decided it. Normal runs' boss decisions are all searched
        # (distilled); restart runs' were the only PPO-credited ones, and taught the act-2 boss
        # regression (logs/m14_diag_r4). Their value and aux labels still train.
        if a.no_boss_pg:
            boss_rows = np.array([s.kind == "combat" and s.boss_fight for s in steps], bool)
            if a.boss_restarts and a.boss_restart_pg:
                # grouped boss-entry restarts: their boss decisions keep the (sibling-baselined) step
                in_br = np.zeros(len(steps), bool)
                o_ = 0
                for info in buf.runs:
                    if info.get("run_id", -1) in boss_ids and info.get("group", -1) >= 1_000_000:
                        in_br[o_:o_ + info["n"]] = True
                    o_ += info["n"]
                adv_line += f" | boss PG kept on {int((boss_rows & in_br).sum())} boss-restart rows"
                boss_rows &= ~in_br
            adv = np.where(boss_rows, 0.0, adv).astype(np.float32)
            T_["adv"] = adv
            adv_line += (f" | no boss PG: {int(boss_rows.sum())} boss rows "
                         f"({int((boss_rows & ~searched).sum())} unsearched)")
        # --kind-replay: the listed kinds' PPO rows of the last --kind-replay-iters iterations join this update, so
        # each of those kinds' policy gradient averages over that many iterations' runs (the diagnostic battery's
        # critical batch: >1000 runs for events, rest sites and potions, ~400-580 per iteration here). Each row keeps
        # the log-prob of the policy that played it (PPO's ratio and clip bound the staleness) and its own
        # iteration's normalised advantage; searched rows (distillation targets) are not kept.
        n_cur, packed_ppo, rep_line = len(steps), packed, ""
        if kind_replay is not None:
            rk = set(a.kind_replay.split(","))
            adv_ = np.asarray(T_["adv"])
            sel = [j for j, s_ in enumerate(steps) if s_.kind in rk and not searched[j] and adv_[j] != 0.0]
            prev = list(kind_replay)
            if sel:
                kind_replay.append((DS.subset_packed(packed, sel), {k: np.asarray(v)[sel].copy() for k, v in T_.items()}))
            else:
                kind_replay.append((None, {}))
            valid_prev = [(p_, tt_) for p_, tt_ in prev if p_ is not None and p_.n > 0]
            if valid_prev:
                packed_ppo = DS.concat_packed([packed] + [p_ for p_, _ in valid_prev])
                for k in list(T_):
                    cur = np.asarray(T_[k])
                    parts_ = [cur] + [np.asarray(tt_[k]) if k in tt_ else np.zeros((p_.n,) + cur.shape[1:], cur.dtype)
                                      for p_, tt_ in valid_prev]
                    if cur.ndim == 2:
                        w_ = max(v.shape[1] for v in parts_)
                        parts_ = [np.pad(v, ((0, 0), (0, w_ - v.shape[1]))) for v in parts_]
                    T_[k] = np.concatenate([v.astype(cur.dtype) for v in parts_])
                n_rep = packed_ppo.n - n_cur
                rep_line = (f" | kind replay +{n_rep} rows from {len(valid_prev)} earlier iterations ("
                            + " ".join(f"{FT.DKINDS[k_]}={int(c_)}" for k_, c_ in
                                       zip(*np.unique(T_["kind"][n_cur:], return_counts=True))) + ")")
        n_rows = packed_ppo.n
        rng = random.Random(it)
        # --val-per-run: mask value and run-level aux labels to N distinct-floor states per run
        # so the value/aux heads generalize across runs instead of memorizing ~350 correlated steps
        val_idx = None
        if a.val_per_run > 0:
            val_idx = [i for i in P.subsample_run_indices(steps, buf.runs, a.val_per_run, rng) if not bad_rows[i]]
            vmask = np.zeros(n_rows, bool)
            if val_idx:
                vmask[val_idx] = True
            T_["ret"] = np.where(vmask, T_["ret"], np.float32(float("nan")))
            T_["act_clear"] = np.where(vmask, T_["act_clear"], np.float32(-1.0))
            T_["reach_act3"] = np.where(vmask, T_["reach_act3"], np.float32(-1.0))
            T_["floors_left"] = np.where(vmask, T_["floors_left"], np.float32(float("nan")))
        if ppg_replay is not None:
            cur_vidx = val_idx if val_idx is not None else [i for i in range(n_cur) if not bad_rows[i]]
            if cur_vidx:
                v_keys = ("ret", "act_clear", "reach_act3", "floors_left", "fight_won", "fight_hp", "kind", "loop", "act")
                ppg_replay.append((DS.subset_packed(packed, cur_vidx),
                                   {k: np.asarray(T_[k])[cur_vidx].copy() for k in v_keys}))
        if distill_replay is not None and searched.any():
            cur_sidx = [i for i in range(n_cur) if searched[i] and not bad_rows[i]]
            if cur_sidx:
                dr_t = {k: np.asarray(T_[k])[cur_sidx].copy() for k in ("search_p", "searched", "kind", "act", "loop")}
                dr_t["row_w"] = (np.asarray(T_["row_w"], np.float32)[cur_sidx].copy()
                                 if "row_w" in T_ else np.ones(len(cur_sidx), np.float32))
                distill_replay.append((DS.subset_packed(packed, cur_sidx), dr_t))
        lr_span_ = a.lr_anneal_iters if a.lr_anneal_iters > 0 else a.iters
        frac_ = min(1.0, (it - 1) / max(1, lr_span_ - 1))
        pt_lr_mult = 1.0
        if a.policy_temp_lr_scale > 0.0 and (iter_pt_c is not None or iter_pt_r is not None):
            min_tau = min([x for tup in (iter_pt_c, iter_pt_r) if tup is not None for x in tup])
            pt_lr_mult = min(1.0, max(0.05, min_tau) ** float(a.policy_temp_lr_scale))
        if a.lr_min > 0:
            cur_lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1.0 + math.cos(math.pi * frac_))
            for pg_ in opt.param_groups:
                pg_["lr"] = cur_lr * pt_lr_mult
            if opt_aux is not None:
                cur_aux_lr = (a.ppg_lr or a.lr) * (cur_lr / max(1e-12, a.lr))
                for pg_ in opt_aux.param_groups:
                    pg_["lr"] = cur_aux_lr
            if opt_distill is not None:
                base_d_lr = a.distill_lr if a.distill_phase else a.distill_replay_lr
                cur_d_lr = base_d_lr * (cur_lr / max(1e-12, a.lr))
                for pg_ in opt_distill.param_groups:
                    pg_["lr"] = cur_d_lr
        elif pt_lr_mult != 1.0:
            for pg_ in opt.param_groups:
                pg_["lr"] = a.lr * pt_lr_mult
        ent_span_ = a.ent_anneal_iters if a.ent_anneal_iters > 0 else a.iters
        ent_frac_ = min(1.0, (it - 1) / max(1, ent_span_ - 1))
        cur_ent = (a.ent_coef_min + 0.5 * (a.ent_coef - a.ent_coef_min) * (1.0 + math.cos(math.pi * ent_frac_))
                   if a.ent_coef_min >= 0 else a.ent_coef)
        cur_c_ent = None
        if a.combat_ent_coef >= 0:
            cur_c_ent = (a.combat_ent_coef_min + 0.5 * (a.combat_ent_coef - a.combat_ent_coef_min)
                         * (1.0 + math.cos(math.pi * ent_frac_))
                         if a.combat_ent_coef_min >= 0 else a.combat_ent_coef)
        cur_l2 = (a.run_logit_l2_min + 0.5 * (a.run_logit_l2 - a.run_logit_l2_min)
                  * (1.0 + math.cos(math.pi * ent_frac_))
                  if a.run_logit_l2_min >= 0 else a.run_logit_l2)
        fixed_loop = int(active_loop) if active_loop.isdigit() else None
        T_dev = {k: torch.as_tensor(v).to(dev) for k, v in T_.items()}   # once per iteration
        def _row_toks(p_):
            nt = p_.a["n_tokens"]
            if net.cfg.get("split_readout"):
                nt = nt + 3
            if net.cfg.get("unpool_epow"):
                off = p_.a["off_ent"]
                ep_cs = np.concatenate([[0], np.cumsum(np.minimum(p_.a["epow_n"], FT.CAPS["epow"]))])
                nt = nt + (ep_cs[off[1:]] - ep_cs[off[:-1]])
            return nt
        n_tok = _row_toks(packed_ppo)
        kl_coef = a.kl_coef * (max(0.0, 1.0 - (it - 1) / a.kl_anneal) if a.kl_anneal > 0 else 1.0)
        net.train()
        net.detach_heads = a.ppg and not a.ppg_aux_only
        net.skip_val_aux = bool(a.ppg_aux_only)
        agg = collections.defaultdict(float)
        agg_t: dict[str, torch.Tensor] = {}
        nb = n_opt = 0

        row_loop = T_["loop"]
        def epoch_batches(subset=None, row_loop_=None, n_tok_=None):
            rl_ = row_loop if row_loop_ is None else row_loop_
            nt_ = n_tok if n_tok_ is None else n_tok_
            order = ([i for i in range(n_rows) if i >= n_cur or not bad_rows[i]]
                     if subset is None else list(subset))
            # Group by loop depth so every minibatch has uniform loop count (fast compiled trunk,
            # zero wasted loop=2 compute on loop=1 rows), then full-epoch sort by n_tok ascending
            # within each loop group to minimize quadratic attention padding.
            by_lp = collections.defaultdict(list)
            for i in order:
                by_lp[fixed_loop if fixed_loop is not None else int(rl_[i])].append(i)
            bs = []
            for grp in by_lp.values():
                rng.shuffle(grp)
                grp.sort(key=lambda i: int(nt_[i]))
                if a.max_batch_tokens > 0 or a.max_batch_quad > 0:
                    cur_b = []
                    for idx_i in grp:
                        # grp is sorted by n_tok ascending, so n_tok[idx_i] is the batch max
                        n_i = int(nt_[idx_i])
                        nb_ = len(cur_b) + 1
                        over_lin = a.max_batch_tokens > 0 and nb_ * n_i > a.max_batch_tokens
                        over_quad = a.max_batch_quad > 0 and nb_ * n_i * (n_i + 64) > a.max_batch_quad
                        if cur_b and (len(cur_b) >= a.minibatch or over_lin or over_quad):
                            bs.append(cur_b)
                            cur_b = []
                        cur_b.append(idx_i)
                    if cur_b:
                        bs.append(cur_b)
                else:
                    bs += [grp[j:j + a.minibatch] for j in range(0, len(grp), a.minibatch)]
            rng.shuffle(bs)
            return bs

        def build_host_slabs(idx, pk_=packed_ppo, nt_=n_tok):
            inp_np, _ = DS.make_batch_packed(pk_, idx, need_tgt=False)
            ix_arr = np.asarray(idx, np.int64)
            inp_np["_row_idx"] = ix_arr
            raw_n = max(1, int(nt_[ix_arr].max())) if len(ix_arr) else 1
            pack_n = ((raw_n + 15) // 16) * 16
            return pack_host_slabs(inp_np, pin_memory=(dev.type == "cuda")), pack_n

        def batch_inputs(idx, pre_slabs=None, pk_=packed_ppo, nt_=n_tok, td_=T_dev):
            slabs, pack_n = build_host_slabs(idx, pk_=pk_, nt_=nt_) if pre_slabs is None else pre_slabs
            inp = slabs_to_device(slabs, dev, non_blocking=(dev.type == "cuda"))
            ix = inp.pop("_row_idx")
            inp["pack_n"] = pack_n
            tgt = {k: v[ix] for k, v in td_.items()}
            tgt["cand_mask"] = inp["cand_mask"]
            if "search_p" in tgt:          # to this batch's candidate width
                w_ = tgt["cand_mask"].shape[1]
                sp_ = tgt["search_p"][:, :w_]
                if sp_.shape[1] < w_:
                    sp_ = F.pad(sp_, (0, w_ - sp_.shape[1]))
                tgt["search_p"] = sp_
            return inp, tgt

        def iter_prefetched(batches, ex, pk_=packed_ppo, nt_=n_tok):
            if ex is None or len(batches) <= 1:
                for bi, idx in enumerate(batches):
                    yield bi, idx, None
                return
            depth = max(2, a.prefetch_workers * 2)
            futs = collections.deque()
            nxt = 0
            try:
                while nxt < len(batches) and len(futs) < depth:
                    futs.append((nxt, batches[nxt], ex.submit(build_host_slabs, batches[nxt], pk_, nt_)))
                    nxt += 1
                while futs:
                    bi, idx, fut = futs.popleft()
                    slabs = fut.result()
                    if nxt < len(batches):
                        futs.append((nxt, batches[nxt], ex.submit(build_host_slabs, batches[nxt], pk_, nt_)))
                        nxt += 1
                    yield bi, idx, slabs
            finally:
                for _, _, fut in futs:
                    fut.cancel()
                for _, _, fut in futs:
                    if not fut.cancelled():
                        try:
                            fut.result()
                        except Exception:
                            pass

        # --ppg: clip policy, value_head, and aux heads independently so noisy aux head spikes
        # never shrink value_head or policy trunk updates.
        val_head_params = [p_ for n_, p_ in net.named_parameters() if n_.startswith(("value_head.", "val_xattn_"))]
        aux_head_params = [p_ for n_, p_ in net.named_parameters() if n_.startswith("aux.")]
        pol_params = [p_ for n_, p_ in net.named_parameters() if not n_.startswith(("value_head.", "val_xattn_", "aux."))]
        def fwd_bwd(idx, w, pre_slabs=None):
            """Forward and backward of rows idx, the loss weighted w / --accum. Returns (loss parts, None), or
            (None, "fwd" | "bwd"): the phase a GPU out-of-memory error hit."""
            phase = "fwd"
            try:
                inp, tgt = batch_inputs(idx, pre_slabs=pre_slabs)
                batch_loop = fixed_loop if fixed_loop is not None else int(row_loop[idx[0]])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                    out = net(inp, loop=batch_loop)
                    anchor_logp = None
                    if kl_coef > 0 and anchor is not None:
                        with torch.no_grad():
                            aout = anchor(inp, loop=batch_loop)
                            alg_eff, _ = P.apply_policy_temp(aout["logits"].float(), tgt["cand_mask"], tgt["kind"],
                                                             tgt.get("act"), iter_pt_c, iter_pt_r,
                                                             logit_rms_scale=iter_rms_c,
                                                             logit_rms_run_scale=iter_rms_r)
                            anchor_logp = F.log_softmax(alg_eff, -1)
                total, parts = P.ppo_loss(out, tgt, clip=a.clip, ent_coef=cur_ent,
                                          vf_coef=a.vf_coef, aux_coef=a.aux_coef,
                                          run_weight=a.run_weight, anchor_logp=anchor_logp,
                                          kl_coef=kl_coef, kind_weight=a.kind_weight,
                                          kl_run_mult=a.kl_run_mult,
                                          distill_coef=(0.0 if a.distill_phase else (a.distill_coef if a.search_rooms or a.run_search else 0.0)),
                                          norm_ent=a.norm_ent, run_uni_kl=a.run_uni_kl,
                                          run_logit_l2=cur_l2, combat_ent_coef=cur_c_ent,
                                          skip_val_aux=bool(a.ppg_aux_only),
                                          act_ent_mult=act_ent_mult,
                                          distill_min_den=a.distill_min_den,
                                          distill_split=bool(a.distill_split),
                                          fight_distill_scale=a.fight_distill_scale,
                                          distill_act_weights=distill_act_weights,
                                          policy_temp=iter_pt_c, policy_run_temp=iter_pt_r,
                                          logit_rms_scale=iter_rms_c, logit_rms_run_scale=iter_rms_r)
                phase = "bwd"
                (total * (w / a.accum)).backward()
                return {k: v.detach() for k, v in parts.items()}, None
            except torch.OutOfMemoryError:
                return None, phase       # the frame (and the traceback's activations) go with the return

        oom_n = collections.Counter()
        ep_done = 0
        prefetch_ex = (concurrent.futures.ThreadPoolExecutor(max_workers=a.prefetch_workers)
                       if a.prefetch_workers > 0 else None)
        try:
            for ep in range(a.epochs):
                ep_done = ep + 1
                ep_akl_t = torch.zeros((), device=dev, dtype=torch.float32)
                ep_nb = 0
                batches = epoch_batches()
                opt.zero_grad(set_to_none=True)
                for bi, idx, pre_slabs in iter_prefetched(batches, prefetch_ex):
                    # An oversized minibatch (M13 it43: the anchor forward, 17.5 of 20 GB in use) is split in halves until
                    # it fits, each half's loss weighted by its share. Skipping it instead lost the minibatch and the
                    # step's accumulated gradient, and lost the longest states most: 0-17 minibatches per iteration at
                    # one core pass, 34-70 at --loop-policy 2 (sweep 10-30). Only an error inside backward, which may
                    # have added part of a gradient, still costs the step's accumulated gradient.
                    pieces, res = [(list(idx), 1.0, pre_slabs)], []
                    while pieces:
                        idx_, w_, sl_ = pieces.pop()
                        parts, phase = fwd_bwd(idx_, w_, pre_slabs=sl_)
                        if parts is not None:
                            res.append((parts, w_))
                            continue
                        torch.cuda.empty_cache()
                        oom_n[phase] += 1
                        if phase == "bwd":
                            opt.zero_grad(set_to_none=True)
                            res.clear()
                        if len(idx_) == 1:
                            oom_n["rows lost"] += 1
                            continue
                        h = len(idx_) // 2
                        pieces += [(idx_[:h], w_ * h / len(idx_), None),
                                   (idx_[h:], w_ * (len(idx_) - h) / len(idx_), None)]
                    if not res:
                        continue
                    w_sum = sum(w for _, w in res)
                    for parts, w_ in res:
                        scale = w_ / w_sum
                        for k, v in parts.items():
                            val = v.float() * scale
                            agg_t[k] = agg_t[k] + val if k in agg_t else val
                        ep_akl_t = ep_akl_t + parts.get("kl_est", parts["approx_kl"]).float() * scale
                    nb += 1
                    ep_nb += 1
                    if (bi + 1) % a.accum and bi + 1 < len(batches):
                        continue                     # accumulate until --accum minibatches
                    # One sync: a non-finite gradient anywhere makes the total norm non-finite. The
                    # per-parameter check this replaces synced ~200 times per minibatch (15 s of a
                    # profiled 2-iteration run).
                    if a.ppg_aux_only:
                        pol_gn = torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                        val_gn = torch.zeros((), device=dev, dtype=torch.float32)
                        aux_gn = torch.zeros((), device=dev, dtype=torch.float32)
                        gnorm = pol_gn
                        agg_t["pol_gnorm"] = (agg_t["pol_gnorm"] + pol_gn.float()
                                              if "pol_gnorm" in agg_t else pol_gn.float())
                        agg_t["val_gnorm"] = agg_t.get("val_gnorm", val_gn)
                        agg_t["aux_gnorm"] = agg_t.get("aux_gnorm", aux_gn)
                        agg_t["pol_clipped"] = (agg_t["pol_clipped"] + (pol_gn > 1.0).float()
                                                if "pol_clipped" in agg_t else (pol_gn > 1.0).float())
                        agg_t["val_clipped"] = agg_t.get("val_clipped", val_gn)
                        agg_t["aux_clipped"] = agg_t.get("aux_clipped", aux_gn)
                    elif a.ppg:
                        pol_gn = torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                        val_gn = torch.nn.utils.clip_grad_norm_(val_head_params, a.val_grad_clip)
                        aux_gn = torch.nn.utils.clip_grad_norm_(aux_head_params, 1.0)
                        head_gn = val_gn + aux_gn
                        gnorm = pol_gn + head_gn
                        agg_t["pol_gnorm"] = (agg_t["pol_gnorm"] + pol_gn.float()
                                              if "pol_gnorm" in agg_t else pol_gn.float())
                        agg_t["val_gnorm"] = (agg_t["val_gnorm"] + val_gn.float()
                                              if "val_gnorm" in agg_t else val_gn.float())
                        agg_t["aux_gnorm"] = (agg_t["aux_gnorm"] + aux_gn.float()
                                              if "aux_gnorm" in agg_t else aux_gn.float())
                        agg_t["pol_clipped"] = (agg_t["pol_clipped"] + (pol_gn > 1.0).float()
                                                if "pol_clipped" in agg_t else (pol_gn > 1.0).float())
                        agg_t["val_clipped"] = (agg_t["val_clipped"] + (val_gn > a.val_grad_clip).float()
                                                if "val_clipped" in agg_t else (val_gn > a.val_grad_clip).float())
                        agg_t["aux_clipped"] = (agg_t["aux_clipped"] + (aux_gn > 1.0).float()
                                                if "aux_clipped" in agg_t else (aux_gn > 1.0).float())
                    else:
                        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    agg_t["gnorm"] = agg_t["gnorm"] + gnorm.float() if "gnorm" in agg_t else gnorm.float()
                    agg_t["clipped"] = (agg_t["clipped"] + (gnorm > 1.0).float()
                                        if "clipped" in agg_t else (gnorm > 1.0).float())
                    if torch.isfinite(gnorm):
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    n_opt += 1
                    if a.target_kl > 0 and ep > 0 and ep_nb >= 32 and ep_nb % 32 == 0 and (float(ep_akl_t) / ep_nb) > a.target_kl:
                        break
                if a.target_kl > 0 and ep_nb > 0 and (float(ep_akl_t) / ep_nb) > a.target_kl:
                    break
            for k, v in agg_t.items():
                agg[k] = float(v)
            if oom_n:
                print(f"    train: GPU out of memory {oom_n['fwd']}x in forward, {oom_n['bwd']}x in backward "
                      f"(accumulated gradient lost); minibatches split, {oom_n['rows lost']} single rows lost", flush=True)
            dph_line = ""
            if a.distill_phase and opt_distill is not None and searched.any():
                s_idx = [j for j in range(n_cur) if searched[j] and not bad_rows[j]]
                if s_idx:
                    d_to_loc = np.full(n_rows, -1, np.int64)
                    d_to_loc[np.asarray(s_idx, np.int64)] = np.arange(len(s_idx), dtype=np.int64)
                    d_cand_max = max(1, int(T_["search_p"].shape[1]))
                    old_lp_d = torch.zeros((len(s_idx), d_cand_max), dtype=torch.float32, device=dev)
                    net.eval()
                    net.skip_val_aux = True
                    with torch.no_grad():
                        for _, idx_d, sl_d in iter_prefetched(epoch_batches(s_idx), prefetch_ex):
                            inp_d, tgt_d = batch_inputs(idx_d, pre_slabs=sl_d)
                            b_lp = fixed_loop if fixed_loop is not None else int(row_loop[idx_d[0]])
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                                o_d = net(inp_d, loop=b_lp)
                                olp_d = F.log_softmax(o_d["logits"].float(), -1)
                            loc_d = torch.as_tensor(d_to_loc[np.asarray(idx_d, np.int64)], device=dev)
                            w_c = min(d_cand_max, olp_d.shape[1])
                            old_lp_d[loc_d, :w_c] = olp_d[:, :w_c]
                    net.train()
                    dagg = collections.defaultdict(float)
                    dnb = 0
                    d_kl_last = 0.0
                    d_mb = a.distill_minibatch if a.distill_minibatch > 0 else a.minibatch
                    stop_dph = False
                    for _ in range(max(1, a.distill_epochs)):
                        # Shuffle searched rows without n_tok sorting so every minibatch mixes macro VinePPO + combat FightSearch
                        d_by_lp = collections.defaultdict(list)
                        for j_ in s_idx:
                            d_by_lp[fixed_loop if fixed_loop is not None else int(row_loop[j_])].append(j_)
                        d_batches = []
                        for grp_ in d_by_lp.values():
                            rng.shuffle(grp_)
                            for k_ in range(0, len(grp_), d_mb):
                                chunk_ = grp_[k_:k_ + d_mb]
                                if d_batches and len(chunk_) < max(8, d_mb // 4) and len(d_batches[-1]) + len(chunk_) <= d_mb + max(8, d_mb // 4):
                                    d_batches[-1].extend(chunk_)
                                else:
                                    d_batches.append(chunk_)
                        rng.shuffle(d_batches)
                        d_kl_ep = 0.0
                        d_kl_n = 0
                        for _, idx_d, sl_d in iter_prefetched(d_batches, prefetch_ex):
                            opt_distill.zero_grad(set_to_none=True)
                            inp_d, tgt_d = batch_inputs(idx_d, pre_slabs=sl_d)
                            b_lp = fixed_loop if fixed_loop is not None else int(row_loop[idx_d[0]])
                            loc_d = torch.as_tensor(d_to_loc[np.asarray(idx_d, np.int64)], device=dev)
                            w_c = tgt_d["cand_mask"].shape[1]
                            olp_b = old_lp_d[loc_d, :w_c]
                            if olp_b.shape[1] < w_c:
                                olp_b = F.pad(olp_b, (0, w_c - olp_b.shape[1]))
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                                o_d = net(inp_d, loop=b_lp)
                            d_tot, d_parts = P.distill_phase_loss(o_d, tgt_d, olp_b, macro_w=a.distill_macro_w)
                            cur_kl = float(d_parts["distill_kl"].detach())
                            if a.distill_kl > 0 and dnb > 0 and cur_kl > a.distill_kl:
                                d_kl_last = cur_kl
                                stop_dph = True
                                break
                            d_tot.backward()
                            d_gn = torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                            if torch.isfinite(d_gn):
                                opt_distill.step()
                            for k_, v_ in d_parts.items():
                                dagg[k_] += float(v_.detach())
                            d_kl_ep += cur_kl
                            d_kl_n += 1
                            dnb += 1
                        if d_kl_n > 0:
                            d_kl_last = d_kl_ep / d_kl_n
                        if stop_dph or (a.distill_kl > 0 and d_kl_n > 0 and d_kl_last > a.distill_kl):
                            break
                    del old_lp_d
                    if dnb > 0:
                        dph_line = (f"dph(n={len(s_idx)} st={dnb} mac={dagg['distill_macro']/dnb:.3f} "
                                    f"cmb={dagg['distill_combat']/dnb:.3f} kl={d_kl_last:.4f}) ")
            elif distill_replay is not None and len(distill_replay) > 0 and opt_distill is not None:
                # Stage V AlphaZero sliding-window search-target replay: consolidate recent 3-ply
                # Beam Search + VinePPO targets with exponential recency decay and a strict KL guard.
                dr_pk = DS.concat_packed([p_ for p_, _ in distill_replay])
                n_dr_its = len(distill_replay)
                dr_T_np = {}
                for k_ in ("searched", "kind", "act", "loop", "row_w"):
                    dr_T_np[k_] = np.concatenate([t_[k_] for _, t_ in distill_replay], axis=0)
                sp_w = max(t_["search_p"].shape[1] for _, t_ in distill_replay)
                dr_T_np["search_p"] = np.concatenate(
                    [np.pad(t_["search_p"], ((0, 0), (0, sp_w - t_["search_p"].shape[1])))
                     for _, t_ in distill_replay], axis=0)
                dr_T_np["replay_w"] = np.concatenate(
                    [np.full(p_.n, float(a.distill_replay_decay) ** (n_dr_its - 1 - idx_it), np.float32)
                     for idx_it, (p_, _) in enumerate(distill_replay)], axis=0)
                dr_T_dev = {k_: torch.as_tensor(v_).to(dev) for k_, v_ in dr_T_np.items()}
                dr_nt = _row_toks(dr_pk)
                dr_rl = dr_T_np["loop"]
                dr_rows = list(range(dr_pk.n))
                dr_cand_max = max(1, int(dr_T_np["search_p"].shape[1]))
                old_lp_dr = torch.zeros((dr_pk.n, dr_cand_max), dtype=torch.float32, device=dev)
                net.eval()
                net.skip_val_aux = True
                with torch.no_grad():
                    for _, idx_d, sl_d in iter_prefetched(
                            epoch_batches(dr_rows, row_loop_=dr_rl, n_tok_=dr_nt),
                            prefetch_ex, pk_=dr_pk, nt_=dr_nt):
                        inp_d, tgt_d = batch_inputs(idx_d, pre_slabs=sl_d, pk_=dr_pk, nt_=dr_nt, td_=dr_T_dev)
                        b_lp = fixed_loop if fixed_loop is not None else int(dr_rl[idx_d[0]])
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                            o_d = net(inp_d, loop=b_lp)
                            olg_eff, _ = P.apply_policy_temp(
                                o_d["logits"].float(), tgt_d["cand_mask"], tgt_d["kind"], tgt_d.get("act"),
                                iter_pt_c, iter_pt_r, logit_rms_scale=iter_rms_c, logit_rms_run_scale=iter_rms_r)
                            olp_d = F.log_softmax(olg_eff, -1)
                        loc_d = torch.as_tensor(np.asarray(idx_d, np.int64), device=dev)
                        w_c = min(dr_cand_max, olp_d.shape[1])
                        old_lp_dr[loc_d, :w_c] = olp_d[:, :w_c]
                net.train()
                dagg = collections.defaultdict(float)
                dnb = 0
                d_kl_last = 0.0
                d_mb = a.distill_minibatch if a.distill_minibatch > 0 else a.minibatch
                stop_dr = False
                for _ in range(max(1, a.distill_replay_epochs)):
                    d_by_lp = collections.defaultdict(list)
                    for j_ in dr_rows:
                        d_by_lp[fixed_loop if fixed_loop is not None else int(dr_rl[j_])].append(j_)
                    d_batches = []
                    for grp_ in d_by_lp.values():
                        rng.shuffle(grp_)
                        for k_ in range(0, len(grp_), d_mb):
                            chunk_ = grp_[k_:k_ + d_mb]
                            if (d_batches and len(chunk_) < max(8, d_mb // 4)
                                    and len(d_batches[-1]) + len(chunk_) <= d_mb + max(8, d_mb // 4)):
                                d_batches[-1].extend(chunk_)
                            else:
                                d_batches.append(chunk_)
                    rng.shuffle(d_batches)
                    d_kl_ep = 0.0
                    d_kl_n = 0
                    for _, idx_d, sl_d in iter_prefetched(d_batches, prefetch_ex, pk_=dr_pk, nt_=dr_nt):
                        opt_distill.zero_grad(set_to_none=True)
                        pieces_d, dres = [(list(idx_d), 1.0, sl_d)], []
                        cur_kl = 0.0
                        while pieces_d:
                            ix_, w_, s_ = pieces_d.pop()
                            try:
                                inp_d, tgt_d = batch_inputs(ix_, pre_slabs=s_, pk_=dr_pk, nt_=dr_nt, td_=dr_T_dev)
                                b_lp = fixed_loop if fixed_loop is not None else int(dr_rl[ix_[0]])
                                loc_d = torch.as_tensor(np.asarray(ix_, np.int64), device=dev)
                                w_c = tgt_d["cand_mask"].shape[1]
                                olp_b = old_lp_dr[loc_d, :w_c]
                                if olp_b.shape[1] < w_c:
                                    olp_b = F.pad(olp_b, (0, w_c - olp_b.shape[1]))
                                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                                    o_d = net(inp_d, loop=b_lp)
                                d_tot, d_parts = P.distill_phase_loss(
                                    o_d, tgt_d, olp_b, macro_w=a.distill_replay_macro_w,
                                    distill_act_weights=distill_act_weights,
                                    policy_temp=iter_pt_c, policy_run_temp=iter_pt_r,
                                    logit_rms_scale=iter_rms_c, logit_rms_run_scale=iter_rms_r)
                                (d_tot * w_).backward()
                                dres.append(({k_: float(v_.detach()) for k_, v_ in d_parts.items()}, w_))
                            except torch.OutOfMemoryError:
                                inp_d = tgt_d = o_d = olp_b = d_tot = d_parts = None
                                torch.cuda.empty_cache()
                                opt_distill.zero_grad(set_to_none=True)
                                dres.clear()
                                if len(ix_) <= 1:
                                    continue
                                h_ = len(ix_) // 2
                                pieces_d += [(ix_[:h_], w_ * h_ / len(ix_), None),
                                             (ix_[h_:], w_ * (len(ix_) - h_) / len(ix_), None)]
                        if not dres:
                            continue
                        w_sum_d = sum(w_ for _, w_ in dres)
                        cur_kl = sum(p_["distill_kl"] * w_ for p_, w_ in dres) / max(1e-9, w_sum_d)
                        if a.distill_replay_kl > 0 and dnb > 0 and cur_kl > a.distill_replay_kl:
                            opt_distill.zero_grad(set_to_none=True)
                            d_kl_last = cur_kl
                            stop_dr = True
                            break
                        d_gn = torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                        if torch.isfinite(d_gn):
                            opt_distill.step()
                        for p_, w_ in dres:
                            sc_ = w_ / max(1e-9, w_sum_d)
                            for k_, v_ in p_.items():
                                dagg[k_] += v_ * sc_
                        d_kl_ep += cur_kl
                        d_kl_n += 1
                        dnb += 1
                    if d_kl_n > 0:
                        d_kl_last = d_kl_ep / d_kl_n
                    if stop_dr or (a.distill_replay_kl > 0 and d_kl_n > 0 and d_kl_last > a.distill_replay_kl):
                        break
                del old_lp_dr, dr_pk, dr_T_np, dr_T_dev
                if dnb > 0:
                    dph_line = (f"drep({n_dr_its}it/{len(dr_rows)}r st={dnb} mac={dagg['distill_macro']/dnb:.3f} "
                                f"cmb={dagg['distill_combat']/dnb:.3f} kl={d_kl_last:.4f}) ")
            net.detach_heads = False
            net.skip_val_aux = False
            ppg_line = ""
            if a.ppg and (not bootstrap or it % a.ppg_every == 0):
                # PPG aux phase: cache old_lp ONCE with compiled net.eval() (avoids deepcopy + 75% of old_net forwards)
                use_ppg_rep = ppg_replay is not None and len(ppg_replay) > 0
                if use_ppg_rep:
                    ppg_pk = DS.concat_packed([p_ for p_, _ in ppg_replay])
                    ppg_T_np = {k: np.concatenate([t_[k] for _, t_ in ppg_replay], axis=0) for k in ppg_replay[0][1]}
                    ppg_T_dev = {k: torch.as_tensor(v).to(dev) for k, v in ppg_T_np.items()}
                    ppg_nt = _row_toks(ppg_pk)
                    ppg_rl = ppg_T_np["loop"]
                    ppg_rows = list(range(ppg_pk.n))
                    row_to_loc = np.arange(ppg_pk.n, dtype=np.int64)
                else:
                    ppg_pk, ppg_T_dev, ppg_nt, ppg_rl = packed_ppo, T_dev, n_tok, row_loop
                    ppg_rows = (list(val_idx) if val_idx is not None
                                else [i for i in range(n_rows) if i >= n_cur or not bad_rows[i]])
                    row_to_loc = np.full(n_rows, -1, np.int64)
                    if ppg_rows:
                        row_to_loc[np.asarray(ppg_rows, np.int64)] = np.arange(len(ppg_rows), dtype=np.int64)
                cand_lens = ppg_pk.a["off_cand"][1:] - ppg_pk.a["off_cand"][:-1]
                max_cand = max(1, int(cand_lens.max())) if len(cand_lens) else 1
                old_lp_cache = torch.zeros((len(ppg_rows), max_cand), dtype=torch.float32, device=dev)
                net.eval()
                with torch.no_grad():
                    for _, idx, pre_slabs in iter_prefetched(
                            epoch_batches(ppg_rows, row_loop_=ppg_rl, n_tok_=ppg_nt), prefetch_ex, pk_=ppg_pk, nt_=ppg_nt):
                        inp, tgt = batch_inputs(idx, pre_slabs=pre_slabs, pk_=ppg_pk, nt_=ppg_nt, td_=ppg_T_dev)
                        b_lp = fixed_loop if fixed_loop is not None else int(ppg_rl[idx[0]])
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                            oout = net(inp, loop=b_lp)
                            olg_eff, _ = P.apply_policy_temp(oout["logits"].float(), tgt["cand_mask"], tgt["kind"],
                                                             tgt.get("act"), iter_pt_c, iter_pt_r,
                                                             logit_rms_scale=iter_rms_c,
                                                             logit_rms_run_scale=iter_rms_r)
                            olp = F.log_softmax(olg_eff, -1)
                        loc_ix = torch.as_tensor(row_to_loc[np.asarray(idx, np.int64)], device=dev)
                        old_lp_cache[loc_ix, :olp.shape[1]] = olp
                net.train()
                pagg_t: dict[str, torch.Tensor] = {}
                pnb = p_opt = 0
                ppg_oom = 0
                for ep in range(a.ppg_epochs):
                    batches = epoch_batches(ppg_rows, row_loop_=ppg_rl, n_tok_=ppg_nt)
                    ppg_acc = 1 if (val_idx is not None and len(batches) < a.accum * 4) else a.accum
                    opt_aux.zero_grad(set_to_none=True)
                    for bi, idx, pre_slabs in iter_prefetched(batches, prefetch_ex, pk_=ppg_pk, nt_=ppg_nt):
                        pieces, pres = [(list(idx), 1.0, pre_slabs)], []
                        while pieces:
                            idx_, w_, sl_ = pieces.pop()
                            try:
                                inp, tgt = batch_inputs(idx_, pre_slabs=sl_, pk_=ppg_pk, nt_=ppg_nt, td_=ppg_T_dev)
                                b_lp = fixed_loop if fixed_loop is not None else int(ppg_rl[idx_[0]])
                                loc_ix = torch.as_tensor(row_to_loc[np.asarray(idx_, np.int64)], device=dev)
                                old_lp = old_lp_cache[loc_ix, :tgt["cand_mask"].shape[1]]
                                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                                    out = net(inp, loop=b_lp)
                                total, parts = P.aux_phase_loss(out, tgt, old_lp, vf_coef=a.vf_coef, aux_coef=a.aux_coef,
                                                                bc_coef=a.ppg_bc, run_weight=a.run_weight,
                                                                kind_weight=a.kind_weight,
                                                                policy_temp=iter_pt_c, policy_run_temp=iter_pt_r,
                                                                logit_rms_scale=iter_rms_c,
                                                                logit_rms_run_scale=iter_rms_r)
                                (total * (w_ / ppg_acc)).backward()
                                pres.append(({k: v.detach() for k, v in parts.items()}, w_))
                            except torch.OutOfMemoryError:
                                inp = tgt = out = old_lp = total = parts = None
                                torch.cuda.empty_cache()
                                ppg_oom += 1
                                if len(idx_) <= 1:
                                    continue
                                h = len(idx_) // 2
                                pieces += [(idx_[:h], w_ * h / len(idx_), None),
                                           (idx_[h:], w_ * (len(idx_) - h) / len(idx_), None)]
                        if not pres:
                            continue
                        w_sum = sum(w for _, w in pres)
                        for parts_, w_ in pres:
                            scale = w_ / w_sum
                            for k, v in parts_.items():
                                vf_ = v.float() * scale
                                pagg_t[k] = pagg_t[k] + vf_ if k in pagg_t else vf_
                        pnb += 1
                        if (bi + 1) % ppg_acc and bi + 1 < len(batches):
                            continue
                        p_gn = torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                        v_gn = torch.nn.utils.clip_grad_norm_(val_head_params, a.val_grad_clip)
                        a_gn = torch.nn.utils.clip_grad_norm_(aux_head_params, 1.0)
                        gn = p_gn + v_gn + a_gn
                        pagg_t["vc"] = pagg_t["vc"] + (v_gn > a.val_grad_clip).float() if "vc" in pagg_t else (v_gn > a.val_grad_clip).float()
                        if torch.isfinite(gn):
                            opt_aux.step()
                        opt_aux.zero_grad(set_to_none=True)
                        p_opt += 1
                if ppg_oom:
                    print(f"    ppg: GPU out of memory {ppg_oom}x; minibatches split cleanly (0 rows skipped)", flush=True)
                del old_lp_cache
                if use_ppg_rep:
                    del ppg_pk, ppg_T_np, ppg_T_dev
                pagg = {k: float(v) for k, v in pagg_t.items()}
                rep_tag = f"({len(ppg_replay)}it/{len(ppg_rows)}r) " if use_ppg_rep else ""
                ppg_line = (f"ppg{rep_tag}" + " ".join(f"{k}={pagg.get(k, 0.0) / max(1, pnb):.4f}"
                                                       for k in ("value", "fight_win", "fight_hp", "act_clear", "bc_kl"))
                            + f" pvc={pagg.get('vc', 0.0) / max(1, p_opt):.2f} ")
        finally:
            net.detach_heads = False
            net.skip_val_aux = False
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=True)
        with torch.no_grad():
            if a.anchor_ewma > 0 and anchor is not None:
                # moving anchor: an EWMA of the policy's weights (bf16 rounding is not an issue: fp32 params)
                for pa_, pn_ in zip(anchor.parameters(), net.parameters()):
                    pa_.mul_(a.anchor_ewma).add_(pn_.detach(), alpha=1 - a.anchor_ewma)
            if ema is not None:
                for k, v in net.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(a.ema_decay).add_(v.detach().float(), alpha=1 - a.ema_decay)
                    else:
                        ema[k].copy_(v)
        train_s = time.time() - t1

        # ---- report --------------------------------------------------------------------------
        n = len(results)
        won = sum(r.won for r in results)
        a1 = sum(1 for r in results if r.act >= 1 or r.won) / max(1, n)
        a2 = sum(1 for r in results if r.act >= 2 or r.won) / max(1, n)
        fw = sum(f.won for f in fights) / max(1, len(fights))
        # Only decisions whose run outcome is known (curriculum fights have none).
        brier, base, _ = P.value_skill(steps, target=val_tgt)
        # Delivery check for the shaping: every fight decision should carry P(win this fight),
        # and the potentials should be non-zero when their weights are.
        cs = [s for s in steps if s.kind == "combat"]
        pf_cover = sum(1 for s in cs if s.p_fight is not None) / max(1, len(cs))
        phi_mean = float(np.nanmean([s.phi for s in steps])) if steps else 0.0
        kstat = collections.defaultdict(lambda: [0, collections.Counter()])
        for s in steps:
            if s.kind == "combat":
                continue
            ks = kstat[s.kind]
            ks[0] += 1
            lab = (s.legal[s.a].get("option") or s.legal[s.a].get("kind") or "opt") \
                if s.kind in ("rest", "potion_gate", "card_reward", "shop") else "a"
            ks[1][lab] += 1
        collapse = " ".join(
            f"{k}:{v[1].most_common(1)[0][0]}={100 * v[1].most_common(1)[0][1] / v[0]:.0f}%"
            for k, v in sorted(kstat.items()) if k in ("rest", "potion_gate", "card_reward", "shop"))
        loops = np.mean([s.loop for s in steps])
        ret_mean = float(np.mean([r["ret"] for r in buf.runs])) if buf.runs else 0.0
        bdmg_vals = [r["boss_dmg"] for r in buf.runs if r.get("boss_dmg", 0.0) > 0.0]
        bdmg_str = f" bdmg={np.mean(bdmg_vals):.2f}({len(bdmg_vals)})" if bdmg_vals else ""
        ukl_str = f" ukl={agg['uni_kl'] / nb:.4f}" if a.run_uni_kl > 0 else ""
        l2_str = f" zl2={agg['logit_l2'] / nb:.3f}" if a.run_logit_l2 > 0 else ""
        ep_str = f" ep={ep_done}/{a.epochs}" if a.target_kl > 0 else ""
        ent_detail = (f"({agg['c_ent'] / nb:.2f}/{agg['r_ent'] / nb:.2f})"
                      if "c_ent" in agg and "r_ent" in agg else "")
        pt_str = ""
        if iter_rms_c is not None or iter_rms_r is not None:
            hc_ma = agg.get("c_ent_ma", 0.0) / max(1, nb)
            hr_ma = agg.get("r_ent_ma", 0.0) / max(1, nb)
            zr_v = agg.get("zrms", 0.0) / max(1, nb)
            pt_str = (f" lrms=({(iter_rms_c[0] if iter_rms_c else 1.0):.2f}/{(iter_rms_r[0] if iter_rms_r else 1.0):.2f})"
                      f" zrms={zr_v:.2f} ema_h=({hc_ma:.2f}/{hr_ma:.2f})")
        elif iter_pt_c is not None or iter_pt_r is not None:
            hc_ma = agg.get("c_ent_ma", 0.0) / max(1, nb)
            hr_ma = agg.get("r_ent_ma", 0.0) / max(1, nb)
            pt_str = (f" pt=({(iter_pt_c[0] if iter_pt_c else 1.0):.2f}/{(iter_pt_r[0] if iter_pt_r else 1.0):.2f})"
                      f" ema_h=({hc_ma:.2f}/{hr_ma:.2f})")
            if pt_target_ent is not None and it >= a.policy_temp_start_iter:
                bc0 = policy_temp if policy_temp is not None else (1.0, 1.0, 1.0)
                br0 = policy_run_temp if policy_run_temp is not None else bc0
                if a.policy_temp_warmup_iters > 0:
                    w_f = min(1.0, max(0.0, (it - a.policy_temp_start_iter + 1) / float(a.policy_temp_warmup_iters)))
                    bc0 = tuple(1.0 + w_f * (x - 1.0) for x in bc0)
                    br0 = tuple(1.0 + w_f * (x - 1.0) for x in br0)
                lo, hi = float(a.policy_temp_min), float(a.policy_temp_max)
                sc_c = pt_scales[0] * math.exp(0.45 * (pt_target_ent[0] - hc_ma))
                sc_r = pt_scales[1] * math.exp(0.45 * (pt_target_ent[1] - hr_ma))
                pt_scales[0] = min(hi / max(1e-4, min(bc0)), max(lo / max(1e-4, max(bc0)), sc_c))
                pt_scales[1] = min(hi / max(1e-4, min(br0)), max(lo / max(1e-4, max(br0)), sc_r))
        gn_detail = (f"({agg['pol_gnorm'] / max(1, n_opt):.2f}+{agg['val_gnorm'] / max(1, n_opt):.2f}+{agg['aux_gnorm'] / max(1, n_opt):.2f} "
                     f"pc={agg['pol_clipped'] / max(1, n_opt):.2f}/vc={agg['val_clipped'] / max(1, n_opt):.2f}/ac={agg['aux_clipped'] / max(1, n_opt):.2f})"
                     if a.ppg and "pol_gnorm" in agg else "")
        print(f"iter {it:4d}/{a.iters} runs={n} win={won / max(1, n):.3f} a1={a1:.3f} a2={a2:.3f} "
              f"a2|a1={a2 / max(a1, 1e-9):.3f} floors={np.mean([r.floors for r in results]):.1f} "
              f"ret={ret_mean:.3f}{bdmg_str} "
              f"fight_win={fw:.3f} | pg={agg['pg'] / nb:+.4f} ent={agg['ent'] / nb:.3f}{ent_detail}{pt_str}{ukl_str}{l2_str} "
              f"vf={agg['value'] / nb:.4f} kl_anchor={agg['kl'] / nb:.4f}(x{kl_coef:.3f}) "
              f"clip={agg['clipfrac'] / nb:.3f} akl={agg['approx_kl'] / nb:+.4f}{ep_str} | "
              f"brier={brier:.4f}/base {base:.4f} skill={skill:+.3f} ema={skill_ema if skill_ema is not None else float('nan'):+.3f} "
              f"boot={'on' if bootstrap else 'off'} pf_cover={pf_cover:.2f} phi={phi_mean:.3f} "
              f"loops={loops:.2f} steps={len(steps)} opt_steps={n_opt} gnorm={agg['gnorm'] / max(1, n_opt):.2f}{gn_detail} "
              f"clipped={agg['clipped'] / max(1, n_opt):.2f} {dph_line}{ppg_line}{rc_line}{grp_line}{cloc_line}{isw_line}"
              f"crash/stall/relaunch={env_fail[0]}/{env_fail[1]}/{env_fail[2]} "
              f"collect {collect_s:.0f}s train {train_s:.0f}s(pack {pack_s:.0f}s) {pool_line}", flush=True)
        print(f"    adv by kind (raw/normalised mean) | {adv_line}{rep_line}", flush=True)
        if rsr is not None and a.run_verify:
            print(f"    run search verify {rsr.verified}" + (f" | mismatch runs {[(m_['run'], m_['kind'], m_['restart_room']) for m_ in rsr.mismatches]}"
                                                            if rsr.mismatches else ""), flush=True)
        if rsr is not None:
            n_r = [s_ for s_ in steps if s_.target is not None and s_.kind != "combat"]
            rs_ = pool.rs_stats
            print(f"    run search | searched {rs_['searched']} live decisions (skipped {rs_['skipped']}), "
                  f"targets {len(n_r)} ({dict(collections.Counter(s_.kind for s_ in n_r))}), "
                  f"changed {rsr.picks['changed']}/{rsr.picks['searched']} picks (no signal {rsr.picks.get('no_target', 0)}), rollouts {rs_['rollouts']} "
                  f"(failed {rs_['rollouts_failed']}), {rs_['search_s'] / max(1, rs_['searched']):.0f}s each, "
                  f"extra rounds {rs_['extra_rounds']}"
                  + (f", cands {dict(rsr.cand_stats)} (one option, not searched {rs_['one_cand']}), "
                     f"explore eps {rsr.eps():.3f} at win rate {rsr.win_rate:.3f}" if rsr.cand_stats else "")
                  + (f", value leaf mean {rsr.leaf_stats['v_sum'] / max(1, rsr.leaf_stats['valued']):.3f} "
                     f"({rsr.leaf_stats['valued']} won playouts)" if rsr.leaf_stats['valued'] else ""),
                  flush=True)
            rsr.leaf_stats.clear()
            rsr.cand_stats.clear()
            if fresh_wins[1]:
                rsr.win_rate = fresh_wins[0] / fresh_wins[1]     # sets the next iteration's explore eps
            rsr.picks = {"searched": 0, "changed": 0}
        if a.search_rooms:
            n_s = sum(1 for s_ in steps if s_.target is not None and s_.kind == "combat")
            # how far the search moves the policy: mean max pi' and how often pi' sampled a move
            # other than its own top choice
            if a.search_target != "legacy":
                print(f"    search target {a.search_target} | {s_target.stats}", flush=True)
                s_target.stats = dict.fromkeys(s_target.stats, 0)
            if room_targets:
                n_m = sum(1 for s_ in steps if s_.target is not None and s_.kind == "combat" and s_.room == "Monster")
                print(f"    monster target {a.monster_search_target} | {n_m} searched normal-room rows | "
                      f"{room_targets['Monster'].stats}", flush=True)
                for t_ in room_targets.values():
                    t_.stats = dict.fromkeys(t_.stats, 0)
            print(f"    search | searched {n_s} decisions ({n_s / max(1, len(steps)):.1%}), "
                  f"leaf evals {pool.leaf_evals}, search msgs {pool.search_msgs}, in restarts {pool.restart_searched}, distill CE "
                  f"{agg['distill'] / max(1, nb):.4f}, pi' max {np.mean([s_.target.max() for s_ in steps if s_.target is not None and s_.kind == "combat"] or [0]):.3f}, "
                  f"acted from pi' {int(ptime['fs_search_acts'])} / from pi {int(ptime['fs_raw_acts'])}",
                  flush=True)
        if worker_rep_meta.get("rs_stats"):
            wrs = worker_rep_meta["rs_stats"]
            wpk = worker_rep_meta.get("rs_picks") or {}
            n_r = [s_ for s_ in steps if s_.target is not None and s_.kind != "combat"]
            print(f"    worker vine/run-search | searched {wrs.get('searched', 0)} (skipped {wrs.get('skipped', 0)}), "
                  f"targets {len(n_r)} ({dict(collections.Counter(s_.kind for s_ in n_r))}), "
                  f"rollouts {wrs.get('rollouts', 0)} (failed {wrs.get('rollouts_failed', 0)}), "
                  f"changed {wpk.get('changed', 0)}/{wpk.get('searched', 0)}, distill CE {agg['distill'] / max(1, nb):.4f}",
                  flush=True)
        if worker_rep_meta.get("fs_stats"):
            n_s = sum(1 for s_ in steps if s_.target is not None and s_.kind == "combat")
            print(f"    worker fight-search | targets {n_s}, leaf evals {worker_rep_meta.get('leaf_evals', 0)}, "
                  f"stats {worker_rep_meta['fs_stats']}, distill CE {agg['distill'] / max(1, nb):.4f}", flush=True)
        if cur_line:
            print(cur_line, flush=True)
        print(f"    top actions | {collapse} | deaths {dict(deaths.most_common(4))} | bosses "
              + " ".join(f"{e.split('_BOSS')[0]}={w}/{t}" for e, (w, t) in sorted(boss.items())),
              flush=True)
        by_ch = collections.defaultdict(list)
        for r_ in buf.runs:
            if r_.get("char"):
                by_ch[r_["char"]].append(r_)
        if by_ch:
            ema_a = float(a.char_ema_alpha)
            for ch, xs in by_ch.items():
                w_c = sum(r["won"] for r in xs) / len(xs)
                a1_c = sum(r["act"] >= 1 or r["won"] for r in xs) / len(xs)
                a2_c = sum(r["act"] >= 2 or r["won"] for r in xs) / len(xs)
                fl_c = float(np.mean([r["floors"] for r in xs]))
                sc_c = P.char_progress_score(w_c, a1_c, a2_c, fl_c)
                cur_s = {"win": float(w_c), "a1": float(a1_c), "a2": float(a2_c), "floors": fl_c, "score": sc_c}
                prev_s = live_char_ema.get(ch)
                if prev_s is None:
                    live_char_ema[ch] = cur_s
                else:
                    live_char_ema[ch] = {k_: ema_a * cur_s[k_] + (1.0 - ema_a) * prev_s[k_] for k_ in cur_s}
            ch_line = " ".join(
                f"{ch[:4]}:w={sum(r['won'] for r in xs)/len(xs):.2f}/a1={sum(r['act']>=1 or r['won'] for r in xs)/len(xs):.2f}"
                f"/a2={sum(r['act']>=2 or r['won'] for r in xs)/len(xs):.2f}/f={np.mean([r['floors'] for r in xs]):.1f}"
                for ch, xs in sorted(by_ch.items()))
            worst_str = ""
            if live_char_ema:
                w_ch = min(live_char_ema, key=lambda c: live_char_ema[c]["score"])
                ws = live_char_ema[w_ch]
                worst_str = f" | worst={w_ch[:4]}(ema w={ws['win']:.2f}/a1={ws['a1']:.2f}/a2={ws['a2']:.2f}/f={ws['floors']:.1f})"
            alloc_str = f" | alloc {focus_line}" if focus_line else ""
            print(f"    by char | {ch_line}{worst_str}{alloc_str}", flush=True)
        if rsr is not None and rsr.vfit is not None:
            torch.save(rsr.vfit.state(), vfit_path + ".tmp")
            os.replace(vfit_path + ".tmp", vfit_path)
        if critic is not None:
            torch.save(critic.__dict__, critic_path + ".tmp")
            os.replace(critic_path + ".tmp", critic_path)
        if fcrit is not None:
            torch.save(fcrit.__dict__, fcrit_path + ".tmp")
            os.replace(fcrit_path + ".tmp", fcrit_path)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "iter": it,
                    "opt_aux": opt_aux.state_dict() if opt_aux is not None else None,
                    "opt_distill": opt_distill.state_dict() if opt_distill is not None else None,
                    "anchor": anchor.state_dict() if (a.anchor_ewma > 0 and anchor is not None) else None,
                    "ema": ema, "skill_ema": skill_ema, "skill_n": skill_n,
                    "steps_per_run_ema": steps_per_run_ema[0],
                    "last_eval_a1": last_eval_stats[0], "last_eval_a2": last_eval_stats[1],
                    "last_eval_char_scores": dict(last_eval_char_scores),
                    "last_eval_char_a1": dict(last_eval_char_a1),
                    "live_char_ema": {k: dict(v) for k, v in live_char_ema.items()},
                    "pt_scales": list(pt_scales),
                    "cfg": net.cfg, "sizes": ck["sizes"], "args": vars(a)}, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        if a.eval_every and it % a.eval_every == 0:     # keep each evaluated policy (rollback)
            shutil.copyfile(a.out, a.out.replace(".pt", "") + f"_it{it}.pt")
        if a.snap_every and it % a.snap_every == 0:     # early policies for the CRN gate (crn_eval.py)
            torch.save({"model": net.state_dict(), "iter": it, "cfg": net.cfg, "sizes": ck["sizes"]},
                       a.out.replace(".pt", "") + f"_snap{it}.pt")
            if ema is not None:
                torch.save({"model": {k: v.to(net.state_dict()[k].dtype) for k, v in ema.items()}, "iter": it,
                            "cfg": net.cfg, "sizes": ck["sizes"], "ema_decay": a.ema_decay},
                           a.out.replace(".pt", "") + f"_ema{it}.pt")
        del buf, steps, packed, packed_ppo, T_, T_dev
        gc.collect()


if __name__ == "__main__":
    main()
