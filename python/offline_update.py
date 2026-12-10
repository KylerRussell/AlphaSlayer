"""Replays train_unified's update on dumped iterations (train_unified --collect-only --dump-steps),
with parts of it switched off, so the parts can be scored one by one (crn_eval.py vs the init)
without a training run per variant. All data was collected by --init, so every variant is the
first update from the same policy on the same runs: differences between variants are the update.

Mirrors train_unified's PPO block (per-dump advantage normalisation, searched rows -> adv 0 +
distillation, --no-boss-pg, sorted minibatches, AdamW lr / wd 0.01, clip 1.0, KL to the init);
hyperparameters default to the ones stored in --args-from (a train_unified checkpoint).

usage (python/):
  offline_update.py --init unified_m4_m12_it20.pt --dumps ../logs/upd/d/it0001.npz ... --out x.pt
      [--drop restart,distill_fight,distill_run,pg_combat,pg_run,value_aux] [--lr 1.5e-5] [--epochs 2]
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import types

import numpy as np
import torch
import torch.nn.functional as F

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.unified import dataset as DS, features as FT, ppo as P
from alphaslayer.unified.net import UnifiedNet, to_torch

PARTS = ("restart", "distill_fight", "distill_run", "pg_combat", "pg_run", "value_aux", "boss_pg_on")


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = UnifiedNet(ck["sizes"], **ck["cfg"]).to(dev)
    net.load_state_dict(ck["model"])
    return net, ck


def load_dump(f, drop, replay=False):
    """One dumped iteration -> (Packed, row index, per-row targets) with the dropped parts removed."""
    z = np.load(f)
    packed = DS.Packed({k[2:]: z[k] for k in z.files if k.startswith("x_")})
    if "target" not in z.files:
        raise SystemExit(f"{f}: no search targets (dumped before 2026-10-22's dump_steps change)")
    n = len(z["kind"])
    run = z["run"]
    run_id = z["run_id"][np.maximum(run, 0)]
    restart = (run >= 0) & (run_id % 1000 >= 500)
    keep = np.ones(n, bool)
    if "restart" in drop:
        keep &= ~restart
    adv_in = z["adv"]
    if ARGS.adv_dir:
        # another credit estimator's raw advantages for this dump (grad_snr.py --save-adv), before the group
        # baseline and normalisation, which follow as in the trainer
        adv_in = np.load(os.path.join(ARGS.adv_dir, os.path.basename(os.path.dirname(f)) + "_"
                                      + os.path.basename(f).replace(".npz", ".npy")))
        assert len(adv_in) == n, (f, len(adv_in), n)
    # the trainer's NaN guard (2026-10-31): rows with a non-finite advantage, log-prob or search target leave the update
    fin = np.isfinite(adv_in) & np.isfinite(z["logp"]) & np.isfinite(z["target"]).all(1)
    keep &= fin
    adv_raw = np.where(fin, adv_in, 0.0).astype(np.float64)
    if TR.get("group_baseline") or TR.get("boss_restarts"):
        # the trainer's seed_group_baseline runs AFTER the dump: apply it here (same steps, same runs, same order)
        st = [types.SimpleNamespace(adv=float(x), floor=int(f_), kind=FT.DKINDS[k])
              for x, f_, k in zip(adv_raw, z["floor"], z["kind"])]
        runs = [{"n": int(c), "group": int(g)} for c, g in zip(np.bincount(run[run >= 0], minlength=len(z["run_group"])),
                                                               z["run_group"])]
        assert (run[:sum(r["n"] for r in runs)] >= 0).all() and (np.diff(run[run >= 0]) >= 0).all()
        P.seed_group_baseline(st, runs)
        adv_raw = np.array([s.adv for s in st])
    if replay:                     # an older iteration in a distillation replay: its searched rows only
        keep &= z["searched"]
    combat = z["kind"] == FT.DKINDS.index("combat")
    searched = z["searched"].copy()
    if "distill_fight" in drop:
        searched &= ~combat
    if "distill_run" in drop:
        searched &= combat
    # advantages normalised over this iteration's kept rows, as the trainer does per iteration
    steps = [types.SimpleNamespace(adv=float(x), kind=FT.DKINDS[k]) for x, k in zip(adv_raw[keep], z["kind"][keep])]
    adv = np.zeros(n, np.float32)
    adv[keep] = P.normalise_advantages(steps, center=ARGS.adv_center)
    if ARGS.adv_norm != "half":
        # same per-kind centring, different scale: undo the per-half std, apply one pooled std
        # ("pooled") or the per-half std floored at the median |raw combat advantage| ("damped")
        raw = adv_raw[keep]
        cmb_k = z["kind"][keep] == FT.DKINDS.index("combat")
        x = adv[keep].astype(np.float64)
        for m in (cmb_k, ~cmb_k):
            if m.sum() > 1:
                x[m] *= raw[m].std() + 1e-8
        if ARGS.adv_norm == "pooled":
            x /= raw.std() + 1e-8
        else:
            smin = float(np.median(np.abs(raw[cmb_k])))
            for m in (cmb_k, ~cmb_k):
                if m.sum() > 1:
                    x[m] /= max(raw[m].std(), smin)
        adv[keep] = x.astype(np.float32)
    adv = np.where(z["searched"], 0.0, adv)            # searched rows act from pi': no PPO ratio
    if "boss_pg_on" not in drop and TR.get("no_boss_pg", True):     # the trainer's --no-boss-pg (M14 run 5)
        boss_rows = combat & z["boss_fight"]
        if TR.get("boss_restarts") and TR.get("boss_restart_pg", True):
            # grouped boss-entry restarts keep their (sibling-baselined) boss PG, as in the trainer
            in_br = (run >= 0) & (run_id % 1000 >= 700) & (z["run_group"][np.maximum(run, 0)] >= 1_000_000)
            boss_rows &= ~in_br
        adv = np.where(boss_rows, 0.0, adv)
    if "pg_combat" in drop:
        adv = np.where(combat, 0.0, adv)
    if "pg_run" in drop:
        adv = np.where(~combat, 0.0, adv)
    if ARGS.permute_adv is not None:
        # D1 null control: shuffle the PG advantages within each kind (rows that take a PG step only)
        prng = np.random.default_rng(ARGS.permute_adv)
        for k in np.unique(z["kind"]):
            ix = np.flatnonzero((z["kind"] == k) & (adv != 0) & keep)
            adv[ix] = adv[prng.permutation(ix)]
    if ARGS.plant:
        # D0 planted advantage: +delta on rows of KIND that chose a candidate of type CTYPE (cand_ids[:, 0])
        pk, pt, pd = ARGS.plant.split(":")
        off, cid = z["x_off_cand"], z["x_cand_ids"]
        chose = np.array([int(cid[off[r] + z["a"][r], 0]) == int(pt) for r in range(n)])
        m = (z["kind"] == FT.DKINDS.index(pk)) & chose & ~z["searched"] & keep
        adv = np.where(m, adv + float(pd), adv)
        print(f"    plant: {int(m.sum())} {pk} rows choosing type {pt} get adv {float(pd):+g}", flush=True)
    lab = {k: z[k].copy() for k in ("ret", "act_clear", "reach_act3", "floors_left", "fight_won", "fight_hp")}
    if replay:                     # no PPO, value or aux terms from replayed rows (masked labels)
        adv[:] = 0.0
        for k in ("ret", "floors_left", "fight_hp"):
            lab[k][:] = np.nan
        for k in ("act_clear", "reach_act3", "fight_won"):
            lab[k][:] = -1.0
    loop = z["loop"] if ARGS.loop is None else np.full(n, ARGS.loop, np.int64)
    T = {"a": z["a"], "old_logp": z["logp"], "adv": adv.astype(np.float32), "kind": z["kind"], "loop": loop, **lab,
         "searched": searched, "search_p": np.where(searched[:, None], z["target"], 0.0).astype(np.float32)}
    info = {"rows": int(keep.sum()), "restart_rows": int((keep & restart).sum()),
            "searched_combat": int((searched & combat & keep).sum()),
            "searched_run": int((searched & ~combat & keep).sum()),
            "pg_rows": int(((adv != 0) & keep).sum())}
    return packed, np.flatnonzero(keep), T, info


def components(out, tgt, a, anchor_logp):
    """ppo_loss's total split into the parts whose gradients compete for the clip-1.0 budget
    (sum == total). Distillation keeps ppo_loss's one denominator over all searched rows."""
    logits = P._hi(out["logits"])
    mask = tgt["cand_mask"]
    logp_all = F.log_softmax(logits, -1)
    logp = logp_all.gather(1, tgt["a"].unsqueeze(1)).squeeze(1)
    ratio = (logp - tgt["old_logp"]).clamp(-20, 20).exp()
    pgrow = -torch.min(ratio * tgt["adv"], ratio.clamp(1 - a.clip, 1 + a.clip) * tgt["adv"])
    kind = tgt["kind"]
    cmb = kind == P.COMBAT
    gm = lambda x: P.group_mean(x, kind, a.run_weight, a.kind_weight)
    c = {"pg_combat": gm(pgrow * cmb), "pg_run": gm(pgrow * ~cmb)}
    w = tgt["searched"].float()
    ce = -(tgt["search_p"] * logp_all.masked_fill(~mask, 0.0)).sum(-1)
    den = w.sum().clamp(min=1.0)
    c["distill_fight"] = a.distill_coef * (ce * w * cmb).sum() / den
    c["distill_run"] = a.distill_coef * (ce * w * ~cmb).sum() / den
    pa = anchor_logp.exp()
    kl = (pa * (anchor_logp - logp_all)).masked_fill(~mask, 0.0).sum(-1)
    c["kl"] = a.kl_coef * gm(kl * torch.where(cmb, 1.0, a.kl_run_mult))
    p = logp_all.exp()
    c["ent"] = -a.ent_coef * gm(-(p * logp_all).masked_fill(~mask, 0.0).sum(-1))
    _, parts = P.ppo_loss(out, tgt, clip=a.clip, ent_coef=0.0, vf_coef=a.vf_coef, aux_coef=a.aux_coef,
                          run_weight=a.run_weight, kind_weight=a.kind_weight)
    c["value_aux"] = a.vf_coef * parts["value"] + a.aux_coef * sum(
        parts[k] for k in ("act_clear", "reach_act3", "floors_left", "fight_win", "fight_hp"))
    return c


def main():
    global ARGS, TR
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--args-from", default="../logs/crn/v5.pt", help="train_unified checkpoint whose args to copy")
    ap.add_argument("--drop", default="", help="comma list of " + ",".join(PARTS))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--kl-coef", type=float, default=None)
    ap.add_argument("--distill-coef", type=float, default=None)
    ap.add_argument("--tau-scale", type=float, default=1.0,
                    help="fight-search targets at tau x this: pi'_r ~ pi'^(1/r) pi^(1-1/r) on pi''s support "
                         "(pi' ~ pi exp(q/tau), pi = the init's policy = the collector's)")
    ap.add_argument("--replay-distill", action="store_true",
                    help="every dump but the last contributes only its searched rows' distillation (a replay "
                         "window of search targets); PPO/value/aux come from the last dump alone")
    ap.add_argument("--distill-min-kl", type=float, default=0.0,
                    help="fight rows distil only where KL(pi' || pi_collect) >= this: near-tie searches (pi' ~ pi "
                         "plus noise) drop out of the distillation (and its per-batch normalisation)")
    ap.add_argument("--seed", type=int, default=1)
    # any of the trainer's update hyperparameters (default: --args-from's)
    for k_, t_ in (("clip", float), ("ent-coef", float), ("accum", int), ("minibatch", int), ("run-weight", float),
                   ("kind-weight", str), ("adv-center", str), ("vf-coef", float), ("aux-coef", float),
                   ("kl-run-mult", float)):
        ap.add_argument("--" + k_, type=t_, default=None)
    ap.add_argument("--loop", type=int, default=None, help="core passes for every row (default: as collected)")
    ap.add_argument("--adv-dir", default=None, help="raw advantages per dump from grad_snr.py --save-adv DIR/<estimator>")
    ap.add_argument("--gnorm-diag", default=None,
                    help="write per-step gradient diagnostics (pre-clip norm, per-part norms and shares of "
                         "the step) to this .npz; gradients come from the parts, summed")
    ap.add_argument("--plant", default=None, help="D0: KIND:CANDTYPE:DELTA, e.g. potion_gate:14:1.0")
    ap.add_argument("--permute-adv", type=int, default=None, help="D1: shuffle PG advantages within kind (this seed)")
    ap.add_argument("--adv-norm", choices=("half", "pooled", "damped"), default="half",
                    help="advantage scale: per half as the trainer (default), one pooled std, or per half "
                         "floored at the median |raw combat advantage|")
    ap.add_argument("--detach-aux", action="store_true",
                    help="D4: value/aux losses update only their heads (trunk detached, as in PPG's policy phase)")
    ap.add_argument("--save-opt", default=None, help="save the AdamW state here at the end (D2)")
    ap.add_argument("--sequential", action="store_true",
                    help="one update per dump in turn (as successive iterations) instead of one on their union")
    a = ap.parse_args()
    drop = set(x for x in a.drop.split(",") if x)
    assert drop <= set(PARTS), drop - set(PARTS)
    tr = torch.load(a.args_from, map_location="cpu", weights_only=False)["args"]
    for k in ("lr", "epochs", "kl_coef", "distill_coef", "minibatch", "accum", "clip", "ent_coef", "vf_coef", "aux_coef",
              "run_weight", "kind_weight", "kl_run_mult", "adv_center"):
        if getattr(a, k) is None:
            setattr(a, k, tr[k])
    a.bf16 = tr["bf16"]
    TR = tr
    if "value_aux" in drop:
        a.vf_coef = a.aux_coef = 0.0
    ARGS = a
    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    net, ck = load_net(a.init, dev)
    anchor, _ = load_net(a.init, dev)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    data = [load_dump(f, drop, replay=a.replay_distill and j < len(a.dumps) - 1) for j, f in enumerate(a.dumps)]
    for f, (_, _, _, info) in zip(a.dumps, data):
        print(f"{f.split('/')[-1]}: {info}", flush=True)
    groups = [data] if not a.sequential else [[d] for d in data]
    rng = random.Random(a.seed)
    params = [p for p in net.parameters() if p.requires_grad]
    head_params = [p for n_, p in net.named_parameters() if n_.startswith(("value_head.", "aux."))]
    ep_clip = collections.defaultdict(float)
    ep_nb = collections.defaultdict(int)
    diag = collections.defaultdict(list)
    for gi, grp in enumerate(groups):
        # one row table over this update's dumps (search_p padded to the widest), items index it
        width = max(T["search_p"].shape[1] for _, _, T, _ in grp)
        cat = {}
        for k in grp[0][2]:
            vs = [T[k] for _, _, T, _ in grp]
            if k == "search_p":
                vs = [np.pad(v, ((0, 0), (0, width - v.shape[1]))) for v in vs]
            cat[k] = np.concatenate(vs)
        T_dev = {k: torch.as_tensor(v).to(dev) for k, v in cat.items()}
        off = np.cumsum([0] + [len(T["a"]) for _, _, T, _ in grp])
        items = [(di, int(i), int(off[di] + i)) for di, (_, keep, _, _) in enumerate(grp) for i in keep]
        ntok = lambda it_: grp[it_[0]][0].a["n_tokens"][it_[1]]
        net.train()
        agg = collections.defaultdict(float)
        nb = n_opt = 0

        def mb(idx, w):
            """Forward, loss and backward of rows idx (its loss weighted w / accum); returns the loss parts."""
            its = [items[j] for j in idx]
            inp, _ = DS.make_batch([(grp[di][0], i) for di, i, _ in its])
            inp = to_torch(inp, dev)
            ix = torch.as_tensor([g for _, _, g in its], device=dev)
            tgt = {k: v[ix] for k, v in T_dev.items()}
            tgt["cand_mask"] = inp["cand_mask"]
            w_ = tgt["cand_mask"].shape[1]
            sp_ = tgt["search_p"][:, :w_]
            if sp_.shape[1] < w_:
                sp_ = F.pad(sp_, (0, w_ - sp_.shape[1]))
            tgt["search_p"] = sp_
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                out = net(inp, loop_rows=tgt["loop"])
                with torch.no_grad():
                    anchor_logp = F.log_softmax(anchor(inp, loop_rows=tgt["loop"])["logits"].float(), -1)
            if a.tau_scale != 1.0:
                # pi' ~ pi exp(q/tau)  =>  log pi' - log pi = q/tau + c on the simulated choices
                c_ = (tgt["kind"] == FT.DKINDS.index("combat")) & tgt["searched"]
                sp = tgt["search_p"]
                sc = torch.where(sp > 0, sp.clamp(min=1e-30).log() / a.tau_scale
                                 + (1 - 1 / a.tau_scale) * anchor_logp, float("-inf"))
                soft = torch.softmax(sc, -1).nan_to_num(0.0)
                tgt["search_p"] = torch.where(c_[:, None], soft, sp)
            if a.distill_min_kl > 0:
                # anchor = the init = the collecting policy (dumps are it0's), so this is pi_collect
                c_ = tgt["kind"] == FT.DKINDS.index("combat")
                sp = tgt["search_p"]
                klt = (sp * (sp.clamp(min=1e-30).log() - anchor_logp.masked_fill(~tgt["cand_mask"], 0.0))
                       ).masked_fill(sp <= 0, 0.0).sum(-1)
                tgt["searched"] = tgt["searched"] & ~(c_ & (klt < a.distill_min_kl))
                agg["distill_rows"] += float(tgt["searched"].float().sum())
            total, parts = P.ppo_loss(out, tgt, clip=a.clip, ent_coef=a.ent_coef, vf_coef=a.vf_coef,
                                      aux_coef=a.aux_coef, run_weight=a.run_weight, anchor_logp=anchor_logp,
                                      kl_coef=a.kl_coef, kind_weight=a.kind_weight, kl_run_mult=a.kl_run_mult,
                                      distill_coef=a.distill_coef)
            if a.gnorm_diag:
                assert a.accum == 1 and w == 1.0
                comp = components(out, tgt, a, anchor_logp)
                assert abs(float(sum(comp.values()) - total)) < 1e-3 * max(1.0, abs(float(total))), \
                    (float(sum(comp.values())), float(total))
                gs = {}
                for k, v in comp.items():
                    g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
                    gs[k] = torch.cat([(x if x is not None else torch.zeros_like(p_)).float().flatten()
                                       for x, p_ in zip(g, params)]).cpu()   # VRAM: activations stay retained
                    del g
                parts = {k: v.detach() for k, v in parts.items()}
                del out, comp, total
                gt = sum(gs.values())
                n2 = float(gt @ gt)
                diag["gnorm"].append(n2 ** 0.5)
                for k, g in gs.items():
                    diag["norm_" + k].append(float(g.norm()))
                    diag["share_" + k].append(float(g @ gt) / max(n2, 1e-30))
                off_ = 0
                for p_ in params:
                    p_.grad = gt[off_:off_ + p_.numel()].view_as(p_).to(dev, p_.dtype)
                    off_ += p_.numel()
                del gs, gt
            elif a.detach_aux:
                va = a.vf_coef * parts["value"] + a.aux_coef * sum(
                    parts[k] for k in ("act_clear", "reach_act3", "floors_left", "fight_win", "fight_hp"))
                ((total - va) * (w / a.accum)).backward(retain_graph=True)
                (va * (w / a.accum)).backward(inputs=head_params)
            else:
                (total * (w / a.accum)).backward()
            return {k: float(v.detach()) for k, v in parts.items()}

        for ep in range(a.epochs):
            order = list(range(len(items)))
            rng.shuffle(order)
            batches = []
            for s0 in range(0, len(order), a.minibatch * 16):
                part = sorted(order[s0:s0 + a.minibatch * 16], key=lambda j: ntok(items[j]))
                batches += [part[j:j + a.minibatch] for j in range(0, len(part), a.minibatch)]
            rng.shuffle(batches)
            opt.zero_grad(set_to_none=True)
            for bi, idx in enumerate(batches):
                # a minibatch that does not fit on the GPU is split in halves until it does, as in the trainer
                pieces, res = [(list(idx), 1.0)], []
                while pieces:
                    idx_, w_ = pieces.pop()
                    try:
                        res.append((mb(idx_, w_), w_))
                        continue
                    except torch.OutOfMemoryError:
                        pass
                    torch.cuda.empty_cache()
                    agg["oom"] += 1
                    h = len(idx_) // 2
                    assert h > 0, "one row does not fit"
                    pieces += [(idx_[:h], w_ * h / len(idx_)), (idx_[h:], w_ * (len(idx_) - h) / len(idx_))]
                for parts, w_ in res:
                    for k, v in parts.items():
                        agg[k] += v * w_
                ep_clip[ep] += sum(p_["clipfrac"] * w_ for p_, w_ in res); ep_nb[ep] += 1
                nb += 1
                if (bi + 1) % a.accum and bi + 1 < len(batches):
                    continue
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if torch.isfinite(gnorm):
                    opt.step()
                opt.zero_grad(set_to_none=True)
                n_opt += 1
        print(f"update {gi + 1}/{len(groups)}: rows {len(items)} opt_steps {n_opt} | "
              + " ".join(f"{k}={v / max(1, nb):+.4f}" for k, v in agg.items()), flush=True)
        print("    PPO clip fraction by epoch: " + " ".join(f"{e + 1}:{ep_clip[e] / max(1, ep_nb[e]):.3f}"
                                                        for e in sorted(ep_nb)), flush=True)
        ep_clip.clear(); ep_nb.clear()
    if a.gnorm_diag:
        d = {k: np.array(v) for k, v in diag.items()}
        np.savez(a.gnorm_diag, **d)
        g = d["gnorm"]
        print(f"gnorm: steps {len(g)} median {np.median(g):.3f} p10 {np.quantile(g, .1):.3f} "
              f"p90 {np.quantile(g, .9):.3f} clipped {np.mean(g > 1.0):.2f}", flush=True)
        for k in sorted(x[5:] for x in d if x.startswith("norm_")):
            print(f"  {k:14s} norm median {np.median(d['norm_' + k]):.3f}  share of step mean "
                  f"{d['share_' + k].mean():+.3f}", flush=True)
    if a.save_opt:
        torch.save(opt.state_dict(), a.save_opt)
    torch.save({"model": net.state_dict(), "iter": 1, "cfg": net.cfg, "sizes": ck["sizes"],
                "offline": {"dumps": a.dumps, "drop": sorted(drop), "lr": a.lr, "epochs": a.epochs,
                            "kl_coef": a.kl_coef, "distill_coef": a.distill_coef,
                            "tau_scale": a.tau_scale, "distill_min_kl": a.distill_min_kl}}, a.out)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
