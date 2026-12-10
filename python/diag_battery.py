"""Offline diagnostics for the stall (D0-D2, D4, D6, D7 of the 2026-10-26 synthesis), on it0-collected dumps.

  heldout  score updated checkpoints (offline_update.py variants) on a HELD-OUT dump, vs the init:
           PG surrogate sum(adv * dlogp) / n per group (hallway fights, boss fights, run decisions),
           dlogp of high- minus low-advantage actions, held-out distillation CE change on searched rows,
           and (--plant KIND:CTYPE) the mean log P(planted candidate type) on that kind's rows.  D0, D1, D4.
  precond  per loss component, the AdamW-preconditioned step  c * g_k / (sqrt(v_hat) + eps)  (c = the
           global-clip scale of the config's total gradient) under optimizer states from warm-up updates
           with different loss sets: does fight PG's step shrink when distillation and value/aux are in?  D2, D7.
  noise    policy-gradient signal per decision group at the init: split-half cosine (runs split by
           parity), cosine between two dumps, McCandlish B_noise in rows and runs; and the cross-dump
           cosine of the combined PG gradient under each advantage scale (half / pooled / damped).  D2, D6.

usage (python/):
  diag_battery.py heldout --dump D --init it0.pt [--plant potion_gate:14] ck.pt ...
  diag_battery.py precond --dump D --config full=m.pt:o.pt: --config pgonly=m.pt:o.pt:distill,value_aux
  diag_battery.py noise --dumps D1 D2 --init it0.pt
"""
from __future__ import annotations

import argparse
import types

import numpy as np
import torch
import torch.nn.functional as F

import offline_update as OU
from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.unified import dataset as DS, features as FT, ppo as P
from alphaslayer.unified.net import to_torch

COMBAT = FT.DKINDS.index("combat")


def trainer_args(path):
    tr = torch.load(path, map_location="cpu", weights_only=False)["args"]
    a = types.SimpleNamespace(**{k: tr[k] for k in (
        "lr", "epochs", "kl_coef", "distill_coef", "minibatch", "accum", "clip", "ent_coef", "vf_coef", "aux_coef",
        "run_weight", "kind_weight", "kl_run_mult", "adv_center", "bf16")})
    a.adv_norm, a.permute_adv, a.plant = "half", None, None
    return a


def load(dump):
    z = np.load(dump)
    packed = DS.Packed({k[2:]: z[k] for k in z.files if k.startswith("x_")})
    return z, packed


def norm_adv(z, center):
    """The trainer's normalised advantages (per-kind centring, per-half scale) and the per-half raw std."""
    steps = [types.SimpleNamespace(adv=float(x), kind=FT.DKINDS[k]) for x, k in zip(z["adv"], z["kind"])]
    adv = P.normalise_advantages(steps, center=center).astype(np.float64)
    raw = z["adv"].astype(np.float64)
    cmb = z["kind"] == COMBAT
    std = {"combat": raw[cmb].std(), "run": raw[~cmb].std(), "all": raw.std(),
           "smin": float(np.median(np.abs(raw[cmb])))}
    return adv, std


def batches(rows, ntok, bs, rng, sort=True):
    rows = np.array(rows)
    rng.shuffle(rows)
    out = []
    for s0 in range(0, len(rows), bs * 16):
        part = rows[s0:s0 + bs * 16]
        if sort:
            part = part[np.argsort(ntok[part], kind="stable")]
        out += [part[j:j + bs] for j in range(0, len(part), bs)]
    rng.shuffle(out)
    return out


def logp_rows(net, packed, z, rows, dev, bs=512, keep_full=None):
    """log pi(a) of the dumped action for rows; full log-softmax (cpu, legal only) for rows in keep_full."""
    out = np.zeros(len(z["kind"]), np.float64)
    full = {}
    order = np.array(rows)[np.argsort(packed.a["n_tokens"][rows], kind="stable")]
    loop = torch.as_tensor(z["loop"])
    with torch.no_grad():
        for s in range(0, len(order), bs):
            ix = order[s:s + bs]
            inp, _ = DS.make_batch([(packed, int(i)) for i in ix])
            inp = to_torch(inp, dev)
            mask = inp["cand_mask"]
            lp = F.log_softmax(net(inp, loop_rows=loop[ix].to(dev))["logits"].float()
                               .masked_fill(~mask, float("-inf")), -1)
            a_ = torch.as_tensor(z["a"][ix], device=dev)
            out[ix] = lp.gather(1, a_.unsqueeze(1)).squeeze(1).double().cpu().numpy()
            if keep_full is not None:
                lpc, mc = lp.cpu(), mask.cpu()
                for j, i in enumerate(ix):
                    if keep_full[i]:
                        full[int(i)] = lpc[j][mc[j]].clone()
    return out, full


def boot_ratio(num, den, run, rng, reps=300):
    """sum(num)/sum(den) with a bootstrap SE over runs."""
    ur, inv = np.unique(run, return_inverse=True)
    sn = np.bincount(inv, num, len(ur))
    sd = np.bincount(inv, den, len(ur))
    est = sn.sum() / max(sd.sum(), 1e-12)
    bs = []
    for _ in range(reps):
        k = rng.integers(0, len(ur), len(ur))
        bs.append(sn[k].sum() / max(sd[k].sum(), 1e-12))
    return est, float(np.std(bs))


def cmd_heldout(a):
    dev = torch.device("cuda")
    z, packed = load(a.dump)
    tr = trainer_args(a.args_from)
    adv, _ = norm_adv(z, tr.adv_center)
    n = len(z["kind"])
    cmb = z["kind"] == COMBAT
    boss = z["boss_fight"].astype(bool)
    srch = z["searched"].astype(bool)
    run = np.where(z["run"] >= 0, z["run"], -1)
    pg = ~srch
    groups = {"hall fights": cmb & ~boss, "boss fights": cmb & boss, "run decisions": ~cmb}
    plant = None
    if a.plant:
        pk, pt = a.plant.split(":")
        off, cid = z["x_off_cand"], z["x_cand_ids"]
        prow = z["kind"] == FT.DKINDS.index(pk)
        ptype = {int(r): (cid[off[r]:off[r + 1], 0] == int(pt)) for r in np.flatnonzero(prow)}
        prow &= np.array([ptype.get(r, np.zeros(1, bool)).any() for r in range(n)])
        plant = (prow, ptype)
    keep_full = srch.copy()
    if plant is not None:
        keep_full |= plant[0]
    rows = np.arange(n)
    rng = np.random.default_rng(0)
    print(f"{a.dump.split('/')[-1]}: rows {n}, PG rows " + ", ".join(
        f"{g} {int((m & pg).sum())}" for g, m in groups.items()) + f"; searched {int(srch.sum())}", flush=True)

    def score(ck):
        net, _ = OU.load_net(ck, dev)
        net.eval()
        r = logp_rows(net, packed, z, rows, dev, keep_full=keep_full)
        del net
        return r

    lp0, full0 = score(a.init)
    tgt = z["target"]
    for ck in a.ckpts:
        lp, full = score(ck)
        d = lp - lp0
        line = [ck.split("/")[-1]]
        for g, m in groups.items():
            mm = m & pg & (run >= 0)
            s, se = boot_ratio((adv * d)[mm], np.ones(mm.sum()), run[mm], rng)
            hi, lo = mm & (adv > 1.0), mm & (adv < -1.0)
            gap = d[hi].mean() - d[lo].mean() if hi.any() and lo.any() else float("nan")
            # held-out distillation: CE(pi', pi_ck) - CE(pi', pi_init) on searched rows of this group
            sr = np.flatnonzero(m & srch)
            dce = np.array([-(torch.as_tensor(tgt[i][:len(full[i])], dtype=torch.float32)
                              * (full[i] - full0[i])).sum().item() for i in sr]) if len(sr) else np.zeros(0)
            line.append(f"{g}: surr {s * 1e3:+.3f}±{se * 1e3:.3f}e-3 dlogp hi-lo {gap * 1e3:+.2f}e-3 "
                        f"dCE {dce.mean() * 1e3 if len(dce) else float('nan'):+.2f}e-3")
        if plant is not None:
            prow, ptype = plant
            ix = np.flatnonzero(prow)
            lpp = lambda f_, i: float(torch.logsumexp(f_[i][torch.as_tensor(ptype[i][:len(f_[i])])], 0))
            dpl = np.array([lpp(full, i) - lpp(full0, i) for i in ix])
            p0 = np.array([np.exp(lpp(full0, i)) for i in ix])
            line.append(f"plant {a.plant}: n {len(ix)} dlogP {dpl.mean() * 1e3:+.2f}±{dpl.std() / np.sqrt(len(ix)) * 1e3:.2f}e-3 "
                        f"(P0 {p0.mean():.3f})")
        print(" | ".join(line), flush=True)


def build_tgt(T_dev, ix, inp):
    tgt = {k: v[ix] for k, v in T_dev.items()}
    tgt["cand_mask"] = inp["cand_mask"]
    w_ = inp["cand_mask"].shape[1]
    sp_ = tgt["search_p"][:, :w_]
    if sp_.shape[1] < w_:
        sp_ = F.pad(sp_, (0, w_ - sp_.shape[1]))
    tgt["search_p"] = sp_
    return tgt


def cmd_precond(a):
    dev = torch.device("cuda")
    tr = trainer_args(a.args_from)
    OU.ARGS = tr
    packed, keep, T, _ = OU.load_dump(a.dump, set())
    T_dev = {k: torch.as_tensor(v).to(dev) for k, v in T.items()}
    rng = np.random.default_rng(a.seed)
    bl = batches(keep, packed.a["n_tokens"], tr.minibatch, rng)[:a.nb]
    anchor, _ = OU.load_net(a.init, dev)
    anchor.eval()
    res = {}
    for spec in a.config:
        name, rest = spec.split("=", 1)
        mpath, opath, dropped = rest.split(":")
        dropped = set(x for x in dropped.split(",") if x)
        net, _ = OU.load_net(mpath, dev)
        net.train()
        params = list(net.parameters())
        st = torch.load(opath, map_location="cpu", weights_only=False)
        b1, b2 = st["param_groups"][0]["betas"]
        eps = st["param_groups"][0]["eps"]
        pre = []
        for i, p_ in enumerate(params):
            s_ = st["state"][i]
            t = float(s_["step"])
            vh = s_["exp_avg_sq"].float().flatten() / (1 - b2 ** t)
            pre.append(1.0 / (vh.sqrt() + eps))
        pre = torch.cat(pre)
        rec = {}
        for idx in bl:
            inp, _ = DS.make_batch([(packed, int(i)) for i in idx])
            inp = to_torch(inp, dev)
            ix = torch.as_tensor(idx, device=dev)
            tgt = build_tgt(T_dev, ix, inp)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr.bf16):
                out = net(inp, loop_rows=tgt["loop"])
                with torch.no_grad():
                    alp = F.log_softmax(anchor(inp, loop_rows=tgt["loop"])["logits"].float(), -1)
            comp = OU.components(out, tgt, tr, alp)
            if "distill" in dropped:
                comp.pop("distill_fight"); comp.pop("distill_run")
            if "value_aux" in dropped:
                comp.pop("value_aux")
            gs = {}
            for k, v in comp.items():
                g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
                gs[k] = torch.cat([(x if x is not None else torch.zeros_like(p_)).float().flatten()
                                   for x, p_ in zip(g, params)]).cpu()
            del out, comp
            gt = sum(gs.values())
            c = min(1.0, 1.0 / max(float(gt.norm()), 1e-12))
            ut = c * gt * pre
            n2 = float(ut @ ut)
            for k, g in gs.items():
                u = c * g * pre
                rec.setdefault("u_" + k, []).append(float(u.norm()))
                rec.setdefault("share_" + k, []).append(float(u @ ut) / max(n2, 1e-30))
                rec.setdefault("raw_" + k, []).append(float(g.norm()))
            rec.setdefault("clip_scale", []).append(c)
            rec.setdefault("u_total", []).append(n2 ** 0.5)
        res[name] = {k: np.array(v) for k, v in rec.items()}
        r = res[name]
        print(f"[{name}] batches {len(bl)} clip scale median {np.median(r['clip_scale']):.3f} "
              f"|step| median {np.median(r['u_total']):.1f}", flush=True)
        for k in sorted(x[2:] for x in r if x.startswith("u_") and x != "u_total"):
            print(f"    {k:14s} raw |g| {np.median(r['raw_' + k]):.4f}  precond |step| {np.median(r['u_' + k]):9.2f}  "
                  f"share of step {r['share_' + k].mean():+.3f}", flush=True)
        del net
    names = list(res)
    if len(names) >= 2:
        for k in ("pg_combat", "pg_run"):
            if all("u_" + k in res[n_] for n_ in names):
                base = res[names[-1]]["u_" + k]
                for n_ in names[:-1]:
                    ok = base > 0                       # batches without that group give 0/0
                    r_ = res[n_]["u_" + k][ok] / base[ok]
                    print(f"  {k} step {n_}/{names[-1]}: median ratio {np.median(r_):.3f} "
                          f"(IQR {np.quantile(r_, .25):.3f}-{np.quantile(r_, .75):.3f})", flush=True)


def cmd_noise(a):
    dev = torch.device("cuda")
    tr = trainer_args(a.args_from)
    net, _ = OU.load_net(a.init, dev)
    net.train()
    params = list(net.parameters())
    grp_names = ["hall fights", "boss fights"] + [k for k in FT.DKINDS if k != "combat"]
    per = {}
    for di, dump in enumerate(a.dumps):
        z, packed = load(dump)
        adv, std = norm_adv(z, tr.adv_center)
        cmb = z["kind"] == COMBAT
        # centred raw advantages: undo the per-half scale (modes re-weight halves analytically below)
        cen = np.where(cmb, adv * (std["combat"] + 1e-8), adv * (std["run"] + 1e-8))
        pgm = ~z["searched"].astype(bool) & (z["run"] >= 0)
        cen = np.where(pgm, cen, 0.0)
        boss = z["boss_fight"].astype(bool)
        gid = np.where(cmb, np.where(boss, 1, 0), 0)
        for k in FT.DKINDS:
            if k != "combat":
                gid = np.where(z["kind"] == FT.DKINDS.index(k), grp_names.index(k), gid)
        run_id = z["run_id"][np.maximum(z["run"], 0)]
        n_runs = len(np.unique(z["run"][z["run"] >= 0]))
        rows = np.flatnonzero(z["run"] >= 0)
        loop = torch.as_tensor(z["loop"])
        acc = {g: {"G": [None, None], "sq": 0.0, "nb": 0, "rows_b": 0.0, "rows": int(((gid == gi) & pgm).sum())}
               for gi, g in enumerate(grp_names)}
        rng = np.random.default_rng(a.seed + di)
        for half in (0, 1):
            hr = rows[(run_id[rows] % 2) == half]          # run_id is per row
            for idx in batches(hr, packed.a["n_tokens"], tr.minibatch, rng, sort=False)[:a.nb_half]:
                inp, _ = DS.make_batch([(packed, int(i)) for i in idx])
                inp = to_torch(inp, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr.bf16):
                    out = net(inp, loop_rows=loop[idx].to(dev))
                lp = F.log_softmax(P._hi(out["logits"]), -1)
                a_ = torch.as_tensor(z["a"][idx], device=dev)
                logp = lp.gather(1, a_.unsqueeze(1)).squeeze(1)
                kind = torch.as_tensor(z["kind"][idx], device=dev)
                A = torch.as_tensor(cen[idx], device=dev, dtype=torch.float32)
                g_b = torch.as_tensor(gid[idx], device=dev)
                present = [gi for gi in range(len(grp_names)) if bool(((g_b == gi) & (A != 0)).any())]
                for gi in present:
                    m = (g_b == gi).float()
                    loss = P.group_mean(-A * logp * m, kind, tr.run_weight, tr.kind_weight)
                    g = torch.autograd.grad(loss, params, retain_graph=gi != present[-1], allow_unused=True)
                    v = torch.cat([(x if x is not None else torch.zeros_like(p_)).float().flatten()
                                   for x, p_ in zip(g, params)]).cpu()
                    ac = acc[grp_names[gi]]
                    ac["G"][half] = v if ac["G"][half] is None else ac["G"][half] + v
                    ac["sq"] += float(v @ v)
                    ac["nb"] += 1
                    ac["rows_b"] += float(((g_b == gi) & (A != 0)).sum())
                del out, lp
        per[dump] = (acc, std, n_runs)
        print(f"{dump.split('/')[-1]}: runs {n_runs}, raw adv std combat {std['combat']:.4f} run {std['run']:.4f} "
              f"all {std['all']:.4f}, median |combat| {std['smin']:.4f}", flush=True)
        for g in grp_names:
            ac = acc[g]
            if ac["nb"] < 4 or ac["G"][0] is None or ac["G"][1] is None:
                continue
            GA, GB = ac["G"]
            cos = float(GA @ GB) / max(float(GA.norm() * GB.norm()), 1e-30)
            Gm = (GA + GB) / ac["nb"]               # mean per-batch gradient
            b = ac["rows_b"] / ac["nb"]
            Bn = ac["rows"]
            e_sq = ac["sq"] / ac["nb"]
            gB2 = float(Gm @ Gm)
            g2 = (Bn * gB2 - b * e_sq) / max(Bn - b, 1e-9)
            S = (e_sq - gB2) / max(1 / b - 1 / Bn, 1e-12)
            bn = S / g2 if g2 > 0 else float("inf")
            rpr = Bn / max(n_runs, 1)
            print(f"    {g:14s} PG rows {Bn:6d} ({rpr:5.1f}/run) split-half cos {cos:+.3f}  B_noise "
                  f"{bn:9.0f} rows = {bn / max(rpr, 1e-9):8.0f} runs", flush=True)
    if len(a.dumps) == 2:
        (A1, s1, _), (A2, s2, _) = per[a.dumps[0]], per[a.dumps[1]]
        print("cross-dump cosine per group: " + ", ".join(
            f"{g} {float(c1 @ c2) / max(float(c1.norm() * c2.norm()), 1e-30):+.3f}"
            for g in grp_names
            for c1, c2 in [(_sum(A1[g]["G"]), _sum(A2[g]["G"]))] if c1 is not None and c2 is not None), flush=True)
        for mode in ("half", "pooled", "damped"):
            tot = []
            for acc, std, _ in (per[a.dumps[0]], per[a.dumps[1]]):
                sc = {"half": (std["combat"], std["run"]), "pooled": (std["all"], std["all"]),
                      "damped": (max(std["combat"], std["smin"]), max(std["run"], std["smin"]))}[mode]
                G = None
                for g in grp_names:
                    v = _sum(acc[g]["G"])
                    if v is None or g == "boss fights":       # boss rows take no PG step (--no-boss-pg)
                        continue
                    v = v / (sc[0] if g == "hall fights" else sc[1])
                    G = v if G is None else G + v
                tot.append(G)
            print(f"  combined PG gradient, {mode:6s} scale: cross-dump cos "
                  f"{float(tot[0] @ tot[1]) / max(float(tot[0].norm() * tot[1].norm()), 1e-30):+.3f}", flush=True)


def _sum(pair):
    if pair[0] is None or pair[1] is None:
        return None
    return pair[0] + pair[1]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("heldout")
    h.add_argument("--dump", required=True)
    h.add_argument("--init", required=True)
    h.add_argument("--plant", default=None)
    h.add_argument("ckpts", nargs="+")
    p = sub.add_parser("precond")
    p.add_argument("--dump", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--config", action="append", required=True, help="name=model.pt:opt.pt:dropped (last = reference)")
    p.add_argument("--nb", type=int, default=40)
    nz = sub.add_parser("noise")
    nz.add_argument("--dumps", nargs="+", required=True)
    nz.add_argument("--init", required=True)
    nz.add_argument("--nb-half", type=int, default=1000)
    for s in (h, p, nz):
        s.add_argument("--args-from", default="../logs/crn/v7.pt")
        s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    use_stable_attention()
    refuse_display_gpu(torch.device("cuda"))
    {"heldout": cmd_heldout, "precond": cmd_precond, "noise": cmd_noise}[a.cmd](a)


if __name__ == "__main__":
    main()
