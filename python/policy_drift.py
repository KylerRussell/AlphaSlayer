"""How far has each checkpoint's policy moved from a reference (the collector of a dumped iteration)?
Mean KL(pi_ref || pi_ckpt) and top-1 change over ALL rows of the dump, per group (boss fight /
hallway fight / run decision). Tests whether one training arm moves its fight policy more than another.

usage (python/): policy_drift.py --dump ../logs/upd/d2/it0001.npz --ref unified_m4_m12_it20.pt ckpt.pt ...
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from alphaslayer.gpu_guard import refuse_display_gpu
from alphaslayer.model import use_stable_attention
from alphaslayer.unified import dataset as DS, features as FT
from alphaslayer.unified.net import to_torch
from offline_update import load_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    z = np.load(a.dump)
    packed = DS.Packed({k[2:]: z[k] for k in z.files if k.startswith("x_")})
    n = len(z["kind"])
    combat = z["kind"] == FT.DKINDS.index("combat")
    grp = np.where(~combat, 2, np.where(z["boss_fight"], 0, 1))
    names = ("boss fight", "hallway fight", "run decision")
    loop = torch.as_tensor(z["loop"])
    order = np.argsort(packed.a["n_tokens"], kind="stable")

    def policy(ck):
        net, _ = load_net(ck, dev)
        net.eval()
        out_ = [None] * n
        with torch.no_grad():
            for s in range(0, n, a.batch):
                ix = order[s:s + a.batch]
                inp, _ = DS.make_batch([(packed, int(i)) for i in ix])
                inp = to_torch(inp, dev)
                mask = inp["cand_mask"]
                lp = F.log_softmax(net(inp, loop_rows=loop[ix].to(dev))["logits"].float()
                                   .masked_fill(~mask, float("-inf")), -1).cpu()
                for j, i in enumerate(ix):
                    out_[i] = lp[j][mask[j].cpu()]
        del net
        return out_

    ref = policy(a.ref)
    print(f"{a.dump.split('/')[-1]}: rows " + ", ".join(f"{nm} {int((grp == g).sum())}" for g, nm in enumerate(names)))
    for ck in a.ckpts:
        lp = policy(ck)
        kl = np.array([float((r.exp() * (r - q)).sum()) for r, q in zip(ref, lp)])
        flip = np.array([int(r.argmax()) != int(q.argmax()) for r, q in zip(ref, lp)], float)
        print(f"{ck.split('/')[-1]:22s} " + " | ".join(
            f"{nm}: KL {kl[grp == g].mean():.4f}±{kl[grp == g].std() / np.sqrt(max(1, (grp == g).sum())):.4f} "
            f"flip {flip[grp == g].mean():.3f}" for g, nm in enumerate(names)), flush=True)


if __name__ == "__main__":
    main()
