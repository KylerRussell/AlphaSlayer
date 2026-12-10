"""How well do checkpoints match search targets on a HELD-OUT dumped iteration (not in their update)?
Per group (boss fight / hallway fight / run decision; searched rows only): KL(pi' || pi), top-1
agreement argmax pi == argmax pi', and the policy's entropy.  A target that generalises shows held-out
KL falling as the update grows; a target that is noise only falls on the training rows.

usage (python/): heldout_distill.py --dump ../logs/upd/d2/it0003.npz ckpt.pt [ckpt.pt ...]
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
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    use_stable_attention()
    dev = torch.device("cuda")
    refuse_display_gpu(dev)
    z = np.load(a.dump)
    packed = DS.Packed({k[2:]: z[k] for k in z.files if k.startswith("x_")})
    rows = np.flatnonzero(z["searched"])
    combat = z["kind"] == FT.DKINDS.index("combat")
    grp = np.where(~combat, 2, np.where(z["boss_fight"], 0, 1))[rows]
    names = ("boss fight", "hallway fight", "run decision")
    tgt_all = torch.as_tensor(z["target"][rows], dtype=torch.float32)
    loop = torch.as_tensor(z["loop"][rows])
    order = np.argsort(packed.a["n_tokens"][rows], kind="stable")
    h_t = -(tgt_all * tgt_all.clamp(min=1e-30).log()).sum(-1)
    print(f"{a.dump.split('/')[-1]}: searched rows " + ", ".join(f"{n} {int((grp == g).sum())}" for g, n in enumerate(names))
          + " | target entropy " + ", ".join(f"{float(h_t[torch.as_tensor(grp == g)].mean()):.3f}" for g in range(3)))
    base = None
    for ck in a.ckpts:
        net, _ = load_net(ck, dev)
        net.eval()
        kl = np.zeros(len(rows))
        agree = np.zeros(len(rows))
        ent = np.zeros(len(rows))
        with torch.no_grad():
            for s in range(0, len(rows), a.batch):
                ix = order[s:s + a.batch]
                inp, _ = DS.make_batch([(packed, int(rows[i])) for i in ix])
                inp = to_torch(inp, dev)
                out = net(inp, loop_rows=loop[ix].to(dev))
                mask = inp["cand_mask"]
                logp = F.log_softmax(out["logits"].float().masked_fill(~mask, float("-inf")), -1)
                t = tgt_all[ix][:, :mask.shape[1]].to(dev)
                if t.shape[1] < mask.shape[1]:
                    t = F.pad(t, (0, mask.shape[1] - t.shape[1]))
                lp0 = logp.masked_fill(~mask, 0.0)
                kl[ix] = (-(t * lp0).sum(-1) - (-(t * t.clamp(min=1e-30).log()).sum(-1))).cpu().numpy()
                agree[ix] = (logp.argmax(-1) == t.argmax(-1)).float().cpu().numpy()
                ent[ix] = (-(logp.exp() * lp0).sum(-1)).cpu().numpy()
        if base is None:
            base = kl.copy()
        for lo, hi in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1e9)):
            b = (grp < 2) & (base >= lo) & (base < hi)
            print(f"    fights with init KL in [{lo}, {hi}): n {b.sum():5d} KL {kl[b].mean():.4f} top1 {agree[b].mean():.3f}")
        print(f"{ck.split('/')[-1]:28s} " + " | ".join(
            f"{n}: KL {kl[grp == g].mean():.4f}±{kl[grp == g].std() / np.sqrt(max(1, (grp == g).sum())):.4f} "
            f"top1 {agree[grp == g].mean():.3f} H {ent[grp == g].mean():.3f}" for g, n in enumerate(names)), flush=True)


if __name__ == "__main__":
    main()
