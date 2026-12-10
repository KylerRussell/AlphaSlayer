"""PPG (train_unified --ppg): in the policy phase the value/aux heads read a detached trunk; the aux
phase trains them through the trunk with a KL that starts at 0."""
import gzip
import json
import os

import torch
import torch.nn.functional as F

from alphaslayer.unified import features as FT
from alphaslayer.unified import ppo as P
from alphaslayer.unified.net import UnifiedNet, to_torch

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = FT.Vocab(json.load(open(os.path.join(HERE, "..", "vocab_m1.json"))))
ROWS = [json.loads(l) for l, _ in zip(gzip.open(os.path.join(HERE, "fixtures", "decisions.jsonl.gz"), "rt"), range(12))]


def _setup():
    torch.manual_seed(0)
    net = UnifiedNet(VOCAB.sizes, d=64, heads=4, prelude=1, core=1, coda=1).double()
    b = to_torch(FT.encode_batch([(r["kind"], r["obs"], r["legal"]) for r in ROWS], VOCAB), "cpu")
    for k, v in b.items():
        if torch.is_tensor(v) and v.is_floating_point():
            b[k] = v.double()
    n = len(ROWS)
    tgt = {"ret": torch.full((n,), 0.3, dtype=torch.double), "act_clear": torch.ones(n, dtype=torch.double),
           "reach_act3": torch.zeros(n, dtype=torch.double), "floors_left": torch.full((n,), 10.0, dtype=torch.double),
           "fight_won": torch.ones(n, dtype=torch.double), "fight_hp": torch.full((n,), 0.1, dtype=torch.double),
           "kind": torch.tensor([FT.DKINDS.index(r["kind"]) for r in ROWS]), "cand_mask": b["cand_mask"]}
    return net, b, tgt


def _trunk_grad(net):
    return sum(float(p.grad.abs().sum()) for n, p in net.named_parameters()
               if p.grad is not None and not n.startswith(("value_head.", "aux.", "policy_head.")))


def _head_grad(net):
    return sum(float(p.grad.abs().sum()) for n, p in net.named_parameters()
               if p.grad is not None and n.startswith(("value_head.", "aux.")))


def test_detached_heads_do_not_reach_the_trunk():
    net, b, tgt = _setup()
    for detach, trunk_moves in ((True, False), (False, True)):
        net.zero_grad()
        net.detach_heads = detach
        out = net(b, loop=1)
        z = P._hi(out["value_logit"]).sum() * 0
        sum(P.value_aux_parts(out, tgt, z).values()).backward()
        assert _head_grad(net) > 0
        assert (_trunk_grad(net) > 0) == trunk_moves, (detach, _trunk_grad(net))
    net.detach_heads = False


def test_aux_phase_trains_the_trunk_and_starts_at_zero_kl():
    net, b, tgt = _setup()
    with torch.no_grad():
        old = F.log_softmax(net(b, loop=1)["logits"].double(), -1)
    out = net(b, loop=1)
    total, parts = P.aux_phase_loss(out, tgt, old)
    assert abs(float(parts["bc_kl"])) < 1e-9
    total.backward()
    assert _trunk_grad(net) > 0 and _head_grad(net) > 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
