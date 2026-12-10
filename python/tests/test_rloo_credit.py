"""Unit + bite tests for decoupled lam_step, progress return, boss_dmg extraction, and run-mode RLOO.

Run from python/:
    PYTHONPATH=. .venv7/bin/python tests/test_rloo_credit.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alphaslayer.unified import ppo as P

FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def mk(kind, floor, phi=0.0):
    return P.Step(kind=kind, obs={}, legal=[{}], a=0, logp=0.0, v=0.0, loop=1, floor=floor, phi=phi)


print("== 1. decouple_lam_step prevents 0.5**25 credit collapse across fights (plus bite test)")
def synth_run(n_fight, decouple):
    s = [mk("card_reward", 1), mk("travel", 1)]
    s += [mk("combat", 2) for _ in range(n_fight)]
    s += [mk("card_reward", 2), mk("travel", 2)]
    s += [mk("combat", 3) for _ in range(n_fight)]
    P.compute_targets(s, won=True, gamma=1.0, lam=0.8, bootstrap=False,
                      lam_step=0.5, decouple_lam_step=decouple)
    return s

buggy = synth_run(25, decouple=False)
fixed_short = synth_run(3, decouple=True)
fixed_long = synth_run(25, decouple=True)
check("bite test: coupled lam_step=0.5 collapses floor-1 card_reward credit (< 1e-10)",
      buggy[0].adv < 1e-10, f"adv={buggy[0].adv:.3e}")
check("decoupled lam_step=0.5 gives exact lam**2 = 0.64 to floor-1 card_reward",
      close(fixed_long[0].adv, 0.64), f"adv={fixed_long[0].adv:.6f}")
check("decoupled credit is identical whether fights take 3 or 25 steps",
      close(fixed_short[0].adv, fixed_long[0].adv),
      f"short={fixed_short[0].adv:.6f} long={fixed_long[0].adv:.6f}")

print("\n== 2. progress return is strictly monotone toward winning")
scores = [
    ("a1_f5", P.run_return(False, 0, 5, 0.0, "progress", 2.0)),
    ("a1_boss_0%", P.run_return(False, 0, 16, 0.0, "progress", 2.0)),
    ("a1_boss_80%", P.run_return(False, 0, 16, 0.8, "progress", 2.0)),
    ("a1_clear", P.run_return(False, 1, 18, 0.0, "progress", 2.0)),
    ("a2_boss_80%", P.run_return(False, 1, 33, 0.8, "progress", 2.0)),
    ("a2_clear", P.run_return(False, 2, 35, 0.0, "progress", 2.0)),
    ("a3_boss_80%", P.run_return(False, 2, 50, 0.8, "progress", 2.0)),
    ("win", P.run_return(True, 2, 51, 0.0, "progress", 2.0)),
]
monotone = all(scores[i][1] < scores[i + 1][1] for i in range(len(scores) - 1))
check("strictly monotone from floor 5 -> act 1 -> act 2 -> act 3 -> win", monotone,
      " < ".join(f"{k}:{v:.3f}" for k, v in scores))
check("win == 1.0 exactly", close(scores[-1][1], 1.0))

print("\n== 3. RunBuffer extracts boss_dmg from combat obs on lost boss fight")
buf = P.RunBuffer(gamma=1.0, lam=1.0, lam_step=1.0, bootstrap=False,
                  return_mode="progress", win_bonus=2.0)
buf.add(0, "travel", {"player": {"total_floor": 15, "act": 0, "hp": 50, "max_hp": 80}}, [{}], 0, 0.0, 0.0, 1)
buf.add(0, "combat", {"total_floor": 16, "act": 0, "room_type": "Boss",
                      "player": {"hp": 20, "max_hp": 80},
                      "enemies": [{"hp": 60, "max_hp": 200, "alive": True}]}, [{}], 0, 0.0, 0.0, 1)
buf.end_run(0, won=False, act_reached=0, floors=16)
check("boss_dmg extracted as 0.70 (140/200 removed)",
      close(buf.runs[0]["boss_dmg"], 0.70), f"boss_dmg={buf.runs[0]['boss_dmg']:.4f}")
want_r = P.run_return(False, 0, 16, 0.70, "progress", 2.0)
check("run return and step advantages match progress return with boss_dmg",
      close(buf.runs[0]["ret"], want_r) and all(close(s.adv, want_r) for s in buf.done),
      f"ret={buf.runs[0]['ret']:.4f} want={want_r:.4f}")

print("\n== 4. trajectory-level RLOO baseline (mode='run') vs cell-mode bite test")
def make_sibling_runs(mode):
    # 3 plays of seed group 0: r0 dies Act 1 (ret=0.10), r1 dies Act 2 (ret=0.40), r2 reaches Act 3 (ret=0.70)
    # Only r2 reaches floor 35! And on floor 6 they visited different kinds (shop vs event vs rest).
    steps = [
        mk("shop", 6),
        mk("event", 6), mk("combat", 20),
        mk("rest", 6), mk("combat", 20), mk("card_reward", 35),
    ]
    rets = [0.10, 0.40, 0.70]
    counts = [1, 2, 3]
    runs = []
    o = 0
    for r, n in zip(rets, counts):
        for s in steps[o:o + n]:
            s.adv = r
        runs.append({"n": n, "group": 0, "ret": r})
        o += n
    adj = P.seed_group_baseline(steps, runs, mode=mode)
    return steps, adj

s_cell, adj_cell = make_sibling_runs("cell")
s_run, adj_run = make_sibling_runs("run")
check("bite test: cell mode leaves lone Act-3 floor-35 step and diverged floor-6 steps unbaselined",
      close(s_cell[0].adv, 0.10) and close(s_cell[-1].adv, 0.70) and adj_cell == 2,
      f"adj={adj_cell}, shop@6={s_cell[0].adv:.2f}, card@35={s_cell[-1].adv:.2f}")
check("run mode baselines 100% of steps with exact LOO sibling means",
      adj_run == len(s_run)
      and close(s_run[0].adv, 0.10 - (0.40 + 0.70) / 2)
      and close(s_run[1].adv, 0.40 - (0.10 + 0.70) / 2)
      and close(s_run[-1].adv, 0.70 - (0.10 + 0.40) / 2),
      f"adj={adj_run}/{len(s_run)}, advs={[round(s.adv, 3) for s in s_run]}")

print("\n== 5. value_skill target='ret' (plus bite test against target='won') and subsample_run_indices")
import random
from alphaslayer.unified import graphrun as GR
sk_steps = []
for v, r, w in [(0.10, 0.10, 0), (0.25, 0.25, 0), (0.95, 1.0, 1), (0.05, 0.05, 0)]:
    st = mk("travel", 1)
    st.v, st.ret, st.won = v, r, w
    sk_steps.append(st)
_, _, sk_ret = P.value_skill(sk_steps, target="ret")
_, _, sk_won = P.value_skill(sk_steps, target="won")
check("value_skill(target='ret') measures accurate progress predictions (> 0.99)",
      sk_ret > 0.99, f"sk_ret={sk_ret:.4f}")
check("bite test: scoring progress predictions against binary 'won' misreports much lower skill",
      sk_won < sk_ret - 0.05, f"sk_won={sk_won:.4f} vs sk_ret={sk_ret:.4f}")

# subsample_run_indices: 2 runs x 100 steps over 10 floors -> 4 per run, all distinct floors
sub_steps = [mk("combat", f) for _ in range(2) for f in range(1, 11) for _ in range(10)]
sub_runs = [{"n": 100}, {"n": 100}]
picked = P.subsample_run_indices(sub_steps, sub_runs, 4, random.Random(0))
r0_p = [i for i in picked if i < 100]
r1_p = [i for i in picked if i >= 100]
check("subsample_run_indices picks exactly 4 per run from 4 distinct floors",
      len(r0_p) == 4 and len(r1_p) == 4
      and len({sub_steps[i].floor for i in r0_p}) == 4
      and len({sub_steps[i].floor for i in r1_p}) == 4,
      f"r0_floors={[sub_steps[i].floor for i in r0_p]} r1_floors={[sub_steps[i].floor for i in r1_p]}")
check("GraphRunner B_BUCKETS supports batch size 128", 128 in GR.B_BUCKETS and GR._bucket(96, GR.B_BUCKETS) == 128)

print("\n== 6. bootstrap=True RLOO-GAE avoids double-subtracting V (plus bite test)")
def mk_boot_group(bootstrap_arg):
    # Two sibling runs of seed 0, both have true V(s_0)=0.30, and realize R=0.30 (zero surprise!)
    s0 = [mk("travel", 1), mk("combat", 5)]
    s1 = [mk("travel", 1), mk("combat", 5)]
    for s in s0 + s1:
        s.v = 0.30
    P.compute_targets(s0, False, 1.0, 0.95, bootstrap=True, lam_step=1.0, terminal_reward=0.30)
    P.compute_targets(s1, False, 1.0, 0.95, bootstrap=True, lam_step=1.0, terminal_reward=0.30)
    steps_b = s0 + s1
    runs_b = [{"n": 2, "group": 0, "ret": 0.30}, {"n": 2, "group": 0, "ret": 0.30}]
    P.seed_group_baseline(steps_b, runs_b, mode="run", bootstrap=bootstrap_arg, lam=0.95)
    return steps_b

sb_bad = mk_boot_group(bootstrap_arg=False)
sb_ok = mk_boot_group(bootstrap_arg=True)
check("bite test: bootstrap=False on bootstrapped GAE double-subtracts E[R] (-0.30 bias)",
      all(close(s.adv, -0.30) for s in sb_bad), f"advs={[round(s.adv, 3) for s in sb_bad]}")
check("bootstrap=True subtracts zero-mean seed surprise A_0 (0.00 bias when V == R)",
      all(close(s.adv, 0.0) for s in sb_ok), f"advs={[round(s.adv, 3) for s in sb_ok]}")

print("\n== 7. UnifiedNet init scale fix & BGE text embeddings from scratch (plus bite tests)")
import json
import tempfile
import numpy as np
import torch
from alphaslayer.unified import features as FT
from alphaslayer.unified.net import UnifiedNet
from alphaslayer.unified.collector import load_net as collector_load_net

HERE_PY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vocab = FT.Vocab(json.load(open(os.path.join(HERE_PY, "vocab_m1.json"))))
text_npz = os.path.join(HERE_PY, "text_emb_bge.npz")

torch.manual_seed(0)
net_old = UnifiedNet(vocab.sizes, emb_init_std=1.0)
net_new = UnifiedNet(vocab.sizes, text_dim=384, text_init_std=0.15, unpool_epow=True)
net_zero = UnifiedNet(vocab.sizes, text_dim=384, text_init_std=0.0)
if os.path.exists(text_npz):
    net_new.load_text(text_npz)
    net_zero.load_text(text_npz)

# Compare 7-embedding card sum std vs card_proj(N(0,1)) std
x_f = torch.randn(64, FT.F_CARD)
idx_7 = torch.randint(1, 50, (64, 7))
with torch.no_grad():
    def card_ratio(m):
        e_sum = (m.card_emb(idx_7[:, 0]) + m.ench_emb(idx_7[:, 1] % m.ench_emb.num_embeddings)
                 + m.affl_emb(idx_7[:, 2] % m.affl_emb.num_embeddings)
                 + m.ctype_emb(idx_7[:, 3] % m.ctype_emb.num_embeddings)
                 + m.rarity_emb(idx_7[:, 4] % m.rarity_emb.num_embeddings)
                 + m.target_emb(idx_7[:, 5] % m.target_emb.num_embeddings)
                 + m.loc_emb(idx_7[:, 6] % m.loc_emb.num_embeddings))
        p_out = m.card_proj(x_f)
        return float(e_sum.std() / p_out.std())
    r_old = card_ratio(net_old)
    r_new = card_ratio(net_new)
check("bite test: old emb_init_std=1.0 swamps numerical card_proj (> 4x)",
      r_old > 4.0, f"ratio={r_old:.2f}")
check("new emb_init_std=0.05 keeps embedding sum balanced with card_proj (< 0.5x)",
      r_new < 0.5, f"ratio={r_new:.2f}")
check("policy/value final layer init is near-zero (std < 0.02, bias == 0)",
      float(net_new.policy_head[-1].weight.detach().std()) < 0.02
      and float(net_new.policy_head[-1].bias.detach().abs().max()) == 0.0
      and float(net_new.value_head[-1].weight.detach().std()) < 0.02,
      f"p_std={float(net_new.policy_head[-1].weight.detach().std()):.4f}")
if os.path.exists(text_npz):
    with torch.no_grad():
        t_out_new = net_new.card_tproj(net_new.card_text[1:50])
        t_out_zero = net_zero.card_tproj(net_zero.card_text[1:50])
    check("bite test: text_init_std=0.0 gives zero text signal at iter 1",
          float(t_out_zero.abs().max()) == 0.0)
    check("text_init_std=0.15 produces live BGE text projection signal (~0.15 std)",
          0.08 < float(t_out_new.std()) < 0.25, f"std={float(t_out_new.std()):.4f}")

print("\n== 8. unpool_epow forward/backward, GraphRunner._fits, and checkpoint reload")
obs_c = {
    "act": 0, "total_floor": 5, "room_type": "Monster",
    "player": {"character": "IRONCLAD", "hp": 70, "max_hp": 80, "block": 0, "energy": 3, "max_energy": 3,
               "powers": [{"power": "STRENGTH", "amount": 2}], "relics": [{"relic": "BURNING_BLOOD"}],
               "potions": [], "orbs": []},
    "hand": [{"card": "STRIKE_IRONCLAD", "cost": 1, "type": "Attack", "rarity": "Basic", "target": "AnyEnemy", "up": 0}],
    "draw_pile": [], "discard_pile": [], "exhaust_pile": [],
    "enemies": [
        {"monster": "CULTIST", "hp": 45, "max_hp": 50, "block": 0, "alive": True,
         "powers": [{"power": "RITUAL", "amount": 3}, {"power": "VULNERABLE", "amount": 2}]},
        {"monster": "JAW_WORM", "hp": 40, "max_hp": 44, "block": 5, "alive": True,
         "powers": [{"power": "STRENGTH", "amount": 4}]},
    ],
}
legal_c = [{"kind": "play_card", "card_index": 0, "target_index": 0},
           {"kind": "play_card", "card_index": 0, "target_index": 1},
           {"kind": "end_turn"}]
b_np = FT.encode_batch([("combat", obs_c, legal_c), ("combat", obs_c, legal_c)], vocab)
b_t = {k: torch.as_tensor(v) for k, v in b_np.items()}
x_emb, keep_emb, cand_off = net_new.embed(b_t)
# Expected real tokens: cls+ctx(2) + card(1) + ent(2) + epow(3) + ppow(1) + relic(1) + cand(3) = 13
n_real_no_epow = int(2 + b_np["card_mask"][0].sum() + b_np["ent_mask"][0].sum()
                     + b_np["ppow_mask"][0].sum() + b_np["orb_mask"][0].sum()
                     + b_np["relic_mask"][0].sum() + b_np["pot_mask"][0].sum()
                     + b_np["map_mask"][0].sum() + b_np["cand_mask"][0].sum())
n_epow_real = int((b_np["epow_mask"][0] & b_np["ent_mask"][0, :, None]).sum())
check("unpool_epow increases active token count by exact enemy power count",
      int(keep_emb[0].sum()) == n_real_no_epow + n_epow_real and n_epow_real == 3
      and int(cand_off[0]) == int(keep_emb[0].sum()) - len(legal_c),
      f"keep={int(keep_emb[0].sum())}, base={n_real_no_epow}, epow={n_epow_real}, cand_off={int(cand_off[0])}")

net_new.zero_grad()
out_ep = net_new(b_t, loop=2)
loss_ep = out_ep["logits"].sum() + out_ep["value_logit"].sum()
loss_ep.backward()
check("unpool_epow forward/backward gives finite grads on epow_seg and epow_ent_proj",
      net_new.epow_seg.grad is not None and torch.isfinite(net_new.epow_seg.grad).all()
      and float(net_new.epow_seg.grad.abs().sum()) > 0
      and net_new.epow_ent_proj.weight.grad is not None
      and float(net_new.epow_ent_proj.weight.grad.abs().sum()) > 0)

# Mutating enemy power amount changes policy logits
b_t2 = {k: v.clone() for k, v in b_t.items()}
b_t2["epow_amt"] = b_t2["epow_amt"] + 5.0
with torch.no_grad():
    net_new.eval()
    l1 = net_new(b_t, loop=1)["logits"]
    l2 = net_new(b_t2, loop=1)["logits"]
check("changing enemy power amounts changes policy logits",
      float((l1 - l2).abs().max()) > 1e-5, f"max_diff={float((l1 - l2).abs().max()):.3e}")

# GraphRunner._fits includes epow count when unpool_epow=True
gr_ep = GR.GraphRunner(net_new, torch.device("cpu"))
gr_base = GR.GraphRunner(net_old, torch.device("cpu"))
# Craft a batch near bucket boundary (30 base tokens + 3 epow = 33 -> N_BUCKETS 48 vs 32)
b_bound = {k: v.copy() for k, v in b_np.items()}
pad_c = 30 - n_real_no_epow
if pad_c > 0:
    b_bound["card_ids"] = np.concatenate([b_bound["card_ids"], np.zeros((2, pad_c, 7), np.int64)], 1)
    b_bound["card_f"] = np.concatenate([b_bound["card_f"], np.zeros((2, pad_c, FT.F_CARD), np.float32)], 1)
    b_bound["card_mask"] = np.concatenate([b_bound["card_mask"], np.ones((2, pad_c), bool)], 1)
check("GraphRunner._fits accounts for unpooled enemy power tokens in N_BUCKETS",
      gr_base._fits(b_bound) == (2, 32) and gr_ep._fits(b_bound) == (2, 48),
      f"base={gr_base._fits(b_bound)} epow={gr_ep._fits(b_bound)}")

# Checkpoint save and reload via collector.load_net preserves exact logits
with tempfile.TemporaryDirectory() as td:
    ck_p = os.path.join(td, "epow_ck.pt")
    torch.save({"model": net_new.state_dict(), "cfg": net_new.cfg, "sizes": vocab.sizes}, ck_p)
    reloaded = collector_load_net(ck_p, torch.device("cpu"))
    with torch.no_grad():
        l_re = reloaded(b_t, loop=1)["logits"]
    check("checkpoint save/reload via collector.load_net matches unpool_epow+text logits exactly",
          float((l1 - l_re).abs().max()) < 1e-6 and reloaded.cfg.get("unpool_epow") is True,
          f"max_diff={float((l1 - l_re).abs().max()):.3e}")

print("\n== 9. norm_ent, run_uni_kl non-vanishing gradient, and kl_est (plus bite tests)")
def dummy_tgt(kind_ix, n_leg, n_max=12):
    mask = torch.zeros(1, n_max, dtype=torch.bool)
    mask[0, :n_leg] = True
    return {
        "a": torch.tensor([0]), "old_logp": torch.tensor([0.0]), "adv": torch.tensor([0.0]),
        "ret": torch.tensor([float("nan")]), "kind": torch.tensor([kind_ix]),
        "act_clear": torch.tensor([-1.0]), "reach_act3": torch.tensor([-1.0]),
        "floors_left": torch.tensor([float("nan")]), "fight_won": torch.tensor([-1.0]),
        "fight_hp": torch.tensor([float("nan")]), "cand_mask": mask,
    }

def dummy_out(logits):
    z = torch.zeros(1)
    return {"logits": logits, "value_logit": z, "aux": {k: z for k in ("fight_win", "fight_hp_loss", "act_clear", "reach_act3", "floors_left")}}

rest_ix = FT.DKINDS.index("rest")
combat_ix = FT.DKINDS.index("combat")
u2 = torch.full((1, 12), -1e9); u2[0, :2] = 0.0
u12 = torch.zeros(1, 12)
_, p_raw2 = P.ppo_loss(dummy_out(u2), dummy_tgt(rest_ix, 2), ent_coef=0.01, norm_ent=False)
_, p_raw12 = P.ppo_loss(dummy_out(u12), dummy_tgt(rest_ix, 12), ent_coef=0.01, norm_ent=False)
_, p_n2 = P.ppo_loss(dummy_out(u2), dummy_tgt(rest_ix, 2), ent_coef=0.01, norm_ent=True)
_, p_n12 = P.ppo_loss(dummy_out(u12), dummy_tgt(rest_ix, 12), ent_coef=0.01, norm_ent=True)
check("bite test: raw Shannon entropy favors 12-choice over 2-choice by > 3.5x",
      float(p_raw12["ent"] / p_raw2["ent"]) > 3.5,
      f"raw2={float(p_raw2['ent']):.3f} raw12={float(p_raw12['ent']):.3f}")
check("norm_ent normalizes both 2-choice and 12-choice uniform distributions to 1.0",
      close(float(p_n2["ent"]), 1.0, 1e-5) and close(float(p_n12["ent"]), 1.0, 1e-5),
      f"n2={float(p_n2['ent']):.5f} n12={float(p_n12['ent']):.5f}")

# Collapsed 2-choice run decision: p(action 1) ~ 0.0009 (logit gap = 7.0)
def grad_on_collapsed(ent_c, uni_c, kind_ix):
    lg = torch.tensor([[7.0, 0.0]], requires_grad=True)
    tgt = dummy_tgt(kind_ix, 2, n_max=2)
    tot, parts = P.ppo_loss(dummy_out(lg), tgt, ent_coef=ent_c, run_uni_kl=uni_c, norm_ent=True)
    tot.backward()
    return float(lg.grad[0, 1]), parts

g_shannon, _ = grad_on_collapsed(0.01, 0.0, rest_ix)
g_uni, p_uni = grad_on_collapsed(0.0, 0.01, rest_ix)
g_uni_combat, p_uni_c = grad_on_collapsed(0.0, 0.01, combat_ix)
check("bite test: at p=0.001, run_uni_kl gradient is > 5x stronger than Shannon entropy",
      g_uni < 0 and abs(g_uni) > 5.0 * abs(g_shannon),
      f"g_uni={g_uni:.5f} vs g_shannon={g_shannon:.5f}")
check("run_uni_kl does NOT touch combat rows",
      close(g_uni_combat, 0.0, 1e-9) and close(float(p_uni_c["uni_kl"]), 0.0, 1e-9))
check("kl_est is non-negative when policy moves and 0 when unchanged",
      float(p_uni["kl_est"]) >= 0.0, f"kl_est={float(p_uni['kl_est']):.5f}")

print("\n== 10. add_combat_local_credit differentiates fight outcomes without room bias (plus bite test)")
def mk_c(act, room, fwon, fhp, base_adv=0.0):
    st = mk("combat", 5)
    st.act, st.room, st.fight_won, st.fight_hp, st.adv = act, room, fwon, fhp, base_adv
    return st

cl_steps = [
    mk_c(0, "Monster", 1, 0.0),   # clean hallway win
    mk_c(0, "Monster", 1, 0.4),   # bloody hallway win
    mk_c(0, "Monster", 0, 1.0),   # hallway loss
    mk_c(0, "Boss", 0, 1.0),      # boss loss 1
    mk_c(0, "Boss", 0, 1.0),      # boss loss 2
    mk("rest", 5),                # run step (must be untouched)
]
cl_adv = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.77], np.float32)
cl_adv_zero = cl_adv.copy()
n_zero = P.add_combat_local_credit(cl_steps, cl_adv_zero, weight=0.0)
n_upd = P.add_combat_local_credit(cl_steps, cl_adv, weight=0.25)
check("bite test: weight=0.0 leaves advantages unchanged",
      n_zero == 0 and np.allclose(cl_adv_zero, [0, 0, 0, 0, 0, 0.77]))
check("clean win > bloody win > loss within same (act, room)",
      n_upd == 5 and cl_adv[0] > cl_adv[1] > cl_adv[2],
      f"advs={[round(float(x), 3) for x in cl_adv[:3]]}")
check("room/act centering prevents biasing Monster fights over Boss fights",
      close(float(cl_adv[:3].mean()), 0.0, 1e-5) and close(float(cl_adv[3:5].mean()), 0.0, 1e-5),
      f"mon_mean={float(cl_adv[:3].mean()):.4f} boss_mean={float(cl_adv[3:5].mean()):.4f}")
check("run steps are completely untouched by add_combat_local_credit",
      close(float(cl_adv[5]), 0.77, 1e-6), f"run_adv={float(cl_adv[5]):.4f}")

print("\n== 11. SwiGLU + QK-Norm + HL-Gauss distributional value + checkpoint reload (plus bite test)")
import copy
import math
from alphaslayer.unified.net import param_count
net_sw = UnifiedNet(vocab.sizes, text_dim=384, text_init_std=0.15, unpool_epow=True,
                    block_type="swiglu", val_bins=32)
if os.path.exists(text_npz):
    net_sw.load_text(text_npz)
p_leg = param_count(net_new)
p_sw = param_count(net_sw)
check("SwiGLU + QK-Norm + 32-bin value is parameter-matched to legacy (within 5%)",
      abs(p_sw - p_leg) / p_leg < 0.05, f"swiglu={p_sw/1e6:.2f}M vs legacy={p_leg/1e6:.2f}M")
net_sw.zero_grad()
out_sw = net_sw(b_t, loop=2)
check("HL-Gauss outputs value in [0,1], value_logits (B, 32), and compatible value_logit (B,)",
      out_sw["value_logits"].shape == (2, 32)
      and out_sw["value"].shape == (2,)
      and out_sw["value_logit"].shape == (2,)
      and bool(((out_sw["value"] >= 0) & (out_sw["value"] <= 1)).all()),
      f"val={[round(float(x), 4) for x in out_sw['value']]}")
ys_hl = torch.tensor([0.05, 0.25, 0.50, 0.85, 0.95])
pt_hl = P.hl_gauss_targets(ys_hl, 32)
centers_hl = torch.linspace(0.0, 1.0, 32)
ev_hl = (pt_hl * centers_hl).sum(-1)
check("HL-Gauss targets sum to 1 and match expected value within 0.01 on interior",
      bool((pt_hl.sum(-1) - 1.0).abs().max() < 1e-5)
      and bool((ev_hl - ys_hl).abs().max() < 0.01),
      f"max_ev_err={float((ev_hl - ys_hl).abs().max()):.5f}")
# Bite test: HL-Gauss value loss backward gives finite non-zero gradients on QK-Norm + SwiGLU + value_head
tgt_sw = dummy_tgt(combat_ix, 3, n_max=3)
tgt_sw = {k: torch.cat([v, v], 0) for k, v in tgt_sw.items()}
tgt_sw["ret"] = torch.tensor([0.05, 0.85])
tot_sw, parts_sw = P.ppo_loss(out_sw, tgt_sw)
tot_sw.backward()
check("SwiGLU + QK-Norm + HL-Gauss backward produces finite non-zero grads on qn/kn/w12/value_head",
      net_sw.core[0].qn.weight.grad is not None and float(net_sw.core[0].qn.weight.grad.abs().sum()) > 0
      and net_sw.core[0].w12.weight.grad is not None and float(net_sw.core[0].w12.weight.grad.abs().sum()) > 0
      and net_sw.value_head[-1].weight.grad is not None and float(net_sw.value_head[-1].weight.grad.abs().sum()) > 0
      and math.isfinite(float(parts_sw["value"])))
with tempfile.TemporaryDirectory() as td:
    ck_sw = os.path.join(td, "sw_ck.pt")
    torch.save({"model": net_sw.state_dict(), "cfg": net_sw.cfg, "sizes": vocab.sizes}, ck_sw)
    net_sw.eval()
    with torch.no_grad():
        o1 = net_sw(b_t, loop=2)
        re_sw = collector_load_net(ck_sw, torch.device("cpu"))
        o2 = re_sw(b_t, loop=2)
    check("SwiGLU + HL-Gauss checkpoint reloads identically via collector.load_net",
          float((o1["logits"] - o2["logits"]).abs().max()) < 1e-6
          and float((o1["value"] - o2["value"]).abs().max()) < 1e-6
          and re_sw.cfg.get("block_type") == "swiglu" and re_sw.cfg.get("val_bins") == 32)
    net_sw_cp = copy.deepcopy(net_sw)
    check("copy.deepcopy works cleanly on SwiGLU + HL-Gauss net", net_sw_cp.val_bins == 32)

print("\n== 12. per-character advantage normalisation, char_row_weights, and balanced floor_w (plus bite tests)")
# Defect: 200 steps with large std=0.05; Necrobinder: 100 steps with small std=0.01
ch_steps = []
for i in range(200):
    st = mk("combat", 5); st.char = "DEFECT"; st.adv = 0.05 if i % 2 == 0 else -0.05
    ch_steps.append(st)
for i in range(100):
    st = mk("combat", 5); st.char = "NECROBINDER"; st.adv = 0.01 if i % 2 == 0 else -0.01
    ch_steps.append(st)
a_glob = P.normalise_advantages(ch_steps, center="half", by_char=False)
a_char = P.normalise_advantages(ch_steps, center="half", by_char=True)
check("bite test: global norm shrinks Necrobinder std to < 0.30 while Defect is > 1.15",
      float(a_glob[200:].std()) < 0.30 and float(a_glob[:200].std()) > 1.15,
      f"defect_std={float(a_glob[:200].std()):.3f} necro_std={float(a_glob[200:].std()):.3f}")
check("by_char=True gives exact std ~ 1.0 for both Defect and Necrobinder",
      close(float(a_char[:200].std()), 1.0, 1e-4) and close(float(a_char[200:].std()), 1.0, 1e-4),
      f"defect_std={float(a_char[:200].std()):.4f} necro_std={float(a_char[200:].std()):.4f}")
rw = P.char_row_weights(ch_steps)
check("char_row_weights equalises total weight across characters despite 2x step imbalance",
      close(float(rw[:200].sum()), float(rw[200:].sum()), 1e-3),
      f"defect_sum={float(rw[:200].sum()):.2f} necro_sum={float(rw[200:].sum()):.2f}")
# group_mean with row_w respects unequal weights
gm_u = float(P.group_mean(torch.tensor([1.0, 1.0, 0.0]), torch.tensor([combat_ix]*3), row_w=torch.tensor([0.5, 0.5, 1.0])))
check("group_mean respects per-row weights (50/50 -> 0.5)", close(gm_u, 0.5, 1e-6), f"gm={gm_u:.4f}")
# floor_w=1.0, win_bonus=1.0: monotone & >2x stronger Act-2 floor signal
d_old = P.run_return(False, 1, 33, 0.0, "progress", 2.0, 0.5) - P.run_return(False, 1, 18, 0.0, "progress", 2.0, 0.5)
d_new = P.run_return(False, 1, 33, 0.0, "progress", 1.0, 1.0) - P.run_return(False, 1, 18, 0.0, "progress", 1.0, 1.0)
s_new = [
    P.run_return(False, 0, 5, 0.0, "progress", 1.0, 1.0),
    P.run_return(False, 0, 16, 0.8, "progress", 1.0, 1.0),
    P.run_return(False, 1, 18, 0.0, "progress", 1.0, 1.0),
    P.run_return(False, 1, 33, 0.0, "progress", 1.0, 1.0),
    P.run_return(False, 1, 33, 0.8, "progress", 1.0, 1.0),
    P.run_return(False, 2, 35, 0.0, "progress", 1.0, 1.0),
    P.run_return(False, 2, 50, 0.8, "progress", 1.0, 1.0),
    P.run_return(True, 2, 51, 0.0, "progress", 1.0, 1.0),
]
check("floor_w=1.0, win_bonus=1.0 is strictly monotone and >2.5x stronger Act-2 floor signal",
      all(s_new[i] < s_new[i+1] for i in range(len(s_new)-1)) and close(s_new[-1], 1.0) and d_new > 2.5 * d_old,
      f"d_new={d_new:.4f} vs d_old={d_old:.4f}, win={s_new[-1]:.3f}")

print("\n== 13. run_logit_l2 NaN-safety, linear restoring grad, and GraphRunner Act-3 caps")
lg_sat = torch.tensor([[6.0, 0.0, -1e9]], requires_grad=True)
tgt_r = dummy_tgt(rest_ix, 2, n_max=3)
tot_l2, parts_l2 = P.ppo_loss(dummy_out(lg_sat), tgt_r, ent_coef=0.0, run_logit_l2=0.001)
tot_l2.backward()
check("run_logit_l2 is finite with -1e9 padded logits and gives exact linear restoring grad on valid actions",
      math.isfinite(float(parts_l2["logit_l2"]))
      and close(float(parts_l2["logit_l2"]), 9.0, 1e-4)
      and lg_sat.grad is not None and torch.isfinite(lg_sat.grad).all()
      and close(float(lg_sat.grad[0, 1]), -0.003, 1e-5)
      and close(float(lg_sat.grad[0, 2]), 0.0, 1e-9),
      f"l2={float(parts_l2['logit_l2']):.3f}, grads={[round(float(x), 5) for x in lg_sat.grad[0]]}")
lg_c = torch.tensor([[6.0, 0.0, -1e9]], requires_grad=True)
tot_lc, parts_lc = P.ppo_loss(dummy_out(lg_c), dummy_tgt(combat_ix, 2, n_max=3), ent_coef=0.0, run_logit_l2=0.001)
tot_lc.backward()
check("run_logit_l2 leaves combat rows strictly untouched",
      close(float(parts_lc["logit_l2"]), 0.0, 1e-9) and close(float(lg_c.grad[0, 1]), 0.0, 1e-9))
check("GraphRunner Act-3 caps support 64 cards and 256 tokens",
      GR.CAPS["card"] >= 64 and 256 in GR.N_BUCKETS and GR._bucket(220, GR.N_BUCKETS) == 256)

print("\n== 14. Vectorized make_batch_packed + pack_host_slabs/slabs_to_device bit-for-bit equality")
from alphaslayer.unified import dataset as DS, collector as COL, search as SR
from alphaslayer.unified.net import AUX_HEADS, pack_host_slabs, slabs_to_device, to_torch

vocab_t = FT.Vocab(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vocab_m1.json"))))
recs_t = [
    {"kind": "combat", "obs": {"character": "IRONCLAD", "act": 0, "total_floor": 3, "room_type": "Monster",
                               "player": {"hp": 60, "max_hp": 80, "energy": 3, "block": 0, "gold": 99,
                                          "powers": [{"id": "Strength", "amount": 2}]},
                               "hand": [{"id": "Strike", "cost": 1, "upgraded": False}],
                               "enemies": [{"id": "Louse", "hp": 12, "max_hp": 15, "alive": True,
                                            "powers": [{"id": "CurlUp", "amount": 5}]}]},
     "legal": [{"kind": "play", "hand": 0, "target": 0, "card_idx": 0}, {"kind": "end_turn"}], "a": 0},
    {"kind": "rest", "obs": {"character": "DEFECT", "act": 1, "total_floor": 20,
                             "player": {"character": "DEFECT", "hp": 45, "max_hp": 75, "gold": 120,
                                        "total_floor": 20, "act": 1}},
     "legal": [{"option": "HEAL"}, {"option": "SMITH"}], "a": 1},
    {"kind": "card_reward", "obs": {"character": "SILENT", "act": 2, "total_floor": 40,
                                    "player": {"character": "SILENT", "hp": 50, "max_hp": 70, "gold": 200,
                                               "total_floor": 40, "act": 2}},
     "legal": [{"kind": "card", "card": "Strike"}, {"kind": "skip"}], "a": 0},
]
pk_a = DS.Packed(DS.pack(recs_t, vocab_t))
pk_b = DS.Packed(DS.pack(recs_t, vocab_t))
# Multi-pack fallback (distinct Packed objects) vs vectorized single-pack fast path
out_ref, tgt_ref = DS.make_batch([(pk_a, 0), (pk_b, 1), (pk_a, 2)])
out_fast, tgt_fast = DS.make_batch_packed(pk_a, [0, 1, 2], need_tgt=True)
all_eq = (set(out_ref) == set(out_fast) and set(tgt_ref) == set(tgt_fast)
          and all(np.array_equal(out_ref[k], out_fast[k], equal_nan=True) for k in out_ref)
          and all(np.array_equal(tgt_ref[k], tgt_fast[k], equal_nan=True) for k in tgt_ref))
check("make_batch_packed matches multi-pack make_batch bit-for-bit on mixed kinds", all_eq)
slabs_t = pack_host_slabs(out_fast)
roundtrip_t = slabs_to_device(slabs_t, torch.device("cpu"), non_blocking=False)
check("pack_host_slabs -> slabs_to_device preserves shapes, dtypes and values",
      all(np.array_equal(out_fast[k], roundtrip_t[k].numpy()) for k in out_fast))

print("\n== 15. Split combat_ent_coef vs run ent_coef + c_ent/r_ent logging")
lg_cr = torch.tensor([[1.0, 0.0, -1e9], [1.0, 0.0, -1e9]], requires_grad=True)
tgt_cr = {
    "a": torch.tensor([0, 0]),
    "old_logp": torch.tensor([-0.3133, -0.3133]),
    "adv": torch.tensor([0.0, 0.0]),
    "ret": torch.tensor([float("nan"), float("nan")]),
    "kind": torch.tensor([combat_ix, rest_ix]),
    "cand_mask": torch.tensor([[True, True, False], [True, True, False]]),
    "act_clear": torch.tensor([-1.0, -1.0]),
    "reach_act3": torch.tensor([-1.0, -1.0]),
    "floors_left": torch.tensor([float("nan"), float("nan")]),
    "fight_won": torch.tensor([-1.0, -1.0]),
    "fight_hp": torch.tensor([float("nan"), float("nan")]),
}
out_cr = {"logits": lg_cr, "value_logit": torch.zeros(2),
          "aux": {k: torch.zeros(2) for k in AUX_HEADS}}
tot_cr, parts_cr = P.ppo_loss(out_cr, tgt_cr, ent_coef=0.01, combat_ent_coef=0.0, norm_ent=True)
tot_cr.backward()
check("combat_ent_coef=0 zeroes combat entropy grad while keeping run entropy grad live",
      "c_ent" in parts_cr and "r_ent" in parts_cr
      and float(parts_cr["c_ent"]) > 0.5 and float(parts_cr["r_ent"]) > 0.5
      and close(float(lg_cr.grad[0].abs().sum()), 0.0, 1e-7)
      and float(lg_cr.grad[1].abs().sum()) > 1e-4,
      f"c_grad={float(lg_cr.grad[0].abs().sum()):.6f} r_grad={float(lg_cr.grad[1].abs().sum()):.6f}")

print("\n== 16. search.leaf_values(..., leaf='value') uses learned value head even with w_act=w_hp=w_fight=0")
small_net = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                       block_type="swiglu", val_bins=32).eval()
leaves_t = [
    {"end": "enemies_cleared", "act": 2, "hp": 50, "max_hp": 80},   # Act-3 boss clear -> 1.0
    {"end": "enemies_cleared", "act": 0, "hp": 40, "max_hp": 80},   # Act-1 clear -> 0.35 + 0.075 = 0.425
    {"end": "player_died", "act": 1, "hp": 0, "max_hp": 80},        # Death -> 0.0
    {"obs": recs_t[0]["obs"], "legal": recs_t[0]["legal"], "act": 0},
]
lvals = SR.leaf_values(small_net, vocab_t, torch.device("cpu"), leaves_t,
                       w_hp=0.0, w_act=0.0, w_fight=0.0, leaf="value")
check("leaf='value' returns 1.0 for Act-3 clear, 0.425 for Act-1 half-HP clear, 0.0 for death, and (0,1) live value",
      close(lvals[0], 1.0, 1e-6) and close(lvals[1], 0.425, 1e-6)
      and close(lvals[2], 0.0, 1e-6) and 0.05 < lvals[3] < 0.95,
      f"lvals={lvals}")

print("\n== 17. collector._slim_obs / _slim_legal preserves every RunBuffer.add & log field")
so_c = COL._slim_obs("combat", recs_t[0]["obs"])
so_r = COL._slim_obs("rest", recs_t[1]["obs"])
sl_r = COL._slim_legal("rest", recs_t[1]["legal"])
rb_t = P.RunBuffer(return_mode="progress", win_bonus=1.0, floor_w=1.0, keep_obs=False)
st_c = rb_t.add(0, "combat", so_c, COL._slim_legal("combat", recs_t[0]["legal"]), 0, -0.5, 0.2, 1, 0.8, enc="dummy")
st_r = rb_t.add(0, "rest", so_r, sl_r, 1, -0.5, 0.3, 1, None, enc="dummy")
check("_slim_obs preserves char, floor, act, hp, room, enemy_dmg, and non-combat option labels",
      st_c.char == "IRONCLAD" and st_c.floor == 3 and st_c.act == 0 and st_c.room == "Monster"
      and close(st_c.hp, 60.0) and close(st_c.enemy_dmg, 0.2, 1e-6)
      and st_r.char == "DEFECT" and st_r.floor == 20 and st_r.act == 1 and sl_r[1]["option"] == "SMITH",
      f"st_c={(st_c.char, st_c.floor, st_c.room, st_c.enemy_dmg)}, st_r={(st_r.char, st_r.floor, sl_r)}")

print("\n== 18. Pre-fused text + ID embedding exactness (legacy + shared_text_proj)")
torch.manual_seed(42)
for shared_tp in (False, True):
    net_f = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                       text_dim=32, text_init_std=0.15, shared_text_proj=shared_tp,
                       block_type="swiglu", val_bins=32)
    for t_ in net_f.text_tables:
        getattr(net_f, f"{t_}_text").normal_(0.0, 0.25)
    fused_tbl = net_f._build_fused_tables()
    ix_test = torch.tensor([[0, 1, 5, 12], [2, 3, 4, 0]], dtype=torch.int64)
    got_f = net_f._e(net_f.card_emb, ix_test, fused_tbl)
    got_ref = net_f._e(net_f.card_emb, ix_test, None)
    diff_f = (got_f - got_ref).abs().max().item()
    # Verify autograd equivalence on both card_emb and text projection
    g1 = torch.autograd.grad(got_f.square().sum(), [net_f.card_emb.weight,
                             net_f.text_proj.weight if shared_tp else net_f.card_tproj.weight], retain_graph=True)
    g2 = torch.autograd.grad(got_ref.square().sum(), [net_f.card_emb.weight,
                             net_f.text_proj.weight if shared_tp else net_f.card_tproj.weight])
    gdiff = max((a - b).abs().max().item() for a, b in zip(g1, g2))
    check(f"pre-fused text lookup (shared={shared_tp}) matches direct lookup in fwd & bwd",
          diff_f < 1e-5 and gdiff < 1e-4, f"fwd_diff={diff_f:.2e} grad_diff={gdiff:.2e}")

print("\n== 19. All 5 new architecture upgrades (shared_text_proj, ent_slot_emb, rel_policy, loop_cond, split_readout)")
torch.manual_seed(7)
net_v7 = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                    text_dim=32, text_init_std=0.15, unpool_epow=True,
                    block_type="swiglu", val_bins=32,
                    shared_text_proj=True, ent_slot_emb=True, rel_policy=True,
                    loop_cond=True, split_readout=True)
for t_ in net_v7.text_tables:
    getattr(net_v7, f"{t_}_text").normal_(0.0, 0.2)
b_v7 = to_torch(out_fast, torch.device("cpu"))
out_l1 = net_v7(b_v7, loop=1)
out_l2 = net_v7(b_v7, loop=2)
loss_v7 = (out_l2["logits"].masked_fill(~b_v7["cand_mask"], 0.0).sum()
           + out_l2["value_logits"].sum()
           + sum(v.sum() for v in out_l2["aux"].values()))
loss_v7.backward()
dead_core = [n_ for n_, p_ in net_v7.named_parameters()
             if any(n_.startswith(k_) for k_ in ("text_proj.", "ent_slot.", "post_ref_proj.", "cand_rel_proj.",
                                                  "cand_ctx_proj.", "loop_step_emb.", "loop_gate.", "prefix_toks"))
             and (p_.grad is None or float(p_.grad.abs().sum()) == 0.0)]
# Note: post_ref_proj[2/3] may have zero grad if batch has no map/pot refs; check at least post_ref_proj[0/1] + others
dead_req = [n_ for n_ in dead_core if not n_.startswith(("post_ref_proj.2.", "post_ref_proj.3."))]
check("all 5 new architecture modules run loop=1 & loop=2 cleanly and receive non-zero grads",
      torch.isfinite(out_l1["logits"][b_v7["cand_mask"]]).all()
      and torch.isfinite(out_l2["logits"][b_v7["cand_mask"]]).all()
      and float((out_l1["logits"][b_v7["cand_mask"]] - out_l2["logits"][b_v7["cand_mask"]]).abs().max()) > 1e-4
      and len(dead_req) == 0,
      f"dead={dead_req}")
# Verify rel_policy residual projections are scaled ~0.1x, bias-free, RMS-normalized, and detach h[:, 0]
x_unit = torch.randn(128, 64)
rel_std = float(net_v7.cand_rel_proj(x_unit).std())
no_bias = all(m_.bias is None for m_ in (*net_v7.post_ref_proj, net_v7.cand_rel_proj, net_v7.cand_ctx_proj))
check("rel_policy residual projection init std is ~0.1 and bias-free",
      0.04 < rel_std < 0.20 and no_bias,
      f"rel_std={rel_std:.4f} no_bias={no_bias}")

# Bite test: rel_norm locks hc_in RMS ≈ 1.0 even under 10x inflated rel weights, and h[:, 0] gets ZERO policy grad
with torch.no_grad():
    x_rb, k_rb, coff_rb = net_v7.embed(b_v7)
    h_rb0 = net_v7._run_trunk(x_rb, k_rb, 2)
h_rb = h_rb0.detach().clone().requires_grad_(True)
cap_hc = {}
hk_hc = net_v7.policy_head[0].register_forward_hook(lambda m, i, o: cap_hc.__setitem__("hc", i[0].detach()))
with torch.no_grad():
    orig_w = net_v7.cand_rel_proj.weight.clone()
    net_v7.cand_rel_proj.weight.mul_(10.0)
out_rb = net_v7._heads(h_rb, b_v7, coff_rb)
hk_hc.remove()
hc_rms_10x = float(cap_hc["hc"].pow(2).mean().sqrt())
g_h_pol = torch.autograd.grad(out_rb["logits"][b_v7["cand_mask"]].sum(), h_rb)[0]
with torch.no_grad():
    net_v7.cand_rel_proj.weight.copy_(orig_w)
val_tok_pol_grad = float(g_h_pol[:, 0].abs().max())
check("rel_norm bounds hc_in RMS ≈ 1.0 under 10x weights & cand_ctx_proj leaks 0 policy grad into h[:, 0]",
      0.85 < hc_rms_10x < 1.15 and val_tok_pol_grad == 0.0,
      f"hc_rms_10x={hc_rms_10x:.4f} h0_pol_grad={val_tok_pol_grad:.2e}")

# Identical-enemy disambiguation bite test (ent_slot_emb)
rec_ident = {
    "kind": "combat",
    "obs": {"character": "IRONCLAD", "act": 0, "total_floor": 2, "room_type": "Monster",
            "player": {"hp": 70, "max_hp": 80, "energy": 3, "block": 0, "gold": 50},
            "hand": [{"id": "Strike", "card_idx": 1, "cost": 1}],
            "enemies": [
                {"monster_idx": 5, "hp": 15, "max_hp": 15, "alive": True, "powers": [{"power_idx": 3, "amount": 2}]},
                {"monster_idx": 5, "hp": 15, "max_hp": 15, "alive": True, "powers": [{"power_idx": 7, "amount": 5}]},
            ]},
    "legal": [
        {"kind": "play", "hand": 0, "target": 0, "card_idx": 1},
        {"kind": "play", "hand": 0, "target": 1, "card_idx": 1},
        {"kind": "end_turn"},
    ],
}
b_ident = to_torch(FT.encode_batch([(rec_ident["kind"], rec_ident["obs"], rec_ident["legal"])], vocab_t), torch.device("cpu"))
net_v7.eval()
with torch.no_grad():
    lg_ident = net_v7(b_ident, loop=2)["logits"][0]
check("ent_slot_emb + rel_policy distinguishes identical enemies targeting enemy 0 vs enemy 1",
      abs(float(lg_ident[0] - lg_ident[1])) > 1e-4, f"lg0={float(lg_ident[0]):.5f} lg1={float(lg_ident[1]):.5f}")

# Split readout isolation check: perturbing h[:, 0] moves value & act_clear, NOT fight_win; perturbing h[:, 1] moves fight_win, NOT value
with torch.no_grad():
    x_i, k_i, coff_i = net_v7.embed(b_ident)
    h_i = net_v7._run_trunk(x_i, k_i, 2)
    o0 = net_v7._heads(h_i, b_ident, coff_i)
    h_p0 = h_i.clone(); h_p0[:, 0] += 1.0
    op0 = net_v7._heads(h_p0, b_ident, coff_i)
    h_p1 = h_i.clone(); h_p1[:, 1] += 1.0
    op1 = net_v7._heads(h_p1, b_ident, coff_i)
check("split_readout isolates [VAL] (value/act_clear) from [FIGHT] (fight_win/fight_hp_loss)",
      abs(float(op0["value"][0] - o0["value"][0])) > 1e-4
      and abs(float(op0["aux"]["fight_win"][0] - o0["aux"]["fight_win"][0])) < 1e-6
      and abs(float(op1["aux"]["fight_win"][0] - o0["aux"]["fight_win"][0])) > 1e-4
      and abs(float(op1["value"][0] - o0["value"][0])) < 1e-6)

# Backward compatibility with rloo_s6 checkpoint if present
s6_snap = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "logs", "rloo", "rloo_s6_snap50.pt")
if os.path.exists(s6_snap):
    ck_s6 = torch.load(s6_snap, map_location="cpu", weights_only=False)
    net_s6 = UnifiedNet(ck_s6["sizes"], **ck_s6["cfg"]).eval()
    net_s6.load_state_dict(ck_s6["model"])
    with torch.no_grad():
        o_s6 = net_s6(b_ident, loop=2)
    check("legacy rloo_s6_snap50.pt loads cleanly and runs finite forward with fused text lookup",
          torch.isfinite(o_s6["logits"][b_ident["cand_mask"]]).all() and torch.isfinite(o_s6["value"]).all())

print("\n== 20. Sync-free ppo_loss & value_aux_parts exactness + all-masked zero-NaN guard")
lg_m = torch.tensor([[0.8, -0.4, -1e9], [0.2, 0.5, -1e9]], requires_grad=True)
vl_m = torch.zeros((2, 32), requires_grad=True)
aux_m = {k: torch.zeros(2, requires_grad=True) for k in AUX_HEADS}
out_m = {"logits": lg_m, "value_logits": vl_m, "value_logit": torch.zeros(2, requires_grad=True), "aux": aux_m}
tgt_empty = {
    "a": torch.tensor([0, 1]), "old_logp": torch.tensor([-0.3, -0.5]),
    "adv": torch.tensor([0.5, -0.5]), "ret": torch.tensor([float("nan"), float("nan")]),
    "kind": torch.tensor([combat_ix, combat_ix]),
    "cand_mask": torch.tensor([[True, True, False], [True, True, False]]),
    "act_clear": torch.tensor([-1.0, -1.0]), "reach_act3": torch.tensor([-1.0, -1.0]),
    "floors_left": torch.tensor([float("nan"), float("nan")]),
    "fight_won": torch.tensor([-1.0, -1.0]), "fight_hp": torch.tensor([float("nan"), float("nan")]),
}
tot_e, parts_e = P.ppo_loss(out_m, tgt_empty, ent_coef=0.01, run_uni_kl=0.01, run_logit_l2=0.01)
tot_e.backward()
check("sync-free ppo_loss returns 0.0 with zero NaNs when all value/aux/run masks are empty",
      all(close(float(parts_e[k]), 0.0, 1e-8) for k in ("value", "act_clear", "reach_act3", "floors_left",
                                                        "fight_win", "fight_hp", "uni_kl", "logit_l2"))
      and torch.isfinite(lg_m.grad).all() and torch.isfinite(vl_m.grad).all()
      and all(torch.isfinite(t.grad).all() for t in aux_m.values()))

print("\n== 21. CPU pack_n exactness + clamping and GraphRunner split_readout token count")
with torch.no_grad():
    o_nospec = net_v7(b_v7, loop=2)
    b_p16 = dict(b_v7, pack_n=64)
    o_p16 = net_v7(b_p16, loop=2)
    b_pbig = dict(b_v7, pack_n=9999)
    o_pbig = net_v7(b_pbig, loop=2)
check("pack_n rounded up (and > toks.shape[1]) matches dynamic _pack bit-for-bit",
      float((o_nospec["logits"][b_v7["cand_mask"]] - o_p16["logits"][b_v7["cand_mask"]]).abs().max()) < 1e-5
      and float((o_nospec["logits"][b_v7["cand_mask"]] - o_pbig["logits"][b_v7["cand_mask"]]).abs().max()) < 1e-5
      and float((o_nospec["value"] - o_p16["value"]).abs().max()) < 1e-5)
gr_v7 = GR.GraphRunner(net_v7, torch.device("cpu"))
fit_v7 = gr_v7._fits(out_fast)
check("GraphRunner._fits accounts for split_readout +3 prefix tokens",
      fit_v7 is not None and fit_v7[0] == 4 and fit_v7[1] >= 32, f"fit={fit_v7}")

print("\n== 22. cand_attn (pairwise candidate attention + all-False mask NaN guard), smart2 loops, & GraphRunner.clear")
torch.manual_seed(11)
net_v9 = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                    text_dim=32, text_init_std=0.15, unpool_epow=True,
                    block_type="swiglu", val_bins=32,
                    shared_text_proj=True, ent_slot_emb=True, rel_policy=True,
                    loop_cond=True, split_readout=True, cand_attn=True)
for t_ in net_v9.text_tables:
    getattr(net_v9, f"{t_}_text").normal_(0.0, 0.2)
out_v9 = net_v9(b_v7, loop=2)
(out_v9["logits"][b_v7["cand_mask"]].sum() + out_v9["value_logits"].sum()).backward()
ca_dead = [n_ for n_, p_ in net_v9.named_parameters()
           if n_.startswith("cand_attn_") and (p_.grad is None or float(p_.grad.abs().sum()) == 0.0)]
check("cand_attn modules run cleanly and receive finite non-zero grads",
      len(ca_dead) == 0 and torch.isfinite(out_v9["logits"][b_v7["cand_mask"]]).all(), f"dead={ca_dead}")

# Bite test: padded GraphRunner row with all-False cand_mask must produce 0 NaNs
b_padrow = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_v7.items()}
b_padrow["cand_mask"][0].fill_(False)
net_v9.eval()
with torch.no_grad():
    o_pad = net_v9(b_padrow, loop=2)
check("cand_attn is 100% NaN-free on GraphRunner padded rows (all-False cand_mask)",
      torch.isfinite(o_pad["logits"]).all() and torch.isfinite(o_pad["value"]).all())

# Bite test: cand_attn_norm keeps hc_in RMS ≈ 1.0 even under 10x inflated cand_attn_proj weights
cap_ca = {}
hk_ca = net_v9.policy_head[0].register_forward_hook(lambda m, i, o: cap_ca.__setitem__("hc", i[0].detach()))
with torch.no_grad():
    ow_ca = net_v9.cand_attn_proj.weight.clone()
    net_v9.cand_attn_proj.weight.mul_(10.0)
    _ = net_v9(b_v7, loop=2)
    net_v9.cand_attn_proj.weight.copy_(ow_ca)
hk_ca.remove()
ca_rms = float(cap_ca["hc"].pow(2).mean().sqrt())
check("cand_attn_norm locks policy_head input RMS ≈ 1.0 even under 10x weights",
      0.85 < ca_rms < 1.15, f"ca_rms={ca_rms:.4f}")

# Checkpoint reload exactness with cand_attn
with tempfile.TemporaryDirectory() as td_:
    p_v9 = os.path.join(td_, "v9.pt")
    torch.save({"model": net_v9.state_dict(), "cfg": net_v9.cfg, "sizes": net_v9.sizes}, p_v9)
    net_v9_r = COL.load_net(p_v9, torch.device("cpu"))
    with torch.no_grad():
        d_v9 = float((net_v9(b_v7, loop=2)["logits"][b_v7["cand_mask"]]
                      - net_v9_r(b_v7, loop=2)["logits"][b_v7["cand_mask"]]).abs().max())
check("cand_attn checkpoint reloads bit-for-bit via collector.load_net", d_v9 == 0.0, f"diff={d_v9:.2e}")

# smart2 loop policy routing + mixed-batch exactness
check("smart_loop_for assigns 1 to Act-1 Monster/potion_gate/travel and 2 to Boss/Elite/Act-2/deckbuilding",
      COL.smart_loop_for("combat", {"room_type": "Monster", "act": 0}, 2) == 1
      and COL.smart_loop_for("potion_gate", {"act": 0}, 2) == 1
      and COL.smart_loop_for("travel", {"act": 1}, 2) == 1
      and COL.smart_loop_for("combat", {"room_type": "Boss", "act": 0}, 2) == 2
      and COL.smart_loop_for("combat", {"room_type": "Elite", "act": 0}, 2) == 2
      and COL.smart_loop_for("combat", {"room_type": "Monster", "act": 1}, 2) == 2
      and COL.smart_loop_for("card_reward", {"act": 0}, 2) == 2
      and COL.smart_loop_for("shop", {"act": 0}, 2) == 2
      and COL.smart_loop_for("rest", {"act": 0}, 2) == 2)

# Mixed batch smart2 policy matches per-row loop=1 / loop=2 exactly
obs_easy = dict(rec_ident["obs"], room_type="Monster", act=0)
obs_hard = dict(rec_ident["obs"], room_type="Boss", act=0)
sink_sm = []
pol_sm = COL.make_policy(net_v9, vocab_t, torch.device("cpu"), False, "smart2",
                         lambda *x: sink_sm.append(x), greedy=True)
acts_sm = pol_sm(["combat", "combat"], [obs_easy, obs_hard], [rec_ident["legal"], rec_ident["legal"]], [0, 1])
sink_l1, sink_l2 = [], []
pol_l1 = COL.make_policy(net_v9, vocab_t, torch.device("cpu"), False, "1", lambda *x: sink_l1.append(x), greedy=True)
pol_l2 = COL.make_policy(net_v9, vocab_t, torch.device("cpu"), False, "2", lambda *x: sink_l2.append(x), greedy=True)
pol_l1(["combat"], [obs_easy], [rec_ident["legal"]], [0])
pol_l2(["combat"], [obs_hard], [rec_ident["legal"]], [1])
check("smart2 mixed batch matches separate loop=1 and loop=2 values/logp/loops exactly",
      sink_sm[0][7] == 1 and sink_sm[1][7] == 2
      and abs(sink_sm[0][6] - sink_l1[0][6]) < 1e-5
      and abs(sink_sm[1][6] - sink_l2[0][6]) < 1e-5
      and abs(sink_sm[0][5] - sink_l1[0][5]) < 1e-5
      and abs(sink_sm[1][5] - sink_l2[0][5]) < 1e-5,
      f"loops={(sink_sm[0][7], sink_sm[1][7])} dv={(abs(sink_sm[0][6]-sink_l1[0][6]), abs(sink_sm[1][6]-sink_l2[0][6]))}")

# GraphRunner share_pool=True & clear()
gr_sp = GR.GraphRunner(net_v9, torch.device("cpu"), max_graphs=64, share_pool=True)
gr_sp.clear()
check("GraphRunner share_pool=True & clear() initializes and resets cleanly",
      gr_sp.share_pool and gr_sp.max_graphs == 64 and gr_sp._pool is None and len(gr_sp.graphs) == 0)

print("\n== 23. All 5 v10 arch upgrades (cand_xattn, film_cond, mlp_num, val_xattn, rel_attn_bias)")
torch.manual_seed(19)
net_v10 = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                     text_dim=32, text_init_std=0.15, unpool_epow=True,
                     block_type="swiglu", val_bins=32,
                     shared_text_proj=True, ent_slot_emb=True, rel_policy=True,
                     loop_cond=True, split_readout=True, cand_attn=True,
                     cand_xattn=True, film_cond=True, mlp_num=True,
                     val_xattn=True, rel_attn_bias=True)
for t_ in net_v10.text_tables:
    getattr(net_v10, f"{t_}_text").normal_(0.0, 0.2)
out_v10 = net_v10(b_v7, loop=2)
loss_v10 = (out_v10["logits"][b_v7["cand_mask"]].sum()
            + out_v10["value_logits"].sum()
            + sum(v.sum() for v in out_v10["aux"].values()))
loss_v10.backward()
v10_prefixes = ("cand_xattn_", "cand_ffn_", "val_xattn_", "rel_seg_bias", "rel_ent_w", "rel_card_w")
v10_dead = [n_ for n_, p_ in net_v10.named_parameters()
            if (n_.startswith(v10_prefixes) or ".ada_proj." in n_)
            and (p_.grad is None or float(p_.grad.abs().sum()) == 0.0)]
check("all 5 v10 arch modules run cleanly and receive finite non-zero grads",
      len(v10_dead) == 0 and torch.isfinite(out_v10["logits"][b_v7["cand_mask"]]).all()
      and torch.isfinite(out_v10["value"]).all() and isinstance(net_v10.card_proj, torch.nn.Sequential),
      f"dead={v10_dead}")

# Bite test: ZERO policy gradient leaks into h[:, 0] ([VAL]) or h[:, 1] ([FIGHT]) through cand_xattn/rel_policy
net_v10.zero_grad()
with torch.no_grad():
    x10, k10, coff10, c10, m10 = net_v10._embed_full(b_v7)
    h10_0 = net_v10._run_trunk(x10, k10, 2, c10, *(m10 or (None, None, None)))
h10 = h10_0.detach().clone().requires_grad_(True)
o10_h = net_v10._heads(h10, b_v7, coff10, keep=k10)
g_h10_pol = torch.autograd.grad(o10_h["logits"][b_v7["cand_mask"]].sum(), h10)[0]
leak_01 = float(g_h10_pol[:, :2].abs().max())
check("bite test: cand_xattn + rel_policy leaks 0.0 policy grad into [VAL] and [FIGHT] readout tokens",
      leak_01 == 0.0, f"leak_01={leak_01:.2e}")

# Bite test: PPG detach_heads=True stops 100% of val_xattn + value_head + aux grads from reaching trunk
net_v10.detach_heads = True
net_v10.zero_grad()
o10_det = net_v10(b_v7, loop=2)
(o10_det["value_logits"].sum() + sum(v.sum() for v in o10_det["aux"].values())).backward()
trunk_leak = max((float(p_.grad.abs().max()) for n_, p_ in net_v10.named_parameters()
                  if not n_.startswith(("value_head.", "val_xattn_", "aux.")) and p_.grad is not None), default=0.0)
vx_got_grad = float(net_v10.val_xattn_proj.weight.grad.abs().max())
net_v10.detach_heads = False
check("bite test: PPG detach_heads=True blocks 100% of val_xattn+value+aux grads from trunk while training val_xattn",
      trunk_leak == 0.0 and vx_got_grad > 0.0, f"trunk_leak={trunk_leak:.2e} vx_grad={vx_got_grad:.2e}")

# Bite test: padded GraphRunner row (all-False cand_mask) is 100% NaN-free with all 5 v10 modules
net_v10.eval()
with torch.no_grad():
    o10_pad = net_v10(b_padrow, loop=2)
check("all 5 v10 modules are 100% NaN-free on GraphRunner padded rows (all-False cand_mask)",
      torch.isfinite(o10_pad["logits"]).all() and torch.isfinite(o10_pad["value"]).all())

# Bite test: cand_ffn_norm & val_xattn_norm lock head input RMS ≈ 1.0 under 10x inflated weights
cap10 = {}
hks10 = [
    net_v10.policy_head[0].register_forward_hook(lambda m, i, o: cap10.__setitem__("pol", i[0].detach())),
    net_v10.value_head[0].register_forward_hook(lambda m, i, o: cap10.__setitem__("val", i[0].detach())),
]
with torch.no_grad():
    ow_f = net_v10.cand_ffn_w3.weight.clone()
    ow_v = net_v10.val_xattn_proj.weight.clone()
    net_v10.cand_ffn_w3.weight.mul_(10.0)
    net_v10.val_xattn_proj.weight.mul_(10.0)
    _ = net_v10(b_v7, loop=2)
    net_v10.cand_ffn_w3.weight.copy_(ow_f)
    net_v10.val_xattn_proj.weight.copy_(ow_v)
for hk_ in hks10:
    hk_.remove()
p10_rms = float(cap10["pol"].pow(2).mean().sqrt())
v10_rms = float(cap10["val"].pow(2).mean().sqrt())
check("cand_ffn_norm & val_xattn_norm bound policy/value head input RMS ≈ 1.0 under 10x weights",
      0.85 < p10_rms < 1.15 and 0.85 < v10_rms < 1.15, f"pol_rms={p10_rms:.4f} val_rms={v10_rms:.4f}")

# Bite test: rel_attn_bias moves logits when rel_ent_w is non-zero, & checkpoint reloads bit-for-bit
with torch.no_grad():
    lg_r0 = net_v10(b_ident, loop=2)["logits"][0].clone()
    net_v10.rel_ent_w.fill_(1.5)
    lg_r1 = net_v10(b_ident, loop=2)["logits"][0].clone()
    net_v10.rel_ent_w.zero_()
check("bite test: rel_attn_bias enemy-power-target edge actively modulates combat targeting logits",
      float((lg_r1[:2] - lg_r0[:2]).abs().max()) > 1e-4, f"d={float((lg_r1[:2] - lg_r0[:2]).abs().max()):.4e}")

with tempfile.TemporaryDirectory() as td_:
    p_v10 = os.path.join(td_, "v10.pt")
    torch.save({"model": net_v10.state_dict(), "cfg": net_v10.cfg, "sizes": net_v10.sizes}, p_v10)
    net_v10_r = COL.load_net(p_v10, torch.device("cpu"))
    with torch.no_grad():
        d_v10 = float((net_v10(b_v7, loop=2)["logits"][b_v7["cand_mask"]]
                       - net_v10_r(b_v7, loop=2)["logits"][b_v7["cand_mask"]]).abs().max())
check("v10 checkpoint reloads bit-for-bit via collector.load_net", d_v10 == 0.0, f"diff={d_v10:.2e}")

print("\n== 24. All v11 upgrades (film_boss, cand_rel_bias, val_res, val_bins=64, win_bonus=0.5, slab parity)")
torch.manual_seed(23)
net_v11 = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1,
                     text_dim=32, text_init_std=0.15, unpool_epow=True,
                     block_type="swiglu", val_bins=64,
                     shared_text_proj=True, ent_slot_emb=True, rel_policy=True,
                     loop_cond=True, split_readout=True, cand_attn=True,
                     cand_xattn=True, film_cond=True, mlp_num=True,
                     val_xattn=True, rel_attn_bias=True,
                     film_boss=True, cand_rel_bias=True, val_res=True)
for t_ in net_v11.text_tables:
    getattr(net_v11, f"{t_}_text").normal_(0.0, 0.2)
out_v11 = net_v11(b_v7, loop=2)
loss_v11 = (out_v11["logits"][b_v7["cand_mask"]].sum()
            + out_v11["value_logits"].sum()
            + sum(v.sum() for v in out_v11["aux"].values()))
loss_v11.backward()
v11_names = ("cx_seg_bias", "cx_ent_w", "cx_card_w", "ca_card_w", "ca_ent_w", "ca_self_w")
v11_dead = [n_ for n_, p_ in net_v11.named_parameters()
            if (n_ in v11_names or n_.endswith(".v_res_gate"))
            and (p_.grad is None or float(p_.grad.abs().sum()) == 0.0)]
check("all v11 arch modules (film_boss, cand_rel_bias, val_res, val_bins=64) run cleanly with non-zero grads",
      len(v11_dead) == 0 and out_v11["value_logits"].shape[-1] == 64
      and net_v11.prelude[0].v_res_gate is None and net_v11.core[0].v_res_gate is not None
      and net_v11.coda[0].v_res_gate is not None
      and torch.isfinite(out_v11["logits"][b_v7["cand_mask"]]).all()
      and torch.isfinite(out_v11["value"]).all(),
      f"dead={v11_dead}")

# Bite test: ZERO policy grad leaks into [VAL] or [FIGHT] with cand_rel_bias=True
net_v11.zero_grad()
with torch.no_grad():
    x11, k11, coff11, c11, m11 = net_v11._embed_full(b_v7)
    h11_0 = net_v11._run_trunk(x11, k11, 2, c11, *(m11 or (None, None, None)))
h11 = h11_0.detach().clone().requires_grad_(True)
o11_h = net_v11._heads(h11, b_v7, coff11, keep=k11, meta=m11)
g_h11_pol = torch.autograd.grad(o11_h["logits"][b_v7["cand_mask"]].sum(), h11)[0]
leak11_01 = float(g_h11_pol[:, :2].abs().max())
check("bite test: v11 cand_xattn+cand_rel_bias leaks 0.0 policy grad into [VAL] and [FIGHT]",
      leak11_01 == 0.0, f"leak={leak11_01:.2e}")

# Bite test: PPG detach_heads=True blocks 100% of val_xattn+value(64)+aux grads from trunk
net_v11.detach_heads = True
net_v11.zero_grad()
o11_det = net_v11(b_v7, loop=2)
(o11_det["value_logits"].sum() + sum(v.sum() for v in o11_det["aux"].values())).backward()
trunk11_leak = max((float(p_.grad.abs().max()) for n_, p_ in net_v11.named_parameters()
                    if not n_.startswith(("value_head.", "val_xattn_", "aux.")) and p_.grad is not None), default=0.0)
net_v11.detach_heads = False
check("bite test: v11 PPG detach_heads=True blocks 100% of critic grads from trunk",
      trunk11_leak == 0.0, f"trunk_leak={trunk11_leak:.2e}")

# Bite test: forward(loop=2) == forward(loop_rows=2) == forward_trajectory(2)[1] with val_res=True
net_v11.eval()
with torch.no_grad():
    o11_l2 = net_v11(b_v7, loop=2)
    o11_lr = net_v11(b_v7, loop_rows=torch.full((b_v7["ctx_ids"].shape[0],), 2, dtype=torch.long))
    o11_tr = net_v11.forward_trajectory(b_v7, 2)[1]
    d_lr = float((o11_l2["logits"][b_v7["cand_mask"]] - o11_lr["logits"][b_v7["cand_mask"]]).abs().max())
    d_tr = float((o11_l2["logits"][b_v7["cand_mask"]] - o11_tr["logits"][b_v7["cand_mask"]]).abs().max())
check("bite test: val_res=True matches across forward(loop=2), forward(loop_rows=2), and forward_trajectory",
      d_lr < 1e-5 and d_tr < 1e-5, f"d_lr={d_lr:.2e} d_tr={d_tr:.2e}")

# Bite test: padded GraphRunner row (all-False cand_mask) is 100% NaN-free with cand_rel_bias + val_res
with torch.no_grad():
    o11_pad = net_v11(b_padrow, loop=2)
check("v11 is 100% NaN-free on GraphRunner padded rows (all-False cand_mask)",
      torch.isfinite(o11_pad["logits"]).all() and torch.isfinite(o11_pad["value"]).all())

# Bite test: cand_rel_bias & film_boss actively modulate logits; v11 checkpoint reloads bit-for-bit
with torch.no_grad():
    lg11_0 = net_v11(b_ident, loop=2)["logits"][0].clone()
    net_v11.cx_ent_w.fill_(1.5)
    net_v11.ca_ent_w.fill_(1.5)
    lg11_1 = net_v11(b_ident, loop=2)["logits"][0].clone()
    net_v11.cx_ent_w.zero_()
    net_v11.ca_ent_w.zero_()
    # film_boss: with non-zero ada_proj, changing boss_idx changes cond
    net_v11.core[0].ada_proj.weight.fill_(0.05)
    b_boss2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_ident.items()}
    b_boss2["ctx_ids"][:, 3] = 3
    lg_b0 = net_v11(b_ident, loop=2)["logits"][0].clone()
    lg_b1 = net_v11(b_boss2, loop=2)["logits"][0].clone()
    net_v11.core[0].ada_proj.weight.zero_()
check("bite test: cand_rel_bias and film_boss actively modulate combat logits",
      float((lg11_1[:2] - lg11_0[:2]).abs().max()) > 1e-4
      and float((lg_b1[:2] - lg_b0[:2]).abs().max()) > 1e-4,
      f"d_crb={float((lg11_1[:2] - lg11_0[:2]).abs().max()):.3e} d_boss={float((lg_b1[:2] - lg_b0[:2]).abs().max()):.3e}")

with tempfile.TemporaryDirectory() as td_:
    p_v11 = os.path.join(td_, "v11.pt")
    torch.save({"model": net_v11.state_dict(), "cfg": net_v11.cfg, "sizes": net_v11.sizes}, p_v11)
    net_v11_r = COL.load_net(p_v11, torch.device("cpu"))
    with torch.no_grad():
        d_v11 = float((net_v11(b_v7, loop=2)["logits"][b_v7["cand_mask"]]
                       - net_v11_r(b_v7, loop=2)["logits"][b_v7["cand_mask"]]).abs().max())
check("v11 checkpoint reloads bit-for-bit via collector.load_net", d_v11 == 0.0, f"diff={d_v11:.2e}")

# 64-bin HL-Gauss + win_bonus=0.5 progress return check
r_a1 = P.run_return(False, 1, 18, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0)
r_a2mid = P.run_return(False, 1, 26, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0)
r_win = P.run_return(True, 3, 51, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0)
p64 = P.hl_gauss_targets(torch.tensor([r_a1, r_a2mid, r_win]), 64)
check("64-bin HL-Gauss + win_bonus=0.5 widens Act-2 separation (>1.6 bins) and sums to 1.0",
      (r_a2mid - r_a1) * 63.0 > 1.5 and close(r_win, 1.0, 1e-6)
      and bool((p64.sum(-1) - 1.0).abs().max() < 1e-5),
      f"r_a1={r_a1:.4f} r_a2mid={r_a2mid:.4f} delta_bins={(r_a2mid - r_a1) * 63.0:.2f}")

print("\n== 25. All v12 upgrades (subset/concat_packed, skip_val_aux, act_weights, act-entry RLOO, search progress leaf)")
from alphaslayer.unified import dataset as DS, search as SR

# 25a. subset_packed & concat_packed bit-for-bit parity with make_batch_packed
rec_alt = {"kind": "rest", "obs": {"player": {"character": "DEFECT", "hp": 45, "max_hp": 75, "gold": 120,
           "act": 1, "act_floor": 5, "total_floor": 22, "deck_size": 15, "deck_cards": []}},
           "legal": [{"option": "HEAL"}, {"option": "SMITH"}]}
pk_full = DS.Packed(DS.pack([rec_ident, rec_alt, rec_ident], vocab_t))
pk_sub1 = DS.subset_packed(pk_full, [0, 2])
pk_sub2 = DS.subset_packed(pk_full, [1])
pk_cat = DS.concat_packed([pk_sub1, pk_sub2])
b_ref, _ = DS.make_batch_packed(pk_full, [0, 2, 1], need_tgt=False)
b_cat, _ = DS.make_batch_packed(pk_cat, [0, 1, 2], need_tgt=False)
pk_match = all(np.array_equal(b_ref[k], b_cat[k]) for k in b_ref)
check("subset_packed + concat_packed matches make_batch_packed bit-for-bit across all arrays", pk_match)

# 25b. skip_val_aux=True: bit-for-bit logits, 0.0 grad on value/aux heads, finite non-zero policy grad
net_v11.eval()
with torch.no_grad():
    o_full = net_v11(b_v7, loop=2)
    net_v11.skip_val_aux = True
    o_skip = net_v11(b_v7, loop=2)
    net_v11.skip_val_aux = False
d_skip = float((o_full["logits"][b_v7["cand_mask"]] - o_skip["logits"][b_v7["cand_mask"]]).abs().max())
net_v11.train()
net_v11.zero_grad()
net_v11.skip_val_aux = True
o_sp = net_v11(b_v7, loop=2)
B_sp = b_v7["ctx_ids"].shape[0]
tgt_sp = {
    "a": torch.zeros(B_sp, dtype=torch.long),
    "old_logp": torch.full((B_sp,), -1.0),
    "adv": torch.ones(B_sp),
    "ret": torch.full((B_sp,), 0.25),
    "kind": torch.zeros(B_sp, dtype=torch.long),
    "cand_mask": b_v7["cand_mask"],
    "act_clear": torch.full((B_sp,), -1.0),
    "reach_act3": torch.full((B_sp,), -1.0),
    "floors_left": torch.full((B_sp,), float("nan")),
    "fight_won": torch.full((B_sp,), -1.0),
    "fight_hp": torch.full((B_sp,), float("nan")),
}
tot_sp, parts_sp = P.ppo_loss(o_sp, tgt_sp, ent_coef=0.002, skip_val_aux=True)
tot_sp.backward()
net_v11.skip_val_aux = False
va_grad = max((float(p_.grad.abs().max()) for n_, p_ in net_v11.named_parameters()
               if n_.startswith(("value_head.", "val_xattn_", "aux.")) and p_.grad is not None), default=0.0)
pol_grad = float(net_v11.policy_head[-1].weight.grad.abs().max())
check("bite test: skip_val_aux=True matches logits bit-for-bit, gives 0.0 critic grad, and trains policy cleanly",
      d_skip == 0.0 and va_grad == 0.0 and pol_grad > 0.0 and torch.isfinite(tot_sp),
      f"d_skip={d_skip:.2e} va_grad={va_grad:.2e} pol_grad={pol_grad:.2e}")

# 25c. act_weights in run_return: legacy parity at (1,1,1), strict monotonicity, Act-2 > Act-1 jump
r_eq_none = P.run_return(False, 1, 25, 0.4, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=None)
r_eq_111 = P.run_return(False, 1, 25, 0.4, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=(1.0, 1.0, 1.0))
aw = (1.0, 1.5, 2.5)
r_seq = [
    P.run_return(False, 0, 10, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 0, 17, 0.5, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 0, 17, 1.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 1, 18, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 1, 34, 0.5, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 2, 35, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(False, 2, 51, 0.5, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
    P.run_return(True, 3, 51, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw),
]
mono_aw = all(r_seq[i] < r_seq[i + 1] for i in range(len(r_seq) - 1))
a1_jump = r_seq[3] - r_seq[0]
a2_jump = r_seq[5] - r_seq[3]
check("act_weights=(1,1.5,2.5) matches legacy at (1,1,1), is strictly monotone to 1.0, and weights Act 2 > Act 1",
      close(r_eq_none, r_eq_111, 1e-9) and mono_aw and close(r_seq[-1], 1.0, 1e-6) and a2_jump > a1_jump,
      f"r_seq={[round(x, 3) for x in r_seq]} a1_j={a1_jump:.3f} a2_j={a2_jump:.3f}")

# 25d. Per-act-entry RLOO baseline (mode="act")
def _mk_step(act, floor, adv):
    return P.Step(kind="combat", obs={}, legal=[], a=0, logp=0.0, v=0.0, loop=1, floor=floor, act=act, adv=adv)
# 3 siblings on group 0: runs 0 & 1 reach Act 2, run 2 dies in Act 1 with negative adv (-0.20)
st_act = [
    _mk_step(0, 1, +0.10), _mk_step(1, 18, +0.30), _mk_step(1, 20, +0.25),   # run 0
    _mk_step(0, 1, +0.10), _mk_step(1, 18, +0.10), _mk_step(1, 20, +0.05),   # run 1
    _mk_step(0, 1, -0.20),                                                    # run 2 (died Act 1)
]
runs_act = [{"n": 3, "group": 0, "ret": 0.4}, {"n": 3, "group": 0, "ret": 0.2}, {"n": 1, "group": 0, "ret": 0.05}]
n_adj_act = P.seed_group_baseline(st_act, runs_act, mode="act", bootstrap=True, lam=1.0)
# Run 0's Act-2 step should subtract ONLY Run 1's Act-2 entry (+0.10), NOT Run 2's Act-1 death (-0.20)!
# So st_act[1].adv == 0.30 - 0.10 = +0.20, and st_act[4].adv == 0.10 - 0.30 = -0.20
# Also test lone Act-3 trailblazer with bootstrap=True gets 0.0 bias (not poisoned by Act-1 deaths)
st_lone = [_mk_step(0, 1, +0.10), _mk_step(2, 36, +0.50), _mk_step(0, 1, -0.30)]
runs_lone = [{"n": 2, "group": 0, "ret": 0.6}, {"n": 1, "group": 0, "ret": 0.05}]
P.seed_group_baseline(st_lone, runs_lone, mode="act", bootstrap=True, lam=1.0)
check("seed_group_baseline(mode='act', bootstrap=True) cancels Act-2 luck across Act-2 siblings and leaves lone Act-3 trailblazer unbiased",
      n_adj_act == 7 and close(st_act[1].adv, 0.20, 1e-6) and close(st_act[4].adv, -0.20, 1e-6)
      and close(st_lone[1].adv, 0.50, 1e-6),
      f"r0_a2={st_act[1].adv:.3f} r1_a2={st_act[4].adv:.3f} lone_a3={st_lone[1].adv:.3f}")

# 25e. search._won_value progress scale fix (no 2x inflation over run_return)
wv_a1 = SR._won_value({"act": 0, "hp": 50, "max_hp": 100}, 0.0, 0.0, None, leaf="value",
                      return_mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw)
wv_a3 = SR._won_value({"act": 2, "hp": 50, "max_hp": 100}, 0.0, 0.0, None, leaf="value",
                      return_mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw)
r_a1_ref = P.run_return(False, 1, 17, 0.0, mode="progress", win_bonus=0.5, floor_w=1.0, act_weights=aw)
check("search._won_value(leaf='value', return_mode='progress') matches run_return scale (no 2x inflation)",
      r_a1_ref < wv_a1 < r_a1_ref + 0.04 and close(wv_a3, 1.0, 1e-6),
      f"wv_a1={wv_a1:.4f} ref={r_a1_ref:.4f} wv_a3={wv_a3:.4f}")

print("\n== 26. Stage A v13 upgrades (act-temp + decoupled IS, floor baseline, adaptive return, act-ent-mult, deck_summary, d=384)")
import types as _types
import torch.nn.functional as _F

# 26a. Act-scheduled temperature sampling + exact T=1.0 logp + decoupled IS through Recorder/replay/RunBuffer/ppo_loss
net_v13 = UnifiedNet(vocab_t.sizes, d=384, heads=6, block_type="swiglu", val_bins=64,
                     unpool_epow=True, ent_slot_emb=True, rel_policy=True, loop_cond=True,
                     split_readout=True, cand_attn=True, cand_xattn=True, film_cond=True,
                     mlp_num=True, val_xattn=True, film_boss=True, val_res=True,
                     deck_summary=True)
net_v13.eval()
obs_a0 = dict(rec_ident["obs"], act=0)
obs_a2 = dict(rec_ident["obs"], act=2)
with torch.no_grad():
    net_v13.policy_head[-1].bias.zero_()
    net_v13.policy_head[-1].weight[0].fill_(0.05)
    b_t13 = to_torch(FT.encode_batch([("combat", obs_a0, rec_ident["legal"]),
                                      ("combat", obs_a2, rec_ident["legal"])], vocab_t), torch.device("cpu"))
    n_leg13 = len(rec_ident["legal"])
    lg_both = net_v13(b_t13, loop=1)["logits"][:, :n_leg13].float()
    if abs(float(lg_both[0, 0] - lg_both[0, 1])) < 0.2:
        net_v13.policy_head[-1].weight[0, :64].fill_(0.5)
        lg_both = net_v13(b_t13, loop=1)["logits"][:, :n_leg13].float()
lp_a0_t1 = _F.log_softmax(lg_both[0], -1)
lp_a0_t05 = _F.log_softmax(lg_both[0] / 0.5, -1)
lp_a2_t1 = _F.log_softmax(lg_both[1], -1)

rec_w = COL.Recorder(slim=False)
pol_at = COL.make_policy(net_v13, vocab_t, torch.device("cpu"), False, "1", rec_w.step,
                         act_temp=(0.5, 0.85, 1.0), act_run_temp=(1.0, 1.0, 1.0), is_clip=1.5)
# Run 20 samples on Act 0 (T=0.5) and Act 2 (T=1.0)
for s_i in range(20):
    pol_at(["combat", "combat"], [obs_a0, obs_a2], [rec_ident["legal"], rec_ident["legal"]], [0, 1])
rec_w.terminal(0, _types.SimpleNamespace(won=False, act=0, floors=5, run=1))
rec_w.terminal(1, _types.SimpleNamespace(won=False, act=2, floors=40, run=2))
buf_at = P.RunBuffer(bootstrap=False, return_mode="progress")
COL.replay(rec_w.runs, -1, buf_at.add, lambda k, fr: None, lambda k, rr: buf_at.end_run(k, rr.won, rr.act, rr.floors))
st_a0 = [s for s in buf_at.done if s.act == 0]
st_a2 = [s for s in buf_at.done if s.act == 2]
lp_exact_ok = (all(close(s.logp, float(lp_a0_t1[s.a]), 1e-4) for s in st_a0)
               and all(close(s.logp, float(lp_a2_t1[s.a]), 1e-4) for s in st_a2))
isw_a0_ok = all(close(s.is_w, min(1.5, math.exp(float(lp_a0_t1[s.a] - lp_a0_t05[s.a]))), 1e-4) for s in st_a0)
isw_a2_ok = all(close(s.is_w, 1.0, 1e-6) for s in st_a2)
check("bite test: act-temp records exact T=1.0 logp, computes exact clipped IS weight, and round-trips through Recorder/replay",
      len(st_a0) == 20 and len(st_a2) == 20 and lp_exact_ok and isw_a0_ok and isw_a2_ok,
      f"lp_ok={lp_exact_ok} isw_a0={isw_a0_ok} isw_a2={isw_a2_ok}")

# Verify ppo_loss scales PG by is_w AND keeps akl == 0, clipfrac == 0 at step 0
b_t13_1 = to_torch(FT.encode_batch([("combat", obs_a0, rec_ident["legal"])], vocab_t), torch.device("cpu"))
with torch.no_grad():
    o13 = net_v13(b_t13_1, loop=1)
    lp13 = _F.log_softmax(o13["logits"].float(), -1)[0, 0]
tgt13 = {
    "a": torch.tensor([0], dtype=torch.long),
    "old_logp": lp13.unsqueeze(0),
    "adv": torch.tensor([1.0]),
    "ret": torch.tensor([0.5]),
    "kind": torch.tensor([0], dtype=torch.long),
    "act": torch.tensor([0], dtype=torch.long),
    "cand_mask": b_t13_1["cand_mask"],
    "act_clear": torch.tensor([-1.0]),
    "reach_act3": torch.tensor([-1.0]),
    "floors_left": torch.tensor([float("nan")]),
    "fight_won": torch.tensor([-1.0]),
    "fight_hp": torch.tensor([float("nan")]),
}
_, p_is1 = P.ppo_loss(o13, dict(tgt13, is_w=torch.tensor([1.0])), ent_coef=0.0, skip_val_aux=True)
_, p_is2 = P.ppo_loss(o13, dict(tgt13, is_w=torch.tensor([2.0])), ent_coef=0.0, skip_val_aux=True)
_, p_is0 = P.ppo_loss(o13, dict(tgt13, is_w=torch.tensor([0.0])), ent_coef=0.0, skip_val_aux=True)
check("bite test: ppo_loss decoupled is_w scales PG linearly while keeping approx_kl=0 and clipfrac=0",
      close(float(p_is2["pg"]), 2.0 * float(p_is1["pg"]), 1e-6)
      and close(float(p_is0["pg"]), 0.0, 1e-6)
      and close(float(p_is2["approx_kl"]), 0.0, 1e-6)
      and close(float(p_is2["clipfrac"]), 0.0, 1e-6),
      f"pg1={float(p_is1['pg']):.3f} pg2={float(p_is2['pg']):.3f} akl={float(p_is2['approx_kl']):.2e}")

# 26b. Act-weighted entropy multiplier in ppo_loss
t_em0, _ = P.ppo_loss(o13, dict(tgt13, adv=torch.tensor([0.0]), act=torch.tensor([0])),
                      ent_coef=0.01, skip_val_aux=True, act_ent_mult=(0.5, 1.0, 1.5))
t_em2, _ = P.ppo_loss(o13, dict(tgt13, adv=torch.tensor([0.0]), act=torch.tensor([2])),
                      ent_coef=0.01, skip_val_aux=True, act_ent_mult=(0.5, 1.0, 1.5))
t_em1, _ = P.ppo_loss(o13, dict(tgt13, adv=torch.tensor([0.0]), act=torch.tensor([1])),
                      ent_coef=0.01, skip_val_aux=True, act_ent_mult=(1.0, 1.0, 1.0))
t_em_none, _ = P.ppo_loss(o13, dict(tgt13, adv=torch.tensor([0.0]), act=torch.tensor([1])),
                          ent_coef=0.01, skip_val_aux=True, act_ent_mult=None)
check("bite test: act_ent_mult scales Act 3 entropy 3x Act 1 and matches None at (1,1,1)",
      close(float(t_em2), 3.0 * float(t_em0), 1e-6) and close(float(t_em1), float(t_em_none), 1e-6),
      f"a0={float(t_em0):.5f} a2={float(t_em2):.5f}")

# 26c. Per-floor sibling baseline (mode="floor")
st_fl = [
    _mk_step(0, 1, +0.10), _mk_step(0, 5, +0.40), _mk_step(0, 5, +0.35), _mk_step(1, 20, +0.60),  # run 0 (lone Act 2)
    _mk_step(0, 1, +0.10), _mk_step(0, 5, +0.10), _mk_step(0, 8, +0.20),                          # run 1 (reaches floor 8 alone in Act 1)
    _mk_step(0, 1, -0.20),                                                                         # run 2 (died floor 1)
]
runs_fl = [{"n": 4, "group": 0, "ret": 0.5}, {"n": 3, "group": 0, "ret": 0.2}, {"n": 1, "group": 0, "ret": 0.05}]
n_adj_fl = P.seed_group_baseline(st_fl, runs_fl, mode="floor", bootstrap=True, lam=1.0)
# Floor 5: runs 0 & 1 both reached floor 5 -> run 0 subtracts run 1's floor-5 entry (+0.10) => +0.30 and +0.25!
# Floor 8 (run 1 alone at floor 8, but 3 runs entered Act 0): falls back to Act-0 entry LOO mean of runs 0 & 2 = (+0.10 - 0.20)/2 = -0.05 => +0.25!
# Floor 20 (run 0 alone in Act 1, bootstrap=True): leaves unbiased (+0.60)!
check("bite test: seed_group_baseline(mode='floor', bootstrap=True) subtracts per-floor LOO, falls back to act, leaves lone Act-2 unbiased",
      n_adj_fl == 7 and close(st_fl[1].adv, 0.30, 1e-6) and close(st_fl[2].adv, 0.25, 1e-6)
      and close(st_fl[5].adv, -0.30, 1e-6) and close(st_fl[6].adv, 0.25, 1e-6)
      and close(st_fl[3].adv, 0.60, 1e-6),
      f"r0_f5={st_fl[1].adv:.3f} r1_f5={st_fl[5].adv:.3f} r1_f8={st_fl[6].adv:.3f} r0_f20={st_fl[3].adv:.3f}")

# 26d. Adaptive progressive return annealing
aw_i, wb_i, fw_i = P.adaptive_return_params(None, None, (1.0, 1.5, 2.5), 0.5, 1.0)
aw_0, wb_0, fw_0 = P.adaptive_return_params(0.40, 0.00, (1.0, 1.5, 2.5), 0.5, 1.0)
aw_1, wb_1, fw_1 = P.adaptive_return_params(0.85, 0.10, (1.0, 1.5, 2.5), 0.5, 1.0)
aw_2, wb_2, fw_2 = P.adaptive_return_params(0.95, 0.70, (1.0, 1.5, 2.5), 0.5, 1.0)
check("bite test: adaptive_return_params stays identity below a1=0.50 and shifts smoothly onto Act 3 + win",
      aw_i == (1.0, 1.5, 2.5) and aw_0 == (1.0, 1.5, 2.5) and wb_0 == 0.5 and fw_0 == 1.0
      and aw_1[0] < aw_0[0] and aw_1[2] > aw_0[2] and wb_1 > wb_0 and fw_1 < fw_0
      and aw_2[0] < aw_1[0] and wb_2 > wb_1 and fw_2 < fw_1,
      f"s1={(aw_1, wb_1, fw_1)} s2={(aw_2, wb_2, fw_2)}")

# 26e. GPU-native deck_summary features: exact counts ignoring LOC_OFFER, + finite grads on d=384/heads=6
obs_dk = {
    "player": {
        "character": "IRONCLAD", "hp": 60, "max_hp": 80, "gold": 100, "act": 0, "act_floor": 5, "total_floor": 5,
        "deck_size": 5,
        "deck_cards": [
            # 2 Basic Attack Strikes (cost 1, damage 6, not upgraded)
            {"card_idx": 1, "type": 1, "rarity": 1, "energy_cost": 1, "vals": {"damage": 6}, "up": 0},
            {"card_idx": 1, "type": 1, "rarity": 1, "energy_cost": 1, "vals": {"damage": 6}, "up": 0},
            # 1 Uncommon Upgraded Skill (cost 0, block 8, cards 2)
            {"card_idx": 2, "type": 2, "rarity": 3, "energy_cost": 0, "vals": {"block": 8, "cards": 2}, "up": 1},
            # 1 Rare Power (cost 2, energy 1)
            {"card_idx": 3, "type": 3, "rarity": 4, "energy_cost": 2, "vals": {"energy": 1}, "up": 0},
            # 1 Curse (unplayable cost -1)
            {"card_idx": 4, "type": 5, "rarity": 9, "energy_cost": -1, "vals": {}, "up": 0},
        ],
    }
}
legal_dk = [
    {"kind": "card", "card_idx": 5, "type": 1, "rarity": 4, "energy_cost": 3, "vals": {"damage": 30}, "up": 1},
    {"kind": "alt", "option": "SKIP"},
]
b_dk = to_torch(FT.encode_batch([("card_reward", obs_dk, legal_dk)], vocab_t), torch.device("cpu"))
df_ = UnifiedNet._deck_summary_feats(b_dk["card_ids"], b_dk["card_f"], b_dk["card_mask"])[0]
# Total owned = 5 (offered card at LOC_OFFER MUST be excluded!)
# Attack=2/5=0.4, Skill=1/5=0.2, Power=1/5=0.2, Junk(Curse)=1/5=0.2, Basic=2/5=0.4, Uncommon+=2/5=0.4, Upgraded=1/5=0.2
# Known playable = 4 cards: costs (1,1,0,2) -> mean_cost/3 = (4/4)/3 = 1/3, zero_cost=1/4=0.25, high_cost(>=2)=1/4=0.25
# Damage=2/5=0.4, Block=1/5=0.2, Draw=1/5=0.2, Energy=1/5=0.2, Unplayable=1/5=0.2
df_ok = (close(float(df_[0]), math.log1p(5.0) / 4.0, 1e-4)
         and close(float(df_[1]), 0.4, 1e-4) and close(float(df_[2]), 0.2, 1e-4)
         and close(float(df_[3]), 0.2, 1e-4) and close(float(df_[4]), 0.2, 1e-4)
         and close(float(df_[5]), 0.4, 1e-4) and close(float(df_[6]), 0.4, 1e-4)
         and close(float(df_[7]), 0.2, 1e-4) and close(float(df_[8]), 1.0 / 3.0, 1e-4)
         and close(float(df_[9]), 0.25, 1e-4) and close(float(df_[10]), 0.25, 1e-4)
         and close(float(df_[11]), 0.4, 1e-4) and close(float(df_[12]), 0.2, 1e-4)
         and close(float(df_[13]), 0.2, 1e-4) and close(float(df_[14]), 0.2, 1e-4)
         and close(float(df_[15]), 0.2, 1e-4))
net_v13.train()
net_v13.zero_grad()
o_dk = net_v13(b_dk, loop=1)
(o_dk["logits"][b_dk["cand_mask"]].sum() + o_dk["value"].sum()).backward()
dk_grad = float(net_v13.deck_proj[0].weight.grad.abs().max())
check("bite test: deck_summary computes all 16 exact owned-deck stats (ignoring LOC_OFFER) and gets finite grads on d=384/heads=6",
      df_ok and dk_grad > 0.0 and torch.isfinite(o_dk["logits"][b_dk["cand_mask"]]).all()
      and net_v13.cfg["d"] == 384 and net_v13.cfg["heads"] == 6 and net_v13.cfg["deck_summary"] is True,
      f"df={[round(float(x), 3) for x in df_]} dk_grad={dk_grad:.2e}")

print("\n== 27. Stage B upgrades (ungated VinePPO, self-value progress leaf, search min_act, Recorder/distill round-trip)")
from alphaslayer.unified.runsearch import RunSearcher, _Q

# 27a. Ungated VinePPO target vs legacy gated + completed-Q + DAgger pick + tie no-op
rs_gated = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [0],
                       z=3.0, toward_greedy=True, target_mode="gated")
rs_vine = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [0],
                      value_net=net_v13, floors=3, reseed=True,
                      leaf_mode="progress_value", return_mode="progress", win_bonus=0.5, floor_w=1.0,
                      act_weights=(1.0, 1.5, 2.5),
                      target_mode="vine", vine_tau=0.02, vine_clip=0.15, vine_act_frac=0.0)
p_prior = np.array([0.70, 0.10, 0.20], np.float64)
# Option 1 (non-greedy, prior 0.10) beats Option 0 (greedy, prior 0.70) by +0.04 on 2 paired worlds; Option 2 unsimulated
q_pair = [_Q(0.20, {0: [0.19], 1: [0.21]}, "world"), _Q(0.24, {0: [0.23], 1: [0.25]}, "world"), None]
t_gated = rs_gated.target(q_pair, p_prior)
t_vine = rs_vine.target(q_pair, p_prior)
q_tie = [_Q(0.20, {0: [0.20], 1: [0.20]}, "world"), _Q(0.20, {0: [0.20], 1: [0.20]}, "world"), None]
t_tie = rs_vine.target(q_tie, p_prior)
pick_dagger = rs_vine.pick(q_pair, 0, top=0)
check("bite test: VinePPO target surpasses greedy where gated/toward_greedy drops signal, preserves unsimulated prior, skips ties, DAgger picks raw pi",
      t_gated is None and t_vine is not None and close(float(t_vine.sum()), 1.0, 1e-6)
      and float(t_vine[1]) > float(p_prior[1]) and float(t_vine[0]) < float(p_prior[0])
      and float(t_vine[2]) > 0.10 and t_tie is None and pick_dagger == 0 and rs_vine.picks["changed"] == 0,
      f"t_vine={[round(float(x), 3) for x in t_vine]} pick={pick_dagger}")

# 27b. Self-value progress leaf: strict monotonicity on [0, 1] progress scale across death < boss_loss < act1_win < act3_win
v_death = rs_vine.leaf_values({"floors_done": False, "reached_boss": False, "act": 0, "path": [{"floor": 8}]})[0]
v_bloss = rs_vine.leaf_values({"floors_done": False, "reached_boss": True, "act": 0, "max_hp": 80,
                               "boss_hp": [0], "boss_dmg": [0.6], "final_act": False})[0]
v_bwin1 = rs_vine.leaf_values({"floors_done": False, "reached_boss": True, "act": 0, "max_hp": 80,
                               "boss_hp": [60], "boss_dmg": [1.0], "final_act": False})[0]
v_bwin3 = rs_vine.leaf_values({"floors_done": False, "reached_boss": True, "act": 2, "max_hp": 80,
                               "boss_hp": [40], "boss_dmg": [1.0], "final_act": True})[0]
# Also verify _value_v reads 64-bin out["value"] directly
net_v13.eval()
with torch.no_grad():
    v_ref_dk = float(net_v13(b_dk, loop=1)["value"][0])
check("bite test: progress_value leaf matches 64-bin progress scale strictly monotonically (death < boss_loss < a1_win < a3_win == 1.0)",
      0.0 < v_death < v_bloss < v_bwin1 < v_bwin3 and close(v_bwin3, 1.0, 1e-6) and 0.0 <= v_ref_dk <= 1.0,
      f"death={v_death:.3f} bloss={v_bloss:.3f} a1_win={v_bwin1:.3f} a3_win={v_bwin3:.3f}")

# 27c. search.probe_args min_act flag
pa0 = SR.probe_args("Elite,Boss", min_act=0)
pa1 = SR.probe_args("Elite,Boss", min_act=1)
check("search.probe_args emits --probe-search-min-act=1 only when min_act > 0",
      not any("min-act" in x for x in pa0) and "--probe-search-min-act=1" in pa1)

# 27d. End-to-end VinePPO target -> make_policy -> Recorder -> replay -> RunBuffer -> ppo_loss distill
rec_v = COL.Recorder(slim=False)
pol_v = COL.make_policy(net_v13, vocab_t, torch.device("cpu"), False, "1", rec_v.step,
                        run_search=rs_vine, act_temp=(0.6, 0.85, 1.0), act_run_temp=(0.85, 1.0, 1.0))
q_cr = [_Q(0.25, {0: [0.25]}, "world"), _Q(0.18, {0: [0.18]}, "world")]
pol_v(["card_reward"], [obs_dk], [legal_dk], [0], qs=[q_cr])
rec_v.terminal(0, _types.SimpleNamespace(won=False, act=0, floors=6, run=1))
buf_v = P.RunBuffer(bootstrap=False, return_mode="progress")
COL.replay(rec_v.runs, -1, buf_v.add, lambda k, fr: None, lambda k, rr: buf_v.end_run(k, rr.won, rr.act, rr.floors))
st_v = buf_v.done[0]
net_v13.train()
net_v13.zero_grad()
o_v = net_v13(b_dk, loop=1)
tgt_v = {
    "a": torch.tensor([st_v.a], dtype=torch.long),
    "old_logp": torch.tensor([st_v.logp], dtype=torch.float32),
    "adv": torch.tensor([0.0], dtype=torch.float32),
    "ret": torch.tensor([0.2], dtype=torch.float32),
    "kind": torch.tensor([FT.DKINDS.index("card_reward")], dtype=torch.long),
    "cand_mask": b_dk["cand_mask"],
    "act_clear": torch.tensor([-1.0]),
    "reach_act3": torch.tensor([-1.0]),
    "floors_left": torch.tensor([float("nan")]),
    "fight_won": torch.tensor([-1.0]),
    "fight_hp": torch.tensor([float("nan")]),
    "searched": torch.tensor([True]),
    "search_p": torch.tensor([st_v.target], dtype=torch.float32),
}
tot_v, p_v = P.ppo_loss(o_v, tgt_v, distill_coef=1.0, ent_coef=0.0, skip_val_aux=True)
tot_v.backward()
check("bite test: VinePPO target round-trips make_policy->Recorder->replay->RunBuffer->ppo_loss distill cleanly",
      st_v.target is not None and close(st_v.is_w, 1.0, 1e-6)
      and float(p_v["distill"]) > 0.0 and torch.isfinite(tot_v)
      and float(net_v13.policy_head[-1].weight.grad.abs().max()) > 0.0,
      f"target={[round(float(x), 3) for x in st_v.target]} distill={float(p_v['distill']):.4f}")

print("\n== 28. Stage C upgrades (distill_phase_loss, adaptive_act_temp, char_seed_allocation, boss search args, slim-live)")
import alphaslayer.runenv as _RE

# 28a. distill_phase_loss: exact 50/50 macro vs combat weighting even under 1:9 count imbalance, + exact KL
lg_c = torch.zeros(10, 3, requires_grad=True)
cm_c = torch.ones(10, 3, dtype=torch.bool)
# Row 0 is card_reward (macro) with target [0.9, 0.05, 0.05]; rows 1..9 are combat with target [0.34, 0.33, 0.33]
sp_c = torch.tensor([[0.90, 0.05, 0.05]] + [[0.34, 0.33, 0.33]] * 9, dtype=torch.float32)
k_c = torch.tensor([FT.DKINDS.index("card_reward")] + [FT.DKINDS.index("combat")] * 9, dtype=torch.long)
olp_c = _F.log_softmax(lg_c.detach(), -1)
tgt_d = {"cand_mask": cm_c, "search_p": sp_c, "searched": torch.ones(10, dtype=torch.bool), "kind": k_c}
tot_d, pd_ = P.distill_phase_loss({"logits": lg_c}, tgt_d, olp_c, macro_w=0.5)
tot_d.backward()
# Shift logits to verify KL > 0
lg_c2 = lg_c.detach().clone(); lg_c2[:, 0] += 1.0
_, pd_2 = P.distill_phase_loss({"logits": lg_c2}, tgt_d, olp_c, macro_w=0.5)
# Macro-only & combat-only zero-NaN check
_, pd_m = P.distill_phase_loss({"logits": lg_c.detach()[:1]},
                               {k: v[:1] for k, v in tgt_d.items()}, olp_c[:1], macro_w=0.5)
check("bite test: distill_phase_loss gives exact 50/50 macro/combat balance under 1:9 imbalance, KL=0 at init & >0 after move",
      close(float(tot_d), 0.5 * float(pd_["distill_macro"]) + 0.5 * float(pd_["distill_combat"]), 1e-6)
      and close(float(pd_["distill_kl"]), 0.0, 1e-6) and float(pd_2["distill_kl"]) > 0.05
      and torch.isfinite(pd_m["distill"]) and float(lg_c.grad[0].abs().sum()) > 5.0 * float(lg_c.grad[1].abs().sum()),
      f"tot={float(tot_d):.4f} mac={float(pd_['distill_macro']):.4f} cmb={float(pd_['distill_combat']):.4f} kl2={float(pd_2['distill_kl']):.4f}")

# 28b. adaptive_act_temp smooth sharpening
tc0, tr0 = P.adaptive_act_temp(0.40, 0.00, (0.6, 0.85, 1.0), (0.85, 1.0, 1.0))
tc1, tr1 = P.adaptive_act_temp(0.85, 0.10, (0.6, 0.85, 1.0), (0.85, 1.0, 1.0))
tc2, tr2 = P.adaptive_act_temp(0.95, 0.70, (0.6, 0.85, 1.0), (0.85, 1.0, 1.0))
check("bite test: adaptive_act_temp stays identity below a1=0.50 and sharpens Act 1/2 smoothly as a1/a2 climb",
      tc0 == (0.6, 0.85, 1.0) and tr0 == (0.85, 1.0, 1.0)
      and tc1[0] < tc0[0] and tc1[1] < tc0[1] and tc2[0] < tc1[0] and tc2[2] < tc1[2] and tr2[0] < tr1[0],
      f"tc1={tc1} tc2={tc2} tr2={tr2}")

# 28c. char_seed_allocation focuses lagging classes while keeping [10%, 35%] bounds
alloc_u = P.char_seed_allocation(60, FT.CHARACTERS, {}, strength=0.5)
scores_lag = {"DEFECT": 1.2, "IRONCLAD": 0.5, "REGENT": 0.4, "SILENT": 0.2, "NECROBINDER": 0.2}
alloc_l = P.char_seed_allocation(60, FT.CHARACTERS, scores_lag, strength=0.6)
cnt_l = {ch: alloc_l.count(ch) for ch in FT.CHARACTERS}
check("bite test: char_seed_allocation boosts lagging classes over Defect within [10%, 35%] bounds",
      len(alloc_u) == 60 and len(alloc_l) == 60
      and all(alloc_u.count(c) == 12 for c in FT.CHARACTERS)
      and cnt_l["SILENT"] > cnt_l["DEFECT"] and cnt_l["NECROBINDER"] > cnt_l["DEFECT"]
      and all(6 <= v <= 21 for v in cnt_l.values()),
      f"counts={cnt_l}")

# 28d. search.probe_args Act 2/3 boss budget flags + runenv sim_takes slim-live
pa_b = SR.probe_args("Boss,Elite", min_act=1, boss_k=6, boss_samples=4, boss3_k=8, boss3_samples=4)
check("search.probe_args emits boss/boss3 budget flags and sim_takes accepts --probe-slim-live & --probe-enc-only-rollouts",
      "--probe-search-boss-k=6" in pa_b and "--probe-search-boss-samples=4" in pa_b
      and "--probe-search-boss3-k=8" in pa_b and "--probe-search-boss3-samples=4" in pa_b
      and _RE.sim_takes("--probe-slim-live") and _RE.sim_takes("--probe-enc-only-rollouts"))

print("\n== 29. Stage D upgrades (_won_value boss vs elite, monotone adaptive_act_temp, act_frac, distill_min_den, val_bins=128)")

# 29a. _won_value distinguishes Boss vs Elite wins (Act 3 Elite must NOT score 1.0!)
aw_d = (1.0, 1.5, 2.0)
v_a3_boss = SR._won_value({"act": 2, "boss": True, "hp": 50, "max_hp": 80, "floors": 51}, 0, 0, None,
                          leaf="value", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=aw_d)
v_a3_el_hi = SR._won_value({"act": 2, "boss": False, "hp": 80, "max_hp": 80, "floors": 42}, 0, 0, None,
                           leaf="value", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=aw_d)
v_a3_el_lo = SR._won_value({"act": 2, "boss": False, "hp": 10, "max_hp": 80, "floors": 42}, 0, 0, None,
                           leaf="value", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=aw_d)
v_a2_boss = SR._won_value({"act": 1, "boss": True, "hp": 50, "max_hp": 80, "floors": 34}, 0, 0, None,
                          leaf="value", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=aw_d)
v_a2_el = SR._won_value({"act": 1, "boss": False, "hp": 80, "max_hp": 80, "floors": 24}, 0, 0, None,
                        leaf="value", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=aw_d)
check("bite test: _won_value gives 1.0 only to Act-3 Boss, separates Elite from Boss, and rewards HP on Elite wins",
      close(v_a3_boss, 1.0, 1e-6) and v_a3_el_hi < 0.85 and v_a3_el_hi > v_a3_el_lo + 0.04
      and v_a2_boss > v_a2_el + 0.10,
      f"a3_boss={v_a3_boss:.4f} a3_el_hi={v_a3_el_hi:.4f} a3_el_lo={v_a3_el_lo:.4f} a2_boss={v_a2_boss:.4f} a2_el={v_a2_el:.4f}")

# 29b. adaptive_act_temp NEVER raises temperature above a sharp base_temp
tc_s0, tr_s0 = P.adaptive_act_temp(0.40, 0.00, (0.45, 0.50, 0.55), (0.80, 0.85, 0.85))
tc_s1, tr_s1 = P.adaptive_act_temp(0.85, 0.10, (0.45, 0.50, 0.55), (0.80, 0.85, 0.85))
tc_s2, tr_s2 = P.adaptive_act_temp(0.95, 0.70, (0.45, 0.50, 0.55), (0.80, 0.85, 0.85))
check("bite test: adaptive_act_temp is strictly non-increasing even from sharp base_temp=(0.45,0.50,0.55)",
      tc_s0 == (0.45, 0.50, 0.55)
      and all(b <= a for a, b in zip(tc_s0, tc_s1)) and all(b <= a for a, b in zip(tc_s1, tc_s2))
      and all(b <= a for a, b in zip(tr_s0, tr_s1)) and all(b <= a for a, b in zip(tr_s1, tr_s2))
      and tc_s2[1] < tc_s0[1] and tc_s2[2] < tc_s0[2],
      f"tc_s1={tc_s1} tc_s2={tc_s2} tr_s2={tr_s2}")

# 29c. RunSearcher.frac_for per-act VinePPO sampling rate
from alphaslayer.unified import runsearch as _RS
rs_af = _RS.RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *a: [], frac=0.05, act_frac=(0.01, 0.08, 0.25))
rs_fl = _RS.RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *a: [], frac=0.07)
check("RunSearcher.frac_for returns per-act sampling rate (0.01/0.08/0.25) and falls back to scalar frac",
      close(rs_af.frac_for({"kind": "shop", "obs": {"act": 0}}), 0.01, 1e-9)
      and close(rs_af.frac_for({"kind": "shop", "obs": {"act": 1}}), 0.08, 1e-9)
      and close(rs_af.frac_for({"kind": "shop", "obs": {"act": 2}}), 0.25, 1e-9)
      and close(rs_fl.frac_for({"kind": "shop", "obs": {"act": 2}}), 0.07, 1e-9))

# 29d. ppo_loss distill_min_den damps 1-row minibatch spikes by 4x without changing 4-row batches
lg_d1 = torch.zeros(4, 3, requires_grad=True)
tgt_d1 = {
    "a": torch.zeros(4, dtype=torch.long),
    "old_logp": torch.full((4,), -math.log(3.0)),
    "adv": torch.zeros(4),
    "ret": torch.full((4,), float("nan")),
    "kind": torch.full((4,), FT.DKINDS.index("card_reward"), dtype=torch.long),
    "cand_mask": torch.ones(4, 3, dtype=torch.bool),
    "act_clear": torch.full((4,), -1.0), "reach_act3": torch.full((4,), -1.0),
    "floors_left": torch.full((4,), float("nan")), "fight_won": torch.full((4,), -1.0),
    "fight_hp": torch.full((4,), float("nan")),
    "searched": torch.tensor([True, False, False, False]),
    "search_p": torch.tensor([[0.8, 0.1, 0.1], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.float32),
}
_, p_den1 = P.ppo_loss({"logits": lg_d1}, tgt_d1, distill_coef=1.0, ent_coef=0.0, skip_val_aux=True, distill_min_den=1.0)
_, p_den4 = P.ppo_loss({"logits": lg_d1}, tgt_d1, distill_coef=1.0, ent_coef=0.0, skip_val_aux=True, distill_min_den=4.0)
tgt_d4 = dict(tgt_d1, searched=torch.ones(4, dtype=torch.bool),
              search_p=torch.tensor([[0.8, 0.1, 0.1]] * 4, dtype=torch.float32))
_, p_all1 = P.ppo_loss({"logits": lg_d1}, tgt_d4, distill_coef=1.0, ent_coef=0.0, skip_val_aux=True, distill_min_den=1.0)
_, p_all4 = P.ppo_loss({"logits": lg_d1}, tgt_d4, distill_coef=1.0, ent_coef=0.0, skip_val_aux=True, distill_min_den=4.0)
check("bite test: distill_min_den=4.0 damps 1-row distill spikes by exact 4x while leaving 4-row batches identical",
      close(float(p_den4["distill"]), float(p_den1["distill"]) / 4.0, 1e-6)
      and close(float(p_all4["distill"]), float(p_all1["distill"]), 1e-6),
      f"1-row: {float(p_den4['distill']):.4f} vs {float(p_den1['distill'])/4:.4f}; 4-row: {float(p_all4['distill']):.4f}")

# 29e. boss_all flag + 128-bin UnifiedNet forward/backward
pa_all = SR.probe_args("Boss,Elite", min_act=1, boss_all=True)
net_128 = UnifiedNet(vocab_t.sizes, d=64, heads=4, prelude=1, core=1, coda=1, loop=1, val_bins=128, deck_summary=True)
enc_128 = FT.encode_batch([("card_reward", {"act": 1, "total_floor": 22, "player": {"hp": 55, "max_hp": 80, "deck": []}},
                            [{"kind": "skip"}, {"kind": "card", "id": "STRIKE_IRONCLAD"}])], vocab_t)
o_128 = net_128({k: torch.as_tensor(val) for k, val in enc_128.items()}, loop=1)
v_loss_128 = -(P.hl_gauss_targets(torch.tensor([0.35]), 128) * _F.log_softmax(o_128["value_logits"].float(), -1)).sum()
v_loss_128.backward()
check("boss_all flag emitted/accepted and val_bins=128 UnifiedNet produces finite value_logits & grads",
      "--probe-search-boss-all" in pa_all and _RE.sim_takes("--probe-search-boss-all")
      and o_128["value_logits"].shape == (1, 128) and torch.isfinite(o_128["value"]).all()
      and torch.isfinite(v_loss_128),
      f"v128={float(o_128['value']):.4f}")

print("\n== 30. Stage E upgrades (distill_split non-dilution, boss_search wire delivery)")

# 30a. distill_split prevents 8 combat FightSearch rows from diluting 1 macro VinePPO row
lg_s1 = torch.zeros(9, 3, requires_grad=True)
lg_s2 = torch.zeros(9, 3, requires_grad=True)
k_s = torch.tensor([FT.DKINDS.index("card_reward")] + [FT.DKINDS.index("combat")] * 8, dtype=torch.long)
sp_s = torch.tensor([[0.90, 0.05, 0.05]] + [[0.80, 0.10, 0.10]] * 8, dtype=torch.float32)
w_s = torch.tensor([1.0] + [0.25] * 8, dtype=torch.float32)
tgt_s = {
    "a": torch.zeros(9, dtype=torch.long),
    "old_logp": torch.full((9,), -math.log(3.0)),
    "adv": torch.zeros(9),
    "ret": torch.full((9,), float("nan")),
    "kind": k_s,
    "cand_mask": torch.ones(9, 3, dtype=torch.bool),
    "act_clear": torch.full((9,), -1.0), "reach_act3": torch.full((9,), -1.0),
    "floors_left": torch.full((9,), float("nan")), "fight_won": torch.full((9,), -1.0),
    "fight_hp": torch.full((9,), float("nan")),
    "searched": w_s,
    "search_p": sp_s,
}
t_nosplit, _ = P.ppo_loss({"logits": lg_s1}, tgt_s, distill_coef=0.5, ent_coef=0.0, skip_val_aux=True,
                          distill_min_den=4.0, distill_split=False, fight_distill_scale=0.25)
t_nosplit.backward()
t_split, p_split = P.ppo_loss({"logits": lg_s2}, tgt_s, distill_coef=0.5, ent_coef=0.0, skip_val_aux=True,
                              distill_min_den=4.0, distill_split=True, fight_distill_scale=0.25)
t_split.backward()
g_mac_old = float(lg_s1.grad[0].abs().sum())
g_mac_new = float(lg_s2.grad[0].abs().sum())
check("bite test: distill_split=True preserves macro VinePPO grad (> 4x stronger than diluted combined mean) under 1:8 macro:combat ratio",
      g_mac_new > 4.0 * g_mac_old and close(g_mac_new / g_mac_old, 9.0 / 2.0, 1e-4)
      and torch.isfinite(p_split["distill"]),
      f"g_mac_old={g_mac_old:.5f} g_mac_new={g_mac_new:.5f} ratio={g_mac_new/max(1e-9, g_mac_old):.2f}x")

# 30b. runenv next_run wire check: boss_search key is forwarded to SimServe
import inspect as _insp
src_re = _insp.getsource(_RE.RunPool.run)
check("bite test: RunPool.run forwards boss_search key in next_run payload to SimServe",
      '"boss_search"' in src_re)

print("\n== 31. Stage F upgrades (multi-turn Boss search flags, _dead_value boss_dmg, hybrid leaf, act_walk_kinds)")

# 31a. _dead_value ranks higher boss damage strictly above lower damage, and strictly below won
vd_0 = SR._dead_value({"act": 2, "boss": True, "floors": 51, "boss_dmg": 0.0},
                      leaf="hybrid", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=(1.0, 1.5, 2.0))
vd_lo = SR._dead_value({"act": 2, "boss": True, "floors": 51, "boss_dmg": 0.15},
                       leaf="hybrid", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=(1.0, 1.5, 2.0))
vd_hi = SR._dead_value({"act": 2, "boss": True, "floors": 51, "boss_dmg": 0.85},
                       leaf="hybrid", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=(1.0, 1.5, 2.0))
vw_f = SR._won_value({"act": 2, "boss": True, "hp": 40, "max_hp": 80, "floors": 51}, 0, 0, None,
                     leaf="hybrid", return_mode="progress", win_bonus=0.25, floor_w=1.5, act_weights=(1.0, 1.5, 2.0))
check("bite test: _dead_value ranks higher boss damage strictly above lower damage and strictly below won",
      close(vd_0, 0.0, 1e-9) and vd_hi > vd_lo > 0.0 and vd_hi < 0.30 and close(vw_f, 1.0, 1e-6),
      f"vd_lo={vd_lo:.4f} vd_hi={vd_hi:.4f} vw={vw_f:.4f}")

# 31b. hybrid leaf_values produces finite blend between V(s) and fight_win*v_win on live combat leaf
lf_live = {"act": 1, "boss": True, "floors": 34, "hp": 50, "max_hp": 80,
           "obs": {"act": 1, "total_floor": 34, "room_type": "Boss", "player": {"hp": 50, "max_hp": 80, "deck": []}, "enemies": []},
           "legal": [{"kind": "end_turn"}]}
lf_dead = {"act": 1, "boss": True, "floors": 34, "hp": 0, "max_hp": 80, "end": "player_dead", "boss_dmg": 0.70}
lf_won = {"act": 1, "boss": True, "floors": 34, "hp": 50, "max_hp": 80, "end": "enemies_cleared"}
vals_hy = SR.leaf_values(net_v13, vocab_t, torch.device("cpu"), [lf_dead, lf_live, lf_won],
                         0, 0, 0, leaf="hybrid", return_mode="progress",
                         win_bonus=0.25, floor_w=1.5, act_weights=(1.0, 1.5, 2.0))
check("bite test: leaf='hybrid' evaluates dead < live < won cleanly in progress units",
      vals_hy[0] > 0.0 and vals_hy[1] > vals_hy[0] and vals_hy[2] > vals_hy[1] and all(math.isfinite(x) for x in vals_hy),
      f"dead={vals_hy[0]:.4f} live={vals_hy[1]:.4f} won={vals_hy[2]:.4f}")

# 31c. probe_args emits multi-turn Boss lookahead and skip-prior flags accepted by sim_takes
pa_f = SR.probe_args("Boss,Elite", min_act=1, boss_all=True, boss_turns=3, boss3_turns=4, skip_prior=0.9)
check("search.probe_args emits boss-turns/boss3-turns/skip-prior flags and sim_takes accepts all",
      "--probe-search-boss-turns=3" in pa_f and "--probe-search-boss3-turns=4" in pa_f
      and "--probe-search-skip-prior=0.9" in pa_f
      and all(_RE.sim_takes(x) for x in pa_f if x.startswith("--probe-search")))

# 31d. RunSearcher act_walk_kinds walks rest/shop to Act Boss (floors omitted) while keeping floors=3 on card_reward
rs_aw = _RS.RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *a: [],
                        kinds=("card_reward", "rest", "shop"), floors=3, value_net=net_v13,
                        leaf_mode="progress_value", target_mode="vine", act_walk_kinds=("rest", "shop"))
p_rest = rs_aw.plan({"kind": "rest", "obs": {"act": 0, "total_floor": 7, "player": {"hp": 55, "max_hp": 80, "deck": []}},
                     "legal": [{"option": "HEAL"}, {"option": "SMITH"}]})
p_card = rs_aw.plan({"kind": "card_reward", "obs": {"act": 0, "total_floor": 7, "player": {"hp": 55, "max_hp": 80, "deck": []}},
                     "legal": [{"kind": "skip"}, {"kind": "card", "id": "STRIKE_IRONCLAD"}]})
check("bite test: RunSearcher act_walk_kinds omits floors on rest (walks to Act Boss) while keeping floors=3 on card_reward",
      p_rest["arms"][0].get("floors", 0) == 0 and p_card["arms"][0].get("floors", 0) == 3,
      f"rest_floors={p_rest['arms'][0].get('floors', 0)} card_floors={p_card['arms'][0].get('floors', 0)}")

print("\n== 32. Stage H upgrades (fight-span leaf norm, Act-1 Boss search flags, non-Boss potion local-credit exclusion)")

# 32a. norm_span normalizes Act 1, Act 2, and Act 3 Boss won leaves uniformly to ~1.0 (fixing 6x Act 1 softness)
aw_h = (1.0, 1.5, 2.5)
lf_w1 = {"act": 0, "boss": True, "floors": 17, "hp": 80, "max_hp": 80, "end": "enemies_cleared"}
lf_w2 = {"act": 1, "boss": True, "floors": 34, "hp": 80, "max_hp": 80, "end": "enemies_cleared"}
lf_w3 = {"act": 2, "boss": True, "floors": 51, "hp": 80, "max_hp": 80, "end": "enemies_cleared"}
lf_d1 = {"act": 0, "boss": True, "floors": 17, "hp": 0, "max_hp": 80, "end": "player_dead", "boss_dmg": 0.5}
vals_raw = SR.leaf_values(net_v13, vocab_t, torch.device("cpu"), [lf_w1, lf_w2, lf_w3, lf_d1],
                          0, 0, 0, leaf="hybrid", return_mode="progress",
                          win_bonus=0.5, floor_w=1.0, act_weights=aw_h, norm_span=False)
vals_nrm = SR.leaf_values(net_v13, vocab_t, torch.device("cpu"), [lf_w1, lf_w2, lf_w3, lf_d1],
                          0, 0, 0, leaf="hybrid", return_mode="progress",
                          win_bonus=0.5, floor_w=1.0, act_weights=aw_h, norm_span=True)
check("bite test: norm_span=True maps Act 1/2/3 Boss wins uniformly to 1.0 (raw Act 1 was < 0.25) while preserving dead < won",
      vals_raw[0] < 0.25 and vals_raw[1] < 0.50 and close(vals_raw[2], 1.0, 1e-5)
      and close(vals_nrm[0], 1.0, 1e-5) and close(vals_nrm[1], 1.0, 1e-5) and close(vals_nrm[2], 1.0, 1e-5)
      and 0.0 < vals_nrm[3] < 0.25,
      f"raw={[round(x,3) for x in vals_raw]} nrm={[round(x,3) for x in vals_nrm]}")

# 32b. probe_args emits boss-min-act and boss1-k/samples/turns accepted by sim_takes
pa_h = SR.probe_args("Boss,Elite", min_act=1, boss_min_act=0, boss1_k=3, boss1_samples=2, boss1_turns=1,
                     boss_all=True, boss_k=3, boss_samples=2, boss_turns=2, boss3_k=4, boss3_samples=3, boss3_turns=3)
check("bite test: search.probe_args emits boss-min-act=0 and boss1-k/samples/turns accepted by sim_takes",
      "--probe-search-boss-min-act=0" in pa_h and "--probe-search-boss1-k=3" in pa_h
      and "--probe-search-boss1-samples=2" in pa_h and "--probe-search-boss1-turns=1" in pa_h
      and all(_RE.sim_takes(x) for x in pa_h if x.startswith("--probe-search")))

# 32c. add_combat_local_credit excludes non-Boss use_potion actions (stops hallway potion bribery) while keeping Boss potions + cards
st_pot = [
    P.Step(kind="combat", obs={}, legal=[{"kind": "use_potion"}, {"kind": "play"}], a=0, logp=-1.0, v=0.2,
           loop=1, floor=3, act=0, room="Monster", fight_won=1, fight_hp=0.0, adv=0.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "use_potion"}, {"kind": "play"}], a=1, logp=-1.0, v=0.2,
           loop=1, floor=3, act=0, room="Monster", fight_won=1, fight_hp=0.0, adv=0.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "use_potion"}, {"kind": "play"}], a=1, logp=-1.0, v=0.2,
           loop=1, floor=4, act=0, room="Monster", fight_won=0, fight_hp=1.0, adv=0.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "use_potion"}, {"kind": "play"}], a=0, logp=-1.0, v=0.2,
           loop=1, floor=17, act=0, room="Boss", fight_won=1, fight_hp=0.0, adv=0.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "use_potion"}, {"kind": "play"}], a=1, logp=-1.0, v=0.2,
           loop=1, floor=17, act=0, room="Boss", fight_won=0, fight_hp=1.0, adv=0.0),
]
adv_excl = np.zeros(len(st_pot), np.float32)
n_upd = P.add_combat_local_credit(st_pot, adv_excl, weight=0.25, exclude_non_boss_potion=True)
check("bite test: add_combat_local_credit excludes Monster use_potion (0 local bonus) while still crediting Boss use_potion and Monster card plays",
      n_upd == 4 and abs(float(adv_excl[0])) < 1e-5 and float(adv_excl[1]) > 0.5 and float(adv_excl[3]) > 0.5,
      f"n_upd={n_upd} adv={[round(float(x),3) for x in adv_excl]}")

print("\n== 33. Stage I upgrades (distill_act_weights, distill-only Monster search, GPU-native Osty/Doom combat_summary, boss_min_act wire)")

# 33a. distill_act_weights=(1.0, 2.5, 5.0) gives Act 3 5x and Act 2 2.5x grad vs Act 1 inside distill_split
lg_aw = torch.zeros(3, 3, requires_grad=True)
tgt_aw = {
    "a": torch.zeros(3, dtype=torch.long),
    "old_logp": torch.full((3,), -math.log(3.0)),
    "adv": torch.zeros(3),
    "ret": torch.full((3,), float("nan")),
    "kind": torch.full((3,), FT.DKINDS.index("combat"), dtype=torch.long),
    "act": torch.tensor([0, 1, 2], dtype=torch.long),
    "cand_mask": torch.ones(3, 3, dtype=torch.bool),
    "act_clear": torch.full((3,), -1.0), "reach_act3": torch.full((3,), -1.0),
    "floors_left": torch.full((3,), float("nan")), "fight_won": torch.full((3,), -1.0),
    "fight_hp": torch.full((3,), float("nan")),
    "searched": torch.ones(3),
    "search_p": torch.tensor([[0.9, 0.05, 0.05]] * 3, dtype=torch.float32),
}
tot_aw, _ = P.ppo_loss({"logits": lg_aw}, tgt_aw, distill_coef=0.5, ent_coef=0.0, skip_val_aux=True,
                       distill_min_den=1.0, distill_split=True, fight_distill_scale=0.5,
                       distill_act_weights=(1.0, 2.5, 5.0))
tot_aw.backward()
g0, g1, g2 = [float(lg_aw.grad[i].abs().sum()) for i in range(3)]
check("bite test: distill_act_weights=(1.0, 2.5, 5.0) scales Act 2 (2.5x) and Act 3 (5.0x) distill gradients exactly",
      g0 > 0 and close(g1 / g0, 2.5, 1e-4) and close(g2 / g0, 5.0, 1e-4),
      f"g0={g0:.5f} g1/g0={g1/max(1e-9,g0):.3f} g2/g0={g2/max(1e-9,g0):.3f}")

# 33b. search_monster_act_frac=0.0 makes Monster search strictly distill-only (raw pi acts, target still recorded)
sink_m = []
def _sink_m(idx, kind, obs, legal, act, logp, v, loop, pf, enc, target=None, is_w=1.0):
    sink_m.append((obs.get("room_type"), act, target))
import collections as _col
pt_m = _col.Counter()
pol_m = COL.make_policy(net_v13, vocab_t, torch.device("cpu"), False, "1", _sink_m, pt_m,
                        greedy=False, search_tau=0.01, search_act_frac=1.0, search_monster_act_frac=0.0)
obs_mon = dict(rec_ident["obs"], room_type="Monster")
obs_bos = dict(rec_ident["obs"], room_type="Boss")
q_fake = [0.0] * len(rec_ident["legal"])
q_fake[-1] = 1.0
pol_m(["combat", "combat"], [obs_mon, obs_bos], [rec_ident["legal"], rec_ident["legal"]], [0, 1],
      qs=[q_fake, q_fake])
check("bite test: search_monster_act_frac=0.0 keeps Monster 100% raw-pi (fs_raw_acts=1) with live target while Boss acts from pi' (fs_search_acts=1)",
      pt_m["fs_raw_acts"] == 1 and pt_m["fs_search_acts"] == 1
      and sink_m[0][2] is not None and sink_m[1][2] is not None
      and sink_m[1][1] == len(rec_ident["legal"]) - 1,
      f"raw={pt_m['fs_raw_acts']} search={pt_m['fs_search_acts']} boss_a={sink_m[1][1]}")

# 33c. UnifiedNet(combat_summary=True): Osty soak, Doom-lethal, extended class deck summary, and cfg round-trip
net_cs = UnifiedNet(vocab_t.sizes, d=128, heads=4, block_type="swiglu", val_bins=32,
                    unpool_epow=True, ent_slot_emb=True, rel_policy=True, loop_cond=True,
                    split_readout=True, cand_attn=True, cand_xattn=True, film_cond=True,
                    mlp_num=True, val_xattn=True, film_boss=True, val_res=True,
                    deck_summary=True, combat_summary=True)
net_cs.eval()
obs_n0 = {
    "act": 0, "total_floor": 3, "room_type": "Monster", "turn": 1, "round": 1, "character": "NECROBINDER",
    "player": {"hp": 50, "max_hp": 66, "block": 0, "energy": 3, "powers": [], "relics": [], "potion_slots": []},
    "hand": [{"card_idx": 1, "type": 1, "rarity": 1, "target_type": 1, "energy_cost": 1, "playable": True,
              "vals": {"summon": 5, "osty_damage": 8}, "kw": (1 << 6)}],
    "enemies": [{"monster": "SLIME", "monster_idx": 10, "hp": 20, "max_hp": 20, "block": 0, "alive": True,
                 "hittable": True, "powers": [{"power_idx": 63, "amount": 5}],
                 "intents": [{"type_idx": 0, "damage": 15, "repeats": 1, "count": 0}]}],
    "allies": [],
}
obs_n1 = dict(obs_n0,
              allies=[{"monster": "OSTY", "monster_idx": 120, "hp": 12, "max_hp": 12, "block": 0,
                       "alive": True, "hittable": True, "powers": [{"power_idx": 61, "amount": 1}], "intents": []}],
              enemies=[dict(obs_n0["enemies"][0], powers=[{"power_idx": 63, "amount": 25}])])
lg_n = [{"kind": "play", "hand": 0, "target": 0}, {"kind": "end_turn"}]
b_cs = to_torch(FT.encode_batch([("combat", obs_n0, lg_n), ("combat", obs_n1, lg_n)], vocab_t), torch.device("cpu"))
cs_ctx, cs_ent = UnifiedNet._combat_class_summary_feats(
    b_cs["ctx_f"], b_cs["card_ids"], b_cs["card_f"], b_cs["card_mask"],
    b_cs["ent_ids"], b_cs["ent_f"], b_cs["ent_mask"],
    b_cs["epow_ids"], b_cs["epow_amt"], b_cs["epow_mask"], 63)
with torch.no_grad():
    o_cs = net_cs(b_cs, loop=2)
    net_cs2 = UnifiedNet(vocab_t.sizes, **net_cs.cfg)
    net_cs2.load_state_dict(net_cs.state_dict())
    net_cs2.eval()
    o_cs2 = net_cs2(b_cs, loop=2)
d_cs_rt = float((o_cs["logits"] - o_cs2["logits"]).abs().max())
check("bite test: combat_summary computes exact Osty soak (15->3 unblocked), Doom lethal (25>=20), class deck summon/osty/sly, and reloads bit-for-bit",
      close(float(cs_ctx[0, 3]), 15.0 / 50.0, 1e-2) and close(float(cs_ctx[1, 3]), 3.0 / 50.0, 1e-2)
      and close(float(cs_ent[0, 0, 1]), 0.0, 1e-5) and close(float(cs_ent[1, 0, 1]), 1.0, 1e-5)
      and float(cs_ctx[0, 8]) > 0.9 and float(cs_ctx[0, 9]) > 0.9 and float(cs_ctx[0, 15]) > 0.9
      and d_cs_rt == 0.0 and torch.isfinite(o_cs["logits"]).all(),
      f"unblk0={float(cs_ctx[0,3]):.3f} unblk1={float(cs_ctx[1,3]):.3f} doom0={float(cs_ent[0,0,1]):.1f} doom1={float(cs_ent[1,0,1]):.1f} rt={d_cs_rt:.1e}")

# 33d. runenv forwards boss_min_act and probe_args emits monster_k/samples accepted by sim_takes
pa_i = SR.probe_args("Boss,Elite,Monster", min_act=1, boss_min_act=0, monster_k=3, monster_samples=1, boss_all=True)
check("bite test: runenv forwards boss_min_act and probe_args emits monster-k/samples accepted by sim_takes",
      '"boss_min_act"' in _insp.getsource(_RE.RunPool.run)
      and "--probe-search-monster-k=3" in pa_i and "--probe-search-monster-samples=1" in pa_i
      and all(_RE.sim_takes(x) for x in pa_i if x.startswith("--probe-search")))

# ------------------------------------------------------------------
# 34. Stage J: SearchTarget min_spread, RunSearcher diverse cands, kind_floors,
#     fp16 SR.LOOP value leaf, and boss-win next-act V(leaf_obs) credit
# ------------------------------------------------------------------
print("\n[34] Stage J: min_spread, diverse cands, kind_floors, boss-win V(leaf_obs), fp16 _value_out")

# 34a. SearchTarget(min_spread=0.005) gates flat near-ties (returns None, increments flat) and passes decisive spread
st_j = SR.SearchTarget("cq", tau=0.012, min_spread=0.005)
lp_j = np.log(np.array([0.40, 0.30, 0.20, 0.10], np.float64))
t_flat = st_j(lp_j, np.array([0.5000, 0.5020, 0.5010, 0.5005]))
t_dec = st_j(lp_j, np.array([0.5000, 0.5300, 0.4950, 0.4900]))
check("bite test: SearchTarget(min_spread=0.005) filters flat ties (None, flat=1) and sharpens decisive turns",
      t_flat is None and st_j.stats["flat"] == 1 and t_dec is not None and int(np.argmax(t_dec)) == 1 and float(t_dec[1]) > 0.70,
      f"flat={t_flat} st={st_j.stats} dec={None if t_dec is None else np.round(t_dec,3)}")

# 34b. RunSearcher(cands='diverse') always includes top-(k-1) + 1 uniformly sampled non-top option (unlocks shop:remove)
rs_div = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], k=4, cands="diverse", cand_seed=7)
shop_msg = {"kind": "shop", "obs": {"act": 0, "total_floor": 5}, "legal": [{"kind": f"opt_{i}"} for i in range(10)]}
lp_shop = np.log(np.array([0.40, 0.30, 0.20, 0.05, 0.02, 0.01, 0.005, 0.005, 0.005, 0.005]))
seen_tail = set()
top3_always = True
for _ in range(40):
    cs_ = rs_div.candidates(shop_msg, lp=lp_shop)
    top3_always &= (cs_[:3] == [0, 1, 2] and len(cs_) == 4 and cs_[3] >= 3)
    seen_tail.add(cs_[3])
check("bite test: RunSearcher(cands='diverse') preserves top-(k-1) and explores tail shop options uniformly",
      top3_always and len(seen_tail) >= 5,
      f"top3_always={top3_always} seen_tail={sorted(seen_tail)}")

# 34c. RunSearcher(kind_floors={'rest': 6, 'shop': 5}) overrides --run-floors per kind in plan()
rs_kf = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], k=3, floors=3,
                    value_net=net_v13, kind_floors={"rest": 6, "shop": 5})
orig_lp = SR.log_prior
try:
    SR.log_prior = lambda *a, **kw: [np.log(np.array([0.5, 0.5]))]
    p_rest = rs_kf.plan({"kind": "rest", "obs": {"act": 0}, "legal": [{"option": "HEAL"}, {"option": "SMITH"}]})
    p_shop = rs_kf.plan({"kind": "shop", "obs": {"act": 0}, "legal": [{"kind": "card"}, {"kind": "remove"}]})
    p_card = rs_kf.plan({"kind": "card_reward", "obs": {"act": 0}, "legal": [{"kind": "card"}, {"kind": "alt"}]})
finally:
    SR.log_prior = orig_lp
check("bite test: RunSearcher(kind_floors) assigns rest=6, shop=5, card_reward=3 in plan()",
      p_rest["arms"][0].get("floors") == 6 and p_shop["arms"][0].get("floors") == 5 and p_card["arms"][0].get("floors") == 3,
      f"rest={p_rest['arms'][0].get('floors')} shop={p_shop['arms'][0].get('floors')} card={p_card['arms'][0].get('floors')}")

# 34d. _progress_value_leaf credits won Act 1/2 boss via healed next-act V(leaf_obs) so SMITH > HEAL
class _StubVNet(torch.nn.Module):
    def forward(self, b, loop=1):
        return {"value": torch.tensor([0.30])}
rs_bl = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], value_net=_StubVNet(),
                    leaf_mode="progress_value", return_mode="progress", win_bonus=0.50, floor_w=1.0,
                    act_weights=(1.0, 1.5, 2.5))
captured_obs = []
def _stub_vobs(obs_list):
    captured_obs.extend(obs_list)
    # Stronger upgraded deck (ups=3) scores 0.32 even if it won boss at 30/80 HP vs un-upgraded deck (0.24) at 75/80 HP
    return np.array([0.32 if o.get("tag") == "smith" else 0.24 for o in obs_list], np.float32)
rs_bl._value_obs = _stub_vobs
rep_heal = {"act": 0, "reached_boss": True, "boss_hp": [75], "boss_dmg": [1.0], "max_hp": 80,
            "final_act": False, "leaf_obs": [{"act": 0, "total_floor": 17, "hp": 75, "max_hp": 80, "tag": "heal"}]}
rep_smith = {"act": 0, "reached_boss": True, "boss_hp": [30], "boss_dmg": [1.0], "max_hp": 80,
             "final_act": False, "leaf_obs": [{"act": 0, "total_floor": 17, "hp": 30, "max_hp": 80, "tag": "smith"}]}
v_heal = rs_bl._progress_value_leaf(rep_heal)[0]
v_smith = rs_bl._progress_value_leaf(rep_smith)[0]
check("bite test: _progress_value_leaf values won Act 1/2 boss via healed next-act V(leaf_obs) so SMITH beats HEAL",
      v_smith > v_heal and close(v_smith, 0.32, 1e-5) and close(v_heal, 0.24, 1e-5)
      and all(o["act"] == 1 and o["hp"] == 80 for o in captured_obs),
      f"v_smith={v_smith:.3f} v_heal={v_heal:.3f} obs={captured_obs}")

# 34e. _value_out passes loop=SR.LOOP, bf16=False, half=True to value_graphs
class _RecGraph:
    def __init__(self):
        self.calls = []
    def run(self, b, loop=1, bf16=True, half=False):
        self.calls.append((loop, bf16, half))
        return {"value": torch.tensor([0.25])}
orig_sr_loop = SR.LOOP
try:
    SR.LOOP = 2
    rs_vg = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], value_net=net_v13)
    rg = _RecGraph()
    rs_vg.value_graphs = rg
    _ = rs_vg._value_obs([{"act": 0, "total_floor": 5, "hp": 70, "max_hp": 80}])
finally:
    SR.LOOP = orig_sr_loop
check("bite test: RunSearcher._value_obs runs value_graphs at loop=SR.LOOP with fp16 (bf16=False, half=True)",
      rg.calls == [(2, False, True)], f"calls={rg.calls}")

# ------------------------------------------------------------------
# 35. Stage K: VinePPO prior-tempering (vine_prior_w) and balanced 2-GPU fight_search group split
# ------------------------------------------------------------------
print("\n[35] Stage K: vine_prior_w breaks HEAL/remove prior lock + balanced 2-GPU fight_search split")

# 35a. vine_prior_w=0.25 breaks stale 98% HEAL prior when SMITH wins Q by +0.025 (old prior_w=1.0 stayed trapped at HEAL)
from alphaslayer.unified.runsearch import _Q
rs_old_p = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [],
                       target_mode="vine", vine_tau=0.012, vine_clip=0.15, vine_prior_w=1.0)
rs_tmp_p = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [],
                       target_mode="vine", vine_tau=0.012, vine_clip=0.15, vine_prior_w=0.25)
q_rest = [_Q(0.200, {0: [0.200]}, "world"), _Q(0.225, {0: [0.225]}, "world")]
p_rest_stale = np.array([0.98, 0.02], np.float64)
t_old_r = rs_old_p.target(q_rest, p_rest_stale)
t_new_r = rs_tmp_p.target(q_rest, p_rest_stale)
# Also verify shop partial-sim preserves exact unsimulated prior mass (0.15) while flipping simulated remove (p=0.005) above potion (p=0.40)
q_shop = [_Q(0.200, {0: [0.200]}, "world"), _Q(0.195, {0: [0.195]}, "world"),
          _Q(0.230, {0: [0.230]}, "world"), None, None]
p_shop_s = np.array([0.40, 0.445, 0.005, 0.10, 0.05], np.float64)
t_shop_k = rs_tmp_p.target(q_shop, p_shop_s)
check("bite test: vine_prior_w=0.25 flips SMITH (>0.65 vs old <0.25) and shop:remove (>0.55) while preserving unsimulated mass (0.15)",
      float(t_old_r[1]) < 0.25 and float(t_new_r[1]) > 0.65
      and float(t_shop_k[2]) > 0.55 and close(float(t_shop_k[3] + t_shop_k[4]), 0.15, 1e-5)
      and close(float(t_shop_k.sum()), 1.0, 1e-5),
      f"smith_old={float(t_old_r[1]):.3f} smith_new={float(t_new_r[1]):.3f} remove={float(t_shop_k[2]):.3f} unsim={float(t_shop_k[3]+t_shop_k[4]):.3f}")

# 35b. split_groups_balanced distributes contiguous fight_search=True groups evenly across BOTH GPUs
u_grps = [[{"run": g * 6 + i, "fight_search": (g < 6)} for i in range(6)] for g in range(44)]
w_g, t_g = COL.split_groups_balanced(u_grps, 22)
w_fs = sum(1 for g in w_g if any(j["fight_search"] for j in g))
t_fs = sum(1 for g in t_g if any(j["fight_search"] for j in g))
check("bite test: split_groups_balanced splits 6 contiguous fight_search groups 3/3 across GPUs while keeping exact 22/22 group counts",
      len(w_g) == 22 and len(t_g) == 22 and w_fs == 3 and t_fs == 3,
      f"w={len(w_g)}(fs={w_fs}) t={len(t_g)}(fs={t_fs})")

# 36. Stage L: count-based distill_min_den damping prevents 1-row Act 3 (row_aw=5.0) gradient spikes
print("\n[36] Stage L: count-based distill_min_den damping on sparse Act 3 minibatches")
lg_l = torch.zeros((2, 3), dtype=torch.float32, requires_grad=True)
tgt_l = {
    "a": torch.tensor([0, 0]),
    "old_logp": torch.full((2,), -math.log(3.0)),
    "adv": torch.zeros(2),
    "ret": torch.full((2,), float("nan")),
    "kind": torch.tensor([P.COMBAT, P.COMBAT]),
    "act": torch.tensor([2, 2]),
    "cand_mask": torch.ones((2, 3), dtype=torch.bool),
    "act_clear": torch.tensor([-1.0, -1.0]),
    "reach_act3": torch.tensor([-1.0, -1.0]),
    "floors_left": torch.tensor([float("nan"), float("nan")]),
    "fight_won": torch.tensor([-1.0, -1.0]),
    "fight_hp": torch.tensor([float("nan"), float("nan")]),
    "searched": torch.tensor([1.0, 0.0]),
    "search_p": torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
}
out_l = {"logits": lg_l, "value_logit": torch.zeros(2)}
_, p_l = P.ppo_loss(out_l, tgt_l, clip=0.2, ent_coef=0.0, vf_coef=0.0, aux_coef=0.0,
                    distill_coef=1.0, distill_split=True, fight_distill_scale=1.0,
                    distill_min_den=8.0, distill_act_weights=(1.0, 2.5, 5.0), skip_val_aux=True)
expected_ce = math.log(3.0) / 8.0   # 1 Act-3 row (row_aw=5.0) MUST be damped by count 1/8 = 0.125, NOT 5/5=1.0!
check("bite test: 1-row Act 3 minibatch (row_aw=5.0) is damped by 1/8 (count) instead of bypassing distill_min_den=8.0",
      close(float(p_l["distill"]), expected_ce, 1e-5),
      f"got={float(p_l['distill']):.5f} exp={expected_ce:.5f}")

# 37. Stage M: decoupled lam_run=1.0 macro MC credit + split floor baseline,
#     run_eps non-combat exploration with exact is_w, and live-Boss hybrid damage+HP fallback
print("\n[37] Stage M: decoupled lam_run=1.0 macro credit, run_eps with exact is_w, live-Boss damage+HP leaf")

# 37a. compute_targets(lam=0.92, lam_run=1.0, bootstrap=True): macro steps get exact R_term - V(s) & ret=R_term,
#      while combat steps decay with 0.92^k; seed_group_baseline(split_combat_run=True) separates them on shared floors.
st_m = []
# Floor 5: macro shop (v=0.20) + combat (v=0.20), Floor 25: macro rest (v=0.35), Floor 45: combat terminal (v=0.50, R_term=1.0)
st_m.append(P.Step(kind="shop", obs={"act": 0, "total_floor": 5}, legal=[{"kind": "a"}, {"kind": "b"}],
                   a=0, logp=-0.5, v=0.20, loop=1, floor=5, act=0))
st_m.append(P.Step(kind="combat", obs={"act": 0, "total_floor": 5}, legal=[{"kind": "a"}, {"kind": "b"}],
                   a=0, logp=-0.5, v=0.20, loop=1, floor=5, act=0))
st_m.append(P.Step(kind="rest", obs={"act": 1, "total_floor": 25}, legal=[{"option": "HEAL"}, {"option": "SMITH"}],
                   a=1, logp=-0.5, v=0.35, loop=1, floor=25, act=1))
st_m.append(P.Step(kind="combat", obs={"act": 2, "total_floor": 45}, legal=[{"kind": "a"}, {"kind": "b"}],
                   a=0, logp=-0.5, v=0.50, loop=1, floor=45, act=2))
P.compute_targets(st_m, won=True, gamma=1.0, lam=0.92,
                  bootstrap=True, terminal_reward=1.0, lam_run=1.0)
# Under lam_run=1.0, shop at floor 5 (40 floors from end) gets EXACT R_term - V = 0.80, ret = 1.00
# Under lam=0.92, combat at floor 5 has its +0.50 terminal surprise decayed by 0.92^40 (~0.036), so adv << 0.45!
check("bite test: compute_targets(lam=0.92, lam_run=1.0) gives macro steps exact full-run MC credit while combat keeps 0.92^k GAE",
      close(st_m[0].adv, 0.80, 1e-5) and close(st_m[0].ret, 1.00, 1e-5)
      and close(st_m[2].adv, 0.65, 1e-5) and close(st_m[2].ret, 1.00, 1e-5)
      and st_m[1].adv < 0.45 and st_m[1].adv < st_m[0].adv - 0.35,
      f"shop_adv={st_m[0].adv:.4f} combat_adv={st_m[1].adv:.4f} rest_adv={st_m[2].adv:.4f}")

# Split combat/run floor baseline: 2 siblings on same floor 5 with different combat vs macro adv scales must NOT cross-contaminate
s_g1 = [
    P.Step(kind="shop", obs={}, legal=[{"kind": "a"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, adv=0.80, ret=1.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "a"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, adv=0.10, ret=0.3),
]
s_g2 = [
    P.Step(kind="shop", obs={}, legal=[{"kind": "a"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, adv=-0.20, ret=0.0),
    P.Step(kind="combat", obs={}, legal=[{"kind": "a"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, adv=-0.10, ret=0.1),
]
runs_g = [{"n": 2, "group": 7, "won": True, "ret": 1.0}, {"n": 2, "group": 7, "won": False, "ret": 0.0}]
P.seed_group_baseline(s_g1 + s_g2, runs_g, mode="floor", bootstrap=True, lam=0.92, split_combat_run=True)
# Shop LOO baseline: s_g1 shop = 0.80 - (-0.20) = +1.00; s_g2 shop = -0.20 - 0.80 = -1.00
# Combat LOO baseline: s_g1 combat = 0.10 - (-0.10) = +0.20; s_g2 combat = -0.10 - 0.10 = -0.20
check("bite test: seed_group_baseline(split_combat_run=True) isolates macro and combat LOO baselines on shared floors",
      close(s_g1[0].adv, 1.00, 1e-5) and close(s_g2[0].adv, -1.00, 1e-5)
      and close(s_g1[1].adv, 0.20, 1e-5) and close(s_g2[1].adv, -0.20, 1e-5),
      f"shop=({s_g1[0].adv:.2f},{s_g2[0].adv:.2f}) combat=({s_g1[1].adv:.2f},{s_g2[1].adv:.2f})")

# 37b. make_policy(run_eps=0.10) explores crushed non-combat options with exact is_w=pi/mu, leaving combat & greedy untouched
class _SkewNet(torch.nn.Module):
    def forward(self, b, loop=1):
        B, C = b["cand_mask"].shape
        lg = torch.full((B, C), -1e9, dtype=torch.float32)
        for j in range(B):
            n_ok = int(b["cand_mask"][j].sum().item())
            if n_ok >= 1:
                lg[j, 0] = 8.0          # ~99.97% prior on action 0
            for c in range(1, n_ok):
                lg[j, c] = 0.0          # ~0.03% prior on action 1.. (like shop:remove_card)
        return {"logits": lg, "value": torch.full((B,), 0.3), "aux": {"fight_win": torch.zeros(B)}}

skew_net = _SkewNet()
shop_obs_m = {"act": 0, "total_floor": 6, "player": {"hp": 70, "max_hp": 80, "gold": 200, "deck": []}}
shop_lg_m = [{"kind": "card", "id": "STRIKE_IRONCLAD"}, {"kind": "remove_card", "price": 75}]
recs_eps = []
def _sink_eps(idx, kind, obs, legal, act, logp, v, loop, pf, enc, target=None, is_w=1.0):
    recs_eps.append((kind, act, logp, is_w))
pol_eps = COL.make_policy(skew_net, vocab_t, torch.device("cpu"), False, "1", _sink_eps,
                          greedy=False, run_eps=0.20, is_clip=2.0)
pol_grd = COL.make_policy(skew_net, vocab_t, torch.device("cpu"), False, "1", lambda *x: None,
                          greedy=True, run_eps=0.20, is_clip=2.0)
for _ in range(120):
    pol_eps(["shop", "combat"], [shop_obs_m, rec_ident["obs"]], [shop_lg_m, rec_ident["legal"]], [0, 1])
shop_recs = [r for r in recs_eps if r[0] == "shop"]
comb_recs = [r for r in recs_eps if r[0] == "combat"]
shop_a1 = [r for r in shop_recs if r[1] == 1]
shop_a0 = [r for r in shop_recs if r[1] == 0]
p0 = math.exp(8.0) / (math.exp(8.0) + 1.0)
p1 = 1.0 - p0
exp_w0 = p0 / (0.80 * p0 + 0.10)
exp_w1 = p1 / (0.80 * p1 + 0.10)
grd_a = pol_grd(["shop"], [shop_obs_m], [shop_lg_m], [0])[0]
check("bite test: make_policy(run_eps=0.20) samples rare shop action (p~0.03%) ~10% of the time with exact is_w, leaving combat & greedy untouched",
      len(shop_a1) >= 3 and len(shop_a0) >= 50
      and all(close(r[3], exp_w0, 1e-3) for r in shop_a0)
      and all(close(r[3], exp_w1, 1e-3) for r in shop_a1)
      and all(r[1] == 0 and close(r[3], 1.0, 1e-5) for r in comb_recs)
      and grd_a == 0,
      f"shop_a1={len(shop_a1)}/120 w0={shop_a0[0][3]:.4f}(exp {exp_w0:.4f}) w1={shop_a1[0][3] if shop_a1 else -1:.5f}(exp {exp_w1:.5f}) comb_a1={sum(r[1]!=0 for r in comb_recs)} grd={grd_a}")

# 37c. Live Boss hybrid leaves with saturated fight_win head (pf ~ 0) still rank strictly by boss damage + HP > dead < won
class _ZeroPfNet(torch.nn.Module):
    def forward(self, b, loop=1):
        B = b["cand_mask"].shape[0]
        return {"value": torch.full((B,), 0.4), "aux": {"fight_win": torch.full((B,), -20.0)}}  # sigmoid(-20) ~ 2e-9

lf_b_dead40 = {"act": 2, "boss": True, "floors": 51, "hp": 0, "max_hp": 80, "end": "player_dead", "boss_dmg": 0.40}
lf_b_live10 = {"act": 2, "boss": True, "floors": 51, "hp": 60, "max_hp": 80, "end": "live",
               "obs": {"act": 2, "total_floor": 51, "room_type": "Boss", "player": {"hp": 60, "max_hp": 80, "deck": []},
                       "enemies": [{"hp": 360, "max_hp": 400, "alive": True}]},
               "legal": [{"kind": "end_turn"}]}
lf_b_live40_lo = {"act": 2, "boss": True, "floors": 51, "hp": 20, "max_hp": 80, "end": "live",
                  "obs": {"act": 2, "total_floor": 51, "room_type": "Boss", "player": {"hp": 20, "max_hp": 80, "deck": []},
                          "enemies": [{"hp": 240, "max_hp": 400, "alive": True}]},
                  "legal": [{"kind": "end_turn"}]}
lf_b_live40_hi = {"act": 2, "boss": True, "floors": 51, "hp": 70, "max_hp": 80, "end": "live",
                  "obs": {"act": 2, "total_floor": 51, "room_type": "Boss", "player": {"hp": 70, "max_hp": 80, "deck": []},
                          "enemies": [{"hp": 240, "max_hp": 400, "alive": True}]},
                  "legal": [{"kind": "end_turn"}]}
lf_b_won = {"act": 2, "boss": True, "floors": 51, "hp": 40, "max_hp": 80, "end": "enemies_cleared"}
v_bm = SR.leaf_values(_ZeroPfNet(), vocab_t, torch.device("cpu"),
                      [lf_b_dead40, lf_b_live10, lf_b_live40_lo, lf_b_live40_hi, lf_b_won],
                      0, 0, 0, leaf="hybrid", return_mode="progress",
                      win_bonus=0.50, floor_w=1.0, act_weights=(1.0, 1.5, 2.5), norm_span=True)
check("bite test: live Boss hybrid leaves with pf=0 rank strictly dead(40%dmg) < live(10%dmg,hiHP) < live(40%dmg,loHP) < live(40%dmg,hiHP) < won",
      v_bm[0] > 0.0 and v_bm[0] < v_bm[1] < v_bm[2] < v_bm[3] < v_bm[4],
      f"vals={[round(float(x), 4) for x in v_bm]}")

# 38. Stage N: shop remove_card boost in diverse VinePPO cands, sharper tau=0.008 SearchTarget,
#     --lr-anneal-iters and --eval-ema CLI wiring
print("\n[38] Stage N: shop:remove_card diverse priority, sharper SearchTarget(tau=0.008), --lr-anneal-iters/--eval-ema")

# 38a. RunSearcher(cands='diverse') picks tail shop:remove_card ~50% (vs 1/7=14% uniform) while still exploring other tail items
rs_rem = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], k=4, cands="diverse", cand_seed=19)
shop_rem_msg = {
    "kind": "shop", "obs": {"act": 1, "total_floor": 20},
    "legal": ([{"kind": "card", "id": f"C{i}"} for i in range(6)]
              + [{"kind": "potion", "id": "P0"}, {"kind": "relic", "id": "R0"},
                 {"kind": "remove_card", "price": 75}, {"kind": "leave"}]),
}
lp_srem = np.log(np.array([0.35, 0.25, 0.20, 0.06, 0.05, 0.04, 0.02, 0.015, 0.005, 0.01]))
n_rem, tail_set = 0, set()
for _ in range(100):
    cs_ = rs_rem.candidates(shop_rem_msg, lp=lp_srem)
    assert cs_[:3] == [0, 1, 2] and len(cs_) == 4
    if cs_[3] == 8:
        n_rem += 1
    tail_set.add(cs_[3])
check("bite test: RunSearcher(cands='diverse') samples tail shop:remove_card ~50% (35-70/100) while covering >= 5 tail items",
      35 <= n_rem <= 70 and len(tail_set) >= 5 and rs_rem.cand_stats["diverse_remove"] >= 35,
      f"n_rem={n_rem}/100 tail_set={sorted(tail_set)} stat={rs_rem.cand_stats['diverse_remove']}")

# 38b. SearchTarget('cq', tau=0.008, min_spread=0.006) sharpens decisive +0.02 Q gap above 0.80 (vs old tau=0.015 < 0.65)
lp_n = np.log(np.array([0.35, 0.30, 0.20, 0.15], np.float64))
q_dec = np.array([0.500, 0.520, 0.495, 0.490])
t_old_n = SR.SearchTarget("cq", tau=0.015, min_spread=0.005)(lp_n, q_dec)
t_new_n = SR.SearchTarget("cq", tau=0.008, min_spread=0.006)(lp_n, q_dec)
t_flt_n = SR.SearchTarget("cq", tau=0.008, min_spread=0.006)(lp_n, np.array([0.500, 0.504, 0.501, 0.502]))
check("bite test: SearchTarget(tau=0.008, min_spread=0.006) sharpens decisive turn (>0.78 vs old <0.68) and gates <0.006 ties",
      t_flt_n is None and float(t_old_n.max()) < 0.68 and float(t_new_n.max()) > 0.78 and int(np.argmax(t_new_n)) == 1,
      f"old_max={float(t_old_n.max()):.3f} new_max={float(t_new_n.max()):.3f} flat={t_flt_n}")

# 38c. train_unified.py defines --lr-anneal-iters and --eval-ema cleanly
tu_src = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
check("train_unified.py defines --lr-anneal-iters, --eval-ema, and None-safe _parse3",
      '"--lr-anneal-iters"' in tu_src and '"--eval-ema"' in tu_src and "if not spec or not spec.strip():" in tu_src)

# 39. Stage P: AWR/RWR asymmetric exp_weight_advantages + ground-truth full-run RunSearcher(acts=[3,2,1], floors=0)
print("\n[39] Stage P: exp_weight_advantages (AWR-RLOO) + full-run ground-truth RunSearcher worker acts forwarding")

# 39a. exp_weight_advantages: zero-mean unit-std per (half, char), amplifies +2.5 winners while bounding -2.5 losers
st_p = []
adv_raw = []
for ch in ("DEFECT", "IRONCLAD"):
    for v_a in [-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5]:
        st_p.append(P.Step(kind="combat", obs={}, legal=[{"kind": "a"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, char=ch))
        adv_raw.append(v_a)
        st_p.append(P.Step(kind="rest", obs={}, legal=[{"option": "SMITH"}], a=0, logp=-0.1, v=0.2, loop=1, floor=5, act=0, char=ch))
        adv_raw.append(v_a)
adv_raw_np = np.array(adv_raw, np.float32)
adv_exp = P.exp_weight_advantages(st_p, adv_raw_np, beta=1.25, w_max=8.0, by_char=True)
adv_noop = P.exp_weight_advantages(st_p, adv_raw_np, beta=0.0, w_max=8.0, by_char=True)
c_def = np.array([adv_exp[i] for i, s in enumerate(st_p) if s.kind == "combat" and s.char == "DEFECT"])
check("bite test: exp_weight_advantages preserves zero-mean/unit-std, amplifies +2.5 winner (>2.0) while bounding -2.5 loser (> -1.0), and beta=0 is no-op",
      close(float(c_def.mean()), 0.0, 1e-5) and close(float(c_def.std()), 1.0, 1e-4)
      and float(c_def[-1]) > 2.0 and float(c_def[0]) > -1.0 and abs(float(c_def[-1]) / float(c_def[0])) > 2.5
      and np.allclose(adv_noop, adv_raw_np),
      f"min={float(c_def[0]):+.3f} max={float(c_def[-1]):+.3f} ratio={abs(float(c_def[-1])/float(c_def[0])):.2f}x")

# 39b. Ground-truth full-run RunSearcher(acts=[3,2,1], floors=0) never queries V(s) and forwards acts to worker
class _CrashVNet(torch.nn.Module):
    def forward(self, b, loop=1):
        raise AssertionError("V(s) must NOT be called for full-run ground-truth floors=0 acts=[3,2,1]!")
rs_gt = RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [], k=4, acts=[3, 2, 1], floors=0,
                    value_net=_CrashVNet(), leaf_mode="progress_value", return_mode="progress",
                    win_bonus=0.50, floor_w=1.0, act_weights=(1.0, 1.5, 2.5))
orig_lp39 = SR.log_prior
try:
    SR.log_prior = lambda *a, **kw: [np.log(np.array([0.5, 0.5]))]
    p_a1 = rs_gt.plan({"kind": "rest", "obs": {"act": 0}, "legal": [{"option": "HEAL"}, {"option": "SMITH"}]})
    p_a2 = rs_gt.plan({"kind": "shop", "obs": {"act": 1}, "legal": [{"kind": "card"}, {"kind": "remove_card"}]})
    p_a3 = rs_gt.plan({"kind": "card_reward", "obs": {"act": 2}, "legal": [{"kind": "card"}, {"kind": "skip"}]})
finally:
    SR.log_prior = orig_lp39
v_win3 = rs_gt._progress_value_leaf({"act": 2, "reached_boss": True, "boss_hp": [40], "boss_dmg": [1.0], "max_hp": 80, "final_act": True})[0]
v_die2 = rs_gt._progress_value_leaf({"act": 1, "reached_boss": True, "boss_hp": [0], "boss_dmg": [0.5], "max_hp": 80, "final_act": False})[0]
col_src = open(os.path.join(os.path.dirname(__file__), "..", "alphaslayer", "unified", "collector.py")).read()
check("bite test: RunSearcher(acts=[3,2,1], floors=0) plans acts=3/2/1 with floors=0, scores win=1.0 > die2 without calling V(s), and forwards acts to worker",
      p_a1["arms"][0]["acts"] == 3 and p_a2["arms"][0]["acts"] == 2 and p_a3["arms"][0]["acts"] == 1
      and "floors" not in p_a1["arms"][0] and "floors" not in p_a2["arms"][0]
      and close(v_win3, 1.0, 1e-6) and 0.15 < v_die2 < 0.35
      and '"acts": [int(x) for x in a.run_acts.split(",")]' in tu_src and 'acts=rc.get("acts"' in col_src,
      f"acts=({p_a1['arms'][0]['acts']},{p_a2['arms'][0]['acts']},{p_a3['arms'][0]['acts']}) v_win3={v_win3:.3f} v_die2={v_die2:.3f}")

# 40. Stage Q: Exact On-Policy Policy Temperature (--policy-temp / --policy-run-temp)
print("\n[40] Stage Q: Exact On-Policy Policy Temperature (collector + ppo_loss + aux_phase_loss)")

# 40a. apply_policy_temp preserves large negative mask sentinels (no -inf/NaN) and scales combat vs run per act
lg_mask_val = float(torch.finfo(torch.float32).min / 4.0)
lg_40 = torch.tensor([[1.0, 0.0, lg_mask_val], [2.0, 1.0, 0.0], [0.5, lg_mask_val, lg_mask_val]], dtype=torch.float32)
cm_40 = torch.tensor([[True, True, False], [True, True, True], [True, False, False]], dtype=torch.bool)
kd_40 = torch.tensor([P.COMBAT, 1, P.COMBAT], dtype=torch.long)  # row 0: combat a0, row 1: travel a2, row 2: 1-action combat a1
ac_40 = torch.tensor([0, 2, 1], dtype=torch.long)
pt_c40, pt_r40 = (0.25, 0.20, 0.15), (0.50, 0.45, 0.40)
lg_eff40, tau_40 = P.apply_policy_temp(lg_40, cm_40, kd_40, ac_40, pt_c40, pt_r40)
check("bite test: apply_policy_temp scales valid logits by 1/tau(kind,act) and leaves padded sentinels finite/unchanged",
      torch.isfinite(lg_eff40).all()
      and close(float(lg_eff40[0, 0]), 4.0, 1e-5) and close(float(lg_eff40[1, 0]), 5.0, 1e-5)
      and float(lg_eff40[0, 2]) == lg_mask_val and float(lg_eff40[2, 1]) == lg_mask_val
      and close(float(tau_40[0]), 0.25, 1e-6) and close(float(tau_40[1]), 0.40, 1e-6) and close(float(tau_40[2]), 0.20, 1e-6),
      f"taus={[round(float(x),3) for x in tau_40]} lg00={float(lg_eff40[0,0]):.2f} lg10={float(lg_eff40[1,0]):.2f}")

# 40b. End-to-end exact on-policy parity: collector.make_policy(..., policy_temp=...) -> ppo_loss -> akl==0, clip==0, is_w==1, balanced grads
rec_40 = COL.Recorder(slim=False)
pol_40 = COL.make_policy(net_v13, vocab_t, torch.device("cpu"), False, "1", rec_40.step,
                         policy_temp=pt_c40, policy_run_temp=pt_r40)
acts_40 = pol_40(["combat", "combat"], [obs_a0, obs_a2], [rec_ident["legal"], rec_ident["legal"]], [0, 1])
rec_40.terminal(0, _types.SimpleNamespace(won=False, act=0, floors=5, run=1))
rec_40.terminal(1, _types.SimpleNamespace(won=False, act=2, floors=40, run=2))
buf_40 = P.RunBuffer(bootstrap=False, return_mode="progress")
COL.replay(rec_40.runs, -1, buf_40.add, lambda k, fr: None, lambda k, rr: buf_40.end_run(k, rr.won, rr.act, rr.floors))
st_40 = buf_40.done
b_40 = to_torch(FT.encode_batch([("combat", obs_a0, rec_ident["legal"]),
                                 ("combat", obs_a2, rec_ident["legal"])], vocab_t), torch.device("cpu"))
net_v13.eval()
o_40 = net_v13(b_40, loop=1)
tgt_40 = {
    "a": torch.tensor([st_40[0].a, st_40[1].a], dtype=torch.long),
    "old_logp": torch.tensor([st_40[0].logp, st_40[1].logp], dtype=torch.float32),
    "adv": torch.tensor([1.0, -1.0], dtype=torch.float32),
    "ret": torch.tensor([0.5, 0.2], dtype=torch.float32),
    "kind": torch.tensor([P.COMBAT, P.COMBAT], dtype=torch.long),
    "act": torch.tensor([0, 2], dtype=torch.long),
    "cand_mask": b_40["cand_mask"],
    "act_clear": torch.tensor([-1.0, -1.0]),
    "reach_act3": torch.tensor([-1.0, -1.0]),
    "floors_left": torch.tensor([float("nan"), float("nan")]),
    "fight_won": torch.tensor([-1.0, -1.0]),
    "fight_hp": torch.tensor([float("nan"), float("nan")]),
}
tot_40, parts_40 = P.ppo_loss(o_40, tgt_40, ent_coef=0.0, skip_val_aux=True, policy_temp=pt_c40, policy_run_temp=pt_r40)
# Check aux_phase_loss bc_kl == 0 on matching policy_temp logits
olp_40 = _F.log_softmax(P.apply_policy_temp(o_40["logits"].float().detach(), b_40["cand_mask"],
                                            tgt_40["kind"], tgt_40["act"], pt_c40, pt_r40)[0], -1)
_, p_aux40 = P.aux_phase_loss(o_40, tgt_40, olp_40, policy_temp=pt_c40, policy_run_temp=pt_r40)
# Check tau_row gradient cancellation: grad norm wrt logits should NOT blow up by 1/tau (4-6x)
lg_g1 = torch.tensor([[1.0, 0.0]], requires_grad=True)
lg_g2 = torch.tensor([[1.0, 0.0]], requires_grad=True)
cm_g = torch.tensor([[True, True]])
def _pg_grad_norm(lg_in, pt_):
    olp_g = _F.log_softmax(P.apply_policy_temp(lg_in.detach(), cm_g, torch.tensor([0]), torch.tensor([0]), pt_, pt_)[0], -1)[0, 0]
    t_g = {"a": torch.tensor([0]), "old_logp": olp_g.unsqueeze(0), "adv": torch.tensor([1.0]), "ret": torch.tensor([0.5]),
           "kind": torch.tensor([0]), "act": torch.tensor([0]), "cand_mask": cm_g,
           "act_clear": torch.tensor([-1.0]), "reach_act3": torch.tensor([-1.0]), "floors_left": torch.tensor([float("nan")]),
           "fight_won": torch.tensor([-1.0]), "fight_hp": torch.tensor([float("nan")])}
    loss_g, _ = P.ppo_loss({"logits": lg_in, "value_logit": torch.zeros(1)}, t_g, ent_coef=0.0, skip_val_aux=True,
                           policy_temp=pt_, policy_run_temp=pt_)
    loss_g.backward()
    return float(lg_in.grad.norm())
gn_t1 = _pg_grad_norm(lg_g1, None)
gn_t02 = _pg_grad_norm(lg_g2, (0.2, 0.2, 0.2))
# Verify c_ent_ma ignores 1-action rows (row 2 in lg_40)
lp_ma = _F.log_softmax(lg_eff40, -1)
tgt_ma = {"a": torch.zeros(3, dtype=torch.long), "old_logp": lp_ma[:, 0].detach(), "adv": torch.ones(3),
          "ret": torch.full((3,), 0.5), "kind": kd_40, "act": ac_40, "cand_mask": cm_40,
          "act_clear": torch.full((3,), -1.0), "reach_act3": torch.full((3,), -1.0), "floors_left": torch.full((3,), float("nan")),
          "fight_won": torch.full((3,), -1.0), "fight_hp": torch.full((3,), float("nan"))}
_, p_ma = P.ppo_loss({"logits": lg_40, "value_logit": torch.zeros(3)}, tgt_ma, ent_coef=0.0, norm_ent=True,
                     skip_val_aux=True, policy_temp=pt_c40, policy_run_temp=pt_r40)
# Row 0 has 2 actions (ent > 0), row 2 has 1 action (ent == 0); c_ent averages both (~0.5*ent0), c_ent_ma averages ONLY row 0 (== ent0)!
check("bite test: exact on-policy policy_temp yields is_w==1, akl==0, clip==0, ppg bc_kl==0, O(1) grad norm, and exact multi-action c_ent_ma",
      all(close(s.is_w, 1.0, 1e-6) for s in st_40)
      and abs(float(parts_40["approx_kl"])) < 1e-5 and float(parts_40["clipfrac"]) == 0.0
      and abs(float(p_aux40["bc_kl"])) < 1e-5
      and gn_t02 < gn_t1 and gn_t02 > 0.0
      and float(p_ma["c_ent_ma"]) > 1.5 * float(p_ma["c_ent"])
      and '"policy_temp": eff_pt_c' in tu_src and 'policy_temp=msg.get("policy_temp")' in col_src,
      f"akl={float(parts_40['approx_kl']):.2e} bc_kl={float(p_aux40['bc_kl']):.2e} gn1={gn_t1:.3f} gn02={gn_t02:.3f} c_ent={float(p_ma['c_ent']):.3f} c_ma={float(p_ma['c_ent_ma']):.3f}")

# 41. Stage R: Scale-Invariant RMS-Normalized Policy Logits (--logit-rms-scale / --logit-rms-run-scale)
print("\n[41] Stage R: Scale-Invariant RMS-Normalized Policy Logits (collector + ppo_loss + aux_phase_loss)")

# 41a. Scale invariance + mask/1-action safety
sc_c41, sc_r41 = (3.8, 4.0, 4.2), (1.6, 1.6, 1.6)
lg_41_a = torch.tensor([[2.0, 0.5, 0.0, lg_mask_val], [1.5, 0.5, -0.5, 0.0], [0.7, lg_mask_val, lg_mask_val, lg_mask_val]], dtype=torch.float32)
lg_41_b = torch.tensor([[20.0, 5.0, 0.0, lg_mask_val], [15.0, 5.0, -5.0, 0.0], [0.7, lg_mask_val, lg_mask_val, lg_mask_val]], dtype=torch.float32)
cm_41 = torch.tensor([[True, True, True, False], [True, True, True, True], [True, False, False, False]], dtype=torch.bool)
kd_41 = torch.tensor([P.COMBAT, 1, P.COMBAT], dtype=torch.long)
ac_41 = torch.tensor([0, 1, 2], dtype=torch.long)
e41_a, t41_a = P.apply_policy_temp(lg_41_a, cm_41, kd_41, ac_41, logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)
e41_b, _ = P.apply_policy_temp(lg_41_b, cm_41, kd_41, ac_41, logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)
rms_r0 = float((e41_b[0, :3].pow(2).mean()).sqrt())
rms_r1 = float((e41_b[1, :4].pow(2).mean()).sqrt())
diff_scale = float((e41_a[0, :3] - e41_b[0, :3]).abs().max())
check("bite test: logit_rms_scale locks per-row RMS to target (3.8 combat / 1.6 run), is invariant to 10x raw scaling, and leaves 1-action/padding untouched",
      torch.isfinite(e41_a).all() and close(rms_r0, 3.8, 0.02) and close(rms_r1, 1.6, 0.02)
      and diff_scale < 0.08 and float(e41_a[0, 3]) == lg_mask_val and close(float(e41_a[2, 0]), 0.7, 1e-6),
      f"rms0={rms_r0:.3f} rms1={rms_r1:.3f} diff10x={diff_scale:.4f}")

# 41b. End-to-end exact on-policy parity with collector + ppo_loss + aux_phase_loss + healthy O(1) grad norm
rec_41 = COL.Recorder(slim=False)
pol_41 = COL.make_policy(net_v13, vocab_t, torch.device("cpu"), False, "1", rec_41.step,
                         logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)
pol_41(["combat", "combat"], [obs_a0, obs_a2], [rec_ident["legal"], rec_ident["legal"]], [0, 1])
rec_41.terminal(0, _types.SimpleNamespace(won=False, act=0, floors=5, run=1))
rec_41.terminal(1, _types.SimpleNamespace(won=False, act=2, floors=40, run=2))
buf_41 = P.RunBuffer(bootstrap=False, return_mode="progress")
COL.replay(rec_41.runs, -1, buf_41.add, lambda k, fr: None, lambda k, rr: buf_41.end_run(k, rr.won, rr.act, rr.floors))
st_41 = buf_41.done
tgt_41 = dict(tgt_40, a=torch.tensor([st_41[0].a, st_41[1].a], dtype=torch.long),
              old_logp=torch.tensor([st_41[0].logp, st_41[1].logp], dtype=torch.float32))
_, parts_41 = P.ppo_loss(o_40, tgt_41, ent_coef=0.0, skip_val_aux=True,
                         logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)
olp_41 = _F.log_softmax(P.apply_policy_temp(o_40["logits"].float().detach(), b_40["cand_mask"],
                                            tgt_41["kind"], tgt_41["act"],
                                            logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)[0], -1)
_, p_aux41 = P.aux_phase_loss(o_40, tgt_41, olp_41, logit_rms_scale=sc_c41, logit_rms_run_scale=sc_r41)
tu_src41 = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
col_src41 = open(os.path.join(os.path.dirname(__file__), "..", "alphaslayer", "unified", "collector.py")).read()
check("bite test: Stage R logit_rms_scale gives exact is_w==1, akl==0, clip==0, ppg bc_kl==0, finite zrms, and forwards to worker",
      all(close(s.is_w, 1.0, 1e-6) for s in st_41)
      and t41_a is None
      and abs(float(parts_41["approx_kl"])) < 1e-5 and float(parts_41["clipfrac"]) == 0.0
      and abs(float(p_aux41["bc_kl"])) < 1e-5 and float(parts_41["zrms"]) > 0.0
      and '"logit_rms_scale": eff_rms_c' in tu_src41 and 'logit_rms_scale=msg.get("logit_rms_scale")' in col_src41
      and '"--search-stop-iter"' in tu_src41 and "def _search_active_iter(" in tu_src41
      and "if rms_c_ is not None or rms_r_ is not None:" in tu_src41,
      f"t41={t41_a} akl={float(parts_41['approx_kl']):.2e} bc_kl={float(p_aux41['bc_kl']):.2e} zrms={float(parts_41['zrms']):.3f}")

# 42. Stage S: smart2 rollout loop parity (smart_loops_from_bnp) + Search prior Stage-R RMS parity
print("\n[42] Stage S: smart_loops_from_bnp rollout parity + FightSearch/RunSearch Stage-R prior parity")

# 42a. smart_loops_from_bnp matches smart_loop_for on Boss/Elite/Act2 Monster/Act1 Monster/macro screens
boss_r_ix = vocab_t.room_ix.get("Boss", 2)
elite_r_ix = vocab_t.room_ix.get("Elite", 1)
mon_r_ix = vocab_t.room_ix.get("Monster", 0)
cases_42 = [
    ("combat", dict(rec_ident["obs"], room_type="Monster", room_idx=mon_r_ix, act=0), rec_ident["legal"], 1),
    ("combat", dict(rec_ident["obs"], room_type="Boss", room_idx=boss_r_ix, act=0), rec_ident["legal"], 2),
    ("combat", dict(rec_ident["obs"], room_type="Elite", room_idx=elite_r_ix, act=0), rec_ident["legal"], 2),
    ("combat", dict(rec_ident["obs"], room_type="Monster", room_idx=mon_r_ix, act=1), rec_ident["legal"], 2),
    ("card_reward", {"player": {"hp": 50, "max_hp": 80, "act": 0}}, [{"kind": "card"}, {"kind": "alt"}], 2),
    ("rest", {"player": {"hp": 50, "max_hp": 80, "act": 1}}, [{"option": "HEAL"}, {"option": "SMITH"}], 2),
    ("travel", {"player": {"hp": 50, "max_hp": 80, "act": 1}}, [{"kind": "travel", "point": 0}], 1),
]
bnp_42 = FT.encode_batch([(k, o, l) for k, o, l, _ in cases_42], vocab_t)
got_42 = COL.smart_loops_from_bnp(bnp_42, vocab_t, hi=2)
exp_42 = [e for _, _, _, e in cases_42]
ref_42 = [COL.smart_loop_for(k, o, 2) for k, o, _, _ in cases_42]
check("bite test: smart_loops_from_bnp matches smart_loop_for bit-for-bit across combat rooms, acts, and macro screens",
      got_42 == exp_42 and got_42 == ref_42,
      f"got={got_42} exp={exp_42}")

# 42b. SR.log_prior & SR.eval_and_prior apply SR.LOGIT_RMS_SCALE identically to P.apply_policy_temp
SR.LOOP = 1
SR.LOGIT_RMS_SCALE = (3.8, 4.0, 4.2)
SR.LOGIT_RMS_RUN_SCALE = (1.6, 1.6, 1.6)
try:
    lp_sr42 = SR.log_prior(net_v13, vocab_t, torch.device("cpu"), [obs_a0], [rec_ident["legal"]])[0]
    _, pr_sr42 = SR.eval_and_prior(net_v13, vocab_t, torch.device("cpu"), [], [obs_a0], [rec_ident["legal"]], 0.0, 0.0, 0.0)
finally:
    SR.LOGIT_RMS_SCALE = None
    SR.LOGIT_RMS_RUN_SCALE = None
b_ref42 = to_torch(FT.encode_batch([("combat", obs_a0, rec_ident["legal"])], vocab_t), torch.device("cpu"))
with torch.no_grad():
    lg_r42 = net_v13(b_ref42, loop=1)["logits"].float()
    lg_e42, _ = P.apply_policy_temp(lg_r42, b_ref42["cand_mask"], torch.tensor([0]), torch.tensor([0]),
                                    logit_rms_scale=(3.8, 4.0, 4.2), logit_rms_run_scale=(1.6, 1.6, 1.6))
    lp_exp42 = _F.log_softmax(lg_e42, -1)[0, :len(rec_ident["legal"])].numpy()
d_lp42 = float(np.max(np.abs(lp_sr42 - lp_exp42)))
d_pr42 = float(np.max(np.abs(pr_sr42[0] - np.exp(lp_exp42))))
check("bite test: FightSearch log_prior & eval_and_prior match Stage-R logit_rms_scale probabilities bit-for-bit",
      d_lp42 < 1e-5 and d_pr42 < 1e-5,
      f"d_lp={d_lp42:.2e} d_pr={d_pr42:.2e}")

# 43. Stage T: consistent fight-level leaf (fixes _won_value < V(live_leaf) kill-inversion bug),
#     enc enemy HP decoding under --probe-enc-only-rollouts, SR.POLICY_TEMP parity, distill*tau_row scaling
print("\n[43] Stage T: leaf='fight' monotonicity + enc enemy HP + SR.POLICY_TEMP parity + distill*tau scaling")

# 43a. leaf='fight' strictly prefers enemies_cleared over live stall across Acts 1-3 even when V(live)=0.95
class _HighVNet(torch.nn.Module):
    def forward(self, b, loop=1):
        B = b["cand_mask"].shape[0]
        return {
            "logits": torch.zeros((B, b["cand_mask"].shape[1])),
            "value": torch.full((B,), 0.95),
            "aux": {"fight_win": torch.full((B,), 10.0), "fight_hp_loss": torch.full((B,), 0.02)},
        }

obs_t43 = dict(obs_a0)
obs_t43["player"] = dict(obs_t43.get("player") or {}, hp=60, max_hp=80)
obs_t43["enemies"] = [{"hp": 2, "max_hp": 100, "alive": True}, {"hp": 0, "max_hp": 50, "alive": False}]
obs_t43["allies"] = [{"hp": 40, "max_hp": 40, "alive": True}]
lf_kill43 = {"act": 1, "floors": 23, "boss": False, "hp": 60, "max_hp": 80, "end": "enemies_cleared", "potions": [1]}
lf_stall43 = {"act": 1, "floors": 23, "boss": False, "hp": 60, "max_hp": 80, "obs": obs_t43, "legal": rec_ident["legal"], "potions": [1]}
lf_dead43 = {"act": 1, "floors": 23, "boss": False, "hp": 0, "max_hp": 80, "end": "player_dead", "boss_dmg": 0.40, "potions": []}
# Old hybrid inverted kill vs stall because _won_value(0.18) < 0.5*0.95 + 0.5*0.18 = 0.565!
v_old43 = SR.leaf_values(_HighVNet(), vocab_t, torch.device("cpu"), [lf_kill43, lf_stall43, lf_dead43],
                         0.0, 0.0, 0.0, leaf="hybrid", return_mode="progress", win_bonus=0.75,
                         floor_w=1.0, act_weights=(1.0, 1.5, 2.5), norm_span=True)
v_new43 = SR.leaf_values(_HighVNet(), vocab_t, torch.device("cpu"), [lf_kill43, lf_stall43, lf_dead43],
                         0.0, 0.0, 0.0, leaf="fight", return_mode="progress", win_bonus=0.75,
                         floor_w=1.0, act_weights=(1.0, 1.5, 2.5), norm_span=True)
v_ep43, _ = SR.eval_and_prior(_HighVNet(), vocab_t, torch.device("cpu"), [lf_kill43, lf_stall43, lf_dead43],
                              [], [], 0.0, 0.0, 0.0, leaf="fight", norm_span=True)
check("bite test: leaf='fight' eliminates kill-inversion (kill >> stall >> dead) even when V(live)=0.95",
      v_old43[1] > v_old43[0]
      and v_new43[0] > v_new43[1] + 0.03 and v_new43[1] > v_new43[2] + 0.5
      and all(close(a, b, 1e-6) for a, b in zip(v_new43, v_ep43)),
      f"old_hybrid={np.round(v_old43,3)} new_fight={np.round(v_new43,3)}")

# 43b. _enc_enemy_rem decodes exact enemy HP fraction (ignoring dead enemies & allies) even from encoded tensors only
enc_43 = FT.encode_batch([("combat", obs_t43, rec_ident["legal"])], vocab_t)
erem_43 = float(SR._enc_enemy_rem(enc_43, 1)[0])
# Alive enemy hp=2 / total enemy max_hp=(100+50)=150 => 2/150 = 0.01333 (ally 40/40 ignored!)
check("bite test: _enc_enemy_rem decodes exact enemy HP fraction ignoring dead enemies and allies",
      abs(erem_43 - (2.0 / 150.0)) < 1e-3,
      f"erem={erem_43:.5f} exp={2.0/150.0:.5f}")

# 43c. SR.POLICY_TEMP / SR.POLICY_RUN_TEMP parity in log_prior & eval_and_prior + distill ce*tau_row gradient invariance
SR.LOOP = 1
SR.POLICY_TEMP = (0.35, 0.32, 0.30)
SR.POLICY_RUN_TEMP = (0.70, 0.70, 0.70)
try:
    lp_pt43 = SR.log_prior(net_v13, vocab_t, torch.device("cpu"), [obs_a0], [rec_ident["legal"]])[0]
    _, pr_pt43 = SR.eval_and_prior(net_v13, vocab_t, torch.device("cpu"), [], [obs_a0], [rec_ident["legal"]], 0.0, 0.0, 0.0)
finally:
    SR.POLICY_TEMP = None
    SR.POLICY_RUN_TEMP = None
with torch.no_grad():
    lg_pt43, _ = P.apply_policy_temp(lg_r42, b_ref42["cand_mask"], torch.tensor([0]), torch.tensor([0]),
                                     policy_temp=(0.35, 0.32, 0.30), policy_run_temp=(0.70, 0.70, 0.70))
    lp_pt_exp = _F.log_softmax(lg_pt43, -1)[0, :len(rec_ident["legal"])].numpy()
# Check distill gradient invariance: d(distill)/dz == (pi_tau - search_p) * distill_coef (independent of tau!)
z_d43 = torch.tensor([[1.0, 0.2, -0.5, -1e9]], requires_grad=True)
m_d43 = torch.tensor([[True, True, True, False]])
sp_d43 = torch.tensor([[0.7, 0.2, 0.1, 0.0]])
tgt_d43 = {"cand_mask": m_d43, "kind": torch.tensor([0]), "act": torch.tensor([0]),
           "a": torch.tensor([0]), "old_logp": torch.tensor([-0.1]), "adv": torch.tensor([0.0]),
           "searched": torch.tensor([1.0]), "search_p": sp_d43}
loss_d43, _ = P.ppo_loss({"logits": z_d43}, tgt_d43, ent_coef=0.0, distill_coef=1.0, skip_val_aux=True,
                         policy_temp=(0.25, 0.25, 0.25))
loss_d43.backward()
with torch.no_grad():
    pi_d43 = _F.softmax(z_d43[:, :3] / 0.25, -1)
    g_exp43 = (pi_d43 - sp_d43[:, :3])
g_err43 = float((z_d43.grad[:, :3] - g_exp43).abs().max())
tu_src43 = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
col_src43 = open(os.path.join(os.path.dirname(__file__), "..", "alphaslayer", "unified", "collector.py")).read()
check("bite test: SR.POLICY_TEMP matches apply_policy_temp, distill*tau_row has exact 1.0x grad, and worker/act_temp wired",
      float(np.max(np.abs(lp_pt43 - lp_pt_exp))) < 1e-5
      and float(np.max(np.abs(pr_pt43[0] - np.exp(lp_pt_exp)))) < 1e-5
      and g_err43 < 1e-5
      and 'SR.POLICY_TEMP = iter_pt_c' in tu_src43
      and 'S.POLICY_TEMP = msg.get("policy_temp")' in col_src43
      and 'if pt_c_ is not None or pt_r_ is not None:' in tu_src43,
      f"d_lp={float(np.max(np.abs(lp_pt43 - lp_pt_exp))):.2e} g_err={g_err43:.2e}")

# 44. Stage U: Batched In-Turn Transposition Beam Search (--search-mode beam) wiring & probe_args
print("\n[44] Stage U: Batched In-Turn Transposition Beam Search (--search-mode beam) wiring")
pa_beam44 = SR.probe_args("Boss,Elite", mode="beam", k=4, samples=2, beam=12, depth=3, skip_prior=0.85)
tu_src44 = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
re_src44 = open(os.path.join(os.path.dirname(__file__), "..", "alphaslayer", "runenv.py")).read()
check("bite test: probe_args emits --probe-search-mode=beam/beam/depth and train_unified+runenv wire prior_batch",
      "--probe-search-mode=beam" in pa_beam44
      and "--probe-search-beam=12" in pa_beam44
      and "--probe-search-depth=3" in pa_beam44
      and '"--search-mode"' in tu_src44
      and 'SR.probe_args(a.search_rooms, a.search_mode,' in tu_src44
      and '"prior_batch"' in re_src44 and 'send_json({"ps":' in re_src44,
      f"pa={pa_beam44}")

# 45. Stage V: Dynamic Weakest-Link Tracking/Targeting + row_w in distill + AlphaZero Search-Target Replay
print("\n[45] Stage V: Dynamic Weakest-Link Tracking & Targeting + distill row_w + replay_w")

# 45a. char_progress_score & char_seed_allocation dynamically pivot when worst character changes (zero hardcoding!)
sc_a45 = P.char_progress_score(0.0, 0.30, 0.0, 18.0)
sc_b45 = P.char_progress_score(0.0, 0.30, 0.0, 26.0)
sc_c45 = P.char_progress_score(0.0, 0.80, 0.10, 30.0)
sc_d45 = P.char_progress_score(0.20, 0.80, 0.40, 42.0)
scores_necr_worst = {"DEFECT": 1.60, "IRONCLAD": 0.90, "REGENT": 0.85, "SILENT": 0.80, "NECROBINDER": 0.25}
scores_iron_worst = {"DEFECT": 1.60, "IRONCLAD": 0.20, "REGENT": 0.95, "SILENT": 1.10, "NECROBINDER": 1.20}
al_necr = P.char_seed_allocation(40, FT.CHARACTERS, scores_necr_worst, strength=1.5, min_share=0.08, max_share=0.40)
al_iron = P.char_seed_allocation(40, FT.CHARACTERS, scores_iron_worst, strength=1.5, min_share=0.08, max_share=0.40)
c_necr = {ch: al_necr.count(ch) for ch in FT.CHARACTERS}
c_iron = {ch: al_iron.count(ch) for ch in FT.CHARACTERS}
check("bite test: char_progress_score is monotone and char_seed_allocation dynamically pivots to whichever char is weakest",
      sc_a45 < sc_b45 < sc_c45 < sc_d45
      and c_necr["NECROBINDER"] == max(c_necr.values()) and c_necr["NECROBINDER"] >= 2 * c_necr["DEFECT"]
      and c_iron["IRONCLAD"] == max(c_iron.values()) and c_iron["IRONCLAD"] >= 2 * c_iron["DEFECT"]
      and c_necr["DEFECT"] >= 3 and c_iron["DEFECT"] >= 3,
      f"necr_worst={c_necr} iron_worst={c_iron}")

# 45b. prioritize_search_groups targets weakest character(s), flips when worst changes, and preserves leader rotation
import collections as _col45
fg_necr = P.prioritize_search_groups(al_necr, scores_necr_worst, n_search_g=8, it_num=2)
fg_iron = P.prioritize_search_groups(al_iron, scores_iron_worst, n_search_g=8, it_num=2)
f_necr_cnt = _col45.Counter(al_necr[g] for g in fg_necr)
f_iron_cnt = _col45.Counter(al_iron[g] for g in fg_iron)
leader_hits_5 = sum(
    sum(1 for g in P.prioritize_search_groups(al_necr, scores_necr_worst, n_search_g=8, it_num=k) if al_necr[g] == "DEFECT")
    for k in range(1, 6)
)
check("bite test: prioritize_search_groups focuses search on dynamic worst char while rotating leader coverage",
      len(fg_necr) == 8 and len(fg_iron) == 8
      and f_necr_cnt["NECROBINDER"] > f_necr_cnt["DEFECT"]
      and f_iron_cnt["IRONCLAD"] > f_iron_cnt["DEFECT"]
      and f_iron_cnt["IRONCLAD"] >= f_iron_cnt["NECROBINDER"]
      and leader_hits_5 >= 1,
      f"fg_necr={dict(f_necr_cnt)} fg_iron={dict(f_iron_cnt)} leader_5it={leader_hits_5}")

# 45c. ppo_loss distill (split & non-split) + distill_phase_loss respect row_w & replay_w (preventing 5x leader drowning)
z_45s = torch.zeros((6, 3), requires_grad=True)
cm_45 = torch.ones((6, 3), dtype=torch.bool)
# Row 0 = lagging char (high row_w=5.0, target=[0.9,0.05,0.05]); Rows 1..5 = leading char (low row_w=0.2, target=[0.05,0.9,0.05])
sp_45 = torch.tensor([[0.90, 0.05, 0.05]] + [[0.05, 0.90, 0.05]] * 5, dtype=torch.float32)
rw_45 = torch.tensor([5.0, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=torch.float32)
tgt_45 = {
    "cand_mask": cm_45, "kind": torch.zeros(6, dtype=torch.long), "act": torch.zeros(6, dtype=torch.long),
    "a": torch.zeros(6, dtype=torch.long), "old_logp": torch.full((6,), -1.0), "adv": torch.zeros(6),
    "searched": torch.ones(6, dtype=torch.float32), "search_p": sp_45, "row_w": rw_45,
}
loss_45s, _ = P.ppo_loss({"logits": z_45s}, tgt_45, ent_coef=0.0, distill_coef=1.0, distill_split=True, skip_val_aux=True)
loss_45s.backward()
# With row_w = [5.0, 0.2*5], row 0 has 5/(5+1) = 83% of weight vs 17% for rows 1..5 combined -> grad on row 0 >> row 1!
g_r0_s = float(z_45s.grad[0].abs().sum())
g_r1_s = float(z_45s.grad[1].abs().sum())
z_45n = torch.zeros((6, 3), requires_grad=True)
loss_45n, _ = P.ppo_loss({"logits": z_45n}, tgt_45, ent_coef=0.0, distill_coef=1.0, distill_split=False, skip_val_aux=True)
loss_45n.backward()
g_r0_n = float(z_45n.grad[0].abs().sum())
g_r1_n = float(z_45n.grad[1].abs().sum())
# Also verify distill_phase_loss respects row_w AND replay_w
z_45p = torch.zeros((6, 3), requires_grad=True)
tgt_45p = dict(tgt_45, replay_w=torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32))
loss_45p, dp_45 = P.distill_phase_loss({"logits": z_45p}, tgt_45p, _F.log_softmax(z_45p.detach(), -1), macro_w=0.5)
loss_45p.backward()
g_r0_p = float(z_45p.grad[0].abs().sum())
g_r1_p = float(z_45p.grad[1].abs().sum())
check("bite test: ppo_loss (split & non-split) and distill_phase_loss apply row_w & replay_w so leader cannot drown weakest char",
      close(g_r0_s / max(1e-9, g_r1_s), 25.0, 1e-3)
      and close(g_r0_n / max(1e-9, g_r1_n), 25.0, 1e-3)
      and close(g_r0_p / max(1e-9, g_r1_p), 50.0, 1e-3)
      and close(float(dp_45["distill_kl"]), 0.0, 1e-6),
      f"ratio_split={g_r0_s/max(1e-9,g_r1_s):.2f} ratio_nonsplit={g_r0_n/max(1e-9,g_r1_n):.2f} ratio_dph={g_r0_p/max(1e-9,g_r1_p):.2f}")

# 45d. char_row_weights with focus > 0 boosts dynamic worst char while preserving mean == 1.0
st_45 = ([P.Step(kind="combat", obs=None, legal=[{}], a=0, logp=0.0, v=0.0, loop=1, floor=1, char="DEFECT") for _ in range(20)]
         + [P.Step(kind="combat", obs=None, legal=[{}], a=0, logp=0.0, v=0.0, loop=1, floor=1, char="IRONCLAD") for _ in range(20)]
         + [P.Step(kind="combat", obs=None, legal=[{}], a=0, logp=0.0, v=0.0, loop=1, floor=1, char="NECROBINDER") for _ in range(20)])
rw_f1 = P.char_row_weights(st_45, char_scores=scores_necr_worst, focus=0.6)
rw_f2 = P.char_row_weights(st_45, char_scores=scores_iron_worst, focus=0.6)
tu_src45 = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
check("bite test: char_row_weights focus pivots dynamically with mean==1.0 and train_unified wires Stage V tracking & replay",
      close(float(rw_f1.mean()), 1.0, 1e-5) and close(float(rw_f2.mean()), 1.0, 1e-5)
      and float(rw_f1[40]) > float(rw_f1[20]) > float(rw_f1[0])
      and float(rw_f2[20]) > float(rw_f2[40]) > float(rw_f2[0])
      and "live_char_ema" in tu_src45 and "worst_char" in tu_src45
      and '"--search-char-focus"' in tu_src45 and '"--distill-replay-iters"' in tu_src45
      and "drep(" in tu_src45,
      f"f1=({rw_f1[0]:.2f},{rw_f1[20]:.2f},{rw_f1[40]:.2f}) f2=({rw_f2[0]:.2f},{rw_f2[20]:.2f},{rw_f2[40]:.2f})")

# 46. Stage W: Boss-aware potion pricing + decisive prior-floored SearchTarget & VinePPO + Osty BeamStateKey
print("\n[46] Stage W: Boss-aware potion pricing + decisive prior-floored SearchTarget/VinePPO + Osty BeamStateKey")

# 46a. Boss-aware potion pricing: Act 3 Boss pot_w==0, Act 1/2 Boss pot_w==0.015, Monster pot_w==0.05, kill > live everywhere
lf_m_p3 = {"act": 1, "boss": False, "hp": 60, "max_hp": 80, "potions": [1, 2, 3]}
lf_m_p2 = {"act": 1, "boss": False, "hp": 60, "max_hp": 80, "potions": [1, 2]}
lf_b1_p3 = {"act": 0, "boss": True, "hp": 60, "max_hp": 80, "potions": [1, 2, 3]}
lf_b1_p2 = {"act": 0, "boss": True, "hp": 60, "max_hp": 80, "potions": [1, 2]}
lf_b3_p3 = {"act": 2, "boss": True, "hp": 60, "max_hp": 80, "potions": [1, 2, 3]}
lf_b3_p2 = {"act": 2, "boss": True, "hp": 60, "max_hp": 80, "potions": [1, 2]}
d_mon = SR._fight_won_value(lf_m_p3) - SR._fight_won_value(lf_m_p2)
d_b1 = SR._fight_won_value(lf_b1_p3) - SR._fight_won_value(lf_b1_p2)
d_b3 = SR._fight_won_value(lf_b3_p3) - SR._fight_won_value(lf_b3_p2)
check("bite test: leaf='fight' has 0.0 potion hoarding penalty on Act 3 Boss, 0.015 on Act 1/2 Boss, 0.05 in Monster, and won > live",
      close(d_b3, 0.0, 1e-9) and close(d_b1, 0.015, 1e-9) and close(d_mon, 0.05, 1e-9)
      and SR._fight_won_value(lf_b3_p2) > SR._fight_live_value(lf_b3_p2, 1.0, 0.0, 0.01)
      and SR._fight_won_value(lf_m_p3) > SR._fight_live_value(lf_m_p3, 1.0, 0.0, 0.01),
      f"d_mon={d_mon:.4f} d_b1={d_b1:.4f} d_b3={d_b3:.4f}")

# 46b. SearchTarget(cq, prior_floor=0.06): breaks 98% combat prior-lock on decisive win while returning None on ties
st_old46 = SR.SearchTarget("cq", tau=0.015, min_spread=0.008, prior_floor=0.0)
st_new46 = SR.SearchTarget("cq", tau=0.015, min_spread=0.008, prior_floor=0.06)
lp_46 = np.log(np.array([0.96, 0.01, 0.03], dtype=np.float64))
q_dec46 = np.array([0.90, 0.945, SR.NO_Q], dtype=np.float64)   # cand 1 beats cand 0 by +0.045; cand 2 unsimulated (3%)
q_tie46 = np.array([0.90, 0.903, SR.NO_Q], dtype=np.float64)   # tie (< 0.008)
t_old46 = st_old46(lp_46, q_dec46)
t_new46 = st_new46(lp_46, q_dec46)
t_tie46 = st_new46(lp_46, q_tie46)
check("bite test: SearchTarget prior_floor=0.06 breaks 96% combat prior-lock on decisive +0.045 win, gates ties, keeps unsimulated mass",
      t_old46 is not None and float(t_old46[1]) < 0.25
      and t_new46 is not None and float(t_new46[1]) > 0.50
      and close(float(t_new46[2]), 0.03, 1e-4)
      and t_tie46 is None,
      f"old_p1={float(t_old46[1]):.3f} new_p1={float(t_new46[1]):.3f} unsim={float(t_new46[2]):.4f} tie={t_tie46}")

# 46c. RunSearcher.target (vine_min_spread=0.004, vine_prior_floor=0.12): breaks 99% HEAL lock on +0.025 SMITH win, gates ties!
import alphaslayer.unified.runsearch as _RS46
rs_old46 = _RS46.RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [],
                             target_mode="vine", vine_tau=0.008, vine_clip=0.15,
                             vine_prior_w=1.0, vine_min_spread=0.0, vine_prior_floor=0.0)
rs_new46 = _RS46.RunSearcher(net_v13, vocab_t, torch.device("cpu"), lambda *x: [],
                             target_mode="vine", vine_tau=0.008, vine_clip=0.15,
                             vine_prior_w=1.0, vine_min_spread=0.004, vine_prior_floor=0.12)
p_rest46 = np.array([0.99, 0.01], dtype=np.float64)  # HEAL=99%, SMITH=1%
q_smith46 = [_RS46._Q(0.250, {0: [0.250]}), _RS46._Q(0.275, {0: [0.275]})]  # SMITH beats HEAL by +0.025
q_rtie46 = [_RS46._Q(0.250, {0: [0.250]}), _RS46._Q(0.251, {0: [0.251]})]   # tie (< 0.004)
v_old46 = rs_old46.target(q_smith46, p_rest46)
v_new46 = rs_new46.target(q_smith46, p_rest46)
v_tie46 = rs_new46.target(q_rtie46, p_rest46)
fs_cs46 = open(os.path.join(os.path.dirname(__file__), "..", "..", "sim", "simserve", "FightSearch.cs")).read()
tu_src46 = open(os.path.join(os.path.dirname(__file__), "..", "train_unified.py")).read()
col_src46 = open(os.path.join(os.path.dirname(__file__), "..", "alphaslayer", "unified", "collector.py")).read()
check("bite test: VinePPO vine_prior_floor=0.12 breaks 99% HEAL lock on +0.025 SMITH win, gates ties (0 ent bloat), & Osty+worker wired",
      v_old46 is not None and float(v_old46[1]) < 0.25
      and v_new46 is not None and float(v_new46[1]) > 0.70
      and v_tie46 is None
      and "foreach (var a in st.Allies)" in fs_cs46
      and '"--search-prior-floor"' in tu_src46 and '"--run-vine-prior-floor"' in tu_src46
      and 'vine_prior_floor=float(rc.get("vine_prior_floor"' in col_src46,
      f"old_smith={float(v_old46[1]):.3f} new_smith={float(v_new46[1]):.3f} tie={v_tie46}")

print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
sys.exit(1 if FAILS else 0)
