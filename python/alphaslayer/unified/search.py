"""Fight search on the Python side (probe FightSearch / RunServe.SearchTurnAsync).

The probe simulates choices from a restored fight and asks the server three things, all
answered here with the same network:

- ``prior``: the policy's probabilities at the searched decision (they pick the candidates);
- ``roll``: the policy's choice inside a rollout (the rest of the turn; not part of any
  trajectory);
- ``eval``: a value for every leaf. A leaf is the start of the next turn after the enemies
  have acted (turn mode) or the end of the fight. Value = the training potential
  phi = P(win this fight) * (w_act * (act + 1) + w_hp * hp%); a won fight is P = 1 at its final
  hp, a lost one 0.

The decision that follows carries ``q`` (mean leaf value per candidate, -1e9 for the rest).
``improved`` turns it into the search policy pi'(a) ~ pi(a) exp(q(a) / tau) over the
candidates: the AlphaZero-style target the policy is distilled toward (M9), and what search
play picks from.
"""
from __future__ import annotations

import types

import numpy as np
import torch
import torch.nn.functional as F

from alphaslayer.unified import features as FT
from alphaslayer.unified import ppo as P
from alphaslayer.unified.net import to_torch

NO_Q = -1e8          # q below this: the choice was not simulated


def probe_args(rooms: str, mode: str = "turn", k: int = 4, mass: float = 0.95, samples: int = 2,
               cands: int = 12, yield_every: int = 0, frame_suspend: bool = True,
               min_act: int = 0, boss_min_act: int | None = None,
               monster_k: int = 0, monster_samples: int = 0,
               boss1_k: int = 0, boss1_samples: int = 0, boss1_turns: int = 0,
               boss_k: int = 0, boss_samples: int = 0,
               boss3_k: int = 0, boss3_samples: int = 0, boss_all: bool = False,
               turns: int = 1, boss_turns: int = 0, boss3_turns: int = 0,
               skip_prior: float = 0.0, beam: int = 0, depth: int = 0) -> list[str]:
    """Game flags for search in ``rooms`` ("Elite,Boss"; "" = off). frame_suspend: the
    harness polls once per frame while searching (waiting for a settled decision) instead of
    on a 1 ms timer: replays ~2x faster, 3,310/3,310 restores exact."""
    if not rooms:
        return []
    extra = []
    if int(min_act) > 0:
        extra.append(f"--probe-search-min-act={int(min_act)}")
    if boss_min_act is not None:
        extra.append(f"--probe-search-boss-min-act={int(boss_min_act)}")
    if int(monster_k) > 0:
        extra.append(f"--probe-search-monster-k={int(monster_k)}")
    if int(monster_samples) > 0:
        extra.append(f"--probe-search-monster-samples={int(monster_samples)}")
    if int(boss1_k) > 0:
        extra.append(f"--probe-search-boss1-k={int(boss1_k)}")
    if int(boss1_samples) > 0:
        extra.append(f"--probe-search-boss1-samples={int(boss1_samples)}")
    if int(boss1_turns) > 0:
        extra.append(f"--probe-search-boss1-turns={int(boss1_turns)}")
    if int(boss_k) > 0:
        extra.append(f"--probe-search-boss-k={int(boss_k)}")
    if int(boss_samples) > 0:
        extra.append(f"--probe-search-boss-samples={int(boss_samples)}")
    if int(boss3_k) > 0:
        extra.append(f"--probe-search-boss3-k={int(boss3_k)}")
    if int(boss3_samples) > 0:
        extra.append(f"--probe-search-boss3-samples={int(boss3_samples)}")
    if boss_all:
        extra.append("--probe-search-boss-all")
    if int(turns) > 1:
        extra.append(f"--probe-search-turns={int(turns)}")
    if int(boss_turns) > 0:
        extra.append(f"--probe-search-boss-turns={int(boss_turns)}")
    if int(boss3_turns) > 0:
        extra.append(f"--probe-search-boss3-turns={int(boss3_turns)}")
    if float(skip_prior) > 0.0:
        extra.append(f"--probe-search-skip-prior={float(skip_prior)}")
    if int(beam) > 0:
        extra.append(f"--probe-search-beam={int(beam)}")
    if int(depth) > 0:
        extra.append(f"--probe-search-depth={int(depth)}")
    if frame_suspend:
        extra.append("--probe-search-frame-suspend")
    return ["--probe-fight-restore", f"--probe-search={rooms}", f"--probe-search-mode={mode}",
            f"--probe-search-cands={cands}", f"--probe-search-k={k}", f"--probe-search-mass={mass}",
            f"--probe-search-samples={samples}", f"--probe-search-yield-every={yield_every}"] + extra


# core passes of the policy net in fight search (train_unified --loop-policy N sets it): the prior and leaves
# come from the same depth the live policy plays at
LOOP = 1
LOGIT_RMS_SCALE = None
LOGIT_RMS_RUN_SCALE = None
POLICY_TEMP = None
POLICY_RUN_TEMP = None


def _enc_enemy_rem(enc: dict, n_live: int) -> np.ndarray:
    """Exact remaining enemy HP fraction [0, 1] decoded straight from encoded entity tensors
    (side == 1 enemies only, alive > 0.5, symlog-inverted). Works identically whether live leaves
    carry full obs dicts or --probe-enc-only-rollouts Light() dicts (which strip 'enemies')."""
    if n_live <= 0:
        return np.zeros((0,), dtype=np.float64)
    e_ids = np.asarray(enc["ent_ids"][:n_live])
    e_f = np.asarray(enc["ent_f"][:n_live], dtype=np.float64)
    e_m = np.asarray(enc["ent_mask"][:n_live], dtype=bool)
    is_en = e_m & (e_ids[:, :, 2] == 1)
    e_hp = np.where(is_en & (e_f[:, :, 4] > 0.5), np.expm1(np.maximum(0.0, e_f[:, :, 0])), 0.0).sum(axis=1)
    e_mx = np.where(is_en, np.expm1(np.maximum(0.0, e_f[:, :, 1])), 0.0).sum(axis=1)
    has_en = e_mx > 0.0
    return np.where(has_en, np.clip(e_hp / np.maximum(1.0, e_mx), 0.0, 1.0), 0.0)


def _fight_pot_weight(lf: dict) -> float:
    """Boss-aware held-potion weight for leaf='fight' (Stage W):
    - Act 3 Boss (final boss): 0.0 (leftover potions after winning have zero future value!)
    - Act 1/2 Boss: 0.015 (small tie-breaker; never deters drinking a potion to beat a Boss)
    - Monster/Elite: 0.05 (preserves potions in hallways/elites for Boss fights)"""
    is_boss = bool(lf.get("boss", False))
    act = int(lf.get("act", 0) or 0)
    if is_boss and act >= 2:
        return 0.0
    return 0.015 if is_boss else 0.05


def _fight_won_value(lf: dict) -> float:
    """Self-consistent act-invariant fight-level score for enemies_cleared leaves (Stage T/W).
    Strictly beats any live leaf at equal HP/potions so FightSearch can NEVER invert lethal kills."""
    hp_f = min(1.0, max(0.0, float(lf.get("hp", 0) or 0) / max(1.0, float(lf.get("max_hp", 1) or 1))))
    pots = len(lf.get("potions") or ())
    return 1.0 + 0.35 * hp_f + _fight_pot_weight(lf) * pots


def _fight_dead_value(lf: dict) -> float:
    bd = min(1.0, max(0.0, float(lf.get("boss_dmg", 0.0) or 0.0)))
    return 0.25 * bd


def _fight_live_value(lf: dict, p_win: float, rem_hp_loss: float, e_rem: float) -> float:
    obs = lf.get("obs") or {}
    pl = obs.get("player") or {}
    hp_f = min(1.0, max(0.0, float(pl.get("hp", lf.get("hp", 0)) or 0)
                             / max(1.0, float(pl.get("max_hp", lf.get("max_hp", 1)) or 1))))
    rem = min(1.0, max(0.0, float(rem_hp_loss)))
    hp_proj = max(0.0, hp_f - rem)
    pots = len(lf.get("potions") or ())
    e_rem_c = min(1.0, max(0.0, float(e_rem)))
    e_dmg = 1.0 - e_rem_c
    p = min(1.0, max(0.0, float(p_win)))
    # 0.96 ceiling guarantees enemies_cleared (1.0 + 0.35*hp_f + pot_w*pots) strictly dominates stalling
    # by >= +0.04 at equal HP/potions across Act 1, Act 2, and Act 3 regardless of V(run) magnitude.
    win_v = 0.96 + 0.35 * hp_proj + _fight_pot_weight(lf) * pots - 0.14 * e_rem_c
    dead_v = 0.25 * e_dmg + 0.05 * hp_f
    return p * win_v + (1.0 - p) * dead_v


@torch.no_grad()
def log_prior(net, vocab, dev, obs: list, legal: list, kinds: list | None = None) -> list[np.ndarray]:
    """The policy's log-probabilities (fp32), one array per decision (combat unless ``kinds``)."""
    kinds = kinds or ["combat"] * len(obs)
    bnp = FT.encode_batch(list(zip(kinds, obs, legal)), vocab)
    b = to_torch(bnp, dev)
    if net.training:     # .eval() walks every submodule: ~0.8 ms a call
        net.eval()
    lg = net(b, loop=LOOP)["logits"].float()
    if (LOGIT_RMS_SCALE is not None or LOGIT_RMS_RUN_SCALE is not None
            or POLICY_TEMP is not None or POLICY_RUN_TEMP is not None):
        k_t = (b["ctx_ids"][:, 0] - 1).clamp(min=0)
        a_t = (b["ctx_ids"][:, 5] - 1).clamp(0, 2)
        lg, _ = P.apply_policy_temp(lg, b["cand_mask"], k_t, a_t,
                                    policy_temp=POLICY_TEMP,
                                    policy_run_temp=POLICY_RUN_TEMP,
                                    logit_rms_scale=LOGIT_RMS_SCALE,
                                    logit_rms_run_scale=LOGIT_RMS_RUN_SCALE)
    lp = F.log_softmax(lg, -1).cpu().numpy()
    return [lp[j][:len(legal[j])] for j in range(len(obs))]


@torch.no_grad()
def critic_p(fcrit, b: dict, acts: list, pf: np.ndarray) -> np.ndarray:
    """--search-leaf-critic: P(win this fight) at the leaves from critic.FightCritic (smooth in hp,
    enemy hp, incoming...) instead of the fight-win head, which saturates: with the head 80% of
    searched fight decisions had all candidates within 0.003 of each other (logs/upd/qspread.py),
    so pi' was pi plus noise. ``b``: the leaves' encode_batch arrays (numpy)."""
    if fcrit is None or not fcrit.ready or len(acts) == 0:
        return pf
    from alphaslayer.unified.critic import BOSS_ROOM_IX, fight_features_batch
    ci = np.asarray(b["ctx_ids"])[:len(acts)]
    sub = {k: np.asarray(b[k])[:len(acts)] for k in ("ctx_f", "ent_ids", "ent_mask", "ent_f")}
    return fcrit.predict(fight_features_batch(sub), ci, np.asarray(acts), ci[:, 2] == BOSS_ROOM_IX)


PRICE_STATS = {"leaves": 0, "priced": 0, "boss": 0, "potions": 0}   # delivery check (eval prints it)


def potion_terms(price, lf: dict) -> tuple[float, float]:
    """--search-potion-price (logs/upd/potion_price.py): what the leaf's held potions are worth, as
    (added P(win this fight), value after the fight in P(clear an act) units).  Without it a held potion
    is worth nothing at a leaf, so the search drinks whenever that helps at all, early in a boss fight
    (v7: boss P(drink) 0.10 -> 0.21 over 20 iterations, act-2 boss win -0.002 / iteration).  Priced per
    potion type and act from the run value model: V(state) - V(state without it).  Needs the probe's
    leaf "potions" / "boss" (logs/.probe_potleaf.dll); leaves without them get (0, 0)."""
    pots = lf.get("potions")
    if price is not None:
        PRICE_STATS["leaves"] += 1
    if price is None or pots is None:
        return 0.0, 0.0
    PRICE_STATS["priced"] += 1
    PRICE_STATS["boss"] += bool(lf.get("boss"))
    PRICE_STATS["potions"] += len(pots)
    t = price["price"][str(min(2, max(0, int(lf.get("act", 0)))))]
    boss = bool(lf.get("boss"))
    out = t["boss" if boss else "hall"]
    p_out = sum(out.get(str(int(q)), out["default"]) for q in pots)
    if not boss:
        return 0.0, p_out
    inn = t["boss_in"]
    return sum(inn.get(str(int(q)), inn["default"]) for q in pots), p_out


def _won_value(lf, w_hp, w_act, price, leaf="head", return_mode="win", win_bonus=2.0, floor_w=0.5, act_weights=None):
    if leaf in ("value", "hybrid"):
        act = int(lf.get("act", 0))
        is_boss = bool(lf.get("boss", True))
        hp_f = lf["hp"] / max(1, lf["max_hp"])
        if return_mode == "progress":
            won = is_boss and act >= 2
            act_after = min(2, act + 1) if is_boss else act
            floors = int(lf.get("floors", (act + 1) * 17 if is_boss else act * 17 + 8))
            if not is_boss:
                floors = floors + 1
            base = P.run_return(won, act_after, floors, boss_dmg=0.0,
                                mode="progress", win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
            hp_bonus = 0.0 if won else (0.03 if is_boss else 0.06) * hp_f
            return min(1.0, base + hp_bonus)
        if is_boss and act >= 2:
            return 1.0
        return min(0.95, 0.35 * (act + (1 if is_boss else 0.5)) + 0.15 * hp_f)
    return w_act * (lf["act"] + 1) + w_hp * lf["hp"] / max(1, lf["max_hp"]) + w_act * potion_terms(price, lf)[1]


def _dead_value(lf, leaf="head", return_mode="win", win_bonus=2.0, floor_w=0.5, act_weights=None):
    """Partial boss-damage credit on player_dead leaves (Stage F) and live Boss leaves (Stage M) so
    losing Act 2/3 boss lines where fight_win is saturated near 0 still rank higher boss damage and
    surviving HP strictly ahead of lower damage / death, while staying strictly below won leaves."""
    if leaf in ("value", "hybrid") and return_mode == "progress":
        bdmg = float(lf.get("boss_dmg", 0.0) or 0.0)
        hp_f = 0.0
        if bdmg <= 0.0 and lf.get("boss") and isinstance(lf.get("obs"), dict):
            obs = lf["obs"]
            enemies = obs.get("enemies") or []
            tot_mhp = sum(max(0.0, float(e.get("max_hp", 0) or 0)) for e in enemies)
            if tot_mhp > 0.0:
                tot_hp = sum(max(0.0, float(e.get("hp", 0) or 0)) for e in enemies if e.get("alive", True))
                bdmg = min(1.0, max(0.0, 1.0 - tot_hp / tot_mhp))
                pl = obs.get("player") or {}
                hp_f = min(1.0, max(0.0, float(pl.get("hp", 0) or 0) / max(1.0, float(pl.get("max_hp", 1) or 1))))
        if bdmg <= 0.0 and hp_f <= 0.0:
            return 0.0
        act = int(lf.get("act", 0))
        floors = int(lf.get("floors", act * 17 + 8))
        base_r = P.run_return(False, act, floors, boss_dmg=bdmg,
                              mode="progress", win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
        if hp_f > 0.0:
            r0 = P.run_return(False, act, floors, boss_dmg=0.0,
                              mode="progress", win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
            r1 = P.run_return(False, act, floors, boss_dmg=1.0,
                              mode="progress", win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
            # Scale-invariant HP bonus (~10% of boss-damage span) so damage dominates while HP breaks ties
            base_r = base_r + 0.10 * hp_f * max(0.0, r1 - r0)
        return 0.25 * base_r
    return 0.0


def _fight_span(lf, w_hp, w_act, price, leaf="head", return_mode="win",
                win_bonus=2.0, floor_w=0.5, act_weights=None) -> float:
    """Fight-invariant winning reference value (canonical act/boss floor, full HP) so value/hybrid
    leaves normalize cleanly to ~[0, 1] fight-win units across Act 1, Act 2, and Act 3."""
    if leaf not in ("value", "hybrid") or return_mode != "progress":
        return 1.0
    act = int(lf.get("act", 0))
    is_boss = bool(lf.get("boss", True))
    ref = {
        "act": act,
        "boss": is_boss,
        "hp": 1,
        "max_hp": 1,
        "floors": (act + 1) * 17 if is_boss else act * 17 + 8,
    }
    vw = _won_value(ref, w_hp, w_act, price, leaf="value", return_mode=return_mode,
                    win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
    return max(0.15, float(vw))


def _live_value(lf, p, w_hp, w_act, w_fight, price, rem=None):
    """rem: the fraction of max hp the fight is still expected to cost (--search-leaf projected): the
    leaf is valued at the hp it would end the fight with, so dealing damage (a shorter fight) counts
    even where P(win this fight) is ~1."""
    obs = dict(lf["obs"])
    obs.setdefault("act", lf["act"])
    if rem is not None:
        pl = dict(obs.get("player") or {})
        mx = max(1, pl.get("max_hp", 1) or 1)
        pl["hp"] = max(0.0, (pl.get("hp", 0) or 0) - min(1.0, max(0.0, float(rem))) * mx)
        obs["player"] = pl
    p_in, p_out = potion_terms(price, lf)
    p = min(1.0, float(p) + p_in)
    return P.potential("combat", obs, 0.0, w_hp, w_act, w_fight, p) + (1.0 - w_fight * (1.0 - p)) * w_act * p_out


@torch.no_grad()
def leaf_values(net, vocab, dev, leaves: list, w_hp: float, w_act: float, w_fight: float,
                fcrit=None, price=None, leaf: str = "head", graphs=None, half: bool = False,
                return_mode: str = "win", win_bonus: float = 2.0, floor_w: float = 0.5, act_weights=None,
                norm_span: bool = False) -> list[float]:
    vals = [0.0] * len(leaves)
    for j, lf in enumerate(leaves):
        if lf.get("end") == "enemies_cleared":
            vals[j] = (_fight_won_value(lf) if leaf == "fight" else
                       _won_value(lf, w_hp, w_act, price, leaf=leaf, return_mode=return_mode,
                                  win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights))
        elif lf.get("end") == "player_dead":
            vals[j] = (_fight_dead_value(lf) if leaf == "fight" else
                       _dead_value(lf, leaf=leaf, return_mode=return_mode,
                                   win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights))
    live = [j for j, lf in enumerate(leaves) if "obs" in lf]
    if live:
        enc = FT.encode_batch([("combat", leaves[j]["obs"], leaves[j].get("legal", [])) for j in live], vocab)
        if net.training:     # .eval() walks every submodule: ~0.8 ms a call
            net.eval()
        # fp32: in bf16 the small differences between sibling leaves round to exact ties
        out = (graphs.run(enc, loop=LOOP, bf16=False, half=half) if graphs is not None
               else net(to_torch(enc, dev), loop=LOOP))
        if leaf == "fight":
            pf = torch.sigmoid(out["aux"]["fight_win"].float()).cpu().numpy()
            pl = out["aux"]["fight_hp_loss"].float().cpu().numpy()
            e_rem = _enc_enemy_rem(enc, len(live))
            for r, j in enumerate(live):
                vals[j] = _fight_live_value(leaves[j], float(pf[r]), float(pl[r]), float(e_rem[r]))
        elif leaf == "value":
            vv = out["value"].float().cpu().numpy()
            for j, v in zip(live, vv):
                vals[j] = float(v)
        elif leaf == "hybrid":
            vv = out["value"].float().cpu().numpy()
            pf = torch.sigmoid(out["aux"]["fight_win"].float()).cpu().numpy()
            for j, v, p in zip(live, vv, pf):
                vw = _won_value(leaves[j], w_hp, w_act, price, leaf="value", return_mode=return_mode,
                                win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
                vd = _dead_value(leaves[j], leaf="value", return_mode=return_mode,
                                 win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
                vals[j] = 0.5 * float(v) + 0.5 * (float(p) * vw + (1.0 - float(p)) * vd)
        else:
            aux = out["aux"]
            pf = torch.sigmoid(aux["fight_win"].float()).cpu().numpy()
            pl = aux["fight_hp_loss"].float().cpu().numpy() if leaf == "projected" else [None] * len(live)
            pf = critic_p(fcrit, enc, [leaves[j]["act"] for j in live], pf)
            for j, p, r in zip(live, pf, pl):
                vals[j] = _live_value(leaves[j], p, w_hp, w_act, w_fight, price, r)
    if norm_span and leaf != "fight":
        for j, lf in enumerate(leaves):
            vals[j] /= _fight_span(lf, w_hp, w_act, price, leaf=leaf, return_mode=return_mode,
                                   win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
    return vals


@torch.no_grad()
def eval_and_prior(net, vocab, dev, leaves: list, pobs: list, plegal: list, w_hp: float, w_act: float,
                   w_fight: float, half: bool = False, fcrit=None, price=None,
                   leaf: str = "head", graphs=None, return_mode: str = "win",
                   win_bonus: float = 2.0, floor_w: float = 0.5, act_weights=None,
                   norm_span: bool = False) -> tuple[list[float], list[np.ndarray]]:
    """leaf_values(leaves) and the prior (probabilities) of each (pobs, plegal) decision in ONE
    fp32 forward: the server answers both kinds of request with a single network pass.
    half: the pass in fp16 instead. Faster only on big batches (32 rows: 13.1 -> 3.9 ms); the
    server's are ~4 rows, where the casts make it SLOWER (8 rows: 3.66 -> 3.97 ms), so off by
    default. Its 10-bit mantissa keeps sibling leaves apart where bf16's 7 bits tie them (M13
    states: tied pairs fp32 50, fp16 65, bf16 297; pairwise order agrees with fp32 99.91%)."""
    vals = [0.0] * len(leaves)
    for j, lf in enumerate(leaves):
        if lf.get("end") == "enemies_cleared":
            vals[j] = (_fight_won_value(lf) if leaf == "fight" else
                       _won_value(lf, w_hp, w_act, price, leaf=leaf, return_mode=return_mode,
                                  win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights))
        elif lf.get("end") == "player_dead":
            vals[j] = (_fight_dead_value(lf) if leaf == "fight" else
                       _dead_value(lf, leaf=leaf, return_mode=return_mode,
                                   win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights))
    live = [j for j, lf in enumerate(leaves) if "obs" in lf]
    rows = [("combat", leaves[j]["obs"], leaves[j].get("legal", [])) for j in live] + \
           [("combat", o, l) for o, l in zip(pobs, plegal)]
    priors = []
    if rows:
        if net.training:     # .eval() walks every submodule: ~0.8 ms a call
            net.eval()
        enc = FT.encode_batch(rows, vocab)
        if graphs is not None:
            # a recorded graph (fp16 with half): the eager fp32 pass was 11.7 ms, ~25% of the server
            # loop (logs/s1/prof); fp16 graphs are 2.5-4.5x faster than eager fp32 at 4-64 rows with
            # |dP| ~1e-6, far below the search gate's minimum gap
            out = graphs.run(enc, loop=LOOP, bf16=False, half=half)
        else:
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                out = net(to_torch(enc, dev), loop=LOOP)
        if pobs:
            lg_p = out["logits"].float()
            if (LOGIT_RMS_SCALE is not None or LOGIT_RMS_RUN_SCALE is not None
                    or POLICY_TEMP is not None or POLICY_RUN_TEMP is not None):
                ci_t = torch.as_tensor(enc["ctx_ids"], dtype=torch.long, device=lg_p.device)
                cm_t = torch.as_tensor(enc["cand_mask"], dtype=torch.bool, device=lg_p.device)
                lg_p, _ = P.apply_policy_temp(lg_p, cm_t, (ci_t[:, 0] - 1).clamp(min=0),
                                              (ci_t[:, 5] - 1).clamp(0, 2),
                                              policy_temp=POLICY_TEMP,
                                              policy_run_temp=POLICY_RUN_TEMP,
                                              logit_rms_scale=LOGIT_RMS_SCALE,
                                              logit_rms_run_scale=LOGIT_RMS_RUN_SCALE)
            lp = F.log_softmax(lg_p, -1).cpu().numpy()
        else:
            lp = None
        if leaf == "fight":
            if live:
                pf = torch.sigmoid(out["aux"]["fight_win"].float()).cpu().numpy()
                pl = out["aux"]["fight_hp_loss"].float().cpu().numpy()
                e_rem = _enc_enemy_rem(enc, len(live))
                for r, j in enumerate(live):
                    vals[j] = _fight_live_value(leaves[j], float(pf[r]), float(pl[r]), float(e_rem[r]))
        elif leaf == "value":
            vv = out["value"].float().cpu().numpy()
            for r, j in enumerate(live):
                vals[j] = float(vv[r])
        elif leaf == "hybrid":
            vv = out["value"].float().cpu().numpy()
            pf = torch.sigmoid(out["aux"]["fight_win"].float()).cpu().numpy()
            for r, j in enumerate(live):
                vw = _won_value(leaves[j], w_hp, w_act, price, leaf="value", return_mode=return_mode,
                                win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
                vd = _dead_value(leaves[j], leaf="value", return_mode=return_mode,
                                 win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
                vals[j] = 0.5 * float(vv[r]) + 0.5 * (float(pf[r]) * vw + (1.0 - float(pf[r])) * vd)
        else:
            pf = torch.sigmoid(out["aux"]["fight_win"].float()).cpu().numpy()
            pl = out["aux"]["fight_hp_loss"].float().cpu().numpy() if leaf == "projected" else None
            pf = critic_p(fcrit, enc, [leaves[j]["act"] for j in live], pf)
            for r, j in enumerate(live):
                vals[j] = _live_value(leaves[j], pf[r], w_hp, w_act, w_fight, price, None if pl is None else pl[r])
        for r, lg in enumerate(plegal):
            priors.append(np.exp(lp[len(live) + r][:len(lg)]))
    if norm_span and leaf != "fight":
        for j, lf in enumerate(leaves):
            vals[j] /= _fight_span(lf, w_hp, w_act, price, leaf=leaf, return_mode=return_mode,
                                   win_bonus=win_bonus, floor_w=floor_w, act_weights=act_weights)
    return vals, priors


def make_search(net, vocab, dev, roll_policy, w_hp: float = 0.1, w_act: float = 1 / 3,
                w_fight: float = 1.0, half: bool = False, fcrit=None, price=None, leaf: str = "head",
                graphs=None, return_mode: str = "win", win_bonus: float = 2.0, floor_w: float = 0.5,
                act_weights=None, norm_span: bool = False):
    """The object RunPool.run(search=...) answers the probe with. ``roll_policy(obs, legal)``
    returns the rollout choices (the greedy policy, as in play). leaf: "head", "projected"
    (_live_value's rem from the aux fight_hp_loss head, trained on hp still to lose), "value"
    (the learned full-run value head directly), "hybrid", or "fight" (Stage T self-consistent
    act-invariant fight potential with guaranteed enemies_cleared > live monotonicity)."""
    if leaf not in ("head", "projected", "value", "hybrid", "fight"):
        raise ValueError(f"leaf {leaf!r}")
    return types.SimpleNamespace(
        evaluate=lambda leaves: leaf_values(net, vocab, dev, leaves, w_hp, w_act, w_fight, fcrit, price, leaf, graphs,
                                            half, return_mode=return_mode, win_bonus=win_bonus, floor_w=floor_w,
                                            act_weights=act_weights, norm_span=norm_span),
        prior=lambda obs, legal: [np.exp(x) for x in log_prior(net, vocab, dev, obs, legal)],
        eval_prior=lambda leaves, obs, legal: eval_and_prior(net, vocab, dev, leaves, obs, legal,
                                                             w_hp, w_act, w_fight, half, fcrit, price, leaf, graphs,
                                                             return_mode=return_mode, win_bonus=win_bonus,
                                                             floor_w=floor_w, act_weights=act_weights,
                                                             norm_span=norm_span),
        roll=roll_policy)


def improved(lp: np.ndarray, q, tau: float) -> np.ndarray | None:
    """pi'(a) ~ pi(a) exp(q(a) / tau) over the simulated choices (0 elsewhere); None if no
    choice was simulated. ``lp``: the policy's log-probs over the legal choices."""
    q = np.asarray(q, np.float64)[:len(lp)]
    ok = q > NO_Q
    if not ok.any():
        return None
    sc = np.where(ok, np.asarray(lp, np.float64) + np.where(ok, q, 0.0) / tau, -np.inf)
    sc -= sc.max()
    p = np.exp(sc)
    return (p / p.sum()).astype(np.float32)


def make_split_search(net, leaf_net, vocab, dev, roll_policy, w_hp: float = 0.1, w_act: float = 1 / 3,
                      w_fight: float = 1.0):
    """make_search with the leaves valued by ``leaf_net`` (its fight-win head) while ``net`` gives
    the prior and (through ``roll_policy``) the rollouts: a diagnostic hybrid that tells a drifted
    value head from a drifted policy."""
    def eval_prior(leaves, obs, legal):
        return (leaf_values(leaf_net, vocab, dev, leaves, w_hp, w_act, w_fight),
                [np.exp(x) for x in log_prior(net, vocab, dev, obs, legal)] if obs else [])
    return types.SimpleNamespace(
        evaluate=lambda leaves: leaf_values(leaf_net, vocab, dev, leaves, w_hp, w_act, w_fight),
        prior=lambda obs, legal: [np.exp(x) for x in log_prior(net, vocab, dev, obs, legal)],
        eval_prior=eval_prior, roll=roll_policy)


# One-sided Student t critical values for df = 1..30 (beyond: the normal's), for SearchTarget's gate.
_T_CRIT = {
    0.10: [3.078, 1.886, 1.638, 1.533, 1.476, 1.440, 1.415, 1.397, 1.383, 1.372, 1.363, 1.356, 1.350, 1.345, 1.341,
           1.337, 1.333, 1.330, 1.328, 1.325, 1.323, 1.321, 1.319, 1.318, 1.316, 1.315, 1.314, 1.313, 1.311, 1.310],
    0.05: [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753,
           1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697],
    0.025: [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
            2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042],
}
_Z_CRIT = {0.10: 1.282, 0.05: 1.645, 0.025: 1.960}


def t_crit(df: int, alpha: float) -> float:
    tab = _T_CRIT[alpha]
    return tab[df - 1] if df <= len(tab) else _Z_CRIT[alpha]


class SearchTarget:
    """The fight search's training target and acting rule (2026-10-28, stall synthesis Stage 1b).

    ``improved`` (legacy) gives every choice the search did not simulate probability 0, so each
    distillation step moves the prior's last ~5% onto the simulated top-k: a sharpening along the
    policy's own preferences that compounds over iterations (offline: 60-78% of v7/v8's it1 change
    was sharpening along it0's log-probs). And 80% of searched fight decisions tie within 0.003, so
    the tilt of the rest is sample noise (held-out KL rises when it is distilled).

    mode "cq" (completed Q at a fixed scale): pi'(a) ~ pi(a) exp((q(a) - v_mix) / tau), with
    q(a) = v_mix for the choices not simulated, v_mix = the prior-weighted mean of the simulated
    ones; those choices keep their prior ratio to each other.

    mode "cq-gate": the same target, only where the search is sure. The worlds are shared by every
    candidate (paired). The even worlds pick the best candidate b; on the odd worlds,
    d_w = q_b(w) - sum_a pi(a | simulated) q_a(w) must have a one-sided t statistic above the
    df = n_odd - 1 critical value at ``alpha``. Selecting and testing on the same worlds would let
    the best of k noisy means pass (winner's curse); with 2 worlds a t test has no df at all, so the
    gate needs >= 4 worlds per candidate. The target's q comes from the odd worlds too. A decision
    that fails the gate gets no target: it acts from pi and is an ordinary policy-gradient row.
    The mean gain must also reach ``min_gap`` (q units): with shared worlds a 1e-6 edge from the
    saturated fight-win head is perfectly consistent and passes any t test, but tilts pi' by
    ~1e-4 (logs/diag/d3_s16: half the passing decisions had gaps < 3e-5). Such a row would only
    lose its policy-gradient step.
    """

    def __init__(self, mode: str = "cq-gate", tau: float = 0.01, alpha: float = 0.05, min_gap: float = 0.001,
                 min_spread: float = 0.0, prior_floor: float = 0.0):
        if mode not in ("legacy", "cq", "cq-gate"):
            raise ValueError(f"search target mode {mode!r}")
        if alpha not in _T_CRIT:
            raise ValueError(f"gate alpha must be one of {sorted(_T_CRIT)}")
        self.mode, self.tau, self.alpha, self.min_gap = mode, tau, alpha, min_gap
        self.min_spread = float(min_spread)
        self.prior_floor = float(prior_floor)
        self.stats = {"searched": 0, "passed": 0, "failed": 0, "few_worlds": 0, "agree": 0, "flat": 0}

    def __call__(self, lp: np.ndarray, q, q_s=None) -> np.ndarray | None:
        if self.mode == "legacy":
            return improved(lp, q, self.tau)
        lp = np.asarray(lp, np.float64)
        q = np.asarray(q, np.float64)[:len(lp)]
        sim = np.flatnonzero(q > NO_Q)
        if len(sim) < 2:
            return None
        self.stats["searched"] += 1
        pi_s = np.exp(lp[sim] - lp[sim].max())
        pi_s /= pi_s.sum()
        if self.mode == "cq":
            qh = q[sim]
            if self.min_spread > 0.0 and float(qh.max() - qh.min()) < self.min_spread:
                self.stats["flat"] += 1
                return None
        else:
            rows = [q_s[a] if q_s is not None and a < len(q_s) else None for a in sim]
            n = min((len(r) for r in rows if r is not None), default=0)
            if any(r is None for r in rows) or n < 4:
                self.stats["few_worlds"] += 1
                return None
            X = np.array([r[:n] for r in rows], np.float64)          # (simulated choices, worlds)
            sel, est = X[:, 0::2], X[:, 1::2]
            b = int(sel.mean(1).argmax())
            d = est[b] - pi_s @ est                                  # b vs the policy's mix, per world
            m, sd = float(d.mean()), float(d.std(ddof=1))
            ok = m >= self.min_gap and m > 0 and (sd == 0 or m / (sd / np.sqrt(len(d))) > t_crit(len(d) - 1, self.alpha))
            if not ok:
                self.stats["failed"] += 1
                return None
            self.stats["passed"] += 1
            self.stats["agree"] += int(sim[b] == int(lp.argmax()))
            qh = est.mean(1)
        adv = np.zeros(len(lp))
        adv[sim] = qh - pi_s @ qh
        if self.prior_floor > 0.0:
            # Stage W: on decisive searched turns only (after min_spread gate), floor the prior
            # within the simulated candidates so stale 95% habits cannot veto a clear search win
            # (e.g. drinking a potion or playing a 3-card combo), while preserving unsimulated mass.
            p_full = np.exp(lp - lp.max())
            p_full /= max(float(p_full.sum()), 1e-12)
            mass_sim = float(p_full[sim].sum())
            pi_eff = np.maximum(pi_s, self.prior_floor)
            pi_eff /= pi_eff.sum()
            sc_sim = np.log(np.clip(pi_eff, 1e-12, 1.0)) + adv[sim] / self.tau
            sc_sim -= sc_sim.max()
            t_sim = np.exp(sc_sim)
            t_sim /= max(float(t_sim.sum()), 1e-12)
            out_p = p_full.copy()
            if mass_sim <= 1e-12:
                out_p[:] = 0.0
                out_p[sim] = t_sim
            else:
                out_p[sim] = mass_sim * t_sim
            return (out_p / max(float(out_p.sum()), 1e-12)).astype(np.float32)
        sc = lp + adv / self.tau
        sc -= sc.max()
        p = np.exp(sc)
        return (p / p.sum()).astype(np.float32)
