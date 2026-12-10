"""M4 core: run-long trajectories, win-only returns and the PPO loss for the unified model.

Kept free of the game and the environment so the credit math is unit-testable
(tests/test_unified_ppo.py).

Credit, in one place:

  * ONE trajectory per run: combat and run decisions interleaved in the order they happened.
    A fight's last decision bootstraps from V(the decision after the fight), so what a fight
    leaves behind (HP, potions, relic counters, gold) is priced by the value of the state it
    hands to the rest of the run. That is what makes B1-B4 in docs/CAPABILITIES.md learnable.
  * WIN-ONLY reward: 1 at the end of a won run, 0 otherwise. With the default gamma = 1 the
    value target is exactly P(win | state), a probability, matching the sigmoid value head.
  * DISCOUNT per FLOOR, not per decision: the factor between consecutive decisions is
    gamma ** (floors advanced). A fight's ~25 decisions share one floor, so they are not
    discounted against each other. gamma = 1 by default; the flag exists for experiments.
  * SHAPING goes into the ADVANTAGE ONLY, never into the value target. phi(s), zero at the
    terminal, behaves like a crude value estimate:
        run decision:    phi_run = w_act * (act + 1) + w_hp * hp%
        fight decision:  phi = (1 - w_fight * (1 - P(win this fight))) * phi_run
    With w_fight = 1 a fight is worth P(win it) times the run state behind it. That makes phi
    CONTINUOUS across fight boundaries: winning a fight (P -> 1) hands over phi_run unchanged,
    entering one costs (1 - P) * phi_run (its expected risk), and dying (P -> 0) meets the
    terminal 0. With w_act = 1/3, phi_run reaches ~1 at act 3, matching the win reward.

    Continuity matters because of lambda. Potential terms telescope over a whole return, so at
    gamma = 1 they leave the optimal policy unchanged (Ng et al. 1999). But a lambda < 1
    advantage with V = 0 equals -phi(s_t) plus (1 - lambda) times a lambda-weighted average of
    FUTURE potentials, so the policy is pushed toward high average potential over the next
    ~1/(1-lambda) decisions. An additive fight term (the first version) DROPPED at the end of every
    won fight, which paid the policy to prolong fights: entropy rose and act-2 clears fell in
    the `shaped` run. With continuous potentials, finishing sooner costs nothing.
  * BOOTSTRAPPING is optional. M4's first runs showed the run-outcome heads have NEGATIVE
    held-out skill (they memorise runs), and bootstrapping from them feeds value noise into
    every advantage. With bootstrap=False, advantages use V = 0 (lambda-discounted shaped credit
    plus the outcome) and value targets are the realised outcome. The trainer switches
    bootstrapping on only once the value head shows skill on runs it has not seen.
  * GAE with lambda per FLOOR, like gamma. The trace decays by lambda ** (floors advanced), so
    the decisions of one fight (one floor) share credit undecayed. Decaying per DECISION acts
    as a hidden discount on decision count once V = 0: it made a longer fight look better
    whenever the future held a loss, which most runs do, and so it paid the policy to stall.
    Per floor, within a fight the credit is the fight's actual outcome, with the in-fight
    potential as a state baseline; across floors it decays and bootstraps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import features as FT

COMBAT = FT.DKINDS.index("combat")


@dataclass
class Step:
    kind: str
    obs: dict
    legal: list
    a: int
    logp: float
    v: float                        # value head P(win) at rollout
    loop: int                       # loop count used at rollout (replayed in the update)
    floor: int
    phi: float = 0.0                # shaping potential of this state
    p_fight: float | None = None    # P(win this fight) from the model's head (fight decisions)
    # filled in when known
    fight_won: int = -1
    fight_hp: float = float("nan")  # aux label: hp lost in the fight (or still to lose: fight_hp_label), / max hp
    hp: float = float("nan")        # the player's hp at this decision (fight decisions)
    boss_fight: bool = False
    room: str = ""                  # fight decisions: the room type (Monster, Elite, Boss)
    enemy_dmg: float = 0.0          # fraction of enemies' max hp removed at this combat step
    won: int = -1
    act_clear: int = -1
    reach_act3: int = -1
    floors_left: float = float("nan")
    adv: float = 0.0                # shaped GAE advantage (policy)
    ret: float = 0.0                # unshaped lambda-return (value target); NaN = unknown
    act: int = 0
    char: str = ""                  # character name (IRONCLAD, SILENT, DEFECT, NECROBINDER, REGENT)
    enc: object = None              # features._Dec from rollout time (reused by dataset.pack)
    target: object = None           # fight search policy pi' over the legal choices (M9), or None
    is_w: float = 1.0               # decoupled off-policy importance weight min(c, pi_old(a)/mu(a))


def potential(kind: str, obs: dict, w_combat: float, w_hp: float, w_act: float = 0.0,
              w_fight: float = 0.0, p_fight: float | None = None) -> float:
    """phi(s); see the module docstring. ``w_combat`` adds the old (player hp% - enemy hp%)
    term inside fights. It is NOT continuous across fight boundaries, so it defaults off."""
    p = obs.get("player", obs) if kind != "combat" else obs.get("player", {})
    hp = (p.get("hp", 0) or 0) / max(1, p.get("max_hp", 1) or 1)
    phi_run = w_act * (act_of(kind, obs) + 1) + w_hp * hp
    if kind != "combat":
        return phi_run
    pw = 1.0 if p_fight is None else float(p_fight)
    phi = (1.0 - w_fight * (1.0 - pw)) * phi_run
    if w_combat:
        alive = [e for e in (obs.get("enemies") or []) if e.get("alive")]
        ehp = (sum((e.get("hp", 0) or 0) / max(1, e.get("max_hp", 1) or 1) for e in alive)
               / len(alive)) if alive else 0.0
        phi += w_combat * (hp - ehp)
    return phi


def floor_of(kind: str, obs: dict) -> int:
    src = obs if kind == "combat" else obs.get("player", obs)
    return int(src.get("total_floor", obs.get("total_floor", 0)) or 0)


def act_of(kind: str, obs: dict) -> int:
    src = obs if kind == "combat" else obs.get("player", obs)
    return int(src.get("act", obs.get("act", 0)) or 0)


def run_return(won: bool, act_reached: int, floors: int, boss_dmg: float = 0.0,
               mode: str = "win", win_bonus: float = 2.0, floor_w: float = 0.5,
               act_weights: tuple[float, float, float] | None = None) -> float:
    """Scalar full-run terminal return in [0, 1].

    mode="win": binary 1.0 on Act-3 clear, 0.0 otherwise.
    mode="progress": strictly monotone progress-to-win score:
        prog = (act_credit + 0.5 * boss_step * boss_dmg + floor_w * min(1, floors / 51)) / (sum(act_weights) + floor_w)
        R    = (prog + win_bonus * won) / (1 + win_bonus)
    Default act_weights=(1.0, 1.0, 1.0) matches the legacy equal-per-act formula; steeper weights
    such as (1.0, 1.5, 2.5) allocate more value-head resolution and gradient weight to Act 2 & Act 3.
    """
    if mode == "win":
        return float(won)
    if mode != "progress":
        raise ValueError(f"return_mode {mode!r}")
    fprog = min(1.0, max(0.0, float(floors)) / 51.0)
    bdmg = 0.0 if won else min(1.0, max(0.0, float(boss_dmg)))
    fw = max(0.0, float(floor_w))
    if act_weights is None:
        acts = 3.0 if won else float(max(0, min(2, int(act_reached))))
        prog = (acts + 0.5 * bdmg + fw * fprog) / (3.0 + fw)
    else:
        w1, w2, w3 = (max(0.0, float(act_weights[0])), max(0.0, float(act_weights[1])),
                      max(0.0, float(act_weights[2])))
        c_tot = w1 + w2 + w3
        if won:
            act_c, b_step = c_tot, 0.0
        else:
            a = max(0, min(2, int(act_reached)))
            act_c = (0.0, w1, w1 + w2)[a]
            b_step = (w1, w2, w3)[a]
        prog = (act_c + 0.5 * b_step * bdmg + fw * fprog) / max(1e-12, c_tot + fw)
    wb = max(0.0, float(win_bonus))
    return (prog + wb * float(won)) / (1.0 + wb)


def adaptive_return_params(eval_a1: float | None, eval_a2: float | None,
                           base_aw: tuple[float, float, float] | None = None,
                           base_wb: float = 0.5, base_fw: float = 1.0):
    """Smoothly shifts progressive return weights onto Act 2/3 and full-run wins as greedy
    act-clear rates climb (full runs only, no curriculum)."""
    aw0 = tuple(float(x) for x in base_aw) if base_aw is not None else (1.0, 1.5, 2.5)
    wb0, fw0 = float(base_wb), float(base_fw)
    if eval_a1 is None or not math.isfinite(eval_a1):
        return aw0, wb0, fw0
    a1 = float(eval_a1)
    a2 = float(eval_a2) if (eval_a2 is not None and math.isfinite(eval_a2)) else 0.0
    p1 = min(1.0, max(0.0, (a1 - 0.50) / 0.35))
    p2 = min(1.0, max(0.0, (a2 - 0.25) / 0.45))
    aw1, wb1, fw1 = (0.4, 2.0, 3.5), max(wb0, 1.5), min(fw0, 0.5)
    aw2, wb2, fw2 = (0.2, 1.0, 4.0), max(wb1, 4.0), min(fw1, 0.25)
    aw_m = tuple(a + p1 * (b - a) for a, b in zip(aw0, aw1))
    wb_m = wb0 + p1 * (wb1 - wb0)
    fw_m = fw0 + p1 * (fw1 - fw0)
    aw = tuple(round(a + p2 * (b - a), 4) for a, b in zip(aw_m, aw2))
    wb = round(wb_m + p2 * (wb2 - wb_m), 4)
    fw = round(fw_m + p2 * (fw2 - fw_m), 4)
    return aw, wb, fw


def adaptive_act_temp(eval_a1: float | None, eval_a2: float | None,
                      base_temp: tuple[float, float, float] | None = None,
                      base_run_temp: tuple[float, float, float] | None = None):
    """Smoothly sharpens Act 1/2 sampling temperatures as greedy act-clear rates climb so late-act
    training volume scales up automatically from full runs."""
    if eval_a1 is None or not math.isfinite(eval_a1):
        return base_temp, base_run_temp
    a1 = float(eval_a1)
    a2 = float(eval_a2) if (eval_a2 is not None and math.isfinite(eval_a2)) else 0.0
    p1 = min(1.0, max(0.0, (a1 - 0.50) / 0.35))
    p2 = min(1.0, max(0.0, (a2 - 0.25) / 0.45))

    def _lerp3(t0, t1, t2):
        if t0 is None:
            return None
        t1_c = tuple(min(a, b) for a, b in zip(t0, t1))
        t2_c = tuple(min(a, b) for a, b in zip(t1_c, t2))
        tm = tuple(a + p1 * (b - a) for a, b in zip(t0, t1_c))
        return tuple(round(a + p2 * (b - a), 4) for a, b in zip(tm, t2_c))

    t_c = _lerp3(base_temp, (0.35, 0.45, 0.50), (0.25, 0.32, 0.38))
    t_r = _lerp3(base_run_temp, (0.70, 0.80, 0.85), (0.55, 0.65, 0.72))
    return t_c, t_r


def char_progress_score(win: float, a1: float, a2: float, floors: float = 0.0) -> float:
    """Unified per-character progress score for live weakest-link tracking and targeting.
    Weights win >> a2 >> a1 >> floors so early training resolves floor-depth laggards while
    mid/late training smoothly targets Act 1 -> Act 2 -> Act 3 / winrate bottlenecks."""
    fl_n = min(1.0, max(0.0, float(floors)) / 51.0) if math.isfinite(float(floors)) else 0.0
    return float(4.0 * float(win) + 2.0 * float(a2) + 1.0 * float(a1) + 0.15 * fl_n)


def char_seed_allocation(n_seed: int, chars: tuple[str, ...], char_scores: dict[str, float] | None,
                         strength: float = 0.5, min_share: float = 0.10, max_share: float = 0.35) -> list[str]:
    """Allocates ``n_seed`` seed groups across characters, giving lagging classes extra runs
    while keeping every character within [min_share, max_share] share (uniform when char_scores is empty)."""
    k = len(chars)
    if n_seed <= 0 or k == 0:
        return []
    if not char_scores or strength <= 0.0 or n_seed < k:
        return [chars[i % k] for i in range(n_seed)]
    sc = np.array([float(char_scores.get(c, 0.0)) for c in chars], np.float64)
    # Higher deficit (max_score - score) gets higher weight, blended smoothly by strength
    gap = sc.max() - sc
    gmax = float(gap.max())
    if gmax <= 1e-6:
        return [chars[i % k] for i in range(n_seed)]
    raw_w = 1.0 + float(strength) * (gap / max(0.15, gmax))
    frac = raw_w / raw_w.sum()
    lo_s = min(float(min_share), 1.0 / k)
    hi_s = max(float(max_share), 1.0 / k)
    frac = np.clip(frac, lo_s, hi_s)
    frac /= frac.sum()
    counts = np.maximum(1, np.floor(frac * n_seed).astype(int))
    rem = int(n_seed - counts.sum())
    if rem > 0:
        order = np.argsort(-(frac * n_seed - counts))
        for idx in order[:rem]:
            counts[idx] += 1
    elif rem < 0:
        order = np.argsort(-(counts - frac * n_seed))
        for idx in order:
            while rem < 0 and counts[idx] > 1:
                counts[idx] -= 1
                rem += 1
    # Interleave round-robin so rotated search groups still sample all characters evenly
    out: list[str] = []
    left = counts.tolist()
    while len(out) < n_seed:
        for ci, ch in enumerate(chars):
            if left[ci] > 0:
                out.append(ch)
                left[ci] -= 1
                if len(out) >= n_seed:
                    break
    return out


def prioritize_search_groups(seed_chars: list[str], char_scores: dict[str, float] | None,
                             n_search_g: int, it_num: int) -> set[int]:
    """Selects ``n_search_g`` seed group indices for full FightSearch, dynamically prioritizing
    whichever character(s) currently have the lowest progress score while keeping 1 rotating
    coverage slot so no leading character ever loses periodic search maintenance."""
    n_seed = len(seed_chars)
    if n_search_g <= 0 or n_seed == 0:
        return set()
    if n_search_g >= n_seed:
        return set(range(n_seed))
    if not char_scores:
        return {g for g in range(n_seed) if ((g - (it_num - 1) * max(1, n_search_g)) % n_seed) < n_search_g}
    present = sorted(set(seed_chars))
    scores = {ch: float(char_scores.get(ch, 0.0)) for ch in present}
    max_sc = max(scores.values())
    gap_max = max(max_sc - s for s in scores.values())
    if gap_max <= 1e-6:
        return {g for g in range(n_seed) if ((g - (it_num - 1) * max(1, n_search_g)) % n_seed) < n_search_g}
    picked: set[int] = set()
    # 1 rotating coverage slot across all present characters so leaders keep periodic search
    if n_search_g >= 2 and present:
        rot_ch = present[(it_num - 1) % len(present)]
        rot_gs = [g for g, ch in enumerate(seed_chars) if ch == rot_ch]
        if rot_gs:
            picked.add(rot_gs[(it_num - 1) % len(rot_gs)])
    by_ch: dict[str, list[int]] = {}
    for g, ch in enumerate(seed_chars):
        if g not in picked:
            by_ch.setdefault(ch, []).append(g)
    for ch, gs in by_ch.items():
        off = (it_num - 1) % len(gs)
        by_ch[ch] = gs[off:] + gs[:off]
    denom = max(0.15, gap_max)
    def_w = {c: 1.0 + 3.0 * (max_sc - scores[c]) / denom for c in by_ch}
    assigned = {c: (1 if any(seed_chars[g] == c for g in picked) else 0) for c in by_ch}
    ch_order = sorted(by_ch.keys(), key=lambda c: (scores[c], (present.index(c) + it_num) % max(1, len(present))))
    while len(picked) < n_search_g:
        avail = [c for c in ch_order if by_ch[c]]
        if not avail:
            break
        best_c = min(avail, key=lambda c: (assigned[c] / def_w[c], scores[c]))
        picked.add(by_ch[best_c].pop(0))
        assigned[best_c] += 1
    return picked


def distill_phase_loss(out: dict, tgt: dict, old_logp_all: torch.Tensor | None = None,
                       macro_w: float = 0.5,
                       distill_act_weights: tuple[float, float, float] | None = None,
                       policy_temp: tuple[float, float, float] | None = None,
                       policy_run_temp: tuple[float, float, float] | None = None,
                       logit_rms_scale: tuple[float, float, float] | None = None,
                       logit_rms_run_scale: tuple[float, float, float] | None = None):
    """Dedicated batched distillation loss over searched rows (Stage C / Stage V replay): separates
    macro VinePPO targets (kind != COMBAT) and combat FightSearch targets (kind == COMBAT) so rare
    macro rows get exact balanced weight, with optional per-act, per-character (row_w), and replay
    recency (replay_w) weighting."""
    logits = _hi(out["logits"])
    mask = tgt["cand_mask"]
    kind = tgt["kind"]
    logits, tau_row = apply_policy_temp(logits, mask, kind, tgt.get("act"), policy_temp, policy_run_temp,
                                        logit_rms_scale=logit_rms_scale, logit_rms_run_scale=logit_rms_run_scale)
    logp_all = F.log_softmax(logits, -1)
    ce = -(tgt["search_p"] * logp_all.masked_fill(~mask, 0.0)).sum(-1)
    if tau_row is not None:
        ce = ce * tau_row.to(ce.dtype)
    w = tgt["searched"].float()
    has = w > 0
    is_c = kind == COMBAT
    m_c = has & is_c
    m_r = has & (~is_c)
    row_mult = torch.ones_like(ce)
    if distill_act_weights is not None and "act" in tgt:
        aw_d = torch.tensor(distill_act_weights, dtype=ce.dtype, device=ce.device)
        row_mult = row_mult * aw_d[tgt["act"].long().clamp(0, 2)]
    if "row_w" in tgt:
        row_mult = row_mult * tgt["row_w"].to(ce.dtype)
    if "replay_w" in tgt:
        row_mult = row_mult * tgt["replay_w"].to(ce.dtype)
    wc = m_c.float() * row_mult
    wr = m_r.float() * row_mult
    ce_c = (ce * wc).sum() / wc.sum().clamp(min=1e-6)
    ce_r = (ce * wr).sum() / wr.sum().clamp(min=1e-6)
    has_c = m_c.any()
    has_r = m_r.any()
    zero = logits.masked_fill(~mask, 0.0).sum() * 0
    mw = float(macro_w)
    total = torch.where(has_c & has_r, (1.0 - mw) * ce_c + mw * ce_r,
                        torch.where(has_r, ce_r, torch.where(has_c, ce_c, zero)))
    parts = {"distill": total, "distill_macro": ce_r, "distill_combat": ce_c}
    with torch.no_grad():
        if old_logp_all is not None:
            pa = old_logp_all.exp()
            kl = (pa * (old_logp_all - logp_all)).masked_fill(~mask, 0.0).sum(-1)
            parts["distill_kl"] = kl.mean()
        else:
            parts["distill_kl"] = zero
    return total, parts


def compute_targets(steps: list, won: bool, gamma: float = 1.0, lam: float = 0.95,
                    v_end: float = 0.0, phi_end: float = 0.0, bootstrap: bool = True,
                    mc_end: float | None = 0.0, lam_step: float = 1.0,
                    terminal_reward: float | None = None,
                    decouple_lam_step: bool = False,
                    lam_run: float | None = None) -> None:
    """Fills adv (shaped, for the policy) and ret (value target).

    Reward is ``terminal_reward`` (default float(won)) on the last step, else 0. After the last step
    the potential is ``phi_end`` (0 when the run is over) and the value is ``v_end`` (0 when the run
    is over). For an ISOLATED curriculum fight that was won, both describe the post-fight run state,
    so the fight is credited exactly as it would be inside a run; a lost fight ends the run (0, 0).

    bootstrap=True: GAE against the value head; ret is the unshaped lambda-return.
    bootstrap=False: the value head is not used (V = 0 in every TD error), so advantages are
    lambda-discounted shaped credit plus the outcome. ret is the realised return plus
    ``mc_end`` (0 for a finished run; None when unknown, as in an isolated fight, giving NaN).

    lam_step: trace decay between decisions on the SAME floor. When ``decouple_lam_step=True``,
    ``lam_step`` decays only within a floor's combat trace without attenuating the cross-floor
    carry passed back to earlier floors (preventing 0.5**25 credit collapse across fights).
    """
    T = len(steps)
    if T == 0:
        return
    r_term = float(won) if terminal_reward is None else float(terminal_reward)
    a_sh = a_un = 0.0
    a_floor_sh = a_floor_un = 0.0
    use_lam_run = lam_run is not None and abs(float(lam_run) - float(lam)) > 1e-9
    lam_r = float(lam_run) if use_lam_run else float(lam)
    a_run_sh = a_run_un = 0.0
    g = None if mc_end is None else float(mc_end)
    for t in reversed(range(T)):
        s = steps[t]
        last = t == T - 1
        r = r_term if last else 0.0
        if last:
            d, phi_next = 1.0, float(phi_end)
            v_next = float(v_end) if bootstrap else 0.0
            k = 0
        else:
            nxt = steps[t + 1]
            k = max(0, nxt.floor - s.floor)
            d = gamma ** k
            phi_next = nxt.phi
            v_next = nxt.v if bootstrap else 0.0
        v_here = s.v if bootstrap else 0.0
        delta_un = r + d * v_next - v_here
        delta_sh = delta_un + (d * phi_next - s.phi)
        if use_lam_run:
            lk_r = 1.0 if last else (lam_r ** k if k > 0 else 1.0)
            a_run_un = delta_un + d * lk_r * a_run_un
            a_run_sh = delta_sh + d * lk_r * a_run_sh
        if decouple_lam_step:
            if last:
                a_floor_un = delta_un
                a_floor_sh = delta_sh
                a_un = delta_un
                a_sh = delta_sh
            elif k > 0:
                lk_f = lam ** k
                a_floor_un = delta_un + d * lk_f * a_floor_un
                a_floor_sh = delta_sh + d * lk_f * a_floor_sh
                a_un = a_floor_un
                a_sh = a_floor_sh
            else:
                a_floor_un = delta_un + d * a_floor_un
                a_floor_sh = delta_sh + d * a_floor_sh
                if s.kind == "combat":
                    a_un = delta_un + d * lam_step * a_un
                    a_sh = delta_sh + d * lam_step * a_sh
                else:
                    a_un = a_floor_un
                    a_sh = a_floor_sh
        else:
            # lambda decays per floor advanced, not per decision (see the module docstring).
            lk = 1.0 if last else (lam ** k if k > 0 else lam_step)
            a_un = delta_un + d * lk * a_un
            a_sh = delta_sh + d * lk * a_sh
        if use_lam_run and s.kind != "combat":
            s.adv = a_run_sh
            if bootstrap:
                s.ret = min(1.0, max(0.0, a_run_un + s.v))
            else:
                g = None if g is None else r + d * g
                s.ret = float("nan") if g is None else min(1.0, max(0.0, g))
        else:
            s.adv = a_sh
            if bootstrap:
                s.ret = min(1.0, max(0.0, a_un + s.v))
            else:
                g = None if g is None else r + d * g
                s.ret = float("nan") if g is None else min(1.0, max(0.0, g))


def value_skill(steps: list, target: str = "won"):
    """(brier, base brier, skill) of the rollout value predictions against the run outcomes.

    Rollout values were predicted BEFORE these runs' outcomes existed, so this is an honest
    out-of-sample measure. skill = 1 - brier/base: 0 means no better than predicting the base
    rate, and negative means worse. target="ret" scores against s.ret (for --return-mode progress).
    """
    if target == "ret":
        ok = [s for s in steps if s.won >= 0 and math.isfinite(s.v) and math.isfinite(s.ret)]
        ys = np.array([s.ret for s in ok], np.float64)
    else:
        ok = [s for s in steps if s.won >= 0 and math.isfinite(s.v)]     # (a rare non-finite rollout value)
        ys = np.array([s.won for s in ok], np.float64)
    vs = np.array([s.v for s in ok], np.float64)
    if len(ys) == 0:
        return float("nan"), float("nan"), float("nan")
    brier = float(((vs - ys) ** 2).mean())
    base = float(((ys.mean() - ys) ** 2).mean())
    return brier, base, (1.0 - brier / base) if base > 0 else float("nan")


def subsample_run_indices(steps: list, runs: list, n_per_run: int, rng) -> list[int]:
    """Picks up to ``n_per_run`` step indices per run from distinct floors, preventing the value
    and run-aux heads from memorizing ~350 near-duplicate steps of the same run."""
    out = []
    o = 0
    for info in runs:
        n = info["n"]
        if n <= 0:
            continue
        by_floor: dict[int, list[int]] = {}
        for idx in range(o, o + n):
            by_floor.setdefault(steps[idx].floor, []).append(idx)
        floors = list(by_floor.keys())
        rng.shuffle(floors)
        picked = []
        for f in floors[:n_per_run]:
            picked.append(rng.choice(by_floor[f]))
        if len(picked) < min(n_per_run, n):
            used = set(picked)
            rem = [i for i in range(o, o + n) if i not in used]
            rng.shuffle(rem)
            picked.extend(rem[:min(n_per_run, n) - len(picked)])
        out.extend(picked)
        o += n
    return out


class RunBuffer:
    """Per-env open runs; closed runs become training steps with every target filled."""

    def __init__(self, gamma=1.0, lam=0.95, w_combat=0.0, w_hp=0.0, w_act=0.0, w_fight=0.0,
                 bootstrap=True, lam_step=1.0, keep_obs=True, fight_hp_label="total",
                 return_mode="win", win_bonus=2.0, decouple_lam_step=False, floor_w=0.5,
                 act_weights=None, lam_run: float | None = None):
        self.gamma, self.lam, self.lam_step = gamma, lam, lam_step
        self.lam_run = lam_run
        self.return_mode, self.win_bonus, self.floor_w = return_mode, win_bonus, float(floor_w)
        self.act_weights = tuple(float(x) for x in act_weights) if act_weights is not None else None
        self.decouple_lam_step = decouple_lam_step
        # keep_obs=False drops a step's raw observation once it has its encoding (everything
        # computed from obs is filled in here); the obs dicts were most of a 384-run buffer
        self.keep_obs = keep_obs
        self.w_combat, self.w_hp, self.w_act, self.w_fight = w_combat, w_hp, w_act, w_fight
        self.bootstrap = bootstrap
        # aux fight_hp_loss label: "total" = the whole fight's hp loss on every decision of it (a mid-fight
        # state cannot know what was lost before it); "remaining" = hp still to lose from this decision,
        # what the projected search leaf (search.py, --search-leaf projected) needs
        if fight_hp_label not in ("total", "remaining"):
            raise ValueError(f"fight_hp_label {fight_hp_label!r}")
        self.fight_hp_label = fight_hp_label
        self.open: dict[int, list] = {}
        self.fight_open: dict[int, list] = {}
        self.done: list[Step] = []
        self.runs: list[dict] = []

    def add(self, env, kind, obs, legal, a, logp, v, loop, p_fight=None, enc=None, target=None, is_w=1.0):
        pl_o = obs.get("player") if isinstance(obs.get("player"), dict) else {}
        ch = str(obs.get("character") or pl_o.get("character") or "")
        st = Step(kind=kind, obs=obs if (self.keep_obs or enc is None) else None, legal=legal,
                  a=a, logp=logp, v=v, loop=loop, enc=enc, target=target, is_w=float(is_w),
                  floor=floor_of(kind, obs), act=act_of(kind, obs), char=ch, p_fight=p_fight,
                  phi=potential(kind, obs, self.w_combat, self.w_hp, self.w_act,
                                self.w_fight, p_fight))
        self.open.setdefault(env, []).append(st)
        if kind == "combat":
            st.hp = float((obs.get("player") or {}).get("hp", float("nan")) or 0)
            st.room = obs.get("room_type") or ""
            enemies = obs.get("enemies") or []
            tot_mhp = sum(max(0.0, float(e.get("max_hp", 0) or 0)) for e in enemies)
            if tot_mhp > 0:
                tot_hp = sum(max(0.0, float(e.get("hp", 0) or 0)) for e in enemies if e.get("alive", True))
                st.enemy_dmg = min(1.0, max(0.0, 1.0 - tot_hp / tot_mhp))
            self.fight_open.setdefault(env, []).append(st)
        return st

    def end_fight(self, env, won, hp_start, hp_end, max_hp, room):
        for st in self.fight_open.pop(env, []):
            st.fight_won = int(won)
            st.fight_hp = ((st.hp if self.fight_hp_label == "remaining" else hp_start) - hp_end) / max(1, max_hp)
            st.boss_fight = room == "Boss"
            st.room = room or st.room

    def end_run(self, env, won, act_reached, floors):
        steps = self.open.pop(env, [])
        # A run that dies mid-fight may send no fight_end: that fight was lost.
        for st in self.fight_open.pop(env, []):
            st.fight_won = 0
        boss_dmg = 0.0
        if not won:
            for st in reversed(steps):
                if st.kind == "combat":
                    if st.room == "Boss" or st.boss_fight:
                        boss_dmg = st.enemy_dmg
                    break
        r_term = run_return(won, act_reached, floors, boss_dmg=boss_dmg,
                            mode=self.return_mode, win_bonus=self.win_bonus, floor_w=self.floor_w,
                            act_weights=self.act_weights)
        ch = next((s.char for s in steps if s.char), "")
        for st in steps:
            if not st.char and ch:
                st.char = ch
            st.won = int(won)
            st.act_clear = int(won or act_reached > st.act)
            st.reach_act3 = int(won or act_reached >= 2)
            st.floors_left = float(max(0, floors - st.floor))
        compute_targets(steps, won, self.gamma, self.lam, bootstrap=self.bootstrap,
                        lam_step=self.lam_step, terminal_reward=r_term,
                        decouple_lam_step=self.decouple_lam_step, lam_run=self.lam_run)
        self.done.extend(steps)
        self.runs.append({"won": int(won), "act": act_reached, "floors": floors,
                          "n": len(steps), "ret": r_term, "boss_dmg": boss_dmg, "char": ch})

    def drop_env(self, env):
        """An env's game process died mid-run and is being relaunched: its unfinished run has
        no outcome, and the relaunched process's steps must not be appended to it."""
        self.open.pop(env, None)
        self.fight_open.pop(env, None)

    def drop_open(self):
        """Runs cut off by a collection deadline have no outcome; they are dropped, not guessed."""
        self.open.clear()
        self.fight_open.clear()


# ---- loss -------------------------------------------------------------------------------------

def _hi(x: torch.Tensor) -> torch.Tensor:
    """Upcasts bf16/fp16 outputs to float32 for the loss; leaves float32/float64 untouched, so the
    loss is computed at no lower precision than the rollout's log-probs were."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def group_mean(per_row: torch.Tensor, kind: torch.Tensor, run_weight: float = 0.5,
               kind_weight: str = "equal", row_w: torch.Tensor | None = None):
    """Combat rows and run rows count equally (combat is ~80% of decisions). Within the run half:

      equal  each decision kind counts equally (r5's per-kind loss). shaped3 showed the cost:
             a campfire (~5% of steps) pulls as hard as all travel, so with noisy advantages the
             rare kinds random-walk (rest entropy 0.00 -> 0.52 with its top action unchanged)
      flat   each DECISION counts equally: standard PPO; a kind's gradient, and its noise, scale
             with how often it occurs
      sqrt   kinds weighted by sqrt(count): in between
    """
    # Per-kind sums and counts by index_add over the fixed kind list: no .unique(), no
    # boolean indexing, no .item() -- the earlier version synchronised with the GPU several
    # times per call, three calls per minibatch (6.6 s of a profiled 2-iteration run).
    K = len(FT.DKINDS)
    rw = torch.ones_like(per_row) if row_w is None else row_w.to(per_row.dtype)
    cnt = torch.zeros(K, device=per_row.device, dtype=per_row.dtype).index_add_(0, kind, rw)
    sm = torch.zeros(K, device=per_row.device, dtype=per_row.dtype).index_add_(0, kind, per_row * rw)
    means = sm / cnt.clamp(min=1e-12)
    run_k = (cnt > 0) & (torch.arange(K, device=per_row.device) != COMBAT)
    if kind_weight == "equal":
        w = run_k.to(per_row.dtype)
    elif kind_weight == "flat":
        w = cnt * run_k
    else:
        w = cnt.sqrt() * run_k
    r = (means * w).sum() / w.sum().clamp(min=1e-12)
    c = means[COMBAT]
    has_c, has_r = cnt[COMBAT] > 0, run_k.any()
    zero = per_row.sum() * 0
    return torch.where(has_c & has_r, (1 - run_weight) * c + run_weight * r,
                       torch.where(has_c, c, torch.where(has_r, r, zero)))


AUX_PARTS = ("act_clear", "reach_act3", "floors_left", "fight_win", "fight_hp")


def hl_gauss_targets(y: torch.Tensor, n_bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Farebrother et al. (ICML 2024) HL-Gauss histogram targets for y in [0, 1] over n_bins bins."""
    w = 1.0 / (n_bins - 1)
    sigma = sigma_ratio * w
    edges = torch.linspace(-0.5 * w, 1.0 + 0.5 * w, n_bins + 1, device=y.device, dtype=torch.float32)
    yc = y.float().clamp(0.0, 1.0).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - yc) / (sigma * math.sqrt(2.0))))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    return probs / probs.sum(-1, keepdim=True).clamp(min=1e-12)


def _masked_mean(per: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Sync-free masked mean (0 when m is all-False, stays in autograd graph)."""
    mf = m.to(per.dtype)
    return (per * mf).sum() / mf.sum().clamp(min=1.0)


def value_aux_parts(out: dict, tgt: dict, zero: torch.Tensor) -> dict:
    """The value loss (HL-Gauss CE if multi-bin, else BCE) and the aux losses (masked where unknown).
    Uses sync-free masked reductions (no .any() or boolean indexing) so the GPU never stalls."""
    parts = {}
    ret = tgt["ret"]
    vm = ~torch.isnan(ret)               # unknown value targets (isolated fights, no bootstrap)
    safe_ret = torch.where(vm, ret, torch.zeros_like(ret))
    if "value_logits" in out:
        vl = _hi(out["value_logits"])
        p_tgt = hl_gauss_targets(safe_ret, vl.shape[-1])
        per_v = -(p_tgt * F.log_softmax(vl, -1)).sum(-1)
        parts["value"] = _masked_mean(per_v, vm)
    else:
        per_v = F.binary_cross_entropy_with_logits(_hi(out["value_logit"]), safe_ret, reduction="none")
        parts["value"] = _masked_mean(per_v, vm)
    aux = out["aux"]
    # Run-level labels are absent (-1 / NaN) on isolated curriculum fights; mask them.
    def bce(head, lab):
        m = lab >= 0
        safe_lab = torch.where(m, lab, torch.zeros_like(lab))
        per = F.binary_cross_entropy_with_logits(_hi(aux[head]), safe_lab, reduction="none")
        return _masked_mean(per, m)
    parts["act_clear"] = bce("act_clear", tgt["act_clear"])
    parts["reach_act3"] = bce("reach_act3", tgt["reach_act3"])
    fl_t = tgt["floors_left"]
    fl = ~torch.isnan(fl_t)
    safe_fl = torch.where(fl, fl_t / 51.0, torch.zeros_like(fl_t))
    parts["floors_left"] = _masked_mean((_hi(aux["floors_left"]) - safe_fl).square(), fl)
    parts["fight_win"] = bce("fight_win", tgt["fight_won"])
    hm_t = tgt["fight_hp"]
    hm = ~torch.isnan(hm_t)
    safe_hm = torch.where(hm, hm_t, torch.zeros_like(hm_t))
    parts["fight_hp"] = _masked_mean((_hi(aux["fight_hp_loss"]) - safe_hm).square(), hm)
    return parts


def apply_policy_temp(logits: torch.Tensor, mask: torch.Tensor, kind: torch.Tensor,
                      act: torch.Tensor | None = None,
                      policy_temp: tuple[float, float, float] | None = None,
                      policy_run_temp: tuple[float, float, float] | None = None,
                      logit_rms_scale: tuple[float, float, float] | None = None,
                      logit_rms_run_scale: tuple[float, float, float] | None = None,
                      logit_rms_eps: float = 0.15) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transforms valid policy logits for exact on-policy sharpness control (is_w == 1.0).

    Mode 1 (Stage R, preferred): ``logit_rms_scale`` / ``logit_rms_run_scale`` applies scale-invariant
    per-row centered valid-logit RMS normalization:
        z_eff = scale(kind, act) * (z - mean(z_valid)) / sqrt(mean((z - mean)^2) + eps^2)
    on rows with >=2 legal actions (1-action and padded entries untouched). Guarantees exact
    scale invariance so logit magnitude can never collapse or explode. Returns pg_scale = None
    (or 1/sqrt(scale) if desired by caller; returned tensor is scale_row for logging/balancing).

    Mode 2 (Stage Q): ``policy_temp`` / ``policy_run_temp`` divides valid logits by tau(kind, act).
    """
    if logit_rms_scale is not None or logit_rms_run_scale is not None:
        sc = tuple(float(x) for x in (logit_rms_scale if logit_rms_scale is not None else (1.0, 1.0, 1.0)))
        sr = tuple(float(x) for x in (logit_rms_run_scale if logit_rms_run_scale is not None else sc))
        sc_t = torch.tensor(sc, dtype=logits.dtype, device=logits.device).clamp(min=0.1)
        sr_t = torch.tensor(sr, dtype=logits.dtype, device=logits.device).clamp(min=0.1)
        ac = act.long().clamp(0, 2) if act is not None else torch.zeros_like(kind, dtype=torch.long)
        scale = torch.where(kind == COMBAT, sc_t[ac], sr_t[ac])
        n_leg = mask.sum(-1, keepdim=True).to(logits.dtype)
        z_valid = logits.masked_fill(~mask, 0.0)
        z_mean = z_valid.sum(-1, keepdim=True) / n_leg.clamp(min=1.0)
        z_c = (logits - z_mean).masked_fill(~mask, 0.0)
        rms = ((z_c * z_c).sum(-1, keepdim=True) / n_leg.clamp(min=1.0) + float(logit_rms_eps) ** 2).sqrt()
        z_norm = scale.unsqueeze(-1) * (z_c / rms)
        active = mask & (n_leg > 1.5)
        scaled = torch.where(active, z_norm, logits)
        # Keep raw PG magnitude (no rsqrt shrinkage): (scale / rms) * (1 - p_top1) is already O(0.4-0.7)
        return scaled, None
    if policy_temp is None and policy_run_temp is None:
        return logits, None
    tc = tuple(float(x) for x in (policy_temp if policy_temp is not None else (1.0, 1.0, 1.0)))
    tr = tuple(float(x) for x in (policy_run_temp if policy_run_temp is not None else tc))
    tc_t = torch.tensor(tc, dtype=logits.dtype, device=logits.device).clamp(min=0.05)
    tr_t = torch.tensor(tr, dtype=logits.dtype, device=logits.device).clamp(min=0.05)
    ac = act.long().clamp(0, 2) if act is not None else torch.zeros_like(kind, dtype=torch.long)
    tau = torch.where(kind == COMBAT, tc_t[ac], tr_t[ac])
    scaled = torch.where(mask, logits / tau.unsqueeze(-1), logits)
    return scaled, tau


def aux_phase_loss(out: dict, tgt: dict, old_logp_all: torch.Tensor, vf_coef: float = 0.5,
                   aux_coef: float = 0.25, bc_coef: float = 1.0, run_weight: float = 0.5,
                   kind_weight: str = "flat",
                   policy_temp: tuple[float, float, float] | None = None,
                   policy_run_temp: tuple[float, float, float] | None = None,
                   logit_rms_scale: tuple[float, float, float] | None = None,
                   logit_rms_run_scale: tuple[float, float, float] | None = None):
    """PPG's auxiliary phase (Cobbe et al. 2020): the value and aux losses through the whole
    network, plus bc_coef * KL(pi_old || pi) toward the policy as the phase began, so fitting
    them does not move the policy."""
    logits = _hi(out["logits"])
    mask = tgt["cand_mask"]
    logits_eff, _ = apply_policy_temp(logits, mask, tgt["kind"], tgt.get("act"), policy_temp, policy_run_temp,
                                      logit_rms_scale=logit_rms_scale, logit_rms_run_scale=logit_rms_run_scale)
    logp_all = F.log_softmax(logits_eff, -1)
    zero = _hi(out["value_logit"]).sum() * 0
    parts = value_aux_parts(out, tgt, zero)
    pa = old_logp_all.exp()
    kl = (pa * (old_logp_all - logp_all)).masked_fill(~mask, 0.0).sum(-1)
    parts["bc_kl"] = group_mean(kl, tgt["kind"], run_weight, kind_weight)
    total = vf_coef * parts["value"] + aux_coef * sum(parts[k] for k in AUX_PARTS) + bc_coef * parts["bc_kl"]
    return total, parts


def ppo_loss(out: dict, tgt: dict, clip: float = 0.2, ent_coef: float = 0.01,
             vf_coef: float = 0.5, aux_coef: float = 0.25, run_weight: float = 0.5,
             anchor_logp: torch.Tensor | None = None, kl_coef: float = 0.0,
             kind_weight: str = "equal", kl_run_mult: float = 1.0, distill_coef: float = 0.0,
             norm_ent: bool = False, run_uni_kl: float = 0.0, run_logit_l2: float = 0.0,
             combat_ent_coef: float | None = None, skip_val_aux: bool = False,
             act_ent_mult: tuple[float, float, float] | None = None,
             distill_min_den: float = 1.0, distill_split: bool = False,
             fight_distill_scale: float = 1.0,
             distill_act_weights: tuple[float, float, float] | None = None,
             policy_temp: tuple[float, float, float] | None = None,
             policy_run_temp: tuple[float, float, float] | None = None,
             logit_rms_scale: tuple[float, float, float] | None = None,
             logit_rms_run_scale: tuple[float, float, float] | None = None):
    """PPO clipped surrogate + value BCE + aux + optional KL toward an anchor policy.

    tgt: a (B,) chosen action, old_logp (B,), adv (B,) already normalised, ret (B,) in [0,1],
    kind (B,), and the aux labels as in train_distill.

    kl_run_mult scales the anchor KL on RUN decisions only. Combat gets dense credit from every
    fight; a run decision's advantage is mostly the luck of the rest of the run, and long1
    showed the result at a shared KL: combat held (KL 0.06) while shop entropy went
    0.65 -> 0.85 in 20 iterations with no change in outcomes. parts["kl"] stays unweighted.
    """
    logits = _hi(out["logits"])
    mask = tgt["cand_mask"]
    kind = tgt["kind"]
    logits_eff, tau_row = apply_policy_temp(logits, mask, kind, tgt.get("act"), policy_temp, policy_run_temp,
                                            logit_rms_scale=logit_rms_scale,
                                            logit_rms_run_scale=logit_rms_run_scale)
    logp_all = F.log_softmax(logits_eff, -1)
    logp = logp_all.gather(1, tgt["a"].unsqueeze(1)).squeeze(1)
    ratio = (logp - tgt["old_logp"]).clamp(-20, 20).exp()
    s1 = ratio * tgt["adv"]
    s2 = ratio.clamp(1 - clip, 1 + clip) * tgt["adv"]
    # A zero that stays in the graph. NOT logits.sum()*0: the logits hold the padding mask value
    # (finfo.min/4), whose sum overflows to -inf, and -inf*0 = NaN. Every term that fell back to
    # it (no value targets, no fight rows, no aux labels) then turned the loss NaN, and the
    # trainer's finite-gradient guard silently skipped the update.
    zero = (logits.masked_fill(~mask, 0.0).sum() * 0) if skip_val_aux else (_hi(out["value_logit"]).sum() * 0)
    parts = {}
    row_w = tgt.get("row_w")
    pg_row = -torch.min(s1, s2)
    if tau_row is not None:
        pg_row = pg_row * tau_row.to(pg_row.dtype)
    if "is_w" in tgt:
        pg_row = pg_row * tgt["is_w"].to(pg_row.dtype)
    parts["pg"] = group_mean(pg_row, kind, run_weight, kind_weight, row_w=row_w)
    p = logp_all.exp()
    ent_raw = -(p * logp_all).masked_fill(~mask, 0.0).sum(-1)
    n_leg = mask.sum(-1).to(ent_raw.dtype)
    ent_norm = torch.where(n_leg > 1, ent_raw / n_leg.clamp(min=2.0).log(), torch.zeros_like(ent_raw))
    ent = ent_norm if norm_ent else ent_raw
    parts["ent"] = group_mean(ent, kind, run_weight, kind_weight)
    is_c = kind == COMBAT
    parts["c_ent"] = (ent * is_c).sum() / is_c.sum().clamp(min=1)
    parts["r_ent"] = (ent * (~is_c)).sum() / (~is_c).sum().clamp(min=1)
    with torch.no_grad():
        ma = n_leg > 1
        parts["c_ent_ma"] = _masked_mean(ent_norm, is_c & ma)
        parts["r_ent_ma"] = _masked_mean(ent_norm, (~is_c) & ma)
        zv_ = logits.masked_fill(~mask, 0.0)
        zm_ = zv_.sum(-1, keepdim=True) / n_leg.clamp(min=1.0).unsqueeze(-1)
        zc_ = (logits - zm_).masked_fill(~mask, 0.0)
        zrms_ = ((zc_ * zc_).sum(-1) / n_leg.clamp(min=1.0)).sqrt()
        parts["zrms"] = _masked_mean(zrms_, ma)
    use_act_em = act_ent_mult is not None and "act" in tgt
    if (combat_ent_coef is not None and combat_ent_coef != ent_coef) or use_act_em:
        c_ec = float(combat_ent_coef) if combat_ent_coef is not None else float(ent_coef)
        ew = torch.where(is_c, c_ec, float(ent_coef))
        if use_act_em:
            am = torch.tensor(act_ent_mult, dtype=ew.dtype, device=ew.device)
            ew = ew * am[tgt["act"].long().clamp(0, 2)]
        ent_eff = ent * ew * (tau_row.to(ent.dtype) if tau_row is not None else 1.0)
        ent_term = group_mean(ent_eff, kind, run_weight, kind_weight)
    else:
        ent_term = (group_mean(ent * tau_row.to(ent.dtype), kind, run_weight, kind_weight) * ent_coef
                    if tau_row is not None else ent_coef * parts["ent"])
    parts["uni_kl"] = zero
    if run_uni_kl > 0:
        # KL(Uniform || pi) on non-combat decisions with >=2 legal actions: non-vanishing gradient
        # (pi(a) - 1/n) prevents Skip / SMITH from collapsing to 0% during Act-1 training
        n_leg = mask.sum(-1).to(logits.dtype)
        mean_lp = logp_all.masked_fill(~mask, 0.0).sum(-1) / n_leg.clamp(min=1.0)
        ukl = torch.where(n_leg > 1, (-mean_lp - n_leg.clamp(min=1.0).log()).clamp(min=0.0),
                          torch.zeros_like(mean_lp))
        run_m = (kind != COMBAT) & (n_leg > 1)
        parts["uni_kl"] = _masked_mean(ukl, run_m)
    parts["logit_l2"] = zero
    if run_logit_l2 > 0:
        # Centered valid-logit L2 on non-combat decisions (>=2 choices): linearly bounds runaway
        # logit gaps (prevents irreversible HEAL=99.9% / card=99.9% saturation) without diverging on LEAVE
        n_leg = mask.sum(-1).to(logits.dtype)
        z_valid = logits.masked_fill(~mask, 0.0)
        z_mean = z_valid.sum(-1, keepdim=True) / n_leg.clamp(min=1.0).unsqueeze(-1)
        z_c = (z_valid - z_mean).masked_fill(~mask, 0.0)
        l2 = (z_c * z_c).sum(-1) / n_leg.clamp(min=1.0)
        run_m = (kind != COMBAT) & (n_leg > 1)
        parts["logit_l2"] = _masked_mean(l2, run_m)
    if skip_val_aux:
        parts["value"] = zero
        for k in AUX_PARTS:
            parts[k] = zero
    else:
        parts.update(value_aux_parts(out, tgt, zero))
    parts["kl"] = zero
    if anchor_logp is not None and kl_coef > 0:
        pa = anchor_logp.exp()
        kl = (pa * (anchor_logp - logp_all)).masked_fill(~mask, 0.0).sum(-1)
        parts["kl"] = group_mean(kl, kind, run_weight, kind_weight)
        kl_term = (group_mean(kl * torch.where(kind == COMBAT, 1.0, kl_run_mult), kind,
                              run_weight, kind_weight) if kl_run_mult != 1.0 else parts["kl"])
    else:
        kl_term = zero
    parts["distill"] = zero
    if distill_coef > 0 and "searched" in tgt:
        # rows without a target have search_p 0, so they add 0; no host sync. "searched" may carry a
        # per-row weight (train_unified --fight-distill-scale); the mean is over the searched rows, or over the rows
        # "distill_den" marks (train_unified --monster-distill-weight: normal-room rows add on top, uncounted)
        w = tgt["searched"].float()
        ce = -(tgt["search_p"] * logp_all.masked_fill(~mask, 0.0)).sum(-1)
        if tau_row is not None:
            ce = ce * tau_row.to(ce.dtype)
        if distill_split:
            # Stage E/I: separate inline macro (VinePPO) and combat (FightSearch) means so high Boss-All
            # combat target counts never dilute rare macro VinePPO targets, with optional per-act priority
            # weighting (e.g. 1.0, 2.5, 5.0) so Act 2/3 targets are never drowned out by Act 1.
            has = w > 0
            m_c = has & (kind == COMBAT)
            m_r = has & (kind != COMBAT)
            if distill_act_weights is not None and "act" in tgt:
                aw_d = torch.tensor(distill_act_weights, dtype=ce.dtype, device=ce.device)
                row_aw = aw_d[tgt["act"].long().clamp(0, 2)]
            else:
                row_aw = torch.ones_like(ce)
            rw_d = tgt["row_w"].to(ce.dtype) if "row_w" in tgt else torch.ones_like(ce)
            wr = m_r.float() * row_aw * rw_d
            wc = m_c.float() * row_aw * rw_d
            # Stage L: damp sparse 1-few row minibatches by ROW COUNT (not act-weighted sum),
            # so a single Act 3 row (row_aw=5.0) cannot bypass distill_min_den and spike gradients.
            cnt_r = m_r.float().sum()
            cnt_c = m_c.float().sum()
            den_m = max(1.0, float(distill_min_den))
            scale_r = (cnt_r / max(1.0, den_m * 0.5)).clamp(max=1.0)
            scale_c = (cnt_c / den_m).clamp(max=1.0)
            ce_r = scale_r * (ce * wr).sum() / wr.sum().clamp(min=1e-6)
            ce_c = scale_c * (ce * wc).sum() / wc.sum().clamp(min=1e-6)
            parts["distill"] = ce_r + float(fight_distill_scale) * ce_c
        else:
            if "row_w" in tgt:
                rw_d = tgt["row_w"].to(ce.dtype)
                den_m = tgt["distill_den"].float() if "distill_den" in tgt else (w > 0).float()
                den = (den_m * rw_d).sum()
                parts["distill"] = (ce * w * rw_d).sum() / den.clamp(min=max(1.0, float(distill_min_den)))
            else:
                den = tgt["distill_den"].float().sum() if "distill_den" in tgt else (w > 0).float().sum()
                parts["distill"] = (ce * w).sum() / den.clamp(min=max(1.0, float(distill_min_den)))
    total = (distill_coef * parts["distill"] + parts["pg"] - ent_term
             + run_uni_kl * parts["uni_kl"] + run_logit_l2 * parts["logit_l2"]
             + kl_coef * kl_term)
    if not skip_val_aux:
        total = total + vf_coef * parts["value"] + aux_coef * sum(parts[k] for k in AUX_PARTS)
    with torch.no_grad():
        parts["clipfrac"] = ((ratio - 1).abs() > clip).float().mean()
        parts["approx_kl"] = (tgt["old_logp"] - logp).mean()
        parts["kl_est"] = ((ratio - 1) - (logp - tgt["old_logp"])).mean()
    return total, parts


def seed_group_baseline(steps: list, runs: list, mode: str = "cell",
                        bootstrap: bool = False, lam: float = 1.0,
                        split_combat_run: bool = False) -> int:
    """Subtracts a leave-one-out same-seed baseline from every step's advantage.

    mode="cell": per (seed group, floor, decision kind) cell mean across OTHER runs of that seed.
    mode="run": trajectory-level RLOO / Dr. GRPO baseline across sibling runs of the same seed:
      * bootstrap=False: subtracts the LOO mean run return R_j from every step (exact RLOO).
      * bootstrap=True: subtracts the LOO mean starting-step GAE residual A_0(j) (zero-mean
        unmodeled seed surprise, preventing double-subtraction of V), decayed by lam**floor
        across floors from the start of the run.
    """
    if mode == "run":
        grp: dict[int, list[tuple[int, float]]] = {}
        spans = []
        o = 0
        for ri, info in enumerate(runs):
            n, g = info["n"], info.get("group", -1)
            spans.append((o, o + n, g))
            if g is not None and g >= 0 and n > 0:
                if bootstrap:
                    r_val = float(steps[o].adv)
                else:
                    r_val = float(info["ret"]) if "ret" in info else float(np.mean([s.adv for s in steps[o:o + n]]))
                grp.setdefault(g, []).append((ri, r_val))
            o += n
        tot = {g: (sum(v for _, v in xs), len(xs), dict(xs)) for g, xs in grp.items()}
        adjusted = 0
        for ri, (a0, a1, g) in enumerate(spans):
            if g is None or g < 0 or g not in tot:
                continue
            total, nr, by_ri = tot[g]
            if nr < 2 or ri not in by_ri:
                continue
            bl = (total - by_ri[ri]) / (nr - 1)
            f0 = steps[a0].floor
            for st in steps[a0:a1]:
                w = (lam ** max(0, st.floor - f0)) if bootstrap and lam < 1.0 else 1.0
                st.adv -= w * bl
            adjusted += a1 - a0
        return adjusted
    if mode == "act":
        # Per-act-entry RLOO baseline across siblings that reached act a: cancels Act 1/2/3 map & boss
        # seed luck directly at act entry without letting Act-1 deaths inject positive bias into Act 2/3.
        grp_act: dict[tuple[int, int], list[tuple[int, float, int]]] = {}
        spans = []
        o = 0
        for ri, info in enumerate(runs):
            n, g = info["n"], info.get("group", -1)
            spans.append((o, o + n, g))
            if g is not None and g >= 0 and n > 0:
                seen_acts: dict[int, int] = {}
                for j in range(o, o + n):
                    ac = int(steps[j].act)
                    if ac not in seen_acts:
                        seen_acts[ac] = j
                for ac, j0 in seen_acts.items():
                    r_val = float(steps[j0].adv) if bootstrap else (
                        float(info["ret"]) if "ret" in info else float(np.mean([s.adv for s in steps[o:o + n]]))
                    )
                    grp_act.setdefault((g, ac), []).append((ri, r_val, int(steps[j0].floor)))
            o += n
        tot_act = {k: (sum(v for _, v, _ in xs), len(xs), {ri: (v, f0) for ri, v, f0 in xs})
                   for k, xs in grp_act.items()}
        adjusted = 0
        for ri, (a0, a1, g) in enumerate(spans):
            if g is None or g < 0:
                continue
            for st in steps[a0:a1]:
                ac = int(st.act)
                rec = tot_act.get((g, ac))
                if rec is not None and rec[1] >= 2 and ri in rec[2]:
                    total, nr, by_ri = rec
                    v_ri, f_entry = by_ri[ri]
                    bl = (total - v_ri) / (nr - 1)
                    w = (lam ** max(0, int(st.floor) - f_entry)) if bootstrap and lam < 1.0 else 1.0
                    st.adv -= w * bl
                    adjusted += 1
                elif not bootstrap:
                    # Before bootstrapping turns on, fall back to Act-1 RLOO if only 1 sibling reached Act 2/3
                    rec0 = tot_act.get((g, 0))
                    if rec0 is not None and rec0[1] >= 2 and ri in rec0[2]:
                        total, nr, by_ri = rec0
                        bl = (total - by_ri[ri][0]) / (nr - 1)
                        st.adv -= bl
                        adjusted += 1
        return adjusted
    if mode == "floor":
        # Per-floor LOO sibling baseline (falls back to per-act entry when <2 siblings reach a floor).
        # Cancels shared-seed encounter/reward difficulty at every floor without conditioning on kind
        # or on the current sibling's own action (strictly unbiased). When split_combat_run=True
        # (decoupled lam_run != lam), keys floor baselines by (g, fl, is_combat) so macro MC
        # advantages (lam_run=1.0) and combat GAE advantages (lam=0.92) never cross-contaminate.
        grp_fl: dict = {}
        grp_act: dict = {}
        spans = []
        o = 0
        for ri, info in enumerate(runs):
            n, g = info["n"], info.get("group", -1)
            spans.append((o, o + n, g))
            if g is not None and g >= 0 and n > 0:
                seen_fl: dict = {}
                seen_acts: dict = {}
                for j in range(o, o + n):
                    fl = int(steps[j].floor)
                    ac = int(steps[j].act)
                    ic = (steps[j].kind == "combat") if split_combat_run else False
                    fk = (fl, ic) if split_combat_run else fl
                    ak = (ac, ic) if split_combat_run else ac
                    if fk not in seen_fl:
                        seen_fl[fk] = j
                    if ak not in seen_acts:
                        seen_acts[ak] = j
                r_mc = float(info["ret"]) if "ret" in info else float(np.mean([s.adv for s in steps[o:o + n]]))
                for fk, j0 in seen_fl.items():
                    v_fl = float(steps[j0].adv) if bootstrap else r_mc
                    grp_fl.setdefault((g, fk), []).append((ri, v_fl))
                for ak, j0 in seen_acts.items():
                    v_ac = float(steps[j0].adv) if bootstrap else r_mc
                    grp_act.setdefault((g, ak), []).append((ri, v_ac, int(steps[j0].floor)))
            o += n
        tot_fl = {k: (sum(v for _, v in xs), len(xs), dict(xs)) for k, xs in grp_fl.items()}
        tot_act = {k: (sum(v for _, v, _ in xs), len(xs), {ri: (v, f0) for ri, v, f0 in xs})
                   for k, xs in grp_act.items()}
        adjusted = 0
        for ri, (a0, a1, g) in enumerate(spans):
            if g is None or g < 0:
                continue
            for st in steps[a0:a1]:
                fl = int(st.floor)
                ac = int(st.act)
                ic = (st.kind == "combat") if split_combat_run else False
                fk = (fl, ic) if split_combat_run else fl
                ak = (ac, ic) if split_combat_run else ac
                rf = tot_fl.get((g, fk))
                if rf is not None and rf[1] >= 2 and ri in rf[2]:
                    total, nr, by_ri = rf
                    st.adv -= (total - by_ri[ri]) / (nr - 1)
                    adjusted += 1
                    continue
                ra = tot_act.get((g, ak))
                if ra is not None and ra[1] >= 2 and ri in ra[2]:
                    total, nr, by_ri = ra
                    v_ri, f_entry = by_ri[ri]
                    bl = (total - v_ri) / (nr - 1)
                    w = (lam ** max(0, fl - f_entry)) if (bootstrap and lam < 1.0 and (not split_combat_run or ic)) else 1.0
                    st.adv -= w * bl
                    adjusted += 1
                elif not bootstrap:
                    ra0 = tot_act.get((g, (0, ic) if split_combat_run else 0))
                    if ra0 is not None and ra0[1] >= 2 and ri in ra0[2]:
                        total, nr, by_ri = ra0
                        st.adv -= (total - by_ri[ri][0]) / (nr - 1)
                        adjusted += 1
        return adjusted
    if mode != "cell":
        raise ValueError(f"group baseline mode {mode!r}")
    cells: dict = {}
    spans = []
    o = 0
    for ri, info in enumerate(runs):
        n, g = info["n"], info.get("group", -1)
        spans.append((o, o + n, g))
        if g is not None and g >= 0:
            for st in steps[o:o + n]:
                d = cells.setdefault((g, st.floor, st.kind), {}).setdefault(ri, [0.0, 0])
                d[0] += st.adv
                d[1] += 1
        o += n
    # per cell: sum of per-run means and the number of runs
    tot = {k: (sum(sm / c for sm, c in v.values()), len(v)) for k, v in cells.items()}
    adjusted = 0
    for ri, (a0, a1, g) in enumerate(spans):
        if g is None or g < 0:
            continue
        for st in steps[a0:a1]:
            key = (g, st.floor, st.kind)
            total, nr = tot[key]
            if nr < 2:
                continue
            sm, c = cells[key][ri]
            st.adv -= (total - sm / c) / (nr - 1)
            adjusted += 1
    return adjusted


class HistoryBaseline:
    """Same-seed baseline from EARLIER iterations (Kyler's design, 2026-10-15).

    A block of seeds is replayed for several iterations, each seed once per character per
    iteration, so the policy learns between plays. A step's baseline is the mean advantage
    that earlier plays of the same (seed group = seed x character) had at the same floor and
    decision kind; each earlier run counts once (its mean over the cell). Earlier plays are
    fixed history, independent of the current run's actions, so the baseline is unbiased
    even though the policy has moved since; it only goes a little stale. The history resets
    when the block changes.
    """

    def __init__(self, max_plays: int = 9):
        self.block = None
        self.hist: dict = {}            # (group, floor, kind) -> [per-run cell means], newest last
        self.max_plays = max_plays

    def apply(self, steps: list, runs: list, block) -> int:
        if block != self.block:
            self.block, self.hist = block, {}
        cur: dict = {}                  # this iteration's per-run cell means (raw)
        spans, o = [], 0
        for ri, info in enumerate(runs):
            n, g = info["n"], info.get("group", -1)
            spans.append((o, o + n, g))
            if g is not None and g >= 0:
                for st in steps[o:o + n]:
                    d = cur.setdefault((g, st.floor, st.kind), {}).setdefault(ri, [0.0, 0])
                    d[0] += st.adv
                    d[1] += 1
            o += n
        adjusted = 0
        for a0, a1, g in spans:
            if g is None or g < 0:
                continue
            for st in steps[a0:a1]:
                h = self.hist.get((g, st.floor, st.kind))
                if h:
                    st.adv -= sum(h) / len(h)
                    adjusted += 1
        for key, per_run in cur.items():
            lst = self.hist.setdefault(key, [])
            lst.extend(sm / c for sm, c in per_run.values())
            del lst[:-self.max_plays]
        return adjusted


def normalise_advantages(steps: list, center: str = "half", prior_n: float = 16.0,
                         by_char: bool = False) -> np.ndarray:
    """Per-group normalisation (combat vs run), so neither half's scale dominates.

    center="half" subtracts each half's mean. center="kind" subtracts each decision KIND's
    mean (shrunk toward the half's mean with weight prior_n, so a kind seen twice is not
    zeroed). by_char=True normalises (mean and std) within each (half, character) group so a
    faster-learning character (e.g. Defect) cannot dominate the gradient over other classes.
    """
    adv = np.array([s.adv for s in steps], np.float64)
    kinds = np.array([s.kind for s in steps])
    chars = np.array([getattr(s, "char", "") for s in steps]) if by_char else None
    is_c = kinds == "combat"
    out = np.zeros_like(adv)

    def _norm_mask(m):
        if m.sum() > 1:
            x = adv[m].copy()
            if center == "kind":
                hm = x.mean()
                for k in np.unique(kinds[m]):
                    km = kinds[m] == k
                    n = km.sum()
                    x[km] -= (n * x[km].mean() + prior_n * hm) / (n + prior_n)
            else:
                x -= x.mean()
            out[m] = x / (adv[m].std() + 1e-8)
        elif m.sum() == 1:
            out[m] = 0.0

    for half_m in (is_c, ~is_c):
        if by_char and chars is not None:
            uniq = [c for c in np.unique(chars[half_m]) if c]
            if len(uniq) > 1:
                for c in np.unique(chars[half_m]):
                    _norm_mask(half_m & (chars == c))
                continue
        _norm_mask(half_m)
    return out.astype(np.float32)


def exp_weight_advantages(steps: list, adv: np.ndarray, beta: float = 1.25, w_max: float = 8.0,
                          by_char: bool = False) -> np.ndarray:
    """Stage P AWR/RWR asymmetric advantage shaping: maps normalized advantages A to zero-mean,
    unit-std exponentiated weights (w / mean(w) - 1) / std, with w = clip(exp(A / beta), 0, w_max).

    Concentrates updates on top Best-of-K siblings (winning/high-progress trajectories) while
    strictly bounding negative-advantage noise so shared good actions on losing runs aren't torn down.
    """
    if beta <= 0 or len(steps) == 0:
        return np.asarray(adv, np.float32)
    a_in = np.asarray(adv, np.float64)
    kinds = np.array([s.kind for s in steps])
    chars = np.array([getattr(s, "char", "") for s in steps]) if by_char else None
    is_c = kinds == "combat"
    out = np.zeros_like(a_in)

    def _xf(m):
        if m.sum() > 1:
            z = np.clip(a_in[m] / float(beta), -20.0, 20.0)
            w = np.minimum(np.exp(z), float(w_max))
            wm = float(w.mean())
            if wm > 1e-12:
                y = w / wm - 1.0
                sd = float(y.std())
                out[m] = y / (sd + 1e-8) if sd > 1e-8 else 0.0
        elif m.sum() == 1:
            out[m] = 0.0

    for half_m in (is_c, ~is_c):
        if by_char and chars is not None:
            uniq = [c for c in np.unique(chars[half_m]) if c]
            if len(uniq) > 1:
                for c in np.unique(chars[half_m]):
                    _xf(half_m & (chars == c))
                continue
        _xf(half_m)
    return out.astype(np.float32)


def char_row_weights(steps: list, clamp: tuple[float, float] = (0.5, 2.0),
                     char_scores: dict[str, float] | None = None, focus: float = 0.0) -> np.ndarray:
    """Inverse-step-count per-character weights within each half (combat vs run) so all
    characters contribute equal total policy/distill gradient even when one lives longer.
    When ``char_scores`` and ``focus > 0`` are given, smoothly gives lagging characters a
    bounded extra gradient share (mean weight stays 1.0 within each half)."""
    n = len(steps)
    w = np.ones(n, np.float32)
    if n == 0:
        return w
    kinds = np.array([s.kind for s in steps])
    chars = np.array([getattr(s, "char", "") for s in steps])
    is_c = kinds == "combat"
    use_focus = bool(char_scores) and float(focus) > 0.0
    lo = min(float(clamp[0]), 0.35) if use_focus else float(clamp[0])
    hi = max(float(clamp[1]), 3.0) if use_focus else float(clamp[1])
    for half_m in (is_c, ~is_c):
        uniq = [c for c in np.unique(chars[half_m]) if c]
        if len(uniq) <= 1:
            continue
        counts = {c: int((half_m & (chars == c)).sum()) for c in uniq}
        mean_cnt = float(np.mean(list(counts.values())))
        if use_focus:
            sc_u = {c: float(char_scores.get(c, 0.0)) for c in uniq}
            max_sc = max(sc_u.values())
            gap_max = max(max_sc - v for v in sc_u.values())
            denom = max(0.15, gap_max) if gap_max > 1e-6 else 1.0
            raw_m = {c: (1.0 + float(focus) * (max_sc - sc_u[c]) / denom) if gap_max > 1e-6 else 1.0 for c in uniq}
            mm = float(np.mean(list(raw_m.values())))
            def_m = {c: v / max(1e-12, mm) for c, v in raw_m.items()}
        else:
            def_m = {c: 1.0 for c in uniq}
        for c, cnt in counts.items():
            if cnt > 0:
                w[half_m & (chars == c)] = min(hi, max(lo, def_m[c] * (mean_cnt / cnt)))
        hm = float(w[half_m].mean())
        if hm > 0:
            w[half_m] /= hm
    return w


def add_combat_local_credit(steps: list, adv: np.ndarray, weight: float = 0.25,
                            by_char: bool = False, exclude_non_boss_potion: bool = True) -> int:
    """Blends a room/act-centered per-fight outcome + HP preservation term into combat advantages.

    Gives immediate dense per-fight credit from iteration 1 (before bootstrapping turns on)
    without biasing hallway vs elite vs boss fights. Excludes non-Boss use_potion actions by
    default so myopic local HP credit never bribes hallway potion chugging.
    """
    if weight <= 0 or not steps:
        return 0
    out = adv.astype(np.float64, copy=True)
    cells: dict[tuple, list[tuple[int, float]]] = {}
    for j, s in enumerate(steps):
        if s.kind == "combat" and s.fight_won >= 0:
            if (exclude_non_boss_potion and s.room != "Boss"
                    and isinstance(s.legal, list) and 0 <= s.a < len(s.legal)
                    and isinstance(s.legal[s.a], dict) and s.legal[s.a].get("kind") == "use_potion"):
                continue
            hp_l = min(1.0, max(0.0, float(s.fight_hp))) if math.isfinite(s.fight_hp) else 0.0
            score = float(s.fight_won) - 0.5 * hp_l
            key = (getattr(s, "char", ""), int(s.act), s.room or "") if by_char else (int(s.act), s.room or "")
            cells.setdefault(key, []).append((j, score))
    idxs, centered = [], []
    for items in cells.values():
        mu = float(np.mean([sc for _, sc in items]))
        for j, sc in items:
            idxs.append(j)
            centered.append(sc - mu)
    if len(idxs) < 2:
        return 0
    c_arr = np.asarray(centered, np.float64)
    sd = float(c_arr.std())
    if sd < 1e-8:
        return 0
    c_norm = c_arr / sd
    idx_arr = np.asarray(idxs, np.int64)
    out[idx_arr] += float(weight) * c_norm
    is_c = np.array([s.kind == "combat" for s in steps], bool)
    if by_char:
        chars = np.array([getattr(s, "char", "") for s in steps])
        for c in np.unique(chars[is_c]):
            m = is_c & (chars == c)
            if m.sum() > 1:
                cm = out[m]
                out[m] = (cm - cm.mean()) / (cm.std() + 1e-8)
    elif is_c.sum() > 1:
        cm = out[is_c]
        out[is_c] = (cm - cm.mean()) / (cm.std() + 1e-8)
    adv[:] = out.astype(np.float32)
    return len(idxs)
