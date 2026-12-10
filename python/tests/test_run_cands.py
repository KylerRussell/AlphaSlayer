"""RunSearcher.candidates: topk is unchanged; explore plays out the top option and the ones the
policy gives at least poor_prior (at most k), and an option under poor_prior only on
explore_eps of searches, drawn by prior."""
import collections
import sys

import numpy as np

from alphaslayer.unified.runsearch import RunSearcher


def rs(**kw):
    return RunSearcher(None, None, "cpu", None, **kw)


def cands(r, p, n=20000):
    m = {"legal": [{}] * len(p)}
    lp = np.log(np.asarray(p, np.float64))
    return [tuple(r.candidates(m, lp)) for _ in range(n)]


def test_topk_unchanged():
    r = rs(k=3)
    assert cands(r, [0.1, 0.6, 0.3], 1) == [(0, 1, 2)]                   # n <= k: every option
    assert cands(r, [0.05, 0.5, 0.05, 0.3, 0.1], 1) == [(1, 3, 4)]       # else the top k by prior


def test_explore_poor_rate_and_draw():
    r = rs(k=3, cands="explore", poor_prior=0.1, explore_eps=0.1)
    p = [0.6, 0.25, 0.08, 0.05, 0.02]
    cs = cands(r, p)
    assert all(c[:2] == (0, 1) for c in cs)                             # good: top + prior >= 0.1
    extra = collections.Counter(c[2] for c in cs if len(c) == 3)
    rate = sum(extra.values()) / len(cs)
    assert abs(rate - 0.1) < 0.01, rate                                 # a poor option on ~10%
    assert set(extra) <= {2, 3, 4}
    share = extra[2] / sum(extra.values())
    assert abs(share - 0.08 / 0.15) < 0.05, share                       # drawn by prior


def test_explore_confident_policy_mostly_unsearched():
    r = rs(k=3, cands="explore", poor_prior=0.1, explore_eps=0.1)
    cs = cands(r, [0.95, 0.03, 0.02])
    single = sum(len(c) == 1 for c in cs) / len(cs)
    assert abs(single - 0.9) < 0.01, single
    assert r.cand_stats["single"] == sum(len(c) == 1 for c in cs)


def test_explore_caps_good_at_k():
    r = rs(k=2, cands="explore", poor_prior=0.1, explore_eps=0.0)
    assert set(cands(r, [0.25, 0.25, 0.26, 0.24], 200)) == {(2, 0)}     # stable order on ties


def test_explore_eps_follows_win_rate():
    r = rs(k=3, cands="explore", poor_prior=0.1, explore_eps=0.1, explore_eps0=0.75)
    for w, e in ((0.0, 0.75), (1.0, 0.10), (0.5, 0.425), (-1, 0.75), (2, 0.10)):
        r.win_rate = w
        assert abs(r.eps() - e) < 1e-9, (w, r.eps())
    r.win_rate = 0.0
    cs = cands(r, [0.6, 0.25, 0.08, 0.05, 0.02])
    rate = sum(len(c) == 3 for c in cs) / len(cs)
    assert abs(rate - 0.75) < 0.01, rate                                # the draw uses eps()
    assert rs(cands="explore", explore_eps=0.1).eps() == 0.1             # no eps0: fixed


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("ALL PASS")
    sys.exit(0)
