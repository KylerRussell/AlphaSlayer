"""search.SearchTarget: completed Q keeps the prior off the simulated set; the gate passes only a
best choice that also wins on the worlds it was not picked on."""
import numpy as np


from alphaslayer.unified import search as S


class _approx:
    def __init__(self, x, tol, rel=True):
        self.x, self.tol, self.rel = x, tol, rel

    def __eq__(self, y):
        return abs(y - self.x) <= self.tol * (abs(self.x) if self.rel else 1)

LP = np.log(np.array([0.5, 0.3, 0.12, 0.08]))
Q = [0.40, 0.41, -1e9, -1e9]                 # choices 2 and 3 not simulated


def test_cq_keeps_prior_ratio_off_the_simulated_set():
    t = S.SearchTarget("cq", tau=0.01)(LP, Q)
    assert t[2] / t[3] == _approx(0.12 / 0.08, 1e-5)
    assert t[2] + t[3] == _approx(0.20, 0.03, rel=False)      # unsimulated mass roughly kept
    assert t[1] / t[0] > 0.3 / 0.5                           # the better simulated choice gains


def test_legacy_zeroes_the_rest():
    t = S.SearchTarget("legacy", tau=0.01)(LP, Q)
    assert t[2] == 0 and t[3] == 0


def test_gate_passes_a_consistent_winner():
    st = S.SearchTarget("cq-gate", tau=0.01, alpha=0.05)
    rng = np.random.default_rng(0)
    w = rng.normal(0.4, 0.05, 8)                             # world luck, shared (paired)
    qs = [list(w), list(w + 0.02 + rng.normal(0, 0.002, 8)), None, None]
    t = st(LP, Q, qs)
    assert t is not None and t[1] > 0.3 and st.stats["passed"] == 1
    assert t[2] / t[3] == _approx(0.12 / 0.08, 1e-5)


def test_gate_fails_noise_and_few_worlds():
    st = S.SearchTarget("cq-gate", tau=0.01, alpha=0.05)
    rng = np.random.default_rng(1)
    w = rng.normal(0.4, 0.05, 8)
    assert st(LP, Q, [list(w), list(w + rng.normal(0, 0.02, 8)), None, None]) is None
    assert st(LP, Q, [[0.4, 0.4], [0.5, 0.5], None, None]) is None
    assert st.stats["few_worlds"] == 1 and st.stats["failed"] == 1


def test_gate_needs_a_real_gap():
    """A perfectly consistent 1e-6 edge (the saturated head) is no target; 0.002 is."""
    w = [0.41 + 0.001 * i for i in range(8)]
    tiny = [x + 1e-6 for x in w]
    assert S.SearchTarget("cq-gate")(LP, Q, [w, tiny, None, None]) is None
    assert S.SearchTarget("cq-gate")(LP, Q, [w, [x + 0.004 for x in w], None, None]) is not None
    assert S.SearchTarget("cq-gate", min_gap=0)(LP, Q, [w, tiny, None, None]) is not None


def test_gate_blocks_the_winners_curse():
    """Choice 1 looks better only on the worlds that select it (even); on the odd ones it ties."""
    st = S.SearchTarget("cq-gate", tau=0.01, alpha=0.05)
    base = [0.4] * 8
    one = [0.5 if i % 2 == 0 else 0.4 for i in range(8)]
    assert st(LP, Q, [base, one, None, None]) is None
    # tested on its selection worlds instead, the same data would pass (the check bites)
    swapped = [0.4 if i % 2 == 0 else 0.5 for i in range(8)]
    assert st(LP, Q, [base, swapped, None, None]) is None    # selected on evens: 0 picked, loses on odds
    assert S.SearchTarget("cq-gate")(LP, Q, [base, [0.5] * 8, None, None]) is not None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
