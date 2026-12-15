"""B5 Greedy (release 1.4.0): pure exploitation after one pull of every arm."""
import numpy as np

from mab_benchmark.baselines import Greedy, MANDATORY_BASELINES
from mab_benchmark.analysis.certification import MANDATORY_BASELINES as CERT_MANDATORY
from mab_benchmark.study import MANDATORY as STUDY_MANDATORY


def test_greedy_is_mandatory_everywhere():
    assert "B5_Greedy" in MANDATORY_BASELINES
    assert "B5_Greedy" in CERT_MANDATORY
    assert "B5_Greedy" in STUDY_MANDATORY


def test_greedy_pulls_every_arm_once_then_exploits():
    np.random.seed(0)
    g = Greedy(5)
    order = []
    for t in range(1, 6):
        a = g.choose_arm(t); order.append(a)
        g.update(a, 1.0 if a == 3 else 0.0, t)
    assert order == [0, 1, 2, 3, 4]
    assert all(g.choose_arm(t) == 3 for t in range(6, 50))


def test_greedy_never_explores_after_initial_sweep():
    np.random.seed(1)
    g = Greedy(3)
    for t, (a, r) in enumerate([(0, 0.2), (1, 0.9), (2, 0.1)], start=1):
        assert g.choose_arm(t) == a
        g.update(a, r, t)
    picks = {g.choose_arm(t) for t in range(4, 200)}
    assert picks == {1}
