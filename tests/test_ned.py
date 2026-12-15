import numpy as np
import pytest
from mab_benchmark.analysis import ned


def test_uniform_reach_closed_form_matches_monte_carlo():
    A, K, T = 80, 3, 10
    rng = np.random.default_rng(0)
    mc = np.mean([len(np.unique(np.concatenate([rng.choice(A, K, replace=False) for _ in range(T)]))) for _ in range(3000)])
    assert abs(mc - ned.uniform_reach(A, K, T)) < 0.3


def test_range_and_zero_characterisation():
    A = 10
    even = np.ones(A) * 5
    r = ned.ned(even, A, 1, 50)
    assert r["G"] == pytest.approx(0.0)
    one = np.zeros(A); one[0] = 50
    r1 = ned.ned(one, A, 1, 50)
    assert 0 < r1["NED"] <= 1 and r1["D"] > 0.8 and r1["G"] == pytest.approx(0.9)


def test_gini_forms_agree():
    x = np.array([0, 1, 5, 9, 0, 3.0])
    assert ned.gini(x) == pytest.approx(ned.gini_double_sum(x))


def test_reward_free_and_drift():
    A = 5
    tr = np.tile(np.arange(A), 40)
    assert ned.drift(tr.reshape(-1, 1), A) == pytest.approx(0.0, abs=1e-12)
    out = ned.ned_rollouts([tr, tr], A, 1)
    assert out["NED"] == pytest.approx(0.0, abs=1e-9) and out["n_rollouts"] == 2


def test_gate_and_validation():
    assert ned.ned_gate(0.5)["feasible"] and not ned.ned_gate(0.61)["feasible"]
    with pytest.raises(ValueError):
        ned.ned(np.ones(3), 3, 1, 10, beta=1.0)
    with pytest.raises(ValueError):
        ned.exposure_counts([0, 5], 3)
