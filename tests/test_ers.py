import numpy as np
import pytest
from mab_benchmark.analysis import ers


def test_delta_min_constant():
    assert ers.delta_min(1.0) == pytest.approx(2.772, abs=1e-3)


def test_admissible_and_veto():
    good = ers.ers(0.05, 0.95, 0.5, delta_target=0.428)
    assert good["admissible"] and good["ERS"] == pytest.approx(1.0)
    capped = ers.ers(0.12, 0.95, 0.0666, 0.428)          # overlap binds: 0.889 < 0.9
    assert not capped["admissible"] and capped["binding"] == "q3 overlap" and capped["ERS"] == pytest.approx((1 + 1 + 0.666) / 3, abs=1e-3)
    vetoed = ers.ers(0.05, 0.0, 1.0, 0.428)
    assert vetoed["veto"] and not vetoed["admissible"]


def test_undefined_without_reference():
    r = ers.ers(None, None, 0.3, 0.428)
    assert r["ERS"] is None and r["q3"] == pytest.approx(1.0) and not r["admissible"]


def test_kish_and_score_estimators():
    assert ers.kish_ess(np.ones(10)) == pytest.approx(10)
    rng = np.random.default_rng(1); V = 0.5
    est = V + rng.normal(0, 0.01, 50)
    res = {"good": {"estimates": est, "lower": est - 0.05, "upper": est + 0.05},
           "biased": {"estimates": est + 0.2, "lower": est + 0.199, "upper": est + 0.201}}
    out = ers.score_estimators(res, V, 0.428, 0.5)
    assert out["admissible"] == ["good"] and out["estimators"]["biased"]["q2"] == 0.0


def test_ers_lower_bound_marks_a_noisy_pass_marginal():
    from mab_benchmark.analysis.ers import ers_lower_bound
    rng = np.random.default_rng(0)
    V = 1.0
    tight = {"estimates": V + rng.normal(0, 0.01, 50), "lower": np.full(50, 0.9), "upper": np.full(50, 1.1)}
    r = ers_lower_bound(tight, V, delta_target=0.4, ess_frac=0.5, n_boot=300)
    assert r["status"] == "admissible" and r["ERS_lower_bound"] >= 0.9
    cov = np.r_[np.ones(10), np.zeros(10)].astype(bool)            # half the intervals miss V
    shaky = {"estimates": V + rng.normal(0, 0.01, 20), "lower": np.where(cov, 0.9, 1.05), "upper": np.where(cov, 1.1, 1.2)}
    s = ers_lower_bound(shaky, V, delta_target=0.4, ess_frac=0.5, n_boot=300)
    assert s["ERS_lower_bound"] < s["ERS"] and s["status"] in ("marginal", "refused")
