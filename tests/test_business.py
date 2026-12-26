import numpy as np
import pytest

from credit_risk.evaluation.business import (
    break_even_pd,
    decision_summary,
    expected_loss,
    loan_profit,
    profit_gap,
)
from credit_risk.evaluation.metrics import calibration_metrics, logit, risk_table
from credit_risk.models.calibrate import METHODS, Calibrator, choose_method, out_of_fold


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    true_pd = 1 / (1 + np.exp(-rng.normal(-2.5, 1, 40_000)))
    return true_pd, rng.binomial(1, true_pd)


def test_calibration_metrics_spot_extreme_pds(sample):
    true_pd, y = sample
    good = calibration_metrics(y, true_pd)
    extreme = calibration_metrics(y, 1 / (1 + np.exp(-2 * logit(true_pd))))
    assert good["slope"] == pytest.approx(1, abs=0.05)
    assert extreme["slope"] == pytest.approx(0.5, abs=0.03)
    assert good["ece"] < 0.01 < extreme["ece"]


def test_keeps_good_pds_and_repairs_bad_ones(sample):
    true_pd, y = sample

    def pick(p):
        return choose_method(y, {m: out_of_fold(m, p, y, 5, 0) for m in METHODS})

    inflated = 1 / (1 + np.exp(-(logit(true_pd) + 2)))
    assert pick(true_pd) == "none"
    assert pick(inflated) == "platt"
    fixed = Calibrator("platt").fit(inflated, y).transform(inflated)
    assert fixed.mean() == pytest.approx(y.mean(), abs=1e-3)


def test_isotonic_never_returns_zero_or_one():
    p = np.linspace(0.01, 0.99, 100)
    out = Calibrator("isotonic").fit(p, (p > 0.5).astype(int)).transform(p)
    assert out.min() > 0 and out.max() < 1


def test_risk_table_orders_risk_and_counts_everyone(sample):
    true_pd, y = sample
    t = risk_table(y, true_pd)
    assert t["applicants"].sum() == len(y) and t["defaults"].sum() == y.sum()
    assert t["mean_pd"].is_monotonic_decreasing
    assert t["cum_share_of_defaults"].iloc[-1] == pytest.approx(1)


def test_profit_and_decisions_by_hand():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.05, 0.10, 0.30, 0.40])
    ead = np.array([100.0, 200.0, 300.0, 400.0])
    cutoff = break_even_pd(margin=0.09, lgd=0.45)
    assert cutoff == pytest.approx(1 / 6)
    assert loan_profit(y, ead, 0.09, 0.45) == pytest.approx([9, -90, 27, -180])

    d = decision_summary(y, p, ead, cutoff, 0.09, 0.45)
    assert (d["approval_rate"], d["bad_rate_approved"]) == (0.5, 0.5)
    assert (d["defaulters_rejected"], d["good_applicants_rejected"]) == (0.5, 0.5)
    assert d["profit"] == pytest.approx(-81)

    el = expected_loss(y, p, ead, 0.45)
    assert el["expected"] == pytest.approx(0.45 * (5 + 20 + 90 + 160))
    assert el["actual"] == pytest.approx(0.45 * 600)
    assert profit_gap(loan_profit(y, ead, 0.09, 0.45), p < cutoff, p < 1)["gap"] == (
        pytest.approx(153))


def test_break_even_cutoff_maximises_expected_profit(sample):
    true_pd, y = sample
    ead = np.ones(len(y))
    best = decision_summary(y, true_pd, ead, break_even_pd(0.09, 0.45), 0.09, 0.45)["profit"]
    for other in (0.05, 0.35):
        assert best > decision_summary(y, true_pd, ead, other, 0.09, 0.45)["profit"]
