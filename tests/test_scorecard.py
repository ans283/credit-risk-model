"""Fast tests on synthetic data; the real dataset is not needed."""
import numpy as np
import pandas as pd
import pytest

from credit_risk.data.split import split_frame
from credit_risk.evaluation.metrics import evaluate, ks_statistic
from credit_risk.features.woe import drop_correlated, drop_high_vif, fit_binning, transform_woe
from credit_risk.models.baseline_lr import select_and_fit

SC = {"max_correlation": 0.7, "max_vif": 5.0, "max_p_value": 0.01,
      "base_score": 600, "base_odds": 20, "pdo": 50}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 6000
    a, b = rng.normal(size=n), rng.normal(size=n)
    cat = rng.choice(["x", "y", "z"], n)
    logit = -2 - a + 0.7 * b + (cat == "z") * 1.0
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    X = pd.DataFrame({"a": a, "b": b, "cat": cat})
    X.loc[rng.random(n) < 0.1, "b"] = np.nan
    return X, y


@pytest.fixture(scope="module")
def card(data):
    X, y = data
    binning = fit_binning(X, y, n_jobs=1)
    return select_and_fit(binning, transform_woe(binning, X, ["a", "b", "cat"]), y, SC)[0]


def test_split_is_disjoint_and_stratified():
    df = pd.DataFrame({"v": range(1000), "TARGET": [1] * 100 + [0] * 900})
    s = split_frame(df, "TARGET", 0.2, 0.2, 42)
    assert [len(s.X_train), len(s.X_valid), len(s.X_test)] == [600, 200, 200]
    assert len(set(s.X_train.index) | set(s.X_valid.index) | set(s.X_test.index)) == 1000
    assert s.y_train.mean() == s.y_valid.mean() == s.y_test.mean() == pytest.approx(0.1)


def test_metrics_on_perfect_and_constant_predictions():
    y = [0, 0, 1, 1]
    assert ks_statistic(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert evaluate(y, [0.5] * 4)["gini"] == 0.0


def test_selection_drops_duplicates_and_linear_combinations():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=500), rng.normal(size=500)
    assert drop_correlated(pd.DataFrame({"a": a, "dup": a, "b": b}), 0.7) == ["a", "b"]
    assert len(drop_high_vif(pd.DataFrame({"a": a, "b": b, "sum": a + b}), 5.0)) == 2


def test_score_scale(card):
    # 20:1 odds -> 600 points; doubling the odds adds 50
    assert card.pd_to_score(1 / 21) == pytest.approx(600)
    assert card.pd_to_score(1 / 41) == pytest.approx(650)


def test_points_add_up_to_score(card, data):
    X = data[0].head(200)
    woe = transform_woe(card.binning, X, card.features)
    n = len(card.features)
    share = (card.offset - card.factor * card.model.intercept_[0]) / n
    total = (share - card.factor * card.model.coef_[0] * woe).sum(axis=1)
    np.testing.assert_allclose(total, card.pd_to_score(card.predict_pd(X)))


def test_missing_and_unseen_values_get_a_valid_pd(card):
    X = pd.DataFrame({"a": [0.0, np.nan], "b": [np.nan, 0.0], "cat": ["never seen", None]})
    pd_hat = card.predict_pd(X)
    assert np.isfinite(pd_hat).all() and ((pd_hat > 0) & (pd_hat < 1)).all()
