import numpy as np
import pandas as pd
import pytest

from credit_risk.evaluation.metrics import evaluate
from credit_risk.features.matrix import MatrixEncoder
from credit_risk.models.gbm import LIBRARIES, GBMModel, cross_validate, fit_booster

PARAMS = {"learning_rate": 0.1}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    num, cat = rng.normal(size=n), rng.choice(["x", "y", "z"], n)
    flag = pd.array(rng.choice([True, False, None], n), dtype="boolean")
    y = (rng.random(n) < 1 / (1 + np.exp(2 + num - 1.5 * (cat == "z")))).astype(int)
    X = pd.DataFrame({"num": num, "cat": cat, "flag": flag, "CODE_GENDER": "F"})
    X.loc[::10, "num"] = np.nan
    return X, y


def test_encoder_excludes_protected_and_handles_unseen(data):
    enc = MatrixEncoder.fit(data[0], exclude=["CODE_GENDER"])
    assert enc.features == ["num", "cat", "flag"]
    new = pd.DataFrame({"num": [1.5, None], "cat": ["z", "never seen"], "flag": [True, None]})
    out = enc.transform(new)
    assert out.dtype == np.float32
    assert out[0].tolist() == [1.5, 2.0, 1.0]
    assert np.isnan(out[1]).all()


@pytest.mark.parametrize("library", LIBRARIES)
def test_cv_and_final_model(library, data):
    X, y = data
    enc = MatrixEncoder.fit(X, exclude=["CODE_GENDER"])
    seen = []
    aucs, trees = cross_validate(library, PARAMS, enc, enc.transform(X), y, n_folds=3,
                                 patience=10, on_fold=lambda i, auc: seen.append(i))
    assert len(aucs) == 3 and min(aucs) > 0.65 and seen == [0, 1, 2]
    assert 0 < trees < 500
    model = GBMModel(library, enc, fit_booster(library, PARAMS, enc, enc.transform(X), y, trees))
    pd_hat = model.predict_pd(X)
    assert evaluate(y, pd_hat)["auc"] > 0.7
    assert pd_hat.mean() == pytest.approx(y.mean(), abs=0.02)  # unweighted: PDs stay realistic
