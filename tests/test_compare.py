import numpy as np

from credit_risk.models.compare_models import bootstrap_auc_gaps, default_capture


def test_bootstrap_separates_real_gap_from_no_gap():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 3000)
    good = y + rng.normal(0, 1, 3000)
    preds = {"good": good, "same": good * 2, "noise": rng.normal(0, 1, 3000)}
    gaps = bootstrap_auc_gaps(y, preds, [("good", "noise"), ("good", "same")], n_boot=50)

    real = gaps["good - noise"]
    assert 0 < real["ci_low"] < real["auc_gap"] < real["ci_high"]
    assert gaps["good - same"] == {"auc_gap": 0, "ci_low": 0, "ci_high": 0}


def test_default_capture():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.5, 0.4, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2])
    assert default_capture(y, p, share=0.10) == 0.5
