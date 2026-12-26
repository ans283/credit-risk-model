"""Phase 5 — Turn PDs into lending decisions: expected loss, approval cutoff and profit.

Simple one-period view of a loan, using the assumptions in config.yaml:
    repaid    -> earn  margin * loan amount
    defaulted -> lose  LGD * loan amount        (exposure = full loan amount)
The margin comes from the cost ratio: margin = LGD * cost_false_positive / cost_false_negative.
Approving pays off while PD < margin / (margin + LGD), so that break-even PD is the cutoff.
It is fixed before looking at the test split.

Usage (after calibrate):
    python -m credit_risk.evaluation.business
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from credit_risk.config import load_config
from credit_risk.data.split import load_split
from credit_risk.evaluation.metrics import risk_table
from credit_risk.tracking import setup_mlflow

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
CUTOFF_GRID = np.linspace(0.01, 0.50, 99)


def break_even_pd(margin: float, lgd: float) -> float:
    return margin / (margin + lgd)


def loan_profit(y: np.ndarray, ead: np.ndarray, margin: float, lgd: float) -> np.ndarray:
    """Profit or loss on each loan if it is approved. Rejected loans earn 0."""
    return ead * np.where(y == 1, -lgd, margin)


def decision_summary(
    y: np.ndarray, pd_hat: np.ndarray, ead: np.ndarray, cutoff: float, margin: float, lgd: float
) -> dict[str, float]:
    ok = pd_hat < cutoff
    profit = loan_profit(y, ead, margin, lgd)
    return {
        "cutoff": float(cutoff),
        "approval_rate": float(ok.mean()),
        "bad_rate_approved": float(y[ok].mean()) if ok.any() else 0.0,
        "defaulters_rejected": float(y[~ok].sum() / y.sum()),
        "good_applicants_rejected": float((y[~ok] == 0).sum() / (y == 0).sum()),
        "profit": float(profit[ok].sum()),
        "return_on_lending": float(profit[ok].sum() / ead[ok].sum()) if ok.any() else 0.0,
    }


def profit_gap(profit: np.ndarray, ok_a: np.ndarray, ok_b: np.ndarray) -> dict[str, float]:
    """Total profit of policy a minus policy b on the same applicants, with a 95% interval."""
    d = profit * (ok_a.astype(float) - ok_b)
    half = 1.96 * d.std(ddof=1) * np.sqrt(len(d))
    return {"gap": float(d.sum()), "ci_low": float(d.sum() - half),
            "ci_high": float(d.sum() + half)}


def expected_loss(y: np.ndarray, pd_hat: np.ndarray, ead: np.ndarray, lgd: float) -> dict:
    """EL = PD * LGD * EAD, against the loss from the loans that really defaulted."""
    return {"expected": float((pd_hat * lgd * ead).sum()), "actual": float((y * lgd * ead).sum())}


def _axes(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    return fig, ax


def plot_calibration(table: pd.DataFrame, path) -> None:
    fig, ax = _axes("Predicted PD matches the actual default rate",
                    "Mean predicted PD in group", "Actual default rate (95% interval)")
    top = table[["mean_pd", "actual_rate"]].to_numpy().max() * 1.12
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfect calibration", (top * 0.70, top * 0.70), xytext=(8, -14),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.errorbar(table["mean_pd"], table["actual_rate"], yerr=1.96 * table["actual_rate_se"],
                fmt="o", color=BLUE, markersize=7, linewidth=1.5, markeredgecolor="white")
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_approval(y: np.ndarray, preds: dict[str, np.ndarray], approval: float, path) -> None:
    fig, ax = _axes("Fewer bad loans at every approval rate", "Approval rate",
                    "Default rate among approved")
    rates = np.linspace(0.05, 1, 96)
    for (name, p), color in zip(preds.items(), (BLUE, ORANGE)):
        ranked = y[np.argsort(p, kind="stable")]
        bad = [ranked[: int(len(y) * r)].mean() for r in rates]
        ax.plot(rates, bad, color=color, linewidth=2, label=name)
    ax.axvline(approval, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"chosen cutoff\napproves {approval:.0%}", (approval, 0.001), xytext=(-6, 0),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylim(0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_profit(curves: dict[str, np.ndarray], cutoff: float, path) -> None:
    fig, ax = _axes("Profit by approval cutoff", "Highest PD approved",
                    "Profit on test applicants (millions)")
    for (name, values), color in zip(curves.items(), (BLUE, ORANGE)):
        ax.plot(CUTOFF_GRID, values / 1e6, color=color, linewidth=2, label=name)
    ax.axvline(cutoff, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"break-even PD {cutoff:.1%}", (cutoff, 0), xytext=(6, 6),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylim(0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    b = cfg["business"]
    reports, models = cfg["paths"]["reports_dir"], cfg["paths"]["models_dir"]
    figures = reports / "figures"
    lgd = b["lgd"]
    margin = lgd * b["cost_false_positive"] / b["cost_false_negative"]
    cutoff = break_even_pd(margin, lgd)

    s = load_split()
    model, scorecard = (joblib.load(models / f"{n}.joblib") for n in ("pd_model", "scorecard"))
    y_valid, ead_valid = s.y_valid.to_numpy(), s.X_valid["AMT_CREDIT"].to_numpy(dtype=float)
    p_valid = model.predict_pd(s.X_valid)
    y, ead = s.y_test.to_numpy(), s.X_test["AMT_CREDIT"].to_numpy(dtype=float)
    p, p_card = model.predict_pd(s.X_test), scorecard.predict_pd(s.X_test)
    del s

    # Sanity check on validation: is the real profit peak near the break-even cutoff?
    valid_curve = [decision_summary(y_valid, p_valid, ead_valid, c, margin, lgd)["profit"]
                   for c in CUTOFF_GRID]
    valid_best = float(CUTOFF_GRID[int(np.argmax(valid_curve))])
    at_cutoff = decision_summary(y_valid, p_valid, ead_valid, cutoff, margin, lgd)["profit"]

    policies = {
        "approve_everyone": decision_summary(y, p, ead, np.inf, margin, lgd),
        "scorecard": decision_summary(y, p_card, ead, cutoff, margin, lgd),
        model.name: decision_summary(y, p, ead, cutoff, margin, lgd),
    }
    policies["approve_everyone"]["cutoff"] = None
    profit, ok = loan_profit(y, ead, margin, lgd), p < cutoff
    gaps = {"vs_approve_everyone": profit_gap(profit, ok, np.ones(len(y), dtype=bool)),
            "vs_scorecard": profit_gap(profit, ok, p_card < cutoff)}
    el = {"all_applicants": expected_loss(y, p, ead, lgd),
          "approved": expected_loss(y[ok], p[ok], ead[ok], lgd)}
    table = risk_table(y, p)
    sensitivity = [
        {"lgd": g, "margin": m, **decision_summary(y, p, ead, break_even_pd(m, g), m, g)}
        for g in b["sensitivity_lgd"] for m in b["sensitivity_margin"]
    ]

    print(f"LGD {lgd:.0%}, margin {margin:.1%} -> break-even PD {cutoff:.2%}")
    print(f"validation: best cutoff {valid_best:.1%}, profit {max(valid_curve):,.0f}; "
          f"at break-even {at_cutoff:,.0f}")
    print(pd.DataFrame(policies).T.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(json.dumps({"gaps": gaps, "expected_loss": el}, indent=1))
    print(table.round(4).to_string(index=False))
    print(pd.DataFrame(sensitivity).round(3).to_string(index=False))

    names = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}
    preds = {names.get(model.name, model.name): p, "Scorecard": p_card}
    plot_calibration(table, figures / "06_calibration.png")
    plot_approval(y, preds, float(ok.mean()), figures / "07_approval_vs_bad_rate.png")
    plot_profit({n: np.array([decision_summary(y, q, ead, c, margin, lgd)["profit"]
                              for c in CUTOFF_GRID]) for n, q in preds.items()},
                cutoff, figures / "08_profit_by_cutoff.png")

    table.round(5).to_csv(reports / "risk_deciles.csv", index=False)
    out = reports / "business_evaluation.json"
    out.write_text(json.dumps({
        "assumptions": {"lgd": lgd, "margin": margin, "exposure": "AMT_CREDIT"},
        "cutoff": cutoff,
        "validation_check": {"best_cutoff": valid_best, "best_profit": max(valid_curve),
                             "profit_at_cutoff": at_cutoff},
        "test_policies": policies,
        "test_profit_gaps_95ci": gaps,
        "test_expected_loss": el,
        "test_sensitivity": sensitivity,
    }, indent=2), encoding="utf-8")

    setup_mlflow()
    with mlflow.start_run(run_name="business_evaluation"):
        mlflow.set_tags({"stage": "business", "library": model.name})
        mlflow.log_params({"lgd": lgd, "margin": margin, "cutoff": cutoff})
        mlflow.log_metrics({f"test_{k}": v for k, v in policies[model.name].items()})
        mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
