"""Phase 6 — Adverse-action reason codes from SHAP values.

TODO:
- For a declined applicant, take top-4 positive SHAP contributors
- Map feature names -> plain-English reasons (dict below)
"""

REASON_TEXT: dict[str, str] = {
    # "CREDIT_INCOME_RATIO": "Loan amount is high relative to income",
}
