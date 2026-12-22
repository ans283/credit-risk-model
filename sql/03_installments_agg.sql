-- Phase 2 — Repayment behaviour on previous Home Credit loans.
-- DPD = days past due (paid after due date), DBD = days before due (paid early).
-- Rows with no DAYS_ENTRY_PAYMENT are missed payments.
WITH i AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT,
        GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0) AS dpd,
        GREATEST(DAYS_INSTALMENT - DAYS_ENTRY_PAYMENT, 0) AS dbd,
        AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0)           AS pay_ratio,
        AMT_INSTALMENT - AMT_PAYMENT                      AS pay_shortfall
    FROM installments_payments
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                         AS INST_N_PAYMENTS,
    COUNT(DISTINCT SK_ID_PREV)                                       AS INST_N_LOANS,
    SUM(CASE WHEN DAYS_ENTRY_PAYMENT IS NULL THEN 1 ELSE 0 END)      AS INST_N_MISSED,

    -- lateness
    AVG(CASE WHEN dpd > 0  THEN 1.0 ELSE 0 END)                      AS INST_LATE_RATE,
    AVG(CASE WHEN dpd > 30 THEN 1.0 ELSE 0 END)                      AS INST_LATE_30_RATE,
    AVG(dpd)                                                         AS INST_DPD_MEAN,
    MAX(dpd)                                                         AS INST_DPD_MAX,
    AVG(dbd)                                                         AS INST_DBD_MEAN,

    -- amounts
    AVG(pay_ratio)                                                   AS INST_PAY_RATIO_MEAN,
    MIN(pay_ratio)                                                   AS INST_PAY_RATIO_MIN,
    AVG(CASE WHEN pay_shortfall > 0 THEN 1.0 ELSE 0 END)             AS INST_UNDERPAID_RATE,
    SUM(pay_shortfall)                                               AS INST_SHORTFALL_SUM,

    -- recent window: last 365 days before the application
    AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN CASE WHEN dpd > 0 THEN 1.0 ELSE 0 END END)
                                                                     AS INST_LATE_RATE_1Y,
    AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN dpd END)              AS INST_DPD_MEAN_1Y,
    AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN pay_ratio END)        AS INST_PAY_RATIO_MEAN_1Y
FROM i
GROUP BY SK_ID_CURR
