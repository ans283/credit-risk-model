-- Phase 2 — Previous Home Credit applications per applicant.
-- 365243 in the DAYS_* columns is the same placeholder seen in DAYS_EMPLOYED -> NULL.
WITH p AS (
    SELECT
        *,
        NULLIF(DAYS_LAST_DUE, 365243)    AS days_last_due_c,
        NULLIF(DAYS_TERMINATION, 365243) AS days_termination_c
    FROM previous_application
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                                 AS PREV_N_APPS,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END)       AS PREV_N_APPROVED,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused'  THEN 1 ELSE 0 END)       AS PREV_N_REFUSED,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0 END)     AS PREV_APPROVAL_RATE,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused'  THEN 1.0 ELSE 0 END)     AS PREV_REFUSAL_RATE,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Canceled' THEN 1.0 ELSE 0 END)     AS PREV_CANCEL_RATE,

    -- recency
    MAX(DAYS_DECISION)                                                       AS PREV_DAYS_LAST_DECISION,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION >= -365 THEN 1 ELSE 0 END)
                                                                             AS PREV_N_REFUSED_LAST_YEAR,
    CAST(arg_max(NAME_CONTRACT_STATUS, DAYS_DECISION) = 'Refused' AS INTEGER)
                                                                             AS PREV_LAST_WAS_REFUSED,

    -- amounts: what they asked for vs what they got
    AVG(AMT_APPLICATION)                                                     AS PREV_AMT_APPLICATION_MEAN,
    AVG(AMT_CREDIT)                                                          AS PREV_AMT_CREDIT_MEAN,
    AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))                             AS PREV_CREDIT_TO_ASKED_MEAN,
    AVG(AMT_ANNUITY)                                                         AS PREV_AMT_ANNUITY_MEAN,
    AVG(RATE_DOWN_PAYMENT)                                                   AS PREV_DOWN_PAYMENT_RATE_MEAN,
    AVG(CNT_PAYMENT)                                                         AS PREV_CNT_PAYMENT_MEAN,

    -- product mix: cash loans vs consumer (point-of-sale) loans
    AVG(CASE WHEN NAME_CONTRACT_TYPE = 'Cash loans' THEN 1.0 ELSE 0 END)     AS PREV_CASH_LOAN_SHARE,

    -- pricing: high-yield (expensive) loans signal riskier past borrowing
    AVG(CASE WHEN NAME_YIELD_GROUP = 'high' THEN 1.0 ELSE 0 END)             AS PREV_HIGH_YIELD_SHARE,

    -- approved loans that are still running (no real termination date yet)
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' AND DAYS_TERMINATION = 365243
             THEN 1 ELSE 0 END)                                              AS PREV_N_ACTIVE_APPROVED,
    MAX(days_termination_c)                                                  AS PREV_DAYS_LAST_TERMINATION,
    AVG(days_last_due_c - DAYS_FIRST_DUE)                                    AS PREV_LOAN_DURATION_MEAN
FROM p
GROUP BY SK_ID_CURR
