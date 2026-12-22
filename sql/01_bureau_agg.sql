-- Phase 2 — Credit bureau history per applicant (bureau + bureau_balance).
-- All bureau records are from BEFORE the application date, so no leakage.
-- bureau_balance STATUS: 0 = no DPD, 1..5 = DPD buckets (5 = 120+ days / written off),
-- C = closed, X = unknown.
WITH bb AS (                                   -- step 1: one row per bureau credit
    SELECT
        SK_ID_BUREAU,
        COUNT(*)                                                         AS months,
        AVG(CASE WHEN STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0 END) AS dpd_share,
        MAX(CASE WHEN STATUS IN ('1','2','3','4','5') THEN CAST(STATUS AS INTEGER) ELSE 0 END)
                                                                         AS max_dpd_status,
        AVG(CASE WHEN MONTHS_BALANCE >= -12
                 THEN CASE WHEN STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0 END END)
                                                                         AS dpd_share_12m
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
)
SELECT                                         -- step 2: one row per applicant
    b.SK_ID_CURR,
    COUNT(*)                                                            AS BUR_N_CREDITS,
    SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)         AS BUR_N_ACTIVE,
    AVG(CASE WHEN b.CREDIT_ACTIVE = 'Closed' THEN 1.0 ELSE 0 END)       AS BUR_CLOSED_SHARE,
    COUNT(DISTINCT b.CREDIT_TYPE)                                       AS BUR_N_CREDIT_TYPES,
    SUM(CASE WHEN b.CREDIT_TYPE = 'Credit card' THEN 1 ELSE 0 END)      AS BUR_N_CREDIT_CARDS,
    SUM(CASE WHEN b.CREDIT_TYPE = 'Microloan'   THEN 1 ELSE 0 END)      AS BUR_N_MICROLOANS,

    -- timing (days relative to current application, negative = past)
    MAX(b.DAYS_CREDIT)                                                  AS BUR_DAYS_LAST_CREDIT,
    MIN(b.DAYS_CREDIT)                                                  AS BUR_DAYS_FIRST_CREDIT,
    SUM(CASE WHEN b.DAYS_CREDIT >= -365 THEN 1 ELSE 0 END)              AS BUR_N_CREDITS_LAST_YEAR,
    AVG(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN b.DAYS_CREDIT_ENDDATE END)
                                                                        AS BUR_ACTIVE_DAYS_TO_END_MEAN,

    -- amounts
    SUM(b.AMT_CREDIT_SUM)                                               AS BUR_CREDIT_SUM,
    SUM(b.AMT_CREDIT_SUM_DEBT)                                          AS BUR_DEBT_SUM,
    SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN b.AMT_CREDIT_SUM_DEBT END)
                                                                        AS BUR_ACTIVE_DEBT_SUM,
    SUM(b.AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(b.AMT_CREDIT_SUM), 0)       AS BUR_DEBT_CREDIT_RATIO,
    SUM(b.AMT_CREDIT_SUM_OVERDUE)                                       AS BUR_OVERDUE_SUM,
    MAX(b.AMT_CREDIT_MAX_OVERDUE)                                       AS BUR_MAX_OVERDUE_AMT,

    -- delinquency
    MAX(b.CREDIT_DAY_OVERDUE)                                           AS BUR_MAX_DAYS_OVERDUE,
    SUM(CASE WHEN b.CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END)           AS BUR_N_OVERDUE_NOW,
    SUM(b.CNT_CREDIT_PROLONG)                                           AS BUR_N_PROLONGED,

    -- monthly history from bureau_balance
    AVG(bb.dpd_share)                                                   AS BUR_BB_DPD_SHARE_MEAN,
    AVG(bb.dpd_share_12m)                                               AS BUR_BB_DPD_SHARE_12M,
    MAX(bb.max_dpd_status)                                              AS BUR_BB_MAX_DPD_STATUS,
    AVG(bb.months)                                                      AS BUR_BB_MONTHS_MEAN
FROM bureau b
LEFT JOIN bb USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR
