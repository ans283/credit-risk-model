-- Phase 2 — Example aggregation: credit bureau history per applicant.
-- Pattern for the other files: 02_previous_application_agg.sql,
-- 03_installments_agg.sql, 04_pos_cash_agg.sql, 05_credit_card_agg.sql
-- TODO: add bureau_balance (months overdue) and recent-window features.
SELECT
    SK_ID_CURR,
    COUNT(*)                                              AS bureau_n_credits,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS bureau_n_active,
    AVG(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1.0 ELSE 0 END) AS bureau_closed_share,
    SUM(AMT_CREDIT_SUM_DEBT)                              AS bureau_total_debt,
    MAX(CREDIT_DAY_OVERDUE)                               AS bureau_max_days_overdue
FROM bureau
GROUP BY SK_ID_CURR;
