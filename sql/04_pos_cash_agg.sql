-- Phase 2 — Monthly snapshots of previous POS / cash loans.
-- MONTHS_BALANCE is relative to the application (-1 = month before applying).
WITH latest AS (                               -- latest snapshot of each previous loan
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        arg_max(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE) AS remaining_instalments,
        arg_max(NAME_CONTRACT_STATUS, MONTHS_BALANCE)  AS last_status
    FROM POS_CASH_balance
    GROUP BY SK_ID_CURR, SK_ID_PREV
),
latest_agg AS (
    SELECT
        SK_ID_CURR,
        SUM(remaining_instalments)                                     AS POS_REMAINING_INSTALMENTS,
        AVG(CASE WHEN last_status = 'Completed' THEN 1.0 ELSE 0 END)   AS POS_COMPLETED_SHARE
    FROM latest
    GROUP BY SK_ID_CURR
),
monthly AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                       AS POS_N_MONTHS,
        COUNT(DISTINCT SK_ID_PREV)                                     AS POS_N_LOANS,
        MAX(SK_DPD)                                                    AS POS_DPD_MAX,
        AVG(SK_DPD)                                                    AS POS_DPD_MEAN,
        AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0 END)                  AS POS_DPD_MONTH_SHARE,
        MAX(SK_DPD_DEF)                                                AS POS_DPD_DEF_MAX,
        AVG(CASE WHEN MONTHS_BALANCE >= -12
                 THEN CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0 END END)    AS POS_DPD_MONTH_SHARE_12M
    FROM POS_CASH_balance
    GROUP BY SK_ID_CURR
)
SELECT m.*, l.POS_REMAINING_INSTALMENTS, l.POS_COMPLETED_SHARE
FROM monthly m
LEFT JOIN latest_agg l USING (SK_ID_CURR)
