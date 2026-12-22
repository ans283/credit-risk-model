-- Phase 2 — Monthly snapshots of previous Home Credit credit cards.
-- Utilisation (balance / limit) is one of the classic credit-risk signals.
WITH c AS (
    SELECT
        *,
        AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)            AS utilisation,
        AMT_PAYMENT_CURRENT / NULLIF(AMT_INST_MIN_REGULARITY, 0)    AS pay_to_min_ratio
    FROM credit_card_balance
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                        AS CC_N_MONTHS,
    COUNT(DISTINCT SK_ID_PREV)                                      AS CC_N_CARDS,

    -- utilisation
    AVG(utilisation)                                                AS CC_UTILISATION_MEAN,
    MAX(utilisation)                                                AS CC_UTILISATION_MAX,
    AVG(CASE WHEN MONTHS_BALANCE >= -6 THEN utilisation END)        AS CC_UTILISATION_MEAN_6M,
    AVG(AMT_BALANCE)                                                AS CC_BALANCE_MEAN,
    MAX(AMT_CREDIT_LIMIT_ACTUAL)                                    AS CC_LIMIT_MAX,

    -- spending behaviour (cash withdrawals are a known distress signal)
    AVG(AMT_DRAWINGS_CURRENT)                                       AS CC_DRAWINGS_MEAN,
    AVG(AMT_DRAWINGS_ATM_CURRENT)                                   AS CC_ATM_DRAWINGS_MEAN,
    AVG(CNT_DRAWINGS_ATM_CURRENT)                                   AS CC_ATM_DRAWINGS_CNT_MEAN,

    -- repayment
    AVG(pay_to_min_ratio)                                           AS CC_PAY_TO_MIN_RATIO_MEAN,
    AVG(CASE WHEN AMT_INST_MIN_REGULARITY > 0
              AND COALESCE(AMT_PAYMENT_CURRENT, 0) < AMT_INST_MIN_REGULARITY
             THEN 1.0 ELSE 0 END)                                   AS CC_BELOW_MIN_PAY_SHARE,

    -- delinquency
    MAX(SK_DPD)                                                     AS CC_DPD_MAX,
    AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0 END)                   AS CC_DPD_MONTH_SHARE
FROM c
GROUP BY SK_ID_CURR
