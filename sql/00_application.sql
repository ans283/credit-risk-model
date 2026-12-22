-- Phase 2 — Application-level features (one row per SK_ID_CURR, train + test).
-- Keeps every raw column, cleans known anomalies and adds ratio features.
-- No TARGET-based logic here, so there is no leakage from combining train and test.
WITH app AS (
    SELECT *, 1 AS IS_TRAIN FROM application_train
    UNION ALL BY NAME
    SELECT *, 0 AS IS_TRAIN FROM application_test      -- TARGET becomes NULL
)
SELECT
    * REPLACE (
        CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE DAYS_EMPLOYED END AS DAYS_EMPLOYED,
        CASE WHEN CODE_GENDER = 'XNA' THEN NULL ELSE CODE_GENDER END       AS CODE_GENDER
    ),

    -- anomaly / missing flags (EDA: missingness is predictive)
    CAST(DAYS_EMPLOYED = 365243 AS INTEGER)          AS DAYS_EMPLOYED_ANOM,
    CAST(EXT_SOURCE_1 IS NULL AS INTEGER)            AS EXT_SOURCE_1_MISSING,
    CAST(EXT_SOURCE_3 IS NULL AS INTEGER)            AS EXT_SOURCE_3_MISSING,

    -- age / employment
    -DAYS_BIRTH / 365.25                                                  AS AGE_YEARS,
    CASE WHEN DAYS_EMPLOYED <> 365243 THEN DAYS_EMPLOYED / DAYS_BIRTH END AS EMPLOYED_TO_AGE_RATIO,

    -- affordability ratios
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0)        AS CREDIT_INCOME_RATIO,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)        AS ANNUITY_INCOME_RATIO,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)              AS PAYMENT_RATE,        -- ~ 1 / term
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)         AS CREDIT_GOODS_RATIO,  -- >1 = financing extras
    AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)    AS INCOME_PER_PERSON,

    -- external score combinations (strongest drivers in EDA)
    list_aggregate([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], 'avg')         AS EXT_SOURCE_MEAN,
    list_aggregate([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], 'min')         AS EXT_SOURCE_MIN,
    list_aggregate([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], 'max')         AS EXT_SOURCE_MAX,
    list_aggregate([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], 'stddev_samp') AS EXT_SOURCE_STD,
    EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3                                AS EXT_SOURCE_PROD,

    -- number of documents provided
    FLAG_DOCUMENT_2 + FLAG_DOCUMENT_3 + FLAG_DOCUMENT_4 + FLAG_DOCUMENT_5 + FLAG_DOCUMENT_6
      + FLAG_DOCUMENT_7 + FLAG_DOCUMENT_8 + FLAG_DOCUMENT_9 + FLAG_DOCUMENT_10 + FLAG_DOCUMENT_11
      + FLAG_DOCUMENT_12 + FLAG_DOCUMENT_13 + FLAG_DOCUMENT_14 + FLAG_DOCUMENT_15 + FLAG_DOCUMENT_16
      + FLAG_DOCUMENT_17 + FLAG_DOCUMENT_18 + FLAG_DOCUMENT_19 + FLAG_DOCUMENT_20 + FLAG_DOCUMENT_21
                                                                              AS DOCUMENT_COUNT
FROM app
