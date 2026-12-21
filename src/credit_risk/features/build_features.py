"""Phase 2 — Run sql/*.sql against DuckDB, join on SK_ID_CURR, write features.parquet.

TODO:
- Execute each SQL file in sql/ in order
- LEFT JOIN all aggregates onto application_train/test
- Add application-level ratio features
- Save to cfg["paths"]["features_file"]
"""
