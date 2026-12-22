"""Phase 2 — Build the model feature table from the SQL files in sql/.

Each sql/NN_*.sql file is a SELECT that returns one row per SK_ID_CURR.
This script runs them inside DuckDB, LEFT JOINs every aggregate onto the
application table (train + test) and writes data/processed/features.parquet.

Usage:
    python -m credit_risk.features.build_features
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb

from credit_risk.config import PROJECT_ROOT, load_config

SQL_DIR = PROJECT_ROOT / "sql"
BASE_FILE = "00_application.sql"

# aggregate SQL file -> (CTE alias, column prefix, has-history flag name)
AGG_FILES: dict[str, tuple[str, str, str]] = {
    "01_bureau_agg.sql":               ("bur",  "BUR_",  "HAS_BUREAU_HISTORY"),
    "02_previous_application_agg.sql": ("prev", "PREV_", "HAS_PREV_APPLICATION"),
    "03_installments_agg.sql":         ("inst", "INST_", "HAS_INSTALMENT_HISTORY"),
    "04_pos_cash_agg.sql":             ("pos",  "POS_",  "HAS_POS_HISTORY"),
    "05_credit_card_agg.sql":          ("cc",   "CC_",   "HAS_CREDIT_CARD_HISTORY"),
}


def read_sql(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8").strip().rstrip(";")


def build_query(con: duckdb.DuckDBPyConnection) -> str:
    """Compose one query: base CTE + one CTE per aggregate file, then LEFT JOIN all."""
    ctes = [f"app AS (\n{read_sql(BASE_FILE)}\n)"]
    select_parts = ["app.*"]
    joins = []

    for file, (alias, prefix, flag) in AGG_FILES.items():
        sql = read_sql(file)
        ctes.append(f"{alias} AS (\n{sql}\n)")

        # Count columns (e.g. BUR_N_CREDITS) mean "how many" -> 0 when no history,
        # everything else (means, ratios) stays NULL so models see "unknown".
        cols = [r[0] for r in con.execute(f"DESCRIBE ({sql})").fetchall()]
        for col in cols:
            if col == "SK_ID_CURR":
                continue
            if col.startswith(f"{prefix}N_"):
                select_parts.append(f"COALESCE({alias}.{col}, 0) AS {col}")
            else:
                select_parts.append(f"{alias}.{col}")
        select_parts.append(f"CAST({alias}.SK_ID_CURR IS NOT NULL AS INTEGER) AS {flag}")
        joins.append(f"LEFT JOIN {alias} ON app.SK_ID_CURR = {alias}.SK_ID_CURR")
        
        
    # Cross-table features: need columns from more than one source
    select_parts += [
        "bur.BUR_ACTIVE_DEBT_SUM / NULLIF(app.AMT_INCOME_TOTAL, 0) AS DEBT_INCOME_RATIO",
        "app.AMT_CREDIT / NULLIF(prev.PREV_AMT_CREDIT_MEAN, 0) AS CREDIT_VS_PREV_MEAN",
    ]

    return (
        "WITH " + ",\n".join(ctes)
        + "\nSELECT\n    " + ",\n    ".join(select_parts)
        + "\nFROM app\n" + "\n".join(joins)
    )


def validate(con: duckdb.DuckDBPyConnection, out_file: Path) -> None:
    src = f"read_parquet('{out_file.as_posix()}')"
    n_rows, n_ids, n_train = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR), SUM(IS_TRAIN) FROM {src}"
    ).fetchone()
    expected = con.execute(
        "SELECT (SELECT COUNT(*) FROM application_train) + (SELECT COUNT(*) FROM application_test)"
    ).fetchone()[0]
    n_cols = len(con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall())

    assert n_rows == expected, f"row count {n_rows:,} != applications {expected:,} (join fan-out?)"
    assert n_ids == n_rows, "SK_ID_CURR is not unique"
    print(f"[ok] {n_rows:,} rows ({n_train:,} train / {n_rows - n_train:,} test), {n_cols} columns")

    flags = ", ".join(f"ROUND(AVG({f}) * 100, 1) AS {f}" for _, _, f in AGG_FILES.values())
    coverage = con.execute(f"SELECT {flags} FROM {src}").df().T
    coverage.columns = ["% of applicants"]
    print("\nHistory coverage:\n", coverage)


def build_features() -> Path:
    cfg = load_config()
    out_file = cfg["paths"]["features_file"]
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # read_only: the source tables are never modified, and the build can run
    # while a notebook also has the database open.
    con = duckdb.connect(str(cfg["paths"]["duckdb_file"]), read_only=True)
    try:
        t0 = time.time()
        query = build_query(con)
        con.execute(f"COPY ({query}) TO '{out_file.as_posix()}' (FORMAT parquet)")
        print(f"[ok] wrote {out_file.relative_to(PROJECT_ROOT)} in {time.time() - t0:.0f}s")
        validate(con, out_file)
    finally:
        con.close()
    return out_file


if __name__ == "__main__":
    build_features()
