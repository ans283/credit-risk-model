"""Load the Home Credit CSVs from data/raw/ into a local DuckDB database.

Usage:
    python -m credit_risk.data.load_data
"""
from __future__ import annotations

import duckdb

from credit_risk.config import load_config


def load_csvs_to_duckdb() -> None:
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_dir"]
    db_file = cfg["paths"]["duckdb_file"]
    db_file.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_file))
    try:
        for table in cfg["tables"]:
            csv_path = raw_dir / f"{table}.csv"
            if not csv_path.exists():
                print(f"[skip] {csv_path.name} not found")
                continue
            con.execute(
                f"CREATE OR REPLACE TABLE {table} AS "
                f"SELECT * FROM read_csv_auto(?, header=true, sample_size=-1)",
                [str(csv_path)],
            )
            n_rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            n_cols = len(con.execute(f"DESCRIBE {table}").fetchall())
            print(f"[ok]   {table:<25} {n_rows:>10,} rows  {n_cols:>4} cols")
    finally:
        con.close()


def get_connection(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Open the project DuckDB database (use in notebooks and feature code)."""
    cfg = load_config()
    return duckdb.connect(str(cfg["paths"]["duckdb_file"]), read_only=read_only)


if __name__ == "__main__":
    load_csvs_to_duckdb()
