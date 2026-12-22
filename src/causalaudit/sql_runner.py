"""Execute named SQL blocks from sql/*.sql files inside DuckDB."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb

from causalaudit.config import DATA_PROCESSED_DIR, RESULTS_DIR, SQL_DIR, ensure_dirs

BLOCK_RE = re.compile(r"--\s*\[name:\s*([a-zA-Z0-9_]+)\s*\]")


def parse_named_sql(path: Path) -> list[tuple[str, str]]:
    """Split a SQL file into (name, query) pairs using `-- [name: foo]` headers."""
    text = path.read_text(encoding="utf-8")
    matches = list(BLOCK_RE.finditer(text))
    if not matches:
        raise ValueError(f"No `-- [name: ...]` markers found in {path}")
    blocks: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        query = text[start:end].strip().rstrip(";").strip()
        if query:
            blocks.append((name, query))
    return blocks


def run_sql_suite(
    view_name: str,
    parquet_path: Path,
    sql_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Register a Parquet file as a DuckDB view and execute all named queries."""
    con = duckdb.connect()
    try:
        pq_sql = str(parquet_path).replace("'", "''")
        con.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{pq_sql}');")
        out: dict[str, list[dict[str, Any]]] = {}
        for name, query in parse_named_sql(sql_path):
            df = con.execute(query).fetchdf()
            # Convert numpy scalars / NaNs cleanly for JSON serialization
            records = json.loads(df.to_json(orient="records"))
            out[name] = records
        return out
    finally:
        con.close()


def run_all_sql_audits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run DuckDB SQL audit suites for both Criteo and Hillstrom."""
    ensure_dirs()
    c_pq = DATA_PROCESSED_DIR / cfg["datasets"]["criteo"]["parquet_filename"]
    h_pq = DATA_PROCESSED_DIR / cfg["datasets"]["hillstrom"]["parquet_filename"]
    results = {
        "criteo": run_sql_suite("criteo", c_pq, SQL_DIR / "audit_criteo.sql"),
        "hillstrom": run_sql_suite("hillstrom", h_pq, SQL_DIR / "audit_hillstrom.sql"),
    }
    out_path = RESULTS_DIR / "sql_readout.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
