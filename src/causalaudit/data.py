"""Dataset download, SHA-256 checksumming, DuckDB Parquet ingest, and validation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import requests

from causalaudit.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, RESULTS_DIR, ensure_dirs

CRITEO_EXPECTED_COLS = [
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
    "treatment", "conversion", "visit", "exposure",
]

HILLSTROM_EXPECTED_COLS = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 60, overwrite: bool = False) -> dict[str, Any]:
    """Stream-download a remote file safely with size and timing metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite and dest.stat().st_size > 0:
        return {
            "url": url,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "cached": True,
            "elapsed_s": 0.0,
        }

    t0 = time.perf_counter()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    elapsed = time.perf_counter() - t0
    return {
        "url": url,
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "cached": False,
        "elapsed_s": round(elapsed, 2),
    }


def ingest_csv_to_parquet(
    raw_path: Path,
    parquet_path: Path,
    expected_cols: list[str],
    compression: str = "ZSTD",
) -> dict[str, Any]:
    """Convert raw CSV or CSV.GZ into Parquet using DuckDB and validate schema/nulls."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        raw_sql = str(raw_path).replace("'", "''")
        pq_sql = str(parquet_path).replace("'", "''")
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{raw_sql}', header=true)
            ) TO '{pq_sql}' (FORMAT PARQUET, COMPRESSION {compression});
            """
        )
        cols = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall()]
        missing = [c for c in expected_cols if c not in cols]
        extra = [c for c in cols if c not in expected_cols]
        if missing:
            raise ValueError(f"Schema mismatch in {raw_path.name}: missing {missing}")

        row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')").fetchone()[0])
        null_exprs = ", ".join(f"SUM(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END) AS \"{c}\"" for c in cols)
        null_row = con.execute(f"SELECT {null_exprs} FROM read_parquet('{pq_sql}')").fetchone()
        null_counts = {c: int(v) for c, v in zip(cols, null_row, strict=True)}
        schema_rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall()
        dtypes = {r[0]: r[1] for r in schema_rows}
    finally:
        con.close()

    return {
        "raw_file": raw_path.name,
        "parquet_file": parquet_path.name,
        "parquet_bytes": parquet_path.stat().st_size,
        "rows": row_count,
        "columns": cols,
        "extra_columns": extra,
        "dtypes": dtypes,
        "null_counts": null_counts,
        "total_nulls": sum(null_counts.values()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def fetch_and_ingest_all(cfg: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    """Download and convert both Criteo Uplift v2.1 and Hillstrom datasets to Parquet."""
    ensure_dirs()
    manifest: dict[str, Any] = {"datasets": {}}

    c_cfg = cfg["datasets"]["criteo"]
    c_raw = DATA_RAW_DIR / c_cfg["raw_filename"]
    c_pq = DATA_PROCESSED_DIR / c_cfg["parquet_filename"]
    c_dl = download_file(c_cfg["url"], c_raw, timeout=180, overwrite=overwrite)
    c_ing = ingest_csv_to_parquet(c_raw, c_pq, CRITEO_EXPECTED_COLS)
    manifest["datasets"]["criteo"] = {
        "source_url": c_cfg["url"],
        "raw_bytes": c_dl["bytes"],
        "raw_sha256": c_dl["sha256"],
        "download_cached": c_dl["cached"],
        "download_elapsed_s": c_dl["elapsed_s"],
        "ingest": c_ing,
    }

    h_cfg = cfg["datasets"]["hillstrom"]
    h_raw = DATA_RAW_DIR / h_cfg["raw_filename"]
    h_pq = DATA_PROCESSED_DIR / h_cfg["parquet_filename"]
    h_dl = download_file(h_cfg["url"], h_raw, timeout=60, overwrite=overwrite)
    h_ing = ingest_csv_to_parquet(h_raw, h_pq, HILLSTROM_EXPECTED_COLS)
    manifest["datasets"]["hillstrom"] = {
        "source_url": h_cfg["url"],
        "raw_bytes": h_dl["bytes"],
        "raw_sha256": h_dl["sha256"],
        "download_cached": h_dl["cached"],
        "download_elapsed_s": h_dl["elapsed_s"],
        "ingest": h_ing,
    }

    out_path = RESULTS_DIR / "data_manifest.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
