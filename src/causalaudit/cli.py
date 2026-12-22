"""CLI entrypoint for CausalAudit."""

from __future__ import annotations

import argparse
from pathlib import Path

from causalaudit.audit import run_all_audits
from causalaudit.config import load_config
from causalaudit.data import fetch_and_ingest_all
from causalaudit.inference import run_all_inference
from causalaudit.quasi import run_all_quasi_experiments
from causalaudit.report import generate_all_reports
from causalaudit.sql_runner import run_all_sql_audits
from causalaudit.uplift import run_uplift_benchmark


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CausalAudit experimentation & causal inference CLI")
    parser.add_argument(
        "stage",
        choices=["download", "sql", "audit", "infer", "uplift", "quasi", "report", "all"],
        help="Pipeline stage to run",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config")
    parser.add_argument("--overwrite", action="store_true", help="Re-download raw data")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.stage in ("download", "all"):
        fetch_and_ingest_all(cfg, overwrite=args.overwrite)
    if args.stage in ("sql", "all"):
        run_all_sql_audits(cfg)
    if args.stage in ("audit", "all"):
        run_all_audits(cfg)
    if args.stage in ("infer", "all"):
        run_all_inference(cfg)
    if args.stage in ("uplift", "all"):
        run_uplift_benchmark(cfg)
    if args.stage in ("quasi", "all"):
        run_all_quasi_experiments()
    if args.stage in ("report", "all"):
        generate_all_reports()


if __name__ == "__main__":
    main()
