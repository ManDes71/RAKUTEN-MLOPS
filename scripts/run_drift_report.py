#!/usr/bin/env python3
"""
CLI entrypoint to generate Evidently drift reports between the baseline
artifacts and the latest weekly dataset (data/last-week by default).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.monitoring.evidently_runner import DriftReportConfig, EvidentlyDriftRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Evidently drift report.")
    parser.add_argument("--baseline-dir", default="artifacts", help="Directory containing X_train.pkl / y_train.pkl.")
    parser.add_argument("--current-dir", default="data/last-week", help="Directory with X_current.csv / Y_current.csv.")
    parser.add_argument("--output-dir", default="artifacts/evidently_reports", help="Destination root for reports.")
    parser.add_argument("--baseline-x", default="X_ref_balanced.csv")
    parser.add_argument("--baseline-y", default="y_ref_balanced.csv")
    parser.add_argument("--current-x", default="X_week.csv")
    parser.add_argument("--current-y", default="Y_week.csv")
    parser.add_argument("--metadata-file", default="metadata.json", help="Optional metadata filename inside current dir.")
    parser.add_argument("--target-column", default="prdtypecode")
    parser.add_argument("--no-text-preprocess", action="store_true", help="Disable TextPreprocessor on current data.")
    parser.add_argument("--timestamp", default=None, help="Override timestamp used for the output directory name.")
    parser.add_argument("--log-level", default="INFO", help="Logging level (INFO, DEBUG, ...).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    config = DriftReportConfig(
        baseline_dir=Path(args.baseline_dir),
        current_dir=Path(args.current_dir),
        output_dir=Path(args.output_dir),
        baseline_x_name=args.baseline_x,
        baseline_y_name=args.baseline_y,
        current_x_name=args.current_x,
        current_y_name=args.current_y,
        metadata_filename=args.metadata_file,
        target_column=args.target_column,
        preprocess_text=not args.no_text_preprocess,
        timestamp=args.timestamp,
    )

    runner = EvidentlyDriftRunner(config)
    output_dir, _ = runner.run()
    logging.info("Drift report generated under %s", output_dir)


if __name__ == "__main__":
    main()

