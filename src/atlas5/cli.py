"""Command-line entry point for scheduled Atlas5 jobs."""
from __future__ import annotations

import argparse
import json

from atlas5.market_data import audit_market_data, run_ingestion
from atlas5.research import run_analysis
from atlas5.outcomes import run_evaluation
from atlas5.history_import import run_archive_import
from atlas5.paper import run_paper, run_telegram_test
from atlas5.early_warning import run_early_warning
from atlas5.capture_evaluation import run_capture_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas5")
    parser.add_argument("command", choices=["ingest", "analyse", "evaluate", "paper", "early-warning", "capture-evaluate", "telegram-test", "import-history", "audit"])
    parser.add_argument("--archive", help="Path to a combined Kraken OHLCVT ZIP archive")
    args = parser.parse_args()
    if args.command == "ingest":
        result = run_ingestion()
    elif args.command == "analyse":
        result = run_analysis()
    elif args.command == "evaluate":
        result = run_evaluation()
    elif args.command == "paper":
        result = run_paper()
    elif args.command == "early-warning":
        result = run_early_warning()
    elif args.command == "capture-evaluate":
        result = run_capture_evaluation()
    elif args.command == "telegram-test":
        result = run_telegram_test()
    elif args.command == "audit":
        result = audit_market_data()
    else:
        if not args.archive:
            parser.error("import-history requires --archive")
        result = run_archive_import(args.archive)
    print(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
