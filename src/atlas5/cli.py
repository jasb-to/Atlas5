"""Command-line entry point for scheduled Atlas5 jobs."""
from __future__ import annotations

import argparse
import json

from atlas5.market_data import run_ingestion
from atlas5.research import run_analysis
from atlas5.outcomes import run_evaluation
from atlas5.history_import import run_archive_import
from atlas5.paper import run_paper, run_telegram_test\nfrom atlas5.early_warning import run_early_warning


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas5")
    parser.add_argument("command", choices=["ingest", "analyse", "evaluate", "paper", "early-warning", "telegram-test", "import-history"])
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
    elif args.command == "early-warning":\n        result = run_early_warning()\n    elif args.command == "telegram-test":
        result = run_telegram_test()
    else:
        if not args.archive:
            parser.error("import-history requires --archive")
        result = run_archive_import(args.archive)
    print(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
