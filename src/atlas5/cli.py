"""Command-line entry point for scheduled Atlas5 jobs."""
from __future__ import annotations

import argparse
import json

from atlas5.market_data import run_ingestion
from atlas5.research import run_analysis
from atlas5.outcomes import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas5")
    parser.add_argument("command", choices=["ingest", "analyse", "evaluate"])
    args = parser.parse_args()
    if args.command == "ingest":
        result = run_ingestion()
    elif args.command == "analyse":
        result = run_analysis()
    else:
        result = run_evaluation()
    print(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
