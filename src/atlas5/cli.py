"""Command-line entry point for scheduled Atlas5 jobs."""
from __future__ import annotations

import argparse
import json

from atlas5.market_data import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas5")
    parser.add_argument("command", choices=["ingest"])
    args = parser.parse_args()
    if args.command == "ingest":
        print(json.dumps(run_ingestion(), sort_keys=True))


if __name__ == "__main__":
    main()
