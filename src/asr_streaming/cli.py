from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import load_config, prepare_paths
from .data.pipeline import prepare_data
from .evaluate import evaluate_experiments
from .report import build_report
from .train import train_experiments
from .utils.logging_utils import configure_logging

logger = logging.getLogger(__name__)


def _ensure_manifests(config: dict) -> None:
    manifests_dir = config["resolved_paths"]["manifests_dir"]
    required = [
        manifests_dir / "train.jsonl",
        manifests_dir / "dev-clean.jsonl",
        manifests_dir / "test-clean.jsonl",
        manifests_dir / "test-other.jsonl",
    ]
    if not all(path.exists() for path in required):
        logger.info("Required manifests missing, running data preparation")
        prepare_data(config)


def cmd_data(config: dict) -> None:
    prepare_data(config)


def cmd_train(config: dict) -> None:
    _ensure_manifests(config)
    train_experiments(config)


def cmd_eval(config: dict) -> None:
    _ensure_manifests(config)
    evaluate_experiments(config)


def cmd_report(config: dict) -> None:
    results_path = config["resolved_paths"]["artifacts_root"] / "results.json"
    if not results_path.exists():
        logger.info("results.json not found, running evaluation first")
        cmd_eval(config)

    report_path = config["resolved_paths"]["artifacts_root"] / "report.md"
    build_report(results_path=results_path, report_path=report_path)
    logger.info("Report written to %s", report_path)


def cmd_all(config: dict) -> None:
    cmd_data(config)
    cmd_train(config)
    cmd_eval(config)
    cmd_report(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive streaming ASR research CLI")
    parser.add_argument("command", choices=["data", "train", "eval", "report", "all"])
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(logging.INFO)

    config = prepare_paths(load_config(args.config))
    config["invocation"] = {"config_path": str(Path(args.config).resolve())}

    if args.command == "data":
        cmd_data(config)
    elif args.command == "train":
        cmd_train(config)
    elif args.command == "eval":
        cmd_eval(config)
    elif args.command == "report":
        cmd_report(config)
    elif args.command == "all":
        cmd_all(config)


if __name__ == "__main__":
    main()
