"""Command-line interface for validation, audit, and E0-E5 execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .audit import audit_dataset
from .config import ConfigError, dump_config, load_config
from .data import DatasetError, load_dataset
from .duplicates import assign_near_duplicate_groups
from .experiments import run_experiment
from .preprocessing import prepare_dataset
from .utils import write_json


def build_parser() -> argparse.ArgumentParser:
    """Build the project CLI parser."""

    parser = argparse.ArgumentParser(
        prog="jnr",
        description="Audit Livedoor data and run the controlled E0-E5 experiment pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="Resolve and validate YAML configuration")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--out", type=Path)
    validate.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    audit = subparsers.add_parser("audit", help="Load data and write manifest/audit without training")
    audit.add_argument("--config", required=True, type=Path)
    audit.add_argument("--out", required=True, type=Path)
    audit.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    run = subparsers.add_parser("run", help="Run configured E0-E5 experiments")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return parser


def _audit(config_path: Path, output: Path, overrides: list[str]) -> dict[str, object]:
    config = load_config(config_path, overrides)
    raw, manifest = load_dataset(config.data)
    prepared = prepare_dataset(raw, config.data.normalization)
    prepared, near_duplicate_manifest = assign_near_duplicate_groups(
        prepared, config.data.get("near_duplicates", {})
    )
    summary, issues, distribution = audit_dataset(prepared)
    summary["near_duplicate_detection"] = near_duplicate_manifest
    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest, output / "dataset_manifest.json")
    write_json(summary, output / "dataset_audit.json")
    issues.to_csv(output / "data_quality_summary.csv", index=False)
    distribution.to_csv(output / "class_distribution.csv", index=False)
    return {"output_directory": str(output.resolve()), "rows": len(prepared), "classes": manifest["number_of_classes"]}


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one CLI command and return a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_config(args.config, args.overrides)
            if args.out:
                dump_config(config, args.out)
            payload = config.to_dict()
        elif args.command == "audit":
            payload = _audit(args.config, args.out, args.overrides)
        else:
            config = load_config(args.config, args.overrides)
            payload = run_experiment(config)
    except (ConfigError, DatasetError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
