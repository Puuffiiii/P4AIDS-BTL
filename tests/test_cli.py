from __future__ import annotations

from pathlib import Path

from japanese_news_robustness.cli import main


def test_validate_config_cli(tiny_project: dict[str, Path], tmp_path: Path, capsys) -> None:
    resolved = tmp_path / "resolved.yaml"
    exit_code = main(
        [
            "validate-config",
            "--config",
            str(tiny_project["config"]),
            "--out",
            str(resolved),
            "--set",
            "train.seeds=[21]",
        ]
    )
    assert exit_code == 0
    assert resolved.is_file()
    assert '"name": "integration_fixture"' in capsys.readouterr().out


def test_audit_cli_writes_manifest(tiny_project: dict[str, Path], tmp_path: Path, capsys) -> None:
    output = tmp_path / "audit"
    exit_code = main(
        [
            "audit",
            "--config",
            str(tiny_project["config"]),
            "--out",
            str(output),
        ]
    )
    assert exit_code == 0
    assert (output / "dataset_manifest.json").is_file()
    assert (output / "dataset_audit.json").is_file()
    assert '"rows": 42' in capsys.readouterr().out
