"""Thin source-tree entry point for configuration validation."""

from japanese_news_robustness.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["validate-config", *__import__("sys").argv[1:]]))
