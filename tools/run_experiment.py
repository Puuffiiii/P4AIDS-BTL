"""Thin source-tree entry point for the E0-E5 runner."""

from japanese_news_robustness.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["run", *__import__("sys").argv[1:]]))

