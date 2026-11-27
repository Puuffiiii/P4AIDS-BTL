"""Thin source-tree entry point for dataset auditing."""

from japanese_news_robustness.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["audit", *__import__("sys").argv[1:]]))

