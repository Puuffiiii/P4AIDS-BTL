"""Dataset discovery and normalization for tabular and original LDCC layouts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import fingerprint_paths, sha256_text


class DatasetError(ValueError):
    """Raised when source files cannot satisfy the normalized data contract."""


CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "article_id": ("article_id", "id", "news_id", "document_id"),
    "category": ("category", "label", "class", "topic", "target"),
    "title_raw": ("title_raw", "title", "headline"),
    "body_raw": ("body_raw", "body", "content", "text", "article"),
    "url": ("url", "link", "source_url"),
    "date_raw": ("date_raw", "date", "datetime", "published_at", "timestamp"),
    "source_file": ("source_file", "filename", "file", "path"),
}


def _cfg_value(config: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = config.get(key, default)
    return value


def discover_source_files(path: str | Path, recursive: bool = True) -> list[Path]:
    """Return supported source files below a file or directory path."""

    source = Path(path).expanduser()
    if not source.exists():
        raise DatasetError(
            f"Dataset path does not exist: {source}. Place the downloaded dataset there "
            "or override data.path."
        )
    if source.is_file():
        return [source.resolve()]

    iterator = source.rglob("*") if recursive else source.glob("*")
    supported = {".csv", ".json", ".jsonl", ".ndjson", ".parquet", ".txt"}
    files = [item.resolve() for item in iterator if item.is_file() and item.suffix.lower() in supported]
    files = [item for item in files if item.name.lower() not in {"license.txt", "readme.txt"}]
    if not files:
        raise DatasetError(f"No supported dataset files found below: {source}")
    return sorted(files)


def _read_csv(path: Path, preferred_encoding: str) -> pd.DataFrame:
    encodings = list(dict.fromkeys([preferred_encoding, "utf-8-sig", "utf-8", "cp932"]))
    errors: list[str] = []
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise DatasetError(f"Unable to decode CSV {path}; attempts: {'; '.join(errors)}")


def _read_json(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    try:
        return pd.read_json(path)
    except ValueError:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            for key in ("data", "records", "articles", "items"):
                if isinstance(payload.get(key), list):
                    return pd.DataFrame(payload[key])
        return pd.DataFrame(payload)


def _read_original_text(path: Path, root: Path, encoding: str) -> dict[str, str]:
    try:
        raw = path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        raw = path.read_text(encoding="utf-8-sig")
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) < 3:
        raise DatasetError(f"Original-format article has fewer than three lines: {path}")
    body_lines = lines[3:]
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    relative = path.relative_to(root).as_posix()
    category = path.parent.name
    return {
        "category": category,
        "url": lines[0].strip(),
        "date_raw": lines[1].strip(),
        "title_raw": lines[2].strip(),
        "body_raw": "\n".join(body_lines).strip(),
        "source_file": relative,
    }


def _infer_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    normalized = {column.casefold().strip(): column for column in columns}
    for alias in aliases:
        if alias.casefold() in normalized:
            return normalized[alias.casefold()]
    return None


def normalize_columns(frame: pd.DataFrame, explicit: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Map a source table to the canonical article schema without guessing labels."""

    explicit = explicit or {}
    source_columns = [str(column) for column in frame.columns]
    mapped: dict[str, pd.Series] = {}
    for canonical, aliases in CANONICAL_ALIASES.items():
        source_name = explicit.get(canonical) or _infer_column(source_columns, aliases)
        if source_name is not None:
            if source_name not in frame.columns:
                raise DatasetError(
                    f"Configured source column {source_name!r} for {canonical!r} was not found; "
                    f"available columns: {source_columns}"
                )
            mapped[canonical] = frame[source_name]

    if "category" not in mapped:
        raise DatasetError(
            "Could not identify the target category column. Set data.columns.category explicitly; "
            f"available columns: {source_columns}"
        )
    if "title_raw" not in mapped and "body_raw" not in mapped:
        raise DatasetError(
            "Could not identify either title or body text. Set data.columns.title_raw/body_raw; "
            f"available columns: {source_columns}"
        )

    result = pd.DataFrame(mapped)
    for column in ("title_raw", "body_raw", "url", "date_raw", "source_file"):
        if column not in result:
            result[column] = ""
    for column in ("category", "title_raw", "body_raw", "url", "date_raw", "source_file"):
        result[column] = result[column].fillna("").astype(str)
    if "article_id" in result:
        result["article_id"] = result["article_id"].fillna("").astype(str)
    else:
        result["article_id"] = ""
    return result


def _stable_article_ids(frame: pd.DataFrame) -> pd.Series:
    ids: list[str] = []
    seen: dict[str, int] = {}
    for row in frame.itertuples(index=False):
        current = str(row.article_id).strip()
        basis = current or str(row.url).strip() or str(row.source_file).strip()
        if not basis:
            basis = f"{row.title_raw}\n{row.body_raw}"
        candidate = current or sha256_text(basis)[:20]
        occurrence = seen.get(candidate, 0)
        seen[candidate] = occurrence + 1
        ids.append(candidate if occurrence == 0 else f"{candidate}-{occurrence}")
    return pd.Series(ids, index=frame.index, dtype="string")


def load_dataset(data_config: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load source files and return canonical records plus a verifiable manifest."""

    source = Path(str(_cfg_value(data_config, "path"))).expanduser().resolve()
    recursive = bool(_cfg_value(data_config, "recursive", True))
    requested_format = str(_cfg_value(data_config, "format", "auto")).lower()
    encoding = str(_cfg_value(data_config, "encoding", "utf-8"))
    explicit_columns = _cfg_value(data_config, "columns", {})
    files = discover_source_files(source, recursive=recursive)
    root = source if source.is_dir() else source.parent

    tabular = [item for item in files if item.suffix.lower() in {".csv", ".json", ".jsonl", ".ndjson", ".parquet"}]
    text_files = [item for item in files if item.suffix.lower() == ".txt"]
    use_text = requested_format in {"ldcc", "text", "txt"} or (
        requested_format == "auto" and not tabular and bool(text_files)
    )

    if use_text:
        records: list[dict[str, str]] = []
        parse_errors: list[dict[str, str]] = []
        for path in text_files:
            try:
                records.append(_read_original_text(path, root, encoding))
            except (DatasetError, UnicodeError) as exc:
                parse_errors.append({"path": str(path), "error": str(exc)})
        if not records:
            raise DatasetError(f"Every original-format text file failed to parse: {parse_errors[:5]}")
        frame = normalize_columns(pd.DataFrame(records), explicit_columns)
    else:
        if not tabular:
            raise DatasetError(
                f"Requested format {requested_format!r} needs a tabular file, but none was found"
            )
        frames: list[pd.DataFrame] = []
        for path in tabular:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                current = _read_csv(path, encoding)
            elif suffix in {".json", ".jsonl", ".ndjson"}:
                current = _read_json(path)
            else:
                current = pd.read_parquet(path)
            current = current.copy()
            if _infer_column([str(column) for column in current.columns], CANONICAL_ALIASES["source_file"]) is None:
                current["source_file"] = path.relative_to(root).as_posix()
            frames.append(normalize_columns(current, explicit_columns))
        frame = pd.concat(frames, ignore_index=True, sort=False)
        parse_errors = []

    frame["article_id"] = _stable_article_ids(frame)
    dataset_hash, inventory = fingerprint_paths(files, root)
    manifest = {
        "dataset_name": "Livedoor News Corpus",
        "source_path": str(source),
        "source_format": "ldcc_text" if use_text else "tabular",
        "sha256": dataset_hash,
        "files": inventory,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "number_of_classes": int(frame["category"].nunique()),
        "label_mapping": sorted(frame["category"].dropna().astype(str).unique().tolist()),
        "parse_errors": parse_errors,
        "license_notes": "Verify the license in the downloaded source before redistributing article text.",
    }
    return frame.reset_index(drop=True), manifest

