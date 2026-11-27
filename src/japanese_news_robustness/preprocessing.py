"""Minimal text preservation, normalization, script profiles, and duplicate IDs."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

import pandas as pd


CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str, unicode_form: str = "NFC", collapse_whitespace: bool = True) -> str:
    """Apply conservative Unicode/control normalization without deleting content tokens."""

    value = "" if text is None else str(text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = unicodedata.normalize(unicode_form, value)
    value = CONTROL_RE.sub("", value)
    if collapse_whitespace:
        value = HORIZONTAL_SPACE_RE.sub(" ", value)
        value = BLANK_LINES_RE.sub("\n\n", value)
        value = "\n".join(line.strip() for line in value.split("\n"))
    return value.strip()


def _text_hash(title: str, body: str) -> str:
    return hashlib.sha256(f"{title}\n{body}".encode("utf-8")).hexdigest()[:24]


def script_counts(text: str) -> dict[str, float | int]:
    """Count major Japanese script groups using explicit Unicode ranges."""

    counts = {"kanji": 0, "hiragana": 0, "katakana": 0, "latin": 0, "digit": 0, "other": 0}
    denominator = 0
    for char in str(text):
        if char.isspace():
            continue
        denominator += 1
        code = ord(char)
        if (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x20000 <= code <= 0x2FA1F):
            counts["kanji"] += 1
        elif 0x3040 <= code <= 0x309F:
            counts["hiragana"] += 1
        elif (0x30A0 <= code <= 0x30FF) or (0x31F0 <= code <= 0x31FF) or (0xFF65 <= code <= 0xFF9F):
            counts["katakana"] += 1
        elif char.isascii() and char.isalpha():
            counts["latin"] += 1
        elif char.isdigit():
            counts["digit"] += 1
        else:
            counts["other"] += 1
    result: dict[str, float | int] = {"script_char_count": denominator}
    result.update({f"{key}_count": value for key, value in counts.items()})
    result.update(
        {f"{key}_ratio": (value / denominator if denominator else 0.0) for key, value in counts.items()}
    )
    return result


def prepare_dataset(frame: pd.DataFrame, normalization: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Preserve raw fields and add normalized text, lengths, scripts, and duplicate groups."""

    settings = normalization or {}
    unicode_form = str(settings.get("unicode_form", "NFC"))
    collapse = bool(settings.get("collapse_whitespace", True))
    result = frame.copy()
    for source, target in (("title_raw", "title_norm"), ("body_raw", "body_norm")):
        result[target] = result[source].map(
            lambda value: normalize_text(value, unicode_form=unicode_form, collapse_whitespace=collapse)
        )
    result["title_char_count"] = result["title_norm"].str.len().astype(int)
    result["body_char_count"] = result["body_norm"].str.len().astype(int)
    combined = result["title_norm"] + "\n" + result["body_norm"]
    result["exact_duplicate_group"] = [
        _text_hash(title, body)
        for title, body in zip(result["title_norm"], result["body_norm"], strict=True)
    ]
    result["near_duplicate_group"] = result["exact_duplicate_group"]
    profiles = pd.DataFrame([script_counts(text) for text in combined], index=result.index)
    return pd.concat([result, profiles], axis=1)
