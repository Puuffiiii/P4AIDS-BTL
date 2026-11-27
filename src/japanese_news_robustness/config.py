"""YAML configuration loading with recursive inheritance and dotted overrides."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is malformed or incomplete."""


class Config(MutableMapping[str, Any]):
    """Dictionary wrapper that also exposes mapping keys as attributes."""

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        object.__setattr__(self, "_data", {})
        for key, value in (values or {}).items():
            self._data[str(key)] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, Config):
            return value
        if isinstance(value, Mapping):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    @classmethod
    def _unwrap(cls, value: Any) -> Any:
        if isinstance(value, Config):
            return {key: cls._unwrap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._unwrap(item) for item in value]
        return deepcopy(value)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached plain-dictionary representation."""

        return self._unwrap(self)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = self._wrap(value)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        if key.startswith("_"):
            object.__setattr__(self, key, value)
        else:
            self[key] = value

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


def deep_merge(parent: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings, with child values taking precedence."""

    merged = deepcopy(dict(parent))
    for key, value in child.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_yaml_recursive(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ConfigError(f"Circular _base_ inheritance detected: {chain}")
    if not resolved.is_file():
        raise ConfigError(f"Configuration file does not exist: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"Top-level YAML value must be a mapping: {resolved}")

    current = dict(loaded)
    bases = current.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(item, str) for item in bases):
        raise ConfigError(f"_base_ must be a path or list of paths: {resolved}")

    merged: dict[str, Any] = {}
    for base in bases:
        base_values = _load_yaml_recursive(resolved.parent / base, (*stack, resolved))
        merged = deep_merge(merged, base_values)
    return deep_merge(merged, current)


def set_dotted(mapping: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested mapping value using a key such as ``train.seed``."""

    parts = [part for part in dotted_key.split(".") if part]
    if not parts:
        raise ConfigError("Override key cannot be empty")
    cursor: MutableMapping[str, Any] = mapping
    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            cursor[part] = {}
        elif not isinstance(existing, MutableMapping):
            raise ConfigError(
                f"Cannot set '{dotted_key}': '{part}' is not a mapping"
            )
        cursor = cursor[part]
    cursor[parts[-1]] = value


def get_dotted(mapping: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested mapping value with a dotted key."""

    cursor: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def apply_overrides(values: Mapping[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``KEY=YAML_VALUE`` command-line overrides to a mapping."""

    result = deepcopy(dict(values))
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must have KEY=VALUE form: {item!r}")
        key, raw_value = item.split("=", 1)
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML override value for {key!r}: {raw_value}") from exc
        set_dotted(result, key.strip(), value)
    return result


def validate_config(values: Mapping[str, Any]) -> None:
    """Validate fields required by the E0-E5 runner."""

    required = [
        "name",
        "data.path",
        "data.split.train_size",
        "data.split.validation_size",
        "data.split.test_size",
        "model.input_fields",
        "model.classifier",
        "train.seeds",
        "output.root",
    ]
    missing = [key for key in required if get_dotted(values, key) is None]
    if missing:
        raise ConfigError(f"Missing required configuration fields: {', '.join(missing)}")

    sizes = [
        float(get_dotted(values, "data.split.train_size")),
        float(get_dotted(values, "data.split.validation_size")),
        float(get_dotted(values, "data.split.test_size")),
    ]
    if any(size <= 0 or size >= 1 for size in sizes):
        raise ConfigError("All split sizes must be strictly between 0 and 1")
    if abs(sum(sizes) - 1.0) > 1e-8:
        raise ConfigError(f"Split sizes must sum to 1.0, got {sum(sizes):.8f}")

    fields = get_dotted(values, "model.input_fields")
    allowed_fields = {"title", "body"}
    if not isinstance(fields, list) or not fields or not set(fields) <= allowed_fields:
        raise ConfigError("model.input_fields must be a non-empty list of title/body")

    seeds = get_dotted(values, "train.seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise ConfigError("train.seeds must be a non-empty list of integers")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load, resolve, override, and validate one YAML configuration."""

    values = _load_yaml_recursive(Path(path), ())
    values = apply_overrides(values, overrides)
    validate_config(values)
    return Config(values)


def dump_config(config: Config | Mapping[str, Any], path: str | Path) -> Path:
    """Write a resolved configuration as YAML."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    values = config.to_dict() if isinstance(config, Config) else deepcopy(dict(config))
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(values, handle, allow_unicode=True, sort_keys=False)
    return destination

