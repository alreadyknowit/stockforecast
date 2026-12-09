"""Load the configured feature registry and numeric calculation settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from stockforecast.features.types import FeatureSpec
from stockforecast.settings import PROJECT_ROOT


def load_feature_config(config_dir: Path | str | None = None) -> dict[str, Any]:
    directory = Path(config_dir) if config_dir is not None else PROJECT_ROOT / "configs"
    path = directory / "features.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("registry"), dict):
        raise ValueError(f"{path} must define a feature registry")
    return data


def feature_registry(config: dict[str, Any]) -> dict[str, FeatureSpec]:
    registry: dict[str, FeatureSpec] = {}
    for name, definition in config["registry"].items():
        registry[name] = FeatureSpec(
            name=name,
            module=str(definition["module"]),
            description=str(definition["description"]),
            min_history=int(definition["min_history"]),
            inputs=tuple(str(value) for value in definition["inputs"]),
            xs=bool(definition["xs"]),
            sector_rel=bool(definition["sector_rel"]),
        )
    return registry


def load_fundamentals_map(config_dir: Path | str | None = None) -> dict[str, Any]:
    directory = Path(config_dir) if config_dir is not None else PROJECT_ROOT / "configs"
    path = directory / "fundamentals_map.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain mappings")
    return data


__all__ = ["feature_registry", "load_feature_config", "load_fundamentals_map"]
