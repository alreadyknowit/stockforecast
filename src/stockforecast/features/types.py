"""Shared registry and calculation result types for feature modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    module: str
    description: str
    min_history: int
    inputs: tuple[str, ...]
    xs: bool
    sector_rel: bool


@dataclass
class FeatureValue:
    value: float | None
    status: str
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, value: float, **details: Any) -> FeatureValue:
        return cls(float(value), "OK", details=details)

    @classmethod
    def missing(cls, reason: str, **details: Any) -> FeatureValue:
        return cls(None, "MISSING", reason=reason, details=details)


__all__ = ["FeatureSpec", "FeatureValue"]
