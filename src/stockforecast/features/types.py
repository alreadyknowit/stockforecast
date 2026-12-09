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
    series: tuple[str, ...] = ()
    base_feature: str | None = None

    @property
    def is_global(self) -> bool:
        return self.module in GLOBAL_MODULES


GLOBAL_MODULES = frozenset({"macro", "fed", "market"})
TICKER_MODULES = frozenset(
    {"technical", "fundamental", "valuation", "technical_rel", "events", "news"}
)
XS_MODULE = "xs"
ALL_MODULES = GLOBAL_MODULES | TICKER_MODULES | {XS_MODULE}
GLOBAL_TICKER = "*"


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


__all__ = [
    "ALL_MODULES",
    "GLOBAL_MODULES",
    "GLOBAL_TICKER",
    "TICKER_MODULES",
    "XS_MODULE",
    "FeatureSpec",
    "FeatureValue",
]
