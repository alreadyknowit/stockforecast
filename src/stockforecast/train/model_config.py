"""Load configs/model.yaml: missing-data tier thresholds and feature module groups."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stockforecast.features.types import XS_MODULE, FeatureSpec
from stockforecast.settings import DEFAULT_CONFIG_DIR


class TierThresholds(BaseModel):
    """Inclusive upper bounds of a feature's missing share for each tier."""

    model_config = ConfigDict(extra="forbid")

    core_max_missing: float = Field(default=0.10, ge=0, le=1)
    flagged_max_missing: float = Field(default=0.40, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> TierThresholds:
        if self.core_max_missing > self.flagged_max_missing:
            raise ValueError("core_max_missing must not exceed flagged_max_missing")
        return self


class WalkForwardConfig(BaseModel):
    """Retrain schedule, training-set minimums and targets of the module predictors."""

    model_config = ConfigDict(extra="forbid")

    retrain_every_weeks: int = Field(default=4, ge=1)
    min_train_dates: int = Field(default=26, ge=1)
    min_train_rows: int = Field(default=100, ge=1)
    min_ticker_labels: int = Field(default=8, ge=1)
    stock_target: str = "y_excess"
    regime_group: str = "regime"
    regime_target: str = "y_spy"


class PredictorConfig(BaseModel):
    """HistGradientBoostingRegressor parameters (min_samples_leaf from floor and share)."""

    model_config = ConfigDict(extra="forbid")

    loss: str = "squared_error"
    max_depth: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=0.05, gt=0)
    max_iter: int = Field(default=200, ge=1)
    min_samples_leaf_floor: int = Field(default=20, ge=1)
    min_samples_leaf_share: float = Field(default=0.05, ge=0, le=1)
    l2_regularization: float = Field(default=1.0, ge=0)
    early_stopping: bool = False
    random_state: int = 0


class ExplainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    permutation_repeats: int = Field(default=5, ge=1)
    top_importances: int = Field(default=10, ge=1)
    random_state: int = 0


class CombineConfig(BaseModel):
    """Constrained, lagged combination of the module predictions (configs/model.yaml combine)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    prior_total: float = Field(default=0.5, ge=0, le=1)
    penalty: float = Field(default=0.001, ge=0, alias="lambda")
    min_module_coverage: float = Field(default=0.6, ge=0, le=1)
    min_weight_dates: int = Field(default=12, ge=1)
    retrain_every_weeks: int = Field(default=4, ge=1)
    solver_max_iter: int = Field(default=500, ge=1)
    solver_ftol: float = Field(default=1e-10, gt=0)
    # Modules still trained and reported, but given weight 0 and never fit here.
    disabled_modules: list[str] = Field(default_factory=lambda: ["regime"])


class EvaluateConfig(BaseModel):
    """Out-of-sample evaluation report (configs/model.yaml evaluate, Prompt 14 on).

    HAC lag (horizon_weeks - 1) and the bootstrap block length (horizon_weeks)
    come from the dataset's horizon, not from here.
    """

    model_config = ConfigDict(extra="forbid")

    bootstrap_resamples: int = Field(default=2000, ge=1)
    bootstrap_seed: int = 0
    ci_level: float = Field(default=0.90, gt=0, lt=1)
    placebo_permutations: int = Field(default=1000, ge=1)
    placebo_seed: int = 0
    interval_levels: list[float] = Field(default_factory=lambda: [0.5, 0.8, 0.9])
    min_residuals: int = Field(default=30, ge=1)
    integrity_k: float = Field(default=1.0, ge=0)
    # integrity_score >= high -> high; >= medium -> medium; else low.
    integrity_high: float = Field(default=0.8, ge=0, le=1)
    integrity_medium: float = Field(default=0.5, ge=0, le=1)
    pit_bins: int = Field(default=10, ge=2)

    @model_validator(mode="after")
    def _check(self) -> EvaluateConfig:
        if self.integrity_medium > self.integrity_high:
            raise ValueError("evaluate.integrity_medium must not exceed integrity_high")
        if any(not 0 < level < 1 for level in self.interval_levels):
            raise ValueError("evaluate.interval_levels must lie strictly between 0 and 1")
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tiers: TierThresholds
    module_groups: dict[str, list[str]]
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    predictor: PredictorConfig = Field(default_factory=PredictorConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    combine: CombineConfig = Field(default_factory=CombineConfig)
    evaluate: EvaluateConfig = Field(default_factory=EvaluateConfig)


def load_model_config(config_dir: Path | str | None = None) -> ModelConfig:
    directory = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    path = directory / "model.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelConfig.model_validate(data)


def validate_module_groups(
    groups: dict[str, list[str]], registry: dict[str, FeatureSpec]
) -> dict[str, str]:
    """Check every registry module is in exactly one group; return module -> group.

    The cross-sectional module (xs) is not grouped itself: its features follow
    the group of their base feature (see ``feature_groups``).
    """
    module_to_group: dict[str, str] = {}
    problems: list[str] = []
    for group, modules in groups.items():
        for module in modules:
            if module in module_to_group:
                problems.append(
                    f"module {module} is in more than one group "
                    f"({module_to_group[module]}, {group})"
                )
            module_to_group[module] = group
    registry_modules = {spec.module for spec in registry.values()} - {XS_MODULE}
    for module in sorted(registry_modules - set(module_to_group)):
        problems.append(f"registry module {module} belongs to no group")
    for module in sorted(set(module_to_group) - registry_modules):
        problems.append(f"group module {module} is not a registry module")
    if XS_MODULE in module_to_group:
        problems.append("xs must not be grouped; xs features follow their base feature")
    if problems:
        raise ValueError("configs/model.yaml module_groups invalid: " + "; ".join(problems))
    return module_to_group


def feature_groups(
    registry: dict[str, FeatureSpec], module_to_group: dict[str, str]
) -> dict[str, str]:
    """Return feature name -> group (xs features use their base feature's module)."""
    result: dict[str, str] = {}
    for name, spec in registry.items():
        module = spec.module
        if module == XS_MODULE:
            if spec.base_feature is None:
                raise ValueError(f"xs feature {name} has no base feature")
            module = registry[spec.base_feature].module
        result[name] = module_to_group[module]
    return result


__all__ = [
    "CombineConfig",
    "EvaluateConfig",
    "ExplainConfig",
    "ModelConfig",
    "PredictorConfig",
    "WalkForwardConfig",
    "TierThresholds",
    "feature_groups",
    "load_model_config",
    "validate_module_groups",
]
