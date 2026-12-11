"""Overlap-aware statistics for the evaluation report (numpy / scipy only).

12-week labels on a weekly grid overlap, so neighbouring dates are strongly
autocorrelated. Two tools account for it:

- Newey-West HAC (Bartlett kernel) standard errors of the mean of a per-date
  series, with lag ``horizon_weeks - 1``;
- a moving-block bootstrap over grid dates with block length ``horizon_weeks``.
  Panel statistics are written as ratios of per-date sums, so one resample is a
  vector of date counts and every statistic is a matrix product.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def newey_west_variance(values: np.ndarray, lag: int) -> float:
    """Long-run variance of a series (Bartlett weights 1 - l / (lag + 1))."""
    x = np.asarray(values, dtype="float64")
    n = len(x)
    if n == 0:
        return math.nan
    centered = x - x.mean()
    variance = float(centered @ centered) / n
    for step in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - step / (lag + 1.0)
        variance += 2.0 * weight * float(centered[step:] @ centered[:-step]) / n
    return max(variance, 0.0)


def hac_standard_error(values: np.ndarray, lag: int) -> float:
    """Newey-West standard error of the mean of ``values``."""
    n = len(values)
    if n < 2:
        return math.nan
    return math.sqrt(newey_west_variance(values, lag) / n)


def iid_standard_error(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return math.nan
    return float(np.std(values, ddof=1)) / math.sqrt(n)


def hac_t_stat(values: np.ndarray, lag: int) -> float:
    """mean / HAC standard error (0 when the series is identically 0, NaN if undefined)."""
    x = np.asarray(values, dtype="float64")
    if len(x) < 2:
        return math.nan
    mean = float(x.mean())
    se = hac_standard_error(x, lag)
    if se == 0:
        return 0.0 if mean == 0 else math.nan
    return mean / se


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float
    n_dates: int


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int) -> TestResult:
    """DM test of equal loss on per-date losses (a - b; negative = a better).

    The statistic is the mean differential over its Newey-West standard error;
    the two-sided p-value uses a t distribution with n_dates - 1 degrees of
    freedom (more conservative than the normal for few dates). Identical losses
    give statistic 0 and p-value 1.
    """
    from scipy import stats

    diff = np.asarray(loss_a, dtype="float64") - np.asarray(loss_b, dtype="float64")
    n = len(diff)
    if n < 2:
        return TestResult(math.nan, math.nan, n)
    statistic = hac_t_stat(diff, lag)
    if math.isnan(statistic):
        return TestResult(math.nan, math.nan, n)
    p_value = float(2.0 * stats.t.sf(abs(statistic), df=n - 1))
    return TestResult(float(statistic), p_value, n)


class BlockBootstrap:
    """Moving-block bootstrap over ``n_dates`` consecutive dates.

    ``counts`` is a (resamples x n_dates) matrix: how often each date appears in
    each resample. Blocks start uniformly in [0, n_dates - block]; ceil(n /
    block) blocks are concatenated and cut to n_dates.
    """

    def __init__(self, n_dates: int, block: int, resamples: int, seed: int) -> None:
        self.n_dates = n_dates
        self.block = max(1, min(block, n_dates)) if n_dates else 1
        self.resamples = resamples
        rng = np.random.default_rng(seed)
        if n_dates == 0:
            self.counts = np.zeros((resamples, 0))
            return
        n_blocks = math.ceil(n_dates / self.block)
        starts = rng.integers(0, n_dates - self.block + 1, size=(resamples, n_blocks))
        index = (starts[:, :, None] + np.arange(self.block)[None, None, :]).reshape(
            resamples, -1
        )[:, :n_dates]
        counts = np.zeros((resamples, n_dates))
        rows = np.repeat(np.arange(resamples), n_dates)
        np.add.at(counts, (rows, index.ravel()), 1.0)
        self.counts = counts

    def sums(self, per_date: np.ndarray) -> np.ndarray:
        """Resampled sums of a per-date quantity."""
        return self.counts @ np.asarray(per_date, dtype="float64")

    def ratio(self, numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sums(numerator) / self.sums(denominator)

    def mean(self, per_date: np.ndarray) -> np.ndarray:
        """Resampled mean of a per-date series (each date weight 1)."""
        return self.ratio(per_date, np.ones(self.n_dates))


def percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval of bootstrap values (NaN resamples ignored)."""
    finite = np.asarray(values, dtype="float64")
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return math.nan, math.nan
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(finite, alpha)), float(np.quantile(finite, 1.0 - alpha))


def iid_bootstrap_mean_ci(
    values: np.ndarray, resamples: int, seed: int, level: float
) -> tuple[float, float]:
    """i.i.d. (block length 1) bootstrap CI of the mean, for comparison in tests and notes."""
    boot = BlockBootstrap(len(values), 1, resamples, seed)
    return percentile_ci(boot.mean(values), level)


def rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    from scipy.stats import rankdata

    return rankdata(values, method="average")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation; NaN if either side is constant or n < 2."""
    if len(a) < 2:
        return math.nan
    ra, rb = rank(a), rank(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def placebo_p_value(
    groups: list[tuple[np.ndarray, np.ndarray]], permutations: int, seed: int
) -> tuple[float, float, np.ndarray]:
    """Permutation test of the mean per-date Spearman IC.

    ``groups`` holds (prediction, realized) per date. Each permutation shuffles
    realized values across tickers within every date and recomputes the mean IC.
    Returns (observed mean IC, one-sided p-value P(placebo >= observed) with the
    +1 correction, placebo mean ICs).
    """
    rng = np.random.default_rng(seed)
    observed: list[float] = []
    totals = np.zeros(permutations)
    used = 0
    for prediction, realized in groups:
        value = spearman(prediction, realized)
        if math.isnan(value):
            continue
        observed.append(value)
        rp = rank(prediction)
        rp = (rp - rp.mean()) / np.sqrt(((rp - rp.mean()) ** 2).sum())
        rr = rank(realized)
        shuffled = rng.permuted(np.tile(rr, (permutations, 1)), axis=1)
        shuffled = shuffled - shuffled.mean(axis=1, keepdims=True)
        shuffled = shuffled / np.sqrt((shuffled**2).sum(axis=1, keepdims=True))
        totals += shuffled @ rp
        used += 1
    if not used:
        return math.nan, math.nan, np.zeros(0)
    placebo = totals / used
    mean_ic = float(np.mean(observed))
    p_value = float((1 + np.sum(placebo >= mean_ic - 1e-12)) / (permutations + 1))
    return mean_ic, p_value, placebo


__all__ = [
    "BlockBootstrap",
    "TestResult",
    "diebold_mariano",
    "hac_standard_error",
    "hac_t_stat",
    "iid_bootstrap_mean_ci",
    "iid_standard_error",
    "newey_west_variance",
    "percentile_ci",
    "placebo_p_value",
    "rank",
    "spearman",
]
