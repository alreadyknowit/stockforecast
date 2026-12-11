"""DuckDB persistence and coverage-ledger access."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import uuid
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

SCOPES = {"global", "sector", "ticker"}
# TRUNCATED: rows were stored but the provider capped the response, so the
# range is known to be incomplete. It is not refetched (the cap would repeat).
STATUSES = {"OK", "MISSING", "ERROR", "TRUNCATED"}
REASON_REQUIRED_STATUSES = {"MISSING", "ERROR", "TRUNCATED"}
OBSERVATION_COLUMNS = (
    "scope",
    "dataset",
    "key",
    "field",
    "event_time",
    "available_time",
    "value_num",
    "value_text",
    "source",
    "fetched_at",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    observation_id VARCHAR NOT NULL PRIMARY KEY,
    scope VARCHAR NOT NULL,
    dataset VARCHAR NOT NULL,
    key VARCHAR NOT NULL,
    field VARCHAR NOT NULL,
    event_time DATE NOT NULL,
    available_time TIMESTAMP NOT NULL,
    value_num DOUBLE,
    value_text VARCHAR,
    source VARCHAR NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    run_id VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS coverage (
    scope VARCHAR NOT NULL,
    dataset VARCHAR NOT NULL,
    key VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    range_start DATE NOT NULL,
    range_end DATE NOT NULL,
    status VARCHAR NOT NULL CHECK (status IN ('OK', 'MISSING', 'ERROR', 'TRUNCATED')),
    reason VARCHAR,
    row_count BIGINT NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    run_id VARCHAR NOT NULL,
    CHECK (range_start <= range_end)
);

CREATE TABLE IF NOT EXISTS fetch_runs (
    run_id VARCHAR PRIMARY KEY,
    command VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    note VARCHAR
);

CREATE TABLE IF NOT EXISTS feature_values (
    ticker VARCHAR NOT NULL,
    grid_date DATE NOT NULL,
    as_of TIMESTAMP NOT NULL,
    feature VARCHAR NOT NULL,
    module VARCHAR NOT NULL,
    value DOUBLE,
    status VARCHAR NOT NULL CHECK (status IN ('OK', 'MISSING')),
    reason VARCHAR,
    computed_at TIMESTAMP NOT NULL,
    run_id VARCHAR NOT NULL,
    config_hash VARCHAR,
    PRIMARY KEY (ticker, as_of, feature)
);

CREATE TABLE IF NOT EXISTS quarterly_flows (
    ticker VARCHAR NOT NULL,
    grid_date DATE NOT NULL,
    as_of TIMESTAMP NOT NULL,
    item VARCHAR NOT NULL,
    period_end DATE NOT NULL,
    value DOUBLE NOT NULL,
    available_time TIMESTAMP NOT NULL,
    accession VARCHAR,
    tag VARCHAR NOT NULL,
    duration VARCHAR NOT NULL,
    derived BOOLEAN NOT NULL,
    source_facts VARCHAR NOT NULL,
    run_id VARCHAR NOT NULL,
    PRIMARY KEY (ticker, as_of, item, period_end)
);

-- Derived, rebuildable walk-forward predictions of the module predictors and
-- baselines (train modules). ticker is NULL for date-level (regime) rows.
CREATE TABLE IF NOT EXISTS module_predictions (
    ticker VARCHAR,
    grid_date DATE NOT NULL,
    as_of TIMESTAMP NOT NULL,
    module VARCHAR NOT NULL,
    target_name VARCHAR NOT NULL,
    prediction DOUBLE,
    trained_at_grid_date DATE,
    train_label_until TIMESTAMP,
    n_train_rows BIGINT NOT NULL,
    n_train_dates BIGINT NOT NULL,
    features_used VARCHAR,
    features_excluded VARCHAR,
    status VARCHAR NOT NULL CHECK (status IN ('OK', 'SKIPPED')),
    reason VARCHAR,
    dataset_build_id VARCHAR NOT NULL
);

-- Derived, rebuildable combination weights (train combine): one row per fit
-- date, part (excess / spy) and module. Weights >= 0, sum per fit <= 1;
-- w_zero = 1 - sum is the weight of the zero ("no change") forecast.
CREATE TABLE IF NOT EXISTS combine_weights (
    fit_grid_date DATE NOT NULL,
    part VARCHAR NOT NULL,
    module VARCHAR NOT NULL,
    weight DOUBLE NOT NULL CHECK (weight >= 0),
    prior_weight DOUBLE NOT NULL,
    coverage DOUBLE,
    eligible BOOLEAN NOT NULL,
    w_zero DOUBLE NOT NULL CHECK (w_zero >= 0),
    n_rows BIGINT NOT NULL,
    n_dates BIGINT NOT NULL,
    train_label_until TIMESTAMP,
    status VARCHAR NOT NULL CHECK (status IN ('OK', 'PRIOR')),
    reason VARCHAR,
    dataset_build_id VARCHAR NOT NULL
);

-- Derived, rebuildable combined forecasts (train combine), one row per
-- (ticker, grid_date). Hats are NULL on SKIPPED rows.
CREATE TABLE IF NOT EXISTS combined_predictions (
    ticker VARCHAR NOT NULL,
    grid_date DATE NOT NULL,
    as_of TIMESTAMP NOT NULL,
    y_excess_hat DOUBLE,
    y_spy_hat DOUBLE,
    y_total_hat DOUBLE,
    price_hat DOUBLE,
    base_close DOUBLE,
    contrib_price DOUBLE,
    contrib_fundamental DOUBLE,
    contrib_valuation DOUBLE,
    contrib_events DOUBLE,
    contrib_news DOUBLE,
    contrib_baseline_ticker_mean DOUBLE,
    contrib_regime DOUBLE,
    contrib_baseline_market_mean DOUBLE,
    excess_weight_coverage DOUBLE,
    spy_weight_coverage DOUBLE,
    weight_coverage DOUBLE,
    integrity_score DOUBLE,
    weights_fit_grid_date DATE,
    status VARCHAR NOT NULL CHECK (status IN ('OK', 'PRIOR', 'SKIPPED')),
    reason VARCHAR,
    dataset_build_id VARCHAR NOT NULL
);

-- Append-only log of `predict` forecasts. Derived from saved models, but never
-- rebuilt, purged or deleted by any command: it is the record live scoring reads.
-- One row per (model_id, ticker, as_of); a repeated predict adds nothing.
CREATE TABLE IF NOT EXISTS prediction_log (
    prediction_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    model_id VARCHAR NOT NULL,
    ticker VARCHAR NOT NULL,
    as_of TIMESTAMP NOT NULL,
    base_day DATE,
    base_close DOUBLE,
    target_week_start DATE NOT NULL,
    target_week_end DATE NOT NULL,
    y_total_hat DOUBLE,
    price_hat DOUBLE,
    price_lower_50 DOUBLE,
    price_upper_50 DOUBLE,
    price_lower_80 DOUBLE,
    price_upper_80 DOUBLE,
    price_lower_90 DOUBLE,
    price_upper_90 DOUBLE,
    weight_coverage DOUBLE,
    integrity_score DOUBLE,
    outside_universe BOOLEAN NOT NULL,
    UNIQUE (model_id, ticker, as_of)
);

-- Derived, rebuildable FinBERT headline scores. Holds no time used for
-- visibility: features join it to the news_company observation and filter on
-- that observation's available_time. scored_at is audit information only.
CREATE TABLE IF NOT EXISTS news_sentiment (
    ticker VARCHAR NOT NULL,
    news_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    model_revision VARCHAR NOT NULL,
    p_positive DOUBLE NOT NULL,
    p_negative DOUBLE NOT NULL,
    p_neutral DOUBLE NOT NULL,
    label VARCHAR NOT NULL,
    scored_at TIMESTAMP NOT NULL,
    PRIMARY KEY (ticker, news_id, model_revision)
);
"""

NEWS_SENTIMENT_COLUMNS = (
    "ticker",
    "news_id",
    "model_id",
    "model_revision",
    "p_positive",
    "p_negative",
    "p_neutral",
    "label",
    "scored_at",
)


def _is_null(value: Any) -> bool:
    """Return whether a scalar value is null, including pandas null scalars."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    result = pd.isna(value)
    try:
        return bool(result)
    except (TypeError, ValueError):
        return False


def _as_date(value: Any, label: str) -> date:
    if _is_null(value):
        raise ValueError(f"{label} must not be null")
    try:
        return pd.Timestamp(value).date()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a valid date") from error


def _as_utc_naive(value: Any, label: str) -> datetime:
    if _is_null(value):
        raise ValueError(f"{label} must not be null")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a valid timestamp") from error
    if timestamp is pd.NaT:
        raise ValueError(f"{label} must not be null")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.to_pydatetime()


def _merge_ranges(ranges: Iterable[tuple[date, date]]) -> list[tuple[date, date]]:
    """Merge overlapping or adjacent inclusive date ranges."""
    ordered = sorted(ranges)
    if not ordered:
        return []
    merged: list[tuple[date, date]] = []
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end + timedelta(days=1):
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


class Store:
    """A single-file DuckDB store with an append-only observation history."""

    def __init__(self, data_dir: Path | str, read_only: bool = False):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "store.duckdb"
        if read_only and not self.db_path.is_file():
            raise FileNotFoundError(f"Store does not exist: {self.db_path}")
        if not read_only:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        self._connection = duckdb.connect(str(self.db_path), read_only=read_only)
        self.key_conflicts: dict[str, list[dict[str, Any]]] = {}
        if not read_only:
            self.initialize()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise RuntimeError("Store is closed")
        return self._connection

    def initialize(self) -> None:
        """Create all tables and constraints, safely on repeated calls."""
        self.connection.execute(_SCHEMA)
        columns = {
            row[1]
            for row in self.connection.execute("PRAGMA table_info('observations')").fetchall()
        }
        if "observation_id" not in columns:
            self._migrate_observations()
        self._migrate_coverage_statuses()
        # Incremental feature builds compare each row's configs/features.yaml hash.
        # Rows written before this column existed keep NULL (unknown config).
        self.connection.execute(
            "ALTER TABLE feature_values ADD COLUMN IF NOT EXISTS config_hash VARCHAR"
        )
        self.connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS observations_natural_key "
            "ON observations (scope, dataset, key, field, event_time, available_time)"
        )

    def _migrate_observations(self) -> None:
        """Move legacy rows to a content key that can preserve unit variants."""
        self.connection.execute(
            """
            CREATE TABLE observations_new (
                observation_id VARCHAR NOT NULL PRIMARY KEY,
                scope VARCHAR NOT NULL,
                dataset VARCHAR NOT NULL,
                key VARCHAR NOT NULL,
                field VARCHAR NOT NULL,
                event_time DATE NOT NULL,
                available_time TIMESTAMP NOT NULL,
                value_num DOUBLE,
                value_text VARCHAR,
                source VARCHAR NOT NULL,
                fetched_at TIMESTAMP NOT NULL,
                run_id VARCHAR NOT NULL
            )
            """
        )
        rows = self.connection.execute(
            """
            SELECT scope, dataset, key, field, event_time, available_time, value_num,
                   value_text, source, fetched_at, run_id
            FROM observations
            """
        ).fetchall()
        migrated = [(self._observation_id(row[:9]), *row) for row in rows]
        if migrated:
            self.connection.executemany(
                "INSERT INTO observations_new VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                migrated,
            )
        self.connection.execute("DROP TABLE observations")
        self.connection.execute("ALTER TABLE observations_new RENAME TO observations")

    def _migrate_coverage_statuses(self) -> None:
        """Widen an older coverage CHECK constraint to allow TRUNCATED.

        DuckDB cannot alter a CHECK constraint, so the ledger table is rebuilt
        with every row copied unchanged. Observations are not touched.
        """
        sql = self.connection.execute(
            "SELECT sql FROM duckdb_tables() WHERE table_name = 'coverage'"
        ).fetchone()
        if sql is None or "TRUNCATED" in str(sql[0]):
            return
        create = _SCHEMA.split("CREATE TABLE IF NOT EXISTS coverage", 1)[1].split(";", 1)[0]
        self.connection.execute("BEGIN TRANSACTION")
        try:
            self.connection.execute("CREATE TABLE coverage_new" + create)
            self.connection.execute(
                """
                INSERT INTO coverage_new
                SELECT scope, dataset, key, source, range_start, range_end, status, reason,
                       row_count, fetched_at, run_id
                FROM coverage
                """
            )
            self.connection.execute("DROP TABLE coverage")
            self.connection.execute("ALTER TABLE coverage_new RENAME TO coverage")
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    @staticmethod
    def _observation_id(identity: tuple[Any, ...]) -> str:
        """Build a stable identity from a fact and its stored metadata."""
        normalized = [
            value.isoformat() if isinstance(value, (date, datetime)) else value
            for value in identity
        ]
        encoded = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def begin_run(self, command: str) -> str:
        """Record a new fetch or storage command and return its run identifier."""
        if not command.strip():
            raise ValueError("command must not be empty")
        run_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.connection.execute(
            "INSERT INTO fetch_runs (run_id, command, started_at) VALUES (?, ?, ?)",
            [run_id, command, started_at],
        )
        return run_id

    def end_run(self, run_id: str, note: str | None = None) -> None:
        """Mark a recorded run as finished."""
        exists = self.connection.execute(
            "SELECT 1 FROM fetch_runs WHERE run_id = ?", [run_id]
        ).fetchone()
        if exists is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        conflicts = self.key_conflicts.get(run_id, [])
        if conflicts:
            conflict_path = self._write_conflicts(run_id, conflicts)
            warning = (
                f"WARNING: {len(conflicts)} rows skipped because the key exists "
                "with a different value "
                f"(see {conflict_path})"
            )
            print(warning)
            note = f"{note + '; ' if note else ''}key_conflicts={len(conflicts)}; {warning}"
        else:
            note = f"{note + '; ' if note else ''}key_conflicts=0"
        self.connection.execute(
            "UPDATE fetch_runs SET finished_at = ?, note = ? WHERE run_id = ?",
            [finished_at, note, run_id],
        )

    def _write_conflicts(self, run_id: str, rows: list[dict[str, Any]]) -> Path:
        path = self.data_dir / "logs" / f"key_conflicts_{run_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def write_observations(self, df: pd.DataFrame, run_id: str) -> dict[str, int]:
        """Validate and append observations, skipping existing primary keys."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        missing_columns = [column for column in OBSERVATION_COLUMNS if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing observation columns: {', '.join(missing_columns)}")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must not be empty")

        prepared: list[tuple[Any, ...]] = []
        selected = df.loc[:, list(OBSERVATION_COLUMNS)]
        for row_number, row in enumerate(selected.itertuples(index=False, name=None), 1):
            (
                scope,
                dataset,
                key,
                field,
                event_time,
                available_time,
                value_num,
                value_text,
                source,
                fetched_at,
            ) = row
            prefix = f"row {row_number}: "

            if scope not in SCOPES:
                raise ValueError(
                    f"{prefix}unknown scope {scope!r}; expected global, sector, or ticker"
                )
            for label, value in (("dataset", dataset), ("key", key), ("field", field)):
                if _is_null(value) or not str(value).strip():
                    raise ValueError(f"{prefix}{label} must not be empty or null")
            if _is_null(source) or not str(source).strip():
                raise ValueError(f"{prefix}source must not be empty or null")
            value_num_is_null = _is_null(value_num)
            if value_num_is_null:
                try:
                    null_numeric_value = float(value_num)
                except (TypeError, ValueError, OverflowError):
                    null_numeric_value = None
                if null_numeric_value is not None and not math.isfinite(null_numeric_value):
                    raise ValueError(
                        f"{prefix}value_num must be finite; NaN and infinity are not allowed"
                    )
            if value_num_is_null and _is_null(value_text):
                raise ValueError(f"{prefix}value_num and value_text cannot both be null")

            normalized_value_num: float | None = None
            if not value_num_is_null:
                try:
                    normalized_value_num = float(value_num)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"{prefix}value_num must be a finite number") from error
                if not math.isfinite(normalized_value_num):
                    raise ValueError(
                        f"{prefix}value_num must be finite; NaN and infinity are not allowed"
                    )

            normalized_event_time = _as_date(event_time, f"{prefix}event_time")
            normalized_available_time = _as_utc_naive(available_time, f"{prefix}available_time")
            normalized_fetched_at = _as_utc_naive(fetched_at, f"{prefix}fetched_at")

            values = (
                str(scope),
                str(dataset),
                str(key),
                str(field),
                normalized_event_time,
                normalized_available_time,
                normalized_value_num,
                None if _is_null(value_text) else str(value_text),
                str(source),
                normalized_fetched_at,
                run_id,
            )
            prepared.append((self._observation_id(values[:6]), *values))

        if not prepared:
            return {"inserted": 0, "skipped": 0}

        conflicts: list[dict[str, Any]] = []
        for prepared_row in prepared:
            observation_id, *values = prepared_row
            existing = self.connection.execute(
                """SELECT value_num, value_text FROM observations
                   WHERE scope = ? AND dataset = ? AND key = ? AND field = ?
                     AND event_time = ? AND available_time = ?""",
                values[:6],
            ).fetchone()
            if existing is not None and (existing[0] != values[6] or existing[1] != values[7]):
                conflicts.append(dict(zip(("observation_id", *OBSERVATION_COLUMNS), prepared_row)))
        if conflicts:
            self.key_conflicts.setdefault(run_id, []).extend(conflicts)
        before_count = self.connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        self.connection.executemany(
            """
            INSERT INTO observations (
                observation_id, scope, dataset, key, field, event_time, available_time,
                value_num, value_text, source, fetched_at, run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            prepared,
        )
        after_count = self.connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        inserted = after_count - before_count
        return {
            "inserted": inserted,
            "skipped": len(prepared) - inserted,
            "conflicts": len(conflicts),
        }

    def purge_observations(
        self,
        dataset: str,
        scope: str | None = None,
        key: str | None = None,
        also_coverage: bool = False,
    ) -> dict[str, int]:
        filters = ["dataset = ?"]
        params: list[Any] = [dataset]
        if scope:
            filters.append("scope = ?")
            params.append(scope)
        if key:
            filters.append("key = ?")
            params.append(key)
        where = " AND ".join(filters)
        obs = int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM observations WHERE {where}", params
            ).fetchone()[0]
        )
        self.connection.execute(f"DELETE FROM observations WHERE {where}", params)
        cov = 0
        if also_coverage:
            cov = int(
                self.connection.execute(
                    f"SELECT COUNT(*) FROM coverage WHERE {where}", params
                ).fetchone()[0]
            )
            self.connection.execute(f"DELETE FROM coverage WHERE {where}", params)
        return {"observations": obs, "coverage": cov}

    def record_coverage(
        self,
        scope: str,
        dataset: str,
        key: str,
        source: str,
        range_start: date,
        range_end: date,
        status: str,
        reason: str | None,
        row_count: int,
        run_id: str,
    ) -> None:
        """Append one inclusive coverage-ledger entry."""
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; expected global, sector, or ticker")
        for label, value in (("dataset", dataset), ("key", key), ("source", source)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must not be empty")
        normalized_status = status.upper() if isinstance(status, str) else ""
        if normalized_status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(sorted(STATUSES))}")
        if normalized_status in REASON_REQUIRED_STATUSES and (
            not isinstance(reason, str) or not reason.strip()
        ):
            raise ValueError(f"reason is required when status is {normalized_status}")
        start = _as_date(range_start, "range_start")
        end = _as_date(range_end, "range_end")
        if start > end:
            raise ValueError("range_start must be on or before range_end")
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise ValueError("row_count must be a non-negative integer")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must not be empty")

        fetched_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.connection.execute(
            """
            INSERT INTO coverage (
                scope, dataset, key, source, range_start, range_end,
                status, reason, row_count, fetched_at, run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                scope,
                dataset,
                key,
                source,
                start,
                end,
                normalized_status,
                reason,
                row_count,
                fetched_at,
                run_id,
            ],
        )

    def purge_coverage(
        self,
        dataset: str,
        *,
        status: str | None = None,
        reason_prefix: str | None = None,
    ) -> int:
        """Delete matching coverage-ledger rows without touching observations."""
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError("dataset must not be empty")
        filters = ["dataset = ?"]
        parameters: list[Any] = [dataset.strip()]
        if status is not None:
            normalized_status = status.upper() if isinstance(status, str) else ""
            if normalized_status not in STATUSES:
                raise ValueError(f"status must be one of {', '.join(sorted(STATUSES))}")
            filters.append("status = ?")
            parameters.append(normalized_status)
        if reason_prefix is not None:
            if not isinstance(reason_prefix, str) or not reason_prefix:
                raise ValueError("reason_prefix must not be empty")
            filters.append("reason IS NOT NULL AND substr(reason, 1, ?) = ?")
            parameters.extend((len(reason_prefix), reason_prefix))

        where_clause = " AND ".join(filters)
        count = int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM coverage WHERE {where_clause}", parameters
            ).fetchone()[0]
        )
        if count:
            self.connection.execute(f"DELETE FROM coverage WHERE {where_clause}", parameters)
        return count

    def missing_ranges(
        self,
        scope: str,
        dataset: str,
        key: str,
        wanted_start: date,
        wanted_end: date,
        retry_missing: bool = False,
    ) -> list[tuple[date, date]]:
        """Return inclusive ranges that have not been satisfied by coverage."""
        wanted_start = _as_date(wanted_start, "wanted_start")
        wanted_end = _as_date(wanted_end, "wanted_end")
        if wanted_start > wanted_end:
            raise ValueError("wanted_start must be on or before wanted_end")
        rows = self.connection.execute(
            """
            SELECT range_start, range_end, status
            FROM coverage
            WHERE scope = ? AND dataset = ? AND key = ?
              AND range_start <= ? AND range_end >= ?
            """,
            [scope, dataset, key, wanted_end, wanted_start],
        ).fetchall()

        boundaries = {wanted_start, wanted_end + timedelta(days=1)}
        clipped: list[tuple[date, date, str]] = []
        for start, end, status in rows:
            clipped_start = max(start, wanted_start)
            clipped_end = min(end, wanted_end)
            clipped.append((clipped_start, clipped_end, status))
            boundaries.add(clipped_start)
            boundaries.add(clipped_end + timedelta(days=1))

        ordered_boundaries = sorted(boundaries)
        missing: list[tuple[date, date]] = []
        for start, next_start in zip(ordered_boundaries, ordered_boundaries[1:]):
            end = next_start - timedelta(days=1)
            active_statuses = {
                status
                for covered_start, covered_end, status in clipped
                if covered_start <= start and covered_end >= end
            }
            has_ok = "OK" in active_statuses
            needs_fetch = not has_ok and (
                not active_statuses
                or "ERROR" in active_statuses
                or (retry_missing and "MISSING" in active_statuses)
            )
            if needs_fetch:
                missing.append((start, end))
        return _merge_ranges(missing)

    def coverage_segments(
        self,
        scope: str,
        dataset: str,
        key: str,
        wanted_start: date,
        wanted_end: date,
    ) -> list[tuple[date, date, str, str | None]]:
        """Return coverage status segments over an inclusive date range."""
        wanted_start = _as_date(wanted_start, "wanted_start")
        wanted_end = _as_date(wanted_end, "wanted_end")
        if wanted_start > wanted_end:
            raise ValueError("wanted_start must be on or before wanted_end")
        rows = self.connection.execute(
            """
            SELECT range_start, range_end, status, reason
            FROM coverage
            WHERE scope = ? AND dataset = ? AND key = ?
              AND range_start <= ? AND range_end >= ?
            """,
            [scope, dataset, key, wanted_end, wanted_start],
        ).fetchall()

        boundaries = {wanted_start, wanted_end + timedelta(days=1)}
        clipped: list[tuple[date, date, str, str | None]] = []
        for start, end, status, reason in rows:
            clipped_start = max(start, wanted_start)
            clipped_end = min(end, wanted_end)
            clipped.append((clipped_start, clipped_end, status, reason))
            boundaries.add(clipped_start)
            boundaries.add(clipped_end + timedelta(days=1))

        segments: list[tuple[date, date, str, str | None]] = []
        ordered_boundaries = sorted(boundaries)
        for start, next_start in zip(ordered_boundaries, ordered_boundaries[1:]):
            end = next_start - timedelta(days=1)
            active = [row for row in clipped if row[0] <= start and row[1] >= end]
            statuses = {row[2] for row in active}
            if "TRUNCATED" in statuses:
                # Rows exist but the provider capped the response: known incomplete.
                status = "TRUNCATED"
                reasons = sorted({row[3] for row in active if row[2] == status and row[3]})
                reason = "; ".join(reasons) or None
            elif "OK" in statuses:
                status = "OK"
                reason = None
            elif "ERROR" in statuses:
                status = "ERROR"
                reasons = sorted({row[3] for row in active if row[2] == status and row[3]})
                reason = "; ".join(reasons) or None
            elif "MISSING" in statuses:
                status = "MISSING"
                reasons = sorted({row[3] for row in active if row[2] == status and row[3]})
                reason = "; ".join(reasons) or None
            else:
                status = "NEVER_ATTEMPTED"
                reason = None
            if segments and segments[-1][2:] == (status, reason):
                previous = segments[-1]
                segments[-1] = (previous[0], end, status, reason)
            else:
                segments.append((start, end, status, reason))
        return segments

    def query_observations(
        self,
        scope: str | None = None,
        dataset: str | None = None,
        key: str | None = None,
        field: str | None = None,
        event_from: date | None = None,
        event_to: date | None = None,
    ) -> pd.DataFrame:
        """Read raw written observations without point-in-time filtering or filling."""
        filters: list[str] = []
        parameters: list[Any] = []
        optional_filters = (
            ("scope", scope),
            ("dataset", dataset),
            ("key", key),
            ("field", field),
        )
        for column, value in optional_filters:
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(value)
        if event_from is not None:
            filters.append("event_time >= ?")
            parameters.append(_as_date(event_from, "event_from"))
        if event_to is not None:
            filters.append("event_time <= ?")
            parameters.append(_as_date(event_to, "event_to"))
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        return self.connection.execute(
            "SELECT * FROM observations" + where + " ORDER BY event_time, available_time",
            parameters,
        ).fetchdf()

    def coverage_report(
        self,
        scope: str | None = None,
        dataset: str | None = None,
        key: str | None = None,
        status: str | None = None,
    ) -> pd.DataFrame:
        """Return coverage intervals merged by identity and status."""
        filters: list[str] = []
        parameters: list[Any] = []
        for column, value in (("scope", scope), ("dataset", dataset), ("key", key)):
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(value)
        if status is not None:
            normalized_status = status.upper()
            if normalized_status not in STATUSES:
                raise ValueError(f"status must be one of {', '.join(sorted(STATUSES))}")
            filters.append("status = ?")
            parameters.append(normalized_status)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        raw = self.connection.execute(
            """
            SELECT scope, dataset, key, status, range_start, range_end, source,
                   reason, row_count
            FROM coverage
            """
            + where
            + " ORDER BY scope, dataset, key, status, range_start, range_end",
            parameters,
        ).fetchall()
        grouped: dict[tuple[str, str, str, str], list[tuple[Any, ...]]] = {}
        for row in raw:
            grouped.setdefault((row[0], row[1], row[2], row[3]), []).append(row)

        report_rows: list[dict[str, Any]] = []
        for identity, group_rows in grouped.items():
            ordered_rows = sorted(group_rows, key=lambda row: (row[4], row[5]))
            clusters: list[list[tuple[Any, ...]]] = []
            for row in ordered_rows:
                latest_cluster_end = max(item[5] for item in clusters[-1]) if clusters else None
                if latest_cluster_end is None or row[4] > latest_cluster_end + timedelta(days=1):
                    clusters.append([row])
                else:
                    clusters[-1].append(row)
            for cluster in clusters:
                start = min(row[4] for row in cluster)
                end = max(row[5] for row in cluster)
                sources = "; ".join(sorted({row[6] for row in cluster}))
                reasons = "; ".join(sorted({row[7] for row in cluster if row[7]})) or None
                row_count = sum(row[8] for row in cluster)
                report_rows.append(
                    {
                        "scope": identity[0],
                        "dataset": identity[1],
                        "key": identity[2],
                        "status": identity[3],
                        "range_start": start,
                        "range_end": end,
                        "source": sources,
                        "reasons": reasons,
                        "row_count": row_count,
                    }
                )
        columns = [
            "scope",
            "dataset",
            "key",
            "status",
            "range_start",
            "range_end",
            "source",
            "reasons",
            "row_count",
        ]
        return pd.DataFrame(report_rows, columns=columns)

    def table_counts(self) -> dict[str, int]:
        """Return row counts for the original observation, ledger, and run tables."""
        return {
            table: self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("observations", "coverage", "fetch_runs")
        }

    def replace_feature_values(
        self,
        ticker: str,
        as_of: datetime,
        rows: list[dict[str, Any]],
        config_hash: str | None = None,
    ) -> int:
        """Replace derived values for the selected ticker and cutoff.

        ``config_hash`` (configs/features.yaml hash) is stored with every row unless a
        row carries its own ``config_hash``.
        """
        if not rows:
            return 0
        cutoff = _as_utc_naive(as_of, "as_of")
        feature_names = sorted({str(row["feature"]) for row in rows})
        placeholders = ", ".join("?" for _ in feature_names)
        self.connection.execute(
            f"DELETE FROM feature_values WHERE ticker = ? AND as_of = ? "
            f"AND feature IN ({placeholders})",
            [ticker.upper(), cutoff, *feature_names],
        )
        prepared = []
        for row in rows:
            status = str(row["status"])
            if status not in {"OK", "MISSING"}:
                raise ValueError("feature status must be OK or MISSING")
            value = row.get("value")
            if status == "OK" and value is None:
                raise ValueError("an OK feature must have a value")
            if status == "MISSING" and not row.get("reason"):
                raise ValueError("a MISSING feature must have a reason")
            prepared.append(
                (
                    ticker.upper(),
                    _as_date(row["grid_date"], "grid_date"),
                    cutoff,
                    str(row["feature"]),
                    str(row["module"]),
                    None if value is None else float(value),
                    status,
                    row.get("reason"),
                    _as_utc_naive(row["computed_at"], "computed_at"),
                    str(row["run_id"]),
                    row.get("config_hash", config_hash),
                )
            )
        self._insert_frame("feature_values", prepared)
        return len(prepared)

    def _feature_hash_column(self) -> bool:
        return any(
            row[1] == "config_hash"
            for row in self.connection.execute("PRAGMA table_info('feature_values')").fetchall()
        )

    def feature_row_summary(self, modules: Iterable[str]) -> pd.DataFrame:
        """One row per stored (ticker, as_of) of the given modules: earliest and latest
        computed_at, the modules present, the distinct non-NULL config hashes, and the
        number of rows without a hash (written before hashes were stored)."""
        names = sorted(set(modules))
        if not names:
            return pd.DataFrame(
                columns=["ticker", "as_of", "computed_at", "computed_max", "modules", "hashes",
                         "legacy_rows"]
            )
        placeholders = ", ".join("?" for _ in names)
        hash_parts = (
            "list(DISTINCT config_hash) FILTER (WHERE config_hash IS NOT NULL) AS hashes, "
            "COUNT(*) - COUNT(config_hash) AS legacy_rows"
            if self._feature_hash_column()
            else "[]::VARCHAR[] AS hashes, COUNT(*) AS legacy_rows"
        )
        return self.connection.execute(
            "SELECT ticker, as_of, MIN(computed_at) AS computed_at, "
            "MAX(computed_at) AS computed_max, list(DISTINCT module) AS modules, "
            f"{hash_parts} FROM feature_values WHERE module IN ({placeholders}) "
            "GROUP BY ticker, as_of",
            names,
        ).fetchdf()

    def stamp_feature_config_hash(
        self, pairs: list[tuple[str, datetime]], modules: Iterable[str], config_hash: str
    ) -> int:
        """Set ``config_hash`` on hash-less rows of (ticker, as_of) pairs and modules."""
        names = sorted(set(modules))
        if not pairs or not names:
            return 0
        frame = pd.DataFrame(
            {
                "ticker": [ticker.upper() for ticker, _ in pairs],
                "as_of": [_as_utc_naive(as_of, "as_of") for _, as_of in pairs],
            }
        )
        placeholders = ", ".join("?" for _ in names)
        self.connection.register("_stamp_pairs", frame)
        try:
            updated = self.connection.execute(
                "UPDATE feature_values SET config_hash = ? FROM _stamp_pairs p "
                "WHERE feature_values.config_hash IS NULL AND feature_values.ticker = p.ticker "
                f"AND feature_values.as_of = p.as_of AND feature_values.module IN ({placeholders})",
                [config_hash, *names],
            ).fetchone()
        finally:
            self.connection.unregister("_stamp_pairs")
        return int(updated[0]) if updated else 0

    def delete_xs_rows_outside(self, as_of: datetime, tickers: list[str]) -> int:
        """Remove derived xs rows at ``as_of`` of tickers not in ``tickers`` (left the universe)."""
        cutoff = _as_utc_naive(as_of, "as_of")
        names = sorted({ticker.upper() for ticker in tickers})
        if not names:
            return 0
        placeholders = ", ".join("?" for _ in names)
        condition = (
            f"module = 'xs' AND as_of = ? AND ticker NOT IN ({placeholders})"
        )
        count = self.connection.execute(
            f"SELECT COUNT(*) FROM feature_values WHERE {condition}", [cutoff, *names]
        ).fetchone()[0]
        if count:
            self.connection.execute(
                f"DELETE FROM feature_values WHERE {condition}", [cutoff, *names]
            )
        return int(count)

    def read_feature_values(
        self,
        *,
        ticker: str | None = None,
        as_of: datetime | None = None,
        module: str | None = None,
    ) -> pd.DataFrame:
        """Read derived feature values without accessing raw observations."""
        filters: list[str] = []
        parameters: list[Any] = []
        if ticker is not None:
            filters.append("ticker = ?")
            parameters.append(ticker.upper())
        if as_of is not None:
            filters.append("as_of = ?")
            parameters.append(_as_utc_naive(as_of, "as_of"))
        if module is not None:
            filters.append("module = ?")
            parameters.append(module)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        return self.connection.execute(
            "SELECT * FROM feature_values" + where + " ORDER BY ticker, as_of, feature",
            parameters,
        ).fetchdf()

    def replace_quarterly_flows(
        self,
        ticker: str,
        grid_date: date,
        as_of: datetime,
        rows: list[dict[str, Any]],
        run_id: str,
    ) -> int:
        """Replace a ticker's derived quarterly flow rows for one as-of cutoff."""
        cutoff = _as_utc_naive(as_of, "as_of")
        normalized_ticker = ticker.upper()
        self.connection.execute(
            "DELETE FROM quarterly_flows WHERE ticker = ? AND as_of = ?",
            [normalized_ticker, cutoff],
        )
        prepared = [
            (
                normalized_ticker,
                _as_date(grid_date, "grid_date"),
                cutoff,
                str(row["item"]),
                _as_date(row["end"], "period_end"),
                float(row["value"]),
                _as_utc_naive(row["available_time"], "available_time"),
                row.get("accession"),
                str(row["tag"]),
                str(row["duration"]),
                bool(row["derived"]),
                json.dumps(row.get("source_facts", []), default=str, sort_keys=True),
                run_id,
            )
            for row in rows
        ]
        if prepared:
            self._insert_frame("quarterly_flows", prepared)
        return len(prepared)

    def replace_module_predictions(self, modules: list[str], rows: pd.DataFrame) -> int:
        """Replace every derived prediction row of the given modules with ``rows``."""
        if modules:
            placeholders = ", ".join("?" for _ in modules)
            self.connection.execute(
                f"DELETE FROM module_predictions WHERE module IN ({placeholders})", list(modules)
            )
        if rows.empty:
            return 0
        unknown = set(rows["module"]) - set(modules)
        if unknown:
            raise ValueError(f"rows for modules not being replaced: {sorted(unknown)}")
        bad = rows.loc[~rows["status"].isin(["OK", "SKIPPED"])]
        if not bad.empty:
            raise ValueError("module prediction status must be OK or SKIPPED")
        if (rows["status"].eq("OK") & rows["prediction"].isna()).any():
            raise ValueError("an OK module prediction must have a value")
        if (rows["status"].eq("SKIPPED") & rows["reason"].isna()).any():
            raise ValueError("a SKIPPED module prediction must have a reason")
        frame = rows.copy()
        for column in ("as_of", "train_label_until"):
            values = pd.to_datetime(frame[column], utc=True)
            frame[column] = values.dt.tz_localize(None)
        frame["prediction"] = frame["prediction"].astype("float64")
        columns = [
            row[0]
            for row in self.connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'module_predictions' ORDER BY ordinal_position"
            ).fetchall()
        ]
        self.connection.register("_module_rows", frame[columns])
        try:
            self.connection.execute("INSERT INTO module_predictions SELECT * FROM _module_rows")
        finally:
            self.connection.unregister("_module_rows")
        return int(len(frame))

    def read_module_predictions(self, module: str | None = None) -> pd.DataFrame:
        """Read derived module predictions (empty frame if the table does not exist)."""
        if not self._has_table("module_predictions"):
            return pd.DataFrame()
        where, parameters = ("", []) if module is None else (" WHERE module = ?", [module])
        return self.connection.execute(
            "SELECT * FROM module_predictions" + where
            + " ORDER BY module, target_name, grid_date, ticker",
            parameters,
        ).fetchdf()

    def replace_combined(self, weights: pd.DataFrame, predictions: pd.DataFrame) -> tuple[int, int]:
        """Replace every derived combine_weights and combined_predictions row (one transaction)."""
        if (weights["weight"] < 0).any() or (weights["w_zero"] < 0).any():
            raise ValueError("combine weights must be >= 0")
        sums = weights.groupby(["fit_grid_date", "part"])["weight"].sum()
        if (sums > 1.0 + 1e-9).any():
            raise ValueError("combine weights of a fit must sum to <= 1")
        if (predictions["status"].ne("SKIPPED") & predictions["y_total_hat"].isna()).any():
            raise ValueError("a non-SKIPPED combined prediction must have y_total_hat")
        if (predictions["status"].eq("SKIPPED") & predictions["reason"].isna()).any():
            raise ValueError("a SKIPPED combined prediction must have a reason")
        self.connection.execute("BEGIN TRANSACTION")
        try:
            self.connection.execute("DELETE FROM combine_weights")
            self.connection.execute("DELETE FROM combined_predictions")
            self._insert_derived("combine_weights", weights, ("train_label_until",))
            self._insert_derived("combined_predictions", predictions, ("as_of",))
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise
        return int(len(weights)), int(len(predictions))

    def _insert_derived(self, table: str, rows: pd.DataFrame, timestamps: tuple[str, ...]) -> None:
        if rows.empty:
            return
        frame = rows.copy()
        for column in timestamps:
            values = pd.to_datetime(frame[column], utc=True)
            frame[column] = values.dt.tz_localize(None)
        columns = [
            row[0]
            for row in self.connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
        ]
        name = f"_{table}_rows"
        self.connection.register(name, frame[columns])
        try:
            self.connection.execute(f"INSERT INTO {table} SELECT * FROM {name}")
        finally:
            self.connection.unregister(name)

    def read_combine_weights(self) -> pd.DataFrame:
        """Read derived combine weights (empty frame if the table does not exist)."""
        if not self._has_table("combine_weights"):
            return pd.DataFrame()
        return self.connection.execute(
            "SELECT * FROM combine_weights ORDER BY fit_grid_date, part, module"
        ).fetchdf()

    def read_combined_predictions(self) -> pd.DataFrame:
        """Read derived combined predictions (empty frame if the table does not exist)."""
        if not self._has_table("combined_predictions"):
            return pd.DataFrame()
        return self.connection.execute(
            "SELECT * FROM combined_predictions ORDER BY grid_date, ticker"
        ).fetchdf()

    def log_prediction(self, row: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Append one prediction_log row unless (model_id, ticker, as_of) is already logged.

        Returns (inserted, the stored row). Existing rows are never changed.
        """
        as_of = _as_utc_naive(row["as_of"], "as_of")
        existing = self.connection.execute(
            "SELECT * FROM prediction_log WHERE model_id = ? AND ticker = ? AND as_of = ?",
            [row["model_id"], row["ticker"], as_of],
        ).fetchdf()
        if not existing.empty:
            return False, existing.iloc[0].to_dict()
        prepared = {
            **row,
            "as_of": as_of,
            "created_at": _as_utc_naive(row["created_at"], "created_at"),
        }
        columns = [
            item[0]
            for item in self.connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'prediction_log' ORDER BY ordinal_position"
            ).fetchall()
        ]
        missing = sorted(set(columns) - set(prepared))
        if missing:
            raise ValueError(f"prediction_log row lacks column(s) {missing}")
        self.connection.execute(
            f"INSERT INTO prediction_log ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [None if _is_null(prepared[name]) else prepared[name] for name in columns],
        )
        stored = self.connection.execute(
            "SELECT * FROM prediction_log WHERE prediction_id = ?", [row["prediction_id"]]
        ).fetchdf()
        return True, stored.iloc[0].to_dict()

    def read_prediction_log(self) -> pd.DataFrame:
        """Every logged prediction (empty frame if the table does not exist yet)."""
        if not self._has_table("prediction_log"):
            return pd.DataFrame()
        return self.connection.execute(
            "SELECT * FROM prediction_log ORDER BY as_of, ticker, created_at"
        ).fetchdf()

    def _has_table(self, table: str) -> bool:
        return bool(
            self.connection.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table]
            ).fetchone()[0]
        )

    def insert_news_sentiment(self, rows: list[dict[str, Any]]) -> int:
        """Insert derived headline scores; rows already scored for a revision are kept."""
        if not rows:
            return 0
        prepared = []
        for row in rows:
            probabilities = [float(row[name]) for name in ("p_positive", "p_negative", "p_neutral")]
            if any(not math.isfinite(value) or value < 0 or value > 1 for value in probabilities):
                raise ValueError("sentiment probabilities must be finite and within [0, 1]")
            prepared.append(
                (
                    str(row["ticker"]).upper(),
                    str(row["news_id"]),
                    str(row["model_id"]),
                    str(row["model_revision"]),
                    *probabilities,
                    str(row["label"]),
                    _as_utc_naive(row["scored_at"], "scored_at"),
                )
            )
        frame = pd.DataFrame.from_records(prepared, columns=list(NEWS_SENTIMENT_COLUMNS))
        # register() refuses to run while an earlier result is only partly fetched
        # (for example after fetchone()); a fully fetched statement clears it.
        self.connection.execute("SELECT 1").fetchall()
        self.connection.register("_sentiment_rows", frame)
        try:
            before = self.connection.execute(
                "SELECT COUNT(*) FROM news_sentiment"
            ).fetchall()[0][0]
            self.connection.execute(
                "INSERT OR IGNORE INTO news_sentiment SELECT * FROM _sentiment_rows"
            ).fetchall()
            after = self.connection.execute(
                "SELECT COUNT(*) FROM news_sentiment"
            ).fetchall()[0][0]
        finally:
            self.connection.unregister("_sentiment_rows")
        return int(after - before)

    def read_news_sentiment(
        self, ticker: str | None = None, model_revision: str | None = None
    ) -> pd.DataFrame:
        """Read derived headline scores (empty when the table was never created)."""
        if not self._has_table("news_sentiment"):
            return pd.DataFrame(columns=list(NEWS_SENTIMENT_COLUMNS))
        filters: list[str] = []
        parameters: list[Any] = []
        if ticker is not None:
            filters.append("ticker = ?")
            parameters.append(ticker.upper())
        if model_revision is not None:
            filters.append("model_revision = ?")
            parameters.append(model_revision)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        return self.connection.execute(
            "SELECT * FROM news_sentiment" + where + " ORDER BY ticker, news_id",
            parameters,
        ).fetchdf()

    def poison_news_sentiment_after(self, as_of: datetime) -> int:
        """Swap positive and negative scores of news items first visible after as_of.

        Diagnostic copies only (leak-check). Labels are flipped consistently.
        """
        if not self._has_table("news_sentiment"):
            return 0
        cutoff = _as_utc_naive(as_of, "as_of")
        future = """
            SELECT DISTINCT key AS ticker, split_part(field, ':', 2) AS news_id
            FROM observations
            WHERE dataset = 'news_company' AND available_time > ?
        """
        count = int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM news_sentiment s JOIN ({future}) f "
                "USING (ticker, news_id)",
                [cutoff],
            ).fetchone()[0]
        )
        self.connection.execute(
            f"""UPDATE news_sentiment AS s
                SET p_positive = s.p_negative,
                    p_negative = s.p_positive,
                    label = CASE s.label WHEN 'positive' THEN 'negative'
                                         WHEN 'negative' THEN 'positive'
                                         ELSE 'negative' END
                FROM ({future}) AS f
                WHERE s.ticker = f.ticker AND s.news_id = f.news_id""",
            [cutoff],
        )
        return count

    def _insert_frame(self, table: str, rows: list[tuple[Any, ...]]) -> None:
        """Insert many derived rows in one statement (executemany is very slow in DuckDB)."""
        columns = [
            row[0]
            for row in self.connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
        ]
        frame = pd.DataFrame.from_records(rows, columns=columns)
        if "value" in frame and table == "feature_values":
            frame["value"] = frame["value"].astype("float64")
        self.connection.register("_derived_rows", frame)
        try:
            self.connection.execute(f"INSERT INTO {table} SELECT * FROM _derived_rows")
        finally:
            self.connection.unregister("_derived_rows")

    def poison_observations_after(self, as_of: datetime, factor: float = 7.3) -> dict[str, int]:
        """Corrupt every fact with available_time > as_of; for diagnostic copies only.

        Numeric values are multiplied by ``factor`` and text values replaced with
        garbage. A future split_ratio is special: the stored OHLC/volume/dividend
        history is already rescaled by it, so poisoning only the ratio would
        describe a world that cannot exist. To build a consistent alternative
        future, the older price levels of that symbol are rescaled to match the
        poisoned ratio (prices / factor, volume x factor), exactly as the
        provider would have done had that split happened. Every price ratio is
        unchanged by this, so a feature that changes reveals a real leak.
        """
        cutoff = _as_utc_naive(as_of, "as_of")
        connection = self.connection
        poisoned = int(
            connection.execute(
                "SELECT COUNT(*) FROM observations WHERE available_time > ?", [cutoff]
            ).fetchone()[0]
        )
        future_splits = connection.execute(
            """SELECT scope, key, event_time FROM observations
               WHERE dataset = 'price_daily' AND field = 'split_ratio'
                 AND available_time > ? AND value_num IS NOT NULL""",
            [cutoff],
        ).fetchall()
        rescaled = 0
        for scope, key, split_day in future_splits:
            where = """dataset = 'price_daily' AND scope = ? AND key = ?
                       AND event_time < ? AND available_time <= ?"""
            parameters = [scope, key, split_day, cutoff]
            rescaled += int(
                connection.execute(
                    f"SELECT COUNT(*) FROM observations WHERE {where}", parameters
                ).fetchone()[0]
            )
            connection.execute(
                f"""UPDATE observations
                    SET value_num = CASE
                        WHEN field = 'volume' THEN value_num * ?
                        WHEN field IN ('open', 'high', 'low', 'close', 'adj_close', 'dividend')
                            THEN value_num / ?
                        ELSE value_num END
                    WHERE {where} AND value_num IS NOT NULL""",
                [factor, factor, *parameters],
            )
        connection.execute(
            """UPDATE observations
               SET value_num = CASE WHEN value_num IS NULL THEN NULL ELSE value_num * ? END,
                   value_text = CASE WHEN value_text IS NULL THEN NULL
                                     ELSE 'POISONED FUTURE VALUE' END
               WHERE available_time > ?""",
            [factor, cutoff],
        )
        return {
            "poisoned_rows": poisoned,
            "future_splits": len(future_splits),
            "rescaled_price_rows": rescaled,
        }

    def poison_events_and_news_after(
        self, as_of: datetime, *, items: list[str], headline: str
    ) -> dict[str, int]:
        """Make future filings and headlines maximally misleading; diagnostic copies only.

        Rewrites every future edgar_filing row so it carries ``items`` (parseable
        JSON, so a leaking reader would count it), rewrites every future
        news_company headline to ``headline`` prefixed by the ticker, and adds one
        synthetic future 8-K, Form 4 and headline per key whose event_time lies
        in the past (available_time one hour after as_of). A feature that changes
        reveals a reader that ignores available_time.
        """
        cutoff = _as_utc_naive(as_of, "as_of")
        connection = self.connection
        filings = int(
            connection.execute(
                """SELECT COUNT(*) FROM observations
                   WHERE dataset = 'edgar_filing' AND available_time > ?""",
                [cutoff],
            ).fetchone()[0]
        )
        connection.execute(
            """UPDATE observations
               SET value_text = json_object(
                   'accession', split_part(field, ':', 2), 'items', ?::JSON
               )::VARCHAR
               WHERE dataset = 'edgar_filing' AND available_time > ?""",
            [json.dumps(list(items)), cutoff],
        )
        news = int(
            connection.execute(
                """SELECT COUNT(*) FROM observations
                   WHERE dataset = 'news_company' AND available_time > ?""",
                [cutoff],
            ).fetchone()[0]
        )
        connection.execute(
            """UPDATE observations
               SET value_text = json_object(
                   'headline', key || ' ' || ?, 'id', split_part(field, ':', 2)
               )::VARCHAR
               WHERE dataset = 'news_company' AND available_time > ?""",
            [headline, cutoff],
        )
        future = cutoff + timedelta(hours=1)
        rows: list[dict[str, Any]] = []
        keys = connection.execute(
            """SELECT DISTINCT dataset, key FROM observations
               WHERE scope = 'ticker' AND dataset IN ('edgar_filing', 'news_company')"""
        ).fetchall()
        sentiment_rows: list[dict[str, Any]] = []
        revisions = (
            self.read_news_sentiment()[["model_id", "model_revision"]]
            .drop_duplicates()
            .itertuples(index=False)
            if self._has_table("news_sentiment")
            else []
        )
        revisions = list(revisions)
        for dataset, key in keys:
            base = {
                "scope": "ticker",
                "dataset": dataset,
                "key": key,
                "available_time": future,
                "value_num": 1.0,
                "source": "leak_check_poison",
                "fetched_at": future,
            }
            if dataset == "edgar_filing":
                for form in ("8-K", "4"):
                    accession = f"POISON-{form}-{key}"
                    rows.append(
                        {
                            **base,
                            "field": f"{form}:{accession}",
                            "event_time": (cutoff - timedelta(days=30)).date(),
                            "value_text": json.dumps(
                                {"accession": accession, "items": list(items)}
                            ),
                        }
                    )
            else:
                news_id = f"poison-{key}"
                rows.append(
                    {
                        **base,
                        "field": f"headline:{news_id}",
                        "event_time": (cutoff - timedelta(days=10)).date(),
                        "value_text": json.dumps(
                            {"headline": f"{key} {headline}", "id": news_id}
                        ),
                    }
                )
                for model_id, revision in revisions:
                    sentiment_rows.append(
                        {
                            "ticker": key,
                            "news_id": news_id,
                            "model_id": model_id,
                            "model_revision": revision,
                            "p_positive": 0.0,
                            "p_negative": 1.0,
                            "p_neutral": 0.0,
                            "label": "negative",
                            "scored_at": future,
                        }
                    )
        inserted = 0
        if rows:
            frame = pd.DataFrame(rows, columns=list(OBSERVATION_COLUMNS))
            inserted = self.write_observations(frame, "leak-check-poison")["inserted"]
        self.insert_news_sentiment(sentiment_rows)
        sentiment = self.poison_news_sentiment_after(cutoff)
        return {
            "future_filings_rewritten": filings,
            "future_headlines_rewritten": news,
            "synthetic_future_rows": int(inserted),
            "future_sentiment_rows_changed": sentiment,
        }

    def distinct_observation_keys(self) -> int:
        """Return the distinct (scope, dataset, key) tuples in observations."""
        return self.connection.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT scope, dataset, key FROM observations)"
        ).fetchone()[0]


__all__ = ["NEWS_SENTIMENT_COLUMNS", "Store"]
