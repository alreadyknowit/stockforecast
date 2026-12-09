# stockforecast

Forecast the average price of US stocks 12 weeks ahead.

Install for development with `pip install -e ".[dev]"`. Run `python -m stockforecast version`, `python -m stockforecast config show`, or `python -m stockforecast window` to inspect the package, configuration, or weekly window.

See [AGENTS.md](AGENTS.md) for project rules.

Observation idempotency uses `observation_id`, a SHA-256 identity of
`(scope, dataset, key, field, event_time, available_time)`, as the table primary
key. The primary key is a hash of the natural-key columns and a UNIQUE index
also enforces uniqueness on those six columns. Repeated identical
rows are skipped; different values for an existing key are logged as conflicts
and never replace stored values. EDGAR fact fields append unit and duration
(`taxonomy:tag|unit|duration`); filing fields append accession (`form:accession`).
Use `stockforecast store purge-observations --dataset ... --yes` only for an
explicit schema-fix migration.

Audit notes: `price_daily` has one close/bar per symbol and event date; FRED daily
series use a unique date, vintage series use date plus release availability, and
`fred_meta` uses per-fetch availability. These keys are distinct by design.
`fred_meta` rows are stamped at fetch time and describe retrieval metadata, not
historical market availability; availability family reports therefore exclude
that dataset. The availability report's four-week news count counts distinct
news item IDs (the suffix in each stored `headline:<id>` field), not field rows.
SPF forecast rows use their true deadline and publication time; multiple forecasts
sharing those timestamps still require distinct field identifiers if the provider
returns them, so verify this against fixtures before expanding SPF coverage.

SPF forecasts are stored with `event_time` set to the survey's true deadline
(the information cutoff) and `available_time` set to 23:59:59 UTC on the
Philadelphia Fed news release date. SEP series use the FRED observation year as
`event_time` (the projected year) and the ALFRED vintage release date as
`available_time`.

ALFRED vintages can be sparse: unchanged projections retain their earlier
release date. The future as-of layer must select the latest available vintage
separately for each observation (`event_time`) with `available_time` on or
before the as-of date.

Feature returns and price-relative technical features use `adj_close` only as
ratios between two dates visible by the as-of cutoff. They never use an
adjusted-close level as a feature. The provider retroactively rescales adjusted
prices for later dividends, so ratios between two dates both on or before the
cutoff remain invariant. Valuation reconstructs market capitalization on the
actual share basis by undoing split rescaling in the stored close and scaling
filing share counts only for splits already effective by the cutoff.

## Global, Fed-expectation, market, and cross-sectional features

Global features are identical for every ticker at an as-of cutoff. They are
computed once per as-of and stored in `feature_values` with `ticker='*'`
(modules `macro`, `fed`, `market`); `features show TICKER --with-global` joins
them to a ticker by `as_of`.

- **Macro** (`macro`): only series from `configs/macro_series.yaml`, read
  through the as-of layer. Revised series (CPI, core CPI, core PCE, UNRATE,
  PAYEMS, INDPRO, GDPC1, ICSA) use the latest vintage of each observation that
  was visible at the as-of date, never today's revised value. Growth rates are
  in percent; rate changes are in percentage points. A value is NULL with
  reason `stale: age X d > max Y d` when the age (as-of minus the
  `available_time` of the latest visible observation) exceeds the per-series
  limit in `configs/features.yaml` (`macro.max_age_days_by_frequency`: daily 7,
  weekly 14, monthly 75, quarterly 150; `macro.max_age_days` overrides one
  series). Features built on slow series also emit `<feature>_age_days`. When
  no observation exists, the reason quotes the coverage ledger (for example the
  BAMLH0A0HYM2 history that starts on 2023-12-05). `features list` prints the
  FRED title stored in `fred_meta` for every input series.
- **Fed expectations** (`fed`): SEP features use FEDTARMD for the as-of
  calendar year and the next one (event_time `Y-01-01`), each with its own
  latest visible vintage; `sep_age_days` is the age of the newest visible SEP
  row. SPF features use only the latest visible survey, and only if
  `docs/spf_columns.md` documents the suffixes for quarters `t` and `t+1`. If the
  document is missing or marked UNVERIFIED, the SPF features are NULL with an
  `SPF skipped:` reason and only SEP and market-implied features are computed.
- **Market** (`market`, global) uses SPY and QQQ adjusted-close ratios;
  **`technical_rel`** (per ticker) compares a ticker with SPY and with the
  `sector_etf` from `configs/tickers.yaml`.

### Cross-sectional layer (`xs`)

`stockforecast features build-xs` runs after `features build`. It reads stored
values only and uses only same-date values: for every feature flagged `xs` it
stores `xs_rank__<feature>` (percentile rank 0..1, ties averaged, among the
tickers with a valid value at that as-of; NULL with `universe too small` when
fewer than `xs.min_universe`, default 20, tickers have one), and for every
feature flagged `sector_rel` it stores `xs_sector_diff__<feature>` (value minus
the same sector's median; NULL when the sector has fewer than
`xs.min_sector_size`, default 4, valid tickers).

- `xs` flag: ret_4w, ret_12w, ret_52w, mom_12_1, vol_63d, beta_252d, rsi_14,
  earnings_yield, fcf_yield, ev_to_ebitda_ttm, ev_to_sales_ttm, ps_ttm, pb,
  dcf_log_ratio, rev_ttm_growth_yoy, op_margin_ttm, gross_margin_ttm,
  net_debt_to_ebitda, roe_ttm, accruals_ratio.
- `sector_rel` flag: earnings_yield, fcf_yield, ev_to_ebitda_ttm,
  ev_to_sales_ttm, ps_ttm, pb, dcf_log_ratio, rev_ttm_growth_yoy,
  op_margin_ttm, gross_margin_ttm.

## Events and news features

Install the optional FinBERT extra with `pip install -e ".[news]"` (adds
`transformers` and CPU `torch`; not core dependencies). The only network access
of these modules is the one-time download of `ProsusAI/finbert` at the exact
commit pinned in `configs/features.yaml` (`news.model_revision`).

### `events` (inputs: `edgar_filing`, `price_daily`)

- The time of an 8-K or Form 4 is its `available_time` (SEC acceptance time).
  `event_time` (report or transaction date) is never used to decide visibility
  or to place a filing in a window. Windows are `(as_of - N days, as_of]`.
- Items come from the stored `value_text` JSON; the form comes from the field
  prefix. Item groups live in `configs/features.yaml` (`events.item_groups`):
  earnings 2.02; leadership 5.02; material 1.01-1.03, 2.01, 2.03-2.06,
  3.01-3.03, 4.01, 4.02, 5.01; red_flag 1.03, 3.01, 4.01, 4.02. Items 9.01,
  5.07, 7.01, 8.01 belong to no group but still count in the total 8-K
  activity features.
- **Amendments (8-K/A, 4/A) are excluded from every count** and are never
  used as earnings events (an amendment restates an earlier filing).
  `features events-show TICKER [--since DATE]` lists every 8-K and 8-K/A with
  its items, groups, and whether it counts, plus Form 4 counts per quarter.
- **Zero versus NULL**: a count or ratio is 0 only if the coverage ledger is OK
  for that dataset and ticker over the whole window; any MISSING, ERROR, or
  never-attempted part makes the value NULL with a reason naming the range.
- `earnings_reaction_abn`: d1 is the first session (from visible SPY dates)
  whose 16:00 America/New_York close (DST-aware, `calendar_utils`) is after the
  8-K's acceptance; d0 the session before, d2 the session after. If d2 has not
  closed by as_of, the previous 2.02 event is used. NULL if that event is older
  than 120 days or any of the four adjusted closes is not visible.
- **Form 4 features measure filing activity only**, not net insider buying or
  selling: transaction detail (direction, shares, price) is not stored.

### `news` (inputs: `news_company`, `news_sentiment`)

- `features score-news --tickers T [--batch-size 64] [--limit N]` scores the
  stored headline (only the headline) of every visible item not yet scored for
  the configured revision and writes the derived table `news_sentiment`
  (`ticker, news_id, model_id, model_revision, p_positive, p_negative,
  p_neutral, label, scored_at`; key `(ticker, news_id, model_revision)`). It is
  rebuildable and idempotent: a second run scores 0 items. The table stores no
  time used for visibility; features join it to the news observation selected
  by that observation's `available_time`. `scored_at` is audit information only.
- Dedupe: identical headlines (lowercased, whitespace collapsed) for the same
  ticker within 3 days count once (the earliest is kept). Relevance: the
  headline contains the ticker or an alias from `configs/tickers.yaml`
  (`aliases`, optional) as a whole word, case-insensitive ("Applebee's" is not
  Apple). Item tone s = p_positive - p_negative; a visible but unscored relevant
  item makes the tone features NULL ("N headlines not scored; run features
  score-news").
- **News history start versus the ledger.** The ledger can be OK before the
  first stored article: for AAPL the ledger is OK from 2025-11-28 (the provider
  answered with empty windows) but the first stored article is 2025-12-11 (the
  free plan serves no older history). Counting those empty days would turn
  "unknown" into a false low count. So `news_history_start(ticker, as_of)` is
  the earliest `available_time` among visible news rows, and every news feature
  whose window starts before it is NULL with reason
  `window starts <date>, news history starts <date>`; with no visible news row
  the reason is `no news history visible`. The ledger rule (zero versus NULL)
  applies in addition.

### Leak check

`features leak-check` also rewrites every future `edgar_filing` row with the
red-flag, material, leadership, and earnings items, rewrites every future
headline, adds one synthetic future 8-K, Form 4, and headline per key with a
past `event_time`, and flips the `news_sentiment` scores of future items. The
events and news features must not change.

## Modeling dataset (targets + features)

`python -m stockforecast dataset build` writes one row per (configured ticker,
grid Friday) for the whole grid (warmup + window weeks) to
`data/datasets/dataset_<UTC timestamp>.parquet`, the per-feature status/reason
rows it used to `dataset_<ts>.feature_status.parquet`, a manifest
`dataset_<ts>.manifest.json`, and `data/datasets/latest.json` pointing at them.
These are derived files and may be rebuilt. The builder never computes
features: it reads `feature_values` and fails, listing the missing
(ticker, grid_date) pairs, if any row of the grid lacks them. `features build`
now covers the full grid by default (`--phase all`; `--phase window` builds
only the window); run `features build-xs` afterwards for the `xs` columns.

Target for grid Friday t and horizon h = `horizon_weeks`:

- `base_day` = latest SPY trading date on or before t; base = `adj_close` there.
- Target week = the Monday..Friday week ending on Friday t + h weeks;
  target days = SPY trading days in it. `avg` = mean `adj_close` over all of
  them. If any target day lacks a stock price (or the week has none), all
  targets are NULL with `label_status` MISSING and a reason naming the days.
- `y_total = ln(avg / base)`; `y_spy`, `y_sector` the same for SPY and the
  sector ETF; `y_excess = y_total - y_spy`; `y_sector_excess = y_total - y_sector`.
  A missing sector ETF only nulls the two sector targets (`sector_label_status`).
- `label_available_time = grid_as_of(t + h weeks)`. Rows whose label time is
  after the latest stored SPY price are PENDING (targets NULL) and are kept for
  prediction.

Prices are read through the as-of layer at the latest stored SPY price time.
`adj_close` is only used as a ratio of dates from the same fetch (otherwise the
row is MISSING), so later dividend or split rescaling cancels. **`y_total` is
therefore a total-return target: dividends paid inside the 12 weeks are
included.** The price forecast is `close_t * exp(predicted y_total)`, where
`close_t` is the raw close on `base_day` (`base_close`); this is an
approximation that ignores dividends.

Missing-data tiers (`configs/model.yaml`): a feature's missing share over a set
of rows gives tier core (<= `core_max_missing`), flagged (<= `flagged_max_missing`)
or experimental. `train.tiers.feature_tiers(rows)` is a pure function; the
manifest reports tiers over window-phase rows for information only.
`integrity_score` is the share of non-NULL values among the window-core features.
Module groups: price (technical, technical_rel), fundamental, valuation,
events, news, regime (macro, fed, market); xs features follow the group of
their base feature.

Inspect with `dataset summary`, `dataset show TICKER --date YYYY-MM-DD`, and
`dataset leak-check` (label time = as_of + h weeks, every target day after
`base_day`, every feature row carries the row's as_of, late labels PENDING).
