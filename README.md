# stockforecast

Forecast the average price of US stocks 12 weeks ahead.

Install for development with `pip install -e ".[dev]"`. Run `python -m stockforecast version`, `python -m stockforecast config show`, or `python -m stockforecast window` to inspect the package, configuration, or weekly window.

See [AGENTS.md](AGENTS.md) for project rules. A Turkish guide for everyday use
(setup, first build, reading a forecast, the weekly schedule) is in
[docs/KULLANIM.md](docs/KULLANIM.md).

## Architecture

```
free sources (Yahoo prices, SEC EDGAR, FRED/ALFRED, Philadelphia Fed SPF, Finnhub news)
  -> DuckDB store: append-only observations (event_time, available_time) + coverage ledger
  -> as-of layer (asof/): only facts with available_time <= as_of, gaps stay MISSING
  -> features (features/): per (ticker, grid Friday) values, incremental, never filled
  -> modeling dataset (train/dataset.py): targets + wide feature matrix, leak-checked
  -> walk-forward module predictors (train/walk_forward.py), out of sample
  -> lagged combination (train/combine.py): weights fit only on labels 12 weeks old
  -> final model (train/final.py, models/model_<ts>/)
  -> evaluation (evaluate/): baselines, IC, ablation, interval calibration
  -> predict (infer/): forecast + intervals + integrity + freshness, prediction_log
  -> refresh (refresh.py): one command for all of the above, weekly via launchd
```

The weekly grid is every Friday from `grid_start` (configs/settings.yaml) to
the latest completed Friday (`grid_mode: expanding`); the first `warmup_weeks`
are warmup, the rest the forecast window. Evaluation uses the last
`window_weeks` weeks of the window unless `--phase all-window` is given.

### Honesty rules

- **No filling.** A value that cannot be fetched or does not exist is stored
  as an explicit MISSING record with a reason; features stay NaN with their
  reason, never interpolated, forward-filled or imputed.
- **Point in time.** Every fact has `event_time` and `available_time`; a
  model for date D only reads facts with `available_time <= D` (21:00 UTC on
  the grid Friday). Observations are never overwritten or deleted by fetchers.
- **12-week lag.** Targets are 12-week-ahead averages, so a label is only
  known 12 weeks later; combination weights fit at date T use only labels
  available at T, and walk-forward predictions never see their own label.

### Commands (one example each)

| Command | Example |
| --- | --- |
| version, config, window | `python -m stockforecast window` |
| store init / info / purge-coverage / mark-news-truncated / purge-observations | `python -m stockforecast store info` |
| universe check | `python -m stockforecast universe check` |
| fetch prices / edgar / macro / fed / news | `python -m stockforecast fetch prices --dry-run` |
| prices weekly, edgar show / filings, macro list / show, spf inspect, fed summary, news summary / show | `python -m stockforecast news summary --tickers AAPL` |
| report coverage / availability | `python -m stockforecast report coverage --status ERROR` |
| asof show | `python -m stockforecast asof show AAPL --as-of 2026-06-26` |
| features list / build / build-xs / show / coverage / explain / leak-check / check-splits / events-show / score-news | `python -m stockforecast features build --plan` |
| dataset build / summary / show / leak-check | `python -m stockforecast dataset leak-check` |
| train modules / combine / final | `python -m stockforecast train modules --all` |
| report modules / combined / eval | `python -m stockforecast report eval --model latest` |
| models list / show / prune | `python -m stockforecast models prune --keep 3` |
| predict, predict score | `python -m stockforecast predict AAPL NVDA` |
| refresh | `python -m stockforecast refresh --predict AAPL,NVDA` |

Every command has `--help`.

### What the evaluation currently shows

From `report eval` on model_20261211_195519 (2026-12-11; 195 tickers, window
2024-12-20..2026-09-11, 17745 scored rows on 91 grid dates; 12-week labels
overlap, so the effective sample is far smaller):

- The combined forecast beats no baseline with statistical support. y_total
  R² vs zero -0.029 (90% CI -0.049..+0.010); y_excess +0.009 (-0.023..+0.044);
  y_spy +0.023 (-0.152..+0.359).
- Cross-sectional IC of y_excess: mean 0.004 (90% CI -0.050..+0.081).
- No module shows a supported contribution; baselines-only beats the full
  combination slightly on y_total.
- Intervals are a little narrow: nominal 50/80/90% cover 48/76/86%.
- Treat forecasts as a pipeline check, not as evidence of skill. `predict`
  always prints this skill warning.

Observation idempotency uses `observation_id`, a SHA-256 identity of
`(scope, dataset, key, field, event_time, available_time)`, as the table primary
key. The primary key is a hash of the natural-key columns and a UNIQUE index
also enforces uniqueness on those six columns. Repeated identical
rows are skipped; different values for an existing key are logged as conflicts
and never replace stored values. EDGAR fact fields append unit and duration
(`taxonomy:tag|unit|duration`); filing fields append accession (`form:accession`).
Use `stockforecast store purge-observations --dataset ... --yes` only for an
explicit schema-fix migration.

Coverage-ledger statuses: OK, MISSING, ERROR, and TRUNCATED (rows were stored
but the provider capped the response, so the range is known to be incomplete;
it is not refetched). FRED request end dates (`observation_end`,
`realtime_end`) and FRED ledger ranges end at today's date in America/Chicago
(FRED's time zone), never the local date: after local midnight in UTC+3, FRED
still rejects the local date with HTTP 400.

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

### Total-return index (all returns, targets, and return-based features)

Returns are computed from a daily **total-return index** built by
`asof.total_return_index(store, scope, key, as_of, start, end)` (in memory:
`AsOfPanel.total_return_index`). It reads only visible raw `close`, `dividend`
and `split_ratio` rows, never the provider's `adj_close`:

1. Put every close on one split basis with the same reconstruction used for
   market cap: a stored close is split-adjusted to its own fetch date, so
   multiplying by the split ratios with ex-date in (day, fetch date] gives the
   quote actually traded that day; dividing by the split ratios with ex-date in
   (day, index end] restates it on the end date's basis. Cash dividends
   (ex-date d) get the same factor.
2. Chain daily factors `f_i = (close_i + dividend_i) / close_{i-1}` and
   `I_i = I_{i-1} · f_i` (I = 1 on the first day).

Why it does not depend on the fetch date: yfinance's `adj_close` is rescaled by
every dividend up to the fetch date, so two fetches store `adj_close` on
different bases and a ratio across them is off by the dividends in between.
The index uses only quantities that are fixed once a day has traded (the raw
close and the dividend paid on its ex-date), plus explicit split ratios to
convert share bases. Rows from any number of fetches therefore chain into the
same index, and incremental fetches lose no labels. On a single fetch the
12-week ratios match `adj_close` ratios closely but not exactly, because
yfinance uses a multiplicative dividend adjustment (`1 − dividend / previous
close`). Observed maximum relative difference over every 12-week window of the
stored history: AAPL 0.0078%, SPY 0.0040%, QQQ 0.0032%, XLK 0.0044% (XLK
across its 2025-12-05 split). Over the AAPL grid, `ret_12w` and `y_total`
changed by at most 0.00009 and 0.00008.

The index is a **ratio tool only**: like `adj_close` its level means nothing
and is never used as a feature. `ret_*`, `mom_12_1`, relative and sector
returns, SMA ratios, 52-week range position, drawdown, RSI, volatility, beta,
correlation, the SPY/QQQ market features, `earnings_reaction_abn`, and the
targets all read it as ratios. A missing trading day (a SPY session without a
close for the symbol, a NULL close, or a MISSING/ERROR coverage-ledger range)
**breaks the chain**: any ratio across the gap is NULL with the gap's date in
the reason. Nothing is filled. Rolling-window features need the whole window
inside one gap-free stretch.

Valuation reconstructs market capitalization on the
actual share basis by undoing split rescaling in the stored close and scaling
filing share counts only for splits already effective by the cutoff.

## Universe check (`universe check`)

`python -m stockforecast universe check [--tickers-file configs/tickers.yaml]
[--write configs/tickers_checked.yaml]` checks every ticker of a tickers file
with the existing SEC EDGAR and price clients (their rate limits and the SEC
ticker-map cache) and writes nothing to the store. One row per ticker:

| status | rule | meaning |
| --- | --- | --- |
| FAIL | `no_cik` | ticker not in the SEC ticker map |
| FAIL | `foreign_filer` | newest annual report is not a 10-K (20-F, 40-F) |
| FAIL | `no_annual_report` | the CIK has no 10-K/20-F/40-F at all (e.g. a new holding company; its history sits under the predecessor CIK) |
| FAIL | `multi_class` | newest 10-K/10-Q has more than one `dei:EntityCommonStockSharesOutstanding` value for one accession and date |
| FAIL | `too_new` | first daily price is after the first grid week |
| FAIL | `stale` | last daily price is more than 7 calendar days old |
| FAIL | `sector` | sector or sector_etf missing, or the sector ETF has no prices |
| FAIL | `edgar_error` / `price_error` | a request failed, so the ticker could not be verified |
| WARN | `small_sector` | fewer than `xs.min_sector_size` passing tickers in the sector |
| WARN | `ambiguous_ticker` | one or two letters, or an ordinary English word |

A ticker whose SEC registrant changed (e.g. a holding-company reorganization)
lists its CIKs in `configs/tickers.yaml` as `ciks: [<current>, <predecessor>,
...]`. `fetch edgar` then reads filings and facts from every listed CIK and
stores them under the ticker (available_time unchanged; the same fact reported
under two CIKs keeps both rows when their keys differ, and the as-of rules pick
the visible one). `universe check` uses the first listed CIK that has an annual
report and shows it as `cik_used: <cik>`. XOM (0002115436, predecessor
0000034088) and NAVI (0002152623, predecessor 0001593538) use this.

The share count comes from SEC's `companyconcept` endpoint (one XBRL tag of
the same company-facts data). That endpoint omits facts reported only per
share class, so many multi-class companies show the note `no dei share count`
instead of `multi_class`; for them `market_cap` is NULL ("input
dei:EntityCommonStockSharesOutstanding not visible"), not wrong. The note does
not change the status.

It prints per-sector and per-status totals, writes a copy of the input keeping
only PASS and WARN entries (with their comments) plus a header line with the
check date and the removed tickers with reasons, and exits with code 1 if any
ticker FAILs (after writing the file).

`fetch prices`, `fetch edgar`, `fetch news`, and `features score-news` print
one progress line per ticker: `[index/total] TICKER: items=N, elapsed, ETA`.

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
  than 120 days or any of the four total-return index values is not visible.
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
  headline contains the ticker as an uppercase whole word, optionally prefixed
  with `$` (case-sensitive: for DE, "Banco de Chile" is not relevant, "Deere (DE)
  beats" is), or an alias from `configs/tickers.yaml` (`aliases`, optional) as a
  whole word, case-insensitive ("Applebee's" is not Apple). Item tone s = p_positive - p_negative; a visible but unscored relevant
  item makes the tone features NULL ("N headlines not scored; run features
  score-news").
- **Provider history limit (`news_max_history_days`, default 400, in
  `configs/settings.yaml`).** The Finnhub free plan served nothing before about
  2025-12-11 for AAPL (about one year back). `fetch news` therefore does not
  request windows that end more than `news_max_history_days` before today: it
  records them in the ledger as MISSING with reason `older than provider free
  history (news_max_history_days=<n>)`, without a request. Existing ledger rows
  are untouched; `--dry-run` shows these windows as "WOULD record MISSING".
- **Provider per-request cap (`news_per_request_cap`, default 250).** Finnhub
  returns at most 250 items per request (the largest stored one-day count). A
  one-day window that returns that many is stored and recorded TRUNCATED with
  reason `provider returned <n> items, the per-request maximum; the day is
  incomplete`. news_count_1w, news_volume_ratio_1w_13w and
  news_relevant_share_4w are NULL (with that reason) when their window contains
  a TRUNCATED day for the ticker; tone features stay computed (they average a
  sample) and their explain output names the truncated days (`truncation`).
  `store mark-news-truncated [--cap N] [--yes]` prints the one-day count
  distribution and adds TRUNCATED ledger rows for already-stored days at the cap
  (ledger rows only; observations untouched; dry run without `--yes`).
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

- `base_day` = latest SPY trading date on or before t; base = total-return
  index I there.
- Target week = the Monday..Friday week ending on Friday t + h weeks;
  target days = SPY trading days in it. `avg` = mean I over all of
  them. If any target day lacks a stock price (or the week has none), all
  targets are NULL with `label_status` MISSING and a reason naming the days.
- `y_total = ln(avg / base)`; `y_spy`, `y_sector` the same for SPY and the
  sector ETF; `y_excess = y_total - y_spy`; `y_sector_excess = y_total - y_sector`.
  A missing sector ETF only nulls the two sector targets (`sector_label_status`).
- `label_available_time = grid_as_of(t + h weeks)`. Rows whose label time is
  after the latest stored SPY price are PENDING (targets NULL) and are kept for
  prediction.

Prices are read through the as-of layer at the latest stored SPY price time.
I is the total-return index above, so rows from different fetches chain
together and a gap between base and target makes the row MISSING with the gap
named. **`y_total` is
a total-return target: dividends paid inside the 12 weeks are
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

## Module predictors (walk-forward)

`python -m stockforecast train modules --all` trains one predictor per module
group plus three baselines on the latest dataset (`data/datasets/latest.json`)
and fills the derived DuckDB table `module_predictions` (rebuildable; rerunning
replaces the rows of the modules it trains). `--module NAME` trains one group or
baseline. Every parameter is in `configs/model.yaml` (`walk_forward`,
`predictor`, `explain`). No model is saved and modules are not combined here.

Walk-forward schedule:

- Prediction dates are every grid Friday (warmup and window).
- The training set at retrain date R = rows with `label_status` OK and
  `label_available_time <= grid_as_of(R)`; nothing else. With 12-week labels the
  newest usable grid date is about R - 12 weeks.
- The first retrain date is the first grid Friday whose training set has at
  least `min_train_dates` distinct label dates and, for pooled stock jobs only,
  `min_train_rows` rows; then every `retrain_every_weeks` grid weeks.
  Date-level jobs (the regime group, `baseline_market_mean`, `baseline_zero` on
  `y_spy`) have one row per grid date, so only `min_train_dates` applies to
  them; `min_train_rows` applies to pooled stock modules and stock baselines. A prediction for T uses the model of
  the latest retrain date <= T. Before the first retrain every prediction is
  SKIPPED with the counts that were too small.
- Per fold, `feature_tiers` runs on that fold's training rows: core + flagged
  features of the group are used, experimental ones are excluded (listed per
  prediction in `features_excluded` and per fold in `data/train_logs/`). A
  group with no usable feature is SKIPPED ("all features experimental in this
  fold"). NULL values reach the model as NaN; nothing is imputed.

Targets: stock groups (price, fundamental, valuation, events, news) are pooled
across tickers on `y_excess`. The regime group (macro + fed + market) is
date-level: one row per grid date on `y_spy`; training fails loudly if its
features differ across tickers on a date. The later combination step will be
**`y_total_hat = y_spy_hat + combined y_excess_hat`**.

Model: sklearn `HistGradientBoostingRegressor` (squared error, depth 3,
learning rate 0.05, 200 iterations, `min_samples_leaf = max(20, 5% of training
rows)`, L2 1.0, no early stopping, fixed `random_state`). Baselines on the same
folds: `baseline_zero` (0 for `y_excess`, `y_spy`, and `y_total` = "price stays
the same"), `baseline_ticker_mean` (the ticker's mean training `y_excess`; NULL
below `min_ticker_labels`), `baseline_market_mean` (mean training `y_spy`).

`train modules --explain-fold MODULE --date YYYY-MM-DD` prints the fold in use
on that date: retrain date, training date range, `train_label_until`, row
counts, every feature's tier and missing share, and the top permutation
importances on the training rows.

`report modules [--phase window|warmup|all]` scores predictions with status OK
on label-OK rows: count, MAE, RMSE, out-of-sample R^2 versus `baseline_zero`
(1 - SSE / SSE of predicting 0), IC (Spearman of prediction and realized value
per grid date, averaged; NA unless at least `xs.min_universe` tickers that
date), the IC t-statistic only on non-overlapping dates (every 12th grid date)
and, for regime, the sign hit rate on those dates. The same table follows for
the first and second half of the phase. Overlapping 12-week labels make
adjacent weeks nearly duplicate samples, so only the non-overlapping statistics
are close to independent.

## Combined forecast and final model

`python -m stockforecast train combine` learns how much to trust each module
and fills two derived DuckDB tables, `combine_weights` and
`combined_predictions` (rebuildable; every run replaces both). Settings are in
`configs/model.yaml` → `combine`.

- Excess part: `y_excess_hat = Σ w_m · pred_m` over price, fundamental,
  valuation, events, news and `baseline_ticker_mean`. Market part:
  `y_spy_hat = a · pred_regime + b · pred_baseline_market_mean`.
  `y_total_hat = y_spy_hat + y_excess_hat`; `price_hat = base_close ·
  exp(y_total_hat)` (approximation: base_close is the raw close at base_day,
  y_total is a log return of the target week's average total-return index).
- Every weight ≥ 0 and the weights of a part sum to ≤ 1. The rest, `w_zero`,
  is the weight of the zero ("no change") forecast. Objective: MSE on the fit
  rows + `lambda · ||w − w_prior||²`, `w_prior` = equal weights summing to
  `prior_total`; scipy SLSQP, and a solver that does not converge is an error.
- Lag rule: a fit at grid date T uses only rows with `label_status` OK and
  `label_available_time <= grid_as_of(T)`, with the module predictions already
  stored for them (out of sample). The first fit is the first grid Friday with
  any OK module prediction; refits every `retrain_every_weeks`. Fewer than
  `min_weight_dates` label dates → `w_prior`, status PRIOR. Weights fit at T
  apply to grid dates T .. next fit.
- A module enters a fit only with OK predictions on ≥ `min_module_coverage` of
  the fit's training rows (label-OK rows with at least one OK prediction of
  the part). If an eligible module has no prediction for a row, its weight
  goes to `w_zero` for that row (no renormalization) and `weight_coverage`
  (share of the non-zero weight that was available) drops below 1.
- `combine.disabled_modules` (default `[regime]`): these modules are still
  trained by `train modules` and still shown by `report modules` and in the
  evaluation ablation, but `train combine` gives them weight 0 and does not fit
  them, so the spy part is `baseline_market_mean` plus `w_zero`. Why: the
  evaluation ablation showed that removing regime lowers y_total RMSE (90% CI
  excluding 0). This choice was made after looking at the evaluation window,
  so that window's results are slightly optimistic. Re-enable regime (set the
  list to `[]`) when more history exists.

`report combined [--phase window|warmup|all]` prints the `report modules`
table with the combined `y_excess_hat`, `y_spy_hat` and `y_total_hat` added
(module `combined`, scored on rows with status OK or PRIOR), the mean
`weight_coverage × integrity_score`, a weight history (one line per refit) and
the average weights in effect over the phase.

`python -m stockforecast train final` trains every module predictor, the
regime predictor and the two mean baselines on all rows with label OK and
`label_available_time <=` the latest stored SPY price time (same tiers,
minimums and parameters as the walk-forward folds), takes the latest combine
weights and saves `models/model_<YYYYMMDD_HHMMSS>/`: `predictors/*.joblib`,
`weights.json`, `features.json`, `info.json`, `residuals.json` (out-of-sample
`y_total` residual quantiles over window rows) and `model_card.md`. A folder is
never overwritten; `models/latest.json` points to the newest. After saving it
reloads the folder and checks that the last fold's rows re-predict identically.
`models list` and `models show ID|latest` print the folders and the card.

## Predict (`predict`)

```
python -m stockforecast predict TICKER [TICKER ...] [--model latest|ID]
    [--as-of latest-grid|YYYY-MM-DD] [--no-fetch] [--sector S --sector-etf ETF]
python -m stockforecast predict score
```

- **as_of**: `latest-grid` (default) is the most recent Friday whose
  `grid_as_of` (21:00 UTC) has passed; an explicit date must be such a Friday.
  base_day, base close and the target week (Monday-Friday week ending Friday
  as_of + horizon weeks) follow the dataset rules exactly.
- **Fresh data**: unless `--no-fetch`, the incremental fetchers run for the
  requested tickers (prices incl. SPY, QQQ and sector ETFs, EDGAR, news), then
  macro and fed, then `features score-news` for the tickers. A missing key or
  a failing source is reported and skipped; the freshness section shows what
  is stored.
- **Features**: the prediction row is assembled by the same code as the
  dataset (stored `feature_values` at exactly `grid_as_of(as_of)`, never
  filled; NaN goes to the predictors as in training). If any universe ticker
  (or the global row) lacks features at that as_of, or a stored row was
  computed before its own as_of, `features build` and `build-xs` run for that
  single as_of over the whole universe (same `FeatureService` code). The
  integrity score uses the core features of the model's dataset.
- **Outside the universe**: allowed only with `--sector` and `--sector-etf`;
  its features are computed in memory (not stored), its xs ranks are taken
  among the universe's stored values on that date plus itself, and the warning
  "outside the training universe: the model never saw this company" is printed.
- **Refusals**: a model whose predictors use a feature missing from the current
  registry; a ticker whose base close is not visible at as_of. A changed
  `configs/features.yaml` or `tickers.yaml` (hash vs the model's info.json)
  prints a warning.
- **Output** per ticker (terminal, plus `predictions/<UTC ts>_<TICKER>.md` and
  `.json`, git-ignored): header (model id and age, as_of, base_day, base close,
  target week), forecast (`y_total_hat`, `y_spy_hat`, `y_excess_hat`,
  `price_hat` as an approximation, 50/80/90% price intervals from the model's
  lagged residual-quantile rule with integrity scaling, each with its realized
  coverage from the model's evaluation), contributions (weight × prediction per
  module, `w_zero` per part), integrity (weight_coverage, integrity_score,
  share of features present per module, every missing model feature with its
  MISSING reason), data freshness, and a skill disclaimer from the evaluation
  verdict (always printed). For a grid date that is in the latest dataset it
  also compares with the saved model on the stored dataset row (identical
  expected), warns when that row was in the final model's training data
  (in-sample), and shows the walk-forward out-of-sample combined prediction.
- **prediction_log** (DuckDB, append-only; never rebuilt or deleted by any
  command): one row per (model_id, ticker, as_of) with base close, target
  week, `y_total_hat`, `price_hat`, price interval bounds, weight_coverage,
  integrity_score and outside_universe. Re-running `predict` for the same key
  adds nothing and prints the existing row.
- **`predict score`**: for logged predictions whose target week is over in the
  stored prices, the realized average raw close over the target week's SPY
  trading days (every day required), the error in percent, whether each price
  interval covered it, and totals (count, MAE %, coverage vs nominal) next to
  the no-change forecast (base close). Pending predictions are listed with
  the time they become scorable.

## Incremental feature builds

`features build` and `features build-xs` skip a stored (ticker, as_of) unless
it is affected. Each `feature_values` row stores `computed_at` and
`config_hash` (sha256 of configs/features.yaml). A row is recomputed when

- `late_data`: an input observation of the ticker, its sector ETF, or any
  global dataset (benchmarks, FRED/ALFRED, SPF; not `fred_meta`, which is
  metadata) has `fetched_at > computed_at` and `available_time <= as_of`
  (late-arriving history, newly fetched vintages);
- `sentiment`: a FinBERT score of a headline visible at the cutoff was written
  after `computed_at` (news module);
- `config`: configs/features.yaml changed (hash differs; rows written before
  hashes existed count as changed when the file was modified after their
  `computed_at`, otherwise they are adopted and stamped with the current hash).

A (ticker, as_of) with no stored row, or missing a selected module (a newly
added ticker or grid week), is `new`. xs rows of an as_of are recomputed when
any configured ticker's base row for it was computed after its xs rows
(`base_recomputed`), when the config changed, or when a ticker with xs rows
left the universe. `--full` recomputes everything; `--plan` prints the counts
only; every run prints `skipped`, `recomputed` (per reason) and `new`.

## Refresh (`refresh`)

```
python -m stockforecast refresh [--dry-run] [--skip-fetch] [--no-train] [--predict AAPL,NVDA]
```

Steps, each timed, stopping at the first failure:

1. `universe check` (any FAIL stops with the failing tickers and the hint to
   edit configs/tickers.yaml; nothing is edited automatically)
2. `fetch prices`, `edgar`, `macro`, `fed`, `news` (incremental)
3. `features score-news`, `features build`, `features build-xs` (incremental)
4. `dataset build`, `dataset leak-check` (any violation stops)
5. unless `--no-train`: `train modules --all`, `train combine`,
   `train final --no-promote` (a new dated folder)
6. `report eval --model <new model>`
7. promotion: models/latest.json moves to the new model only if steps 4-6
   succeeded; otherwise it stays on the previous model and the summary says why
8. `predict score`, then `predict TICKERS --no-fetch` for `--predict`

- `data/refresh.lock` (pid and start time) prevents concurrent refreshes; a
  lock whose pid is no longer running is reported and removed.
- Every run writes `logs/refresh_<UTC ts>.log` (full output) and `.json`
  (steps, durations, exit status, counts, previous/new/promoted model ids).
  The exit code is 0 only on full success.
- The summary shows new labeled weeks since the previous model, dataset and
  feature rows added, the new and previous model side by side (y_total and
  y_excess R² vs zero with CIs, IC mean, 90% interval coverage, w_zero), the
  prediction-log totals and the next scorable dates.
- `--dry-run` prints every step and what it would fetch (the fetchers'
  `--dry-run`) or rebuild (`features build --plan`, `build-xs --plan`) and
  changes nothing.
- `run_pipeline.sh [log_file] [refresh options]` is a thin wrapper that runs
  the refresh and tees the output to `pipeline_log_<local ts>.txt`.

## Model retention (`models prune`)

`python -m stockforecast models prune --keep N [--yes]` deletes the oldest
model folders beyond the newest N, never the one in models/latest.json and
never a model referenced by prediction_log rows that are not scored yet
(pending or unscorable). Without `--yes` it only lists what it would delete.
`refresh` never prunes.

## Weekly schedule (macOS)

```
bash scripts/install_weekly_refresh.sh [--dry-run]
bash scripts/uninstall_weekly_refresh.sh [--dry-run]
```

The installer writes `~/Library/LaunchAgents/com.stockforecast.refresh.plist`
(StartCalendarInterval: Saturday 10:00 local time; a run missed while the Mac
slept starts at wake) that runs `run_pipeline.sh`, with stdout/stderr in
`logs/launchd_refresh.out.log` and `.err.log`, and loads it with `launchctl
bootstrap`. Check it with `launchctl list | grep stockforecast`.
