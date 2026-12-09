1. NEVER fabricate, synthesize, interpolate, or impute data. If data cannot be fetched or does not exist for a date range, store an explicit record with status MISSING and a reason. Never fill gaps with made-up values. (A later "last known value as of date X" lookup is allowed only inside the as-of layer, and must always carry an age-in-days field.)
2. Point-in-time correctness: every stored fact keeps an `event_time` (period it describes) and an `available_time` (when the market could first know it). A model for date D may only read facts with available_time <= D. No lookahead, ever. Observations are never overwritten or deleted by fetchers; only the explicit maintenance command `purge-observations` may delete them, for schema-fix migrations.
3. Each module must be runnable and testable on its own through a CLI command, and must print or save human-inspectable output.
4. Prefer free data sources. Before using any paid API, paid data, or any LLM API call, STOP and ask me; explain why it is needed and the cost.
5. All network access goes through small client classes so tests can mock them. Default tests must not use the network; live-network tests go behind a `live` pytest marker.
6. Do not add dependencies without mentioning them in your final message.
7. Before finishing any task: run `ruff check .` and `pytest`; both must pass.
8. Final message of every task: what you changed, the exact commands to try it, and test results. Do not implement anything beyond the requested scope.
9. Code under `features/`, `train/`, `models/`, `evaluate/`, and `infer/` must access stored facts through the `asof` package. It must not call `Store.query_observations` or open DuckDB files directly.

Derived tables may be rebuilt; observations never.
