# stockforecast

Forecast the average price of US stocks 12 weeks ahead.

Install for development with `pip install -e ".[dev]"`. Run `python -m stockforecast version`, `python -m stockforecast config show`, or `python -m stockforecast window` to inspect the package, configuration, or weekly window.

See [AGENTS.md](AGENTS.md) for project rules.

SPF forecasts are stored with `event_time` set to the survey's true deadline
(the information cutoff) and `available_time` set to 23:59:59 UTC on the
Philadelphia Fed news release date. SEP series use the FRED observation year as
`event_time` (the projected year) and the ALFRED vintage release date as
`available_time`.

ALFRED vintages can be sparse: unchanged projections retain their earlier
release date. The future as-of layer must select the latest available vintage
separately for each observation (`event_time`) with `available_time` on or
before the as-of date.
