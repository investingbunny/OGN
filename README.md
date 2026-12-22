# OGN - NSE Market Data & Technical Analysis

NSE/macro downloads, zstd Parquet storage, Python loaders and technical/volatility/comparison reports.

## Quick Start

Python 3.10+; dependencies: [requirements.txt](requirements.txt). TA-Lib, trendln, stocktrends,
pandas-ta-classic and swingtrend are optional; py5paisa and pyotp are needed only for `--live`.
FII/DII flows need a free DalalOS key in `DALALOS_API_KEY`
([Pillar 1](#pillar-1-participant-positioning--institutional-flows)).

```powershell
pip install -r requirements.txt
python "OGN v2.0-download.py"               # NSE days plus stale macro series; --force for every series
python OGN.py                              # store summary
python Option-OGN.py WTI 250d               # PDF, latest 250 trading days
python Option-OGN.py List "<file>.parquet" 20 # PDF, latest 20 rows of any Parquet file
python diagnose_store.py --deep 10 --timing # read-only health/cost report
python bayesian-OGN.py NIFTY                # Bayesian next-day/weekly odds
python conformal-OGN.py NIFTY               # LightGBM median moves and 90% prediction ranges
python garch-OGN.py NIFTY                   # GJR-GARCH volatility and empirical move ranges
```

Bayesian forecasts: [daily routine](#daily-routine), [decision matrix](#decision-matrix),
[forecast page](#forecast-page-in-the-option-ogn-report) and [maintenance and tuning](#maintenance-and-tuning).
`python Option-OGN.py NIFTY` opens the forecasts with a [hybrid decision map](#hybrid-decision-map)
on page 2, followed by Bayesian direction on page 3, [conformal ranges](#conformal-forecasts)
on page 4 and [FHS-GARCH risk](#fhs-garch-forecasts) on page 5.

**Before downloading:** `MarketData_Parquet` must exist under
`C:\OGN-OneDrive\OneDrive\Github projects\OGN`. Missing store: exit code 1, no creation/download.
For a fresh install, create an empty folder first; NSE backfills from 2010. Never create a replacement
for an existing store that has not moved/synced.

Moving storage requires updating `DATA_ROOT` in [OGN.py](OGN.py),
[OGN v2.0-download.py](OGN%20v2.0-download.py), [parquet_cleanup.py](parquet_cleanup.py), and
`CHARTS_DIR` in [Option-OGN.py](Option-OGN.py). Scripts work from any directory; legacy `Datastore`
paths remain project-relative. The downloader prints its chosen path.

[diagnose_store.py](diagnose_store.py) reports sizes/shapes, daily rewrite cost, duplicates,
date-named columns, online-only files and sync conflicts. It never writes to the store or hydrates
online-only files; JSON and `--timing` rewrite copies go to the temp folder.

## Main Files

| File | Purpose |
|---|---|
| [OGN v2.0-download.py](OGN%20v2.0-download.py) | Downloads, incremental merges, deduplication and recovery. |
| [OGN.py](OGN.py) | Parquet loaders and store summary. |
| [Option-OGN.py](Option-OGN.py) | Timestamped PDF reports and Max Pain helpers. |
| [japan_macro.py](japan_macro.py) | Japan macro/carry-trade registry and downloads. |
| [schiller_macro.py](schiller_macro.py) | US-only Shiller/Multpl valuations. |
| [nifty_macro.py](nifty_macro.py) | Indian-only NIFTY valuations/CAPE estimate. |
| [macro_event_calendar.csv](macro_event_calendar.csv) | FOMC, US CPI and RBI policy dates for the Pillar 6 event calendar; extend yearly. |
| [option_overlay.py](option_overlay.py) | CE/PE IV selection, Black-76 and smile diagnostics. |
| [live_option_chain.py](live_option_chain.py) | 5paisa login and real-time option-chain snapshots for `--live`. |
| [diagnose_store.py](diagnose_store.py) | Read-only store diagnostics. |
| [models.py](models.py) | Estimator dispatch: `get_estimator(price_data, window, clean)`. |
| [bayesian-OGN.py](bayesian-OGN.py) | [Bayesian](#bayesian-forecasts) next-day/weekly up-odds, move ranges and walk-forward backtests. |
| [conformal-OGN.py](conformal-OGN.py) | [Conformal](#conformal-forecasts) next-day/weekly move ranges and walk-forward backtests. |
| [garch-OGN.py](garch-OGN.py) | [FHS-GARCH](#fhs-garch-forecasts) conditional volatility, empirical move ranges and walk-forward backtests. |
| [bayesian_inputs.csv](bayesian_inputs.csv) | Inputs shared by Bayesian and conformal forecasts; switch each on or off with `Enabled`. |

## Analysis CLI

```text
python Option-OGN.py [options] [symbol] [compare_symbol] [window] [output.pdf]
```

```powershell
python Option-OGN.py                       # PDF, all FnO
python Option-OGN.py RELIANCE               # any stored source
python Option-OGN.py WTI 250d               # last 250 trading days
python Option-OGN.py WTI 350d-25d           # 350 back to 25 back: 325 days, latest 25 excluded
python Option-OGN.py WTI Jan2026            # January 2026; ranges such as Jan2026-Mar2026 too
python Option-OGN.py WTI US02Y__US10Y 250d  # first-symbol analysis + ratio comparison
python Option-OGN.py WTI JP10Y --periods 120 # 120 aligned months
python Option-OGN.py output.pdf             # custom output base name
```

All reports are PDFs; no chart windows or image files are generated.

- **Window** (last argument): `Nd` = latest N trading days (observations at the analysed cadence);
  `Nd-Md` = N back to M back, excluding the latest M; `MonYYYY` or `MonYYYY-MonYYYY` = calendar
  months (`Jan` or `January`, any case). A bare number is rejected; `--periods N` equals `Nd`, use one.
  A window requires a symbol; shorter available history is used with a console notice.
- **One symbol + window:** technical, swing-trading, trendline and volatility pages use only the window. Nothing after
  its last day is used; indicators warm up on earlier history, option IV pages are as of that day.
  Trendlines keep their own bar cap, Renko its last 100 bricks, macro appendices their five-year view.
- **Two symbols + window:** only the comparison is limited, after alignment; primary pages keep
  defaults. Counts are aligned observations at the comparison cadence (months for monthly data).
- `NUM__DEN` computes a ratio in memory after aligning legs to the slower cadence; zero denominators
  are excluded. Exactly one `__` is allowed. `GLD_SLV` loads stored data; `GLD__SLV` computes it.
  Single-value sources become flat OHLC bars with zero volume; volume indicators are inert.
  Equity files keep one share-price row per date: EQ, else trade-for-trade BE/BZ, else SME SM/ST
  (`EQUITY_PRICE_SERIES`); block-deal (BL) and bond rows listed under the same symbol are dropped.

| Option | Meaning |
|---|---|
| `--estimator NAME` | Default `YangZhang`; alternatives below. |
| `--trend-bars N`, `--trend-distance N` | Positive lookback/pivot spacing; bars >= `2 * distance + 1`. |
| `--trend-prominence X` / `--trend-prominence-pct X` | Absolute price units / percent of window range; positive, mutually exclusive. |
| `--compare-frequency FREQ` | `auto` (slower source), `daily`, `weekly`, `monthly`, `quarterly`, `annual`. |
| `--compare-aggregation METHOD` | `auto` (series-specific), `mean`, `last`, `sum`; downsampled legs only. |

Comparison overrides require two symbols. Example:
`python Option-OGN.py WTI JP10Y 120d --compare-frequency quarterly --compare-aggregation last`.

Default PDF bases: `charts\FnO_Analysis.pdf`, `charts\WTI_Analysis.pdf`,
`charts\WTI_350d-25d_Analysis.pdf`, `charts\WTI_vs_US10Y_Jan2026_Analysis.pdf`.
Explicit comparison settings enter filenames. **Every PDF**, including custom names, gains
`_YYYYMMDD_HHMMSS` before `.pdf`; same-second collisions gain `_2`, preventing overwrites.
Reports referencing a live snapshot add `-live_data` immediately before `.pdf`, after the
timestamp/collision counter, including custom names. Ignored, unavailable or historical-window
live overlays do not add it; a snapshot with no outliers still counts when referenced on the page.
PDF metadata also records this provenance as `Keywords: live_data`.
The console prints each saved PDF's full path, including custom relative names.

Page order: technical/audit -> [hybrid decision map](#hybrid-decision-map)
-> [Bayesian forecast](#forecast-page-in-the-option-ogn-report)
-> [conformal forecast](#conformal-forecasts) -> [FHS-GARCH](#fhs-garch-forecasts)
-> candlesticks -> swing structure -> pivots -> formations -> max pain & PCR
-> trendlines -> volatility -> guide -> option IV by
expiry -> optional comparison -> one Schiller page, once per PDF: US Shiller and Indian NIFTY
valuations side by side ([US](#us-schiller-valuation) blue, [India](#india-schiller--nifty) green).
Series without a working source (`schiller_macro.SKIPPED_SERIES`, unconfigured Indian feeds) are named
in its footer, not drawn. The Japan appendix (3 pages) is commented out in `REPORT_SECTIONS`, so PDFs
skip it; uncomment it to append it once per PDF.
Macro panels show five years of cached data, source/definition/frequency/units/latest date and gaps.

In [Option-OGN.py](Option-OGN.py), comment `REPORT_SECTIONS` entries to disable sections:
`technical`, `hybrid`, `bayesian`, `conformal`, `garch`, `candlesticks`, `swing_structure`, `pivots`, `formations`, `max_pain`, `trendlines`,
`volatility`, `volatility_guide`, `option_overlay`, `comparison`,
`japan_macro`, `schiller`. `VOLATILITY_PANELS` controls individual panels.
Unavailable sections print a reason without removing other pages.

### List Parquet Rows

```powershell
python Option-OGN.py List "<path>\ABB.parquet"             # PDF, latest 10 rows
python Option-OGN.py List "<path>\ABB.parquet" 50           # PDF, latest 50 rows
python Option-OGN.py List "<path>\ABB.parquet" 5d           # every row on the latest 5 trading days
python Option-OGN.py List "<path>\NIFTY.parquet" 100d       # charts\NIFTY_100d_rows_<stamp>.pdf
python Option-OGN.py List "<path>\ABB.parquet" 50 abb.pdf   # custom PDF base name
```

Works on any Parquet file. A bare number counts rows; a [window](#analysis-cli) (`100d`, `350d-25d`,
`Jan2026`, `Jan2026-Mar2026`) takes every row on its trading days (distinct dates), so `5d` of an
option-chain file holds all its contracts. With a `Date` column (any case), rows are the newest dates (corrected as in
[Correct Dates](#correct-dates)); same-date rows keep file order and undated rows rank oldest. Without
usable dates, the last rows in file order are shown. All columns are printed, wrapped to the console
width; the first column is the row's 0-based file position. Only row groups holding those rows are read.
A header line counts corrected dates; rows dated after today trigger a warning.
The table is always saved as a timestamped PDF and its full path is printed.
Quote paths containing spaces.

### Correct Dates

Some stored F&O UDiFF rows have day and month swapped in `Date` and `Expiry` whenever the day is 12 or
less (trade date 2024-08-01 stored as 2024-01-08). Their NSE columns hold the true values, so every
loader, report page, comparison and `List` reads dates as follows; stored files are not modified:

| File format | `Date` | `Expiry` |
|---|---|---|
| F&O with NSE columns (e.g. `Derivatives\Processed\ABB.parquet`) | `BizDt` where valid, else stored `Date` | `FininstrmActlXpryDt` where valid, else stored `Expiry` |
| Without them (equity, legacy F&O rows, indices, macro) | Stored `Date` | Stored `Expiry` |

Loaded rows are re-sorted by the corrected `Date`. `corrected_dates(frame, column)` in [OGN.py](OGN.py)
applies the same rule to frames you read yourself.

## Python Loaders

```python
from OGN import (load_equity, load_futures, load_monthly_options, load_equity_panel,
                 load_index, load_macro, data_summary)

df = load_equity("RELIANCE", start="2024-01-01")
futures = load_futures("RELIANCE")         # all contracts
options = load_monthly_options("RELIANCE") # nearest month, puts
panel = load_equity_panel(["RELIANCE", "TCS", "INFY"], start="2024-01-01") # wide Close panel
nifty = load_index("NIFTY")
us10y = load_macro("US10Y")
gold_silver = load_macro("GLD_SLV")
```

Other loaders include `load_options` and `load_derivatives`; see [OGN.py](OGN.py).
`latest_parquet_rows(path, rows, window=None)` returns `(rows, total_rows, date_column)` for any Parquet
file; `parse_report_window('100d')` builds the window.

## Technical & Volatility Pages

Technical panels cover averages, MACD, RSI/ADX, Fibonacci, Bollinger/OBV, futures fair value,
Renko and an audit. Default view: one calendar year (`TECHNICAL_WINDOW_YEARS = 1`), unless a
single-symbol N overrides it. Full-history indicators remain warmed up. Consecutive price-bar
positions remove weekend/holiday/missing-price gaps; ticks label the first trading day per month.
Renko independently uses full history and shows 100 bricks.

| Audit row | Buy | Sell | Hold |
|---|---|---|---|
| 50/200 SMA, 9/21 EMA, 13/48 EMA, 5E/20S, MACD/Signal, Close/BB mid | First above second | First below second | Within `AUDIT_HOLD_ATR = 0.1` x ATR(20) |
| RSI 14 | >60 | <40 | 40-60 |
| Fib, last 60 bars | Above 61.8% | Below 38.2% | Between |
| Volume vs 1.2x average | Up-close surge | Down-close surge | No surge |

Buy/Sell/Hold are green/red/amber with a verdict. Missing inputs: Hold / *Not enough history*;
no latest volume: omit volume row. Trendlines use scipy pivots and numpy regression.

### Swing-Trading Pages

Four pages follow the technical and forecast pages, when shown. Each shows the last six calendar months (`SWING_WINDOW_MONTHS = 6`)
or a single-symbol window, is computed on all history up to the range end (nothing after it) and ends
with a *How to read this page* block: what is drawn, how to read it, and the current numbers.

| Page | Engine | Shows |
|---|---|---|
| Candlestick reversal setups | [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic) native patterns, no TA-Lib | Engulfing, hammer, morning/evening star, shooting star, piercing line; latest 10 signal days |
| Swing structure | [swingtrend](https://github.com/BennyThadikaran/SwingTrend) (GPLv3), fed bar by bar | Trend, breaks of structure (BOS), change-of-character (CoCh) reversal level, latest events |
| Confirmed pivots | SciPy `argrelextrema`, order 5 | Pivot highs/lows, nearest resistance/support, higher/lower high-low structure |
| Geometric formations | Confirmed pivots, ATR(14), SciPy `linregress` | Head and shoulders (and inverse), double tops/bottoms, ascending/descending/symmetrical triangles |

- **Follow-through:** the first later close above a bullish candle's high confirms it and below its low
  fails it (mirrored for bearish candles); until then, Pending.
- **Swing structure:** CoCh moves only after a pullback of `SWING_RETRACE_PCT = 5`%; a close beyond CoCh
  reverses the trend, beyond the latest swing point is a BOS. Sideways: no swing point for 20 sessions.
- **Pivots** need 5 sessions on each side, so the last 5 are unconfirmed and nothing repaints. Equal
  highs on one plateau count once; flat stretches have none.
- **Formations** scan the last pivots inside the window: shoulders within 1 ATR and the head 1 ATR beyond;
  twins within 0.75 ATR with a 1.5 ATR pullback between; a triangle side moving under 0.03 ATR a session
  is flat, and every triangle pivot must lie within 1 ATR of its side (`FORMATION_*`). Status compares
  the latest close with the neckline or sides; opposite formations can coexist.
- Flat single-value bars skip candlesticks; swing structure needs positive prices. A missing package or
  too little history prints a skip reason.

### Max Pain & PCR Page

Drawn when the symbol has stored options. "Latest options" are those of the last option date on or
before the range's last day (within a month), for the nearest unexpired expiry.

- **Max pain:** stacked call (blue) and put (red) pain per strike in Rs crore; pain = open interest x
  intrinsic value if the expiry settled at that strike. An arrow marks the minimum (max pain) and a
  dotted line the spot. Up to 41 strikes around max pain and spot are drawn; all strikes are used.
  - If an expiry settled within the range (up to 70 days back), the chart area splits: on top, that
    expiry's chain on the trading day before it, with that day's spot and the expiry-day close (dashed,
    % vs max pain); below, the latest options with their spot.
  - Otherwise, e.g. a short range without an expiry, the latest options fill the chart area.
- **PCR gauges** (latest options): put OI / call OI, first for all expiries together, then one gauge per
  expiry, nearest first (the max-pain expiry is marked; a single listed expiry gets one gauge). Right of
  the charts: one column for up to 3 gauges, then 2 columns (2x2, 2x3, 2x4); at most 8, so beyond 7
  expiries the nearest 7 are drawn and `All expiries` still covers every one. Needles show the put share
  of OI: green (calls) left, red (puts) right, PCR 1 upright; each gauge adds OI totals and volume PCR.

Computed with pandas/numpy (TA-Lib has no option-chain functions) and drawn with matplotlib.

### Volatility Analysis

| Estimator | Inputs | Meaning |
|---|---|---|
| [YangZhang](YangZhang.py) | OHLC | Default; overnight gaps/drift |
| [GarmanKlass](GarmanKlass.py) | OHLC | Efficient; assumes no drift |
| [Parkinson](Parkinson.py) | HL | Range-only |
| [RogersSatchell](RogersSatchell.py) | OHLC | Drift-independent |
| [HodgesTompkins](HodgesTompkins.py) | C | Bias-corrected close-to-close |
| [Raw](Raw.py) | C | Close-to-close standard deviation |
| [Skew](Skew.py) | C | Return skew, not volatility |
| [Kurtosis](Kurtosis.py) | C | Return kurtosis, not volatility |

Volatility: 252 observations/year, displayed in percent. Moments: plain numbers.
Flat bars make GarmanKlass/Parkinson/RogersSatchell zero; warnings suggest Raw/HodgesTompkins/YangZhang.

| Panel | Content |
|---|---|
| `cone` | Min/25th/mean/median/75th/max by window; latest realized value and monthly Smile MAD outlier IV (end-of-day, plus live with `--live`), with a High / Low table of those outliers |
| `box` | Per-window distributions |
| `rolling` | History with quantile bands |
| `histogram` | Distribution, normal fit, latest value |
| `summary` | Latest, percentile rank, median, range, sample count |

Above the upper cone band means rich relative to realized history. The guide explains enabled
graphs with this report's numbers; moments omit combined option-pricing interpretation.
Tune `VOLATILITY_WINDOWS = [3, 5, 10, 20, 30, 60, 90]`, `VOLATILITY_WINDOW = 30`,
`VOLATILITY_QUANTILES = [0.25, 0.75]`, `DEFAULT_ESTIMATOR = 'YangZhang'` in the script.

The cone and box plot share a logarithmic y-axis, so an extreme maximum (a crash, or an
unadjusted split) no longer flattens everything else: equal gaps are equal ratios. Its limits fit
every plotted line and option IV, padded by 8% of the decades spanned, and its percent ticks
thin out over wide ranges (10%, 20%, 50%, ...) and fill in narrow ones (10%, 15%, 20%, ...):
`LOG_TICK_STEPS` lists the step sets, and the one nearest `LOG_TICK_TARGET = 7` ticks is used.
Skew/Kurtosis and zero readings (range estimators on flat bars) stay linear;
`VOLATILITY_LOG_SCALE = False` restores linear axes.

## CE/PE Implied-Volatility Overlays

First symbol only; requires stored derivatives and enabled `volatility` + `option_overlay`.
Select five highest-volume calls/puts per expiry/date, plus qualifying smile outliers.
Green/red dots show annualized CE/PE IV with strike/expiry labels; black outlines mark outliers.
Outlier labels on both the cone and expiry charts also show the option's `Close` on that quote's
date, to two decimals (`N/A` for missing/invalid Close), not the underlying price or solver premium.
The cone shows only Smile MAD outliers from latest-underlying-date monthly quotes at remaining
weekday tenors, never stale quotes. With no outliers, the historical cone remains without option dots.
With outliers, a *High / Low* table beside the (narrowed) rolling chart lists up to `CONE_EXTREME_ROWS`
(5) plotted outliers above the 75th percentile, highest first, and below the 25th, lowest first, each
as `(strike, price, expiry, percentile)` in CE green / PE red. The price is `Close`, or `LTP` when live;
the percentile ranks the IV among realized volatility at the same tenor (`RV percentile`), and the
bands follow `VOLATILITY_QUANTILES`.
To restore the other nearby/top-volume strikes, uncomment `# plotted = latest` in
`_cone_option_points` in [Option-OGN.py](Option-OGN.py); the guide follows the same selection.
Expiry pages retain all selected strikes. Matching realized windows still use all eligible
monthly tenors when history permits, even when those strikes are hidden on the cone.

Expiry pages: next three monthly expiries (last listed per month), plus next five expiries of
any kind where weeklies exist; deduplicate overlap, use stored holiday-adjusted dates, exclude
expired/expiry-day contracts. Monthly/Weekly titles, CE/PE panels, latest-contract tables and
how-to-read lines accompany up to five dates/page; longer windows paginate.
Beside each page's narrowed table, an *IV smile* plots the latest date's selected strikes by strike:
each side's fitted smile, outlined and price-labelled Smile MAD outliers, and grey lines at the 25th
percentile, median and 75th percentile of realized volatility over the expiry's remaining sessions
(`VOLATILITY_QUANTILES`). With `--live`, the monthly expiries in the snapshot add diamonds on dashed smiles.
Counts: `OPTION_MONTHLY_EXPIRIES`, `OPTION_SERIES_EXPIRIES` in [option_overlay.py](option_overlay.py).

| Option | Default | Meaning |
|---|---|---|
| `--option-dates N` | `5` | Latest N underlying observation dates, not calendar days/nonempty snapshots |
| `--option-min-contracts N` | `10` | Minimum traded `Contracts`, not OI/turnover |
| `--option-outliers N` | `2` | Extra outliers per side/expiry/date: 0/1/2; 0 disables scoring |
| `--option-rate R` | `0.065` | Fixed continuously compounded annual decimal rate; 0.055 = 5.5% |
| `--option-iv-unit UNIT` | `percent` | Explicit `percent`/`decimal`, never magnitude-inferred |
| `--live` | off | Also overlay live Smile MAD outliers from a 5paisa snapshot on the cone; see below |

Example: `python Option-OGN.py BANKNIFTY --option-dates 10 --option-min-contracts 50`.
Moments, monthly/quarterly data, duplicate underlying dates and flat-bar range estimators exclude IV.
Missing derivatives/valid IV leave historical charts usable.

<details>
<summary>IV eligibility, pricing and outlier methodology</summary>

- Read all expiries through `load_derivatives`, without downloads/writes. Required columns:
  `Date`, `Expiry`, `Symbol`, `Option type`, `Strike Price`, `Contracts`. Finite positive strikes
  and minimum volume required; duplicate date/expiry/side/strike rows keep last, volume ties use
  ascending strike. Fewer qualifying quotes produce fewer dots.
- Valid `Implied Volatility` (preferred) / `IV` wins, even without a future/solver.
  Percent mode: `20`/`20%` = 20%; decimal mode: `0.20` = 20%, percent suffix rejected.
- Missing IV: vollib Black-76 using same ticker/date/expiry future (legacy and UDiFF `IDF/STF`).
  Both settlement prices, or both close if settlement is missing/nonpositive; never mixed bases.
  Bounds failures, ambiguous futures and solver failures are skipped; invalid settlement bounds
  never trigger a close-price retry.
- No listed same-expiry future: parity `F = K + exp(rT) * (C - P)`, median at three strikes with
  closest traded CE/PE prices. Settlement/close forwards remain separate; >10% spot deviation
  rejected. Label *Black-76 parity estimate*. Never substitute another expiry's future or escape
  ambiguous futures via parity. No reported IV/future/parity pair means unavailable IV.
- Black-76: ACT/365 calendar time, European-style assumptions. Realized: 252 observations/year,
  weekday tenors, not exchange holiday calendars. No inferred synchronous quotes, spreads,
  historical curves or intraday expiry time.
- Realized references use history through each option's date, its remaining tenor >=2 sessions,
  and >=30 valid estimator observations. Mean +/- SD is descriptive, not a confidence interval;
  `RV percentile` is the share of those readings at or below the IV; volume leaders can change daily.
  Tables show side, strike, contracts, IV,
  IV-minus-mean (percentage points), MAD score and selection reason; the realized mean is in the title.
- Per date/expiry/side, fit a Huber quadratic to centered/scaled log strike across >=12 distinct
  eligible strikes. Median-center residuals; normally adjusted MAD floor: 0.005 annualized IV
  (0.5 percentage points). Flag absolute score >=3.5, excluding two lowest/highest strikes.
  Add at most N largest-score extras; sparse/degenerate/nonconvergent fits add none.
- Smile-adjusted MAD avoids extreme-quote z-score inflation and raw-IQR/smile confusion.
  Volume screens do not check freshness/spreads. Outliers can be bad quotes/fits; IV-minus-realized
  can be normal risk premium, not mispricing/arbitrage evidence.

Synthetic pricing/layout fixtures and 14-22 October 2026 NSE bhavcopies validated holiday-adjusted
expiries, NIFTY-only weekly index contracts and monthly parity within 0.1% of matching futures.
No market-outlier claim is made.

</details>

### Live Smile MAD Outliers (`--live`)

`python Option-OGN.py NIFTY --live` adds, on each volatility cone, the Smile MAD outliers of a
real-time 5paisa option-chain snapshot, next to the stored end-of-day ones. PDFs referencing the
snapshot end in `-live_data.pdf`.

- **Setup:** `pip install py5paisa pyotp "requests>=2.34.2"`, then fill in the `FILL IN` placeholders at the top of
  [live_option_chain.py](live_option_chain.py): `APP_NAME`, `APP_SOURCE`, `USER_ID`, `PASSWORD`,
  `USER_KEY`, `ENCRYPTION_KEY` (Xstream dashboard), `CLIENT_CODE`, `PIN`, `TOTP_SECRET`. Each can
  instead be an environment variable `FIVEPAISA_<NAME>`, which wins and keeps secrets out of git.
  The quoted `FIVEPAISA_...` strings in the file are placeholders, not credentials. The script
  reads process environment variables; it does not automatically load a `.env` file.
  Missing values, unchanged placeholders or a failed TOTP login stop the run before any page is drawn;
  login happens once.
- **TOTP troubleshooting:** `FIVEPAISA_TOTP_SECRET` must be the authenticator setup key issued when
  enabling 5paisa TOTP: Base32 letters A-Z (case-insensitive) and digits 2-7, without spaces.
  Do not use the changing six-digit OTP, the name `FIVEPAISA_TOTP_SECRET`, or a full `otpauth://` URL.
  Enter the key locally and keep it out of source code, logs and shared diagnostics.
- **Dependency warnings:** a Requests compatibility warning is separate from a TOTP setup error.
  In the same virtual environment used to run the script, run
  `python -m pip install --upgrade "requests>=2.34.2"`, then `python -m pip check`.
  A successful `pip check` alone does not verify Requests' optional character-detector compatibility.
- **Snapshot:** the next three monthly expiries (`OPTION_MONTHLY_EXPIRIES`), one expiry list plus one
  chain request each, paced to 50 requests/minute (`REQUESTS_PER_MINUTE`). 5paisa quotes `Volume`/`OI`
  in units, so each expiry's lot size is their greatest common divisor and contracts = units / lot.
- **Saved:** every snapshot is kept, before pricing, as
  `charts\live_snapshots\<TICKER>_<YYYYMMDD_HHMMSS>.parquet` (fetch time, IST): the chain rows (expiry,
  strike, type, contracts, OI, LTP as `Close`, underlying, lot size) plus `Fetched` and `Priced At`.
  Nothing reads them yet; they build an intraday history for later study. A failed save only warns.
- **Pricing:** last-traded prices (`LTP`), Black-76 on put-call-parity forwards checked against 5paisa's
  underlying LTP (else the latest stored close), tenor ACT/365 from the snapshot to 15:30 IST on
  expiry day. Outside 09:15-15:30 IST on weekdays, prices count as the last weekday close.
  `--option-min-contracts`, `--option-outliers` and `--option-rate` apply; scoring is unchanged.
- **Page:** live outliers are diamonds labelled with LTP; stored ones stay circles labelled with Close.
  The cone title and a footer line stamp the snapshot; the guide adds a *Live option IV on the cone*
  block. A live tenor within one session of a cone window adds no window, keeping ticks legible.
  The snapshot's selected strikes also join each covered expiry page's IV smile as diamonds.
- **Limits:** a window ending before the latest stored day skips the live overlay (it would look past
  the window). A thin strike's LTP can be stale, so check its quote. py5paisa disables TLS certificate
  checks on its requests; this code resends no login fields and hides the SDK's request-token line.

## Statistical Comparison

Any two stored categories/ratios; comparisons append after the first symbol's primary pages.

| Inputs | Automatic grid |
|---|---|
| Daily + daily | Exact common dates, no resampling/filling |
| Daily + weekly | Friday-ending weeks; daily mean, latest native weekly value |
| Daily/weekly + monthly | Calendar months |
| Daily/monthly + quarterly | Calendar quarters |
| Monthly/quarterly + annual | Calendar years |

Stored `Frequency` wins; otherwise median spacing infers regular cadence and is reported.
Unsupported irregular cadence/upsampling is rejected. Timezone stripping preserves calendar dates;
month-start/end identify the same month, including weekends. Front-month futures are selected first.

Downsampling defaults (native values unchanged; overrides affect only faster legs):
- **Mean:** prices/yields/rates/indexes/ratios, including annualized GDP/housing starts.
- **Last:** `FEDASSETS`, `PAYEMS`, `JPXBYEN`, `JPFOREIGN`, `JPCOTSHORT`.
- **Sum:** `INTRADEBAL`, `JPCURRENT`, `USRETAIL`, `Volume`, `Deliverable Qty`, `Qty Short Sold`,
  `Traded Value`. Only additive flows should use sum, never annualized rates.

No filling; exclude open periods. Daily-to-slower needs 80% weekdays (`COMP_MIN_PERIOD_COVERAGE`);
weekly-to-slower needs 80% expected Friday weeks; monthly/quarterly-to-slower needs every component.
This is a coverage heuristic, not an exchange calendar. Slower-frequency gaps start new segments;
only the latest consecutive segment is used. Daily lags count common observations.
No window uses common history; a window takes the aligned periods inside it (its end is applied
before the latest segment is chosen), reporting shortfalls/exclusions.
At least 3 observations for descriptive plots, 60 (`COMP_MIN_OBS`) for inferential measures.
The Python API keeps the legacy name `days=`, taking window text (e.g. `'350d-25d'`) or a count.

| Measure | Method / Use |
|---|---|
| Cointegration | statsmodels, aligned levels; potential mean-reverting spread/pairs relationship |
| Granger | statsmodels, transformed changes, both directions; forecast lead/lag association |
| Cross-correlation | pandas, changes; positive lag = symbol1 leads symbol2 |
| DTW | dtaidistance, z-normalized levels; shape/regime similarity |
| Mutual information | scikit-learn k-NN/Kraskov, changes, bits; nonlinear feature dependence, near zero for independent series |

Changes are computed after alignment, independently: logs for positive prices/indexes, differences
for nonpositive levels, percentage-point differences for percent-unit series.
Cointegration requires ADF-consistent I(1): no level rejection at 5%, difference rejection.
Granger requires ADF stationarity rejection for both changes; max 10 lags (4 quarterly/2 annual),
sample-limited, Bonferroni-adjusted within each direction, not across pairs.
DTW uses a Sakoe-Chiba band, <=1,000 points and length-normalized distance; C extension or Python.
Below 60 observations, cointegration/Granger/MI are unavailable; levels/residuals/correlation/DTW remain descriptive.

Output: twin-axis levels; rebased-to-100 series (standardized for nonpositive levels); OLS residual
with mean +/- 2 SD (not automatically cointegrated); strongest-lag cross-correlation; color-coded
measure/definition/value/reading/note table. Console omits definitions but reports cadence,
aggregation, transformations, window and exclusions; explicit settings also enter filenames.

**Limits:** observation dates are not release timestamps (CPI reference month; CFTC Tuesday
positions normally released Friday). Delays, within-period conventions, close times and revisions
are not modeled; backtests need release timestamps/as-of vintages. Reports are diagnostic,
in-sample/exploratory: individual audit rows, IV estimates/outliers and statistical associations
do not establish executable prices, causation, profitability or trade signals.

## Data Categories & Updates

<details>
<summary>Storage directories, NSE layouts and migration safety</summary>

Processed path: `MarketData_Parquet\<directory>\Processed`; raw day prefixes:

| Category | Prefix | Directory |
|---|---|---|
| Equity | `cm` | `Equity` |
| Derivatives | `fo` | `Derivatives` |
| Indices | `idx` | `Indices` |
| Short Selling | `ss` | `ShortSelling` |
| Volatility | `vol` | `Volatility` |
| Market Activity | `ma` | `MarketActivity` |
| Price Band | `pb` | `PriceBand` |
| PE Ratio | `pe` | `PERatio` |
| Corporate Bonds | `cb` | `CorporateBonds` |
| Delivery Positions | `del` | `DeliveryPositions` |
| WDM Daily | `wdm` | `WDM` |
| Participant OI | `poi` | `ParticipantOI` |
| GIFT Nifty | `gift` | `GiftNifty` |
| Calendar | - | `Calendar` |
| Macro | - | `Macro` |

- Cash/F&O uses UDiFF from 1 January 2024 (legacy overlap through 5 July). Stored days are not
  re-fetched solely for layout changes. `load_derivatives()` normalizes:
  - `Underlying Price`: `UndrlygPric`, or legacy same-date cash **EQ** close on the same corporate-action basis.
    Legacy index mappings: NIFTY/MINIFTY -> NIFTY; BANKNIFTY; NIFTYNXT50 -> NIFTYNEXT50;
    NFTYMCAP50/NIFTYMID50 -> NIFTYMIDCAP50. Unstored indices retain missing spot.
    Cash close matched UDiFF spot within 0.02% in a July 2024 check.
  - `Lot Size`: `NewBrdLotQty`, unavailable in legacy. `IDF/STF/IDO/STO` -> `FUTIDX/FUTSTK/OPTIDX/OPTSTK`.
    `Value` becomes rupees; legacy lakh x 100,000.
- Per-symbol, strictly newer/type-compatible rows fast-append through pyarrow; overlap/late/type
  changes use pandas merge/deduplication, with identical results and append counts in logs.
  Completed temporary-file replacement protects raw/processed data from interruptions/transient locks.
- Sync copies are logged, never deleted/renamed: per symbol/filename day, UDiFF wins, otherwise
  original. Different report days never deduplicate each other's earlier-dated short sales;
  unused copies stay in `Raw`.
- Market Activity date headers become `Details`; its two-field layout retains summary/section lines,
  not wider tables. WDM uses real issue-list headers and stable `Debt_trd_sett`, `Debt_add`, `Debt_mat`.
  Previously skipped raw rows need re-download. Short Selling maps `Security Symbol` to `Symbol`, not `UNKNOWN`.
- Normal downloads automatically run one-time repairs: recover same-date/symbol rows in Equity/Price Band/Delivery/Market Activity/
  Short Selling/WDM; re-fetch pre-late-2015 indices missing NIFTY (~1,450 days, old names/2010-2011
  PR columns); rebuild date-named/unmapped Market Activity/WDM/Short Selling.
  Rebuild **only with all contributing raw files present/readable**, otherwise warn and preserve.
  First upgrade is slower; `MarketData_Parquet\.migrations.json` records completion; interruptions resume.

</details>

## Macro Data Sources

Normal downloads include all groups. Group-only switches avoid NSE:
`--japan-only`, `--schiller-only`, `--india-schiller-only`.

**Only stale series are downloaded.** Most sources publish once a day or less, so re-asking every run
finds nothing new; a series is downloaded only when a newer observation could exist and it was not
checked recently (rules below). Skipped series are listed as `Still fresh, not downloaded`. Each
refreshed series reports what really changed against the stored rows: `+N new` dates, `N revised`
values, `N relabelled` (same value, new details such as `Source` RBI becoming BIS), or `No change`;
an unchanged file is not rewritten, so OneDrive has nothing to sync. `--force` downloads every series
(e.g. `python "OGN v2.0-download.py" --force --japan-only`).

<details>
<summary>Tickers, source definitions, refresh rules and unavailable indicators</summary>

Schema: `Date, Symbol, Value, Series, Name, Unit, Source, Frequency, Description`.
Comment registry entries to skip: `FRED_SERIES`, World Bank, `YAHOO_SERIES`, `MACRO_RATIOS` in
[OGN v2.0-download.py](OGN%20v2.0-download.py); `JAPAN_SERIES`, `SCHILLER_SERIES`, `NIFTY_SERIES`
in their modules, shared by downloads/reports.

Normally backfill 50 years (`MACRO_MAX_HISTORY_YEARS`); Yahoo uses max history, US valuations longer.
Revision overlaps: daily 10 days, monthly/quarterly FRED 400 days, annual World Bank five years.
Merge on Date/newest row, sort, atomic write; normalize FRED `DATE`/`observation_date`, Yahoo
`Close`/`Adj Close`, thousands separators, timezone/calendar dates and float values.

Freshness (`_macro_is_fresh`): `Macro\Processed\.last_checked.json` records when each series' source
last answered (with or without new rows); delete it, or use `--force`, to check everything. A series
is downloaded when it has no stored rows or record, when its last check is 7 days old (revisions,
`MACRO_REVISION_RECHECK_DAYS`), or when a newer observation may exist:

| Frequency | Newer observation may exist | Then checked at most every |
|---|---|---|
| Daily | The newest day was fetched before 6 AM IST the next day (a session still trading, e.g. Yahoo's partial bar, which every run then fetches again), or the next weekday has begun | 6 hours |
| Weekly | A week after the newest observation | 1 day |
| Monthly, quarterly, annual | The next period has ended. A date on the 1st (FRED, World Bank, Shiller) starts its period, so after November 2026 the next value is due from 1 January 2027; a period-end date (BIS quarterly) ends it | 1 day (monthly), 3 days (quarterly), 7 days (annual) |

`MACRO_RECHECK_HOURS` holds the intervals. From three periods (and 30 days) past its due date, a series
such as the discontinued `INCPI` or `INPOLRATE` gets only the weekly revision check. FRED's daily and
weekly series carry no `Frequency`, so their date spacing decides. The three Shiller workbook series
share one download, FBIL series one per product. Latest-day sources are read on every run, because a
day they have moved past cannot be downloaded later: the CCIL yield, RBI's home-page rate (a rate
announced later in the day replaces the earlier stamp) and the GIFT Nifty quote. NSE holidays, the
event table, ratios, breadth and NIFTY valuations (computed from stored data) also run every time.
FII/DII ([Pillar 1](#pillar-1-participant-positioning--institutional-flows)) and the per-day NSE
reports, such as GIFT Nifty's full-day file published at 2:45 AM IST
([Pillar 3](#pillar-3-global-equity--overnight-spillover)), follow their own publication rules.

### Core Series

| Symbol | Source ID | Definition / Unit |
|---|---|---|
| `US02Y` | FRED `DGS2` | US 2-year Treasury constant-maturity yield, % |
| `US10Y` | FRED `DGS10` | US 10-year Treasury constant-maturity yield, % |
| `US03M` | FRED `DTB3` | US 3-month Treasury bill secondary-market rate, % |
| `GVZ` | FRED `GVZCLS` | CBOE Gold ETF Volatility Index |
| `USCORPOAS` | FRED `BAMLC0A0CM` | ICE BofA US Corporate Index OAS, % |
| `USHYOAS` | FRED `BAMLH0A0HYM2` | ICE BofA US High Yield Index OAS, % |
| `USDJPY` | FRED `DEXJPUS` | JPY per USD |
| `USDINR` | FRED `DEXINUS` | INR per USD |
| `EURUSD` | FRED `DEXUSEU` | USD per EUR |
| `FEDTARU` | FRED `DFEDTARU` | Fed target upper limit, % |
| `T10Y2Y` | FRED `T10Y2Y` | 10-year minus 2-year spread, % |
| `T10YIE` | FRED `T10YIE` | 10-year breakeven inflation, % |
| `FEDASSETS` | FRED `WALCL` | Fed assets, USD million |
| `WTI` | FRED `DCOILWTICO` | WTI crude, USD/barrel |
| `STLFSI` | FRED `STLFSI4` | St. Louis Fed Financial Stress Index |
| `GLD` | Yahoo `GLD` | SPDR Gold Shares ETF, USD |
| `SLV` | Yahoo `SLV` | iShares Silver Trust ETF, USD |
| `GLD_SLV` | `GLD / SLV` | Stored ETF price ratio on overlapping dates |

OAS = option-adjusted spread. ICE FRED feeds expose rolling three-year history from April 2026
due to licensing; older local history remains. Add ratios as `(symbol, numerator, denominator, name)`.

### Japan Macro & Carry Trade

Example: `python "OGN v2.0-download.py" --japan-only`; `python Option-OGN.py JPUSDJPY`.
Three appendix groups: funding/carry; growth/inflation/wages; positioning/capital flows.
`JPUSDJPY` leaves FRED `USDJPY` unchanged.

| Ticker | Source ID | Frequency | Definition / Unit |
|---|---|---|---|
| `JPUSDJPY` | Yahoo `USDJPY=X` | Daily | JPY per USD; decline = yen appreciation, not streaming |
| `JP10Y` | FRED/OECD `IRLTLT01JPM156N` | Monthly | Japanese 10-year government yield, %, not real-time |
| `JPPOLRATE` | BIS `WS_CBPOL/D.JP` | Daily | BOJ policy rate, %; historical regimes/gaps |
| `JPCOTSHORT` | CFTC `6dca-aqww`, `097741` | Weekly | CME yen futures-only noncommercial shorts minus longs, contracts; positive = net short |
| `JPLEADING` | ESRI CI Leading | Monthly | Composite leading index, 2020=100; not OECD CLI/diffusion |
| `JPTOKYOCORE` | Dashboard `0703010601010030010`, `13100` | Monthly | Tokyo ku-area CPI ex-fresh-food YoY %, includes energy |
| `JPCORECPI` | Dashboard `0703010601010030010`, `00000` | Monthly | National CPI ex-fresh-food YoY %; BOJ 2% target formally all-items |
| `JPWAGES` | Dashboard `0302020000000030000`, `00000` | Monthly | Nominal total cash earnings YoY %, bonuses/overtime included; preliminary possible |
| `JPCURRENT` | MOF `6s-1-4` | Monthly | Unadjusted current account, JPY billion, converted from 100 million yen |
| `JPXBYEN` | BIS `WS_LBS_D_PUB/Q.S.C.G.JPY.A.5J.A.5A.A.5J.N` | Quarterly | All-bank cross-border yen loans/deposits, USD million; not carry size |
| `JPFOREIGN` | BIS `WS_CBS_PUB/Q.S.JP.4R.F.C.A.A.TO1.A.5J` | Quarterly | Japanese banks' consolidated foreign claims, immediate-counterparty, USD million; includes non-loans, excludes domestic |

Unavailable exact indicators remain gaps, never substitute/fake histories:

| Ticker | Required indicator / Limitation |
|---|---|
| `JPTANKAN` | BOJ large manufacturers' actual business-conditions DI, quarterly; access unavailable at verification, adapter unconfigured |
| `JPPMI` | S&P Global/au Jibun Bank Japan Composite Output PMI, monthly; no verified public history, provider access needed |
| `JPCOTINDEX` | MacroMicro JPY positioning COT index, weekly; no verified feed/normalization, not `JPCOTSHORT` |
| `JPJPYIV` | USD/JPY one-month ATM IV, daily annualized %; no verified history, realized not substituted |
| `JPCARRY` | Carry-to-risk; needs same-date Fed/BOJ rates and `JPJPYIV` |

`JPCARRY = (FEDTARU - JPPOLRATE) / JPJPYIV`, annualized % throughout, not MacroMicro replication.
No filling; exclude nonpositive/nonfinite IV, recompute full-overlap revisions. Japan-only uses
stored `FEDTARU`; normal download refreshes it first.
Yahoo overlap 10 days, regular sources 400 days, BIS banking five years; ESRI/MOF/CPI full history.
Failures preserve files. CPI uses official 2025-base published YoY, never cross-base calculations;
Dashboard may lag Tokyo preliminary releases. BIS exposures include non-carry business.

References: [CFTC](https://publicreporting.cftc.gov/), [BIS](https://data.bis.org/),
[ESRI](https://www.esri.cao.go.jp/en/stat/di/di-e.html),
[MOF](https://www.mof.go.jp/english/policy/international_policy/reference/balance_of_payments/ebpnet.htm),
[Dashboard API](https://dashboard.e-stat.go.jp/en/static/api).
API use does not imply Government of Japan guarantees. ESRI XLSX requires openpyxl>=3.1.

### US Schiller Valuation

**US Schiller** means Robert **Shiller**, S&P DJI/Multpl; no Indian inputs.
Example: `python "OGN v2.0-download.py" --schiller-only`;
`python Option-OGN.py WTI SCHCAPE --periods 120`. Reports show the working series on the
[Schiller page](#analysis-cli) beside the Indian ones.

| Ticker | Metric / Source | Frequency | History |
|---|---|---|---|
| `SCHCAPE` | Conventional PE10 / Shiller CAPE | Monthly | Jan 1881 onward |
| `SCHREAL` | Published real US composite price | Monthly | Jan 1871 onward |
| `SCHEARN` | Nominal trailing annual earnings / workbook E | Monthly, interpolated | Jan 1871 onward |
| `SCHEPS` | Single-quarter as-reported S&P 500 EPS / S&P DJI | Quarterly | Skipped: official XLS HTTP 403, parser unconfigured |
| `SCHPE` | Trailing P/E / Multpl | Monthly | Skipped: multpl.com refuses connections; Jan 1871 onward when it worked |
| `SCHEY` | Earnings yield %, Multpl | Monthly | Skipped, as `SCHPE`; Jan 1871 onward |
| `SCHPS` | S&P 500 price/sales / Multpl | Quarterly | Skipped, as `SCHPE`; Dec 2000 onward, estimates included |
| `SCHPB` | S&P 500 price/book / Multpl | Quarterly | Skipped, as `SCHPE`; Dec 1999 onward, estimates included |
| `SCHBV` | Book value per index share / Multpl | Quarterly | Skipped, as `SCHPE`; Dec 1999 onward |

`SKIPPED_SERIES` in [schiller_macro.py](schiller_macro.py) lists the skipped tickers (sources checked
December 2026): downloads never request them, reports leave them out, stored files stay untouched.
Delete a ticker there to try its source again.

[Shiller's](https://shillerdata.com/) `ie_data.xls` composite is not the modern S&P 500 throughout
the 1800s. Conventional CAPE != total-return CAPE; real price != total-return index; annual earnings
!= quarterly EPS. Current prices/CPI can be preliminary/estimated; XLS needs xlrd>=2.0.1.

Multpl historical [P/E](https://www.multpl.com/s-p-500-pe-ratio/table/by-month),
[earnings yield](https://www.multpl.com/s-p-500-earnings-yield/table/by-month),
[P/S](https://www.multpl.com/s-p-500-price-to-sales/table/by-quarter),
[P/B](https://www.multpl.com/s-p-500-price-to-book/table/by-quarter),
[book value](https://www.multpl.com/s-p-500-book-value/table/by-quarter):
exclude live-date quotes, mark estimates in `Description`; no GuruFocus/paid-export bypass.
Keep full history, not the 50-year cap. Multpl overlap: 400 days; Shiller workbook: once/group,
fully revalidated, rewritten only when a value changes. Rewrite all real-price history together to
avoid mixed CPI bases; reject truncated stored coverage. HTTP/rate-limit/parse retries preserve files
and independent sources.

### India Schiller / NIFTY

Indian inputs only: no US inputs, Sensex or company-average substitutes.
`python "OGN v2.0-download.py" --india-schiller-only` refreshes `INCPI` (when stale) and computes from
existing `MarketData_Parquet\Indices\Processed\NIFTY.parquet`; no NSE session/backfill.
Full downloads run this group after NSE index merge. Reports show the tickers with a source on the
[Schiller page](#analysis-cli) beside the US ones; `INIIMCAPE`, `INRBICPI`, `INRBIWPI` and `NIFTYPS`
are named in its footer.

| Ticker | Metric / Availability |
|---|---|
| `INIIMCAPE` | Published IIM Ahmedabad India CAPE; dataset/universe/frequency/claimed 2004-present coverage unverified, not filled with estimate |
| `NIFTYCAPE` | Additional Indian NIFTY/CPI-based CAPE estimate, 120 complete months; not official NSE/IIM |
| `NIFTYPE` | Published NIFTY 50 P/E, last closed-month observation |
| `NIFTYPB` | Published NIFTY 50 P/B, monthly |
| `NIFTYEPS` | Same-date `Close / PE`, implied trailing earnings, not audited quarterly EPS |
| `NIFTYDY` | Published NIFTY 50 dividend yield %, monthly |
| `NIFTYEY` | `100 / PE` percent; P/E 20 -> 5%, not 0.05% |
| `INRBICPI` | RBI DBIE CPI Combined; export adapter unverified, not relabeled OECD/US |
| `INRBIWPI` | RBI DBIE all-commodities WPI; adapter unverified, never spliced into CPI |
| `NIFTYPS` | Aggregate historical NIFTY 50 P/S, BSE/Trendlyne/Screener; unverified, no company/Sensex substitute |
| `INCPI` | OECD/FRED Indian all-items CPI, 2015=100, ends March 2025; estimate deflator, not RBI DBIE |

For matching NIFTY price `P_t`, P/E `PE_t`, Indian CPI `C_t`:
`E_t = P_t / PE_t`; `NIFTYCAPE_t = (P_t / C_t) / mean(E_s / C_s for s = t-119, ..., t)`.
Last closed-month observations require 80% weekday coverage, all 120 calendar months,
valid positive inputs/consistent CPI bases; no filling, provenance rejects US CPI.
NSE earnings-methodology/composition changes limit comparability, without silent adjustments.
Recompute revisions/deduplicate; missing inputs write no fabricated/empty histories.
Discontinued CPI caps CAPE at March 2025 even with newer prices.

Portals: [IIM](https://www.iima.ac.in/),
[NSE](https://www.niftyindices.com/reports/historical-data),
[RBI DBIE](https://data.rbi.org.in/#/dbie/dataquery_enhanced), [BSE](https://www.bseindia.com/).
1999/2004-present are expectations, not guaranteed coverage; NSE backfills from 2010.
No unverified IIM/RBI/index-P/S export is claimed.

</details>

## Market-Regime Pillars

Normal downloads refresh six pillars of regime inputs; existing series that already covered a pillar
were left as they are. Pillar FRED/Yahoo entries sit under pillar headings in `FRED_SERIES` and
`YAHOO_SERIES`; the rest are `FBIL_SERIES`, `BIS_SERIES`, `SECTOR_RATIOS`, `BREADTH_SERIES` and
the `poi`/`gift` categories. Comment out an entry to skip it. Macro-schema symbols load with
`OGN.load_macro(symbol)` and chart like other Macro symbols; the rest load with
`load_participant_oi`, `load_gift_nifty`, `load_gift_nifty_quotes` and `load_calendar`.

<details>
<summary>Sources, history and limits per pillar</summary>

**Latest-day sources** (`IN10Y`, GIFT Nifty quotes, NSE holidays) store what the source
shows when the downloader runs: their history starts with your first run, and a day no run sees
stays missing. A stored file of theirs that cannot be read (e.g. an online-only file that fails to
download) is left untouched and reported, never rebuilt from the latest day alone. The first normal
run backfills about 3,700 participant-OI days and 870 GIFT Nifty days, and reads every stored Equity
raw day once for breadth (online-only files download once).

### Pillar 1: Participant Positioning & Institutional Flows

| Data | Stored as | Source / history |
|---|---|---|
| F&O participant-wise open interest, contracts | `ParticipantOI\Processed\` `Client`, `DII`, `FII`, `Pro`, `TOTAL` | NSE archive `fao_participant_oi_DDMMYYYY.csv`, 2 Jan 2012 onward |
| FII/FPI and DII cash activity, Rs crore | `FIIBUY`, `FIISELL`, `FIINET`, `DIIBUY`, `DIISELL`, `DIINET` | [DalalOS](https://dalalos.in/guides/fii-dii-data-download) `/v1/market-fii-dii-flow`: NSE's provisional daily release, FII from 4 Apr 2006, DII from 16 Apr 2007 |

Open interest: long/short index and stock futures, index and stock call/put options, totals. A file
titled with another date is not stored.

FII/DII needs a free DalalOS API key from [dalalos.in/dashboard/keys](https://dalalos.in/dashboard/keys)
in the `DALALOS_API_KEY` environment variable. Run `setx DALALOS_API_KEY "isk_live_..."` once, then
open a new terminal, or restart VS Code if you run from its terminal. Without a key the step is
skipped with a message. The flows are for your own analysis; DalalOS does not allow republishing them.

- **Credits:** every call costs one credit, even when it returns no rows; the free plan has 50 a month.
  The first run backfills in 21 calls of up to 366 days each. After that a run makes at most one call,
  and none while the newest trading day is stored (`no DalalOS call made (0 credits)`): a trading
  day's figures are fetched from 21:00 IST that day. Weekends and the NSE capital-market holidays in
  `Calendar\Processed\NSE_HOLIDAYS.parquet` ([Pillar 6](#pillar-6-calendar-events--breadth)) are not
  trading days, so they never cost a call. A call can still find nothing new if DalalOS posts after
  21:00, or NSE closes on a day missing from that list; the next call then waits
  `FIIDII_RETRY_HOURS` (2 hours), so reruns in between cost nothing (`no call before ... (0 credits)`).
  `--force` asks again at once.
- **Interrupted runs:** if the month's credits run out (HTTP 402) or a call fails, what was fetched is
  kept and the next run carries on without gaps. Each later call also re-reads the previous 10 days,
  which picks up revisions.
- **Rows:** `Source` is `DalalOS (NSE)` from 7 July 2026 and `DalalOS (Moneycontrol)` before. Weekend
  special sessions such as Budget day and Muhurat trading are kept. A day whose net is not buy minus
  sell, such as DII on 28 May 2007, is left out and reported. DalalOS's rows replace the latest-day
  rows the earlier NSE download stored; 11 Dec 2026 matched NSE exactly.
- **Rebuilding:** an unreadable FII/DII file stops the step without spending credits. Deleting any of
  the six files makes the next run download the whole history again (about 21 credits).

### Pillar 2: Currency & Domestic Liquidity

| Symbol | Source | Frequency / history |
|---|---|---|
| `USDINR` (existing) | FRED `DEXINUS`, New York noon rate | Daily, updated weekly |
| `USDINRSPOT` | Yahoo `INR=X` | Daily, 2003 onward |
| `USDINRREF` | FBIL USD/INR reference rate | Daily, July 2018 onward |
| `DXY` | Yahoo `DX-Y.NYB`, ICE US Dollar Index | Daily, 1971 onward |
| `INMIBOR` | FBIL overnight MIBOR | Daily, July 2015 onward |
| `INTBILL3M`, `INTBILL6M`, `INTBILL12M` | FBIL Treasury Bill benchmark yields | Daily, August 2017 onward |
| `INREPO` | BIS `WS_CBPOL/D.IN`, RBI policy repo rate; days BIS has not published carry the rate on RBI's home page that day (`Source` RBI) | Daily; BIS lags RBI by weeks |
| `IN10Y` | CCIL tenor-wise indicative yields, 9Y-10Y central G-Sec | Latest day only; benchmark bond in `Description` |
| `IN10YM` | FRED/OECD `INDIRLTLT01STM` | Monthly, December 2011 onward |

FBIL's public API ran a week behind at verification (on 11 Dec 2026 its latest day was 4 Dec); the
10-day refresh overlap picks each day up once FBIL releases it. RBI DBIE offers no machine-readable
feed this pipeline can use, so BIS supplies the repo-rate history; BIS replaces each RBI-stamped day
once it publishes it, and its refresh restarts from its own latest day. `INPOLRATE` (IMF) ended July 2022.

### Pillar 3: Global Equity & Overnight Spillover

| Symbol / file | Source |
|---|---|
| `SPX`, `NASDAQ`, `NDX`, `RUT` | Yahoo `^GSPC`, `^IXIC`, `^NDX`, `^RUT` |
| `ESFUT`, `NQFUT` | Yahoo `ES=F`, `NQ=F`, continuous front month (rolls cause small jumps) |
| `NIKKEI`, `HANGSENG`, `KOSPI` | Yahoo `^N225`, `^HSI`, `^KS11` |
| `INDIAVIX`, `VIX` | Yahoo `^INDIAVIX`, `^VIX` |
| `GiftNifty\Processed\GIFTNIFTY.parquet` | NSE IX `G_T1_Bhavcopy_FO_DDMMYY.CSV`: full trading day; close and settlement at 2:45 AM IST next day |
| `GiftNifty\Processed\GIFTNIFTY_S1.parquet` | NSE IX `G_T_Bhavcopy_FO_DDMMYY.CSV`: session 1 only, 6:30 AM-3:40 PM IST |
| `GiftNifty\Live\GIFTNIFTY_QUOTES.parquet` | NSE `api/marketStatus` GIFT Nifty quote, one row per quote time (IST) |

Yahoo dates are each exchange's local trading date; a partial current-day bar is replaced by later
runs. GIFT Nifty history starts 3 July 2023, one row per contract expiry; untraded contracts show zero
open/high/low and no close; `Value` is US dollars. A day with only the session-1 file is retried for
`GIFTNIFTY_PUBLISH_GRACE_DAYS` (4) days before session 1 is stored alone. Avoid look-ahead: a date's
`GIFTNIFTY` close comes after that date's NSE close, so it cues the next NSE session. Live quotes sit
outside `Processed` so `parquet_cleanup.py` keeps every quote of a day. 5paisa, the `--live` broker,
has no NSE IX feed, so the NSE-published quote is used.

### Pillar 4: Commodities

| Symbol | Source |
|---|---|
| `WTI` (existing) | FRED `DCOILWTICO` |
| `BRENT` | FRED `DCOILBRENTEU`, daily, 1987 onward |
| `COPPER` | FRED `PCOPPUSDM`, IMF monthly average, USD per metric ton, 1992 onward |
| `BRENTFUT`, `WTIFUT`, `GOLDFUT`, `COPPERFUT` | Yahoo `BZ=F`, `CL=F`, `GC=F`, `HG=F`, continuous front month |

MCX broker feeds are not added.

### Pillar 5: Global Rates & Credit Stress

Already downloaded, nothing added: `US10Y` (`DGS10`), `US02Y` (`DGS2`), `T10Y2Y`, `USHYOAS`
(`BAMLH0A0HYM2`).

### Pillar 6: Calendar, Events & Breadth

| Data | Stored as | Source |
|---|---|---|
| NSE trading holidays | `Calendar\Processed\NSE_HOLIDAYS.parquet`, `Symbol` = segment (CM, FO, ...) | NSE `api/holiday-master?type=trading`, current year only |
| FOMC, US CPI and RBI policy dates | `Calendar\Processed\MACRO_EVENTS.parquet`, `Symbol` = event | [macro_event_calendar.csv](macro_event_calendar.csv), maintained by hand |
| Advances, declines, unchanged, A/D ratio | `NSEADV`, `NSEDEC`, `NSEUNCH`, `NSEADR` | Stored Equity bhavcopy days: `EQ` rows, Close vs Prev Close |
| NIFTY IT | `NIFTYIT` | Yahoo `^CNXIT`, 2007 onward (NSE index files keep five broad indices) |
| Sector ratios | `BANKNIFTY_NIFTY`, `NIFTYIT_NIFTY` | Closes from `Indices\Processed` and `NIFTYIT` |

- Expiry dates for days-to-expiry are already in the Derivatives `Expiry` column; nothing new is downloaded.
- Each holiday refresh replaces the segment-years NSE lists, so a cancelled holiday disappears.
- `EQ` also lists ETFs. Changing `BREADTH_SERIES` requires deleting `NSEADV`, `NSEDEC`, `NSEUNCH` and `NSEADR` so they are recounted.
- Event `Date` is the announcement date in the institution's time zone. FOMC statements and CPI releases land after NSE's close and so affect the next session; RBI decisions usually land during NSE hours.
- Event coverage: FOMC from 2010 to the Fed's tentative January 2028 meeting, including unscheduled statements. The October 2027 strategy meeting is excluded because it makes no decision.
- US CPI covers January 2010 to the December 2027 release. BLS cancelled the October 2025 CPI, so it has no row.
- RBI: `RBI_POLICY` covers pre-MPC reviews from January 2010, including unscheduled repo/CRR moves and the 2013 MSF/LAF actions. `RBI_MPC` covers every MPC resolution from October 2016, including off-cycle ones, up to the scheduled 5 February 2027 meeting. RBI's FY2027-28 calendar was not yet published.
- Each row's `Source` is the official page its date was checked against.
- Columns: `Date,Event,Country,Description,Source`; `Event` is `FOMC`, `US_CPI`, `RBI_MPC` or `RBI_POLICY` (pre-MPC).
- A run warns when `FOMC`, `US_CPI` or `RBI_MPC` dates end within 60 days; add newly published schedules then.

</details>

## Bayesian Forecasts

[bayesian-OGN.py](bayesian-OGN.py) estimates the odds that an index or stock (from `Indices\Processed`
or `Equity\Processed`) closes up next session and by its weekly block end. Each comes with a 90% credible
interval and a 90% range for the move. These are research estimates, not investment advice.

### Daily routine

Each trading day, between GIFT Nifty's 2:45 AM close and the 9:15 AM IST open:

```powershell
cd C:\Personal\OGN                # the scripts folder
python "OGN v2.0-download.py"     # 1. bring MarketData_Parquet up to date
python Option-OGN.py NIFTY        # 2. PDF: decision map on page 2, three model details on pages 3-5
python Option-OGN.py RELIANCE     # 3. optional: one report per extra ticker
```

Step 2 updates all three models on one data snapshot and logs their forecasts just like the standalone
commands. The first report trains them automatically; reading the option chain for the first time can
take a few minutes. Running a standalone command again prints its card without retraining on
unchanged data. `--live` adds live option IV to the report, not to the forecasts.

Nothing is copied or edited day to day. An evening run gives a preview, but inputs marked `*` can still
change, so rerun both commands in the morning. The logs are `Bayesian\forecasts.csv`,
`Conformal\forecasts.csv` and `GARCH\forecasts.csv` under `MarketData_Parquet`.

### Hybrid decision map

**Page 2** reads the three forecasts from the same run. It is a decision rule, not a fourth fit,
a blended probability or a new 90% interval. Read each horizon separately: **A** includes the
opening gap, **B** starts at the next open, and **Weekly** ends at expiry or the week's last session.
With one session left, Weekly shares A's row. The week is not a fixed five-day forecast.

| Read from left to right | What it decides |
|---|---|
| Bayesian probability and blue whisker | The dot is the chance of an up close. The 90% credible interval must pass the existing `GREEN` or `RED` rule below. A `GRAY` result means **No edge**, even if all three range midpoints agree. |
| Conformal median (teal diamond) | A positive median confirms `GREEN` (**Up bias**); a negative one confirms `RED` (**Down bias**). An opposing sign means **Conflict**. A zero median means **No edge**. |
| FHS-GARCH range (purple) | The risk reference, not a direction vote. `CQR width 1.30x` means the conformal band is 30% wider. The pale outer span runs from the lowest lower bound to the highest upper bound across all three models. It has no coverage guarantee. |

An unavailable range makes that row **Incomplete**. A historical or provisional banner means
refresh the data before using the reading. Disable `hybrid` to keep just the detail pages.
Disabling an engine skips the map rather than training that engine behind the scenes.

### Decision matrix

| The Bayesian card (or page 3) shows | Meaning | Decision |
|---|---|---|
| `Warning: the store's last session (…) is older than …` | The data store is behind | Run the downloader, then the forecast again |
| Inputs marked `*`, `Provisional: may change before the 9:15 AM open` | A source hadn't posted (US session, GIFT Nifty, a late NSE file) | Rerun both commands nearer 9:15; if still `*`, treat the card as preliminary |
| `Recomputing from the last scheduled retrain (…): <reason>` | The saved model is rebuilt: first run, changed settings or inputs, revised data | Nothing; look into it only if it repeats daily with nothing changed |
| `Review: … over 20% away from NSE's Prev Close` (stocks) | Possibly an unadjusted split or bonus | Check that day's prices before using the stock's card |
| `Candidate skipped: …` | A disabled input (`N`) has no data file | Ignore, unless you mean to enable it |
| `Error: Data folder not found` / `Unknown ticker` / `Problems in bayesian_inputs….csv` | Store not synced / typo / bad CSV row | Sync `MarketData_Parquet` / use a suggested name / fix the listed rows. Nothing was written |
| Tag `GREEN` | The 90% interval sits above 52% (`LONG_LOWER`) and is at most 25 points wide (`MAX_WIDTH`) | The script's long signal |
| Tag `RED` | The 90% interval sits below 48% (`SHORT_UPPER`) and is at most 25 points wide | The script's short signal |
| Tag `GRAY` | Neither, often just too wide | No signal: stand aside |

Use the line that matches the trade: **B** for a trade from the 9:15 open to the close (A's edge partly
comes from the opening gap, which can't be traded); **Weekly** for a position held to the expiry close;
**A** as context. On the expiry day itself the expiry close is the next close, so Weekly repeats A.
The 90% move range is the likely size of the move, e.g. for stops and targets.

### Forecast page in the Option-OGN report

`python Option-OGN.py <TICKER>` (with or without `--live`) draws the Bayesian card after the decision map:

- **Header:** forecast session, last close, how the models were updated (first run, recomputed and why,
  or saved models plus new sessions) and the card's warnings in red.
- **One column per question** (A, B, Weekly): the up-probability, coloured by its tag, and why the tag;
  a 0–100% scale with the red (<48%) and green (>52%) zones, the 90% credible interval as a band,
  ◆ the estimate and ▲ the base rate; the 90% move range on a scale shared by the three columns; the
  base rate, memory, particle ESS, last retrain and top drivers. With one session left in the weekly
  block (the expiry day itself), the block-end close is the next close: the Weekly column repeats A's
  forecast and its title ends `same as A`.
- **Where the close may land:** recent closes with fans to the 90% price ranges of the next close (A) and
  of the block-end close (Weekly). The two forecast columns are spaced apart, not to scale in sessions.
  On the expiry day one column, `A = Weekly`, stands for both.
- **Inputs:** each input's value now (σ, yes/no for flags, or why it is absent), which models use it,
  its evidence, and bars of its push on each up-probability in points: green up, red down, outlined
  for the card's top drivers. Provisional values are orange with `*`. On the expiry day the daily
  inputs drive Weekly too, and weekly-only inputs read `none today`.

The page needs an NSE index or stock and a report window ending on the latest stored day. Other series
(e.g. `WTI`), earlier windows (`350d-25d`, `Jan2026`) and the all-FnO report skip it with a console
note. `--live` doesn't change it yet: the forecast uses stored data only.

### Maintenance and tuning

Not daily: about every six months (the final check needs six months the last search never saw), or
sooner after adding inputs to the CSV or when forecasts stay poor for months. Settings in
`bayesian-OGN.py` apply to every ticker; inputs can differ per ticker. Details:
[Settings search](#settings-search-bayesian-tunepy).

**A. NIFTY: settings and inputs**

1. Search, 15–30 minutes (after Ctrl+C, the same command resumes):
   ```powershell
   cd C:\Personal\OGN
   python "OGN v2.0-download.py"
   python bayesian-tune.py NIFTY
   ```
2. If its `Result` says `Settings: keep the current values` and `Inputs unchanged`, stop here.
3. Otherwise check once on the latest six months, which the search never saw (a minute or two):
   ```powershell
   python bayesian-tune.py NIFTY --holdout-check
   ```
   If it prints `Worse than the baseline on the holdout`, stop and change nothing. Otherwise do 4–6.
4. Settings: for each line under `Recommended settings`, open `bayesian-OGN.py`, find the line that
   starts with that name (Ctrl+F `INTERVENTION_KEEP =`), replace only the number, keep the comment, save:
   ```text
   report:  INTERVENTION_KEEP = 0.75    # now 0.5
   before:  INTERVENTION_KEEP = 0.5         # Weight kept by rows from before a structural break or VIX shock
   after:   INTERVENTION_KEEP = 0.75        # Weight kept by rows from before a structural break or VIX shock
   ```
   Leave a `Signal policy (suggestion)` line alone: step 3 doesn't test it.
5. Inputs, only if it printed `Recommended inputs written to`: copy the newest tuning inputs file to
   `bayesian_inputs_NIFTY.csv` beside the scripts, which then replaces `bayesian_inputs.csv` for NIFTY only:
   ```powershell
   $t = 'NIFTY'
   $file = Get-ChildItem "C:\OGN-OneDrive\OneDrive\Github projects\OGN\charts\${t}_Bayesian_tuning_*_inputs.csv" |
       Sort-Object LastWriteTime | Select-Object -Last 1
   Copy-Item $file.FullName "C:\Personal\OGN\bayesian_inputs_${t}.csv"
   ```
6. Run `python bayesian-OGN.py NIFTY` (or `python Option-OGN.py NIFTY`). It prints `Recomputing from the
   last scheduled retrain (…)` once (expected), and after step 5 the card reads
   `Inputs: bayesian_inputs_NIFTY.csv.` (page 3's subtitle: `inputs bayesian_inputs_NIFTY.csv`). Other
   tickers rebuild on their next run if step 4 changed a setting.

**B. Other tickers, after A:** tune inputs only, so the shared settings stay NIFTY's:

```powershell
python bayesian-tune.py RELIANCE --stages drop,add
python bayesian-tune.py RELIANCE --stages drop,add --holdout-check
```

Decide as in steps 2–3, then do step 5 with `$t = 'RELIANCE'`. Skip step 4.

**C. Undo:** delete `C:\Personal\OGN\bayesian_inputs_<TICKER>.csv` (that ticker returns to
`bayesian_inputs.csv`) and put back the old numbers shown after `# now` in
`charts\<TICKER>_Bayesian_tuning_<time>.txt`. The next forecast rebuilds the saved model by itself.

**D. Occasionally**

- **NSE/SEBI F&O rule change** (expiry day, lot size): in `bayesian-OGN.py`, add a line inside
  `STRUCTURAL_BREAKS = (…)`, e.g. `('YYYY-MM-DD', 'what changed'),` with the date from the NSE
  circular, and save. Every model rebuilds on its next run, with older rows counting less
  (`INTERVENTION_KEEP`).
- **`python bayesian-OGN.py NIFTY --rebuild`** only if a saved model or the option-chain cache looks
  wrong; changed settings, inputs and revised data are detected automatically.
- **`MarketData_Parquet\Bayesian\Tuning\Cache`** only speeds up repeat searches; delete it any time.

### How it works

```powershell
python bayesian-OGN.py NIFTY                                     # update the models, print the forecast card
python bayesian-OGN.py RELIANCE --rebuild                        # ignore the saved state and option cache
python bayesian-OGN.py NIFTY --test 01012024-31122024            # walk-forward backtest, PDF + CSV
python bayesian-OGN.py NIFTY --test 01062026-30112026 --holdout  # allow the latest 6 months
```

| Model | Up when | Trains on |
|---|---|---|
| A | next close > previous close | every session |
| B | next close > next open (excludes the opening gap, which inputs like GIFT Nifty partly reveal) | every session |
| W2-W6 | block-end close > last close; h = sessions left in the block, both ends included | one row per week: the session with exactly h sessions left |

- **Weekly blocks** end on the ticker's weekly option expiry (from expiries listed before the block
  starts), elsewhere on the week's last session up to Friday (stocks, NIFTY before February 2019).
  Blocks never share a session, so no two weekly training rows share price action (no overlapping
  5-day windows). Any day but a block's last can be forecast with its W_h. A block of more than 6
  sessions is scored with W6 but trains nothing. On a block's last session the block-end close is the
  next close, A's question: A answers it, so there is no W1 to give a second, conflicting answer.
- **Clouds:** each model has a direction posterior (Bayesian logistic regression) and a move
  posterior (Bayesian linear regression with Student-t errors on volatility-scaled moves).
  Both use zero-centred Gaussian coefficient priors and 2,000 weighted particles each
  (Sequential Monte Carlo), plus a base rate as benchmark.
- **Incremental training:** a run adds only the sessions resolved since the last run. Older evidence
  decays with a half-life of 375 sessions (A, B) or 750 (weekly). Results equal a full recompute.
- **Rolling-window retrains:** on each month's first session (`RETRAIN_EVERY`) the clouds are rebuilt
  from the last 500 sessions (A, B) or 1,250 (weekly). A cloud also retrains when under 25% of its
  particles stay effective. All models retrain after a `STRUCTURAL_BREAKS` date or an India VIX jump
  of over 4 trailing standard deviations; older rows then keep half their weight.
- **Saved state** sits in `MarketData_Parquet\Bayesian\Models\<TICKER>.npz`. Each run rechecks the
  prices and inputs behind it. A changed inputs file or setting, or revised or backfilled data,
  recomputes from the last scheduled retrain and prints why. Forecasts are logged in
  `Bayesian\forecasts.csv`; a rerun for the same session replaces its rows. On a block's last session
  there is no weekly row: A's row answers that question.
- **Card:** each input's value (or why it is absent) and its evidence in the window, then for A, B and
  the week: the probability, its 90% interval, a tag, the move range and the top drivers. GREEN: the
  interval is above 52%; RED: below 48%; GRAY: otherwise, or wider than 25 points.
- **Provisional inputs** are marked `*` and listed under the inputs; the `provisional` column of
  `forecasts.csv` names them. These are Yahoo values dated today (a bar may still be forming) and
  daily inputs with nothing yet for the last session, e.g. the US session or GIFT Nifty before its
  2:45 AM close. For the final forecast, run the downloader and then this script before 9:15 AM.

### Inputs CSV

[bayesian_inputs.csv](bayesian_inputs.csv) applies to every ticker. A `bayesian_inputs_<TICKER>.csv`
beside it replaces it for that ticker. Set `Enabled` to `Y` or `N` to add or drop an input after a
backtest; `#` lines are ignored. All problems are reported together, and the run stops (exit code 1).

| Column | Meaning (blank = default) |
|---|---|
| `Enabled` | `Y` or `N` |
| `Name` | Label in the card and reports; defaults to symbol plus transform |
| `Horizon` | `day` (A, B), `week` (W2-W6) or `both` (default) |
| `Source` | `target` (the ticker itself), `macro`, `index`, `equity`, `participant_oi`, `gift`, `options`, `expiry`, `events`; default: the folder holding `Symbol` |
| `Symbol` | File symbol; `A\|B` for a pair, e.g. `FIIBUY\|FIISELL`; events: `FOMC`, `US_CPI`, `RBI_MPC`, `RBI_POLICY`; gift: `GIFTNIFTY` |
| `Column` | `Value` (macro) or `Close` (index, equity, gift and target use `Close` only); `A\|B` for two columns of one symbol, or one per symbol |
| `Transform` | `level`, `log`, `logret:N`, `diff:N`, `rvol:N`, `ma_gap:N`; pairs: `share`, `net_share`, `logratio`; options: `pcr`, `maxpain_gap`, `call_wall_gap`, `put_wall_gap`; expiry: `expiry_day`, `dte`; events: `overnight`, `on_day`; gift: `overnight` |
| `ZWindow` | Rolling z-score window, 250 by default (expanding from 20 rows), clipped at ±4; 0 = none |
| `LagDays` | A value dated D is used for session T only when D + LagDays < T. Default 0 for daily data. FRED daily is 4: it posts the next US business day, after NSE's open; 4 covers weekends and a holiday. FRED's weekly-released daily series are 10: H.10 FX `DEX*` and EIA oil `DCOIL*`. Weekly 7, monthly 75, quarterly 150, annual 550. Check the release schedule before lowering one |
| `Pillar`, `Notes` | Free text |

- **Scale-free:** raw ₹ crore flows and contract counts need a ratio (`net_share`, `share`) or a
  z-score. A ₹1,000 crore outflow meant far more in 2010 than now.
- **Inputs start at different times:** each input is used from its own first available date, in
  training and in backtests. Before then predictions are exactly those of the model without it. As
  its rows enter the window, its coefficient learns; the card shows why an absent input is absent
  (not started, stale, no value that day).
- **Stale:** a value older than LagDays + 3 × the median spacing of its source's rows + 3 days counts
  as absent. The spacing uses only rows dated before the session. GIFT Nifty's overnight move counts
  only for the session right after it: an older one was already priced.
- Option inputs read the ticker's Derivatives file once, then cache under `Bayesian\Cache`. Later runs
  recompute the last 30 days when the file changes.

### Backtest (`--test`)

The walk-forward starts at the last scheduled retrain on or before the range. Each session is
predicted from data published before its 9:15 AM IST open, then its outcome is added. The saved state
is never read or written. Ranges reaching into the latest 6 months are refused unless `--holdout`, so
those months stay unseen while you choose inputs.

- **Scores:** Brier score, log loss and skill against the base rate and 50%, reliability, tag hit
  rates, move-range coverage and width. The weekly group uses one block-start prediction per week;
  a block's last session has no weekly prediction (A scores it).
- **Trading:** GREEN long, RED short, from the open after the decision, 3 bps a side. Compared with
  always long from the open and with buy and hold.
- **Inputs table:** each enabled input is dropped and each disabled one added, then the range is rerun.
  Each is labelled *helps*, *hurts*, *no clear effect* or *mixed*, with a 90% block-bootstrap interval
  on the change in log loss and Brier.
- **Output:** `charts\<TICKER>_Bayesian_<DDMMYYYY-DDMMYYYY>_<time>.pdf` and `.csv` beside
  `MarketData_Parquet`. The CSV holds each prediction, its inputs and outcome. Every run is logged
  in `Bayesian\backtest_runs.csv`.

**Limits:** stored dates are observation dates, so `LagDays` stands in for release times; data
revisions are not modeled. Verify the `STRUCTURAL_BREAKS` dates against NSE circulars. Equity returns
chain NSE's Prev Close, normally the adjusted base on ex-dates. Days closing over 20% away from it are
listed for review (possibly an unadjusted split or bonus).

### Settings search (`bayesian-tune.py`)

[bayesian-tune.py](bayesian-tune.py) searches for the inputs and settings that forecast best out of
sample. It never edits `bayesian-OGN.py`, the inputs CSV or the saved models.

```powershell
python bayesian-tune.py NIFTY                         # every stage, two 12-month folds before the holdout
python bayesian-tune.py NIFTY --stages memory,prior   # chosen stages only
python bayesian-tune.py NIFTY --models B              # judge changes by model B only
python bayesian-tune.py NIFTY --holdout-check         # once, with the search's options, when tuning is done
```

- **Folds:** two 12-month folds (`--folds`, `--fold-months`) ending with the month before the holdout,
  or `--periods DDMMYYYY-DDMMYYYY,...`. The holdout stays unseen until `--holdout-check`.
- **Stages:** one group of settings changes at a time, in this order (`--passes 2` repeats memory to
  prior until nothing changes). The grids sit at the top of the script.

| Stage | Tries | Kept when |
|---|---|---|
| memory | `INTERVENTION_KEEP` × `VIX_SHOCK_Z` | the rule holds on log loss |
| decay | half-life and window, daily (A, B) and weekly separately | the rule holds on log loss |
| drop | removing each input, repeatedly (backward elimination) | an input stays only if it lowers log loss in every fold or clearly overall |
| add | each disabled input (`Enabled` = `N`) | the rule holds on log loss |
| prior | `PRIOR_SD` | the rule holds on log loss |
| move | `EWMA_LAMBDA` × `RETURN_T_DF` | the rule holds on the interval score of the 90% move ranges |
| policy | `MAX_WIDTH` and `LONG_LOWER`/`SHORT_UPPER` on the final predictions, no reruns | a profit in every fold with 10+ trades (`--trade-model`, default B); a suggestion only |

- **The rule:** a change must lower the score in every fold, and the 90% block-bootstrap interval of
  the pooled change must sit below zero (`--rule consistent` drops the second condition).
- **Speed:** each candidate is a walk-forward, about 30 seconds per 12-month fold on a laptop. Daily
  and weekly candidates share runs, which spread over CPU count − 1 processes; a full search is about
  200 runs. Finished runs are cached in `Bayesian\Tuning\Cache`, so an interrupted search resumes and a
  rerun in the same month is quick.
- **Output:** the tables, also in `charts\<TICKER>_Bayesian_tuning_<time>.txt` and `.csv`, and
  `..._inputs.csv`: the inputs file with the chosen `Enabled` and `Horizon`. Recommended settings are
  printed as lines for the settings block; apply them by hand after `--holdout-check`.

## Conformal Forecasts

[conformal-OGN.py](conformal-OGN.py) fits LightGBM quantile trees to capture nonlinear effects and
asymmetric tails. It uses the same [inputs](#inputs-csv), pre-open cutoffs and A, B and weekly targets
as the Bayesian model, but no Bayesian estimates or saved particles. Install the updated dependencies
once with `pip install -r requirements.txt`.

```powershell
python conformal-OGN.py NIFTY                                     # train/update and print the forecast
python conformal-OGN.py RELIANCE --rebuild                        # refit trees and refresh the option cache
python conformal-OGN.py NIFTY --test 01012024-31122024            # walk-forward backtest, PDF + CSV
python conformal-OGN.py NIFTY --test 01062026-30112026 --holdout  # allow the latest 6 months
```

**Page 4** compares the two **move ranges**, not the credible interval for up-odds. The diamond
marks the conformal model's median move. Width is conformal width divided by Bayesian width
(`1.2x` means 20% wider); the midpoint gap is conformal minus Bayesian in percentage points.
A and Weekly also show closing-price ranges. B is relative to the still-unknown open. With one
session left, Weekly repeats A. The same [report eligibility rules](#forecast-page-in-the-option-ogn-report)
apply to both pages; disabling `bayesian` leaves a standalone conformal page.

- **First run:** the report or standalone forecast fits each eligible horizon and saves the trees
  and scores in `MarketData_Parquet\Conformal\Models\<TICKER>.json`. Subsequent runs reuse the trees,
  add newly resolved calibration errors and refresh affected fits or scores after data revisions.
  Reruns replace that session's log rows. Only the option-input cache is shared with Bayesian.
- **Calibration:** at each scheduled refit (monthly by default), the oldest 75% of usable observations
  in the rolling window train the 5th, 50th and 95th percentiles of volatility-scaled moves. The
  newest 25% are held out. Training outcomes must resolve before calibration begins. Each horizon
  needs at least 60 fit and 20 calibration rows; otherwise its range is unavailable.
  Conformalized quantile regression (CQR) widens the outer quantiles using misses resolved **before**
  the forecast session, with a half-life of 30 daily or 12 same-horizon weekly observations.
  **90% is a coverage target, not a guarantee** for dependent market returns.
- **Backtest:** `--test` leaves live models and logs alone. The timestamped
  `charts\<TICKER>_Conformal_<DDMMYYYY-DDMMYYYY>_<time>.pdf` shows realized moves, misses,
  coverage, mean width and median forecast error. The matching CSV uses log returns for `move`,
  `move_low`, `move_median` and `move_high`. Match on `date` and `model` against a Bayesian run
  over the same dates. Compare only resolved rows with both bands; use `block_start` for weekly
  scores so a week is counted once.

## FHS-GARCH Forecasts

[garch-OGN.py](garch-OGN.py) models how shocks change volatility. Unlike another quantile
regression, it adds an explicit volatility process to the Bayesian and conformal forecasts.
Install `arch` with the updated requirements, then run the report or the independent commands:

```powershell
pip install -r requirements.txt
python garch-OGN.py NIFTY                                     # train/update and print the forecast
python garch-OGN.py RELIANCE --rebuild                        # refit both filters and refresh the option cache
python garch-OGN.py NIFTY --test 01012024-31122024            # walk-forward backtest, PDF + CSV
python garch-OGN.py NIFTY --test 01062026-30112026 --holdout  # allow the latest 6 months
```

**Page 5** shows the three 90% move ranges for each horizon on a common scale. The diamond is the
FHS median. `FHS 1.20x` beside a peer means the FHS band is 20% wider than that peer's. Up/down/flat
is the sign of each band's unrounded midpoint, which can differ from its median. The narrow line is
the intersection of all three ranges, from the largest lower bound to the smallest upper bound.
Disjoint and unavailable bands are labelled separately. The overlap has **no 90% coverage claim**,
and midpoint agreement isn't a trading signal. The page follows the same latest-session eligibility
rules as page 3 and can run without the other two engines.

- **Inputs:** A uses split-adjusted close-to-close log returns; B uses open-to-close log returns.
  The standalone model needs no predictor CSV, SPX or GIFT. It uses the same stored prices,
  trading calendar and option expiry blocks as the other engines.
- **First run and updates:** each filter needs at least 250 usable returns at refit. The first run
  fits GJR-GARCH(1,1) on up to 1,250 prior sessions at the scheduled refit (monthly by default),
  then filters subsequent returns. The parameters, next variance and standardized shocks live in
  `MarketData_Parquet\GARCH\Models\<TICKER>.json`. Later runs add only newly resolved returns.
  A new refit date or a revision to the history behind a filter rebuilds it automatically.
- **Filtered historical simulation:** `arch` estimates the variance equation by Gaussian
  quasi-likelihood. Positive gamma means a negative shock adds more variance than an equally large
  positive shock. The forecast uses the empirical standardized shocks, not normal quantiles.
  One session uses the full shock sample. Weekly uses 20,000 reproducible paths that resample shocks,
  update variance after each step and compound A returns to expiry or week end. With one session left
  Weekly repeats A. Volatility is the horizon's log-return standard deviation, not annualized.
- **Backtest:** `--test` does not read or modify live filters or logs. It writes
  `charts\<TICKER>_GARCH_<DDMMYYYY-DDMMYYYY>_<time>.pdf` and `.csv` with the same range scores
  and log-return columns as the conformal backtest. Compare resolved rows on the same `date` and
  `group`, restricting Weekly to `block_start`. Neither the model nor the scoring uses outcomes
  from beyond the test end.

## Regression Checks

```powershell
python -m unittest test_option_overlay test_comparison test_japan_macro test_valuation_macro test_market_data test_technical_chart test_report_pages test_bayesian_OGN test_conformal_OGN test_garch_OGN -v
```

statsmodels/scikit-learn/dtaidistance: comparisons; scipy: fits/pivots; vollib>=1.0.11: IV;
adjustText: labels; statsmodels: robust smiles; yfinance: Yahoo downloads; py5paisa/pyotp: `--live`.
Full list: [requirements.txt](requirements.txt).
