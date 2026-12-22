# -*- coding: utf-8 -*-
"""
Bayesian up/down odds and move ranges for NSE tickers, from the OGN parquet store.

Module 1, Train & Forecast:  python bayesian-OGN.py NIFTY
    Adds every newly resolved session to the ticker's saved particle clouds, then prints
    the forecast card for the next session. Option-OGN.py runs the same step
    (train_and_forecast with card=False) and draws the card after the hybrid decision map.
Module 2, Backtest:          python bayesian-OGN.py NIFTY --test 01012024-31122024
    Walk-forward test over a date range. It never reads or writes the saved state.

Each ticker has separate models (the guardrails' two problems, next day and weekly):
  A    the next session closes above the previous close;
  B    the next session closes above its open;
  W_h  the weekly block (to the next weekly expiry, else Friday) closes above the last
       close, with h = 2..6 sessions left. Each W_h trains on one row per week. With one
       session left the block-end close is the next close, A's question, so A answers it.
Each model has a direction cloud (Bayesian logistic regression: the up-probability and
its 90% credible interval), a move cloud (Student-t regression: the 90% range of the
% move) and a base rate (benchmark only).

Posteriors are weighted particle clouds (Sequential Monte Carlo). Each session's outcome
reweights them; a rolling-window retrain rebuilds them monthly, when the particles
degenerate, and at structural breaks and India VIX shocks. Inputs come from
bayesian_inputs.csv (or bayesian_inputs_<TICKER>.csv) and each one is used from its own
start date. Every input value obeys D + LagDays < T, so nothing published after the
9:15 AM IST decision is used.

Research estimates, not investment advice.
"""

import argparse
import copy
import csv
import datetime
import difflib
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import optimize, special, stats
from scipy.linalg import solve_triangular

import OGN

# ── Model and SMC settings (part of the fingerprint: changing one rebuilds saved models) ──
N_PARTICLES = 2000              # Particles per cloud (the guardrails suggest 2,000-5,000 draws)
RETRAIN_EVERY = 'month'         # Scheduled rolling-window retrain: 'month' or 'week'
WINDOW_SESSIONS_DAY = 500       # Rolling window of models A and B (about 2 years)
WINDOW_SESSIONS_WEEK = 1250     # Rolling window of the weekly models (about 5 years: one row a week)
HALF_LIFE_SESSIONS_DAY = 375    # Time-decay half-life inside the daily window
HALF_LIFE_SESSIONS_WEEK = 750   # Time-decay half-life inside the weekly window
ESS_RETRAIN_FRACTION = 0.25     # An update leaving fewer effective particles retrains at once
PROPOSAL_DF = 5                 # Degrees of freedom of the retrain's Student-t proposal
PROPOSAL_SCALE = 1.2            # Proposal width relative to the posterior's curvature
MOVE_STEPS = 5                  # Random-walk Metropolis steps after resampling
PRIOR_SD = 0.25                 # Direction coefficients on z-scored inputs: a skeptical prior
RETURN_T_DF = 8    # now 5                 # Student-t errors of the move model (fat tails)
RETURN_PRIOR_SD = 0.25          # Move coefficients
LOG_SIGMA_PRIOR_SD = 0.5        # Log scale of volatility-scaled moves (about 1)
EWMA_LAMBDA = 0.94              # RiskMetrics decay of the volatility that scales moves
VOL_WARMUP = 20                 # Daily returns needed before that volatility is used
Z_CLIP = 4.0                    # Input z-scores are clipped to +-Z_CLIP
Z_MIN_ROWS = 20                 # A z-score starts with this many rows and expands to its ZWindow
DEFAULT_Z_WINDOW = 250
MAX_WEEK_SESSIONS = 6           # Weekly models W_2..W_6, by sessions left in the block (1 left: model A)
VIX_SHOCK_Z = 4.0               # India VIX one-day log jump, in trailing sds, that forces a retrain
VIX_SHOCK_WINDOW = 250
INTERVENTION_KEEP = 0.75    # now 0.5         # Weight kept by rows from before a structural break or VIX shock
STORE_GAP_DAYS = 6              # Outcomes spanning a longer gap between stored sessions are skipped
WEEKLY_EXPIRY_GAP_DAYS = 9      # An expiry is weekly when the previous one is at most this close
DTE_CAP = 10                    # dte input: sessions to the next expiry, capped, divided by the cap
# Default LagDays when a CSV row leaves it blank (stored dates are observation dates):
FRED_LAG_DAYS = 4               # FRED daily: posted after 4:15 PM ET the next US business day (covers weekends and a holiday)
FRED_WEEKLY_LAG_DAYS = 10       # FRED daily series released weekly: H.10 FX on Mondays, EIA spot prices on Wednesdays
FRED_WEEKLY_SERIES = ('DEX', 'DCOIL')
LAG_BY_SPACING = ((10, 7), (40, 75), (120, 150))  # (median days between rows up to, lag): weekly, monthly, quarterly
ANNUAL_LAG_DAYS = 550
OPTION_CACHE_OVERLAP_DAYS = 30  # Option features recomputed before the cache's end when F&O data changes
# Breaks after which older rows count for less (verify the dates against NSE circulars).
STRUCTURAL_BREAKS = (
    ('2019-02-11', 'NIFTY weekly options begin'),
    ('2024-11-20', 'SEBI F&O changes: bigger contracts, one weekly expiry per exchange'),
    ('2025-09-01', 'NSE expiries move to Tuesday'),
)
FEATURE_VERSION = 1             # Bump whenever feature code changes: saved models then rebuild

# ── Signals, trading and reports (not part of the fingerprint) ──────────────
CREDIBLE = 0.90
LONG_LOWER = 0.52               # GREEN when the interval's lower end is above this
SHORT_UPPER = 0.48              # RED when the interval's upper end is below this
MAX_WIDTH = 0.25                # GRAY whenever the interval is wider than this
ALLOW_SHORT = True
COST_BPS_PER_SIDE = 3.0         # Set your own costs
HOLDOUT_MONTHS = 6
MIN_WINDOW_ROWS_DAY = 250       # Backtests warn when the first window holds fewer rows
MIN_WINDOW_ROWS_WEEK = 50
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_BLOCK_DAY = 20
BOOTSTRAP_BLOCK_WEEK = 4
REPLACE_ATTEMPTS = 5            # Retries when OneDrive or a scanner briefly holds a file

SCRIPT_DIR = Path(__file__).resolve().parent
SHARED_INPUTS = SCRIPT_DIR / 'bayesian_inputs.csv'
DAY_MODELS = ('A', 'B')
WEEK_MODELS = tuple(f'W{h}' for h in range(2, MAX_WEEK_SESSIONS + 1))
MODEL_IDS = DAY_MODELS + WEEK_MODELS
LONG_BLOCK = 'W+'               # Rows of blocks longer than MAX_WEEK_SESSIONS: scored, never trained
MODEL_TITLES = {'A': 'Next day A: close above the previous close',
                'B': 'Next day B: close above the open',
                'W': 'Weekly: block-end close above the last close'}

CSV_COLUMNS = ('Enabled', 'Name', 'Horizon', 'Source', 'Symbol', 'Column', 'Transform',
               'ZWindow', 'LagDays', 'Pillar', 'Notes')
SOURCES = ('target', 'macro', 'index', 'equity', 'participant_oi', 'gift', 'options',
           'expiry', 'events')
SERIES_TRANSFORMS = ('level', 'log', 'logret', 'diff', 'rvol', 'ma_gap')
RATIO_TRANSFORMS = ('share', 'net_share', 'logratio')
SOURCE_TRANSFORMS = {'gift': ('overnight',),
                     'options': ('pcr', 'maxpain_gap', 'call_wall_gap', 'put_wall_gap'),
                     'expiry': ('expiry_day', 'dte'),
                     'events': ('overnight', 'on_day')}
FLAG_SOURCES = ('expiry', 'events')
EVENT_SYMBOLS = ('FOMC', 'US_CPI', 'RBI_MPC', 'RBI_POLICY')
NO_DAY = np.datetime64('NaT', 'D')
FAR_DAY = np.datetime64('9999-12-31', 'D')


class UserError(Exception):
    """A problem the user can fix; main() prints it and exits with code 1."""


def say(text=''):
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
        print(str(text).encode(encoding, errors='replace').decode(encoding), flush=True)


def stable_seed(*parts) -> int:
    """A 64-bit seed from SHA-256 of the parts: the same in every process, unlike hash()."""
    digest = hashlib.sha256('|'.join(str(part) for part in parts).encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'little')


def rng_for(*parts) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stable_seed(*parts)))


def bayes_dir(*parts) -> Path:
    """This script's state, caches and logs; never a folder named Processed (parquet_cleanup.py)."""
    return OGN.DATA_ROOT.joinpath('Bayesian', *parts)


def charts_dir() -> Path:
    """Option-OGN.py's CHARTS_DIR: the charts folder beside the data store."""
    return OGN.DATA_ROOT.parent / 'charts'


def write_atomic(path: Path, write: Callable[[Path], None]):
    """Writes through a temporary file in the same folder, then replaces `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.stem}.{os.getpid()}.tmp{path.suffix}')
    try:
        write(temp)
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))
    finally:
        temp.unlink(missing_ok=True)


def as_days(values) -> np.ndarray:
    """datetime64[D] array from dates, Timestamps or strings; unreadable values become NaT."""
    stamps = pd.to_datetime(pd.Series(list(values), dtype=object), errors='coerce')
    return stamps.to_numpy(dtype='datetime64[ns]').astype('datetime64[D]')


def day_text(day) -> str:
    return '' if day is None or np.isnat(np.datetime64(day, 'D')) else str(np.datetime64(day, 'D'))


def index_days(series: pd.Series) -> np.ndarray:
    return series.index.to_numpy(dtype='datetime64[ns]').astype('datetime64[D]')


def weekday_of(days: np.ndarray) -> np.ndarray:
    """Monday = 0 ... Sunday = 6 (1970-01-01 was a Thursday)."""
    return (days.astype('datetime64[D]').astype(np.int64) + 3) % 7


def parse_test_range(text: str) -> Tuple[np.datetime64, np.datetime64]:
    """DDMMYYYY-DDMMYYYY, both dates included."""
    match = re.fullmatch(r'\s*(\d{8})\s*-\s*(\d{8})\s*', text or '')
    example = 'use DDMMYYYY-DDMMYYYY, e.g. 01012024-31122024'
    if not match:
        raise UserError(f"Bad --test range '{text}': {example}.")
    try:
        start, end = (datetime.datetime.strptime(part, '%d%m%Y').date() for part in match.groups())
    except ValueError:
        raise UserError(f"'{text}' holds a date that doesn't exist: {example}.") from None
    if start > end:
        raise UserError(f"'{text}' ends before it starts: {example}.")
    return np.datetime64(start, 'D'), np.datetime64(end, 'D')


# ── Data store access (OGN's loaders, so NSE's date fixes apply) ────────────

class Store:
    """Reads parquet files through OGN's loaders, once per file per run; None when missing."""

    def __init__(self):
        self._frames = {}

    def _load(self, key, loader):
        if key not in self._frames:
            try:
                frame = loader()
            except FileNotFoundError:
                frame = None
            self._frames[key] = None if frame is None or frame.empty else frame
        return self._frames[key]

    def macro(self, symbol):
        return self._load(('macro', symbol), lambda: OGN.load_macro(symbol))

    def index(self, symbol):
        return self._load(('index', symbol), lambda: OGN.load_index(symbol))

    def equity(self, symbol):
        return self._load(('equity', symbol), lambda: OGN.load_equity(symbol))

    def participant_oi(self, who):
        return self._load(('poi', who), lambda: OGN.load_participant_oi(who))

    def gift(self, symbol):
        return self._load(('gift', symbol), lambda: OGN.load_gift_nifty(symbol))

    def calendar(self, name):
        return self._load(('calendar', name), lambda: OGN.load_calendar(name))

    @staticmethod
    def names(folder: Path) -> List[str]:
        return sorted(p.stem for p in folder.glob('*.parquet')) if folder.is_dir() else []

    @staticmethod
    def exists(folder: Path, symbol: str) -> bool:
        return (folder / f'{symbol}.parquet').exists()


def resolve_ticker(text: str) -> Tuple[str, str]:
    """(file symbol, 'index' or 'equity'): Indices/Processed first, then Equity/Processed."""
    wanted = text.strip().upper()
    for kind, folder in (('index', OGN.INDICES_PROCESSED), ('equity', OGN.EQUITY_PROCESSED)):
        match = next((name for name in Store.names(folder) if name.upper() == wanted), None)
        if match:
            return match, kind
    known = Store.names(OGN.INDICES_PROCESSED) + Store.names(OGN.EQUITY_PROCESSED)
    close = difflib.get_close_matches(wanted, [name.upper() for name in known], n=5, cutoff=0.6)
    hint = f" Close matches: {', '.join(close)}." if close else ''
    raise UserError(f"Unknown ticker '{text}': no file in Indices/Processed or "
                    f"Equity/Processed.{hint}")


def series_of(frame: pd.DataFrame, column: str) -> pd.Series:
    """A numeric column indexed by normalized Date, one value per date, ascending."""
    values = pd.to_numeric(frame[column], errors='coerce')
    dates = pd.to_datetime(frame['Date'], errors='coerce').dt.normalize()
    out = pd.Series(values.to_numpy(float), index=pd.DatetimeIndex(dates))
    out = out[out.index.notna() & np.isfinite(out.to_numpy())]
    out = out[~out.index.duplicated(keep='last')]
    return out.sort_index()


@dataclass
class Prices:
    """A ticker's stored sessions: closes on one corporate-action basis and their log moves."""
    dates: np.ndarray          # datetime64[D], ascending
    open: np.ndarray
    close: np.ndarray
    prev_ref: np.ndarray       # previous close on the same basis (equities: NSE's Prev Close)
    move: np.ndarray           # log(close / prev_ref); NaN when unknown
    adj_close: np.ndarray      # chained close: splits and bonuses aren't fake crashes
    review: List[str]          # equity days with |Close / Prev Close - 1| > 20%

    def series(self) -> pd.Series:
        return pd.Series(self.adj_close, index=pd.DatetimeIndex(self.dates))


def load_prices(store: Store, symbol: str, kind: str) -> Optional[Prices]:
    frame = store.index(symbol) if kind == 'index' else store.equity(symbol)
    if frame is None or 'Close' not in frame.columns:
        return None
    if kind == 'equity':
        if 'Series' not in frame.columns:
            return None
        frame = frame[frame['Series'].astype(str).str.strip().str.upper().eq('EQ')]
    frame = frame.assign(_day=pd.to_datetime(frame['Date'], errors='coerce').dt.normalize(),
                         _close=pd.to_numeric(frame['Close'], errors='coerce'))
    frame = frame[frame['_day'].notna() & (frame['_close'] > 0)]
    frame = frame.sort_values('_day', kind='stable').drop_duplicates('_day', keep='last')
    if frame.empty:
        return None
    dates = frame['_day'].to_numpy(dtype='datetime64[ns]').astype('datetime64[D]')
    close = frame['_close'].to_numpy(float)
    opens = (pd.to_numeric(frame['Open'], errors='coerce').to_numpy(float)
             if 'Open' in frame.columns else np.full(len(close), np.nan))
    prev_row = np.r_[np.nan, close[:-1]]
    prev_ref = prev_row.copy()
    review = []
    if kind == 'equity' and 'Prev Close' in frame.columns:
        prev = pd.to_numeric(frame['Prev Close'], errors='coerce').to_numpy(float)
        prev_ref = np.where(prev > 0, prev, prev_row)
        with np.errstate(divide='ignore', invalid='ignore'):
            jump = np.abs(close / prev_ref - 1)
        review = [day_text(d) for d in dates[np.nan_to_num(jump, nan=0.0) > 0.20]]
    with np.errstate(divide='ignore', invalid='ignore'):
        move = np.log(close / prev_ref)
        fallback = np.log(close / prev_row)
    move[~np.isfinite(move)] = np.nan
    steps = np.where(np.isfinite(move), move, fallback)
    steps[~np.isfinite(steps)] = 0.0
    steps[0] = 0.0
    adj_close = close[0] * np.exp(np.cumsum(steps))
    return Prices(dates, opens, close, prev_ref, move, adj_close, review)


class Calendar:
    """NSE sessions: the stored ones, then weekdays that aren't NSE holidays."""

    def __init__(self, sessions: np.ndarray, future_holidays: np.ndarray):
        self.sessions = sessions
        self.last = sessions[-1]
        weekdays = np.arange(sessions[0], sessions[-1] + 1, dtype='datetime64[D]')
        weekdays = weekdays[np.is_busday(weekdays)]
        inside = np.setdiff1d(weekdays, sessions)
        later = future_holidays[future_holidays > self.last] if len(future_holidays) else future_holidays
        self.holidays = np.unique(np.concatenate([inside, later]).astype('datetime64[D]'))

    def next_session(self, day) -> np.datetime64:
        return np.busday_offset(day + np.timedelta64(1, 'D'), 0, roll='forward',
                                holidays=self.holidays)

    def count(self, start, end) -> int:
        """Sessions in [start, end): stored ones, then business days after the store."""
        if end <= start:
            return 0
        total = 0
        if start <= self.last:
            stop = min(end, self.last + np.timedelta64(1, 'D'))
            total += int(np.searchsorted(self.sessions, stop, 'left')
                         - np.searchsorted(self.sessions, start, 'left'))
            start = self.last + np.timedelta64(1, 'D')
        if end > start:
            total += int(np.busday_count(start, end, holidays=self.holidays))
        return total

    def last_on_or_before(self, day) -> np.datetime64:
        if day <= self.last:
            position = np.searchsorted(self.sessions, day, 'right') - 1
            return self.sessions[max(position, 0)]
        rolled = np.busday_offset(day, 0, roll='backward', holidays=self.holidays)
        return rolled if rolled > self.last else self.last


def nse_holidays(store: Store) -> np.ndarray:
    frame = store.calendar('NSE_HOLIDAYS')
    if frame is None or 'Symbol' not in frame.columns:
        return np.array([], dtype='datetime64[D]')
    rows = frame[frame['Symbol'].astype(str).str.strip().str.upper().eq('CM')]
    days = as_days(rows['Date'])
    return np.unique(days[~np.isnat(days)])


# ── Inputs CSV (section 4) ──────────────────────────────────────────────────

@dataclass(frozen=True)
class InputSpec:
    row: int
    enabled: bool
    name: str
    horizon: str               # 'day', 'week' or 'both'
    source: str
    symbols: Tuple[str, ...]
    columns: Tuple[str, ...]
    transform: str
    param: int                 # N of logret:N, diff:N, rvol:N, ma_gap:N; 0 otherwise
    zwindow: int
    lag_days: int
    pillar: str
    notes: str

    @property
    def flag(self) -> bool:
        return self.source in FLAG_SOURCES

    @property
    def transform_text(self) -> str:
        return f'{self.transform}:{self.param}' if self.param else self.transform

    def in_group(self, group: str) -> bool:
        return self.horizon in (group, 'both')

    def signature(self) -> dict:
        return {'name': self.name, 'horizon': self.horizon, 'source': self.source,
                'symbols': list(self.symbols), 'columns': list(self.columns),
                'transform': self.transform_text, 'zwindow': self.zwindow,
                'lag_days': self.lag_days}

    def describe(self) -> str:
        what = '|'.join(self.symbols) or '-'
        column = '|'.join(self.columns)
        return (f"{self.name}: {self.source} {what}{f' [{column}]' if column else ''} "
                f"{self.transform_text}, z{self.zwindow}, lag {self.lag_days}d, {self.horizon}")


def inputs_path_for(symbol: str) -> Path:
    own = SCRIPT_DIR / f'bayesian_inputs_{symbol}.csv'
    return own if own.exists() else SHARED_INPUTS


def macro_unit(frame: Optional[pd.DataFrame]) -> str:
    if frame is None or 'Unit' not in frame.columns:
        return ''
    units = frame['Unit'].dropna().astype(str).str.strip()
    units = units[units != '']
    return units.iloc[-1] if len(units) else ''


def last_text(frame: Optional[pd.DataFrame], column: str) -> str:
    """The column's last non-blank text, upper case ('' when none): e.g. a macro file's Source."""
    if frame is None or column not in frame.columns:
        return ''
    texts = frame[column].dropna().astype(str).str.strip()
    texts = texts[texts != '']
    return texts.iloc[-1].upper() if len(texts) else ''


def default_lag(frame: Optional[pd.DataFrame]) -> int:
    """Stored dates are observation dates: a conservative publication lag by source and frequency."""
    if frame is None:
        return 0
    days = np.unique(as_days(frame['Date']))
    days = days[~np.isnat(days)]
    spacing = float(np.median(np.diff(days).astype(int))) if len(days) > 2 else 1.0
    if spacing <= 4:
        if not last_text(frame, 'Source').startswith('FRED'):
            return 0
        return FRED_WEEKLY_LAG_DAYS if last_text(frame, 'Series').startswith(FRED_WEEKLY_SERIES) else FRED_LAG_DAYS
    for most, lag in LAG_BY_SPACING:
        if spacing <= most:
            return lag
    return ANNUAL_LAG_DAYS


def _parse_transform(text: str) -> Tuple[str, int, Optional[str]]:
    match = re.fullmatch(r'([a-z_]+)(?::(\d+))?', text.strip().lower())
    if not match:
        return '', 0, f"unreadable Transform '{text}'"
    kind, number = match.group(1), match.group(2)
    if kind in ('logret', 'diff'):
        return kind, int(number or 1), None if int(number or 1) > 0 else 'N must be positive'
    if kind in ('rvol', 'ma_gap'):
        if not number or int(number) < 2:
            return kind, 0, f"{kind} needs a window of at least 2, e.g. {kind}:20"
        return kind, int(number), None
    if number:
        return kind, 0, f"{kind} takes no :N"
    return kind, 0, None


def _resolve_row(line: int, record: dict, store: Store) -> Tuple[Optional[InputSpec], List[str], List[str]]:
    """One CSV row with defaults applied: (spec, problems, notes for skipped candidates)."""
    problems = []
    get = lambda key: record.get(key, '').strip()
    enabled_text = get('Enabled').upper()
    if enabled_text not in ('Y', 'N'):
        return None, [f"row {line}: Enabled must be Y or N, not '{get('Enabled')}'"], []
    enabled = enabled_text == 'Y'
    horizon = get('Horizon').lower() or 'both'
    if horizon not in ('day', 'week', 'both'):
        problems.append(f"row {line}: Horizon must be day, week or both, not '{horizon}'")
    symbols = tuple(s.strip() for s in get('Symbol').split('|') if s.strip())
    columns = tuple(c.strip() for c in get('Column').split('|') if c.strip())
    source = get('Source').lower()
    if not source:
        if not symbols:
            return None, [f"row {line}: give a Symbol, or a Source of target, options or expiry"], []
        if all(Store.exists(OGN.MACRO_PROCESSED, s) for s in symbols):
            source = 'macro'
        elif all(Store.exists(OGN.INDICES_PROCESSED, s) for s in symbols):
            source = 'index'
        elif all(Store.exists(OGN.EQUITY_PROCESSED, s) for s in symbols):
            source = 'equity'
        else:
            missing = [s for s in symbols if not any(Store.exists(f, s) for f in (
                OGN.MACRO_PROCESSED, OGN.INDICES_PROCESSED, OGN.EQUITY_PROCESSED))]
            message = f"row {line}: no Macro, Indices or Equity file for {', '.join(missing or symbols)}"
            return (None, [], [message]) if not enabled else (None, [message], [])
    if source not in SOURCES:
        return None, [f"row {line}: unknown Source '{source}' (use {', '.join(SOURCES)})"], []
    if len(symbols) > 2 or len(columns) > 2:
        problems.append(f"row {line}: A|B takes at most two symbols or columns")

    if source in ('target', 'options', 'expiry'):
        if symbols:
            problems.append(f"row {line}: {source} rows take no Symbol")
        symbols = ()
    elif source == 'gift':
        symbols = symbols or ('GIFTNIFTY',)
        if tuple(s.upper() for s in symbols) != ('GIFTNIFTY',):
            problems.append(f"row {line}: gift rows use GIFTNIFTY, its move after NSE's close")
    elif not symbols:
        problems.append(f"row {line}: {source} rows need a Symbol")

    unit, frame = '', None
    missing_files = []
    if source == 'macro':
        for symbol in symbols:
            if not Store.exists(OGN.MACRO_PROCESSED, symbol):
                missing_files.append(f"Macro/Processed/{symbol}.parquet")
        if not missing_files and symbols:
            frame = store.macro(symbols[0])
            unit = macro_unit(frame)
    elif source in ('index', 'equity'):
        folder = OGN.INDICES_PROCESSED if source == 'index' else OGN.EQUITY_PROCESSED
        missing_files = [f"{folder.parent.name}/Processed/{s}.parquet" for s in symbols
                         if not Store.exists(folder, s)]
    elif source == 'participant_oi':
        for symbol in symbols:
            if not Store.exists(OGN.PARTICIPANTOI_PROCESSED, symbol):
                missing_files.append(f"ParticipantOI/Processed/{symbol}.parquet")
    elif source == 'events':
        bad = [s for s in symbols if s.upper() not in EVENT_SYMBOLS]
        if bad:
            problems.append(f"row {line}: events are {', '.join(EVENT_SYMBOLS)}, not {', '.join(bad)}")
        symbols = tuple(s.upper() for s in symbols)
        if store.calendar('MACRO_EVENTS') is None:
            missing_files.append('Calendar/Processed/MACRO_EVENTS.parquet')
    if missing_files:
        message = f"row {line}: missing {', '.join(missing_files)}"
        if not enabled:
            return None, [], [message]
        problems.append(message)

    if not columns:
        if source == 'macro':
            columns = ('Value',)
        elif source in ('target', 'index', 'equity', 'gift'):
            columns = ('Close',)
        elif source == 'participant_oi':
            problems.append(f"row {line}: participant_oi rows need a Column, e.g. "
                            f"Future Index Long|Future Index Short")
    if source in ('target', 'index', 'equity', 'gift') and columns != ('Close',):
        problems.append(f"row {line}: {source} rows use Close only"
                        + (" (split-adjusted)" if source in ('index', 'equity') else ''))
    if source in ('macro', 'participant_oi') and symbols and not missing_files and columns:
        load = store.macro if source == 'macro' else store.participant_oi
        for symbol, column in series_parts(symbols, columns):
            frame = load(symbol)
            if frame is None or column not in frame.columns:
                folder = 'Macro' if source == 'macro' else 'ParticipantOI'
                problems.append(f"row {line}: {folder}/{symbol} has no column {column}")

    pairs = len(symbols) == 2 or len(columns) == 2
    transform_text = get('Transform')
    if not transform_text:
        if source in SOURCE_TRANSFORMS:
            transform_text = SOURCE_TRANSFORMS[source][0]
        elif pairs:
            transform_text = 'share' if source == 'participant_oi' else (
                'net_share' if unit == 'INR crore' else 'logratio')
        elif source == 'macro':
            transform_text = {'Percent': 'diff:1', 'INR crore': 'level', 'Ratio': 'log',
                              'Count': 'log'}.get(unit, 'logret:1')
        else:
            transform_text = 'logret:1'
    transform, param, error = _parse_transform(transform_text)
    if error:
        problems.append(f"row {line}: {error}")
    elif source in SOURCE_TRANSFORMS:
        if transform not in SOURCE_TRANSFORMS[source]:
            problems.append(f"row {line}: {source} transforms are "
                            f"{', '.join(SOURCE_TRANSFORMS[source])}, not '{transform}'")
    elif pairs and transform not in RATIO_TRANSFORMS:
        problems.append(f"row {line}: two series need share, net_share or logratio, not '{transform}'")
    elif not pairs and transform not in SERIES_TRANSFORMS:
        problems.append(f"row {line}: '{transform}' needs one series; use one of "
                        f"{', '.join(SERIES_TRANSFORMS)}")

    flag = source in FLAG_SOURCES
    zwindow = 0
    if not flag:
        try:
            zwindow = int(get('ZWindow') or DEFAULT_Z_WINDOW)
            if zwindow < 0:
                raise ValueError
        except ValueError:
            problems.append(f"row {line}: ZWindow must be a whole number >= 0")
    try:
        lag_text = get('LagDays')
        lag = int(lag_text) if lag_text else (default_lag(frame) if source == 'macro' else 0)
        if source == 'macro' and len(symbols) == 2 and not lag_text and not missing_files:
            lag = max(lag, default_lag(store.macro(symbols[1])))
        if lag < 0:
            raise ValueError
    except ValueError:
        problems.append(f"row {line}: LagDays must be a whole number >= 0")
        lag = 0

    raw_flow = (source == 'macro' and unit == 'INR crore' and not pairs) or (
        source == 'participant_oi' and not pairs)
    if raw_flow and transform in ('level', 'log', 'diff') and zwindow == 0:
        problems.append(f"row {line}: {transform} of raw {'INR crore flows' if source == 'macro' else 'contract counts'} "
                        f"needs a ZWindow (scale-free rule); or use a ratio such as net_share")

    name = get('Name') or re.sub(r'[^a-z0-9]+', '_',
                                 f"{'_'.join(symbols) or source}_{transform}{param or ''}".lower()).strip('_')
    if problems:
        return None, problems, []
    return InputSpec(line, enabled, name, horizon, source, symbols, columns, transform, param,
                     zwindow, lag, get('Pillar'), get('Notes')), [], []


def read_inputs(path: Path, store: Store) -> Tuple[List[InputSpec], List[str]]:
    """Every usable row of the inputs CSV; all problems are reported together (exit 1)."""
    if not path.exists():
        raise UserError(f"Inputs file not found: {path}")
    lines = [(number, text) for number, text in
             enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1)
             if text.strip() and not text.lstrip().startswith('#')]
    if not lines:
        raise UserError(f"{path.name} has no header row.")
    parsed = list(csv.reader([text for _, text in lines]))
    header = [cell.strip() for cell in parsed[0]]
    problems = [f"unknown column '{h}'" for h in header if h not in CSV_COLUMNS]
    problems += [f"missing column '{h}'" for h in ('Enabled', 'Symbol') if h not in header]
    if problems:
        raise UserError(f"Problems in {path.name}:\n  " + '\n  '.join(problems))
    specs, notes, names = [], [], {}
    for (line, _), cells in zip(lines[1:], parsed[1:]):
        record = {h: (cells[i] if i < len(cells) else '') for i, h in enumerate(header)}
        spec, row_problems, row_notes = _resolve_row(line, record, store)
        problems += row_problems
        notes += row_notes
        if spec is None:
            continue
        if spec.name.lower() in names:
            problems.append(f"row {line}: Name '{spec.name}' repeats row {names[spec.name.lower()]}")
            continue
        names[spec.name.lower()] = line
        specs.append(spec)
    if problems:
        raise UserError(f"Problems in {path.name}:\n  " + '\n  '.join(problems))
    return specs, notes


# ── Features: each input as and when it is available (sections 3 and 4) ─────

def transformed(spec: InputSpec, first: pd.Series, second: Optional[pd.Series]) -> pd.Series:
    """The spec's transform on the source's own rows, using past rows only."""
    kind, n = spec.transform, spec.param
    with np.errstate(divide='ignore', invalid='ignore'):
        if kind in RATIO_TRANSFORMS:
            both = pd.concat([first.rename('a'), second.rename('b')], axis=1, join='inner')
            a, b = both['a'], both['b']
            if kind == 'share':
                out = a / (a + b)
            elif kind == 'net_share':
                out = (a - b) / (a + b)
            else:
                out = np.log(a.where(a > 0) / b.where(b > 0))
        elif kind == 'level':
            out = first
        elif kind == 'log':
            out = np.log(first.where(first > 0))
        elif kind == 'logret':
            positive = first.where(first > 0)
            out = np.log(positive / positive.shift(n))
        elif kind == 'diff':
            out = first - first.shift(n)
        elif kind == 'rvol':
            positive = first.where(first > 0)
            out = np.log(positive / positive.shift(1)).rolling(n, min_periods=n).std()
        elif kind == 'ma_gap':
            out = first / first.rolling(n, min_periods=n).mean() - 1
        else:
            out = first
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def zscored(values: pd.Series, window: int) -> pd.Series:
    """Rolling z-score over the last `window` rows, expanding from Z_MIN_ROWS rows; clipped."""
    if window <= 0 or values.empty:
        return values
    rolling = values.rolling(window, min_periods=min(Z_MIN_ROWS, window))
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (values - rolling.mean()) / rolling.std()
    return z.replace([np.inf, -np.inf], np.nan).dropna().clip(-Z_CLIP, Z_CLIP)


def cadence_spacing(cadence: np.ndarray, cutoff: np.ndarray) -> np.ndarray:
    """Median days between the source's rows dated on or before each cutoff (1 until two rows)."""
    days = np.unique(cadence[~np.isnat(cadence)])
    gaps = np.diff(days).astype(float)
    if not len(gaps):
        return np.ones(len(cutoff))
    medians = pd.Series(gaps).expanding().median().to_numpy()
    index = np.searchsorted(days, cutoff, side='right') - 2
    return np.where(index >= 0, medians[np.clip(index, 0, len(medians) - 1)], 1.0)


def align(native: pd.Series, sessions: np.ndarray, lag_days: int, cadence: Optional[np.ndarray] = None):
    """Values usable at each session: the latest D with D + lag < T, unless stale.

    Staleness uses the median spacing of the source's rows (`cadence`, default the native
    dates) dated on or before each session's cutoff, so later rows never change it.
    """
    n = len(sessions)
    values, present, used = np.zeros(n), np.zeros(n, bool), np.full(n, NO_DAY)
    if native is None or native.empty:
        return values, present, used
    dates = index_days(native)
    data = native.to_numpy(float)
    cutoff = sessions - np.timedelta64(lag_days + 1, 'D')
    position = np.searchsorted(dates, cutoff, side='right') - 1
    found = position >= 0
    used[found] = dates[position[found]]
    limit = lag_days + 3 * cadence_spacing(dates if cadence is None else cadence, cutoff) + 3
    age = np.full(n, np.inf)
    age[found] = (sessions[found] - used[found]).astype(int)
    present = found & (age <= limit)
    values[present] = data[position[present]]
    return values, present, used


def gift_overnight_native(store: Store) -> Optional[pd.Series]:
    """log(full-day close / session-1 close), nearest expiry in both files: the move after NSE's close."""
    def closes(frame):
        if frame is None or not {'Date', 'Expiry', 'Close'} <= set(frame.columns):
            return None
        out = pd.DataFrame({'Date': pd.to_datetime(frame['Date'], errors='coerce').dt.normalize(),
                            'Expiry': pd.to_datetime(frame['Expiry'], errors='coerce').dt.normalize(),
                            'Close': pd.to_numeric(frame['Close'], errors='coerce')})
        return out[out['Close'] > 0].dropna()
    full, session1 = closes(store.gift('GIFTNIFTY')), closes(store.gift('GIFTNIFTY_S1'))
    if full is None or session1 is None:
        return None
    both = full.merge(session1, on=['Date', 'Expiry'], suffixes=('_full', '_s1'))
    both = both[both['Expiry'] >= both['Date']].sort_values(['Date', 'Expiry'])
    if both.empty:
        return None
    nearest = both.groupby('Date').first()
    return pd.Series(np.log(nearest['Close_full'] / nearest['Close_s1']).to_numpy(float),
                     index=pd.DatetimeIndex(nearest.index)).dropna()


def option_day_features(day: pd.DataFrame, spot: float) -> dict:
    """PCR, Max Pain and OI walls of one date's nearest expiry (OI only: lot-size proof)."""
    calls = day[day['Option type'] == 'CE'].groupby('Strike Price')['Open Int'].sum()
    puts = day[day['Option type'] == 'PE'].groupby('Strike Price')['Open Int'].sum()
    out = {'pcr': np.nan, 'maxpain_gap': np.nan, 'call_wall_gap': np.nan, 'put_wall_gap': np.nan}
    if calls.sum() > 0:
        out['pcr'] = puts.sum() / calls.sum()
    if not np.isfinite(spot) or spot <= 0 or (calls.empty and puts.empty):
        return out
    # Max Pain: the settlement strike with the smallest payout by option writers (Option-OGN.py).
    strikes = np.union1d(calls.index.to_numpy(float), puts.index.to_numpy(float))
    call_pain = (np.maximum(strikes[:, None] - calls.index.to_numpy(float), 0) * calls.to_numpy()).sum(axis=1)
    put_pain = (np.maximum(puts.index.to_numpy(float) - strikes[:, None], 0) * puts.to_numpy()).sum(axis=1)
    out['maxpain_gap'] = strikes[np.argmin(call_pain + put_pain)] / spot - 1
    above = calls[calls.index >= spot]
    below = puts[puts.index <= spot]
    if not above.empty and above.max() > 0:
        out['call_wall_gap'] = above.idxmax() / spot - 1
    if not below.empty and below.max() > 0:
        out['put_wall_gap'] = below.idxmax() / spot - 1
    return out


OPTION_COLUMNS = ['Date', 'Expiry', 'Instrument', 'Strike Price', 'Option type', 'Open Int',
                  'BizDt', 'FininstrmActlXpryDt', 'UndrlygPric']


def _option_rows(path: Path, since: Optional[np.datetime64]):
    """(each date's nearest-expiry option rows, each expiry's first listing date).

    Reads one row group at a time, so a large F&O file never loads whole, applying OGN's
    date fixes and legacy instrument codes. With `since`, row groups ending more than a year
    before it are skipped (NSE swapped day and month in some UDiFF dates).
    """
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    columns = [c for c in OPTION_COLUMNS if c in names]
    position = names.index('Date')
    start = None if since is None else since - np.timedelta64(366, 'D')
    nearest_parts, listing_parts = [], []
    for group in range(parquet.num_row_groups):
        if start is not None:
            statistics = parquet.metadata.row_group(group).column(position).statistics
            if statistics is not None and statistics.has_min_max:
                top = np.datetime64(str(statistics.max)[:10], 'D')
                if top < start:
                    continue
        frame = parquet.read_row_group(group, columns=columns).to_pandas()
        frame['Date'] = OGN.corrected_dates(frame, 'Date', errors='coerce').dt.normalize()
        frame['Expiry'] = OGN.corrected_dates(frame, 'Expiry', errors='coerce').dt.normalize()
        instrument = frame['Instrument'].astype(str).str.strip().replace(OGN.UDIFF_INSTRUMENTS)
        frame = frame[instrument.str.startswith('OPT') & frame['Date'].notna() & frame['Expiry'].notna()]
        if since is not None:
            frame = frame[frame['Date'] > pd.Timestamp(str(since))]
        if frame.empty:
            continue
        listing_parts.append(frame.groupby('Expiry')['Date'].min())
        live = frame[frame['Expiry'] > frame['Date']]
        live = live[live['Expiry'] == live.groupby('Date')['Expiry'].transform('min')]
        keep = ['Date', 'Expiry', 'Strike Price', 'Option type', 'Open Int'] + (
            ['UndrlygPric'] if 'UndrlygPric' in live.columns else [])
        nearest_parts.append(live[keep])
    if not nearest_parts:
        return pd.DataFrame(), pd.Series(dtype='datetime64[ns]')
    rows = pd.concat(nearest_parts, ignore_index=True)
    rows = rows[rows['Expiry'] == rows.groupby('Date')['Expiry'].transform('min')]
    rows = rows.assign(**{'Option type': rows['Option type'].astype(str).str.strip().str.upper(),
                          'Strike Price': pd.to_numeric(rows['Strike Price'], errors='coerce'),
                          'Open Int': pd.to_numeric(rows['Open Int'], errors='coerce').fillna(0.0)})
    if 'UndrlygPric' in rows.columns:
        rows['UndrlygPric'] = pd.to_numeric(rows['UndrlygPric'], errors='coerce')
    listing = pd.concat(listing_parts).groupby(level=0).min()
    return rows, listing


def option_data(symbol: str, prices: Prices, refresh: bool = False):
    """(per-date option features, expiry calendar with listing dates), cached per ticker.

    The cache is keyed by the F&O file's size and mtime. When the file changes, dates after
    the cache's last date minus OPTION_CACHE_OVERLAP_DAYS are recomputed, so late revisions
    are picked up; `refresh` (--rebuild) recomputes everything. The first run reads the whole file.
    """
    path = OGN.DERIVATIVES_PROCESSED / f'{symbol}.parquet'
    if not path.exists():
        return None, None
    stat = path.stat()
    key = {'size': stat.st_size, 'mtime': stat.st_mtime_ns, 'version': FEATURE_VERSION}
    feature_path = bayes_dir('Cache', f'{symbol}_options.parquet')
    expiry_path = bayes_dir('Cache', f'{symbol}_expiries.parquet')
    meta_path = bayes_dir('Cache', f'{symbol}_options.json')
    cached_features = cached_expiries = None
    meta = {}
    if not refresh and feature_path.exists() and expiry_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            cached_features = pd.read_parquet(feature_path)
            cached_expiries = pd.read_parquet(expiry_path)
        except Exception:
            cached_features = cached_expiries = None
            meta = {}
    if cached_features is not None and all(meta.get(k) == v for k, v in key.items()):
        return cached_features, cached_expiries
    since = None
    if cached_features is not None and meta.get('version') == FEATURE_VERSION and meta.get('last'):
        since = np.datetime64(meta['last'], 'D') - np.timedelta64(OPTION_CACHE_OVERLAP_DAYS, 'D')
        cached_features = cached_features[pd.to_datetime(cached_features['Date']) <= pd.Timestamp(str(since))]
    say(f"  Reading {path.name} for option-chain inputs"
        f"{f' after {since}' if since is not None else ' (first run: the whole file)'}...")
    nearest, first_listed = _option_rows(path, since)
    spot_of_day = pd.Series(prices.close, index=pd.DatetimeIndex(prices.dates))
    rows = []
    for date, day in (nearest.groupby('Date', sort=True) if not nearest.empty else []):
        underlying = day.get('UndrlygPric')
        spot = underlying.median() if underlying is not None and underlying.notna().any() else np.nan
        if not np.isfinite(spot) or spot <= 0:
            spot = float(spot_of_day.get(date, np.nan))
        rows.append({'Date': date, **option_day_features(day, spot)})
    features = pd.DataFrame(rows, columns=['Date', 'pcr', 'maxpain_gap', 'call_wall_gap', 'put_wall_gap'])
    listing = pd.DataFrame({'Expiry': first_listed.index, 'Listed': first_listed.to_numpy()})
    if cached_features is not None and since is not None:
        features = pd.concat([cached_features, features], ignore_index=True)
        listing = pd.concat([cached_expiries, listing], ignore_index=True)
    features = (features.assign(Date=pd.to_datetime(features['Date']))
                .drop_duplicates('Date', keep='last').sort_values('Date').reset_index(drop=True))
    listing = (listing.assign(Expiry=pd.to_datetime(listing['Expiry']), Listed=pd.to_datetime(listing['Listed']))
               .groupby('Expiry', as_index=False)['Listed'].min().sort_values('Expiry'))
    if not features.empty:
        key['last'] = day_text(features['Date'].max().to_datetime64())
        write_atomic(feature_path, lambda p: features.to_parquet(p, index=False))
        write_atomic(expiry_path, lambda p: listing.to_parquet(p, index=False))
        write_atomic(meta_path, lambda p: p.write_text(json.dumps(key)))
    return (features if not features.empty else None), (listing if not listing.empty else None)


def series_parts(symbols: Sequence[str], columns: Sequence[str]) -> List[Tuple[Optional[str], str]]:
    """(symbol, column) of each source series: a pair takes a second symbol, a second column, or both."""
    parts = [(symbols[0] if symbols else None, columns[0])]
    if len(symbols) == 2 or len(columns) == 2:
        parts.append((symbols[-1] if symbols else None, columns[-1]))
    return parts


def native_series(spec: InputSpec, store: Store, prices: Prices, gift: Optional[pd.Series],
                  options: Optional[pd.DataFrame]) -> Optional[Tuple[pd.Series, np.ndarray]]:
    """(the spec's values on its source's own dates, transformed and z-scored; the dates of the
    source's rows, for staleness), or None without data."""
    if spec.source == 'gift':
        raw = gift
    elif spec.source == 'options':
        raw = None if options is None else options.set_index('Date')[spec.transform].dropna()
    else:
        series = []
        for symbol, column in series_parts(spec.symbols, spec.columns):
            if spec.source == 'target':
                series.append(prices.series())
            elif spec.source in ('index', 'equity'):
                loaded = load_prices(store, symbol, spec.source)
                series.append(None if loaded is None else loaded.series())
            else:
                frame = store.macro(symbol) if spec.source == 'macro' else store.participant_oi(symbol)
                series.append(series_of(frame, column) if frame is not None and column in frame.columns
                              else None)
        if any(item is None or item.empty for item in series):
            return None
        raw = transformed(spec, series[0], series[1] if len(series) == 2 else None)
    if raw is None or raw.empty:
        return None
    return zscored(raw, spec.zwindow), index_days(raw)


def expiry_flags(spec: InputSpec, sessions: np.ndarray, expiries: Optional[pd.DataFrame],
                 calendar: Calendar):
    """expiry_day and dte from expiries listed in F&O rows dated before each session."""
    n = len(sessions)
    if expiries is None or expiries.empty:
        return None
    expiry = as_days(expiries['Expiry'])
    listed = as_days(expiries['Listed'])
    valid = (listed[None, :] < sessions[:, None]) & (expiry[None, :] >= sessions[:, None])
    has = valid.any(axis=1)
    following = np.where(valid, expiry[None, :], FAR_DAY).min(axis=1)
    values = np.zeros(n)
    if spec.transform == 'expiry_day':
        values[has] = (following[has] == sessions[has]).astype(float)
    else:
        for i in np.flatnonzero(has):
            values[i] = min(calendar.count(sessions[i], following[i]), DTE_CAP) / DTE_CAP
    return values, has


def event_flags(spec: InputSpec, store: Store, sessions: np.ndarray, previous: np.ndarray):
    """overnight (an event since the last session) and on_day (a scheduled event on the session)."""
    calendar = store.calendar('MACRO_EVENTS')
    if calendar is None:
        return None
    rows = calendar[calendar['Symbol'].astype(str).str.upper().isin(spec.symbols)]
    if rows.empty:
        return None
    days = as_days(rows['Date'])
    described = rows['Description'] if 'Description' in rows.columns else pd.Series('', index=rows.index)
    scheduled = ~described.astype(str).str.contains('unscheduled|off-cycle', case=False,
                                                    regex=True).to_numpy()
    keep = ~np.isnat(days)
    days, scheduled = days[keep], scheduled[keep]
    first = days.min()
    if spec.transform == 'on_day':
        values = np.isin(sessions, np.unique(days[scheduled])).astype(float)
        present = sessions >= first
    else:
        ordered = np.sort(days)
        count = (np.searchsorted(ordered, sessions, 'left')
                 - np.searchsorted(ordered, previous, 'left'))
        values = (count > 0).astype(float)
        present = sessions > first
    return np.where(present, values, 0.0), present


@dataclass
class FeatureTable:
    """Every CSV row's value at each session (0 where absent) and whether it was present."""
    specs: List[InputSpec]
    values: np.ndarray         # (sessions, inputs)
    present: np.ndarray        # bool
    used: np.ndarray           # date of the value used (datetime64[D], NaT when none)
    no_data: List[bool]        # no data at all for this ticker
    last_spacing: np.ndarray   # median days between the source's rows, as of the last session
    intraday: np.ndarray       # Yahoo inputs: a bar dated today may still be forming

    def start(self, j: int, sessions: np.ndarray) -> Optional[np.datetime64]:
        """The input's first present session: its start date."""
        hits = np.flatnonzero(self.present[:, j])
        return sessions[hits[0]] if len(hits) else None


def build_features(specs: List[InputSpec], store: Store, prices: Prices, calendar: Calendar,
                   sessions: np.ndarray, options, expiries) -> FeatureTable:
    n, k = len(sessions), len(specs)
    values, present = np.zeros((n, k)), np.zeros((n, k), bool)
    used = np.full((n, k), NO_DAY)
    no_data = [False] * k
    last_spacing = np.full(k, np.nan)
    intraday = np.array([spec.source == 'macro' and any(
        last_text(store.macro(symbol), 'Source').startswith('YAHOO') for symbol in spec.symbols) for spec in specs], bool)
    previous = np.r_[sessions[:1] - np.timedelta64(3, 'D'), sessions[:-1]]
    gift = gift_overnight_native(store) if any(s.source == 'gift' for s in specs) else None
    for j, spec in enumerate(specs):
        if spec.source == 'expiry':
            out = expiry_flags(spec, sessions, expiries, calendar)
        elif spec.source == 'events':
            out = event_flags(spec, store, sessions, previous)
        else:
            found = native_series(spec, store, prices, gift, options)
            out = None
            if found is not None and not found[0].empty:
                native, cadence = found
                column, mask, dates = align(native, sessions, spec.lag_days, cadence)
                if spec.source == 'gift':
                    # The move after an earlier session's close was already priced by the session after it.
                    mask &= dates >= previous
                used[:, j] = dates
                last_spacing[j] = cadence_spacing(cadence, sessions[-1:] - np.timedelta64(spec.lag_days + 1, 'D'))[0]
                out = column, mask
        if out is None:
            no_data[j] = True
            continue
        values[:, j] = np.where(out[1], out[0], 0.0)
        present[:, j] = out[1]
        if spec.flag:
            used[out[1], j] = sessions[out[1]]
    return FeatureTable(specs, values, present, used, no_data, last_spacing, intraday)


# ── Weekly blocks and outcomes (section 3) ──────────────────────────────────

def weekly_blocks(sessions: np.ndarray, expiries: Optional[pd.DataFrame], calendar: Calendar):
    """Each session's block end and h, the sessions from it to the end, both included.

    Blocks partition the sessions, so no two blocks share a day. A block's end is fixed at its first
    session S from expiries listed before S: the first weekly expiry at most 7 days ahead, else the
    last session of S's Friday-ending week. The next block starts right after it.
    """
    n = len(sessions)
    ends = np.full(n, NO_DAY)
    left = np.zeros(n, int)
    expiry = listed = np.array([], dtype='datetime64[D]')
    if expiries is not None and len(expiries):
        expiry, listed = as_days(expiries['Expiry']), as_days(expiries['Listed'])
        order = np.argsort(expiry, kind='stable')
        expiry, listed = expiry[order], listed[order]
    day_of_week = weekday_of(sessions)
    i = 0
    while i < n:
        start = sessions[i]
        known = expiry[listed < start]
        weekly = known[1:][np.diff(known).astype(int) <= WEEKLY_EXPIRY_GAP_DAYS]
        ahead = weekly[(weekly >= start) & ((weekly - start).astype(int) <= 7)]
        if len(ahead):
            end = ahead[0]
        elif day_of_week[i] > 4:
            end = start                       # a weekend special session closes its own block
        else:
            friday = start + np.timedelta64(int(4 - day_of_week[i]), 'D')
            end = max(calendar.last_on_or_before(friday), start)
        j = int(np.searchsorted(sessions, end, 'right'))
        ends[i:j] = end
        left[i:j] = [calendar.count(day, end) + 1 for day in sessions[i:j]]
        i = j
    return ends, left


def ewma_vol(move: np.ndarray, n: int) -> np.ndarray:
    """Volatility known before each session's open (returns through the previous session)."""
    vol = np.full(n, np.nan)
    variance, seen = np.nan, 0
    for t in range(n):
        if seen >= VOL_WARMUP:
            vol[t] = math.sqrt(variance)
        if t < len(move) and np.isfinite(move[t]):
            r2 = move[t] * move[t]
            variance = r2 if seen == 0 else EWMA_LAMBDA * variance + (1 - EWMA_LAMBDA) * r2
            seen += 1
    return vol


@dataclass
class Rows:
    """A model's training rows, by decision and resolution session."""
    dec: np.ndarray
    res: np.ndarray
    y: np.ndarray              # 1 when up
    u: np.ndarray              # volatility-scaled move; NaN when the volatility isn't known yet
    r: np.ndarray              # log move


def build_rows(prices: Prices, vol: np.ndarray, ends: np.ndarray, left: np.ndarray) -> Dict[str, Rows]:
    n = len(prices.dates)
    gap = np.r_[False, np.diff(prices.dates).astype(int) > STORE_GAP_DAYS]
    outcome = np.where(gap, np.nan, prices.move)
    collected = {m: [] for m in MODEL_IDS + (LONG_BLOCK,)}
    with np.errstate(divide='ignore', invalid='ignore'):
        open_move = np.log(prices.close / prices.open)
    end_index = np.searchsorted(prices.dates, ends[:n])
    finite = np.isfinite(outcome)
    for t in range(n):
        if finite[t]:
            collected['A'].append((t, t, outcome[t], 1.0))
        if np.isfinite(open_move[t]) and prices.open[t] > 0:
            collected['B'].append((t, t, open_move[t], 1.0))
        e, h = end_index[t], int(left[t])
        if h > 1 and e < n and prices.dates[e] == ends[t] and finite[t:e + 1].all():   # h = 1: A's row
            model = f'W{h}' if h <= MAX_WEEK_SESSIONS else LONG_BLOCK
            collected[model].append((t, e, float(np.sum(outcome[t:e + 1])), math.sqrt(h)))
    rows = {}
    for model, items in collected.items():
        if items:
            dec, res, move, root_h = (np.array(column) for column in zip(*items))
        else:
            dec = res = np.array([], int)
            move = root_h = np.array([], float)
        dec, res = dec.astype(int), res.astype(int)
        with np.errstate(divide='ignore', invalid='ignore'):
            u = move / (vol[dec] * root_h) if len(dec) else move
        order = np.argsort(res, kind='stable')
        rows[model] = Rows(dec[order], res[order], (move[order] > 0).astype(float),
                           np.where(np.isfinite(u), u, np.nan)[order], move[order])
    return rows


def schedule_flags(sessions: np.ndarray) -> np.ndarray:
    """True before the first session of each month (or week): the scheduled retrain."""
    days = sessions.astype(np.int64)
    if RETRAIN_EVERY == 'week':
        key = (days + 3) // 7
    else:
        months = sessions.astype('datetime64[M]').astype(np.int64)
        key = months
    return np.r_[True, key[1:] != key[:-1]]


def vix_shock_days(store: Store) -> np.ndarray:
    """India VIX dates whose one-day log jump exceeds VIX_SHOCK_Z trailing standard deviations."""
    frame = store.macro('INDIAVIX')
    if frame is None:
        return np.array([], dtype='datetime64[D]')
    level = series_of(frame, 'Value')
    level = level[level > 0]
    change = np.log(level / level.shift(1)).dropna()
    spread = change.shift(1).rolling(VIX_SHOCK_WINDOW, min_periods=60).std()
    z = change / spread
    return change.index[(z > VIX_SHOCK_Z).to_numpy()].to_numpy(dtype='datetime64[ns]').astype('datetime64[D]')


def intervention_flags(sessions: np.ndarray, shocks: np.ndarray):
    """Sessions before whose open older rows lose weight and every model retrains (section 5f)."""
    n = len(sessions)
    flags = np.zeros(n, bool)
    reasons = [''] * n
    events = [(np.datetime64(day, 'D'), label, 'left') for day, label in STRUCTURAL_BREAKS]
    events += [(day, f'India VIX shock on {day_text(day)}', 'right') for day in shocks]
    for day, label, side in events:
        i = int(np.searchsorted(sessions, day, side))
        if 1 <= i < n:
            flags[i] = True
            reasons[i] = f'{reasons[i]}; {label}' if reasons[i] else label
    return flags, reasons, np.cumsum(flags)


# ── Particle clouds (section 5) ─────────────────────────────────────────────

def decay_rate(model: str) -> float:
    half_life = HALF_LIFE_SESSIONS_DAY if model in DAY_MODELS else HALF_LIFE_SESSIONS_WEEK
    return 0.5 ** (1.0 / half_life)


def window_sessions(model: str) -> int:
    return WINDOW_SESSIONS_DAY if model in DAY_MODELS else WINDOW_SESSIONS_WEEK


def group_of(model: str) -> str:
    return 'day' if model in DAY_MODELS else 'week'


def logit_loglik(linear, y):
    """log P(y | linear predictor) of the logistic model; broadcasts."""
    return -np.logaddexp(0.0, -(2.0 * y - 1.0) * linear)


def t_constant(df: float) -> float:
    return special.gammaln((df + 1) / 2) - special.gammaln(df / 2) - 0.5 * math.log(df * math.pi)


def studt_loglik(mean, log_scale, u):
    """log density of u under Student-t(RETURN_T_DF) errors; broadcasts."""
    df = RETURN_T_DF
    e = (u - mean) * np.exp(-log_scale)
    return t_constant(df) - 0.5 * (df + 1.0) * np.log1p(e * e / df) - log_scale


def positive_definite(matrix: np.ndarray) -> np.ndarray:
    """Adds the smallest multiple of I that makes a symmetric matrix positive definite."""
    matrix = 0.5 * (matrix + matrix.T)
    low = float(np.linalg.eigvalsh(matrix).min())
    floor = 1e-9 * max(1.0, float(np.abs(np.diag(matrix)).max()))
    if low < floor:
        matrix = matrix + (floor - low) * np.eye(len(matrix))
    return matrix


def safe_cholesky(matrix: np.ndarray) -> np.ndarray:
    scale = max(1e-12, float(np.mean(np.abs(np.diag(matrix)))))
    jitter = 0.0
    for _ in range(12):
        try:
            return np.linalg.cholesky(matrix + jitter * np.eye(len(matrix)))
        except np.linalg.LinAlgError:
            jitter = scale * 1e-10 if jitter == 0 else jitter * 10
    return np.diag(np.sqrt(np.maximum(np.diag(matrix), scale * 1e-6)))


def mvt_sample(rng, mode, chol, df, n):
    z = rng.standard_normal((n, len(mode)))
    g = rng.chisquare(df, n)
    return mode + (z @ chol.T) * np.sqrt(df / g)[:, None]


def mvt_logpdf(x, mode, chol, df):
    k = len(mode)
    solved = solve_triangular(chol, (x - mode).T, lower=True)
    distance = np.sum(solved * solved, axis=0)
    return (special.gammaln((df + k) / 2) - special.gammaln(df / 2) - 0.5 * k * math.log(df * math.pi)
            - float(np.sum(np.log(np.diag(chol)))) - 0.5 * (df + k) * np.log1p(distance / df))


def logit_mode(x, y, w, sd):
    """Mode of the weighted logistic posterior and the Hessian of -log posterior there (Newton)."""
    precision = 1.0 / sd ** 2
    theta = np.zeros(x.shape[1])

    def objective(values):
        return float(w @ logit_loglik(x @ values, y)) - 0.5 * float(precision @ (values ** 2))

    best = objective(theta)
    for _ in range(100):
        p = special.expit(x @ theta)
        gradient = x.T @ (w * (y - p)) - precision * theta
        hessian = (x.T * (w * p * (1 - p))) @ x + np.diag(precision)
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while True:
            candidate = theta + size * step
            value = objective(candidate)
            if value >= best - 1e-12 or size < 1e-8:
                break
            size *= 0.5
        theta, best = candidate, value
        if np.max(np.abs(size * step)) < 1e-10:
            break
    p = special.expit(x @ theta)
    return theta, (x.T * (w * p * (1 - p))) @ x + np.diag(precision)


def studt_mode(x, u, w, sd):
    """Mode of the weighted Student-t posterior (L-BFGS-B) and a finite-difference Hessian."""
    df, k = RETURN_T_DF, x.shape[1]
    precision = 1.0 / sd ** 2

    def negative(values):
        beta, log_scale = values[:k], float(np.clip(values[k], -30, 30))
        scale = math.exp(log_scale)
        e = (u - x @ beta) / scale
        q = 1.0 + e * e / df
        value = float(w @ (-0.5 * (df + 1) * np.log(q) - log_scale)) - 0.5 * float(precision @ (values ** 2))
        g_beta = x.T @ (w * (df + 1) * e / (df * q)) / scale
        g_scale = float(w @ ((df + 1) * e * e / (df * q) - 1.0))
        return -value, -(np.r_[g_beta, g_scale] - precision * values)

    start = np.zeros(k + 1)
    total = float(w.sum())
    if total > 0 and len(u) > 1:
        mean = float(w @ u) / total
        variance = float(w @ (u - mean) ** 2) / total
        if variance > 0:
            start[k] = float(np.clip(0.5 * math.log(variance), -3, 3))
    result = optimize.minimize(negative, start, jac=True, method='L-BFGS-B',
                               options={'maxiter': 2000, 'gtol': 1e-10, 'ftol': 1e-15})
    mode = result.x
    hessian = np.zeros((k + 1, k + 1))
    for j in range(k + 1):
        step = 1e-5 * max(1.0, abs(mode[j]))
        up, down = mode.copy(), mode.copy()
        up[j] += step
        down[j] -= step
        hessian[:, j] = (negative(up)[1] - negative(down)[1]) / (2 * step)
    return mode, 0.5 * (hessian + hessian.T)


def weighted_quantiles(values, weights, probs):
    order = np.argsort(values, kind='stable')
    ordered, w = values[order], weights[order]
    position = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(probs, position, ordered)


def mixture_t_quantiles(mean, scale, weights, probs, df):
    """Quantiles of a weighted mixture of Student-t distributions, by root-finding on its CDF."""
    def cdf(q):
        return float(weights @ special.stdtr(df, (q - mean) / scale))
    low = float(np.min(mean - 80 * scale))
    high = float(np.max(mean + 80 * scale))
    return [optimize.brentq(lambda q, p=p: cdf(q) - p, low, high, xtol=1e-12, rtol=1e-12, maxiter=500)
            for p in probs]


def signal_tag(low: float, high: float) -> str:
    if high - low > MAX_WIDTH:
        return 'GRAY'
    if low > LONG_LOWER:
        return 'GREEN'
    if high < SHORT_UPPER:
        return 'RED'
    return 'GRAY'


def tag_reason(low: float, high: float) -> str:
    """Why signal_tag gives its tag, in words."""
    if high - low > MAX_WIDTH:
        return f"interval {100 * (high - low):.1f} pts wide, over the {100 * MAX_WIDTH:g}-pt limit"
    if low > LONG_LOWER:
        return f"whole interval above {100 * LONG_LOWER:g}%"
    if high < SHORT_UPPER:
        return f"whole interval below {100 * SHORT_UPPER:g}%"
    return f"interval not wholly above {100 * LONG_LOWER:g}% or below {100 * SHORT_UPPER:g}%"


class Cloud:
    """Weighted particles for one posterior: direction (logistic) or move (Student-t).

    Columns: intercept, one coefficient per input, and (move) the log scale. B holds the
    log density of the block drawn at the last retrain; coefficients of inputs absent from
    that window were drawn from their prior on their own streams, so they cancel out of the
    weights: log w = log p0(drawn block) + D - B.
    """

    def __init__(self, kind: str, n_inputs: int):
        self.kind = kind
        self.n_beta = 1 + n_inputs
        self.size = self.n_beta + (1 if kind == 'move' else 0)
        sd = np.full(self.size, PRIOR_SD if kind == 'dir' else RETURN_PRIOR_SD, dtype=float)
        if kind == 'move':
            sd[-1] = LOG_SIGMA_PRIOR_SD
        self.prior_sd = sd
        self.theta = np.zeros((0, self.size))
        self.D = np.zeros(0)
        self.B = np.zeros(0)
        self.drawn = np.zeros(self.size, bool)
        self.last_t = None
        self.info = {}

    @property
    def ready(self) -> bool:
        return len(self.theta) > 0

    def _log_prior(self, theta, columns):
        sd = self.prior_sd[columns]
        return (-0.5 * np.sum((theta[:, columns] / sd) ** 2, axis=1)
                - float(np.sum(np.log(sd))) - 0.5 * len(columns) * math.log(2 * math.pi))

    def log_weights(self):
        return self._log_prior(self.theta, np.flatnonzero(self.drawn)) + self.D - self.B

    def weights(self):
        lw = self.log_weights()
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.weights()
        return float(1.0 / np.sum(w * w))

    def _window_loglik(self, theta, design, beta_columns, target, w):
        linear = design[:, beta_columns] @ theta[:, beta_columns].T
        if self.kind == 'dir':
            return w @ logit_loglik(linear, target[:, None])
        return w @ studt_loglik(linear, theta[:, -1][None, :], target[:, None])

    def retrain(self, design, target, w, present, seed, names):
        """Rebuilds the cloud from window rows alone (section 5b)."""
        n = N_PARTICLES
        beta_present = np.r_[True, present]
        drawn = np.r_[beta_present, True] if self.kind == 'move' else beta_present
        columns = np.flatnonzero(drawn)
        beta_columns = np.flatnonzero(beta_present)
        x = design[:, beta_columns]
        if self.kind == 'dir':
            mode, hessian = logit_mode(x, target, w, self.prior_sd[columns])
        else:
            mode, hessian = studt_mode(x, target, w, self.prior_sd[columns])
        covariance = PROPOSAL_SCALE ** 2 * np.linalg.inv(positive_definite(hessian))
        chol = safe_cholesky(0.5 * (covariance + covariance.T))
        rng = rng_for(*seed)
        theta = np.zeros((n, self.size))
        theta[:, columns] = mvt_sample(rng, mode, chol, PROPOSAL_DF, n)
        B = mvt_logpdf(theta[:, columns], mode, chol, PROPOSAL_DF)
        streams = {c: rng_for(*seed, 'absent', names[c - 1])
                   for c in range(1, self.n_beta) if not beta_present[c]}
        for c, stream in streams.items():
            theta[:, c] = self.prior_sd[c] * stream.standard_normal(n)
        self.theta, self.B, self.drawn = theta, B, drawn
        self.D = self._window_loglik(theta, design, beta_columns, target, w)
        before = self.ess()
        acceptance = None
        if before < 0.5 * n:
            acceptance = self._resample_move(rng, streams, design, beta_columns, columns, target, w)
        self.info = {'ess_before': before, 'ess_after': self.ess(), 'acceptance': acceptance,
                     'rows': int(len(target))}

    def _resample_move(self, rng, streams, design, beta_columns, columns, target, w):
        n = len(self.theta)
        positions = (rng.random() + np.arange(n)) / n
        picked = np.minimum(np.searchsorted(np.cumsum(self.weights()), positions), n - 1)
        theta, D = self.theta[picked].copy(), self.D[picked].copy()
        for c, stream in streams.items():
            theta[:, c] = self.prior_sd[c] * stream.standard_normal(n)
        k = len(columns)
        spread = np.atleast_2d(np.cov(theta[:, columns], rowvar=False)) * (2.38 ** 2 / k)
        chol = safe_cholesky(spread + 1e-12 * max(1.0, float(np.trace(spread)) / k) * np.eye(k))
        current = self._log_prior(theta, columns) + D
        accepted = 0.0
        for _ in range(MOVE_STEPS):
            proposal = theta.copy()
            proposal[:, columns] += rng.standard_normal((n, k)) @ chol.T
            D_new = self._window_loglik(proposal, design, beta_columns, target, w)
            log_target = self._log_prior(proposal, columns) + D_new
            take = np.log(rng.random(n)) < log_target - current
            theta[take], D[take], current[take] = proposal[take], D_new[take], log_target[take]
            accepted += float(take.mean())
        self.theta, self.D = theta, D
        self.B = current.copy()
        return accepted / MOVE_STEPS

    def decay_to(self, t: int, delta: float):
        if self.last_t is not None and t > self.last_t:
            self.D *= delta ** (t - self.last_t)
        self.last_t = t

    def linear(self, x, mask):
        beta_columns = np.r_[0, 1 + np.flatnonzero(mask)]
        return self.theta[:, beta_columns] @ np.r_[1.0, x[mask]]

    def add(self, x, mask, value):
        """Reweights by one new row (section 5a): exact, and it touches only that row."""
        linear = self.linear(x, mask)
        if self.kind == 'dir':
            self.D += logit_loglik(linear, value)
        else:
            self.D += studt_loglik(linear, self.theta[:, -1], value)

    def predict_up(self, x, mask):
        p = special.expit(self.linear(x, mask))
        w = self.weights()
        tail = (1 - CREDIBLE) / 2
        low, high = weighted_quantiles(p, w, [tail, 1 - tail])
        return float(w @ p), float(low), float(high)

    def predict_move(self, x, mask):
        mean = self.linear(x, mask)
        scale = np.exp(self.theta[:, -1])
        tail = (1 - CREDIBLE) / 2
        return mixture_t_quantiles(mean, scale, self.weights(), [tail, 1 - tail], RETURN_T_DF)

    def coef_stats(self):
        w = self.weights()
        mean = w @ self.theta
        return mean, np.sqrt(np.maximum(w @ (self.theta - mean) ** 2, 0.0))


class BaseRate:
    """Beta(1, 1) up-rate with the same row weights (benchmark only)."""

    def __init__(self):
        self.a = self.b = 0.0
        self.last_t = None

    def reset(self, a, b, t):
        self.a, self.b, self.last_t = a, b, t

    def decay_to(self, t, delta):
        if self.last_t is not None and t > self.last_t:
            factor = delta ** (t - self.last_t)
            self.a *= factor
            self.b *= factor
        self.last_t = t

    def add(self, y):
        self.a += y
        self.b += 1.0 - y

    @property
    def remembered(self) -> float:
        return self.a + self.b

    def predict(self) -> float:
        return (1.0 + self.a) / (2.0 + self.a + self.b)


class ModelState:
    def __init__(self, model: str, n_inputs: int):
        self.dir = Cloud('dir', n_inputs)
        self.move = Cloud('move', n_inputs)
        self.base = BaseRate()


@dataclass
class EngineData:
    """What the session loop needs: sessions, schedule, the selected inputs and the rows."""
    ticker: str
    dates: np.ndarray          # stored sessions, then the next session
    n_hist: int
    schedule: np.ndarray
    interventions: np.ndarray
    reasons: List[str]
    C: np.ndarray              # interventions so far, by session
    vol: np.ndarray
    left: np.ndarray           # sessions left in the weekly block
    x: Dict[str, np.ndarray]
    m: Dict[str, np.ndarray]
    names: Dict[str, List[str]]
    rows: Dict[str, Rows]


def last_schedule_index(schedule: np.ndarray, upto: int) -> int:
    hits = np.flatnonzero(schedule[:upto + 1])
    return int(hits[-1]) if len(hits) else 0


class Engine:
    """The session loop shared by Module 1 and Module 2."""

    def __init__(self, data: EngineData):
        self.data = data
        self.models = {model: ModelState(model, data.x[group_of(model)].shape[1]) for model in MODEL_IDS}
        self.log: List[dict] = []
        self._resolving = {}
        for model, rows in data.rows.items():
            lookup = {}
            for position, res in enumerate(rows.res):
                lookup.setdefault(int(res), []).append(position)
            self._resolving[model] = lookup

    def window(self, model: str, tau: int, c_now: int):
        """Rows a retrain at session tau uses, and their weights."""
        rows = self.data.rows[model]
        index = np.flatnonzero((rows.res <= tau) & (rows.res > tau - window_sessions(model)))
        res = rows.res[index]
        weight = (decay_rate(model) ** (tau - res).astype(float)
                  * INTERVENTION_KEEP ** (c_now - self.data.C[res]).astype(float))
        return index, weight

    def evidence(self, model: str, tau: int) -> np.ndarray:
        """Weighted window rows where each input was present."""
        rows, group = self.data.rows[model], group_of(model)
        index, weight = self.window(model, tau, int(self.data.C[tau]))
        return weight @ self.data.m[group][rows.dec[index]].astype(float)

    def retrain(self, model: str, tau: int, c_now: int, reason: str, session: int,
                kinds=('dir', 'move', 'base')):
        data, rows, group = self.data, self.data.rows[model], group_of(model)
        index, weight = self.window(model, tau, c_now)
        x = data.x[group][rows.dec[index]]
        mask = data.m[group][rows.dec[index]]
        design = np.hstack([np.ones((len(index), 1)), x])
        state = self.models[model]
        stamp = day_text(data.dates[tau]) if tau >= 0 else 'start'
        for kind in kinds:
            if kind == 'base':
                y = rows.y[index]
                state.base.reset(float(weight @ y), float(weight @ (1 - y)), tau)
                continue
            target = rows.y[index] if kind == 'dir' else rows.u[index]
            keep = np.isfinite(target)
            cloud = state.dir if kind == 'dir' else state.move
            cloud.retrain(design[keep], target[keep], weight[keep], mask[keep].any(axis=0),
                          (data.ticker, model, kind, stamp, int(c_now), FEATURE_VERSION), data.names[group])
            cloud.last_t = tau
            self.log.append({'session': day_text(data.dates[session]), 'model': model, 'kind': kind,
                             'reason': reason, **cloud.info})

    def pre_open(self, t: int, start: bool = False) -> List[str]:
        data = self.data
        reasons = ['start'] if start else []
        if data.schedule[t] and not start:
            reasons.append('scheduled')
        if data.interventions[t]:
            reasons.append(data.reasons[t])
        if reasons:
            for model in MODEL_IDS:
                self.retrain(model, t - 1, int(data.C[t]), '; '.join(reasons), t)
        return reasons

    def after_close(self, t: int):
        data = self.data
        for model in MODEL_IDS:
            positions = self._resolving[model].get(t)
            if not positions:
                continue
            state, rows, group, delta = self.models[model], data.rows[model], group_of(model), decay_rate(model)
            for i in positions:
                x, mask = data.x[group][rows.dec[i]], data.m[group][rows.dec[i]]
                state.dir.decay_to(t, delta)
                state.dir.add(x, mask, rows.y[i])
                state.base.decay_to(t, delta)
                state.base.add(rows.y[i])
                if np.isfinite(rows.u[i]):
                    state.move.decay_to(t, delta)
                    state.move.add(x, mask, rows.u[i])
            for kind in ('dir', 'move'):
                cloud = getattr(state, kind)
                if cloud.ready and cloud.ess() < ESS_RETRAIN_FRACTION * N_PARTICLES:
                    self.retrain(model, t, int(data.C[t]), 'ESS', t, kinds=(kind,))

    def run(self, t0: int, t1: int, start: bool, on_session: Callable[[int], None] = None):
        for t in range(t0, t1 + 1):
            self.pre_open(t, start=start and t == t0)
            if on_session:
                on_session(t)
            if t < self.data.n_hist:
                self.after_close(t)

    def _predict(self, model, x, mask, scale, light):
        state = self.models[model]
        p, low, high = state.dir.predict_up(x, mask)
        item = {'model': model, 'p': p, 'low': low, 'high': high, 'tag': signal_tag(low, high)}
        if light:
            return item
        item['move_low'] = item['move_high'] = np.nan
        if state.move.ready and np.isfinite(scale) and scale > 0:
            u_low, u_high = state.move.predict_move(x, mask)
            item['move_low'], item['move_high'] = u_low * scale, u_high * scale
        mean, sd = state.dir.coef_stats()
        item.update(base=state.base.predict(), remembered=state.base.remembered, ess=state.dir.ess(),
                    coef_mean=mean, coef_sd=sd, contrib=mean[1:] * np.where(mask, x, 0.0),
                    x=x.copy(), mask=mask.copy())
        return item

    def predict(self, t: int, light: bool = False) -> dict:
        data = self.data
        out = {model: self._predict(model, data.x['day'][t], data.m['day'][t], data.vol[t], light)
               for model in DAY_MODELS}
        left = int(data.left[t])
        if left >= 2:                         # With one session left the block-end close is A's next close
            model = f'W{min(left, MAX_WEEK_SESSIONS)}'
            item = self._predict(model, data.x['week'][t], data.m['week'][t],
                                 data.vol[t] * math.sqrt(left), light)
            item['h'] = left
            out['W'] = item
        return out

    def forecast(self) -> Tuple[dict, List[str]]:
        """The next session's forecast; due retrains apply to a copy of the state."""
        t = self.data.n_hist
        saved, logged = copy.deepcopy(self.models), len(self.log)
        reasons = self.pre_open(t)
        out = self.predict(t)
        self.models = saved
        del self.log[logged:]
        return out, reasons

    def _label(self, t):
        return None if t is None else ('start' if t < 0 else day_text(self.data.dates[t]))

    def _index(self, label):
        if label is None:
            return None
        if label == 'start':
            return -1
        day = np.datetime64(label, 'D')
        position = int(np.searchsorted(self.data.dates, day))
        if position >= self.data.n_hist or self.data.dates[position] != day:
            raise KeyError(label)
        return position

    def export_state(self):
        arrays, models = {}, {}
        for model, state in self.models.items():
            entry = {}
            for kind in ('dir', 'move'):
                cloud = getattr(state, kind)
                for part in ('theta', 'D', 'B', 'drawn'):
                    arrays[f'{model}.{kind}.{part}'] = getattr(cloud, part)
                entry[kind] = self._label(cloud.last_t)
            arrays[f'{model}.base'] = np.array([state.base.a, state.base.b])
            entry['base'] = self._label(state.base.last_t)
            models[model] = entry
        return arrays, models

    def import_state(self, arrays, models):
        for model, state in self.models.items():
            for kind in ('dir', 'move'):
                cloud = getattr(state, kind)
                theta = arrays[f'{model}.{kind}.theta']
                if theta.ndim != 2 or theta.shape[1] != cloud.size:
                    raise ValueError(f'{model} {kind} has {theta.shape[1]} columns, expected {cloud.size}')
                cloud.theta = theta
                cloud.D = arrays[f'{model}.{kind}.D']
                cloud.B = arrays[f'{model}.{kind}.B']
                cloud.drawn = arrays[f'{model}.{kind}.drawn'].astype(bool)
                cloud.last_t = self._index(models[model][kind])
            a, b = arrays[f'{model}.base']
            state.base.reset(float(a), float(b), self._index(models[model]['base']))


# ── Everything a run needs, built once from the store ───────────────────────

@dataclass
class Bundle:
    symbol: str
    kind: str
    prices: Prices
    calendar: Calendar
    sessions: np.ndarray       # stored sessions, then the next session
    inputs_path: Path
    specs: List[InputSpec]
    notes: List[str]
    features: FeatureTable
    expiries: Optional[pd.DataFrame]
    ends: np.ndarray
    left: np.ndarray
    vol: np.ndarray
    rows: Dict[str, Rows]
    schedule: np.ndarray
    interventions: np.ndarray
    reasons: List[str]
    C: np.ndarray

    @property
    def n_hist(self) -> int:
        return len(self.prices.dates)

    def enabled(self, group: str) -> List[int]:
        return [j for j, spec in enumerate(self.specs) if spec.enabled and spec.in_group(group)]

    def engine_data(self, day: Sequence[int] = None, week: Sequence[int] = None) -> EngineData:
        day = self.enabled('day') if day is None else list(day)
        week = self.enabled('week') if week is None else list(week)
        f = self.features
        return EngineData(
            ticker=self.symbol, dates=self.sessions, n_hist=self.n_hist, schedule=self.schedule,
            interventions=self.interventions, reasons=self.reasons, C=self.C, vol=self.vol,
            left=self.left, rows=self.rows,
            x={'day': f.values[:, day], 'week': f.values[:, week]},
            m={'day': f.present[:, day], 'week': f.present[:, week]},
            names={'day': [self.specs[j].name for j in day], 'week': [self.specs[j].name for j in week]})


def build_bundle(store: Store, ticker: str, refresh_cache: bool = False, *, prices_only: bool = False) -> Bundle:
    """Prices, option calendar and targets; return-only models need no predictor CSV or macro series."""
    symbol, kind = resolve_ticker(ticker)
    prices = load_prices(store, symbol, kind)
    if prices is None or len(prices.dates) < 2:
        raise UserError(f"{symbol} has fewer than two usable sessions in the store.")
    calendar = Calendar(prices.dates, nse_holidays(store))
    sessions = np.r_[prices.dates, calendar.next_session(prices.dates[-1])]
    path = inputs_path_for(symbol)
    specs, notes = ([], []) if prices_only else read_inputs(path, store)
    options, expiries = option_data(symbol, prices, refresh_cache)
    features = build_features(specs, store, prices, calendar, sessions, options, expiries)
    ends, left = weekly_blocks(sessions, expiries, calendar)
    vol = ewma_vol(prices.move, len(sessions))
    rows = build_rows(prices, vol, ends, left)
    shocks = np.empty(0, dtype='datetime64[D]') if prices_only else vix_shock_days(store)
    interventions, reasons, C = intervention_flags(sessions, shocks)
    return Bundle(symbol, kind, prices, calendar, sessions, path, specs, notes, features, expiries,
                  ends, left, vol, rows, schedule_flags(sessions), interventions, reasons, C)


# ── Module 1: Train & Forecast (section 6) ──────────────────────────────────

FINGERPRINT_SETTINGS = (
    'N_PARTICLES', 'RETRAIN_EVERY', 'WINDOW_SESSIONS_DAY', 'WINDOW_SESSIONS_WEEK',
    'HALF_LIFE_SESSIONS_DAY', 'HALF_LIFE_SESSIONS_WEEK', 'ESS_RETRAIN_FRACTION', 'PROPOSAL_DF',
    'PROPOSAL_SCALE', 'MOVE_STEPS', 'PRIOR_SD', 'RETURN_T_DF', 'RETURN_PRIOR_SD',
    'LOG_SIGMA_PRIOR_SD', 'EWMA_LAMBDA', 'VOL_WARMUP', 'Z_CLIP', 'Z_MIN_ROWS', 'MAX_WEEK_SESSIONS',
    'VIX_SHOCK_Z', 'VIX_SHOCK_WINDOW', 'INTERVENTION_KEEP', 'STORE_GAP_DAYS',
    'WEEKLY_EXPIRY_GAP_DAYS', 'DTE_CAP', 'STRUCTURAL_BREAKS', 'FEATURE_VERSION', 'MODEL_IDS')


def fingerprint(bundle: Bundle) -> str:
    """SHA-256 of the inputs in the model and every model and SMC setting (not the thresholds)."""
    payload = {'inputs': {group: [bundle.specs[j].signature() for j in bundle.enabled(group)]
                          for group in ('day', 'week')},
               'settings': {name: globals()[name] for name in FINGERPRINT_SETTINGS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _rounded(values) -> bytes:
    return (np.round(np.asarray(values, float), 9) + 0.0).tobytes()


def session_hashes(data: EngineData, lo: int, hi: int) -> Dict[str, str]:
    """One hash per session of everything the saved state depends on at that session."""
    resolved = {}
    for model, rows in data.rows.items():
        for position in np.flatnonzero((rows.res >= lo) & (rows.res <= hi)):
            resolved.setdefault(int(rows.res[position]), []).append((model, int(position)))
    out = {}
    for t in range(lo, hi + 1):
        digest = hashlib.sha256()
        for group in ('day', 'week'):
            digest.update(_rounded(data.x[group][t]))
            digest.update(data.m[group][t].tobytes())
        digest.update(_rounded([data.vol[t], data.left[t], data.C[t], data.schedule[t],
                                data.interventions[t]]))
        for model, position in resolved.get(t, []):
            rows, group = data.rows[model], group_of(model)
            dec = rows.dec[position]
            digest.update(f'{model}|{day_text(data.dates[dec])}'.encode())
            digest.update(_rounded([rows.y[position], rows.u[position], rows.r[position]]))
            digest.update(_rounded(data.x[group][dec]))
            digest.update(data.m[group][dec].tobytes())
        out[day_text(data.dates[t])] = digest.hexdigest()[:16]
    return out


def input_hashes(data: EngineData, lo: int, hi: int) -> Dict[str, str]:
    start = max(0, lo - MAX_WEEK_SESSIONS - 1)
    out = {}
    for group in ('day', 'week'):
        for j, name in enumerate(data.names[group]):
            digest = hashlib.sha256(_rounded(data.x[group][start:hi + 1, j]))
            digest.update(data.m[group][start:hi + 1, j].tobytes())
            out[f'{group}:{name}'] = digest.hexdigest()[:16]
    return out


def state_span(last_scheduled: int) -> int:
    """The first session the state after a scheduled retrain can depend on."""
    return max(0, last_scheduled - max(WINDOW_SESSIONS_DAY, WINDOW_SESSIONS_WEEK) - MAX_WEEK_SESSIONS - 1)


def stored_index(data: EngineData, label: str) -> int:
    day = np.datetime64(label, 'D')
    position = int(np.searchsorted(data.dates[:data.n_hist], day))
    if position >= data.n_hist or data.dates[position] != day:
        raise KeyError(label)
    return position


def save_state(path: Path, engine: Engine, meta: dict):
    arrays, models = engine.export_state()
    arrays['meta'] = np.array(json.dumps(
        {**meta, 'models': models, 'log': engine.log[-400:]},
        default=lambda value: value.item() if hasattr(value, 'item') else str(value)))

    def write(target):
        with open(target, 'wb') as handle:
            np.savez(handle, **arrays)
    write_atomic(path, write)


def load_state(path: Path):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        return arrays, json.loads(str(arrays.pop('meta')))
    except Exception as error:
        say(f"  Saved state {path.name} is unreadable ({type(error).__name__}: {error}).")
        return None


def validate_state(saved, data: EngineData, fp: str) -> Tuple[bool, str]:
    """(usable, why not): same fingerprint, and unchanged data for every session the state used."""
    _, meta = saved
    if meta.get('fingerprint') != fp:
        before, changes = meta.get('inputs', {}), []
        for group in ('day', 'week'):
            old, new = before.get(group, []), data.names[group]
            changes += [f'+{name}' for name in new if name not in old]
            changes += [f'-{name}' for name in old if name not in new]
        changes = list(dict.fromkeys(changes))
        return False, ('inputs changed: ' + ' '.join(changes)) if changes else 'input settings or model settings changed'
    try:
        hashes = meta['hashes']
        lo = stored_index(data, next(iter(hashes)))
        last = stored_index(data, meta['last_processed'])
    except (KeyError, StopIteration, ValueError):
        return False, 'the stored sessions changed'
    current = session_hashes(data, lo, last)
    if list(current) != list(hashes):
        return False, 'sessions were added to or removed from the store'
    changed = [day for day in hashes if current[day] != hashes[day]]
    if changed:
        now = input_hashes(data, lo, last)
        inputs = [name.split(':', 1)[1] for name, value in now.items()
                  if meta.get('input_hashes', {}).get(name) != value]
        detail = f"; inputs {', '.join(dict.fromkeys(inputs))}" if inputs else ''
        return False, f"data revised from {changed[0]} ({len(changed)} sessions{detail})"
    return True, ''


def conviction_bar(low: float, mean: float, high: float, width: int = 50) -> str:
    """0-100% scale with a 50% marker and the [lower = mean * = upper] bracket."""
    position = lambda value: int(round(min(max(value, 0.0), 1.0) * width))
    cells = ['.'] * (width + 1)
    start, end = position(low), position(high)
    for i in range(start, end + 1):
        cells[i] = '='
    cells[width // 2] = '|'
    cells[start], cells[end], cells[position(mean)] = '[', ']', '*'
    return '0% ' + ''.join(cells) + ' 100%'


def input_status(bundle: Bundle, j: int, t: int) -> str:
    f, spec = bundle.features, bundle.specs[j]
    if f.present[t, j]:
        return f"{f.values[t, j]:.0f}" if spec.flag else f"{f.values[t, j]:+.2f}"
    if f.no_data[j]:
        return 'absent: no data for this ticker'
    seen = np.flatnonzero(f.present[:t, j])
    if not len(seen):
        return 'absent: not started (warming up)'
    return f"absent: stale since {day_text(f.used[seen[-1], j])}"


def provisional_inputs(bundle: Bundle, t: int, today=None) -> Dict[str, str]:
    """Inputs of the forecast that may still change before the open, and why.

    A Yahoo value dated today can be a bar still forming: Yahoo shows one while its market is
    open. A daily input with nothing yet for the last stored session may still get it: the US
    session, GIFT Nifty's 2:45 AM close, or an NSE file published late.
    """
    f, last = bundle.features, bundle.prices.dates[-1]
    today = np.datetime64(datetime.date.today() if today is None else today, 'D')
    out = {}
    for j, spec in enumerate(bundle.specs):
        day = f.used[t, j]
        if not spec.enabled or spec.flag or np.isnat(day):
            continue
        if f.intraday[j] and day >= today:
            out[spec.name] = f"dated {day_text(day)}, today: Yahoo's bar may still be forming"
        elif spec.lag_days == 0 and f.last_spacing[j] <= 4 and day < last:
            out[spec.name] = (f"latest {day_text(day)}, before the last session ({day_text(last)}): "
                              f"may update before the open")
    return out


def last_retrain(engine: Engine, model: str) -> str:
    for entry in reversed(engine.log):
        if entry.get('model') == model and entry.get('kind') == 'dir':
            return f"{entry.get('session')} ({entry.get('reason')})"
    return 'none'


CARD_NOTES = (
    "A 90% credible interval: given the model and data, there's a 90% probability that the "
    "true chance of an up close lies inside it. It's a Bayesian credible interval, not a "
    "frequentist confidence interval.",
    "Part of A's skill is predicting the opening gap, which can't be traded at 9:15 AM.",
    "Research estimates, not investment advice.")


def stale_session(bundle: Bundle, today=None) -> Optional[str]:
    today = np.datetime64(datetime.date.today() if today is None else today, 'D')
    expected = np.busday_offset(today, -1, roll='forward', holidays=bundle.calendar.holidays)
    return day_text(expected) if bundle.prices.dates[-1] < expected else None


def forecast_summary(bundle: Bundle, engine: Engine, forecast: dict, due: List[str],
                     provisional: Dict[str, str], today=None, history: int = 60) -> dict:
    """Everything the forecast card shows, as plain data: print_card prints it, Option-OGN.py draws it.

    `history` recent closes, split-adjusted to the last close, come along for Option-OGN.py's chart.
    With one session left in the weekly block, the block-end close is the next close: the Weekly
    entry repeats A's forecast and says so (same_as 'A').
    """
    t = bundle.n_hist
    last_day, last_close = bundle.prices.dates[-1], float(bundle.prices.close[-1])
    if 'W' not in forecast and int(bundle.left[t]) == 1:
        forecast = {**forecast, 'W': {**forecast['A'], 'h': 1}}
    week_model = forecast.get('W', {}).get('model')
    evidence = {'day': engine.evidence('A', t - 1)}
    if week_model in WEEK_MODELS:
        evidence['week'] = engine.evidence(week_model, t - 1)
    positions = {group: {j: i for i, j in enumerate(bundle.enabled(group))} for group in ('day', 'week')}
    inputs = []
    for j, spec in enumerate(bundle.specs):
        if not spec.enabled:
            continue
        present = bool(bundle.features.present[t, j])
        row = {'name': spec.name, 'horizon': spec.horizon, 'flag': spec.flag, 'present': present,
               'value': float(bundle.features.values[t, j]) if present else None,
               'status': input_status(bundle, j, t), 'provisional': spec.name in provisional}
        for group in ('day', 'week'):
            i = positions[group].get(j)
            row[group] = float(evidence[group][i]) if i is not None and group in evidence else None
        inputs.append(row)
    models = []
    for key in ('A', 'B', 'W'):
        item = forecast.get(key)
        if not item:
            continue
        same_as = 'A' if key == 'W' and item['model'] == 'A' else None
        if key == 'W':
            end = bundle.ends[t]
            known = bundle.expiries is not None and np.isin(end, as_days(bundle.expiries['Expiry']))
            label = f"{'expiry' if known else 'week end'}, {item['h']} session{'s' if item['h'] != 1 else ''} left"
            title = (f"Weekly: close on {day_text(end)} ({label}{'' if same_as else ', ' + item['model']}) "
                     f"above the last close ({last_close:,.2f}){': same as A' if same_as else ''}")
        else:
            end, known = bundle.sessions[t], False
            title = f"{MODEL_TITLES['A']} ({last_close:,.2f})" if key == 'A' else MODEL_TITLES['B']
        move = points = None
        if np.isfinite(item['move_low']):
            move = (float(np.expm1(item['move_low'])), float(np.expm1(item['move_high'])))
            if key != 'B':
                points = (move[0] * last_close, move[1] * last_close)
        specs = [bundle.specs[j] for j in bundle.enabled(group_of(item['model']))]
        scale = 100 * item['p'] * (1 - item['p'])
        pushes = [{'name': spec.name, 'flag': spec.flag, 'present': bool(item['mask'][i]),
                   'x': float(item['x'][i]), 'pts': float(scale * item['contrib'][i])}
                  for i, spec in enumerate(specs)]
        drivers = []
        for i in np.argsort(-np.abs(item['contrib']), kind='stable'):
            if len(drivers) == 3 or abs(item['contrib'][i]) < 1e-9:
                break
            if item['mask'][i]:
                drivers.append(int(i))
        models.append({'key': key, 'model': item['model'], 'same_as': same_as, 'title': title,
                       'end': day_text(end), 'expiry': bool(known), 'h': item.get('h'), 'p': float(item['p']),
                       'low': float(item['low']), 'high': float(item['high']), 'tag': item['tag'],
                       'tag_reason': tag_reason(item['low'], item['high']), 'move': move, 'points': points,
                       'base': float(item['base']), 'remembered': float(item['remembered']),
                       'unit': 'sessions' if item['model'] in DAY_MODELS else 'weeks', 'ess': float(item['ess']),
                       'last_retrain': last_retrain(engine, item['model']), 'pushes': pushes,
                       'drivers': drivers})
        models[-1]['driver_texts'] = [driver_text(models[-1], i) for i in drivers]
    recent = slice(max(0, t - history), t)
    adjusted = bundle.prices.adj_close * (last_close / bundle.prices.adj_close[-1])
    return {'symbol': bundle.symbol, 'kind': bundle.kind, 'session': day_text(bundle.sessions[t]),
            'last_day': day_text(last_day), 'last_close': last_close, 'inputs_file': bundle.inputs_path.name,
            'stale': stale_session(bundle, today), 'due': list(due),
            'provisional': dict(provisional), 'inputs': inputs, 'models': models, 'particles': N_PARTICLES,
            'credible': CREDIBLE, 'long_lower': LONG_LOWER, 'short_upper': SHORT_UPPER, 'max_width': MAX_WIDTH,
            'notes': CARD_NOTES, 'history': {'dates': [day_text(day) for day in bundle.prices.dates[recent]],
                                             'close': [float(value) for value in adjusted[recent]]}}


def driver_text(model: dict, i: int) -> str:
    """One driver as the card shows it: name, value (σ, or the flag) and push in points."""
    push = model['pushes'][i]
    value = f"{push['x']:.0f}" if push['flag'] else f"{push['x']:+.1f}σ"
    return f"{push['name']} {value} ({push['pts']:+.1f} pts)"


def card_lines(summary: dict) -> List[str]:
    """The forecast card's lines, as `python bayesian-OGN.py TICKER` prints them."""
    s, last_close = summary, summary['last_close']
    lines = ['', f"{s['symbol']} ({s['kind']}): forecast for {s['session']}, before the 9:15 AM IST open",
             f"Last close {last_close:,.2f} on {s['last_day']}. Inputs: {s['inputs_file']}."]
    if s['stale']:
        lines.append(f"Warning: the store's last session ({s['last_day']}) is older than "
                     f"the last weekday session ({s['stale']}): run the downloader first.")
    if s['due']:
        lines.append(f"Retrain due before this session ({'; '.join(s['due'])}): applied to this forecast.")
    lines += ['', "Inputs (value at the forecast, or why absent; evidence = weighted window rows where present)",
              f"  {'name':<24}{'horizon':<9}{'value':<38}{'day':>8}{'week':>8}"]
    for row in s['inputs']:
        cells = [f"{row[group]:8.0f}" if row[group] is not None else f"{'-':>8}" for group in ('day', 'week')]
        status = row['status'] + (' *' if row['provisional'] else '')
        lines.append(f"  {row['name']:<24}{row['horizon']:<9}{status:<38}{cells[0]}{cells[1]}")
    if s['provisional']:
        lines.append("  * Provisional: may change before the 9:15 AM open; rerun after the downloader for the final forecast.")
        lines += [f"    {name}: {why}" for name, why in s['provisional'].items()]
    for model in s['models']:
        lines += ['', model['title'],
                  f"  Up {model['p']:.1%}   90% credible interval {model['low']:.1%} to {model['high']:.1%} "
                  f"(width {100 * (model['high'] - model['low']):.1f} pts)   {model['tag']}",
                  f"  {conviction_bar(model['low'], model['p'], model['high'])}"]
        if model['move'] is not None:
            low, high = model['move']
            points = '' if model['points'] is None else (f" ({model['points'][0]:+,.0f} to "
                                                         f"{model['points'][1]:+,.0f} points)")
            lines.append(f"  90% move range {low:+.2%} to {high:+.2%}{points}")
        else:
            lines.append("  90% move range: not yet available (volatility warming up)")
        lines.append(f"  Base rate {model['base']:.1%}; remembers {model['remembered']:,.0f} {model['unit']}; "
                     f"particle ESS {model['ess']:,.0f} of {s['particles']:,}; last retrain {model['last_retrain']}")
        drivers = model['driver_texts']
        lines.append(f"  Drivers: {', '.join(drivers) if drivers else 'none (no inputs present)'}")
    return lines + [''] + list(s['notes'])


def print_card(summary: dict):
    for line in card_lines(summary):
        say(line)


def log_forecast(bundle: Bundle, forecast: dict, fp: str, provisional: Dict[str, str]):
    """forecasts.csv: one row per ticker, model and session; a rerun replaces its rows.

    With one session left in the weekly block there is no weekly row: A's row answers that question.
    """
    path = bayes_dir('forecasts.csv')
    session = day_text(bundle.sessions[bundle.n_hist])
    created = datetime.datetime.now().isoformat(timespec='seconds')
    rows = []
    for key in ('A', 'B', 'W'):
        item = forecast.get(key)
        if not item:
            continue
        pct = lambda value: round(float(np.expm1(value)) * 100, 4) if np.isfinite(value) else ''
        rows.append({'ticker': bundle.symbol, 'model': item['model'], 'session': session,
                     'created': created, 'p_up': round(item['p'], 6), 'low': round(item['low'], 6),
                     'high': round(item['high'], 6), 'tag': item['tag'],
                     'move_low_pct': pct(item['move_low']), 'move_high_pct': pct(item['move_high']),
                     'base_rate': round(item['base'], 6), 'sessions_left': item.get('h', ''),
                     'inputs_file': bundle.inputs_path.name, 'fingerprint': fp[:16],
                     'provisional': ' '.join(provisional)})
    write_forecast_log(path, bundle.symbol, session, rows)


def write_forecast_log(path: Path, symbol: str, session: str, rows: List[dict]):
    """Replace only this ticker's forecasts for these models and this session."""
    table = pd.DataFrame(rows).astype(str)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        replaced = (old['ticker'].eq(symbol) & old['session'].eq(session)
                    & old['model'].isin(table['model']))
        table = pd.concat([old[~replaced], table], ignore_index=True)
    write_atomic(path, lambda target: table.to_csv(target, index=False))


def train_and_forecast(ticker: str, rebuild: bool = False, card: bool = True) -> dict:
    """Module 1: add newly resolved sessions to the saved clouds, then forecast the next session.

    card=False skips the printed card; Option-OGN.py draws result['summary'] as a report page instead.
    """
    store = Store()
    bundle = build_bundle(store, ticker, refresh_cache=rebuild)
    for note in bundle.notes:
        say(f"  Candidate skipped: {note}")
    review = bundle.prices.review
    if review:
        earlier = f" and {len(review) - 10} earlier days" if len(review) > 10 else ''
        say(f"  Review: {bundle.symbol} closed over 20% away from NSE's Prev Close on "
            f"{', '.join(review[-10:])}{earlier}; check for an unadjusted split or bonus.")
    data = bundle.engine_data()
    engine = Engine(data)
    last = bundle.n_hist - 1
    fp = fingerprint(bundle)
    path = bayes_dir('Models', f'{bundle.symbol}.npz')
    start, fresh = last_schedule_index(data.schedule, last), True
    saved = None if rebuild else load_state(path)
    why = '--rebuild' if rebuild else ('no saved state yet' if saved is None else None)
    if saved is not None:
        usable, why = validate_state(saved, data, fp)
        if usable:
            try:
                engine.import_state(saved[0], saved[1]['models'])
                engine.log = list(saved[1].get('log', []))
                start, fresh, why = stored_index(data, saved[1]['last_processed']) + 1, False, None
            except (KeyError, ValueError) as error:
                engine = Engine(data)
                why = f'saved state unusable ({error})'
    recomputed = None
    if why:
        recomputed = {'from': day_text(data.dates[start]), 'why': why}
        say(f"  Recomputing from the last scheduled retrain ({day_text(data.dates[start])}): {why}.")
    began = time.time()
    if start <= last:
        engine.run(start, last, start=fresh)
    added = max(0, last - start + 1)
    say(f"  {bundle.symbol}: {added} session(s) added in {time.time() - began:.1f}s; "
        f"models through {day_text(data.dates[last])}.")
    scheduled = last_schedule_index(data.schedule, last)
    lo = state_span(scheduled)
    meta = {'version': 1, 'ticker': bundle.symbol, 'fingerprint': fp,
            'last_processed': day_text(data.dates[last]), 'last_scheduled': day_text(data.dates[scheduled]),
            'inputs': data.names, 'inputs_file': str(bundle.inputs_path),
            'hashes': session_hashes(data, lo, last), 'input_hashes': input_hashes(data, lo, last),
            'saved_at': datetime.datetime.now().isoformat(timespec='seconds')}
    save_state(path, engine, meta)
    forecast, due = engine.forecast()
    provisional = provisional_inputs(bundle, bundle.n_hist)
    summary = forecast_summary(bundle, engine, forecast, due, provisional)
    summary['run'] = {'added': added, 'through': day_text(data.dates[last]), 'recomputed': recomputed,
                      'review': list(review)}
    if card:
        print_card(summary)
    log_forecast(bundle, forecast, fp, provisional)
    return {'bundle': bundle, 'engine': engine, 'forecast': forecast, 'path': path, 'provisional': provisional,
            'summary': summary}


# ── Module 2: Backtest (section 7) ──────────────────────────────────────────

def walk_forward(data: EngineData, t_start: int, lo: int, hi: int, light: bool = False):
    """Predictions for sessions lo..hi, starting from a retrain at the scheduled session t_start."""
    engine = Engine(data)
    records = {}

    def on_session(t):
        if lo <= t <= hi:
            records[t] = engine.predict(t, light=light)
    engine.run(t_start, hi, start=True, on_session=on_session)
    return records, engine


def outcome_table(bundle: Bundle) -> Dict[Tuple[str, int], Tuple[float, float]]:
    """(A, B or W; decision session) -> (up, log move)."""
    out = {}
    for model, rows in bundle.rows.items():
        key = model if model in DAY_MODELS else 'W'
        for i in range(len(rows.dec)):
            out[(key, int(rows.dec[i]))] = (float(rows.y[i]), float(rows.r[i]))
    return out


def block_starts(bundle: Bundle) -> np.ndarray:
    starts = np.ones(len(bundle.sessions), bool)
    starts[1:] = bundle.ends[:-1] < bundle.sessions[1:]
    return starts


def prediction_frame(bundle: Bundle, records: dict, outcomes: dict) -> pd.DataFrame:
    starts = block_starts(bundle)
    rows = []
    for t in sorted(records):
        for key in ('A', 'B', 'W'):
            item = records[t].get(key)
            if not item:
                continue
            y, move = outcomes.get((key, t), (np.nan, np.nan))
            rows.append({'date': day_text(bundle.sessions[t]), 't': t, 'group': key, 'model': item['model'],
                         'p': item['p'], 'low': item['low'], 'high': item['high'], 'tag': item['tag'],
                         'base': item.get('base', np.nan), 'move_low': item.get('move_low', np.nan),
                         'move_high': item.get('move_high', np.nan), 'ess': item.get('ess', np.nan),
                         'h': item.get('h', 1), 'block_start': bool(starts[t]) if key == 'W' else True,
                         'y': y, 'move': move})
    return pd.DataFrame(rows, columns=['date', 't', 'group', 'model', 'p', 'low', 'high', 'tag', 'base',
                                       'move_low', 'move_high', 'ess', 'h', 'block_start', 'y', 'move'])


def filtered_hit(frame: pd.DataFrame) -> float:
    signals = frame[frame['tag'].isin(['GREEN', 'RED'])]
    if signals.empty:
        return np.nan
    right = np.where(signals['tag'] == 'GREEN', signals['y'] == 1, signals['y'] == 0)
    return float(np.mean(right))


def scores(frame: pd.DataFrame) -> dict:
    scored = frame[np.isfinite(frame['y'].astype(float))]
    if scored.empty:
        return {'n': 0}
    y = scored['y'].to_numpy(float)
    p = np.clip(scored['p'].to_numpy(float), 1e-9, 1 - 1e-9)
    base = np.clip(scored['base'].to_numpy(float), 1e-9, 1 - 1e-9)
    brier, brier_base = float(np.mean((p - y) ** 2)), float(np.mean((base - y) ** 2))
    out = {'n': int(len(y)), 'up_rate': float(y.mean()), 'brier': brier,
           'logloss': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
           'skill_base': 1 - brier / brier_base if brier_base > 0 else np.nan,
           'skill_half': 1 - brier / 0.25, 'filtered_hit': filtered_hit(scored)}
    for tag, wins in (('GREEN', y == 1), ('RED', y == 0)):
        chosen = (scored['tag'] == tag).to_numpy()
        out[f'{tag.lower()}_n'] = int(chosen.sum())
        out[f'{tag.lower()}_hit'] = float(wins[chosen].mean()) if chosen.any() else np.nan
    out['gray_n'] = int((scored['tag'] == 'GRAY').sum())
    ranged = scored[np.isfinite(scored['move_low'].astype(float)) & np.isfinite(scored['move'].astype(float))]
    if not ranged.empty:
        inside = (ranged['move'] >= ranged['move_low']) & (ranged['move'] <= ranged['move_high'])
        out['coverage'] = float(inside.mean())
        out['width_pct'] = float(np.mean(np.expm1(ranged['move_high']) - np.expm1(ranged['move_low'])) * 100)
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    bucket = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    out['reliability'] = [{'from': float(edges[b]), 'to': float(edges[b + 1]), 'n': int((bucket == b).sum()),
                           'mean_p': float(p[bucket == b].mean()), 'up_rate': float(y[bucket == b].mean())}
                          for b in range(len(edges) - 1) if (bucket == b).any()]
    return out


def performance(returns: np.ndarray, per_year: int, positions: np.ndarray = None) -> dict:
    r = np.asarray(returns, float)
    if not len(r):
        return {}
    equity = np.cumprod(1 + r)
    drawdown = float((equity / np.maximum.accumulate(equity) - 1).min())
    years = len(r) / per_year
    cagr = float(equity[-1] ** (1 / years) - 1) if years > 0 and equity[-1] > 0 else np.nan
    spread = r.std(ddof=1) if len(r) > 1 else 0.0
    out = {'total': float(equity[-1] - 1), 'cagr': cagr, 'max_drawdown': drawdown,
           'sharpe': float(r.mean() / spread * math.sqrt(per_year)) if spread > 0 else np.nan}
    if positions is not None:
        active = positions != 0
        out.update(exposure=float(active.mean()), trades=int(active.sum()),
                   win_rate=float((r[active] > 0).mean()) if active.any() else np.nan)
    return out


def trade_table(bundle: Bundle, frame: pd.DataFrame, weekly: bool) -> pd.DataFrame:
    """Each signal traded from the open after the decision (never the previous close)."""
    prices, cost = bundle.prices, 2 * COST_BPS_PER_SIDE / 1e4
    rows = []
    for item in frame.itertuples():
        t = int(item.t)
        if t >= bundle.n_hist or not prices.open[t] > 0:
            continue
        if weekly:
            e = int(np.searchsorted(prices.dates, bundle.ends[t]))
            if e >= bundle.n_hist or prices.dates[e] != bundle.ends[t]:
                continue
            traded = math.log(prices.close[t] / prices.open[t]) + float(np.nansum(prices.move[t + 1:e + 1]))
            held = float(np.nansum(prices.move[t:e + 1]))
        else:
            traded, held = math.log(prices.close[t] / prices.open[t]), prices.move[t]
        position = 1 if item.tag == 'GREEN' else (-1 if item.tag == 'RED' and ALLOW_SHORT else 0)
        raw = math.expm1(traded)
        rows.append({'date': item.date, 'position': position,
                     'strategy': position * raw - (cost if position else 0.0),
                     'always_long': raw - cost,
                     'buy_hold': math.expm1(held) if np.isfinite(held) else 0.0})
    return pd.DataFrame(rows, columns=['date', 'position', 'strategy', 'always_long', 'buy_hold'])


def trading_results(bundle: Bundle, frame: pd.DataFrame) -> dict:
    out = {}
    for key in ('A', 'B'):
        table = trade_table(bundle, frame[frame['group'] == key], weekly=False)
        out[key] = {'table': table,
                    'strategy': performance(table['strategy'], 252, table['position'].to_numpy()),
                    'always_long': performance(table['always_long'], 252),
                    'buy_hold': performance(table['buy_hold'], 252)}
    weekly = frame[(frame['group'] == 'W') & frame['block_start']]
    table = trade_table(bundle, weekly, weekly=True)
    out['W'] = {'table': table, 'strategy': performance(table['strategy'], 52, table['position'].to_numpy()),
                'always_long': performance(table['always_long'], 52),
                'buy_hold': performance(table['buy_hold'], 52)}
    return out


def session_losses(records: dict, outcomes: dict, starts: np.ndarray, key: str) -> pd.DataFrame:
    rows = []
    for t in sorted(records):
        item = records[t].get(key)
        if not item or (key == 'W' and not starts[t]):
            continue
        y = outcomes.get((key, t), (np.nan, np.nan))[0]
        if not np.isfinite(y):
            continue
        p = min(max(item['p'], 1e-9), 1 - 1e-9)
        rows.append({'t': t, 'logloss': -(y * math.log(p) + (1 - y) * math.log(1 - p)),
                     'brier': (p - y) ** 2, 'tag': item['tag'], 'y': y})
    return pd.DataFrame(rows, columns=['t', 'logloss', 'brier', 'tag', 'y']).set_index('t')


def block_bootstrap(values: np.ndarray, block: int, label: str) -> Tuple[float, float]:
    """90% moving-block bootstrap interval of a mean (fixed seed)."""
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    size = min(block, n)
    rng = rng_for('bootstrap', label)
    starts = rng.integers(0, n - size + 1, size=(BOOTSTRAP_SAMPLES, math.ceil(n / size)))
    index = (starts[:, :, None] + np.arange(size)).reshape(BOOTSTRAP_SAMPLES, -1)[:, :n]
    low, high = np.quantile(values[index].mean(axis=1), [0.05, 0.95])
    return float(low), float(high)


_WORKER = {}


def _worker_init(bundle, t_start, lo, hi):
    _WORKER.update(bundle=bundle, t_start=t_start, lo=lo, hi=hi)


def _worker_run(task):
    bundle = _WORKER['bundle']
    data = bundle.engine_data(task['day'], task['week'])
    records, _ = walk_forward(data, _WORKER['t_start'], _WORKER['lo'], _WORKER['hi'], light=True)
    return task['j'], records


def run_variants(bundle: Bundle, tasks: List[dict], t_start: int, lo: int, hi: int, workers=None) -> dict:
    if not tasks:
        return {}
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    parallel = workers > 1 and len(tasks) > 1 and _worker_run.__module__ == '__main__'
    say(f"  Inputs table: {len(tasks)} reruns{f' on {min(workers, len(tasks))} processes' if parallel else ''}...")
    if parallel:
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), initializer=_worker_init,
                                     initargs=(bundle, t_start, lo, hi)) as pool:
                return dict(pool.map(_worker_run, tasks))
        except Exception as error:
            say(f"  Parallel reruns failed ({type(error).__name__}: {error}); running them one at a time.")
    _worker_init(bundle, t_start, lo, hi)
    return dict(_worker_run(task) for task in tasks)


def inputs_table(bundle: Bundle, records: dict, outcomes: dict, t_start: int, lo: int, hi: int,
                 workers=None) -> List[dict]:
    """Each Y row rerun without it, each N row with it: the change when the input is used."""
    starts = block_starts(bundle)
    present = bundle.features.present[lo:hi + 1]
    entries, tasks = [], []
    for j, spec in enumerate(bundle.specs):
        entry = {'name': spec.name, 'enabled': spec.enabled, 'horizon': spec.horizon, 'j': j}
        entries.append(entry)
        if not present[:, j].any():
            entry['label'] = 'no data in range'
            continue
        day, week = bundle.enabled('day'), bundle.enabled('week')
        if spec.enabled:
            day, week = [i for i in day if i != j], [i for i in week if i != j]
        else:
            day = sorted(day + [j]) if spec.in_group('day') else day
            week = sorted(week + [j]) if spec.in_group('week') else week
        tasks.append({'j': j, 'day': day, 'week': week})
    results = run_variants(bundle, tasks, t_start, lo, hi, workers)
    for entry in entries:
        if entry['j'] not in results:
            continue
        spec = bundle.specs[entry['j']]
        keys = (['A', 'B'] if spec.in_group('day') else []) + (['W'] if spec.in_group('week') else [])
        labels = []
        for key in keys:
            base = session_losses(records, outcomes, starts, key)
            other = session_losses(results[entry['j']], outcomes, starts, key)
            used, unused = (base, other) if spec.enabled else (other, base)
            common = used.index.intersection(unused.index)
            if not len(common):
                continue
            diff = (used.loc[common, 'logloss'] - unused.loc[common, 'logloss']).to_numpy(float)
            low, high = block_bootstrap(diff, BOOTSTRAP_BLOCK_WEEK if key == 'W' else BOOTSTRAP_BLOCK_DAY,
                                        f"{bundle.symbol}|{spec.name}|{key}")
            label = 'helps' if high < 0 else ('hurts' if low > 0 else 'no clear effect')
            labels.append(label)
            entry[key] = {'logloss': float(diff.mean()), 'low': low, 'high': high,
                          'brier': float((used.loc[common, 'brier'] - unused.loc[common, 'brier']).mean()),
                          'hit': filtered_hit(used.loc[common]) - filtered_hit(unused.loc[common]),
                          'label': label, 'n': int(len(common))}
        if 'helps' in labels and 'hurts' in labels:
            entry['label'] = 'mixed'
        elif labels:
            entry['label'] = 'helps' if 'helps' in labels else ('hurts' if 'hurts' in labels else 'no clear effect')
        else:
            entry['label'] = 'no scored sessions'
    return entries


def _fmt(value, kind='pct', digits=1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return '-'
    if kind == 'pct':
        return f"{100 * value:.{digits}f}%"
    if kind == 'signed':
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def score_lines(name: str, item: dict) -> str:
    if not item.get('n'):
        return f"  {name:<18}no scored sessions"
    return (f"  {name:<18}{item['n']:>5} {_fmt(item['up_rate']):>8} {item['brier']:>8.4f} "
            f"{item['logloss']:>8.4f} {_fmt(item['skill_base'], 'signed', 3):>8} "
            f"{_fmt(item['skill_half'], 'signed', 3):>8} {item['green_n']:>4}/{_fmt(item['green_hit'], digits=0):>4} "
            f"{item['red_n']:>4}/{_fmt(item['red_hit'], digits=0):>4} {_fmt(item['filtered_hit']):>8} "
            f"{_fmt(item.get('coverage')):>8} {_fmt(item.get('width_pct', np.nan) / 100 if 'width_pct' in item else np.nan, digits=2):>7}")


def perf_line(name: str, item: dict) -> str:
    if not item:
        return f"  {name:<34}-"
    extra = (f"  exposure {_fmt(item['exposure'], digits=0)}, {item['trades']} trades, "
             f"win {_fmt(item['win_rate'], digits=0)}") if 'trades' in item else ''
    return (f"  {name:<34}total {_fmt(item['total']):>8}  CAGR {_fmt(item['cagr']):>8}  "
            f"max DD {_fmt(item['max_drawdown']):>8}  Sharpe {_fmt(item['sharpe'], 'num', 2):>6}{extra}")


def summary_text(bundle: Bundle, lo: int, hi: int, t_start: int, notes: List[str], summary: dict,
                 per_h: dict, trading: dict, table: List[dict]) -> List[str]:
    lines = [f"{bundle.symbol} backtest {day_text(bundle.sessions[lo])} to {day_text(bundle.sessions[hi])} "
             f"({hi - lo + 1} sessions); walk-forward from the scheduled retrain on "
             f"{day_text(bundle.sessions[t_start])}. Inputs: {bundle.inputs_path.name}."]
    lines += [f"  Note: {note}" for note in notes]
    lines += ['', f"  {'model':<18}{'n':>5} {'up-rate':>8} {'Brier':>8} {'logloss':>8} {'skill/b':>8} "
                  f"{'skill/50':>8} {'GREEN n/hit':>9} {'RED n/hit':>9} {'filtered':>8} {'coverage':>8} {'width':>7}"]
    lines.append(score_lines('A', summary['A']))
    lines.append(score_lines('B', summary['B']))
    lines.append(score_lines('W (block starts)', summary['W']))
    for h, item in per_h.items():
        lines.append(score_lines(f'  W{h}', item))
    lines += ['', f"  Trading from the open after each decision; costs {COST_BPS_PER_SIDE:g} bps a side:"]
    lines.append(perf_line('A signals', trading['A']['strategy']))
    lines.append(perf_line('B signals', trading['B']['strategy']))
    lines.append(perf_line('Always long, open to close', trading['A']['always_long']))
    lines.append(perf_line('Buy and hold, close to close', trading['A']['buy_hold']))
    lines.append(perf_line('Weekly signals', trading['W']['strategy']))
    lines.append(perf_line('Weekly always long', trading['W']['always_long']))
    lines += ['', "  A's skill partly comes from predicting the opening gap, which can't be traded at 9:15 AM.",
              '', "  Inputs: change in per-session log loss when the input is used (negative = helps; 90% interval)"]
    for entry in table:
        cells = []
        for key in ('A', 'B', 'W'):
            item = entry.get(key)
            cells.append(f"{key} {item['logloss']:+.4f} [{item['low']:+.4f}, {item['high']:+.4f}]" if item else '')
        status = 'in model' if entry['enabled'] else 'candidate'
        lines.append(f"  {entry['name']:<24}{status:<10}{entry['label']:<18}{'  '.join(c for c in cells if c)}")
    lines += ['', '  These results fit this period; confirm on a different period before relying on them.']
    return lines


def write_prediction_csv(path: Path, bundle: Bundle, frame: pd.DataFrame):
    table = frame.copy()
    f = bundle.features
    for group, keys in (('day', ('A', 'B')), ('week', ('W',))):
        for j in bundle.enabled(group):
            name = bundle.specs[j].name
            if name not in table.columns:
                table[name] = ''
            rows = table['group'].isin(keys)
            t = table.loc[rows, 't'].to_numpy(int)
            values = np.where(f.present[t, j], np.round(f.values[t, j], 6).astype(str), '')
            table.loc[rows, name] = values
    write_atomic(path, lambda target: table.to_csv(target, index=False))


def append_run_log(bundle: Bundle, lo: int, hi: int, summary: dict, fp: str, holdout: bool):
    path = bayes_dir('backtest_runs.csv')
    created = datetime.datetime.now().isoformat(timespec='seconds')
    enabled = ';'.join(bundle.specs[j].name for j in sorted(set(bundle.enabled('day') + bundle.enabled('week'))))
    rows = [{'time': created, 'ticker': bundle.symbol, 'from': day_text(bundle.sessions[lo]),
             'to': day_text(bundle.sessions[hi]), 'model': key, 'inputs_file': bundle.inputs_path.name,
             'enabled_inputs': enabled, 'fingerprint': fp[:16], 'n': item.get('n', 0),
             'brier': item.get('brier', ''), 'logloss': item.get('logloss', ''),
             'skill_vs_base': item.get('skill_base', ''), 'filtered_hit': item.get('filtered_hit', ''),
             'coverage': item.get('coverage', ''), 'holdout': holdout}
            for key, item in summary.items()]
    table = pd.DataFrame(rows).astype(str)
    if path.exists():
        table = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False), table], ignore_index=True)
    write_atomic(path, lambda target: table.to_csv(target, index=False))


def write_pdf(path: Path, bundle: Bundle, frame: pd.DataFrame, records: dict, engine: Engine,
              lo: int, hi: int, t_start: int, lines: List[str], summary: dict, per_h: dict, trading: dict):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def text_page(pdf, title, body, size=7):
        figure = plt.figure(figsize=(11.69, 8.27))
        figure.text(0.03, 0.97, title, fontsize=12, weight='bold', va='top')
        figure.text(0.03, 0.93, '\n'.join(body), fontsize=size, family='monospace', va='top')
        pdf.savefig(figure)
        plt.close(figure)

    def chunks(items, size):
        return [items[i:i + size] for i in range(0, len(items), size)] or [[]]

    dates = pd.to_datetime([day_text(d) for d in bundle.sessions[:bundle.n_hist]])
    with PdfPages(path) as pdf:
        settings = [spec.describe() + ('' if spec.enabled else '  [candidate]') for spec in bundle.specs]
        constants = [f"{name} = {globals()[name]}" for name in FINGERPRINT_SETTINGS if name != 'STRUCTURAL_BREAKS']
        constants += [f"Break {day}: {label}" for day, label in STRUCTURAL_BREAKS]
        constants += [f"CREDIBLE = {CREDIBLE}, LONG_LOWER = {LONG_LOWER}, SHORT_UPPER = {SHORT_UPPER}, "
                      f"MAX_WIDTH = {MAX_WIDTH}, COST_BPS_PER_SIDE = {COST_BPS_PER_SIDE}"]
        for i, part in enumerate(chunks(lines, 70)):
            text_page(pdf, f"{bundle.symbol} Bayesian backtest: summary{' (cont.)' if i else ''}", part)
        for i, part in enumerate(chunks(settings + [''] + constants, 70)):
            text_page(pdf, f"Inputs ({bundle.inputs_path.name}) and settings{' (cont.)' if i else ''}", part)

        # Input timeline: when each input was present across the window and the range.
        window_start = max(0, t_start - WINDOW_SESSIONS_DAY)
        span = np.arange(window_start, hi + 1)
        figure, axis = plt.subplots(figsize=(11.69, max(4.0, 0.28 * len(bundle.specs) + 1.5)))
        for row, spec in enumerate(bundle.specs):
            on = bundle.features.present[span, row]
            axis.fill_between(dates[span], row - 0.35, row + 0.35, where=on, step='mid',
                              color='tab:blue' if spec.enabled else 'tab:gray', alpha=0.7)
            first = bundle.features.start(row, bundle.sessions)
            axis.text(dates[span][-1], row, f"  starts {day_text(first) if first is not None else 'never'}",
                      va='center', fontsize=6)
        axis.axvline(dates[lo], color='black', lw=1)
        axis.set_yticks(range(len(bundle.specs)))
        axis.set_yticklabels([spec.name for spec in bundle.specs], fontsize=7)
        axis.set_title('Input timeline: present sessions (blue: in model, gray: candidate); line = range start')
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        # Up-probability with 90% bands and outcomes.
        figure, axes = plt.subplots(2, 1, figsize=(11.69, 8.27), sharex=True)
        for axis, key in zip(axes, ('A', 'B')):
            part = frame[frame['group'] == key]
            when = pd.to_datetime(part['date'])
            axis.fill_between(when, part['low'], part['high'], color='tab:blue', alpha=0.25, label='90% credible')
            axis.plot(when, part['p'], color='tab:blue', lw=0.8, label='up-probability')
            axis.axhline(0.5, color='black', lw=0.6)
            up = part['y'] == 1
            axis.scatter(when[up], np.full(up.sum(), 0.98), marker='|', color='tab:green', s=12, label='closed up')
            axis.scatter(when[part['y'] == 0], np.full((part['y'] == 0).sum(), 0.02), marker='|',
                         color='tab:red', s=12, label='closed down')
            axis.set_ylim(0, 1)
            axis.set_title(MODEL_TITLES[key])
            axis.legend(loc='upper left', fontsize=7)
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        # Reliability diagrams and move-range coverage.
        figure, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        for axis, key in zip(axes.flat[:3], ('A', 'B', 'W')):
            item = summary[key]
            axis.plot([0, 1], [0, 1], color='gray', lw=0.8)
            if item.get('n'):
                cells = item['reliability']
                axis.scatter([c['mean_p'] for c in cells], [c['up_rate'] for c in cells],
                             s=[10 + 2 * c['n'] for c in cells], color='tab:blue', alpha=0.7)
            axis.set_xlim(0.2, 0.8)
            axis.set_ylim(0, 1)
            axis.set_xlabel('predicted up-probability')
            axis.set_ylabel('realized up-rate')
            axis.set_title(f"Reliability: {key}{' (block starts)' if key == 'W' else ''}")
        axis = axes.flat[3]
        keys = ['A', 'B', 'W'] + [f'W{h}' for h in per_h]
        values = [summary[k].get('coverage', np.nan) if k in summary else per_h[int(k[1:])].get('coverage', np.nan)
                  for k in keys]
        axis.bar(keys, values, color='tab:blue')
        axis.axhline(CREDIBLE, color='black', lw=0.8)
        axis.axhspan(0.85, 0.95, color='tab:green', alpha=0.1)
        axis.set_ylim(0, 1)
        axis.set_title('Share of moves inside the 90% move range (target 85-95%)')
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        # Equity curves and drawdowns.
        figure, axes = plt.subplots(3, 1, figsize=(11.69, 8.27))
        for axis, key in zip(axes, ('A', 'B', 'W')):
            table = trading[key]['table']
            if table.empty:
                axis.set_title(f'{key}: no trades')
                continue
            when = pd.to_datetime(table['date'])
            for column, style in (('strategy', '-'), ('always_long', '--'), ('buy_hold', ':')):
                axis.plot(when, np.cumprod(1 + table[column].to_numpy(float)), style, lw=1, label=column.replace('_', ' '))
            equity = np.cumprod(1 + table['strategy'].to_numpy(float))
            drawdown = equity / np.maximum.accumulate(equity) - 1
            twin = axis.twinx()
            twin.fill_between(when, drawdown, 0, color='tab:red', alpha=0.15)
            twin.set_ylabel('strategy drawdown', fontsize=7)
            axis.set_title(f"{key} signals traded from the open (costs {COST_BPS_PER_SIDE:g} bps a side)")
            axis.legend(loc='upper left', fontsize=7)
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        # Coefficient paths (posterior mean +- 2 sd), shaded where the input was absent.
        for key, group in (('A', 'day'), ('W', 'week')):
            names = engine.data.names[group]
            if not names:
                continue
            ts = [t for t in sorted(records) if key in records[t] and 'coef_mean' in records[t][key]]
            if not ts:
                continue
            means = np.array([records[t][key]['coef_mean'][1:1 + len(names)] for t in ts])
            sds = np.array([records[t][key]['coef_sd'][1:1 + len(names)] for t in ts])
            masks = np.array([records[t][key]['mask'] for t in ts])
            when = dates[ts]
            for part in chunks(list(range(len(names))), 12):
                columns = 3
                rows_count = math.ceil(len(part) / columns)
                figure, axes = plt.subplots(rows_count, columns, figsize=(11.69, 8.27), squeeze=False)
                for axis in axes.flat[len(part):]:
                    axis.axis('off')
                for axis, i in zip(axes.flat, part):
                    axis.fill_between(when, means[:, i] - 2 * sds[:, i], means[:, i] + 2 * sds[:, i],
                                      color='tab:blue', alpha=0.25)
                    axis.plot(when, means[:, i], color='tab:blue', lw=0.8)
                    axis.fill_between(when, -1, 1, where=~masks[:, i], color='gray', alpha=0.15,
                                      transform=axis.get_xaxis_transform())
                    axis.axhline(0, color='black', lw=0.5)
                    axis.set_title(names[i], fontsize=8)
                    axis.tick_params(labelsize=6)
                figure.suptitle(f"Coefficient paths, {'A' if key == 'A' else 'weekly'} model "
                                f"(posterior mean ± 2 sd; gray = input absent)")
                figure.tight_layout()
                pdf.savefig(figure)
                plt.close(figure)

        # Retrain log and particle health.
        figure, axes = plt.subplots(2, 1, figsize=(11.69, 8.27))
        part = frame[frame['group'] == 'A']
        axes[0].plot(pd.to_datetime(part['date']), part['ess'], lw=0.8)
        axes[0].axhline(ESS_RETRAIN_FRACTION * N_PARTICLES, color='tab:red', lw=0.8)
        axes[0].set_title(f'Particle ESS of the A direction cloud (red: retrain threshold; N = {N_PARTICLES})')
        log = [entry for entry in engine.log if entry['model'] == 'A' and entry['kind'] == 'dir']
        for entry in log:
            if entry['session']:
                axes[0].axvline(pd.Timestamp(entry['session']), color='gray', lw=0.4, alpha=0.6)
        axes[1].axis('off')

        def log_line(entry):
            acceptance = '-' if entry['acceptance'] is None else f"{entry['acceptance']:.2f}"
            return (f"{entry['session']}  {entry['model']:<3}{entry['kind']:<5}{entry['reason'][:60]:<62}"
                    f"ESS {entry['ess_before']:7.0f} -> {entry['ess_after']:7.0f}  accept {acceptance}")
        body = [log_line(entry) for entry in engine.log
                if entry['model'] in ('A', 'W5') and entry['kind'] == 'dir'][-45:]
        axes[1].text(0, 1, 'Recent retrains (A and W5 direction clouds)\n' + '\n'.join(body), fontsize=6,
                     family='monospace', va='top')
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)


def backtest_window(bundle: Bundle, start, end, holdout: bool) -> Tuple[int, int, bool, List[str]]:
    """Inclusive session bounds, holdout flag and warnings shared by the walk-forwards."""
    dates = bundle.prices.dates
    start, end = np.datetime64(start, 'D'), np.datetime64(end, 'D')
    notes = []
    if start < dates[0]:
        notes.append(f"the range starts before {bundle.symbol}'s first stored session; testing from {day_text(dates[0])}")
        start = dates[0]
    if end > dates[-1]:
        notes.append(f"the range ends after the last stored session; testing to {day_text(dates[-1])}")
        end = dates[-1]
    lo = int(np.searchsorted(dates, start, 'left'))
    hi = int(np.searchsorted(dates, end, 'right')) - 1
    if lo > hi:
        raise UserError(f"No {bundle.symbol} sessions between {day_text(start)} and {day_text(end)}.")
    flagged = [day for day in bundle.prices.review if day_text(dates[lo]) <= day <= day_text(dates[hi])]
    if flagged:
        notes.append(f"closed over 20% away from NSE's Prev Close on {', '.join(flagged)}: "
                     f"check for an unadjusted split or bonus")
    holdout_from = (pd.Timestamp(day_text(dates[-1])) - pd.DateOffset(months=HOLDOUT_MONTHS)).to_datetime64()
    holdout_from = holdout_from.astype('datetime64[D]')
    touches = bool(dates[hi] > holdout_from)
    if touches and not holdout:
        raise UserError(f"The range reaches into the latest {HOLDOUT_MONTHS} months (after "
                        f"{day_text(holdout_from)}), kept back for a final check after choosing inputs. "
                        f"Add --holdout to test them anyway.")
    if touches:
        notes.append(f"includes the holdout months after {day_text(holdout_from)} (--holdout)")
    return lo, hi, touches, notes


def run_backtest(ticker: str, start, end, holdout: bool = False, workers=None, pdf: bool = True) -> dict:
    """Module 2: walk-forward over a date range; never reads or writes the saved state."""
    began = time.time()
    store = Store()
    bundle = build_bundle(store, ticker)
    for note in bundle.notes:
        say(f"  Candidate skipped: {note}")
    data = bundle.engine_data()
    dates = bundle.prices.dates
    lo, hi, touches, notes = backtest_window(bundle, start, end, holdout)
    t_start = last_schedule_index(data.schedule, lo)
    probe = Engine(data)
    first_rows = len(probe.window('A', t_start - 1, int(data.C[t_start]))[0])
    week_rows = max(len(probe.window(m, t_start - 1, int(data.C[t_start]))[0]) for m in WEEK_MODELS)
    if first_rows < MIN_WINDOW_ROWS_DAY:
        notes.append(f"thin window: the first daily retrain has {first_rows} rows "
                     f"(< {MIN_WINDOW_ROWS_DAY}); early predictions rest mostly on the prior")
    if week_rows < MIN_WINDOW_ROWS_WEEK:
        notes.append(f"thin window: the first weekly retrain has at most {week_rows} rows "
                     f"(< {MIN_WINDOW_ROWS_WEEK})")
    say(f"  Walk-forward for {bundle.symbol} from {day_text(data.dates[t_start])}, scoring "
        f"{day_text(dates[lo])} to {day_text(dates[hi])} ({hi - lo + 1} sessions)...")
    records, engine = walk_forward(data, t_start, lo, hi)
    outcomes = outcome_table(bundle)
    frame = prediction_frame(bundle, records, outcomes)
    weekly = frame[frame['group'] == 'W']
    summary = {'A': scores(frame[frame['group'] == 'A']), 'B': scores(frame[frame['group'] == 'B']),
               'W': scores(weekly[weekly['block_start']])}
    per_h = {h: scores(weekly[weekly['h'] == h]) for h in range(2, MAX_WEEK_SESSIONS + 1)
             if (weekly['h'] == h).any()}
    trading = trading_results(bundle, frame)
    table = inputs_table(bundle, records, outcomes, t_start, lo, hi, workers)
    lines = summary_text(bundle, lo, hi, t_start, notes, summary, per_h, trading, table)
    say()
    for line in lines:
        say(line)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    period = (f"{pd.Timestamp(day_text(dates[lo])):%d%m%Y}-{pd.Timestamp(day_text(dates[hi])):%d%m%Y}")
    base = charts_dir() / f"{bundle.symbol}_Bayesian_{period}_{stamp}"
    counter = 2
    while base.with_suffix('.pdf').exists() or base.with_suffix('.csv').exists():
        base = charts_dir() / f"{bundle.symbol}_Bayesian_{period}_{stamp}_{counter}"
        counter += 1
    charts_dir().mkdir(parents=True, exist_ok=True)
    write_prediction_csv(base.with_suffix('.csv'), bundle, frame)
    if pdf:
        write_atomic(base.with_suffix('.pdf'), lambda target: write_pdf(
            target, bundle, frame, records, engine, lo, hi, t_start, lines, summary, per_h, trading))
    fp = fingerprint(bundle)
    append_run_log(bundle, lo, hi, summary, fp, touches)
    say(f"  PDF: {base.with_suffix('.pdf') if pdf else 'skipped'}")
    say(f"  CSV: {base.with_suffix('.csv')}")
    say(f"  Took {time.time() - began:.0f}s.")
    return {'bundle': bundle, 'frame': frame, 'summary': summary, 'per_h': per_h, 'trading': trading,
            'table': table, 'records': records, 'engine': engine, 'lo': lo, 'hi': hi, 't_start': t_start,
            'notes': notes, 'pdf': base.with_suffix('.pdf') if pdf else None, 'csv': base.with_suffix('.csv')}


def main(argv=None):
    # Legacy Windows code pages cannot encode this script's output (σ, ±, ₹).
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Bayesian up/down odds and move ranges for NSE tickers.')
    parser.add_argument('ticker', help='index or stock symbol, e.g. NIFTY or RELIANCE')
    parser.add_argument('--test', metavar='DDMMYYYY-DDMMYYYY',
                        help='backtest over this date range instead of forecasting')
    parser.add_argument('--holdout', action='store_true',
                        help=f'allow --test inside the latest {HOLDOUT_MONTHS} months')
    parser.add_argument('--rebuild', action='store_true',
                        help='ignore the saved state and recompute from the last scheduled retrain')
    args = parser.parse_args(argv)
    try:
        if not OGN.DATA_ROOT.is_dir():
            raise UserError(f"Data folder not found: {OGN.DATA_ROOT}. Nothing was created; move or sync "
                            f"the MarketData_Parquet folder there first.")
        if args.holdout and not args.test:
            raise UserError('--holdout applies only with --test.')
        if args.test:
            start, end = parse_test_range(args.test)
            run_backtest(args.ticker, start, end, holdout=args.holdout)
        else:
            train_and_forecast(args.ticker, rebuild=args.rebuild)
    except UserError as error:
        say(f"Error: {error}")
        sys.exit(1)


if __name__ == '__main__':
    main()
