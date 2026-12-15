# -*- coding: utf-8 -*-
"""
Settings search for bayesian-OGN.py: the inputs and model settings that forecast best out of sample.

    python bayesian-tune.py NIFTY                        # every stage, two 12-month folds
    python bayesian-tune.py NIFTY --stages memory,prior  # chosen stages only
    python bayesian-tune.py NIFTY --models B             # judge by model B only
    python bayesian-tune.py NIFTY --holdout-check        # once, with the search's options, when you're done

Nothing here edits bayesian-OGN.py, the inputs CSV or the saved models. Each candidate runs the
script's own walk-forward (as --test does) on folds that end before the holdout, and one group of
settings changes at a time (coordinate search), in this order:

  memory  INTERVENTION_KEEP x VIX_SHOCK_Z: how much evidence survives breaks and VIX shocks
  decay   half-life and window of the daily models (A, B) and of the weekly models
  drop    backward elimination: an input stays only if it lowers log loss in every fold or clearly overall
  add     forward selection: a disabled input (Enabled = N) joins only if it passes the rule
  prior   PRIOR_SD: how hard the coefficients shrink towards zero
  move    EWMA_LAMBDA x RETURN_T_DF, judged by the interval score of the 90% move ranges
  policy  MAX_WIDTH and the GREEN/RED thresholds, from the final predictions (no reruns)

The rule: a change must lower the score in every fold, and the 90% block-bootstrap interval of the
pooled change must sit below zero (--rule consistent keeps only the first condition). Scores are
log loss per forecast (move stage: interval score). Daily and weekly models never share inputs or
state, so one walk-forward scores a daily and a weekly candidate together. Finished runs are cached
in Bayesian\\Tuning\\Cache, so an interrupted search resumes where it stopped.

Research estimates, not investment advice.
"""

import argparse
import contextlib
import csv
import dataclasses
import datetime
import hashlib
import importlib.util
import io
import itertools
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
BAYES_PATH = SCRIPT_DIR / 'bayesian-OGN.py'
BAYES_NAME = 'bayesian_ogn'

# ── Search space: edit freely. The script's current values always compete too. ──
MEMORY_GRID = {'INTERVENTION_KEEP': (0.5, 0.75, 1.0), 'VIX_SHOCK_Z': (4.0, 5.0, 6.0)}
DAY_DECAY = ((375, 500), (250, 500), (750, 500), (750, 750), (1000, 1000))  # HALF_LIFE_SESSIONS_DAY, WINDOW_SESSIONS_DAY
WEEK_DECAY = ((750, 1250), (500, 1250), (1250, 1250), (1250, 1750))         # HALF_LIFE_SESSIONS_WEEK, WINDOW_SESSIONS_WEEK
PRIOR_GRID = {'PRIOR_SD': (0.15, 0.25, 0.40)}
MOVE_GRID = {'EWMA_LAMBDA': (0.90, 0.94, 0.97), 'RETURN_T_DF': (4, 5, 8)}
POLICY_WIDTHS = (0.20, 0.25, 0.30, 0.35, 0.40, 1.0)              # MAX_WIDTH; 1.0 = no width cap
POLICY_THRESHOLDS = ((0.52, 0.48), (0.55, 0.45), (0.58, 0.42))   # LONG_LOWER, SHORT_UPPER
POLICY_MIN_TRADES = 10                                           # per fold, before a policy is suggested

STAGES = ('memory', 'decay', 'drop', 'add', 'prior', 'move', 'policy')
REPEATED = ('memory', 'decay', 'drop', 'add', 'prior')
MODELS = ('A', 'B', 'W')
GROUP_MODELS = {'day': ('A', 'B'), 'week': ('W',)}
DAY_ONLY = ('HALF_LIFE_SESSIONS_DAY', 'WINDOW_SESSIONS_DAY')
WEEK_ONLY = ('HALF_LIFE_SESSIONS_WEEK', 'WINDOW_SESSIONS_WEEK')
BUNDLE_SETTINGS = ('EWMA_LAMBDA', 'VOL_WARMUP', 'VIX_SHOCK_Z', 'VIX_SHOCK_WINDOW')  # change vol, rows or interventions
TUNABLE = ('INTERVENTION_KEEP', 'VIX_SHOCK_Z', 'VIX_SHOCK_WINDOW', 'HALF_LIFE_SESSIONS_DAY',
           'WINDOW_SESSIONS_DAY', 'HALF_LIFE_SESSIONS_WEEK', 'WINDOW_SESSIONS_WEEK', 'PRIOR_SD',
           'RETURN_PRIOR_SD', 'LOG_SIGMA_PRIOR_SD', 'EWMA_LAMBDA', 'VOL_WARMUP', 'RETURN_T_DF')
CACHE_VERSION = 1


def load_module(path: Path, name: str):
    """Loads a script by path, registered under `name` so its classes pickle across processes."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_BAYES = None


def bayes_module():
    global _BAYES
    if _BAYES is None:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        _BAYES = load_module(BAYES_PATH, BAYES_NAME)
    return _BAYES


@contextlib.contextmanager
def applied(module, settings: dict):
    """Sets module globals for the duration of the block, then restores them."""
    old = {name: getattr(module, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(module, name, value)


def _typed(value, like):
    """A grid value in the type of the script's current value (5 -> 5.0 when it holds 4.0)."""
    if isinstance(like, bool) or not isinstance(like, (int, float)):
        return value
    if isinstance(like, float):
        return float(value)
    return int(value) if float(value).is_integer() else value


def _fmt(value) -> str:
    return f'{value:g}' if isinstance(value, float) else str(value)


@dataclasses.dataclass(frozen=True)
class Config:
    """One candidate: settings that differ from the script's, and each group's inputs (spec indices)."""
    settings: Tuple[Tuple[str, object], ...]
    day: Tuple[int, ...]
    week: Tuple[int, ...]

    def value(self, name: str, base: dict):
        return dict(self.settings).get(name, base[name])

    def changed(self, base: dict, **values) -> 'Config':
        merged = dict(self.settings)
        for name, value in values.items():
            if name not in TUNABLE:
                raise ValueError(f'{name} is not a tunable setting (see TUNABLE)')
            merged[name] = _typed(value, base[name])
        kept = tuple(sorted((name, value) for name, value in merged.items() if value != base[name]))
        return dataclasses.replace(self, settings=kept)

    def inputs(self, group: str) -> Tuple[int, ...]:
        return self.day if group == 'day' else self.week

    def with_inputs(self, group: str, inputs) -> 'Config':
        return dataclasses.replace(self, **{group: tuple(sorted(inputs))})


def half_key(config: Config, group: str):
    """What a group's predictions depend on: its inputs and the settings that reach it."""
    skip = WEEK_ONLY if group == 'day' else DAY_ONLY
    return group, config.inputs(group), tuple(item for item in config.settings if item[0] not in skip)


def shared_key(config: Config):
    return tuple(item for item in config.settings if item[0] not in DAY_ONLY + WEEK_ONLY)


def merge(day: Optional[Config], week: Optional[Config]) -> Config:
    """One walk-forward for a daily and a weekly candidate with the same shared settings."""
    if day is None or week is None:
        return day or week
    settings = dict(item for item in day.settings if item[0] not in WEEK_ONLY)
    settings.update(item for item in week.settings if item[0] in WEEK_ONLY)
    return Config(tuple(sorted(settings.items())), day.day, week.week)


@dataclasses.dataclass(frozen=True)
class Fold:
    label: str
    lo: int
    hi: int


def holdout_boundary(b, dates: np.ndarray) -> np.datetime64:
    """run_backtest's rule: sessions after this day are the holdout."""
    stamp = pd.Timestamp(b.day_text(dates[-1])) - pd.DateOffset(months=b.HOLDOUT_MONTHS)
    return stamp.to_datetime64().astype('datetime64[D]')


def make_folds(b, bundle, count: int, months: int, periods: Optional[str]) -> List[Fold]:
    """Month-aligned folds ending before the holdout (stable for a month, so the cache keeps), or --periods."""
    dates = bundle.prices.dates
    boundary = holdout_boundary(b, dates)
    spans = []
    if periods:
        spans = sorted(b.parse_test_range(text) for text in periods.split(',') if text.strip())
    else:
        if count < 1 or months < 1:
            raise b.UserError('--folds and --fold-months must be at least 1.')
        last_month = pd.Timestamp(b.day_text(boundary)).to_period('M') - 1
        for k in range(count, 0, -1):
            final = last_month - (k - 1) * months
            first = final - (months - 1)
            spans.append((np.datetime64(first.start_time.date(), 'D'), np.datetime64(final.end_time.date(), 'D')))
    folds = []
    for start, end in spans:
        lo = int(np.searchsorted(dates, start, 'left'))
        hi = int(np.searchsorted(dates, end, 'right')) - 1
        if lo > hi:
            raise b.UserError(f"No {bundle.symbol} sessions between {b.day_text(start)} and {b.day_text(end)}.")
        if dates[hi] > boundary:
            raise b.UserError(f"The fold {b.day_text(dates[lo])} to {b.day_text(dates[hi])} reaches into the "
                              f"holdout (sessions after {b.day_text(boundary)}). End tuning folds on or before it.")
        if lo < 1:
            raise b.UserError(f"The fold starting {b.day_text(dates[lo])} has no history before it.")
        if folds and lo <= folds[-1].hi:
            raise b.UserError('Tuning periods overlap.')
        folds.append(Fold(f'{b.day_text(dates[lo])}..{b.day_text(dates[hi])}', lo, hi))
    if not folds:
        raise b.UserError('No tuning folds.')
    return folds


def _hashable(array) -> bytes:
    array = np.asarray(array)
    if array.dtype.kind == 'f':
        array = np.where(np.isfinite(array), array, -1e300)
    elif array.dtype.kind == 'M':
        array = array.astype('datetime64[D]').view(np.int64)
    return np.ascontiguousarray(array).tobytes()


# ── Walk-forward runs (in this process, or in worker processes) ─────────────

_WORKER: dict = {}


def _init_worker(path: str, name: str, bundle_bytes: bytes, base: dict):
    if str(Path(path).parent) not in sys.path:
        sys.path.insert(0, str(Path(path).parent))
    b = load_module(Path(path), name)
    _WORKER.update(b=b, bundle=pickle.loads(bundle_bytes), base=base, derived={})


def _derive(b, bundle, task):
    """The bundle under the task's volatility and VIX-shock settings (build_bundle's last steps)."""
    key = task['bundle_key']
    if key is None:
        return bundle
    derived = _WORKER['derived']
    if key not in derived:
        vol = b.ewma_vol(bundle.prices.move, len(bundle.sessions))
        rows = b.build_rows(bundle.prices, vol, bundle.ends, bundle.left)
        if task['shocks'] is None:
            interventions, reasons, C = bundle.interventions, bundle.reasons, bundle.C
        else:
            interventions, reasons, C = b.intervention_flags(bundle.sessions, task['shocks'])
        derived[key] = dataclasses.replace(bundle, vol=vol, rows=rows, interventions=interventions,
                                           reasons=reasons, C=C)
    return derived[key]


def _evaluate(task):
    """(index, prediction frame, error): the script's walk-forward over one fold."""
    b = _WORKER['b']
    try:
        with applied(b, {**_WORKER['base'], **dict(task['settings'])}):
            bundle = _derive(b, _WORKER['bundle'], task)
            data = bundle.engine_data(list(task['day']), list(task['week']))
            t_start = b.last_schedule_index(data.schedule, task['lo'])
            records, _ = b.walk_forward(data, t_start, task['lo'], task['hi'])
            frame = b.prediction_frame(bundle, records, b.outcome_table(bundle))
        return task['index'], frame.drop(columns=['tag']), None
    except Exception as error:
        return task['index'], None, f'{type(error).__name__}: {error}'


def _minutes(seconds: float) -> str:
    return f'{seconds / 60:.1f} min'


class Evaluator:
    """Predictions for (configuration, fold) pairs. Each group's half is cached on its own, on disk."""

    def __init__(self, b, bundle, store, folds: List[Fold], base: dict, workers: int, say):
        self.b, self.bundle, self.store, self.folds, self.base = b, bundle, store, folds, base
        self.workers, self.say = workers, say
        self.cache_dir = b.bayes_dir('Tuning', 'Cache', bundle.symbol)
        self.script_hash = hashlib.sha256(BAYES_PATH.read_bytes()).hexdigest()
        self.data_hashes: Dict[Fold, str] = {}
        self.memo: dict = {}
        self.shocks: dict = {}
        self.pool = None
        self.runs = 0
        self.parallel = workers > 1 and _evaluate.__module__ == '__main__'
        if not self.parallel:
            _WORKER.update(b=b, bundle=bundle, base=base, derived={})

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None

    def data_hash(self, fold: Fold) -> str:
        """Everything a fold's walk-forward reads; later sessions never enter it."""
        if fold not in self.data_hashes:
            b, bundle = self.b, self.bundle
            k = min(bundle.n_hist, fold.hi + 3 * b.MAX_WEEK_SESSIONS + 1)
            prices, features = bundle.prices, bundle.features
            digest = hashlib.sha256()
            for array in (bundle.sessions[:k], prices.open[:k], prices.close[:k], prices.prev_ref[:k],
                          prices.move[:k], features.values[:k], features.present[:k], bundle.ends[:k],
                          bundle.left[:k]):
                digest.update(_hashable(array))
            frame = self.store.macro('INDIAVIX')
            if frame is not None:
                vix = b.series_of(frame, 'Value')
                vix = vix[vix.index <= pd.Timestamp(b.day_text(bundle.sessions[k - 1]))]
                digest.update(_hashable(vix.to_numpy()))
                digest.update(_hashable(vix.index.to_numpy(dtype='datetime64[ns]')))
            self.data_hashes[fold] = digest.hexdigest()
        return self.data_hashes[fold]

    def path(self, half, fold: Fold) -> Path:
        group, inputs, settings = half
        skip = WEEK_ONLY if group == 'day' else DAY_ONLY
        effective = {**self.base, **dict(settings)}
        payload = {'version': CACHE_VERSION, 'script': self.script_hash, 'data': self.data_hash(fold),
                   'ticker': self.bundle.symbol, 'group': group, 'fold': fold.label,
                   'inputs': [{key: value for key, value in self.bundle.specs[j].signature().items()
                               if key != 'horizon'} for j in inputs],
                   'settings': {name: effective[name] for name in sorted(effective) if name not in skip}}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:32]
        return self.cache_dir / f'{group}_{key}.parquet'

    def frame(self, half, fold: Fold) -> Optional[pd.DataFrame]:
        key = (half, fold)
        if key not in self.memo:
            path = self.path(half, fold)
            if not path.exists():
                return None
            try:
                self.memo[key] = pd.read_parquet(path)
            except Exception:
                return None
        value = self.memo[key]
        return None if isinstance(value, str) else value

    def _have(self, half, fold: Fold) -> bool:
        return (half, fold) in self.memo or self.frame(half, fold) is not None

    def rows(self, config: Config, models: Sequence[str], fold: Fold) -> Optional[pd.DataFrame]:
        parts = []
        for group in ('day', 'week'):
            wanted = [m for m in GROUP_MODELS[group] if m in models]
            if not wanted:
                continue
            frame = self.frame(half_key(config, group), fold)
            if frame is None:
                return None
            parts.append(frame[frame['group'].isin(wanted)])
        return pd.concat(parts, ignore_index=True) if parts else None

    def ensure(self, configs: Sequence[Config], folds: Optional[Sequence[Fold]] = None):
        """Runs whatever isn't cached, pairing daily and weekly halves into shared walk-forwards."""
        folds = self.folds if folds is None else list(folds)
        wanted: Dict[Fold, Tuple[dict, dict]] = {}
        for config in configs:
            for side, group in enumerate(('day', 'week')):
                half = half_key(config, group)
                for fold in folds:
                    if not self._have(half, fold):
                        wanted.setdefault(fold, ({}, {}))[side].setdefault(half, config)
        tasks = []
        for fold in folds:
            if fold not in wanted:
                continue
            buckets: dict = {}
            for side, halves in enumerate(wanted[fold]):
                for half in sorted(halves, key=repr):
                    config = halves[half]
                    buckets.setdefault(shared_key(config), ([], []))[side].append(config)
            for shared in sorted(buckets, key=repr):
                days, weeks = buckets[shared]
                for day, week in itertools.zip_longest(days, weeks):
                    tasks.append((merge(day, week), fold))
        self._run(tasks)

    def _payload(self, index: int, config: Config, fold: Fold) -> dict:
        key = tuple((name, config.value(name, self.base)) for name in BUNDLE_SETTINGS)
        base_key = tuple((name, self.base[name]) for name in BUNDLE_SETTINGS)
        vix = (config.value('VIX_SHOCK_Z', self.base), config.value('VIX_SHOCK_WINDOW', self.base))
        shocks = None
        if vix != (self.base['VIX_SHOCK_Z'], self.base['VIX_SHOCK_WINDOW']):
            if vix not in self.shocks:
                with applied(self.b, {'VIX_SHOCK_Z': vix[0], 'VIX_SHOCK_WINDOW': vix[1]}):
                    self.shocks[vix] = self.b.vix_shock_days(self.store)
            shocks = self.shocks[vix]
        return {'index': index, 'settings': config.settings, 'bundle_key': None if key == base_key else key,
                'shocks': shocks, 'day': config.day, 'week': config.week, 'lo': fold.lo, 'hi': fold.hi}

    def _pool(self):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_init_worker,
                                            initargs=(str(BAYES_PATH), BAYES_NAME, pickle.dumps(self.bundle),
                                                      self.base))
        return self.pool

    def _store(self, config: Config, fold: Fold, frame: pd.DataFrame):
        for group in ('day', 'week'):
            half = half_key(config, group)
            part = frame[frame['group'].isin(GROUP_MODELS[group])].reset_index(drop=True)
            self.memo[(half, fold)] = part
            self.b.write_atomic(self.path(half, fold), lambda target, part=part: part.to_parquet(target, index=False))

    def _run(self, tasks: List[Tuple[Config, Fold]]):
        if not tasks:
            return
        payloads = [self._payload(index, config, fold) for index, (config, fold) in enumerate(tasks)]
        workers = min(self.workers, len(tasks)) if self.parallel else 1
        self.say(f"  Running {len(tasks)} walk-forward(s){f' on {workers} processes' if workers > 1 else ''}...")
        began = shown = time.time()
        done = 0

        def finish(result):
            nonlocal done, shown
            index, frame, error = result
            config, fold = tasks[index]
            done += 1
            self.runs += 1
            if error:
                for group in ('day', 'week'):
                    self.memo[(half_key(config, group), fold)] = error
                self.say(f"    A run failed on {fold.label}: {error}")
            else:
                self._store(config, fold, frame)
            now = time.time()
            if done == len(tasks) or now - shown >= 60:
                shown = now
                left = (now - began) / done * (len(tasks) - done)
                self.say(f"    {done}/{len(tasks)} done, {_minutes(now - began)} so far"
                         f"{f', about {_minutes(left)} left' if done < len(tasks) else ''}")

        if workers > 1:
            pool = self._pool()
            for future in as_completed([pool.submit(_evaluate, payload) for payload in payloads]):
                finish(future.result())
        else:
            for payload in payloads:
                finish(_evaluate(payload))


# ── Scores ──────────────────────────────────────────────────────────────────

def tags(low, high, max_width: float, long_lower: float, short_upper: float) -> np.ndarray:
    """signal_tag for whole columns, with the thresholds as arguments."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    out = np.full(low.shape, 'GRAY', dtype=object)
    narrow = (high - low) <= max_width
    green = narrow & (low > long_lower)
    out[green] = 'GREEN'
    out[narrow & ~green & (high < short_upper)] = 'RED'
    return out


def _logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _interval_score(low, high, move, alpha):
    """Gneiting and Raftery's score of a central (1 - alpha) range: width plus miss penalties."""
    return (high - low) + (2 / alpha) * np.maximum(low - move, 0) + (2 / alpha) * np.maximum(move - high, 0)


def session_diffs(candidate: pd.DataFrame, incumbent: pd.DataFrame, metric: str, alpha: float) -> pd.Series:
    """Per session: the mean over models of the candidate's score minus the incumbent's."""
    c, i = candidate.set_index(['t', 'group']), incumbent.set_index(['t', 'group'])
    common = c.index.intersection(i.index)
    c, i = c.loc[common], i.loc[common]
    y = i['y'].to_numpy(float)
    if metric == 'logloss':
        ok = np.isfinite(y)
        diff = _logloss(c['p'].to_numpy(float)[ok], y[ok]) - _logloss(i['p'].to_numpy(float)[ok], y[ok])
    else:
        columns = ('move', 'move_low', 'move_high')
        ok = np.all([np.isfinite(frame[name].to_numpy(float)) for frame in (c, i) for name in columns], axis=0)
        move = i['move'].to_numpy(float)[ok]
        scored = [_interval_score(f['move_low'].to_numpy(float)[ok], f['move_high'].to_numpy(float)[ok], move, alpha)
                  for f in (c, i)]
        groups = common.get_level_values('group')[ok]
        norm = pd.Series(scored[1]).groupby(np.asarray(groups)).transform('mean').to_numpy()
        diff = (scored[0] - scored[1]) / np.where(norm > 0, norm, np.nan)
    sessions = common.get_level_values('t')[ok]
    return pd.Series(diff, index=sessions).groupby(level=0).mean().sort_index()


def metrics(rows: Optional[pd.DataFrame], policy) -> Optional[dict]:
    if rows is None or rows.empty:
        return None
    scored = rows[np.isfinite(rows['y'].astype(float))]
    if scored.empty:
        return None
    y = scored['y'].to_numpy(float)
    p = np.clip(scored['p'].to_numpy(float), 1e-9, 1 - 1e-9)
    base = np.clip(scored['base'].to_numpy(float), 1e-9, 1 - 1e-9)
    brier, brier_base = float(np.mean((p - y) ** 2)), float(np.mean((base - y) ** 2))
    width = (rows['high'] - rows['low']).to_numpy(float)
    ranged = scored[np.isfinite(scored['move_low'].astype(float)) & np.isfinite(scored['move'].astype(float))]
    inside = (ranged['move'] >= ranged['move_low']) & (ranged['move'] <= ranged['move_high'])
    return {'n': int(len(y)), 'logloss': float(np.mean(_logloss(p, y))),
            'skill': 1 - brier / brier_base if brier_base > 0 else np.nan,
            'width': float(np.median(width) * 100), 'within': float(np.mean(width <= policy[0])),
            'signals': int((tags(rows['low'], rows['high'], *policy) != 'GRAY').sum()),
            'coverage': float(inside.mean()) if len(ranged) else np.nan}


# ── The search ──────────────────────────────────────────────────────────────

class Report:
    """Prints each line and keeps it for the report file."""

    def __init__(self, b):
        self.b, self.lines = b, []

    def __call__(self, text=''):
        self.lines.append(str(text))
        self.b.say(text)


class Tuner:
    def __init__(self, b, bundle, ev: Evaluator, base: dict, models, rule: str, trade_model: str, say):
        self.b, self.bundle, self.ev, self.base = b, bundle, ev, base
        self.models, self.rule, self.trade_model, self.say = tuple(models), rule, trade_model, say
        self.baseline = Config((), tuple(bundle.enabled('day')), tuple(bundle.enabled('week')))
        self.config = self.baseline
        self.removed = {'day': set(), 'week': set()}
        self.added = {'day': set(), 'week': set()}
        self.policy = (b.MAX_WIDTH, b.LONG_LOWER, b.SHORT_UPPER)
        self.suggested_policy = None
        self.table: List[dict] = []
        self.pass_number = 1

    def models_of(self, group: str) -> Tuple[str, ...]:
        return tuple(m for m in GROUP_MODELS[group] if m in self.models)

    def name(self, j: int) -> str:
        return self.bundle.specs[j].name

    def has_data(self, j: int) -> bool:
        features = self.bundle.features
        return not features.no_data[j] and any(features.present[f.lo:f.hi + 1, j].any() for f in self.ev.folds)

    def describe(self, config: Config, reference: Config) -> str:
        parts = []
        for name in sorted({n for n, _ in config.settings} | {n for n, _ in reference.settings}):
            value = config.value(name, self.base)
            if value != reference.value(name, self.base):
                parts.append(f'{name} {_fmt(value)}')
        for group in ('day', 'week'):
            old, new = set(reference.inputs(group)), set(config.inputs(group))
            parts += [f'+{self.name(j)} ({group})' for j in sorted(new - old)]
            parts += [f'-{self.name(j)} ({group})' for j in sorted(old - new)]
        return ', '.join(parts) or '(no change)'

    def compare(self, candidate: Config, incumbent: Config, models, metric='logloss', folds=None,
                label='') -> Optional[dict]:
        folds = self.ev.folds if folds is None else folds
        means, parts = [], []
        for fold in folds:
            c, i = self.ev.rows(candidate, models, fold), self.ev.rows(incumbent, models, fold)
            if c is None or i is None:
                return None
            diff = session_diffs(c, i, metric, 1 - self.b.CREDIBLE)
            means.append(float(diff.mean()) if len(diff) else np.nan)
            parts.append(diff)
        values = pd.concat(parts).to_numpy(float) if parts else np.array([])
        values = values[np.isfinite(values)]
        if not len(values):
            return None
        low, high = self.b.block_bootstrap(values, self.b.BOOTSTRAP_BLOCK_DAY, f'{self.bundle.symbol}|{label}')
        return {'folds': means, 'mean': float(values.mean()), 'low': low, 'high': high, 'n': int(len(values))}

    def better(self, result: Optional[dict]) -> bool:
        if result is None or not all(np.isfinite(m) and m < 0 for m in result['folds']):
            return False
        return self.rule == 'consistent' or (np.isfinite(result['high']) and result['high'] < 0)

    def keeps(self, result: Optional[dict]) -> bool:
        """For drop results (without minus with): the input helps in every fold, or clearly overall."""
        if result is None:
            return True
        return all(np.isfinite(m) and m > 0 for m in result['folds']) or (np.isfinite(result['low'])
                                                                           and result['low'] > 0)

    def quality(self, config: Config, models) -> Tuple[float, int]:
        """Median 90% interval width (points) and GREEN/RED count under the current policy."""
        widths, signals = [], 0
        for fold in self.ev.folds:
            rows = self.ev.rows(config, models, fold)
            if rows is None:
                return np.nan, 0
            widths.append((rows['high'] - rows['low']).to_numpy(float))
            signals += int((tags(rows['low'], rows['high'], *self.policy) != 'GRAY').sum())
        return float(np.median(np.concatenate(widths)) * 100), signals

    def verdict(self, result: Optional[dict], chosen: bool, kind: str) -> str:
        if result is None:
            return 'failed'
        folds = result['folds']
        if all(abs(m) < 1e-12 for m in folds):
            return 'same predictions'
        if kind == 'drop':
            if chosen:
                return 'dropped'
            if all(m > 0 for m in folds):
                return 'keep: helps in every fold'
            return 'keep: clearly helps overall' if self.keeps(result) else 'removable'
        if chosen:
            return 'added' if kind == 'add' else 'chosen'
        if self.better(result):
            return 'passes'
        if all(m < 0 for m in folds):
            return 'better in every fold, not clearly'
        if all(m > 0 for m in folds):
            return 'worse'
        return 'mixed'

    def show(self, stage: str, rows, metric: str, current, models, round_number=''):
        scale, unit = (1000, 'log loss per forecast x1000') if metric == 'logloss' else (100, 'interval score, % change')
        n = len(self.ev.folds)
        self.say(f"  Change vs the current choice ({unit}; negative = better), on {'+'.join(models)}:")
        self.say('    ' + ''.join(f'{f"fold {i}":>9}' for i in range(1, n + 1))
                 + f"{'pooled [90% interval]':>26}{'width':>7}{'signals':>8}  {'verdict':<34}candidate")
        self.say('    ' + ' ' * (9 * n + 26) + f"{current[0]:7.1f}{current[1]:8d}  {'':<34}(current)")
        order = sorted(rows, key=lambda row: row[1]['mean'] if row[1] is not None else np.inf)
        for label, result, quality, verdict in order:
            if result is None:
                cells = f"{'-':>{9 * n}}{'-':>26}"
            else:
                cells = ''.join(f'{m * scale:+9.2f}' if np.isfinite(m) else f"{'-':>9}" for m in result['folds'])
                pooled = f"{result['mean'] * scale:+.2f} [{result['low'] * scale:+.2f}, {result['high'] * scale:+.2f}]"
                cells += f'{pooled:>26}'
            self.say(f"    {cells}{quality[0]:7.1f}{quality[1]:8d}  {verdict:<34}{label}")
            record = {'pass': self.pass_number, 'stage': stage, 'round': round_number, 'candidate': label,
                      'models': '+'.join(models), 'unit': unit, 'verdict': verdict,
                      'width_pts': round(quality[0], 2), 'signals': quality[1]}
            for i in range(n):
                record[f'fold_{i + 1}'] = round(result['folds'][i] * scale, 4) if result else ''
            for key in ('mean', 'low', 'high'):
                record[key] = round(result[key] * scale, 4) if result else ''
            self.table.append(record)

    def judge(self, stage: str, title: str, candidates: List[Config], models, metric='logloss') -> Optional[Config]:
        """Compares each candidate with the incumbent; the best one that passes the rule, if any."""
        self.say()
        self.say(title)
        results, best = [], None
        for config in candidates:
            label = self.describe(config, self.config)
            result = self.compare(config, self.config, models, metric, label=f'{stage}|{label}')
            results.append((config, label, result))
            if self.better(result) and (best is None or result['mean'] < best[2]['mean']):
                best = (config, label, result)
        rows = [(label, result, self.quality(config, models),
                 self.verdict(result, best is not None and config == best[0], 'change'))
                for config, label, result in results]
        self.show(stage, rows, metric, self.quality(self.config, models), models)
        if best:
            self.say(f"  Chosen: {best[1]}")
            return best[0]
        self.say('  Kept the current choice: no candidate passed the rule.')
        return None

    def candidates(self, options: Sequence[dict]) -> List[Config]:
        out = []
        for values in options:
            config = self.config.changed(self.base, **values)
            if config != self.config and config not in out:
                out.append(config)
        return out

    def settings_stage(self, stage: str, title: str, grid: Dict[str, Sequence], models, metric='logloss'):
        if not models:
            return
        names = list(grid)
        options = [dict(zip(names, combo)) for combo in itertools.product(*grid.values())]
        candidates = self.candidates(options)
        if not candidates:
            return
        self.ev.ensure([self.config] + candidates)
        chosen = self.judge(stage, title, candidates, models, metric)
        if chosen:
            self.config = self.config.changed(self.base, **{n: chosen.value(n, self.base) for n in names})

    def stage_memory(self):
        self.settings_stage('memory', 'Stage memory: how much evidence survives breaks and India VIX shocks',
                            MEMORY_GRID, self.models)

    def stage_decay(self):
        day = (self.candidates([dict(zip(DAY_ONLY, pair)) for pair in DAY_DECAY])
               if self.models_of('day') else [])
        week = (self.candidates([dict(zip(WEEK_ONLY, pair)) for pair in WEEK_DECAY])
                if self.models_of('week') else [])
        if not day and not week:
            return
        self.ev.ensure([self.config] + day + week)
        chosen_day = self.judge('decay', 'Stage decay: half-life and window of the daily models', day,
                                self.models_of('day')) if day else None
        chosen_week = self.judge('decay', 'Stage decay: half-life and window of the weekly models', week,
                                 self.models_of('week')) if week else None
        for chosen, names in ((chosen_day, DAY_ONLY), (chosen_week, WEEK_ONLY)):
            if chosen:
                self.config = self.config.changed(self.base, **{n: chosen.value(n, self.base) for n in names})

    def stage_prior(self):
        self.settings_stage('prior', 'Stage prior: PRIOR_SD, how hard coefficients shrink towards zero',
                            PRIOR_GRID, self.models)

    def stage_move(self):
        self.settings_stage('move', 'Stage move: volatility memory and tails of the 90% move ranges',
                            MOVE_GRID, self.models, metric='interval')

    def addable(self, group: str) -> List[int]:
        current = set(self.config.inputs(group))
        return [j for j, spec in enumerate(self.bundle.specs)
                if j not in current and j not in self.removed[group] and spec.in_group(group) and self.has_data(j)]

    def stage_drop(self):
        self.stage_inputs('drop')

    def stage_add(self):
        self.stage_inputs('add')

    def stage_inputs(self, mode: str):
        groups = [g for g in ('day', 'week') if self.models_of(g)]
        if mode == 'drop':
            idle = sorted({self.name(j) for g in groups for j in self.config.inputs(g) if not self.has_data(j)})
            if idle:
                self.say(f"\nNot judged, no data in the folds (kept as they are): {', '.join(idle)}")
        title = ('Stage drop: an input stays only if it lowers log loss in every fold or clearly overall'
                 if mode == 'drop' else 'Stage add: a disabled input joins only if it passes the rule')
        active, round_number = groups, 0
        while active:
            round_number += 1
            proposals = {}
            for group in active:
                current = set(self.config.inputs(group))
                if mode == 'drop':
                    options = [(j, current - {j}) for j in sorted(current) if self.has_data(j)]
                else:
                    options = [(j, current | {j}) for j in self.addable(group)]
                proposals[group] = [(j, self.config.with_inputs(group, inputs)) for j, inputs in options]
            active = [g for g in active if proposals[g]]
            if not active:
                break
            self.ev.ensure([config for g in active for _, config in proposals[g]])
            still = []
            for group in active:
                models = self.models_of(group)
                self.say()
                self.say(f"{title}. Round {round_number}, {group} inputs")
                results, best = [], None
                for j, config in proposals[group]:
                    result = self.compare(config, self.config, models,
                                          label=f'{mode}|{group}|{self.name(j)}|{len(self.config.inputs(group))}')
                    ok = not self.keeps(result) if mode == 'drop' else self.better(result)
                    results.append((j, config, result))
                    if ok and (best is None or result['mean'] < best[2]['mean']):
                        best = (j, config, result)
                sign = '-' if mode == 'drop' else '+'
                rows = [(f'{sign}{self.name(j)} ({group})', result, self.quality(config, models),
                         self.verdict(result, best is not None and j == best[0], mode))
                        for j, config, result in results]
                self.show(mode, rows, 'logloss', self.quality(self.config, models), models, round_number)
                if best:
                    j = best[0]
                    inputs = set(self.config.inputs(group))
                    self.config = self.config.with_inputs(group, inputs - {j} if mode == 'drop' else inputs | {j})
                    (self.removed if mode == 'drop' else self.added)[group].add(j)
                    self.say(f"  {'Dropped' if mode == 'drop' else 'Added'} {self.name(j)} ({group}).")
                    still.append(group)
                else:
                    self.say('  No input passed the rule.')
            active = still

    def stage_policy(self):
        """Tags and trades of the final predictions under each threshold set; no reruns."""
        model = self.trade_model
        if model not in self.models:
            self.say(f"\nStage policy skipped: --trade-model {model} is not among the judged models.")
            return
        b = self.b
        combos = sorted({(w, lo, hi) for w in POLICY_WIDTHS for lo, hi in POLICY_THRESHOLDS} | {self.policy})
        frames = {}
        for fold in self.ev.folds:
            rows = self.ev.rows(self.config, (model,), fold)
            if rows is None:
                self.say('\nStage policy skipped: predictions missing.')
                return
            rows = rows[np.isfinite(rows['y'].astype(float))]
            frames[fold] = rows[rows['block_start']] if model == 'W' else rows
        self.say()
        self.say(f"Stage policy: tags and trades of model {model} from the open "
                 f"(costs {b.COST_BPS_PER_SIDE:g} bps a side), final settings, no reruns")
        n = len(self.ev.folds)
        self.say('    ' + f"{'MAX_WIDTH':>9}{'GREEN/RED':>12}"
                 + ''.join(f"{f'fold {i}: trades, hit, net':>30}" for i in range(1, n + 1)))
        results = []
        for combo in combos:
            cells = []
            for fold in self.ev.folds:
                frame = frames[fold]
                labels = tags(frame['low'], frame['high'], *combo)
                trades = b.trade_table(self.bundle, frame.assign(tag=labels), weekly=(model == 'W'))
                active = trades['position'].to_numpy() != 0
                y = frame['y'].to_numpy(float)
                signal = labels != 'GRAY'
                hits = ((labels == 'GREEN') & (y == 1)) | ((labels == 'RED') & (y == 0))
                hit = float(hits[signal].mean()) if signal.any() else np.nan
                cells.append((int(active.sum()), hit, float(trades['strategy'].to_numpy(float)[active].sum())))
            results.append((combo, cells))
            current = '  (current)' if combo == self.policy else ''
            text = ''.join(f"{trades_n:>10}{('-' if not np.isfinite(hit) else f'{hit:.0%}'):>8}{net:+11.2%}"
                           for trades_n, hit, net in cells)
            self.say(f"    {combo[0]:>9g}{f'{combo[1]:g}/{combo[2]:g}':>12}{text}{current}")
            self.table.append({'pass': self.pass_number, 'stage': 'policy', 'round': '', 'models': model,
                               'candidate': f'MAX_WIDTH {combo[0]:g}, LONG_LOWER {combo[1]:g}, SHORT_UPPER {combo[2]:g}',
                               'unit': 'trades / hit / net return per fold',
                               **{f'fold_{i + 1}': f'{c[0]} / {c[1]:.3f} / {c[2]:+.4f}' for i, c in enumerate(cells)}})
        eligible = [(combo, cells) for combo, cells in results
                    if all(trades_n >= POLICY_MIN_TRADES and net > 0 for trades_n, _, net in cells)]
        if eligible:
            combo, cells = max(eligible, key=lambda item: min(net for _, _, net in item[1]))
            self.suggested_policy = combo
            self.say(f"  Best worst-fold net return with at least {POLICY_MIN_TRADES} trades and a profit in every "
                     f"fold: MAX_WIDTH {combo[0]:g}, LONG_LOWER {combo[1]:g}, SHORT_UPPER {combo[2]:g}.")
        else:
            self.say(f"  No threshold set made money in every fold with at least {POLICY_MIN_TRADES} trades: "
                     f"keep the current policy.")
        self.say('  Trading results are noisy; treat this as a suggestion and confirm it on the holdout.')

    def run(self, stages: Sequence[str], passes: int):
        for number in range(1, passes + 1):
            self.pass_number = number
            before = self.config
            if passes > 1:
                self.say()
                self.say(f"=== Pass {number} of {passes} ===")
            for stage in REPEATED:
                if stage in stages:
                    getattr(self, f'stage_{stage}')()
            if self.config == before:
                break
        if 'move' in stages:
            self.stage_move()
        if 'policy' in stages:
            self.stage_policy()

    def show_metrics(self, configs: List[Config], folds: Sequence[Fold], arrow: bool):
        columns = (('log loss', 'logloss', lambda v: f'{v:.4f}'), ('skill/base', 'skill', lambda v: f'{v:+.2%}'),
                   ('width pts', 'width', lambda v: f'{v:.1f}'), ('within cap', 'within', lambda v: f'{v:.0%}'),
                   ('signals', 'signals', str), ('coverage', 'coverage', lambda v: f'{v:.0%}'))
        rows = []
        for model in self.models:
            for fold in folds:
                found = [metrics(self.ev.rows(config, (model,), fold), self.policy) for config in configs]
                if any(m is None for m in found):
                    continue
                cells = [' -> '.join(form(m[key]) if np.isfinite(m[key]) else '-' for m in found)
                         for _, key, form in columns]
                rows.append(('W all' if model == 'W' else model, fold.label, found[0]['n'], cells))
        widths = [max([len(title)] + [len(row[3][i]) for row in rows]) for i, (title, _, _) in enumerate(columns)]
        if arrow:
            self.say('    Each cell: baseline -> final.')
        self.say(f"    {'model':<6}{'fold':<24}{'n':>5}  "
                 + '  '.join(f'{title:<{width}}' for (title, _, _), width in zip(columns, widths)))
        for model, label, n, cells in rows:
            self.say(f"    {model:<6}{label:<24}{n:>5}  " + '  '.join(f'{c:<{w}}' for c, w in zip(cells, widths)))

    def summary(self, inputs_path: Optional[Path], command: str, checking: bool):
        b = self.b
        self.say()
        self.say('=' * 100)
        self.say('Result')
        changed = self.config != self.baseline
        self.show_metrics([self.baseline, self.config] if changed else [self.baseline], self.ev.folds, changed)
        if changed:
            result = self.compare(self.config, self.baseline, self.models, label='final')
            if result:
                folds = ', '.join(f'{m * 1000:+.2f}' for m in result['folds'])
                self.say(f"  Final vs baseline, log loss per forecast x1000: folds {folds}; pooled "
                         f"{result['mean'] * 1000:+.2f} [{result['low'] * 1000:+.2f}, {result['high'] * 1000:+.2f}]")
        self.say()
        settings = [(name, self.config.value(name, self.base)) for name in TUNABLE
                    if self.config.value(name, self.base) != self.base[name]]
        if settings:
            self.say('Recommended settings (the settings block at the top of bayesian-OGN.py):')
            for name, value in settings:
                self.say(f"  {name} = {value!r}    # now {self.base[name]!r}")
        else:
            self.say('Settings: keep the current values (no change passed the rule).')
        policy = self.suggested_policy
        if policy and policy != self.policy:
            self.say(f"  Signal policy (suggestion): MAX_WIDTH = {policy[0]!r}, LONG_LOWER = {policy[1]!r}, "
                     f"SHORT_UPPER = {policy[2]!r}    # now {self.policy[0]!r}, {self.policy[1]!r}, {self.policy[2]!r}")
        self.say()
        for group in ('day', 'week'):
            names = ', '.join(self.name(j) for j in self.config.inputs(group)) or '(none: base rate only)'
            weekly = f"{self.b.WEEK_MODELS[0]}-{self.b.WEEK_MODELS[-1]}"
            self.say(f"Inputs, {group} models ({'A, B' if group == 'day' else weekly}): {names}")
            for kind, items in (('dropped', self.removed[group]), ('added', self.added[group])):
                if items:
                    self.say(f"  {kind}: {', '.join(self.name(j) for j in sorted(items))}")
        if inputs_path:
            same = (self.config.day, self.config.week) == (self.baseline.day, self.baseline.week)
            self.say(f"  {'Inputs unchanged; a copy' if same else 'Recommended inputs'} written to {inputs_path}")
            if not same:
                self.say(f"  Review it, then copy it over {self.bundle.inputs_path.name} (all tickers) or save it "
                         f"as bayesian_inputs_{self.bundle.symbol}.csv (this ticker only).")
        self.say()
        if changed and not checking:
            self.say(f"Before relying on any change, check it once on the holdout (the latest {b.HOLDOUT_MONTHS} "
                     f"months): {command}")
        self.say("A's skill partly comes from predicting the opening gap, which can't be traded at 9:15 AM.")
        self.say('Research estimates, not investment advice.')

    def holdout_check(self):
        b, dates = self.b, self.bundle.prices.dates
        boundary = holdout_boundary(b, dates)
        lo, hi = int(np.searchsorted(dates, boundary, 'right')), self.bundle.n_hist - 1
        self.say()
        self.say('=' * 100)
        if lo > hi:
            self.say('Holdout check: no sessions after the holdout boundary.')
            return
        fold = Fold(f'{b.day_text(dates[lo])}..{b.day_text(dates[hi])}', lo, hi)
        self.say(f"Holdout check, {fold.label}: final settings vs the baseline. Look once; don't tune on it.")
        if self.config == self.baseline:
            self.say('  Nothing changed, so there is nothing to check.')
            return
        self.ev.ensure([self.baseline, self.config], folds=[fold])
        self.show_metrics([self.baseline, self.config], [fold], True)
        result = self.compare(self.config, self.baseline, self.models, folds=[fold], label='holdout')
        if result:
            self.say(f"  Log loss per forecast x1000: {result['mean'] * 1000:+.2f} "
                     f"[{result['low'] * 1000:+.2f}, {result['high'] * 1000:+.2f}] (negative = the change helps)")
            if result['mean'] > 0:
                self.say('  Worse than the baseline on the holdout: the tuning probably fitted noise. Keep the baseline.')


def write_inputs_csv(b, path: Path, bundle, config: Config):
    """The inputs CSV with Enabled and Horizon set to the chosen inputs; every other line kept."""
    text = bundle.inputs_path.read_text(encoding='utf-8-sig')
    newline = '\r\n' if '\r\n' in text else '\n'
    by_line = {spec.row: j for j, spec in enumerate(bundle.specs)}
    header, out = None, []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            out.append(line)
            continue
        cells = next(csv.reader([line]))
        if header is None:
            header = [cell.strip() for cell in cells]
            if 'Horizon' not in header:
                header.append('Horizon')
            out.append(None)
            continue
        record = {h: (cells[i] if i < len(cells) else '') for i, h in enumerate(header)}
        j = by_line.get(number)
        if j is not None:
            in_day, in_week = j in config.day, j in config.week
            record['Enabled'] = 'Y' if in_day or in_week else 'N'
            if in_day or in_week:
                record['Horizon'] = 'both' if in_day and in_week else ('day' if in_day else 'week')
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator='').writerow([record[h] for h in header])
        out.append(buffer.getvalue())
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator='').writerow(header)
    lines = [buffer.getvalue() if line is None else line for line in out]
    b.write_atomic(path, lambda target: target.write_text(newline.join(lines) + newline, encoding='utf-8'))


def holdout_command(symbol: str, stages, models, folds, fold_months, periods, passes, rule, trade_model) -> str:
    """This run's command with --holdout-check: the same options give the same (cached) final settings."""
    parts = ['python bayesian-tune.py', symbol]
    if set(stages) != set(STAGES):
        parts.append('--stages ' + ','.join(s for s in STAGES if s in stages))
    if set(models) != set(MODELS):
        parts.append('--models ' + ','.join(m for m in MODELS if m in models))
    if periods:
        parts.append(f'--periods {periods}')
    else:
        parts += [f'--folds {folds}'] if folds != 2 else []
        parts += [f'--fold-months {fold_months}'] if fold_months != 12 else []
    parts += [f'--passes {passes}'] if passes != 1 else []
    parts += [f'--rule {rule}'] if rule != 'clear' else []
    parts += [f'--trade-model {trade_model}'] if trade_model != 'B' else []
    return ' '.join(parts + ['--holdout-check'])


def tune(b, ticker: str, stages: Sequence[str] = STAGES, models: Sequence[str] = MODELS, folds: int = 2,
         fold_months: int = 12, periods: Optional[str] = None, passes: int = 1, rule: str = 'clear',
         trade_model: str = 'B', workers: Optional[int] = None, holdout_check: bool = False,
         write: bool = True) -> dict:
    for grid in (MEMORY_GRID, PRIOR_GRID, MOVE_GRID, dict.fromkeys(DAY_ONLY + WEEK_ONLY)):
        unknown = [name for name in grid if name not in TUNABLE]
        if unknown:
            raise b.UserError(f"Not tunable here: {', '.join(unknown)}")
    began = time.time()
    report = Report(b)
    store = b.Store()
    bundle = b.build_bundle(store, ticker)
    for note in bundle.notes:
        report(f"  Candidate skipped: {note}")
    fold_list = make_folds(b, bundle, folds, fold_months, periods)
    base = {name: getattr(b, name) for name in tuple(b.FINGERPRINT_SETTINGS) + ('CREDIBLE',)}
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ev = Evaluator(b, bundle, store, fold_list, base, workers, report)
    tuner = Tuner(b, bundle, ev, base, models, rule, trade_model, report)
    paths = {}
    try:
        dates = bundle.prices.dates
        report(f"Tuning {bundle.symbol} with {bundle.inputs_path.name}: stages {', '.join(s for s in STAGES if s in stages)}; "
               f"judged on {', '.join(models)}; rule '{rule}'.")
        for i, fold in enumerate(fold_list, 1):
            report(f"  Fold {i}: {fold.label} ({fold.hi - fold.lo + 1} sessions)")
        report(f"  Holdout after {b.day_text(holdout_boundary(b, dates))} stays unseen"
               f"{' until the final check' if holdout_check else ''}.")
        report(f"  Workers: {workers if ev.parallel else 1}. Cache: {ev.cache_dir}")
        data = bundle.engine_data()
        t_start = b.last_schedule_index(data.schedule, fold_list[0].lo)
        first_rows = len(b.Engine(data).window('A', t_start - 1, int(data.C[t_start]))[0])
        if first_rows < b.MIN_WINDOW_ROWS_DAY:
            report(f"  Note: thin window: the first fold's daily window has {first_rows} rows "
                   f"(< {b.MIN_WINDOW_ROWS_DAY}); its predictions rest mostly on the prior.")
        report()
        report('How to read the tables: each candidate is compared with the current choice on the same sessions.')
        report('  fold N: mean change per forecast in that fold; pooled: all folds, with a 90% block-bootstrap interval;')
        report('  width: median 90% credible-interval width (points); signals: GREEN + RED tags under the current policy.')
        report()
        report('Baseline (the current script and inputs file):')
        ev.ensure([tuner.baseline])
        tuner.show_metrics([tuner.baseline], fold_list, False)
        tuner.run(stages, passes)
        if write:
            folder = b.charts_dir()
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            name = f"{bundle.symbol}_Bayesian_tuning_{stamp}"
            paths = {'report': folder / f'{name}.txt', 'table': folder / f'{name}.csv',
                     'inputs': folder / f'{name}_inputs.csv'}
            folder.mkdir(parents=True, exist_ok=True)
            write_inputs_csv(b, paths['inputs'], bundle, tuner.config)
        tuner.summary(paths.get('inputs'), holdout_command(bundle.symbol, stages, models, folds, fold_months, periods,
                                                          passes, rule, trade_model), holdout_check)
        if holdout_check:
            tuner.holdout_check()
        report()
        report(f"Walk-forward runs this time: {ev.runs} (the rest came from the cache). Took {_minutes(time.time() - began)}.")
        if write:
            report(f"Report: {paths['report']}")
            report(f"Table:  {paths['table']}")
            b.write_atomic(paths['table'], lambda target: pd.DataFrame(tuner.table).to_csv(target, index=False))
            b.write_atomic(paths['report'], lambda target: target.write_text('\n'.join(report.lines) + '\n',
                                                                             encoding='utf-8'))
    finally:
        ev.close()
    return {'bundle': bundle, 'baseline': tuner.baseline, 'config': tuner.config, 'tuner': tuner,
            'folds': fold_list, 'runs': ev.runs, 'paths': paths, 'lines': report.lines}


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Search for the inputs and settings of bayesian-OGN.py '
                                                 'that forecast best out of sample.')
    parser.add_argument('ticker', help='index or stock symbol, e.g. NIFTY')
    parser.add_argument('--stages', default=','.join(STAGES), help=f"comma list from {', '.join(STAGES)}")
    parser.add_argument('--models', default=','.join(MODELS), help='models that judge each change: A, B and/or W')
    parser.add_argument('--folds', type=int, default=2, help='number of tuning folds before the holdout')
    parser.add_argument('--fold-months', type=int, default=12, help='months in each fold')
    parser.add_argument('--periods', metavar='DDMMYYYY-DDMMYYYY,...', help='explicit folds instead of --folds')
    parser.add_argument('--passes', type=int, default=1, help='repeat the memory..prior stages until nothing changes')
    parser.add_argument('--rule', choices=('clear', 'consistent'), default='clear',
                        help='clear: better in every fold and the 90%% interval below zero; consistent: every fold only')
    parser.add_argument('--trade-model', choices=MODELS, default='B', help='model whose trades the policy stage scores')
    parser.add_argument('--workers', type=int, help='processes (default: CPU count - 1)')
    parser.add_argument('--holdout-check', action='store_true',
                        help='after tuning, compare the final settings with the baseline on the holdout (do this once)')
    args = parser.parse_args(argv)
    stages = [s.strip().lower() for s in args.stages.split(',') if s.strip()]
    models = [m.strip().upper() for m in args.models.split(',') if m.strip()]
    if not stages or any(s not in STAGES for s in stages):
        parser.error(f"--stages takes {', '.join(STAGES)}")
    if not models or any(m not in MODELS for m in models):
        parser.error('--models takes A, B and/or W')
    if args.passes < 1:
        parser.error('--passes must be at least 1')
    b = bayes_module()
    try:
        if not b.OGN.DATA_ROOT.is_dir():
            raise b.UserError(f"Data folder not found: {b.OGN.DATA_ROOT}.")
        if (args.workers or os.cpu_count() or 1) > 1:
            for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ.setdefault(name, '1')        # one BLAS thread per worker process
        tune(b, args.ticker, stages=stages, models=models, folds=args.folds, fold_months=args.fold_months,
             periods=args.periods, passes=args.passes, rule=args.rule, trade_model=args.trade_model,
             workers=args.workers, holdout_check=args.holdout_check)
    except b.UserError as error:
        b.say(f"Error: {error}")
        sys.exit(1)
    except KeyboardInterrupt:
        b.say('Interrupted. Finished runs are cached: rerun the same command to resume.')
        sys.exit(130)


if __name__ == '__main__':
    main()
