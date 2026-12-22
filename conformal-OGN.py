"""LightGBM conformalized quantile regression for the OGN next-session and weekly moves.

    python conformal-OGN.py NIFTY
    python conformal-OGN.py NIFTY --rebuild
    python conformal-OGN.py NIFTY --test 01012024-31122024

Uses the same pre-open inputs, volatility scales and outcome dates as bayesian-OGN.py,
not its posteriors. The 90% target is for a future move, not for the probability of an up close.
"""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

import range_reports

bayes = importlib.import_module('bayesian-OGN')

COVERAGE = bayes.CREDIBLE
QUANTILES = ((1 - COVERAGE) / 2, 0.5, (1 + COVERAGE) / 2)
MIN_TRAIN, MIN_CALIBRATION = 60, 20
HALF_LIFE = {'day': 30, 'week': 12}  # Resolved observations of this particular horizon
ROUNDS = 40
TREE_PARAMS = dict(objective='quantile', learning_rate=0.05, num_leaves=7, max_depth=3,
                   min_data_in_leaf=15, num_threads=1, deterministic=True, force_col_wise=True, verbosity=-1)


def correction(scores, half_life: int) -> float:
    """Weighted conformal order statistic, including one unit of test mass at infinity."""
    values = np.append(scores, np.inf)
    weights = np.append(np.exp2(-np.arange(len(scores) - 1, -1, -1) / half_life), 1.0)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, COVERAGE * cumulative[-1])]])


def split_rows(rows, anchor: int, window: int):
    """Reserve the last quarter of resolved moves at the scheduled refit for calibration."""
    known = np.flatnonzero((rows.res >= anchor - window) & (rows.res < anchor) & np.isfinite(rows.u))
    split = len(known) - len(known) // 4
    train, calibration = known[:split], known[split:]
    if len(calibration):
        train = train[rows.res[train] < rows.dec[calibration[0]]]
    return train, calibration


def sample_key(data, model, x, positions) -> str:
    """Detect revised inputs, targets, dates and changed tree settings before reusing state."""
    rows = data.rows[model]
    dec = rows.dec[positions]
    settings = [data.ticker, model, data.names[bayes.group_of(model)], lgb.__version__,
                TREE_PARAMS, ROUNDS, QUANTILES]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for values in (data.dates[dec], data.dates[rows.res[positions]], x[dec], rows.u[positions]):
        digest.update(values.tobytes())
    return digest.hexdigest()


class QuantileWindow:
    """One horizon's fixed trees and growing, strictly out-of-sample calibration scores."""

    def __init__(self, data, model, x, anchor, cache):
        self.data, self.model, self.x = data, model, x
        self.rows = rows = data.rows[model]
        self.group = bayes.group_of(model)
        self.reason = ''
        self.reused = False
        self.added = 0
        self.scores = []
        self.saved = None
        train, cal = split_rows(rows, anchor, bayes.window_sessions(model))
        self.n_train = len(train)
        if len(train) < MIN_TRAIN or len(cal) < MIN_CALIBRATION:
            self.reason = (f'Insufficient history at refit: {len(train)} fit / {len(cal)} calibration; '
                           f'need {MIN_TRAIN} / {MIN_CALIBRATION}.')
            return
        features = x[rows.dec[train]]
        if not np.isfinite(features).any():
            self.reason = f'No usable {self.group} inputs in the training window.'
            return
        self.first_cal = rows.res[cal[0]]
        if cache is not None:
            key = sample_key(data, model, x, train)
            saved = cache.get(model)
            if isinstance(saved, dict) and saved.get('key') == key:
                try:
                    texts = saved['trees']
                    if (not isinstance(texts, list) or len(texts) != len(QUANTILES)
                            or not all(isinstance(s, str) for s in texts)):
                        raise ValueError('expected three LightGBM models')
                    self.trees = [lgb.Booster(model_str=text) for text in texts]
                    self.reused, self.saved = True, saved
                    return
                except (KeyError, TypeError, ValueError, lgb.basic.LightGBMError) as error:
                    bayes.say(f'  Rebuilding unreadable {model} trees: {error}')

        dataset = lgb.Dataset(features, label=rows.u[train])
        self.trees = [lgb.train(dict(TREE_PARAMS, alpha=q), dataset, num_boost_round=ROUNDS)
                      for q in QUANTILES]
        if cache is not None:
            self.saved = cache[model] = {'key': key, 'trees': [tree.model_to_string() for tree in self.trees]}

    def quantiles(self, decisions):
        x = self.x[decisions]
        estimates = np.column_stack([tree.predict(x, num_threads=1) for tree in self.trees])
        return np.sort(estimates, axis=1)  # Independently fitted quantiles can cross.

    def calibrate(self, t: int) -> float:
        rows = self.rows
        cal = np.flatnonzero((rows.res >= self.first_cal) & (rows.res < t) & np.isfinite(rows.u))
        if self.saved is not None:
            previous = self.saved.get('scores', [])
            if (isinstance(previous, list) and len(previous) <= len(cal)
                    and self.saved.get('cal_key') == sample_key(self.data, self.model, self.x, cal[:len(previous)])
                    and all(isinstance(v, (float, int)) and math.isfinite(v) and v >= 0 for v in previous)):
                self.scores = previous
        new = cal[len(self.scores):]
        if len(new):
            self.added += len(new)
            low, _, high = self.quantiles(rows.dec[new]).T
            actual = rows.u[new]
            # Widen only: a negative signed CQR score must not invert a narrow band.
            self.scores.extend(np.maximum(0, np.maximum(low - actual, actual - high)).tolist())
            if self.saved is not None:
                self.saved.update(scores=self.scores, cal_key=sample_key(self.data, self.model, self.x, cal))
        return correction(self.scores, HALF_LIFE[self.group])

    def predict(self, t: int) -> dict:
        h = int(self.data.left[t]) if self.group == 'week' else 1
        item = dict(model=self.model, h=h, train=self.n_train, calibration=0, reason=self.reason,
                    move_low=np.nan, move_median=np.nan, move_high=np.nan)
        if self.reason:
            return item
        scale = self.data.vol[t] * math.sqrt(h)
        if not np.isfinite(scale) or scale <= 0:
            return dict(item, reason='Pre-open volatility unavailable.')
        pad = self.calibrate(t)
        item['calibration'] = len(self.scores)
        if not np.isfinite(pad):
            return dict(item, reason='Not enough calibration weight for a finite band.')
        low, median, high = self.quantiles([t])[0]
        return dict(item, move_low=(low - pad) * scale, move_median=median * scale,
                    move_high=(high + pad) * scale)


def walk_forward(data, lo: int, hi: int, cache=None):
    """Forecast before each open. Only a live run supplies the ticker's cache."""
    x = {group: np.where(data.m[group], values, np.nan) for group, values in data.x.items()}
    records = {}
    for t in range(lo, hi + 1):
        if t == lo or data.schedule[t]:
            anchor = bayes.last_schedule_index(data.schedule, t)
            windows = {m: QuantileWindow(data, m, x[bayes.group_of(m)], anchor, cache)
                       for m in bayes.MODEL_IDS}
        record = {m: windows[m].predict(t) for m in bayes.DAY_MODELS}
        h = int(data.left[t])
        if h > 1:
            record['W'] = windows[f'W{min(h, bayes.MAX_WEEK_SESSIONS)}'].predict(t)
        records[t] = record
    return records, windows


def load_cache(path: Path) -> dict:
    return range_reports.load_cache(bayes, path)


def forecast_summary(bundle, forecast, windows) -> dict:
    summary = range_reports.forecast_summary(bayes, bundle, forecast)
    trained = [m for m, w in windows.items() if not w.reason and not w.reused]
    reused = [m for m, w in windows.items() if w.reused]
    return dict(summary, inputs_file=bundle.inputs_path.name, trained=trained, reused=reused,
                provisional=bayes.provisional_inputs(bundle, bundle.n_hist))


def print_card(summary):
    s = summary
    bayes.say(f"\n{s['symbol']} Conformal Forecast for {s['session']}, before the 9:15 AM IST open")
    bayes.say(f"Last close {s['last_close']:,.2f} on {s['last_day']}. Inputs: {s['inputs_file']}.")
    if s['stale']:
        bayes.say(f"Warning: stored prices are behind {s['stale']}; run the downloader first.")
    if s['provisional']:
        bayes.say(f"Provisional inputs: {', '.join(s['provisional'])}. Rerun before the open.")
    if s['review']:
        bayes.say(f"Review possible unadjusted splits or bonuses: {', '.join(s['review'][-5:])}.")
    for item in s['models']:
        range_reports.print_move(bayes, s, item, f"{item['train']} fit / {item['calibration']} calibration")
    bayes.say("\nLightGBM + exponentially weighted CQR. Coverage is a target, not a guarantee or up-odds.")


def train_and_forecast(ticker: str, rebuild: bool = False, card: bool = True, *, bundle=None) -> dict:
    """A report can pass the exact data snapshot used by its Bayesian page."""
    if bundle is None:
        bundle = bayes.build_bundle(bayes.Store(), ticker, refresh_cache=rebuild)
        for note in bundle.notes:
            bayes.say(f'  Candidate skipped: {note}')
    root = bayes.OGN.DATA_ROOT / 'Conformal'
    path = root / 'Models' / f'{bundle.symbol}.json'
    cache = {} if rebuild else load_cache(path)
    t = bundle.n_hist
    records, windows = walk_forward(bundle.engine_data(), t, t, cache)
    summary = forecast_summary(bundle, records[t], windows)
    if all(m['reason'] for m in summary['models']):
        raise bayes.UserError('No conformal forecast: ' + '; '.join(
            f"{m['key']}: {m['reason']}" for m in summary['models'] if not m['same_as']))
    if summary['trained'] or any(w.added for w in windows.values()):
        bayes.write_atomic(path, lambda p: p.write_text(json.dumps(cache, allow_nan=False), encoding='utf-8'))
    bayes.say(f"  [conformal] {bundle.symbol} forecast for {summary['session']}: "
              f"{len(summary['trained'])} horizons trained, {len(summary['reused'])} reused.")
    if card:
        print_card(summary)
    range_reports.log_forecast(bayes, root / 'forecasts.csv', summary, ('train', 'calibration'))
    return dict(bundle=bundle, forecast=records[t], summary=summary, path=path)


def run_backtest(ticker: str, start, end, holdout: bool = False) -> dict:
    """Walk forward without loading or writing the forecast models or log."""
    bundle = bayes.build_bundle(bayes.Store(), ticker)
    lo, hi, touches, notes = bayes.backtest_window(bundle, start, end, holdout)
    for note in bundle.notes + notes:
        bayes.say(f'  {note}')
    records, _ = walk_forward(bundle.engine_data(), lo, hi)
    return range_reports.backtest_report(bayes, bundle, records, hi, touches, 'Conformal',
                                         f'LightGBM + weighted CQR   |   {bundle.inputs_path.name}')


def main(argv=None):
    parser = argparse.ArgumentParser(description='LightGBM conformal move ranges for NSE tickers.')
    parser.add_argument('ticker', help='index or stock symbol, e.g. NIFTY or RELIANCE')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rebuild', action='store_true', help='rebuild the trees and option-input cache')
    mode.add_argument('--test', metavar='DDMMYYYY-DDMMYYYY', help='walk-forward backtest instead of forecasting')
    parser.add_argument('--holdout', action='store_true',
                        help=f'allow --test inside the latest {bayes.HOLDOUT_MONTHS} months')
    args = parser.parse_args(argv)
    try:
        if not bayes.OGN.DATA_ROOT.is_dir():
            raise bayes.UserError(f'Data folder not found: {bayes.OGN.DATA_ROOT}. Sync the store first.')
        if args.holdout and not args.test:
            raise bayes.UserError('--holdout applies only with --test.')
        if args.test:
            run_backtest(args.ticker, *bayes.parse_test_range(args.test), holdout=args.holdout)
        else:
            train_and_forecast(args.ticker, rebuild=args.rebuild)
    except (bayes.UserError, lgb.basic.LightGBMError, OSError) as error:
        bayes.say(f'Error: {error}')
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
