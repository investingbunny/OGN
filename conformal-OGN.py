"""LightGBM conformalized quantile regression for the OGN next-session and weekly moves.

    python conformal-OGN.py NIFTY
    python conformal-OGN.py NIFTY --rebuild
    python conformal-OGN.py NIFTY --test 01012024-31122024

Uses the same pre-open inputs, volatility scales and outcome dates as bayesian-OGN.py,
not its posteriors. The 90% target is for a future move, not for the probability of an up close.
"""

import argparse
import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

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
    if not path.exists():
        return {}
    try:
        cache = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(cache, dict):
            raise ValueError('expected a per-horizon model table')
        return cache
    except ValueError as error:
        bayes.say(f'  Rebuilding unreadable {path.name}: {error}')
        return {}


def forecast_summary(bundle, forecast, windows) -> dict:
    t = bundle.n_hist
    models = []
    for key in ('A', 'B', 'W'):
        repeat = key == 'W' and bundle.left[t] == 1
        item = forecast['A' if repeat else key]
        end = bundle.ends[t] if key == 'W' else bundle.sessions[t]
        move = median = None
        if not item['reason']:
            move = (math.expm1(item['move_low']), math.expm1(item['move_high']))
            median = math.expm1(item['move_median'])
        models.append(dict(item, key=key, end=bayes.day_text(end), same_as='A' if repeat else None,
                           move=move, median=median))
    trained = [m for m, w in windows.items() if not w.reason and not w.reused]
    reused = [m for m, w in windows.items() if w.reused]
    return dict(symbol=bundle.symbol, session=bayes.day_text(bundle.sessions[t]),
                last_day=bayes.day_text(bundle.prices.dates[-1]), last_close=float(bundle.prices.close[-1]),
                inputs_file=bundle.inputs_path.name, coverage=COVERAGE, models=models,
                trained=trained, reused=reused, provisional=bayes.provisional_inputs(bundle, t),
                stale=bayes.stale_session(bundle), review=bundle.prices.review)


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
        sessions = '1 session' if item['h'] == 1 else f"{item['h']} sessions"
        title = {'A': 'A: next close vs previous close', 'B': 'B: next close vs next open',
                 'W': f"Weekly: {item['end']} close vs last close ({sessions})"}[item['key']]
        bayes.say(f"\n{title}" + ('; same as A' if item['same_as'] else ''))
        if item['reason']:
            bayes.say(f"  Unavailable: {item['reason']}")
            continue
        low, high = item['move']
        bayes.say(f"  Median move {item['median']:+.2%}   {COVERAGE:.0%} move range {low:+.2%} to {high:+.2%}"
                  f"   |   {item['train']} fit / {item['calibration']} calibration")
        if item['key'] != 'B':
            bayes.say(f"  Close range {s['last_close'] * (1 + low):,.2f} to {s['last_close'] * (1 + high):,.2f}")
    bayes.say("\nLightGBM + exponentially weighted CQR. Coverage is a target, not a guarantee or up-odds.")


def log_forecast(path: Path, summary):
    rows = []
    created = datetime.datetime.now().isoformat(timespec='seconds')
    for item in summary['models']:
        if item['same_as']:
            continue
        pct = [round(100 * v, 4) for v in (*item['move'], item['median'])] if item['move'] else ['', '', '']
        rows.append(dict(ticker=summary['symbol'], session=summary['session'], model=item['model'],
                         end=item['end'], created=created, move_low_pct=pct[0], move_high_pct=pct[1],
                         move_median_pct=pct[2], train=item['train'], calibration=item['calibration'],
                         reason=item['reason'], provisional=' '.join(summary['provisional'])))
    bayes.write_forecast_log(path, summary['symbol'], summary['session'], rows)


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
    log_forecast(root / 'forecasts.csv', summary)
    return dict(bundle=bundle, forecast=records[t], summary=summary, path=path)


def score_text(scores) -> str:
    if not scores:
        return 'No resolved predictions with sufficient history'
    return (f"{scores['n']} of {scores['total']} scored   |   Coverage {scores['coverage']:.1%}   |   "
            f"Mean width {scores['width_pct']:.2f} pp   |   Median forecast MAE {scores['mae_pct']:.2f} pp")


def write_pdf(path: Path, bundle, frame: pd.DataFrame, summary: dict, holdout: bool):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(14, 9), facecolor='white')
    axes = figure.subplots(3, 1, sharex=True)
    figure.subplots_adjust(left=0.075, right=0.965, top=0.84, bottom=0.11, hspace=0.48)
    figure.suptitle(f"{bundle.symbol}   Conformal backtest   |   {frame.date.iloc[0]} to {frame.date.iloc[-1]}",
                    fontsize=20, weight='bold', y=0.97)
    figure.text(0.075, 0.902, f"LightGBM + weighted CQR   |   {bundle.inputs_path.name}   |   "
                f"{COVERAGE:.0%} target band (shaded), median (line), realized moves (dots), misses (red)"
                + ('   |   Includes holdout' if holdout else ''), fontsize=11)
    titles = {'A': 'A   |   Previous close to close', 'B': 'B   |   Open to close',
              'W': 'Weekly   |   Block start to end'}
    for axis, (key, title) in zip(axes, titles.items()):
        axis.set_title(title, loc='left', fontsize=12, weight='bold', color='#1f3864')
        axis.set_title(score_text(summary.get(key)), loc='right', fontsize=10)
        if key not in summary:
            axis.set_axis_off()
            continue
        part = frame[(frame['group'] == key) & frame.block_start]
        when = pd.to_datetime(part.date)
        low, median, high, actual = (np.expm1(part[col].to_numpy(float))
                                     for col in ('move_low', 'move_median', 'move_high', 'move'))
        valid = np.isfinite(low) & np.isfinite(actual)
        missed = (actual < low) | (actual > high)
        axis.axhline(0, color='#888888', lw=0.7)
        axis.fill_between(when, low, high, color='#08766e', alpha=0.15)
        axis.vlines(when, low, high, color='#08766e', alpha=0.32, linewidth=0.8)
        axis.plot(when, median, color='#08766e', lw=1, marker='.', markersize=3)
        axis.scatter(when[valid], actual[valid], c=np.where(missed[valid], '#c62828', '#1f3864'), s=11, zorder=3)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=0.2)
        axis.tick_params(labelbottom=True, labelsize=8)
    locator = AutoDateLocator(minticks=3, maxticks=9)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    figure.text(0.075, 0.04, 'Dates are forecast sessions. Weekly scores use block starts only. '
                'Scores exclude unavailable ranges and outcomes not resolved by the end date. '
                'pp = percentage points.', fontsize=10)
    figure.savefig(path, format='pdf')


def run_backtest(ticker: str, start, end, holdout: bool = False) -> dict:
    """Walk forward without loading or writing the forecast models or log."""
    bundle = bayes.build_bundle(bayes.Store(), ticker)
    lo, hi, touches, notes = bayes.backtest_window(bundle, start, end, holdout)
    for note in bundle.notes + notes:
        bayes.say(f'  {note}')
    records, _ = walk_forward(bundle.engine_data(), lo, hi)
    outcomes, starts = bayes.outcome_table(bundle), bayes.block_starts(bundle)
    rows = []
    for t, record in records.items():
        for key, item in record.items():
            move = outcomes.get((key, t), (None, np.nan))[1]
            if key == 'W' and bundle.ends[t] > bundle.sessions[hi]:
                move = np.nan  # Do not reach past the test end, even just to score a weekly close.
            rows.append(dict(item, date=bayes.day_text(bundle.sessions[t]), t=t, group=key,
                             block_start=key != 'W' or bool(starts[t]), move=move))
    frame = pd.DataFrame(rows)
    summary = {}
    bayes.say(f"  {bundle.symbol} walk-forward, {COVERAGE:.0%} target (weekly: block starts only)")
    for key, group in frame[frame.block_start].groupby('group'):
        scored = group.dropna(subset=['move', 'move_low', 'move_median', 'move_high'])
        if scored.empty:
            bayes.say(f'  {key}: no resolved predictions with sufficient history.')
            continue
        coverage = scored.move.between(scored.move_low, scored.move_high).mean()
        width = (np.expm1(scored.move_high) - np.expm1(scored.move_low)).mean() * 100
        mae = (np.expm1(scored.move_median) - np.expm1(scored.move)).abs().mean() * 100
        summary[key] = dict(n=len(scored), total=len(group), coverage=coverage, width_pct=width, mae_pct=mae)
        bayes.say(f"  {key}: {score_text(summary[key])}")
    if not summary:
        raise bayes.UserError('No forecasts to score. Choose a later range with more training history.')
    period = '-'.join(pd.Timestamp(bundle.sessions[t]).strftime('%d%m%Y') for t in (lo, hi))
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path = bayes.charts_dir() / f'{bundle.symbol}_Conformal_{period}_{stamp}.csv'
    bayes.write_prediction_csv(path, bundle, frame)
    pdf = path.with_suffix('.pdf')
    bayes.write_atomic(pdf, lambda p: write_pdf(p, bundle, frame, summary, touches))
    bayes.say(f'  PDF: {pdf}')
    bayes.say(f'  CSV: {path}')
    return dict(frame=frame, summary=summary, csv=path, pdf=pdf)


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
