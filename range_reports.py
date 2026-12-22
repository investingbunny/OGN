"""Common move-range cards and walk-forward reports for conformal and FHS-GARCH forecasts."""

import datetime
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def load_cache(bayes, path: Path) -> dict:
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


def forecast_summary(bayes, bundle, forecast) -> dict:
    """Keep log returns in the backtest; show simple returns on the card. A also answers W1."""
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
    return dict(symbol=bundle.symbol, session=bayes.day_text(bundle.sessions[t]),
                last_day=bayes.day_text(bundle.prices.dates[-1]), last_close=float(bundle.prices.close[-1]),
                coverage=bayes.CREDIBLE, models=models, stale=bayes.stale_session(bundle),
                review=bundle.prices.review)


def print_move(bayes, summary, item, detail):
    sessions = '1 session' if item['h'] == 1 else f"{item['h']} sessions"
    title = {'A': 'A: next close vs previous close', 'B': 'B: next close vs next open',
             'W': f"Weekly: {item['end']} close vs last close ({sessions})"}[item['key']]
    bayes.say(f"\n{title}" + ('; same as A' if item['same_as'] else ''))
    if item['reason']:
        bayes.say(f"  Unavailable: {item['reason']}")
        return
    low, high = item['move']
    bayes.say(f"  Median move {item['median']:+.2%}   {summary['coverage']:.0%} move range "
              f"{low:+.2%} to {high:+.2%}   |   {detail}")
    if item['key'] != 'B':
        close = summary['last_close']
        bayes.say(f"  Close range {close * (1 + low):,.2f} to {close * (1 + high):,.2f}")


def log_forecast(bayes, path: Path, summary, fields):
    rows = []
    created = datetime.datetime.now().isoformat(timespec='seconds')
    for item in summary['models']:
        if item['same_as']:
            continue
        pct = [round(100 * v, 4) for v in (*item['move'], item['median'])] if item['move'] else ['', '', '']
        row = dict(ticker=summary['symbol'], session=summary['session'], model=item['model'],
                   end=item['end'], created=created, move_low_pct=pct[0], move_high_pct=pct[1],
                   move_median_pct=pct[2])
        row.update({name: item[name] for name in fields})
        row['reason'] = item['reason']
        if 'provisional' in summary:
            row['provisional'] = ' '.join(summary['provisional'])
        rows.append(row)
    bayes.write_forecast_log(path, summary['symbol'], summary['session'], rows)


def score_text(scores) -> str:
    if not scores:
        return 'No resolved predictions with sufficient history'
    return (f"{scores['n']} of {scores['total']} scored   |   Coverage {scores['coverage']:.1%}   |   "
            f"Mean width {scores['width_pct']:.2f} pp   |   Median forecast MAE {scores['mae_pct']:.2f} pp")


def write_pdf(path: Path, title: str, subtitle: str, frame: pd.DataFrame, summary: dict):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(14, 9), facecolor='white')
    axes = figure.subplots(3, 1, sharex=True)
    figure.subplots_adjust(left=0.075, right=0.965, top=0.84, bottom=0.11, hspace=0.48)
    figure.suptitle(title, fontsize=20, weight='bold', y=0.97)
    figure.text(0.075, 0.902, subtitle, fontsize=11)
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


def backtest_report(bayes, bundle, records, hi: int, holdout: bool, name: str, method: str) -> dict:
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
    bayes.say(f"  {bundle.symbol} walk-forward, {bayes.CREDIBLE:.0%} target (weekly: block starts only)")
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
    period = '-'.join(pd.Timestamp(date).strftime('%d%m%Y') for date in (frame.date.iloc[0], frame.date.iloc[-1]))
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path = bayes.charts_dir() / f'{bundle.symbol}_{name}_{period}_{stamp}.csv'
    bayes.write_prediction_csv(path, bundle, frame)
    pdf = path.with_suffix('.pdf')
    title = f"{bundle.symbol}   {name} backtest   |   {frame.date.iloc[0]} to {frame.date.iloc[-1]}"
    subtitle = (f"{method}   |   {bayes.CREDIBLE:.0%} target band (shaded), median (line), "
                "realized moves (dots), misses (red)" + ('   |   Includes holdout' if holdout else ''))
    bayes.write_atomic(pdf, lambda p: write_pdf(p, title, subtitle, frame, summary))
    bayes.say(f'  PDF: {pdf}')
    bayes.say(f'  CSV: {path}')
    return dict(frame=frame, summary=summary, csv=path, pdf=pdf)
