"""GJR-GARCH with filtered historical simulation for OGN's daily and weekly moves.

    python garch-OGN.py NIFTY
    python garch-OGN.py NIFTY --rebuild
    python garch-OGN.py NIFTY --test 01012024-31122024

Fit A (close to close) and B (open to close) separately. Weekly paths compound
simulated A returns through the same option expiry or week end as the other pages.
"""

import argparse
import hashlib
import importlib
import json
import math
from dataclasses import asdict, dataclass

import arch
import numpy as np

import range_reports

bayes = importlib.import_module('bayesian-OGN')

WINDOW_SESSIONS = 1250
MIN_RETURNS = 250
WEEKLY_PATHS = 20000
MODEL_VERSION = 1


@dataclass
class GJRFilter:
    """The variance for the next observation and the empirical shocks through the last close.

    The fit and recursion use percentage log returns. OGN's records use unscaled log returns.
    """
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    variance: float
    shocks: list[float]

    @classmethod
    def fit(cls, returns: np.ndarray):
        if len(returns) < MIN_RETURNS:
            raise bayes.UserError(f'Only {len(returns)} returns at refit; need {MIN_RETURNS}.')
        if np.ptp(returns) == 0:
            raise bayes.UserError('No variation in the training returns.')
        model = arch.arch_model(100 * returns, mean='Constant', vol='GARCH', p=1, o=1, q=1,
                                power=2, dist='normal', rescale=False)
        result = model.fit(disp='off', show_warning=False)
        if result.convergence_flag:
            raise bayes.UserError(f'GJR fit did not converge: {result.optimization_result.message}')
        params = result.params
        state = cls(*(float(params[k]) for k in ('mu', 'omega', 'alpha[1]', 'gamma[1]', 'beta[1]')),
                    float(result.conditional_volatility[-1]) ** 2, result.std_resid[:-1].tolist())
        state.observe(returns[-1])
        return state

    def next_variance(self, variance, innovation):
        return self.omega + self.beta * variance + (self.alpha + self.gamma * (innovation < 0)) * innovation ** 2

    def observe(self, log_return: float):
        innovation = 100 * float(log_return) - self.mu
        self.shocks.append(innovation / math.sqrt(self.variance))
        self.variance = self.next_variance(self.variance, innovation)

    def simulate(self, symbol: str, session: str, h: int):
        shocks = np.asarray(self.shocks)
        spread = shocks.std()
        if not np.isfinite(spread) or spread <= 0 or not np.isfinite(self.variance) or self.variance <= 0:
            raise bayes.UserError('Invalid filtered volatility or residuals; check the price history.')
        pool = (shocks - shocks.mean()) / spread
        if h == 1:
            # Use the entire empirical distribution rather than resampling a single step.
            return self.mu + math.sqrt(self.variance) * pool
        rng = bayes.rng_for('FHS-GARCH', symbol, session, h)
        paths = np.zeros(WEEKLY_PATHS)
        variance = self.variance
        for _ in range(h):
            innovation = np.sqrt(variance) * rng.choice(pool, size=WEEKLY_PATHS)
            paths += self.mu + innovation
            variance = self.next_variance(variance, innovation)
        return paths


def sample_key(bundle, model, anchor, start, stop):
    rows = bundle.rows[model]
    settings = (MODEL_VERSION, arch.__version__, WINDOW_SESSIONS, MIN_RETURNS,
                bundle.symbol, model, bayes.day_text(bundle.sessions[anchor]))
    digest = hashlib.sha256(json.dumps(settings).encode())
    digest.update(bundle.sessions[rows.res[start:stop]].tobytes())
    digest.update(rows.r[start:stop].tobytes())
    return digest.hexdigest()


def restore(saved, bundle, model, anchor, start, cut, stop):
    """A cached filter is usable only for an unchanged prefix of this refit's resolved returns."""
    if saved is None:
        return None
    try:
        state = GJRFilter(**saved['state'])
        end = start + len(state.shocks)
        if not cut <= end <= stop or saved['key'] != sample_key(bundle, model, anchor, start, end):
            return None
        values = [state.mu, state.omega, state.alpha, state.gamma, state.beta, state.variance, *state.shocks]
        if not np.isfinite(values).all() or state.variance <= 0 or not isinstance(state.shocks, list):
            raise ValueError('invalid parameters, variance or shocks')
        return state
    except (KeyError, TypeError, ValueError) as error:
        bayes.say(f'  Rebuilding unreadable {model} filter: {error}')
        return None


def prediction(state, reason, symbol, session, model, h):
    if state is None:
        return dict(model=model, h=h, reason=reason, residuals=0, gamma=np.nan, sigma_pct=np.nan,
                    move_low=np.nan, move_median=np.nan, move_high=np.nan)
    samples = state.simulate(symbol, session, h)
    tail = (1 - bayes.CREDIBLE) / 2
    low, median, high = np.quantile(samples, [tail, 0.5, 1 - tail]) / 100
    return dict(model=model, h=h, reason='', residuals=len(state.shocks), gamma=state.gamma,
                sigma_pct=float(samples.std()), move_low=low, move_median=median, move_high=high)


def walk_forward(bundle, lo: int, hi: int, cache=None):
    """Apply only returns resolved strictly before each decision. Backtests start without a cache."""
    records = {t: {} for t in range(lo, hi + 1)}
    run = dict(trained=[], reused=[], added={})
    for model in bayes.DAY_MODELS:
        rows = bundle.rows[model]
        for t, record in records.items():
            stop = int(np.searchsorted(rows.res, t))
            if t == lo or bundle.schedule[t]:
                anchor = bayes.last_schedule_index(bundle.schedule, t)
                start, cut = np.searchsorted(rows.res, [anchor - WINDOW_SESSIONS, anchor])
                state = restore(cache.get(model), bundle, model, anchor, start, cut, stop) if cache else None
                reason = ''
                if state is not None:
                    run['reused'].append(model)
                else:
                    try:
                        state = GJRFilter.fit(rows.r[start:cut])
                        run['trained'].append(model)
                    except bayes.UserError as error:
                        reason = str(error)
                        bayes.say(f'  [garch] {model} unavailable at {bundle.sessions[anchor]}: {reason}')
            if state is not None:
                new = rows.r[start + len(state.shocks):stop]
                for value in new:
                    state.observe(value)
                if cache is not None:
                    run['added'][model] = len(new)
                    if len(new) or model in run['trained']:
                        cache[model] = dict(key=sample_key(bundle, model, anchor, start, stop), state=asdict(state))
            session = bayes.day_text(bundle.sessions[t])
            record[model] = prediction(state, reason, bundle.symbol, session, model, 1)
            h = int(bundle.left[t])
            if model == 'A' and h > 1:
                record['W'] = prediction(state, reason, bundle.symbol, session, f'W{h}', h)
    return records, run


def print_card(summary):
    bayes.say(f"\n{summary['symbol']} FHS-GARCH Forecast for {summary['session']}, before the 9:15 AM IST open")
    bayes.say(f"Last close {summary['last_close']:,.2f} on {summary['last_day']}.")
    if summary['stale']:
        bayes.say(f"Warning: stored prices are behind {summary['stale']}; run the downloader first.")
    if summary['review']:
        bayes.say(f"Review possible unadjusted splits or bonuses: {', '.join(summary['review'][-5:])}.")
    for item in summary['models']:
        detail = (f"Volatility {item['sigma_pct']:.2f}%   |   {item['residuals']} shocks   |   "
                  f"GJR gamma {item['gamma']:+.3f}")
        range_reports.print_move(bayes, summary, item, detail)
    bayes.say(f"\nEmpirical shocks; {WEEKLY_PATHS:,} recursive paths for multi-session weeks. "
              "Coverage is a target, not a guarantee.")


def train_and_forecast(ticker: str, rebuild: bool = False, card: bool = True, *, bundle=None) -> dict:
    if bundle is None:
        bundle = bayes.build_bundle(bayes.Store(), ticker, refresh_cache=rebuild, prices_only=True)
    root = bayes.OGN.DATA_ROOT / 'GARCH'
    path = root / 'Models' / f'{bundle.symbol}.json'
    cache = {} if rebuild else range_reports.load_cache(bayes, path)
    t = bundle.n_hist
    records, run = walk_forward(bundle, t, t, cache)
    if not run['trained'] and not run['reused']:
        raise bayes.UserError('No GARCH forecast: ' + '; '.join(
            f"{key}: {records[t][key]['reason']}" for key in bayes.DAY_MODELS))
    summary = range_reports.forecast_summary(bayes, bundle, records[t])
    summary.update(run, paths=WEEKLY_PATHS)
    if run['trained'] or any(run['added'].values()):
        bayes.write_atomic(path, lambda p: p.write_text(json.dumps(cache, allow_nan=False), encoding='utf-8'))
    bayes.say(f"  [garch] {bundle.symbol} forecast for {summary['session']}: {len(run['trained'])} filters "
              f"trained, {len(run['reused'])} reused; {sum(run['added'].values())} returns added.")
    if card:
        print_card(summary)
    range_reports.log_forecast(bayes, root / 'forecasts.csv', summary, ('sigma_pct', 'residuals', 'gamma'))
    return dict(bundle=bundle, forecast=records[t], summary=summary, path=path)


def run_backtest(ticker: str, start, end, holdout: bool = False) -> dict:
    bundle = bayes.build_bundle(bayes.Store(), ticker, prices_only=True)
    lo, hi, touches, notes = bayes.backtest_window(bundle, start, end, holdout)
    for note in notes:
        bayes.say(f'  {note}')
    records, _ = walk_forward(bundle, lo, hi)
    return range_reports.backtest_report(bayes, bundle, records, hi, touches, 'GARCH',
                                         f'GJR-GARCH + FHS   |   {WEEKLY_PATHS:,} weekly paths')


def main(argv=None):
    parser = argparse.ArgumentParser(description='GJR-GARCH with filtered historical simulation for NSE tickers.')
    parser.add_argument('ticker', help='index or stock symbol, e.g. NIFTY or RELIANCE')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rebuild', action='store_true', help='refit the filters and refresh the option cache')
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
    except (bayes.UserError, OSError) as error:
        bayes.say(f'Error: {error}')
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
