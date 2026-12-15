"""Regression checks for bayesian-OGN.py: look-ahead, release lags, ragged inputs, incremental
training, SMC exactness, the move model, retrains, weekly blocks, saved state, equities, the
inputs CSV and the small rules; and bayesian-tune.py's settings search. Every test uses a
synthetic store in a temporary folder."""

import contextlib
import datetime
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import OGN

HERE = Path(__file__).resolve().parent


def load_script(name, module_name):
    spec = importlib.util.spec_from_file_location(module_name, HERE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bayes = load_script('bayesian-OGN.py', 'bayesian_ogn_under_test')
tuner = load_script('bayesian-tune.py', 'bayesian_tune_under_test')

# Small, fast settings; tests that need others patch them again.
FAST = dict(N_PARTICLES=300, WINDOW_SESSIONS_DAY=160, WINDOW_SESSIONS_WEEK=420,
            HALF_LIFE_SESSIONS_DAY=120, HALF_LIFE_SESSIONS_WEEK=260, MIN_WINDOW_ROWS_DAY=10,
            MIN_WINDOW_ROWS_WEEK=5, BOOTSTRAP_SAMPLES=200, VOL_WARMUP=10)

INPUTS_CSV = """\
Enabled,Name,Horizon,Source,Symbol,Column,Transform,ZWindow,LagDays,Pillar,Notes
Y,own_ret1,day,target,,Close,logret:1,60,0,own,
Y,own_ret5,week,target,,Close,logret:5,60,0,own,
Y,spx,day,macro,SPX,Value,logret:1,60,0,3,
Y,fii_flow,both,macro,FIIBUY|FIISELL,Value,net_share,60,0,1,
Y,fii_index_futures,both,participant_oi,FII,Future Index Long|Future Index Short,share,60,0,1,
Y,gift_overnight,day,gift,GIFTNIFTY,Close,overnight,60,0,3,
Y,pcr,both,options,,,pcr,60,0,opt,
Y,maxpain_gap,week,options,,,maxpain_gap,60,0,opt,
Y,expiry_day,day,expiry,,,expiry_day,0,0,6,
Y,fomc_overnight,day,events,FOMC,,overnight,0,0,6,
Y,rbi_day,day,events,RBI_MPC|RBI_POLICY,,on_day,0,0,6,
N,us10y,both,macro,US10Y,Value,diff:1,60,1,5,
"""


def sessions_for(n, start='2020-01-01'):
    """Weekdays from `start`, minus a few holidays, plus one Sunday special session."""
    days = pd.bdate_range(start, periods=n + n // 40 + 5)
    holidays = set(days[37::41])
    kept = [d for d in days if d not in holidays][:n]
    sunday = pd.Timestamp('2021-01-31')
    if kept[0] < sunday < kept[-1]:
        kept = sorted(kept + [sunday])[:n]
    return pd.DatetimeIndex(kept), sorted(h for h in holidays if h <= kept[-1])


def frame_dates(index):
    return [d.date() for d in index]


def build_store(root: Path, n=700, seed=7, gift_from='2021-09-01', late_from=None):
    """A synthetic MarketData_Parquet: NIFTY driven by the previous US session (SPX)."""
    rng = np.random.default_rng(seed)
    sessions, holidays = sessions_for(n)
    us_days = pd.bdate_range(sessions[0] - pd.Timedelta(days=10), sessions[-1])
    spx_move = rng.normal(0, 0.01, len(us_days))
    spx = pd.Series(4000 * np.exp(np.cumsum(spx_move)), index=us_days)
    spx_return = pd.Series(spx_move, index=us_days)
    previous_us = [spx_return[spx_return.index < day].iloc[-1] for day in sessions]
    gap = 0.4 * np.array(previous_us) + rng.normal(0, 0.003, n)
    intraday = 0.15 * np.array(previous_us) + rng.normal(0, 0.007, n)
    close = 15000 * np.exp(np.cumsum(gap + intraday))
    opens = np.r_[15000.0, close[:-1]] * np.exp(gap)
    folders = {name: root / name / 'Processed' for name in
               ('Indices', 'Equity', 'Macro', 'ParticipantOI', 'GiftNifty', 'Calendar', 'Derivatives')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    dates = frame_dates(sessions)
    pd.DataFrame({'Date': dates, 'Symbol': 'NIFTY', 'Open': opens, 'High': np.maximum(opens, close) * 1.002,
                  'Low': np.minimum(opens, close) * 0.998, 'Close': close}).to_parquet(
        folders['Indices'] / 'NIFTY.parquet', index=False)

    # A stock with a 1:2 split and non-EQ rows.
    stock = 1000 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    split = n // 2
    stock[split:] /= 2
    prev = np.r_[np.nan, stock[:-1]]
    prev[split] = stock[split - 1] / 2
    equity = pd.DataFrame({'Date': dates, 'Symbol': 'STOCK', 'Series': 'EQ', 'Open': stock, 'High': stock,
                           'Low': stock, 'Close': stock, 'Last': stock, 'Prev Close': prev,
                           'Volume': 1000, 'Turnover': 1.0})
    noise = equity.iloc[::5].assign(Series='N1', Close=lambda f: f['Close'] * 3, Open=lambda f: f['Open'] * 3)
    pd.concat([equity, noise]).to_parquet(folders['Equity'] / 'STOCK.parquet', index=False)

    def macro(symbol, days, values, unit, source, frequency='Daily'):
        pd.DataFrame({'Date': frame_dates(days), 'Symbol': symbol, 'Value': values, 'Series': symbol,
                      'Name': symbol, 'Unit': unit, 'Source': source, 'Frequency': frequency,
                      'Description': ''}).to_parquet(folders['Macro'] / f'{symbol}.parquet', index=False)
    macro('SPX', us_days, spx.to_numpy(), 'Index points', 'Yahoo')
    macro('FIIBUY', sessions, rng.uniform(8000, 12000, n), 'INR crore', 'DalalOS (NSE)')
    macro('FIISELL', sessions, rng.uniform(8000, 12000, n), 'INR crore', 'DalalOS (NSE)')
    vix = 15 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    vix[n // 3:] *= 1.0
    vix[n // 3] = vix[n // 3 - 1] * 1.8          # one India VIX shock
    vix[n // 3 + 1:] *= vix[n // 3] / vix[n // 3 + 1]
    macro('INDIAVIX', sessions, vix, 'Index', 'Yahoo')
    macro('US10Y', us_days, 1.5 + np.cumsum(rng.normal(0, 0.03, len(us_days))), 'Percent', 'FRED')
    months = pd.date_range(sessions[0] - pd.Timedelta(days=400), sessions[-1], freq='MS')
    macro('USCPI', months, np.linspace(250, 300, len(months)), 'Index 1982-1984=100', 'FRED', 'Monthly')
    if late_from:
        # An input that starts mid-history and, by construction, foretells the next session.
        start = int(np.searchsorted(sessions, pd.Timestamp(late_from)))
        late_days = sessions[start:-1]
        upcoming = (gap + intraday)[start + 1:]
        macro('LATE', late_days, 100 + np.cumsum(100 * upcoming), 'Index', 'Yahoo')

    longs = rng.uniform(50000, 150000, n)
    pd.DataFrame({'Date': dates, 'Symbol': 'FII', 'Future Index Long': longs,
                  'Future Index Short': rng.uniform(50000, 150000, n)}).to_parquet(
        folders['ParticipantOI'] / 'FII.parquet', index=False)

    gift_days = sessions[sessions >= pd.Timestamp(gift_from)]
    expiry = [(d + pd.offsets.MonthEnd(0)).date() for d in gift_days]
    session_one = close[sessions >= pd.Timestamp(gift_from)] * 1.001
    full = session_one * np.exp(rng.normal(0, 0.004, len(gift_days)))
    for name, values in (('GIFTNIFTY', full), ('GIFTNIFTY_S1', session_one)):
        pd.DataFrame({'Date': frame_dates(gift_days), 'Symbol': name, 'Instrument': 'FUTIDX',
                      'Expiry': expiry, 'Close': values}).to_parquet(folders['GiftNifty'] / f'{name}.parquet',
                                                                     index=False)

    events = []
    for i, day in enumerate(pd.date_range(sessions[0], sessions[-1], freq='42D')):
        events.append((day.date(), 'FOMC', 'Scheduled meeting statement'))
    for i, day in enumerate(pd.date_range(sessions[0] + pd.Timedelta(days=20), sessions[-1], freq='60D')):
        symbol = 'RBI_POLICY' if day < pd.Timestamp('2021-03-01') else 'RBI_MPC'
        events.append((day.date(), symbol, 'MPC resolution' if symbol == 'RBI_MPC' else 'Monetary policy review'))
    events.append((datetime.date(2020, 5, 22), 'RBI_POLICY', 'Unscheduled repo rate cut'))
    for day in pd.date_range(sessions[0], sessions[-1], freq='MS'):
        events.append(((day + pd.Timedelta(days=12)).date(), 'US_CPI', 'CPI release'))
    pd.DataFrame(events, columns=['Date', 'Symbol', 'Description']).to_parquet(
        folders['Calendar'] / 'MACRO_EVENTS.parquet', index=False)
    pd.DataFrame({'Date': [h.date() for h in holidays], 'Symbol': 'CM', 'Description': 'Holiday',
                  'Weekday': ''}).to_parquet(folders['Calendar'] / 'NSE_HOLIDAYS.parquet', index=False)

    # NIFTY options: monthly expiries (last Thursday) until 2021-02, weekly Thursdays after.
    all_days = pd.date_range(sessions[0], sessions[-1] + pd.Timedelta(days=60))
    thursdays = all_days[all_days.weekday == 3]
    monthly = thursdays.to_series().groupby(thursdays.to_period('M')).max()
    expiries = sorted(set(monthly[monthly < pd.Timestamp('2021-02-01')]) | set(thursdays[thursdays >= pd.Timestamp('2021-02-01')]))
    rows = []
    for i, day in enumerate(sessions):
        spot = close[i]
        listed = [e for e in expiries if e > day and (e - day).days <= 40][:2]
        for e in listed:
            for k in range(-5, 6):
                strike = round(spot / 50) * 50 + 50 * k
                for kind in ('CE', 'PE'):
                    rows.append((day.date(), 'NIFTY', 'OPTIDX', e.date(), float(strike), kind,
                                 float(rng.integers(1000, 50000))))
    pd.DataFrame(rows, columns=['Date', 'Symbol', 'Instrument', 'Expiry', 'Strike Price', 'Option type',
                                'Open Int']).to_parquet(folders['Derivatives'] / 'NIFTY.parquet', index=False)
    return sessions


@contextlib.contextmanager
def store_root(root: Path, csv_text=INPUTS_CSV, **settings):
    """Points OGN and bayesian-OGN.py at root/MarketData_Parquet; inputs live in root/scripts."""
    scripts = root / 'scripts'
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / 'bayesian_inputs.csv').write_text(csv_text)
    data_root = root / 'MarketData_Parquet'
    paths = {'DATA_ROOT': data_root}
    for name, folder in (('EQUITY', 'Equity'), ('DERIVATIVES', 'Derivatives'), ('INDICES', 'Indices'),
                         ('MACRO', 'Macro'), ('PARTICIPANTOI', 'ParticipantOI'),
                         ('GIFTNIFTY', 'GiftNifty'), ('CALENDAR', 'Calendar')):
        paths[f'{name}_PROCESSED'] = data_root / folder / 'Processed'
    with patch.multiple(OGN, **paths), \
            patch.multiple(bayes, SCRIPT_DIR=scripts, SHARED_INPUTS=scripts / 'bayesian_inputs.csv',
                           **{**FAST, **settings}):
        yield scripts


def truncate_store(root: Path, last_day):
    """Keeps rows dated on or before `last_day` everywhere except the hand-kept calendars."""
    for path in root.rglob('*.parquet'):
        if path.parent.parent.name in ('Calendar', 'Bayesian') or 'Bayesian' in path.parts:
            continue
        frame = pd.read_parquet(path)
        if 'Date' in frame.columns:
            frame[pd.to_datetime(frame['Date']) <= pd.Timestamp(last_day)].to_parquet(path, index=False)


def quiet(function, *args, **kwargs):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = function(*args, **kwargs)
    return result, output.getvalue()


SMALL_CSV = """\
Enabled,Name,Horizon,Source,Symbol,Column,Transform,ZWindow,LagDays,Pillar,Notes
Y,spx,day,macro,SPX,Value,logret:1,60,0,3,
Y,own_ret5,week,target,,Close,logret:5,60,0,own,
N,fii_flow,both,macro,FIIBUY|FIISELL,Value,net_share,60,0,1,
"""


def perturb_after(data_root: Path, day, seed=99):
    """Scrambles every stored number dated on or after `day` (calendars are published ahead)."""
    rng = np.random.default_rng(seed)
    columns = ('Open', 'High', 'Low', 'Close', 'Last', 'Prev Close', 'Value', 'Future Index Long',
               'Future Index Short', 'Open Int')
    for path in data_root.rglob('*.parquet'):
        if 'Calendar' in path.parts or 'Bayesian' in path.parts:
            continue
        frame = pd.read_parquet(path)
        later = (pd.to_datetime(frame['Date']) >= pd.Timestamp(day)).to_numpy()
        for column in columns:
            if column in frame.columns:
                frame.loc[later, column] = frame.loc[later, column] * rng.uniform(0.5, 1.5, int(later.sum()))
        frame.to_parquet(path, index=False)


FIELDS = ('p', 'low', 'high', 'move_low', 'move_high')


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = self.root / 'MarketData_Parquet'

    def tearDown(self):
        self.tmp.cleanup()

    def bundle(self):
        return quiet(bayes.build_bundle, bayes.Store(), 'NIFTY')[0]

    def records(self, root, lo, hi, **settings):
        with store_root(root, **settings):
            bundle = self.bundle()
            data = bundle.engine_data()
            records, _ = bayes.walk_forward(data, bayes.last_schedule_index(data.schedule, lo), lo, hi)
        return bundle, records

    def assertSamePredictions(self, first, second, sessions):
        for t in sessions:
            for key in ('A', 'B', 'W'):
                a, b = first[t].get(key), second[t].get(key)
                self.assertEqual(a is None, b is None)
                for name in (FIELDS if a else ()):
                    x, y = a[name], b[name]
                    self.assertTrue((np.isnan(x) and np.isnan(y)) or x == y, f'{key} {name} at {t}: {x} != {y}')

    def state_arrays(self):
        with np.load(self.data_root / 'Bayesian' / 'Models' / 'NIFTY.npz', allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files if name != 'meta'}


class LookAheadTests(StoreTestCase):
    def test_later_data_never_changes_earlier_predictions(self):
        sessions = build_store(self.root / 'a' / 'MarketData_Parquet', n=520)
        build_store(self.root / 'b' / 'MarketData_Parquet', n=520)
        perturb_after(self.root / 'b' / 'MarketData_Parquet', sessions[480])
        _, first = self.records(self.root / 'a', 440, 500)
        _, second = self.records(self.root / 'b', 440, 500)
        self.assertSamePredictions(first, second, range(440, 481))
        self.assertTrue([t for t in range(481, 501) if first[t]['A']['p'] != second[t]['A']['p']])

    def test_forecast_equals_the_backtest_for_the_next_session(self):
        sessions = build_store(self.root / 'a' / 'MarketData_Parquet', n=520)
        c = next(i for i in range(470, 510) if (sessions[i + 1] - sessions[i]).days == 1)
        bundle, records = self.records(self.root / 'a', c + 1, c + 1)
        build_store(self.root / 'b' / 'MarketData_Parquet', n=520)
        truncate_store(self.root / 'b' / 'MarketData_Parquet', sessions[c])
        with store_root(self.root / 'b'):
            result, _ = quiet(bayes.train_and_forecast, 'NIFTY')
        self.assertEqual(result['bundle'].sessions[-1], bundle.sessions[c + 1])
        self.assertEqual(sorted(result['forecast']), sorted(records[c + 1]))
        for key in records[c + 1]:
            for name in FIELDS:
                self.assertAlmostEqual(result['forecast'][key][name], records[c + 1][key][name], places=10)
            self.assertEqual(result['forecast'][key].get('h'), records[c + 1][key].get('h'))


class ReleaseLagTests(unittest.TestCase):
    def test_values_wait_for_their_publication_lag(self):
        native = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(['2021-01-01', '2021-02-01', '2021-03-01']))
        sessions = np.arange(np.datetime64('2021-01-20'), np.datetime64('2021-04-30'))
        _, present, used = bayes.align(native, sessions, 45)
        self.assertEqual(sessions[present.argmax()], np.datetime64('2021-02-16'))
        self.assertEqual(used[sessions == np.datetime64('2021-03-18')][0], np.datetime64('2021-01-01'))
        self.assertEqual(used[sessions == np.datetime64('2021-03-19')][0], np.datetime64('2021-02-01'))

        def frame(days, source, series=''):
            return pd.DataFrame({'Date': days, 'Source': source, 'Series': series, 'Value': 1.0})
        business_days = pd.bdate_range('2021-01-01', periods=30)
        self.assertEqual(bayes.default_lag(frame(business_days, 'FRED', 'DGS10')), 4)
        self.assertEqual(bayes.default_lag(frame(business_days, 'FRED', 'DEXINUS')), 10)
        self.assertEqual(bayes.default_lag(frame(business_days, 'Yahoo')), 0)
        self.assertEqual(bayes.default_lag(frame(pd.date_range('2021-01-01', periods=12, freq='W-WED'), 'FRED')), 7)
        self.assertEqual(bayes.default_lag(frame(pd.date_range('2021-01-01', periods=12, freq='MS'), 'FRED')), 75)

    def test_staleness_uses_only_rows_dated_before_the_session(self):
        weekly = pd.date_range('2020-01-03', '2020-12-25', freq='W-FRI')
        sessions = pd.bdate_range('2020-02-03', '2020-12-31').to_numpy().astype('datetime64[D]')
        alone = pd.Series(1.0, index=weekly)
        then_daily = pd.Series(1.0, index=weekly.append(pd.bdate_range('2021-01-01', '2021-12-31')))
        present = [bayes.align(series, sessions, 0)[1] for series in (alone, then_daily)]
        self.assertTrue(present[0].all())
        np.testing.assert_array_equal(present[0], present[1])


class RaggedInputTests(StoreTestCase):
    CSV = INPUTS_CSV + 'Y,late,both,macro,LATE,Value,diff:1,60,0,,\n'

    def test_inputs_join_on_their_own_start_dates(self):
        build_store(self.data_root, n=560, late_from='2021-06-01')
        with store_root(self.root, csv_text=self.CSV):
            bundle = self.bundle()
            j = [spec.name for spec in bundle.specs].index('late')
            present = bundle.features.present[:, j]
            k = int(present.argmax())
            late_start = int(np.searchsorted(bundle.sessions, np.datetime64('2021-06-01')))
            # diff:1 needs one row, the z-score Z_MIN_ROWS more, and a value is used after its date.
            self.assertEqual(k, late_start + bayes.Z_MIN_ROWS + 1)
            self.assertFalse(present[:k].any())
            self.assertTrue(present[k:k + 50].all())
            self.assertTrue((bundle.features.values[:k, j] == 0).all())
            with_late = bundle.engine_data()
            without = bundle.engine_data([i for i in bundle.enabled('day') if i != j],
                                         [i for i in bundle.enabled('week') if i != j])
            lo, hi = k - 30, k - 1
            start = bayes.last_schedule_index(with_late.schedule, lo)
            first, _ = bayes.walk_forward(with_late, start, lo, hi)
            second, _ = bayes.walk_forward(without, start, lo, hi)
            self.assertSamePredictions(first, second, range(lo, hi + 1))
            later = k + 150
            _, engine = bayes.walk_forward(with_late, bayes.last_schedule_index(with_late.schedule, later),
                                           later, later)
            mean, _ = engine.models['A'].dir.coef_stats()
            self.assertGreater(mean[1 + bundle.enabled('day').index(j)], 0.5)

    def test_event_flags_cover_either_symbol_from_the_first_calendar_date(self):
        build_store(self.data_root, n=400)
        with store_root(self.root):
            store = bayes.Store()
            spec = bayes.InputSpec(0, True, 'rbi', 'day', 'events', ('RBI_MPC', 'RBI_POLICY'), (), 'on_day',
                                   0, 0, 0, '', '')
            sessions = bayes.as_days(pd.bdate_range('2019-12-01', '2021-08-31'))
            previous = np.r_[sessions[:1] - np.timedelta64(3, 'D'), sessions[:-1]]
            values, present = bayes.event_flags(spec, store, sessions, previous)
            calendar = store.calendar('MACRO_EVENTS')
            rbi = calendar[calendar['Symbol'].isin(['RBI_MPC', 'RBI_POLICY'])]
            first = bayes.as_days(rbi['Date']).min()
            self.assertFalse(present[sessions < first].any())
            self.assertTrue(present[sessions >= first].all())
            for symbol in ('RBI_POLICY', 'RBI_MPC'):
                days = bayes.as_days(rbi.loc[rbi['Symbol'].eq(symbol) & ~rbi['Description'].str.contains('Unscheduled'), 'Date'])
                hit = np.isin(sessions, days)
                self.assertTrue(hit.any() and (values[hit] == 1).all(), symbol)
            unscheduled = np.datetime64('2020-05-22')
            self.assertEqual(values[sessions == unscheduled][0], 0.0)

    def test_a_backfill_recomputes_the_saved_state(self):
        build_store(self.data_root, n=560, late_from='2021-06-01')
        with store_root(self.root, csv_text=self.CSV):
            quiet(bayes.train_and_forecast, 'NIFTY')
            path = OGN.MACRO_PROCESSED / 'LATE.parquet'
            frame = pd.read_parquet(path)
            older = frame.head(30).assign(Date=[d.date() for d in pd.bdate_range(end='2021-05-28', periods=30)])
            pd.concat([older, frame]).to_parquet(path, index=False)
            _, output = quiet(bayes.train_and_forecast, 'NIFTY')
        self.assertIn('Recomputing', output)
        self.assertIn('data revised', output)


class IncrementalTests(StoreTestCase):
    def test_incremental_training_equals_a_recompute(self):
        sessions = build_store(self.data_root, n=560)
        truncate_store(self.data_root, sessions[520])
        with store_root(self.root):
            quiet(bayes.train_and_forecast, 'NIFTY')
        build_store(self.data_root, n=560)
        truncate_store(self.data_root, sessions[545])
        with store_root(self.root):
            _, output = quiet(bayes.train_and_forecast, 'NIFTY')
            self.assertNotIn('Recomputing', output)
            incremental = self.state_arrays()
            quiet(bayes.train_and_forecast, 'NIFTY', rebuild=True)
            recomputed = self.state_arrays()
            self.assertEqual(set(incremental), set(recomputed))
            for name in incremental:
                np.testing.assert_allclose(incremental[name], recomputed[name], rtol=1e-9, atol=1e-12, err_msg=name)

            # A revised value inside the window recomputes to the same state as a rebuild.
            path = OGN.MACRO_PROCESSED / 'SPX.parquet'
            frame = pd.read_parquet(path)
            frame.loc[len(frame) - 40, 'Value'] *= 1.05
            frame.to_parquet(path, index=False)
            _, output = quiet(bayes.train_and_forecast, 'NIFTY')
            self.assertIn('data revised', output)
            revised = self.state_arrays()
            quiet(bayes.train_and_forecast, 'NIFTY', rebuild=True)
            rebuilt = self.state_arrays()
            for name in revised:
                np.testing.assert_allclose(revised[name], rebuilt[name], rtol=1e-9, atol=1e-12, err_msg=name)
            columns = revised['A.dir.theta'].shape[1]
        with store_root(self.root, csv_text=INPUTS_CSV.replace('Y,spx', 'N,spx')):
            _, output = quiet(bayes.train_and_forecast, 'NIFTY')
            self.assertIn('inputs changed: -spx', output)
            self.assertEqual(self.state_arrays()['A.dir.theta'].shape[1], columns - 1)


class SmcTests(unittest.TestCase):
    def test_sequential_reweighting_equals_the_batch_weighted_likelihood(self):
        rng = np.random.default_rng(1)
        for kind in ('dir', 'move'):
            cloud = bayes.Cloud(kind, 2)
            cloud.theta = rng.normal(0, 0.5, (50, cloud.size))
            cloud.D, cloud.B = np.zeros(50), np.zeros(50)
            cloud.drawn[:] = True
            cloud.last_t = 0
            x = rng.normal(size=(12, 2))
            times = np.cumsum(rng.integers(1, 4, 12))
            target = (rng.random(12) > 0.5).astype(float) if kind == 'dir' else rng.standard_t(5, 12)
            for i in range(12):
                cloud.decay_to(int(times[i]), 0.97)
                cloud.add(x[i], np.ones(2, bool), target[i])
            linear = cloud.theta[:, :3] @ np.c_[np.ones(12), x].T
            if kind == 'dir':
                loglik = bayes.logit_loglik(linear, target[None, :])
            else:
                loglik = bayes.studt_loglik(linear, cloud.theta[:, -1][:, None], target[None, :])
            np.testing.assert_allclose(cloud.D, loglik @ (0.97 ** (times[-1] - times)), rtol=1e-12, atol=1e-12)

    def test_the_cloud_matches_a_grid_posterior(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=150)
        y = (rng.random(150) < 1 / (1 + np.exp(-(0.2 + 0.6 * x)))).astype(float)
        with patch.object(bayes, 'N_PARTICLES', 20000):
            cloud = bayes.Cloud('dir', 1)
            cloud.retrain(np.c_[np.ones(150), x], y, np.ones(150), np.array([True]), ('grid',), ['x'])
        w = cloud.weights()
        mean = w @ cloud.theta
        sd = np.sqrt(w @ (cloud.theta - mean) ** 2)
        g0 = np.linspace(mean[0] - 6 * sd[0], mean[0] + 6 * sd[0], 201)
        g1 = np.linspace(mean[1] - 6 * sd[1], mean[1] + 6 * sd[1], 201)
        t0, t1 = np.meshgrid(g0, g1, indexing='ij')
        log_post = bayes.logit_loglik(t0[..., None] + t1[..., None] * x, y).sum(axis=2)
        log_post -= 0.5 * (t0 ** 2 + t1 ** 2) / bayes.PRIOR_SD ** 2
        grid_w = np.exp(log_post - log_post.max())
        grid_w /= grid_w.sum()
        grid_mean = np.array([(grid_w * t0).sum(), (grid_w * t1).sum()])
        grid_sd = np.sqrt([(grid_w * (t0 - grid_mean[0]) ** 2).sum(), (grid_w * (t1 - grid_mean[1]) ** 2).sum()])
        self.assertTrue(np.all(np.abs(mean - grid_mean) < 0.1 * grid_sd), (mean, grid_mean, grid_sd))
        self.assertTrue(np.all(np.abs(sd / grid_sd - 1) < 0.1), (sd, grid_sd))
        p = 1 / (1 + np.exp(-(cloud.theta[:, 0] + cloud.theta[:, 1])))
        low, high = bayes.weighted_quantiles(p, w, [0.05, 0.95])
        grid_p = 1 / (1 + np.exp(-(t0 + t1)))
        grid_low, grid_high = bayes.weighted_quantiles(grid_p.ravel(), grid_w.ravel(), [0.05, 0.95])
        self.assertLess(abs(low - grid_low), 0.01)
        self.assertLess(abs(high - grid_high), 0.01)


class MoveModelTests(unittest.TestCase):
    def test_mixture_quantiles_match_sampling(self):
        rng = np.random.default_rng(5)
        mean, scale = rng.normal(0, 1, 20), rng.uniform(0.5, 2, 20)
        w = rng.random(20)
        w /= w.sum()
        low, high = bayes.mixture_t_quantiles(mean, scale, w, [0.05, 0.95], 5)
        pick = rng.choice(20, 1_000_000, p=w)
        sample = mean[pick] + scale[pick] * rng.standard_t(5, 1_000_000)
        self.assertLess(abs((sample <= low).mean() - 0.05), 1e-3)
        self.assertLess(abs((sample <= high).mean() - 0.95), 1e-3)

    def test_the_move_range_covers_about_ninety_percent(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=1400)
        u = 0.3 + 0.5 * x + 0.8 * rng.standard_t(5, 1400)
        cloud = bayes.Cloud('move', 1)
        cloud.retrain(np.c_[np.ones(400), x[:400]], u[:400], np.ones(400), np.array([True]), ('cover',), ['x'])
        inside = 0
        for i in range(400, 1400):
            low, high = cloud.predict_move(x[i:i + 1], np.array([True]))
            inside += low <= u[i] <= high
        self.assertTrue(0.87 <= inside / 1000 <= 0.93, inside / 1000)


class RetrainTests(StoreTestCase):
    def test_retrains_are_scheduled_and_triggered(self):
        sessions = build_store(self.data_root, n=520)
        with store_root(self.root, STRUCTURAL_BREAKS=(('2021-03-15', 'test break'),)):
            bundle = self.bundle()
            data = bundle.engine_data()
            engine = bayes.Engine(data)
            engine.run(0, bundle.n_hist - 1, start=True)
        log = [entry for entry in engine.log if entry['model'] == 'A' and entry['kind'] == 'dir']
        scheduled = {entry['session'] for entry in log if 'scheduled' in entry['reason']}
        months = {bayes.day_text(day) for i, day in enumerate(bundle.sessions[:bundle.n_hist])
                  if data.schedule[i] and i > 0}
        self.assertEqual(scheduled, months)
        first_after_break = bayes.day_text(bundle.sessions[np.searchsorted(bundle.sessions, np.datetime64('2021-03-15'))])
        self.assertTrue(any(e['session'] == first_after_break and 'test break' in e['reason'] for e in log))
        shock = bayes.day_text(bundle.sessions[520 // 3 + 1])
        self.assertTrue(any(e['session'] == shock and 'India VIX shock' in e['reason'] for e in log))
        with store_root(self.root, ESS_RETRAIN_FRACTION=0.99):
            data = self.bundle().engine_data()
            engine = bayes.Engine(data)
            engine.run(300, 330, start=True)
        self.assertTrue(any(entry['reason'] == 'ESS' for entry in engine.log))

    def test_a_retrain_drops_rows_older_than_the_window(self):
        build_store(self.data_root, n=520)
        with store_root(self.root):
            data = self.bundle().engine_data()
            engine = bayes.Engine(data)
            tau = 450
            index, weight = engine.window('A', tau, int(data.C[tau]))
            res = data.rows['A'].res
            self.assertTrue(np.all(res[index] > tau - bayes.WINDOW_SESSIONS_DAY))
            self.assertEqual(len(index), int(np.sum((res <= tau) & (res > tau - bayes.WINDOW_SESSIONS_DAY))))
            self.assertAlmostEqual(weight.max(), 1.0)

    def test_two_processes_draw_identical_clouds(self):
        out = Path(tempfile.mkdtemp()) / 'theta.npy'
        code = textwrap.dedent(f"""
            import sys, importlib.util, numpy as np
            sys.path.insert(0, {str(HERE)!r})
            spec = importlib.util.spec_from_file_location('b', {str(HERE / 'bayesian-OGN.py')!r})
            b = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(b)
            b.N_PARTICLES = 200
            rng = np.random.default_rng(0)
            x = rng.normal(size=(80, 2))
            y = (rng.random(80) > 0.5).astype(float)
            cloud = b.Cloud('dir', 2)
            cloud.retrain(np.c_[np.ones(80), x], y, np.ones(80), np.array([True, False]), ('seed', 1), ['a', 'b'])
            np.save({str(out)!r}, cloud.theta)
        """)
        subprocess.run([sys.executable, '-c', code], check=True, env={**os.environ, 'PYTHONHASHSEED': '12345'})
        with patch.object(bayes, 'N_PARTICLES', 200):
            rng = np.random.default_rng(0)
            x = rng.normal(size=(80, 2))
            y = (rng.random(80) > 0.5).astype(float)
            cloud = bayes.Cloud('dir', 2)
            cloud.retrain(np.c_[np.ones(80), x], y, np.ones(80), np.array([True, False]), ('seed', 1), ['a', 'b'])
        self.assertTrue(np.array_equal(np.load(out), cloud.theta))
        out.unlink()
        out.parent.rmdir()


class WeeklyBlockTests(StoreTestCase):
    def test_blocks_follow_weekly_expiries_then_fridays_without_overlap(self):
        build_store(self.data_root, n=520)
        with store_root(self.root):
            bundle = self.bundle()
        days, ends = bundle.sessions[:bundle.n_hist], bundle.ends[:bundle.n_hist]
        expiries = bayes.as_days(bundle.expiries['Expiry'])
        weekly_era = days >= np.datetime64('2021-02-05')
        self.assertTrue(np.isin(ends[weekly_era], expiries).all())
        self.assertTrue((bayes.weekday_of(ends[weekly_era]) == 3).all())
        for day, end in zip(days[days < np.datetime64('2021-01-25')], ends[days < np.datetime64('2021-01-25')]):
            friday = day + np.timedelta64(int(4 - bayes.weekday_of(np.array([day]))[0]), 'D')
            self.assertEqual(end, days[days <= friday][-1])
        for model in bayes.WEEK_MODELS:
            rows = bundle.rows[model]
            order = np.argsort(rows.dec)
            dec, res = rows.dec[order], rows.res[order]
            self.assertTrue(np.all(dec[1:] > res[:-1]), model)
            self.assertTrue(np.all(bundle.sessions[res] == ends[dec]), model)
            self.assertTrue(np.all(res >= dec), model)

    def test_the_last_session_of_a_block_is_left_to_a(self):
        # With one session left the block-end close is the next close: A's question, so no weekly model.
        build_store(self.data_root, n=480)
        bundle, records = self.records(self.root, 440, 460)
        left = bundle.left
        self.assertEqual({bool(left[t] == 1) for t in records}, {True, False})
        for t, record in records.items():
            if left[t] == 1:
                self.assertNotIn('W', record)
            else:
                self.assertEqual(record['W']['model'], f'W{min(left[t], bayes.MAX_WEEK_SESSIONS)}')
        weekly = np.concatenate([rows.dec for model, rows in bundle.rows.items() if model not in bayes.DAY_MODELS])
        self.assertTrue(np.all(left[weekly] >= 2))


class BacktestTests(StoreTestCase):
    def test_a_backtest_never_touches_the_saved_state(self):
        build_store(self.data_root, n=480)
        with store_root(self.root, csv_text=SMALL_CSV), \
                patch.object(bayes, 'load_state', side_effect=AssertionError('load_state')), \
                patch.object(bayes, 'save_state', side_effect=AssertionError('save_state')):
            result, _ = quiet(bayes.run_backtest, 'NIFTY', '2021-06-01', '2021-08-31', holdout=True,
                              workers=1, pdf=False)
        self.assertGreater(result['summary']['A']['n'], 40)
        self.assertTrue(result['csv'].exists())
        labels = {entry['name']: entry['label'] for entry in result['table']}
        self.assertEqual(set(labels), {'spx', 'own_ret5', 'fii_flow'})

    def test_equities_keep_eq_rows_and_survive_splits(self):
        build_store(self.data_root, n=300)
        with store_root(self.root):
            prices = bayes.load_prices(bayes.Store(), 'STOCK', 'equity')
            self.assertEqual(len(prices.dates), 300)
            self.assertLess(abs(prices.move[150]), 0.1)
            self.assertLess(abs(math.log(prices.adj_close[150] / prices.adj_close[149])), 0.1)
            self.assertNotIn(bayes.day_text(prices.dates[150]), prices.review)
            path = bayes.OGN.EQUITY_PROCESSED / 'STOCK.parquet'
            frame = pd.read_parquet(path)
            split_day = frame['Series'].eq('EQ') & (pd.to_datetime(frame['Date']) == pd.Timestamp(prices.dates[150]))
            frame.loc[split_day, 'Prev Close'] *= 2
            frame.to_parquet(path, index=False)
            unadjusted = bayes.load_prices(bayes.Store(), 'STOCK', 'equity')
        self.assertEqual(unadjusted.review, [bayes.day_text(prices.dates[150])])


class InputsCsvTests(StoreTestCase):
    def test_csv_rules(self):
        build_store(self.data_root, n=300)
        with store_root(self.root) as scripts:
            (scripts / 'bayesian_inputs.csv').write_text('# notes for the reader\n' + INPUTS_CSV)
            bundle = self.bundle()
            names = [spec.name for spec in bundle.specs]
            candidate = names.index('us10y')
            self.assertNotIn(candidate, bundle.enabled('day') + bundle.enabled('week'))
            (scripts / 'bayesian_inputs_NIFTY.csv').write_text('Enabled,Symbol,Source,Transform\nY,SPX,macro,logret:1\n')
            bundle = self.bundle()
            self.assertEqual([spec.name for spec in bundle.specs], ['spx_logret1'])
            self.assertEqual(bundle.inputs_path.name, 'bayesian_inputs_NIFTY.csv')
            (scripts / 'bayesian_inputs_NIFTY.csv').unlink()
            (scripts / 'bayesian_inputs.csv').write_text(
                'Enabled,Name,Source,Symbol,Transform,ZWindow\n'
                'Y,raw_fii,macro,FIIBUY,level,0\nY,bad,macro,NOPE,logret:1,60\nX,odd,macro,SPX,,\n')
            with self.assertRaises(bayes.UserError) as caught:
                self.bundle()
        message = str(caught.exception)
        self.assertIn('row 2', message)
        self.assertIn('scale-free', message)
        self.assertIn('NOPE', message)
        self.assertIn('row 4', message)

    def test_pairs_take_a_second_symbol_or_a_second_column(self):
        build_store(self.data_root, n=300)
        oi = self.data_root / 'ParticipantOI' / 'Processed'
        client = pd.read_parquet(oi / 'FII.parquet')
        client['Future Index Long'] *= np.random.default_rng(3).uniform(0.5, 1.5, len(client))
        client.assign(Symbol='Client').to_parquet(oi / 'Client.parquet', index=False)
        pairs = ('Enabled,Name,Source,Symbol,Column,Transform\n'
                 'Y,fii_vs_client,participant_oi,FII|Client,Future Index Long,share\n'
                 'Y,fii_long_vs_short,participant_oi,FII,Future Index Long|Future Index Short,share\n')
        with store_root(self.root, csv_text=pairs) as scripts:
            features = self.bundle().features
            self.assertTrue(features.present[50:].all())
            self.assertFalse(np.allclose(features.values[:, 0], features.values[:, 1]))
            (scripts / 'bayesian_inputs.csv').write_text(
                'Enabled,Name,Source,Symbol,Column,Transform\n'
                'Y,nifty_open,index,NIFTY,Open,logret:1\n'
                'Y,gift_s1,gift,GIFTNIFTY_S1,,overnight\n'
                'Y,spx_price,macro,SPX,Price,logret:1\n')
            with self.assertRaises(bayes.UserError) as caught:
                self.bundle()
        message = str(caught.exception)
        self.assertIn('row 2: index rows use Close only', message)
        self.assertIn('row 3: gift rows use GIFTNIFTY', message)
        self.assertIn('row 4: Macro/SPX has no column Price', message)


class ProvisionalTests(StoreTestCase):
    def test_the_forecast_flags_inputs_that_may_still_change(self):
        sessions = build_store(self.data_root, n=300, gift_from='2020-06-01')
        with store_root(self.root):
            bundle = self.bundle()
        last = bundle.prices.dates[-1]
        flags = bayes.provisional_inputs(bundle, bundle.n_hist, today=last)
        self.assertEqual(list(flags), ['spx'])
        self.assertIn('forming', flags['spx'])
        self.assertEqual(bayes.provisional_inputs(bundle, bundle.n_hist, today=last + np.timedelta64(1, 'D')), {})

        # Neither the US session nor GIFT Nifty's night session after the last close is stored yet.
        for path in [self.data_root / 'Macro' / 'Processed' / 'SPX.parquet',
                     *(self.data_root / 'GiftNifty' / 'Processed').glob('*.parquet')]:
            frame = pd.read_parquet(path)
            frame[pd.to_datetime(frame['Date']) < sessions[-1]].to_parquet(path, index=False)
        with store_root(self.root):
            result, card = quiet(bayes.train_and_forecast, 'NIFTY')
        bundle, t = result['bundle'], result['bundle'].n_hist
        gift = [spec.name for spec in bundle.specs].index('gift_overnight')
        self.assertTrue(bundle.features.present[t - 1, gift])
        self.assertFalse(bundle.features.present[t, gift])   # the move after an earlier close is already priced
        self.assertEqual(list(result['provisional']), ['spx', 'gift_overnight'])
        self.assertIn('* Provisional', card)
        logged = pd.read_csv(self.data_root / 'Bayesian' / 'forecasts.csv', dtype=str, keep_default_na=False)
        self.assertTrue(logged['provisional'].eq('spx gift_overnight').all())


class ForecastSummaryTests(StoreTestCase):
    def test_a_run_without_the_card_trains_logs_and_returns_what_the_card_prints(self):
        # Option-OGN.py's page draws this summary; the command prints card_lines of the same data.
        build_store(self.data_root, n=480)
        with store_root(self.root):
            quiet_run, output = quiet(bayes.train_and_forecast, 'NIFTY', card=False)
            self.assertTrue((self.data_root / 'Bayesian' / 'Models' / 'NIFTY.npz').exists())
            logged = pd.read_csv(self.data_root / 'Bayesian' / 'forecasts.csv', dtype=str, keep_default_na=False)
            printed_run, card = quiet(bayes.train_and_forecast, 'NIFTY')
        self.assertIn('no saved state yet', output)
        self.assertNotIn('Next day A', output)
        summary, forecast = quiet_run['summary'], quiet_run['forecast']
        self.assertEqual(summary['run']['recomputed']['why'], 'no saved state yet')
        self.assertGreater(summary['run']['added'], 0)
        self.assertEqual((printed_run['summary']['run']['recomputed'], printed_run['summary']['run']['added']),
                         (None, 0))
        self.assertTrue(card.endswith('\n'.join(bayes.card_lines(printed_run['summary'])) + '\n'))
        self.assertEqual(summary['models'], printed_run['summary']['models'])
        # The forecast session is a weekly expiry: the Weekly entry repeats A and logs no row of its own.
        weekly = summary['models'][-1]
        self.assertEqual((weekly['key'], weekly['model'], weekly['same_as'], weekly['h']), ('W', 'A', 'A', 1))
        self.assertTrue(weekly['title'].endswith(': same as A'))
        self.assertNotIn('W', forecast)
        self.assertEqual(list(logged['model']), [model['model'] for model in summary['models'] if not model['same_as']])
        for model in summary['models']:
            item = forecast[model['same_as'] or model['key']]
            self.assertEqual((model['p'], model['low'], model['high'], model['tag']),
                             (item['p'], item['low'], item['high'], item['tag']))
            self.assertAlmostEqual(model['move'][1], math.expm1(item['move_high']))
            self.assertEqual(model['tag_reason'], bayes.tag_reason(item['low'], item['high']))
        self.assertAlmostEqual(summary['history']['close'][-1], summary['last_close'])
        self.assertEqual(summary['history']['dates'][-1], summary['last_day'])


class SmallRuleTests(StoreTestCase):
    def test_ranges_tags_and_the_holdout_guard(self):
        self.assertEqual(bayes.parse_test_range('01012024-31122024'),
                         (np.datetime64('2024-01-01'), np.datetime64('2024-12-31')))
        for bad in ('31022024-01032024', '01012025-01012024', '2024-01-01', ''):
            with self.assertRaises(bayes.UserError):
                bayes.parse_test_range(bad)
        self.assertEqual(bayes.signal_tag(0.53, 0.60), 'GREEN')
        self.assertEqual(bayes.signal_tag(0.40, 0.47), 'RED')
        self.assertEqual(bayes.signal_tag(0.45, 0.55), 'GRAY')
        self.assertEqual(bayes.signal_tag(0.53, 0.80), 'GRAY')
        sessions = build_store(self.data_root, n=400)
        with store_root(self.root, csv_text=SMALL_CSV):
            with self.assertRaises(bayes.UserError) as caught:
                quiet(bayes.run_backtest, 'NIFTY', sessions[-30], sessions[-1], workers=1, pdf=False)
        self.assertIn('--holdout', str(caught.exception))


class CommandLineTests(StoreTestCase):
    def run_main(self, *argv):
        output = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(output):
            try:
                bayes.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, output.getvalue()

    def test_forecast_backtest_and_errors(self):
        build_store(self.data_root, n=480)
        with store_root(self.root, csv_text=SMALL_CSV):
            code, output = self.run_main('nifty')
            self.assertEqual(code, 0)
            self.assertIn('Next day A', output)
            self.assertIn('credible interval', output)
            self.assertTrue((self.data_root / 'Bayesian' / 'forecasts.csv').exists())
            code, output = self.run_main('NIFTY', '--test', '01062021-31082021', '--holdout')
            self.assertEqual(code, 0, output)
            self.assertEqual(len(list((self.root / 'charts').glob('NIFTY_Bayesian_01062021-31082021_*.pdf'))), 1)
            self.assertEqual(len(list((self.root / 'charts').glob('NIFTY_Bayesian_01062021-31082021_*.csv'))), 1)
            self.assertEqual(list((self.root / 'charts').glob('.*')), [])
            self.assertTrue((self.data_root / 'Bayesian' / 'backtest_runs.csv').exists())
            code, output = self.run_main('NOPE')
            self.assertEqual(code, 1)
            self.assertIn('Unknown ticker', output)
            code, output = self.run_main('NIFTY', '--test', '32012021-01022021')
            self.assertEqual(code, 1)
        missing = self.root / 'absent' / 'MarketData_Parquet'
        with patch.object(OGN, 'DATA_ROOT', missing):
            code, output = self.run_main('NIFTY')
        self.assertEqual(code, 1)
        self.assertIn('Data folder not found', output)
        self.assertFalse(missing.parent.exists())


TUNE_CSV = """\
Enabled,Name,Horizon,Source,Symbol,Column,Transform,ZWindow,LagDays,Pillar,Notes
Y,spx,day,macro,SPX,Value,logret:1,60,0,3,
Y,own_ret5,week,target,,Close,logret:5,60,0,own,
Y,fii_flow,both,macro,FIIBUY|FIISELL,Value,net_share,60,0,1,
N,us10y,both,macro,US10Y,Value,diff:1,60,1,5,
"""


class TuningTests(StoreTestCase):
    def test_daily_and_weekly_models_never_share_state(self):
        # bayesian-tune.py caches the two halves separately and scores one of each per walk-forward.
        build_store(self.data_root, n=480)
        lo, hi = 400, 440
        with store_root(self.root, csv_text=TUNE_CSV):
            bundle = self.bundle()
            day, week = bundle.enabled('day'), bundle.enabled('week')

            def run(day_inputs, week_inputs):
                data = bundle.engine_data(day_inputs, week_inputs)
                return bayes.walk_forward(data, bayes.last_schedule_index(data.schedule, lo), lo, hi)[0]
            both, fewer_week, fewer_day = run(day, week), run(day, week[:1]), run(day[:1], week)
        for t in range(lo, hi + 1):
            for key in ('A', 'B'):
                np.testing.assert_array_equal([both[t][key][f] for f in FIELDS], [fewer_week[t][key][f] for f in FIELDS])
            self.assertEqual('W' in both[t], 'W' in fewer_day[t])
            if 'W' in both[t]:
                np.testing.assert_array_equal([both[t]['W'][f] for f in FIELDS], [fewer_day[t]['W'][f] for f in FIELDS])
        self.assertTrue(any(both[t]['A']['p'] != fewer_day[t]['A']['p'] for t in range(lo, hi + 1)))

    def test_a_derived_bundle_matches_a_rebuilt_one(self):
        build_store(self.data_root, n=480)
        changed = {'EWMA_LAMBDA': 0.9, 'VIX_SHOCK_Z': 2.5}
        with store_root(self.root, csv_text=TUNE_CSV):
            store = bayes.Store()
            base = quiet(bayes.build_bundle, store, 'NIFTY')[0]
            with patch.multiple(bayes, **changed):
                rebuilt = quiet(bayes.build_bundle, bayes.Store(), 'NIFTY')[0]
                with patch.dict(tuner._WORKER, derived={}):
                    derived = tuner._derive(bayes, base, {'bundle_key': tuple(changed.items()),
                                                          'shocks': bayes.vix_shock_days(store)})
        self.assertFalse(np.array_equal(derived.vol, base.vol, equal_nan=True))
        np.testing.assert_array_equal(derived.vol, rebuilt.vol)
        np.testing.assert_array_equal(derived.C, rebuilt.C)
        self.assertEqual(derived.reasons, rebuilt.reasons)
        for model, rows in rebuilt.rows.items():
            for name in ('dec', 'res', 'y', 'u', 'r'):
                np.testing.assert_array_equal(getattr(derived.rows[model], name), getattr(rows, name))

    def test_a_search_keeps_the_driver_and_resumes_from_its_cache(self):
        build_store(self.data_root, n=700)
        with store_root(self.root, csv_text=TUNE_CSV), \
                patch.object(bayes, 'load_state', side_effect=AssertionError('load_state')), \
                patch.object(bayes, 'save_state', side_effect=AssertionError('save_state')):
            result, output = quiet(tuner.tune, bayes, 'NIFTY', stages=('drop', 'policy'), folds=2, fold_months=3,
                                   workers=1)
            again, _ = quiet(tuner.tune, bayes, 'NIFTY', stages=('drop', 'policy'), folds=2, fold_months=3,
                             workers=1)
            bundle = result['bundle']
            boundary = tuner.holdout_boundary(bayes, bundle.prices.dates)
            late = pd.Timestamp(str(boundary + np.timedelta64(10, 'D')))
            with self.assertRaises(bayes.UserError):
                tuner.make_folds(bayes, bundle, 2, 3, f'01092021-{late:%d%m%Y}')
            specs, _ = bayes.read_inputs(result['paths']['inputs'], bayes.Store())
        names = [spec.name for spec in bundle.specs]
        self.assertIn(names.index('spx'), result['config'].day)
        self.assertTrue(all(bundle.prices.dates[fold.hi] <= boundary for fold in result['folds']))
        self.assertIn('Stage drop', output)
        self.assertGreater(result['runs'], 0)
        self.assertEqual(again['runs'], 0)
        self.assertEqual(again['config'], result['config'])
        self.assertTrue(all(path.exists() for path in result['paths'].values()))
        for group in ('day', 'week'):
            self.assertEqual({spec.name for spec in specs if spec.enabled and spec.in_group(group)},
                             {names[j] for j in result['config'].inputs(group)})

    def test_policy_tags_follow_signal_tag(self):
        lows, highs = np.array([0.53, 0.40, 0.45, 0.53, 0.30, 0.56]), np.array([0.60, 0.47, 0.55, 0.80, 0.70, 0.62])
        for width, long_lower, short_upper in ((0.25, 0.52, 0.48), (0.40, 0.55, 0.45)):
            with patch.multiple(bayes, MAX_WIDTH=width, LONG_LOWER=long_lower, SHORT_UPPER=short_upper):
                expected = [bayes.signal_tag(low, high) for low, high in zip(lows, highs)]
            self.assertEqual(list(tuner.tags(lows, highs, width, long_lower, short_upper)), expected)


if __name__ == '__main__':
    unittest.main()
