"""Regression checks for NSE layout handling, merge robustness, data-store repairs and paths."""

import contextlib
import datetime
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import DEFAULT, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import OGN

HERE = Path(__file__).resolve().parent
DAY = datetime.date


def load_script(name, module_name):
    spec = importlib.util.spec_from_file_location(module_name, HERE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def string_modes():
    """pandas 2 object strings, plus pandas 3's `str` dtype where it can be switched on."""
    modes = [contextlib.nullcontext]
    try:
        pd.get_option('future.infer_string')
        modes.append(lambda: pd.option_context('future.infer_string', True))
    except Exception:
        pass
    return modes


def contracts(dates, expiry, close=101.5):
    return pd.DataFrame({'Date': dates, 'Symbol': 'NIFTY', 'Instrument': 'OPTIDX',
                         'Expiry': expiry, 'Strike Price': 22000.0, 'Option type': 'CE',
                         'Close': close})


def legacy_day(date):
    """One NIFTY future and option as the legacy F&O layout stores them."""
    return pd.DataFrame({'Date': date, 'Symbol': 'NIFTY', 'Instrument': ['FUTIDX', 'OPTIDX'],
                         'Expiry': DAY(2024, 3, 28), 'Strike Price': [0.0, 22000.0],
                         'Option type': ['XX', 'CE'], 'Close': [22100.0, 150.0]})


def udiff_day(date):
    """The same two contracts as the UDiFF layout stores them."""
    return pd.DataFrame({'Date': date, 'Symbol': 'NIFTY', 'Instrument': ['IDF', 'IDO'],
                         'Expiry': DAY(2024, 3, 28), 'Strike Price': [np.nan, 22000.0],
                         'Option type': [np.nan, 'CE'], 'Close': [22100.0, 150.0],
                         'UndrlygPric': 22050.0})


def market_activity_day(date):
    """Market Activity lines share Date and Symbol, as NSE's report does."""
    return pd.DataFrame({'Date': date, 'Symbol': 'MARKET',
                         'Line': ['Equity', 'Derivatives', 'Currency', 'Debt', 'Total'],
                         'Value': [1.0, 2.0, 3.0, 4.0, 10.0]})


def cm_day(date, close):
    """One stock trading in two series, with an integer column."""
    return pd.DataFrame({'Date': [date, date], 'Symbol': 'PFC', 'Series': ['EQ', 'N1'],
                         'Close': [close, close + 600.0], 'Volume': [100, 200]})


def legacy_fo(date):
    """Legacy F&O day with the empty trailing CSV column and integer open interest."""
    return legacy_day(date).assign(**{'Open Int': [1000, 2000], 'Unnamed: 15': np.nan})


def udiff_fo(date, first_id=1001):
    """UDiFF F&O day: adds columns (one integer) and lacks the legacy trailing column."""
    return udiff_day(date).assign(**{'Open Int': [3000, 4000], 'FinInstrmId': [first_id, first_id + 1]})


def dated_market_activity(date):
    """Market Activity day as earlier versions saved it: a column named after the date."""
    return pd.DataFrame({'Unnamed: 0': ['The Nifty witnessed an intraday movement', 'nan', 'nan'],
                         date.strftime('%d-%b-%Y'): ['nan', 'TOP 25 Securities Today :',
                                                     'Top Five Nifty 50 Gainers:'],
                         'Symbol': 'MARKET', 'Date': date})


def old_short_sales(date):
    """Short sales as earlier versions saved them: symbol in an unmapped column, UNKNOWN Symbol."""
    return pd.DataFrame({'Security Name': ['YES BANK LIMITED', 'KOTAK MAHINDRA BANK LTD'],
                         'Security Symbol': ['YESBANK', 'KOTAKBANK'], 'Date': date,
                         'Qty Short Sold': [153300, 56000], 'Symbol': 'UNKNOWN'})


WDM_ADDED = ['ST', 'Security', 'Issue', 'Issue Description', 'Coupon', 'Issue Date', 'Maturity Date',
             'Next IP Date', 'Coupon Freq', 'Rating', 'Listed']
WDM_MATURED = ['ST', 'Security', 'Issue', 'Issue Description', 'Coupon', 'Issue Date', 'Maturity Date',
               'Rating', 'Listed']


def old_wdm_day(date):
    """A WDM day as earlier versions saved it.

    Symbols carry dates, and each issue list was read with its title line as the
    header, so the real header is the first data row, the title names the 4th
    column, and the numeric Coupon column lost its header text.
    """
    def issue_list(title, header, row, symbol):
        cells = {f'Unnamed: {i}': [name, value, 'nan'] for i, (name, value) in enumerate(zip(header, row))}
        cells[title] = cells.pop('Unnamed: 3')
        cells['Unnamed: 4'] = [np.nan, float(row[4]), np.nan]
        return pd.DataFrame({**cells, 'Date': date, 'Symbol': symbol})

    trades = pd.DataFrame({'Date': [date], 'Sectype': ['GS'], 'Security': ['CG2031'],
                           'Traded Value (Rs.Cr.)': [128.24], 'Symbol': [f'Debt_trd{date:%d%m}_sett']})
    added = issue_list(f'Issues added on {date:%d %B %Y}', WDM_ADDED,
                       ['CP', 'ABML', '110923', 'ABML CP 11/09/23', '0', '13-Jun-2023', '11-Sep-2023',
                        'nan', 'nan', 'CRISIL A1+', 'Yes'], f'Debt_add{date:%Y%m%d}')
    matured = issue_list(f'Issues matured on {date:%d %B %Y}', WDM_MATURED,
                         ['PT', 'PFC23', '8.19%', 'POWER FIN 8.19% 2023', '8.19', '14-Jun-2013',
                          '14-Jun-2023', 'ICRA AAA', 'Yes'], f'Debt_mat{date:%Y%m%d}')
    frame = pd.concat([trades, added, matured], ignore_index=True)
    for col in frame.columns:
        if frame[col].dtype == object and col != 'Date':
            frame[col] = frame[col].astype(str)
    return frame


def wdm_zip(date):
    """A WDM Daily ZIP as NSE ships it, with 2011-style short title lines."""
    files = {
        f'trd{date:%d%m}_sett.csv': f'Trade date,Sectype,Security,Traded Value (Rs.Cr.)\n'
                                    f'{date:%d-%b-%Y},GS,CG2036,25.00\n',
        f'add{date:%Y%m%d}.csv': f',,,Issues added on {date:%d %B %Y}\n' + ','.join(WDM_ADDED) + '\n'
                                 'CP,ICFL,310827,ICFL CP 31/08/27,0,16-Oct-2026,31-Aug-2027,,,CARE A1+,Yes\n'
                                 'DB,IBHF29,9.80%,INDBULLS HSG FIN 9.80 % 2029,9.8,16-Oct-2026,16-Oct-2029,'
                                 '16-Oct-2027,Yearly,BRCK AA+,Yes\n',
        f'mat{date:%Y%m%d}.csv': f',,,Issues matured on {date:%d %B %Y},,,,,\n' + ','.join(WDM_MATURED) + '\n'
                                 'PT,PGC26,8.85%,PGC 8.85% 2026,8.85,19-Oct-2012,19-Oct-2026,CARE AAA,Yes\n',
        'Legend.doc': 'not a data file',
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_download')

    def downloader(self):
        return object.__new__(self.module.NSEMarketDataDownloader)

    def folders(self, tmp):
        raw, processed = Path(tmp) / 'Raw', Path(tmp) / 'Processed'
        raw.mkdir()
        processed.mkdir()
        return raw, processed

    def test_retry_file_with_text_dates_merges(self):
        for mode in string_modes():
            with self.subTest(mode=mode), mode(), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(None):
                raw, processed = self.folders(tmp)
                stored = contracts([DAY(2024, 1, 1), DAY(2024, 1, 2)], DAY(2024, 1, 25))
                stored['Expiry'] = stored['Expiry'].astype(str)
                stored.to_parquet(processed / 'NIFTY.parquet', index=False)
                (raw / '.retry').mkdir()
                retry = contracts([DAY(2024, 1, 2), DAY(2024, 1, 3)], DAY(2024, 1, 25), close=99.0)
                retry.astype({'Date': str, 'Expiry': str}).to_parquet(
                    raw / '.retry' / 'NIFTY.parquet', index=False)
                self.downloader().merge_raw_to_processed(raw, 'fo', processed, 'Derivatives')
                result = pd.read_parquet(processed / 'NIFTY.parquet')
                self.assertFalse((raw / '.retry').exists())
                self.assertEqual(result['Date'].tolist(), [DAY(2024, 1, 1), DAY(2024, 1, 2), DAY(2024, 1, 3)])
                self.assertEqual(result['Close'].tolist(), [101.5, 99.0, 99.0])
                self.assertTrue(all(type(value) is DAY for value in result['Expiry']))

    def test_main_merge_keeps_expiry_dates_and_deduplicates_across_types(self):
        for mode in string_modes():
            with self.subTest(mode=mode), mode(), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(None):
                raw, processed = self.folders(tmp)
                stored = contracts([DAY(2024, 1, 2), DAY(2024, 1, 3)], DAY(2024, 1, 25))
                stored['Expiry'] = stored['Expiry'].astype(str)
                stored.to_parquet(processed / 'NIFTY.parquet', index=False)
                older = contracts([DAY(2024, 1, 1)], DAY(2024, 1, 25))
                older.astype({'Expiry': str}).to_parquet(raw / 'fo_20240101.parquet', index=False)
                contracts([DAY(2024, 1, 3)], DAY(2024, 1, 25), close=105.0).to_parquet(
                    raw / 'fo_20240103.parquet', index=False)
                self.downloader().merge_raw_to_processed(raw, 'fo', processed, 'Derivatives')
                result = pd.read_parquet(processed / 'NIFTY.parquet')
                self.assertEqual(result['Date'].tolist(), [DAY(2024, 1, 1), DAY(2024, 1, 2), DAY(2024, 1, 3)])
                self.assertEqual(result['Close'].tolist(), [101.5, 101.5, 105.0])
                self.assertEqual(str(pq.read_schema(processed / 'NIFTY.parquet').field('Expiry').type), 'date32[day]')

    def test_late_day_keeps_every_cash_market_series(self):
        def day(date, close):
            return pd.DataFrame({'Date': [date, date], 'Symbol': 'PFC', 'Series': ['EQ', 'N1'],
                                 'Close': [close, 1000.0 + close]})
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw, processed = self.folders(tmp)
            day(DAY(2024, 1, 2), 400.0).to_parquet(raw / 'cm_20240102.parquet', index=False)
            day(DAY(2024, 1, 4), 410.0).to_parquet(raw / 'cm_20240104.parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'cm', processed, 'Equity')
            day(DAY(2024, 1, 3), 405.0).to_parquet(raw / 'cm_20240103.parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'cm', processed, 'Equity')
            result = pd.read_parquet(processed / 'PFC.parquet')
            equity = result[result['Series'].eq('EQ')].sort_values('Date')
            self.assertEqual(len(result), 6)
            self.assertEqual(equity['Close'].tolist(), [400.0, 405.0, 410.0])

    def test_keyless_reports_keep_rows_sharing_date_and_symbol(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw, processed = self.folders(tmp)
            for date in (DAY(2024, 1, 2), DAY(2024, 1, 4)):
                market_activity_day(date).to_parquet(raw / f'ma_{date:%Y%m%d}.parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'ma', processed, 'Market Activity')
            market_activity_day(DAY(2024, 1, 3)).to_parquet(raw / 'ma_20240103.parquet', index=False)
            (raw / '.retry').mkdir()
            market_activity_day(DAY(2024, 1, 2)).to_parquet(raw / '.retry' / 'MARKET.parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'ma', processed, 'Market Activity')
            result = pd.read_parquet(processed / 'MARKET.parquet')
        self.assertEqual(result.groupby('Date').size().tolist(), [5, 5, 5])
        self.assertEqual(self.module.NSEMarketDataDownloader._dedup_keys(result, 'ma'), result.columns.tolist())

    def test_fo_day_stored_in_both_layouts_keeps_the_udiff_copy(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw, processed = self.folders(tmp)
            stored = {DAY(2023, 12, 29): legacy_day, DAY(2024, 3, 14): legacy_day,
                      DAY(2024, 3, 15): legacy_day, DAY(2024, 7, 10): udiff_day}
            for date, layout in stored.items():
                layout(date).to_parquet(raw / f'fo_{date:%Y%m%d}.parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'fo', processed, 'Derivatives')
            udiff_day(DAY(2024, 3, 15)).to_parquet(raw / 'fo_20240315 (1).parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'fo', processed, 'Derivatives')
            result = pd.read_parquet(processed / 'NIFTY.parquet')
        instruments = result.groupby('Date')['Instrument'].apply(sorted).to_dict()
        self.assertEqual(instruments, {
            DAY(2023, 12, 29): ['FUTIDX', 'OPTIDX'], DAY(2024, 3, 14): ['FUTIDX', 'OPTIDX'],
            DAY(2024, 3, 15): ['IDF', 'IDO'], DAY(2024, 7, 10): ['IDF', 'IDO']})

    def test_both_layouts_of_a_day_in_one_merge_keep_the_udiff_copy(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw, processed = self.folders(tmp)
            legacy_day(DAY(2024, 3, 15)).to_parquet(raw / 'fo_20240315.parquet', index=False)
            udiff_day(DAY(2024, 3, 15)).to_parquet(raw / 'fo_20240315 (1).parquet', index=False)
            self.downloader().merge_raw_to_processed(raw, 'fo', processed, 'Derivatives')
            result = pd.read_parquet(processed / 'NIFTY.parquet')
        self.assertEqual(sorted(result['Instrument']), ['IDF', 'IDO'])

    def test_layout_rule_leaves_other_rows_alone(self):
        rules = self.module.NSEMarketDataDownloader
        for mode in string_modes():
            with self.subTest(mode=mode), mode():
                frame = pd.concat([legacy_day(DAY(2024, 3, 15)), udiff_day(DAY(2024, 3, 15)),
                                   legacy_day(DAY(2024, 3, 14)), udiff_day(DAY(2024, 7, 10)),
                                   pd.DataFrame({'Date': [DAY(2024, 3, 15)], 'Symbol': 'NIFTY',
                                                 'Instrument': ['OTHER']})])
                result = rules._drop_superseded_legacy_rows(frame)
                self.assertEqual(sorted(result.loc[result['Date'].eq(DAY(2024, 3, 15)), 'Instrument']),
                                 ['IDF', 'IDO', 'OTHER'])
                self.assertEqual(len(result), len(frame) - 2)
        cash = pd.DataFrame({'Date': [DAY(2024, 3, 15)] * 2, 'Symbol': 'PFC', 'Series': ['EQ', 'N1']})
        self.assertIs(rules._drop_superseded_legacy_rows(cash), cash)

    def test_days_already_downloaded_are_not_fetched_again(self):
        fetched = []

        def fetch(day):
            fetched.append(day)
            return day, None

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw = Path(tmp)
            legacy_day(DAY(2024, 3, 15)).to_parquet(raw / 'fo_20240315.parquet', index=False)
            (raw / 'fo_20240314.nodata').touch()
            self.downloader()._concurrent_download(
                [DAY(2024, 3, 13), DAY(2024, 3, 14), DAY(2024, 3, 15), DAY(2024, 3, 16)],
                fetch, raw, 'fo', 'Derivatives')
        self.assertEqual(fetched, [DAY(2024, 3, 13)])

    def test_restore_date_columns_normalises_or_refuses(self):
        restore = self.module.NSEMarketDataDownloader._restore_date_columns
        frame = pd.DataFrame({'Date': pd.Series([DAY(2024, 1, 2), '2024-01-03', 'nan', None], dtype=object),
                              'Expiry': pd.to_datetime(['2024-01-25'] * 4)})
        result = restore(frame)
        self.assertEqual(result['Date'].tolist()[:2], [DAY(2024, 1, 2), DAY(2024, 1, 3)])
        self.assertTrue(result['Date'].iloc[2:].isna().all())
        self.assertTrue(all(type(value) is DAY for value in result['Expiry']))
        with self.assertRaisesRegex(ValueError, 'unparseable Date'):
            restore(pd.DataFrame({'Date': ['2024-01-02', 'not a date']}))

    def test_raw_files_store_expiry_as_date(self):
        frame = contracts([DAY(2024, 1, 2)], DAY(2024, 1, 25))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(None):
            raw = Path(tmp)
            self.downloader()._concurrent_download(
                [DAY(2024, 1, 2)], lambda day: (day, frame.copy()), raw, 'fo', 'Derivatives')
            schema = pq.read_schema(raw / 'fo_20240102.parquet')
        self.assertEqual(str(schema.field('Expiry').type), 'date32[day]')
        self.assertEqual(str(schema.field('Date').type), 'date32[day]')

    def test_udiff_starts_with_2024(self):
        self.assertEqual(self.module.UDIFF_START_DATE, DAY(2024, 1, 1))


def plain_text(table):
    """The table with large_string columns read as string (pandas 3 writes large_string)."""
    return table.cast(pa.schema([pa.field(f.name, pa.string()) if pa.types.is_large_string(f.type) else f
                                 for f in table.schema], metadata=table.schema.metadata))


class FastAppendTests(unittest.TestCase):
    """Appending newer days with pyarrow must write exactly what the pandas merge writes."""

    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_fast_append')
        cls.rules = cls.module.NSEMarketDataDownloader

    def folders(self, tmp):
        raw, processed = Path(tmp) / 'Raw', Path(tmp) / 'Processed'
        raw.mkdir()
        processed.mkdir()
        return raw, processed

    def run_merges(self, prefix, batches, fast):
        """Merges each batch of raw days in turn and returns the processed tables."""
        outcomes = []
        append = self.rules._append_newer_rows

        def spy(file_path, new_data):
            outcomes.append(append(file_path, new_data) if fast else False)
            return outcomes[-1]

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(self.rules, '_append_newer_rows', side_effect=spy):
            raw, processed = self.folders(tmp)
            for batch in batches:
                for name, frame in batch.items():
                    frame.to_parquet(raw / name, index=False)
                object.__new__(self.rules).merge_raw_to_processed(raw, prefix, processed, prefix)
            tables = {p.name: pq.read_table(p) for p in processed.glob('*.parquet')}
            frames = {p.name: pd.read_parquet(p) for p in processed.glob('*.parquet')}
            leftovers = [p.name for p in processed.iterdir() if not p.name.endswith('.parquet')]
        self.assertEqual(leftovers, [])
        return tables, frames, outcomes

    def assert_same_output(self, prefix, batches):
        for mode in string_modes():
            with self.subTest(mode=mode), mode():
                fast_tables, fast_frames, outcomes = self.run_merges(prefix, batches, fast=True)
                slow_tables, slow_frames, _ = self.run_merges(prefix, batches, fast=False)
                self.assertTrue(any(outcomes), 'the fast append was never used')
                self.assertEqual(sorted(fast_tables), sorted(slow_tables))
                for name in fast_tables:
                    fast, slow = plain_text(fast_tables[name]), plain_text(slow_tables[name])
                    self.assertEqual(fast.schema.remove_metadata(), slow.schema.remove_metadata(), name)
                    self.assertTrue(fast.equals(slow), name)
                    self.assertEqual(json.loads(fast.schema.metadata[b'pandas'])['columns'],
                                     json.loads(slow.schema.metadata[b'pandas'])['columns'], name)
                    pd.testing.assert_frame_equal(fast_frames[name], slow_frames[name])

    def test_derivatives_across_layout_change(self):
        # UDiFF days add columns (one of them integer) and lack the legacy trailing column;
        # the next day's integers then join the float column the first append created.
        self.assert_same_output('fo', [
            {'fo_20240102.parquet': legacy_fo(DAY(2024, 1, 2)), 'fo_20240103.parquet': legacy_fo(DAY(2024, 1, 3))},
            {'fo_20240710.parquet': udiff_fo(DAY(2024, 7, 10))},
            {'fo_20240711.parquet': udiff_fo(DAY(2024, 7, 11), 2001),
             'fo_20240712.parquet': udiff_fo(DAY(2024, 7, 12), 3001)}])

    def test_equity_and_keyless_reports(self):
        self.assert_same_output('cm', [{'cm_20240102.parquet': cm_day(DAY(2024, 1, 2), 400.0)},
                                       {'cm_20240103.parquet': cm_day(DAY(2024, 1, 3), 410.0),
                                        'cm_20240104.parquet': cm_day(DAY(2024, 1, 4), 420.0)}])
        self.assert_same_output('ma', [{'ma_20240102.parquet': market_activity_day(DAY(2024, 1, 2))},
                                       {'ma_20240103.parquet': market_activity_day(DAY(2024, 1, 3)).assign(Note='late')}])

    def test_overlaps_and_type_changes_are_left_to_the_full_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'PFC.parquet'
            cm_day(DAY(2024, 1, 3), 400.0).to_parquet(path, index=False)
            before = path.read_bytes()
            for later in (cm_day(DAY(2024, 1, 3), 401.0), cm_day(DAY(2024, 1, 2), 401.0),
                          cm_day(DAY(2024, 1, 4), 401.0).assign(Volume=[1.5, 2.5]),
                          cm_day(DAY(2024, 1, 4), 401.0).drop(columns='Volume')):
                self.assertFalse(self.rules._append_newer_rows(path, later))
            self.assertEqual(path.read_bytes(), before)

    def test_interrupted_write_keeps_the_stored_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            raw, processed = self.folders(tmp)
            downloader = object.__new__(self.rules)
            cm_day(DAY(2024, 1, 2), 400.0).to_parquet(raw / 'cm_20240102.parquet', index=False)
            downloader.merge_raw_to_processed(raw, 'cm', processed, 'Equity')
            before = (processed / 'PFC.parquet').read_bytes()
            cm_day(DAY(2024, 1, 3), 410.0).to_parquet(raw / 'cm_20240103.parquet', index=False)
            write_table = pq.write_table

            def disk_full(table, where, *args, **kwargs):
                if Path(where).parent == processed:
                    Path(where).write_bytes(b'PAR1 partial')
                    raise OSError('disk full')
                return write_table(table, where, *args, **kwargs)

            with patch.object(self.module.pq, 'write_table', side_effect=disk_full):
                downloader.merge_raw_to_processed(raw, 'cm', processed, 'Equity')
            self.assertEqual((processed / 'PFC.parquet').read_bytes(), before)
            self.assertEqual([p.name for p in processed.iterdir()], ['PFC.parquet'])
            self.assertTrue((raw / '.retry' / 'PFC.parquet').exists())
            downloader.merge_raw_to_processed(raw, 'cm', processed, 'Equity')
            result = pd.read_parquet(processed / 'PFC.parquet')
        self.assertEqual(result.groupby('Date').size().to_dict(), {DAY(2024, 1, 2): 2, DAY(2024, 1, 3): 2})

    def test_replace_waits_for_a_briefly_locked_file(self):
        attempts = []
        replace = os.replace

        def locked(source, target):
            attempts.append(target)
            if len(attempts) < 3:
                raise PermissionError('in use by OneDrive')
            return replace(source, target)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(self.module.os, 'replace', side_effect=locked), \
                patch.object(self.module.time, 'sleep'):
            path = Path(tmp) / 'PFC.parquet'
            self.rules._write_parquet_atomic(cm_day(DAY(2024, 1, 2), 400.0), path)
            self.assertEqual(len(pd.read_parquet(path)), 2)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['PFC.parquet'])
        self.assertEqual(len(attempts), 3)


class ReportLayoutTests(unittest.TestCase):
    """Dates in column and symbol names, unmapped symbols and copies of a day."""

    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_layouts')
        cls.rules = cls.module.NSEMarketDataDownloader

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw, self.processed = Path(self.tmp.name) / 'Raw', Path(self.tmp.name) / 'Processed'
        self.raw.mkdir()
        self.processed.mkdir()
        self.downloader = object.__new__(self.rules)

    def tearDown(self):
        self.tmp.cleanup()

    def merge(self, prefix):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.downloader.merge_raw_to_processed(self.raw, prefix, self.processed, prefix)
        return output.getvalue()

    def save_download(self, prefix, day, frame):
        """Saves a cleaned day the way the downloader does."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.downloader._concurrent_download([day], lambda d: (d, frame), self.raw, prefix, prefix)

    def test_market_activity_date_is_not_a_column_name(self):
        for date in (DAY(2024, 1, 2), DAY(2024, 1, 3)):
            dated_market_activity(date).to_parquet(self.raw / f'ma_{date:%Y%m%d}.parquet', index=False)
        self.merge('ma')
        cleaned = self.downloader._clean_market_activity_data(
            pd.DataFrame({'Unnamed: 0': ['The Nifty witnessed', np.nan], '04-Jan-2024': [np.nan, 'TOP 25']}),
            DAY(2024, 1, 4))
        self.assertEqual(cleaned.columns.tolist(), ['Unnamed: 0', 'Details', 'Symbol', 'Date'])
        self.save_download('ma', DAY(2024, 1, 4), cleaned)
        self.merge('ma')
        result = pd.read_parquet(self.processed / 'MARKET.parquet')
        self.assertEqual(result.columns.tolist(), ['Unnamed: 0', 'Details', 'Symbol', 'Date'])
        self.assertEqual(result.groupby('Date').size().tolist(), [3, 3, 2])
        self.assertEqual(result.loc[result['Date'].eq(DAY(2024, 1, 3)), 'Details'].tolist(),
                         ['nan', 'TOP 25 Securities Today :', 'Top Five Nifty 50 Gainers:'])

    def test_short_sales_keep_their_security_symbol(self):
        cleaned = self.downloader._clean_short_selling_data(
            pd.DataFrame({'Security Name': ['YES BANK LIMITED'], 'Security Symbol': ['YESBANK'],
                          'Trade Date': ['07-Jun-2016'], 'Quantity': [153300]}), DAY(2016, 6, 14))
        self.assertEqual(cleaned[['Symbol', 'Date', 'Qty Short Sold']].values.tolist(),
                         [['YESBANK', DAY(2016, 6, 7), 153300]])
        self.assertNotIn('Security Symbol', cleaned.columns)
        old_short_sales(DAY(2016, 6, 7)).to_parquet(self.raw / 'ss_20160614.parquet', index=False)
        self.merge('ss')
        self.assertEqual(sorted(p.name for p in self.processed.glob('*.parquet')),
                         ['KOTAKBANK.parquet', 'YESBANK.parquet'])
        self.assertEqual(pd.read_parquet(self.processed / 'YESBANK.parquet')['Qty Short Sold'].tolist(), [153300])

    def test_wdm_is_three_series_with_real_column_names(self):
        parsed = self.downloader._parse_wdm_zip(wdm_zip(DAY(2026, 10, 19)), DAY(2026, 10, 19))
        self.assertEqual(sorted(parsed['Symbol'].unique()), ['Debt_add', 'Debt_mat', 'Debt_trd_sett'])
        self.assertEqual(parsed.loc[parsed['Symbol'].eq('Debt_add'), 'Security'].tolist(), ['ICFL', 'IBHF29'])
        old_wdm_day(DAY(2023, 6, 14)).to_parquet(self.raw / 'wdm_20230614.parquet', index=False)
        self.merge('wdm')
        self.save_download('wdm', DAY(2026, 10, 19), parsed)
        self.merge('wdm')
        self.assertEqual(sorted(p.name for p in self.processed.glob('*.parquet')),
                         ['Debt_add.parquet', 'Debt_mat.parquet', 'Debt_trd_sett.parquet'])
        for symbol, header, securities in (('Debt_add', WDM_ADDED, ['ABML', 'ICFL', 'IBHF29']),
                                           ('Debt_mat', WDM_MATURED, ['PFC23', 'PGC26'])):
            stored = pd.read_parquet(self.processed / f'{symbol}.parquet')
            self.assertEqual(sorted(stored.columns), sorted(header + ['Date', 'Symbol']), symbol)
            self.assertEqual(stored['Security'].tolist(), securities)
        trades = pd.read_parquet(self.processed / 'Debt_trd_sett.parquet')
        self.assertEqual(trades['Security'].tolist(), ['CG2031', 'CG2036'])
        self.assertFalse([c for c in trades.columns if c.startswith(('Unnamed', 'Issues'))])

    def test_unexpected_issue_list_is_left_as_it_is(self):
        frame = old_wdm_day(DAY(2023, 6, 14))
        frame.loc[frame['Symbol'].str.startswith('Debt_add'), 'Unnamed: 0'] = 'XX'
        result = self.rules._normalise_wdm(frame)
        self.assertIn('Issues added on 14 June 2023', result.columns)
        self.assertEqual(result['Symbol'].value_counts().to_dict(),
                         {'Debt_add': 3, 'Debt_mat': 1, 'Debt_trd_sett': 1})

    def test_copies_of_a_day_are_stored_once(self):
        for prefix, day_frame in (('cm', lambda d: cm_day(d, 400.0)), ('ma', market_activity_day)):
            with self.subTest(prefix=prefix):
                for path in list(self.raw.iterdir()) + list(self.processed.iterdir()):
                    path.unlink()
                day_frame(DAY(2024, 1, 2)).to_parquet(self.raw / f'{prefix}_20240102.parquet', index=False)
                self.merge(prefix)
                for name in (f'{prefix}_20240103.parquet', f'{prefix}_20240103 (1).parquet',
                             f'{prefix}_20240103-DESKTOP-PC.parquet'):
                    day_frame(DAY(2024, 1, 3)).to_parquet(self.raw / name, index=False)
                output = self.merge(prefix)
                result = pd.read_parquet(next(self.processed.glob('*.parquet')))
                self.assertIn('2 raw files are extra copies of a day', output)
                rows = len(day_frame(DAY(2024, 1, 2)))
                self.assertEqual(result.groupby('Date').size().tolist(), [rows, rows])

    def test_copy_rule_never_compares_different_days(self):
        # A short-sale report lists trades dated a week earlier, so two reports can hold the
        # same symbol and date. A copy of another day in the same merge must not drop either.
        def short_sales(date, quantity):
            return pd.DataFrame({'Security Name': ['YES BANK LIMITED'], 'Symbol': ['YESBANK'],
                                 'Date': [date], 'Qty Short Sold': [quantity]})

        short_sales(DAY(2016, 6, 7), 100).to_parquet(self.raw / 'ss_20160614.parquet', index=False)
        short_sales(DAY(2016, 6, 7), 200).to_parquet(self.raw / 'ss_20160615.parquet', index=False)
        for name in ('ss_20160616.parquet', 'ss_20160616 (1).parquet'):
            short_sales(DAY(2016, 6, 9), 300).to_parquet(self.raw / name, index=False)
        self.assertIn('1 raw files are extra copies of a day', self.merge('ss'))
        result = pd.read_parquet(self.processed / 'YESBANK.parquet')
        self.assertEqual(sorted(result['Qty Short Sold']), [100, 200, 300])


class IndicesCleanerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module = load_script('OGN v2.0-download.py', 'ogn_market_data_indices')
        cls.downloader = object.__new__(module.NSEMarketDataDownloader)

    def test_cnx_era_index_names_are_kept(self):
        frame = pd.DataFrame({
            'Index Name': ['S&P CNX Nifty', 'CNX Bank', 'CNX Nifty Junior', 'NIFTY Midcap 50',
                           'CNX 500', 'S&P CNX NIFTY Sec', 'CNX IT'],
            'Index Date': '01-06-2012', 'Closing Index Value': [4841.6, 9000, 9440, 2400, 3800, 1, 2],
            'P/E': 16.36,
        })
        result = self.downloader._clean_indices_data(frame, DAY(2012, 6, 1))
        self.assertEqual(result['Symbol'].tolist(),
                         ['NIFTY', 'BANKNIFTY', 'NIFTYNEXT50', 'NIFTYMIDCAP50', 'NIFTY500'])
        self.assertEqual(set(result['Date']), {DAY(2012, 6, 1)})

    def test_pr_file_rows_keep_standard_columns(self):
        frame = pd.DataFrame({
            'MKT': ['Y', 'Y', 'N'], 'SECURITY': ['S&P CNX Nifty', 'BANK Nifty', 'ABB LTD.'],
            'OPEN_PRICE': [5086.25, 9331.85, 855.7], 'HIGH_PRICE': [5086.95, 9334.3, 858.8],
            'LOW_PRICE': [4961.05, 9093.15, 845.65], 'CLOSE_PRICE': [4970.2, 9119.05, 854.3],
            'NET_TRDVAL': [1.3e11, 0.0, 1.1e8],
        })
        result = self.downloader._clean_indices_data(frame, DAY(2010, 6, 1))
        self.assertEqual(result.columns.tolist(), ['Date', 'Symbol', 'Open', 'High', 'Low', 'Close'])
        self.assertEqual(result['Symbol'].tolist(), ['NIFTY', 'BANKNIFTY'])
        self.assertEqual(result['Close'].tolist(), [4970.2, 9119.05])


class DerivativesLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = {name: root / name for name in ('Derivatives', 'Equity', 'Indices')}
        for path in self.paths.values():
            path.mkdir()
        self.patches = [patch.object(OGN, 'DERIVATIVES_PROCESSED', self.paths['Derivatives']),
                        patch.object(OGN, 'EQUITY_PROCESSED', self.paths['Equity']),
                        patch.object(OGN, 'INDICES_PROCESSED', self.paths['Indices'])]
        for active in self.patches:
            active.start()

    def tearDown(self):
        for active in self.patches:
            active.stop()
        self.tmp.cleanup()

    def write_stock(self):
        legacy = pd.DataFrame({
            'Date': DAY(2023, 12, 29), 'Symbol': 'ABC', 'Instrument': ['FUTSTK', 'OPTSTK'],
            'Expiry': DAY(2024, 1, 25), 'Strike Price': [np.nan, 700.0], 'Option type': ['XX', 'CE'],
            'Close': [705.0, 12.0], 'Contracts': [10.0, 20.0], 'Value': [10.5, 2.0]})
        udiff = pd.DataFrame({
            'Date': DAY(2024, 7, 5), 'Symbol': 'ABC', 'Instrument': ['STF', 'STO'],
            'Expiry': DAY(2024, 7, 25), 'Strike Price': [np.nan, 720.0], 'Option type': ['nan', 'PE'],
            'Close': [725.0, 9.0], 'Contracts': [10.0, 20.0], 'Value': [1.05e6, 2.0e5],
            'UndrlygPric': 721.85, 'NewBrdLotQty': 1100.0})
        pd.concat([legacy, udiff]).to_parquet(self.paths['Derivatives'] / 'ABC.parquet', index=False)
        pd.DataFrame({'Date': [DAY(2023, 12, 29), DAY(2023, 12, 29), DAY(2024, 7, 5)], 'Symbol': 'ABC',
                      'Series': ['EQ', 'N1', 'EQ'], 'Close': [700.0, 1010.0, 721.9]}).to_parquet(
            self.paths['Equity'] / 'ABC.parquet', index=False)

    def test_legacy_and_udiff_rows_are_normalised(self):
        self.write_stock()
        for mode in string_modes():
            with self.subTest(mode=mode), mode():
                frame = OGN.load_derivatives('ABC').set_index(['Date', 'Instrument'])
                legacy, udiff = pd.Timestamp('2023-12-29'), pd.Timestamp('2024-07-05')
                self.assertEqual(frame.loc[(legacy, 'FUTSTK'), 'Underlying Price'], 700.0)
                self.assertEqual(frame.loc[(udiff, 'FUTSTK'), 'Underlying Price'], 721.85)
                self.assertTrue(np.isnan(frame.loc[(legacy, 'OPTSTK'), 'Lot Size']))
                self.assertEqual(frame.loc[(udiff, 'OPTSTK'), 'Lot Size'], 1100.0)
                self.assertEqual(frame.loc[(legacy, 'FUTSTK'), 'Value'], 1_050_000.0)
                self.assertEqual(frame.loc[(udiff, 'FUTSTK'), 'Value'], 1.05e6)
                self.assertEqual(sorted(frame.index.get_level_values('Instrument').unique()),
                                 ['FUTSTK', 'OPTSTK'])

    def test_futures_and_options_loaders_span_both_layouts(self):
        self.write_stock()
        self.assertEqual(len(OGN.load_futures('ABC')), 2)
        self.assertEqual(len(OGN.load_futures('ABC', instrument='FUTSTK')), 2)
        self.assertEqual(len(OGN.load_options('ABC')), 2)
        monthly = OGN.load_monthly_options('ABC', start='2024-01-01')
        self.assertEqual(monthly['Option type'].tolist(), ['PE'])

    def test_index_derivatives_use_stored_index_close(self):
        pd.DataFrame({'Date': [DAY(2012, 6, 1)], 'Symbol': 'NIFTY', 'Close': [4841.6]}).to_parquet(
            self.paths['Indices'] / 'NIFTY.parquet', index=False)
        pd.DataFrame({'Date': [DAY(2012, 6, 1)], 'Symbol': 'MINIFTY', 'Instrument': 'FUTIDX',
                      'Expiry': DAY(2012, 6, 28), 'Close': [4850.0], 'Value': [1.0]}).to_parquet(
            self.paths['Derivatives'] / 'MINIFTY.parquet', index=False)
        self.assertEqual(OGN.load_derivatives('MINIFTY')['Underlying Price'].tolist(), [4841.6])

    def test_missing_cash_data_leaves_spot_blank(self):
        pd.DataFrame({'Date': [DAY(2022, 6, 1)], 'Symbol': 'FINNIFTY', 'Instrument': 'OPTIDX',
                      'Expiry': DAY(2022, 6, 28), 'Close': [10.0], 'Value': [1.0]}).to_parquet(
            self.paths['Derivatives'] / 'FINNIFTY.parquet', index=False)
        self.assertTrue(OGN.load_derivatives('FINNIFTY')['Underlying Price'].isna().all())

    def test_nse_reference_dates_fix_derivatives_and_keep_equity_dates(self):
        legacy = pd.DataFrame({'Date': [DAY(2024, 7, 5)], 'Symbol': 'ABB', 'Instrument': 'OPTSTK',
                               'Expiry': ['2024-07-25'], 'Strike Price': [7000.0], 'Option type': 'CE',
                               'Close': [10.0], 'Value': [1.0]})
        udiff = pd.DataFrame({
            'Date': [DAY(2024, 1, 8), DAY(2024, 8, 13), DAY(2026, 6, 11)],  # two stored day-first
            'BizDt': ['2024-08-01', '2024-08-13', '2026-11-06'], 'Symbol': 'ABB', 'Instrument': 'STO',
            'Expiry': ['2024-08-29', '2024-08-29', '2026-07-11'],
            'FininstrmActlXpryDt': ['2024-08-29', '2024-08-29', '2026-11-07'], 'Strike Price': 7000.0,
            'Option type': 'CE', 'Close': [11.0, 12.0, 13.0], 'Value': 1.0,
            'UndrlygPric': [np.nan, 7100.0, 7200.0]})
        pd.concat([legacy, udiff]).to_parquet(self.paths['Derivatives'] / 'ABB.parquet', index=False)
        pd.DataFrame({'Date': [DAY(2024, 1, 8), DAY(2024, 7, 5), DAY(2024, 8, 1)], 'Symbol': 'ABB',
                      'Series': 'EQ', 'Close': [6000.0, 7000.0, 7050.0]}).to_parquet(
            self.paths['Equity'] / 'ABB.parquet', index=False)
        for mode in string_modes():
            with self.subTest(mode=mode), mode():
                frame = OGN.load_derivatives('ABB')
                self.assertEqual(frame['Date'].dt.strftime('%Y-%m-%d').tolist(),
                                 ['2024-07-05', '2024-08-01', '2024-08-13', '2026-11-06'])
                self.assertEqual(frame['Expiry'].dt.strftime('%Y-%m-%d').tolist(),
                                 ['2024-07-25', '2024-08-29', '2024-08-29', '2026-11-07'])
                self.assertEqual(frame.index.tolist(), [0, 1, 2, 3])
                # A UDiFF row without UndrlygPric takes the cash close of its true date, not 8 Jan's.
                self.assertEqual(frame['Underlying Price'].tolist(), [7000.0, 7050.0, 7100.0, 7200.0])
                self.assertEqual(OGN.load_equity('ABB')['Date'].dt.strftime('%Y-%m-%d').tolist(),
                                 ['2024-01-08', '2024-07-05', '2024-08-01'])

    def test_corrected_dates_prefer_valid_nse_dates_in_any_case(self):
        frame = pd.DataFrame({'date': ['2024-01-08', '2024-07-05', '2024-01-09'],
                              'BIZDT': ['2024-08-01', '', 'not a date']})
        self.assertEqual(OGN.corrected_dates(frame, 'date').dt.strftime('%Y-%m-%d').tolist(),
                         ['2024-08-01', '2024-07-05', '2024-01-09'])
        equity = pd.DataFrame({'Date': [DAY(2024, 1, 8)], 'Close': [1.0]})
        self.assertEqual(OGN.corrected_dates(equity).tolist(), [pd.Timestamp('2024-01-08')])


class LatestRowsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, frame, name='rows.parquet', index=False, **options):
        path = self.root / name
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=index), path, **options)
        return path

    def test_latest_rows_follow_date_with_stable_ties_and_undated_rows_oldest(self):
        dates = [DAY(2024, 1, 3), DAY(2024, 1, 1), DAY(2024, 1, 2), DAY(2024, 1, 3), None, DAY(2024, 1, 2)]
        for label, values in [('date32', dates), ('ISO text', [day and day.isoformat() for day in dates])]:
            with self.subTest(label):
                path = self.write(pd.DataFrame({'Value': range(6), 'date': values}), row_group_size=2)
                latest, total, order = OGN.latest_parquet_rows(path, 3)
                self.assertEqual((total, order), (6, 'date'))
                self.assertEqual(latest.index.tolist(), [5, 0, 3])
                self.assertEqual(latest['Value'].tolist(), [5, 0, 3])
                self.assertEqual(latest.attrs['corrected_dates'], {})
                self.assertEqual(OGN.latest_parquet_rows(path, 50)[0].index.tolist(), [4, 1, 2, 5, 0, 3])

    def test_latest_rows_take_nse_reference_dates_and_report_corrections(self):
        frame = pd.DataFrame({
            'Date': [DAY(2024, 7, 5), DAY(2024, 1, 8), DAY(2024, 8, 13), DAY(2026, 6, 11)],
            'BizDt': [None, '2024-08-01', '2024-08-13', '2026-11-06'],
            'Expiry': ['2024-07-25', '2024-08-29', '2024-08-29', '2026-07-11'],
            'FininstrmActlXpryDt': [None, '2024-08-29', '2024-08-29', '2026-11-07'],
            'Close': [10.0, 11.0, 12.0, 13.0]})
        latest, total, order = OGN.latest_parquet_rows(self.write(frame, row_group_size=2), 3)
        self.assertEqual((total, order, latest.index.tolist()), (4, 'Date', [1, 2, 3]))
        self.assertEqual(latest['Date'].dt.strftime('%Y-%m-%d').tolist(), ['2024-08-01', '2024-08-13', '2026-11-06'])
        self.assertEqual(latest['Expiry'].dt.strftime('%Y-%m-%d').tolist(), ['2024-08-29', '2024-08-29', '2026-11-07'])
        self.assertEqual(latest.attrs['corrected_dates'],
                         {'Date': ('BizDt', 2), 'Expiry': ('FininstrmActlXpryDt', 1)})
        raw = self.write(pd.DataFrame({'BizDt': ['2024-08-13', '2024-08-01', None], 'Close': [1.0, 2.0, 3.0]}),
                         'raw.parquet')
        latest, _, order = OGN.latest_parquet_rows(raw, 2)
        self.assertEqual((order, latest.index.tolist()), ('BizDt', [1, 0]))

    def test_windows_take_every_row_on_their_trading_days(self):
        frame = pd.DataFrame({
            'Date': [DAY(2026, 1, 30), DAY(2026, 2, 2), DAY(2026, 1, 30), DAY(2026, 3, 2), DAY(2026, 2, 2),
                     DAY(2026, 1, 29)],
            'BizDt': [None, None, None, '2026-02-03', None, None],  # stored day-first: really 3 Feb
            'Strike Price': [100.0, 100.0, 110.0, 120.0, 110.0, 100.0]})
        path = self.write(frame, row_group_size=2)
        window = OGN.parse_report_window
        latest, total, order = OGN.latest_parquet_rows(path, window=window('2d'))
        self.assertEqual((total, order, latest.index.tolist()), (6, 'Date', [1, 4, 3]))
        self.assertEqual(latest['Date'].dt.strftime('%Y-%m-%d').tolist(), ['2026-02-02', '2026-02-02', '2026-02-03'])
        self.assertEqual(latest.attrs['corrected_dates'], {'Date': ('BizDt', 1)})
        self.assertEqual(OGN.latest_parquet_rows(path, window=window('3d-1d'))[0].index.tolist(), [0, 2, 1, 4])
        self.assertEqual(OGN.latest_parquet_rows(path, window=window('Jan2026'))[0].index.tolist(), [5, 0, 2])
        self.assertTrue(OGN.latest_parquet_rows(path, window=window('Mar2026'))[0].empty)
        undated = self.write(pd.DataFrame({'Close': [1.0, 2.0]}), 'undated.parquet')
        with self.assertRaisesRegex(ValueError, 'no usable Date column; give a row count instead of 2d'):
            OGN.latest_parquet_rows(undated, window=window('2d'))

    def test_only_row_groups_holding_the_latest_rows_are_read(self):
        frame = pd.DataFrame({'Date': pd.date_range('2024-01-01', periods=6).date, 'Value': range(6)})
        path = self.write(frame, row_group_size=2)
        read = pq.ParquetFile.read_row_groups
        with patch.object(pq.ParquetFile, 'read_row_groups', autospec=True, side_effect=read) as spy:
            latest, _, _ = OGN.latest_parquet_rows(path, 2)
        self.assertEqual(spy.call_args.args[1], [2])
        self.assertEqual((latest.index.tolist(), latest['Value'].tolist()), ([4, 5], [4, 5]))

    def test_files_without_usable_dates_keep_file_order(self):
        path = self.write(pd.DataFrame({'Symbol': list('ABCDE'), 'Close': [1.0, 2, 3, 4, 5]}),
                          row_group_size=2)
        latest, total, order = OGN.latest_parquet_rows(path, 2)
        self.assertEqual((total, order, latest.index.tolist(), latest['Symbol'].tolist()),
                         (5, None, [3, 4], ['D', 'E']))
        self.assertEqual(len(OGN.latest_parquet_rows(path, 10)[0]), 5)
        unparseable = self.write(pd.DataFrame({'Date': ['n/a', 'unknown', '?'], 'Value': [1, 2, 3]}),
                                 'unparseable.parquet')
        latest, _, order = OGN.latest_parquet_rows(unparseable, 2)
        self.assertEqual((order, latest['Value'].tolist()), (None, [2, 3]))
        empty = self.write(pd.DataFrame({'Date': pd.Series([], dtype='datetime64[ns]'),
                                         'Close': pd.Series([], dtype=float)}), 'empty.parquet')
        latest, total, _ = OGN.latest_parquet_rows(empty, 3)
        self.assertEqual((total, len(latest), latest.columns.tolist()), (0, 0, ['Date', 'Close']))

    def test_a_stored_date_index_orders_rows_and_becomes_a_column(self):
        frame = pd.DataFrame({'Close': [3.0, 1.0, 2.0]}, index=pd.DatetimeIndex(
            ['2024-01-03', '2024-01-01', '2024-01-02'], name='Date'))
        latest, _, order = OGN.latest_parquet_rows(self.write(frame, index=True), 2)
        self.assertEqual(order, 'Date')
        self.assertEqual(latest.columns.tolist(), ['Date', 'Close'])
        self.assertEqual((latest.index.tolist(), latest['Close'].tolist()), ([2, 0], [2.0, 3.0]))

    def test_rejects_missing_paths_folders_other_files_and_bad_counts(self):
        with self.assertRaises(FileNotFoundError):
            OGN.latest_parquet_rows(self.root / 'missing.parquet')
        with self.assertRaises(IsADirectoryError):
            OGN.latest_parquet_rows(self.root)
        text = self.root / 'notes.parquet'
        text.write_text('not a parquet file')
        with self.assertRaises(ValueError):
            OGN.latest_parquet_rows(text)
        path = self.write(pd.DataFrame({'Close': [1.0]}))
        for rows in (0, -1):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, 'positive'):
                OGN.latest_parquet_rows(path, rows)


class RepairTests(unittest.TestCase):
    FOLDERS = {'EQUITY': 'Equity', 'PRICEBAND': 'PriceBand', 'DELIVERY': 'DeliveryPositions',
               'MARKETACTIVITY': 'MarketActivity', 'SHORTSELLING': 'ShortSelling', 'WDM': 'WDM',
               'INDICES': 'Indices'}

    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_repairs')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.record = self.root / '.migrations.json'
        self.patches = [patch.object(self.module, 'MIGRATIONS_FILE', self.record)]
        for constant, folder in self.FOLDERS.items():
            for kind in ('Raw', 'Processed'):
                path = self.root / folder / kind
                path.mkdir(parents=True)
                self.patches.append(patch.object(self.module, f'{constant}_{kind.upper()}', path))
        for active in self.patches:
            active.start()
        self.downloader = object.__new__(self.module.NSEMarketDataDownloader)

    def tearDown(self):
        for active in self.patches:
            active.stop()
        self.tmp.cleanup()

    def migrate(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.downloader._migrate_data_store()
        return output.getvalue()

    def merge(self, raw, prefix, processed):
        with contextlib.redirect_stdout(io.StringIO()):
            self.downloader.merge_raw_to_processed(raw, prefix, processed, prefix)

    def old_equity_store(self):
        """Raw days keep both series; the old merge left one row per date and symbol."""
        raw, processed = self.module.EQUITY_RAW, self.module.EQUITY_PROCESSED
        days = [DAY(2024, 1, 2), DAY(2024, 1, 3)]
        for day in days:
            pd.DataFrame({'Date': day, 'Symbol': 'PFC', 'Series': ['EQ', 'N1'],
                          'Close': [400.0, 1010.0]}).to_parquet(raw / f'cm_{day:%Y%m%d}.parquet', index=False)
        (raw / '.merged_cm.txt').write_text('\n'.join(f'cm_{day:%Y%m%d}.parquet' for day in days))
        pd.DataFrame({'Date': days, 'Symbol': 'PFC', 'Series': 'N1', 'Close': 1010.0}).to_parquet(
            processed / 'PFC.parquet', index=False)
        return raw, processed, days

    def test_fresh_install_has_nothing_to_repair(self):
        self.assertEqual(self.migrate(), '')
        self.assertEqual(json.loads(self.record.read_text()),
                         ['rebuild-collapsed-rows', 'rebuild-report-layouts',
                          'redownload-incomplete-indices'])
        self.assertEqual([path for path in self.root.rglob('*') if path.is_file()], [self.record])

    def test_collapsed_rows_are_rebuilt_from_raw(self):
        raw, processed, days = self.old_equity_store()
        ma_raw, ma_processed = self.module.MARKETACTIVITY_RAW, self.module.MARKETACTIVITY_PROCESSED
        market_activity_day(days[0]).to_parquet(ma_raw / 'ma_20240102.parquet', index=False)
        (ma_raw / '.merged_ma.txt').write_text('ma_20240102.parquet')
        market_activity_day(days[0]).tail(1).to_parquet(ma_processed / 'MARKET.parquet', index=False)
        (ma_raw / '.retry').mkdir()
        market_activity_day(days[0]).tail(1).to_parquet(ma_raw / '.retry' / 'MARKET.parquet', index=False)
        self.assertIn('rebuilding 1 processed files', self.migrate())
        self.merge(raw, 'cm', processed)
        self.merge(ma_raw, 'ma', ma_processed)
        equity = pd.read_parquet(processed / 'PFC.parquet')
        self.assertEqual(sorted(zip(equity['Date'], equity['Series'])),
                         [(day, series) for day in days for series in ('EQ', 'N1')])
        self.assertEqual(len(pd.read_parquet(ma_processed / 'MARKET.parquet')), 5)

    def test_store_with_missing_raw_files_is_left_as_is(self):
        raw, processed, _ = self.old_equity_store()
        (raw / 'cm_20240103.parquet').unlink()
        before = (processed / 'PFC.parquet').read_bytes()
        self.assertIn('1 merged raw files are missing or unreadable', self.migrate())
        self.assertEqual((processed / 'PFC.parquet').read_bytes(), before)
        self.assertTrue((raw / '.merged_cm.txt').exists())

    def test_interrupted_rebuild_resumes(self):
        raw, processed, days = self.old_equity_store()
        (processed / 'PFC.parquet').unlink()
        self.migrate()
        self.assertFalse((raw / '.merged_cm.txt').exists())
        self.merge(raw, 'cm', processed)
        self.assertEqual(len(pd.read_parquet(processed / 'PFC.parquet')), 2 * len(days))

    def test_repairs_run_only_once(self):
        self.migrate()
        raw, processed, _ = self.old_equity_store()
        before = (processed / 'PFC.parquet').read_bytes()
        self.assertEqual(self.migrate(), '')
        self.assertEqual((processed / 'PFC.parquet').read_bytes(), before)

    def test_failed_repair_resumes_on_next_run(self):
        raw, processed, _ = self.old_equity_store()
        unlink = Path.unlink

        def locked(path, *args, **kwargs):
            if path.name == 'PFC.parquet':
                raise PermissionError('file is in use')
            return unlink(path, *args, **kwargs)

        with patch.object(Path, 'unlink', locked):
            self.assertIn('resumes on the next run', self.migrate())
        self.assertEqual(json.loads(self.record.read_text()),
                         ['rebuild-report-layouts', 'redownload-incomplete-indices'])
        self.assertTrue((raw / '.merged_cm.txt').exists())
        self.migrate()
        self.assertFalse((processed / 'PFC.parquet').exists())
        self.assertFalse((raw / '.merged_cm.txt').exists())
        self.assertEqual(len(json.loads(self.record.read_text())), 3)

    def test_index_days_without_nifty_are_downloaded_again(self):
        raw, processed = self.module.INDICES_RAW, self.module.INDICES_PROCESSED
        pd.DataFrame().to_parquet(raw / 'idx_20100601.parquet')
        pd.DataFrame({'Date': [DAY(2014, 6, 2)], 'Symbol': ['NIFTY500'], 'Close': [5000.0]}).to_parquet(
            raw / 'idx_20140602.parquet', index=False)
        pd.DataFrame({'Date': [DAY(2016, 6, 1)] * 2, 'Symbol': ['NIFTY', 'NIFTY500'],
                      'Close': [8179.95, 6900.0]}).to_parquet(raw / 'idx_20160601.parquet', index=False)
        names = ['idx_20100601.parquet', 'idx_20140602.parquet', 'idx_20160601.parquet']
        (raw / '.merged_idx.txt').write_text('\n'.join(names))
        pd.DataFrame({'Date': [DAY(2014, 6, 2)], 'Symbol': ['NIFTY500'], 'Close': [5000.0]}).to_parquet(
            processed / 'NIFTY500.parquet', index=False)
        before = (processed / 'NIFTY500.parquet').read_bytes()
        self.assertIn('re-downloading 2 days', self.migrate())
        self.assertEqual(sorted(path.name for path in raw.glob('*.parquet')), ['idx_20160601.parquet'])
        self.assertEqual((raw / '.merged_idx.txt').read_text().split(), ['idx_20160601.parquet'])
        self.assertEqual((processed / 'NIFTY500.parquet').read_bytes(), before)

    def test_dated_layouts_are_rebuilt_from_raw(self):
        # 'rebuild-normalised-reports' is the earlier id of this repair; stores that ran it rebuild again.
        self.record.write_text(json.dumps(['rebuild-collapsed-rows', 'rebuild-normalised-reports',
                                           'redownload-incomplete-indices']))
        stores = {
            'ma': (self.module.MARKETACTIVITY_RAW, self.module.MARKETACTIVITY_PROCESSED,
                   dated_market_activity(DAY(2024, 1, 2)), 'MARKET.parquet'),
            'ss': (self.module.SHORTSELLING_RAW, self.module.SHORTSELLING_PROCESSED,
                   old_short_sales(DAY(2016, 6, 7)), 'UNKNOWN.parquet'),
            'wdm': (self.module.WDM_RAW, self.module.WDM_PROCESSED,
                    old_wdm_day(DAY(2023, 6, 14)), 'Debt_add20230614.parquet'),
        }
        for prefix, (raw, processed, frame, stored_name) in stores.items():
            frame.to_parquet(raw / f'{prefix}_20240102.parquet', index=False)
            (raw / f'.merged_{prefix}.txt').write_text(f'{prefix}_20240102.parquet')
            frame.to_parquet(processed / stored_name, index=False)
        self.assertEqual(self.migrate().count('One-time repair: rebuilding 1 processed files'), 3)
        for prefix, (raw, processed, _, _) in stores.items():
            self.merge(raw, prefix, processed)
        self.assertEqual(pd.read_parquet(self.module.MARKETACTIVITY_PROCESSED / 'MARKET.parquet').columns.tolist(),
                         ['Unnamed: 0', 'Details', 'Symbol', 'Date'])
        self.assertEqual(sorted(p.name for p in self.module.SHORTSELLING_PROCESSED.glob('*.parquet')),
                         ['KOTAKBANK.parquet', 'YESBANK.parquet'])
        self.assertEqual(sorted(p.name for p in self.module.WDM_PROCESSED.glob('*.parquet')),
                         ['Debt_add.parquet', 'Debt_mat.parquet', 'Debt_trd_sett.parquet'])


class CleanupTests(unittest.TestCase):
    def test_cleanup_applies_the_merge_rules(self):
        cleanup = load_script('parquet_cleanup.py', 'ogn_market_data_cleanup_rules')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            activity = root / 'MarketActivity' / 'Processed'
            derivatives = root / 'Derivatives' / 'Processed'
            activity.mkdir(parents=True)
            derivatives.mkdir(parents=True)
            lines = market_activity_day(DAY(2024, 1, 2))
            pd.concat([lines, lines.tail(1)]).to_parquet(activity / 'MARKET.parquet', index=False)
            pd.concat([legacy_day(DAY(2024, 3, 15)), udiff_day(DAY(2024, 3, 15))]).to_parquet(
                derivatives / 'NIFTY.parquet', index=False)
            with patch.object(cleanup, 'DATA_ROOT', root):
                cleanup.cleanup_duplicates()
            self.assertEqual(len(pd.read_parquet(activity / 'MARKET.parquet')), 5)
            self.assertEqual(sorted(pd.read_parquet(derivatives / 'NIFTY.parquet')['Instrument']), ['IDF', 'IDO'])


class PathTests(unittest.TestCase):
    def test_data_roots_point_to_the_fixed_data_folder(self):
        expected = Path(r'C:\OGN-OneDrive\OneDrive\Github projects\OGN') / 'MarketData_Parquet'
        self.assertEqual(OGN.DATA_ROOT, expected)
        self.assertEqual(load_script('OGN v2.0-download.py', 'ogn_market_data_paths').DATA_ROOT, expected)
        self.assertEqual(load_script('parquet_cleanup.py', 'ogn_market_data_cleanup').DATA_ROOT, expected)

    def test_downloader_stops_when_the_data_folder_is_missing(self):
        module = load_script('OGN v2.0-download.py', 'ogn_market_data_missing_root')
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'MarketData_Parquet'
            for mode in ([], ['--japan-only'], ['--schiller-only'], ['--india-schiller-only']):
                with self.subTest(mode=mode):
                    output = io.StringIO()
                    with patch.object(module, 'DATA_ROOT', missing), \
                            patch.object(module.sys, 'argv', ['OGN v2.0-download.py', *mode]), \
                            patch.multiple(module.NSEMarketDataDownloader, _init_session=DEFAULT,
                                           run_incremental_update=DEFAULT, update_japan_series=DEFAULT,
                                           update_schiller_series=DEFAULT,
                                           update_india_schiller_series=DEFAULT) as calls, \
                            patch.object(Path, 'mkdir') as mkdir, \
                            contextlib.redirect_stdout(output), \
                            self.assertRaises(SystemExit) as stopped:
                        module.main()
                    self.assertEqual(stopped.exception.code, 1)
                    self.assertIn(f'Error: Data folder not found: {missing}', output.getvalue())
                    self.assertEqual([name for name, call in calls.items() if call.called], [])
                    mkdir.assert_not_called()
            self.assertFalse(missing.exists())

    def test_downloader_reports_the_data_folder_it_uses(self):
        module = load_script('OGN v2.0-download.py', 'ogn_market_data_existing_root')
        with tempfile.TemporaryDirectory() as tmp:
            output = io.StringIO()
            with patch.object(module, 'DATA_ROOT', Path(tmp)), \
                    patch.object(module.sys, 'argv', ['OGN v2.0-download.py']), \
                    patch.multiple(module.NSEMarketDataDownloader, _init_session=DEFAULT,
                                   run_incremental_update=DEFAULT) as calls, \
                    patch.object(Path, 'mkdir') as mkdir, \
                    contextlib.redirect_stdout(output):
                module.main()
            self.assertIn(f'Data folder: {Path(tmp)}', output.getvalue())
            calls['run_incremental_update'].assert_called_once()
            self.assertTrue(mkdir.called)

    def test_scripts_have_no_working_directory_relative_paths(self):
        literal = re.compile(r"""r?(['"])\.[/\\][^'"\n]*\1""")
        offenders = []
        for path in sorted([*HERE.glob('*.py'), *(HERE / 'downloaded code').glob('*.py')]):
            for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                if literal.search(line) and not line.lstrip().startswith('#'):
                    offenders.append(f'{path.name}:{number}')
        self.assertEqual(offenders, [])


class MarketRegimePillarTests(unittest.TestCase):
    """Parsers, publication rules and stores of the market-regime pillar sources."""

    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_pillars')
        cls.rules = cls.module.NSEMarketDataDownloader

    def setUp(self):
        self.downloader = object.__new__(self.rules)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_participant_oi_reads_both_header_eras_and_skips_a_misdated_file(self):
        recent = ('""Participant wise Open Interest (no. of contracts) in Equity Derivatives as on '
                  'Dec 10, 2026"",,,\n'
                  'Client Type,Future Index Long,Future Stock Short       ,Total Long Contracts      \n'
                  'Client,160062,264701,13280419\nDII,44254,4538140,5000\nFII,1,2,3\nPro,4,5,6\nTOTAL,7,8,9\n')
        older = ('"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on '
                 'January 02, 2012",,,,\n'
                 'CLIENT_TYPE,Future Index Long,Future Stock Short,Total Long Contracts,\n'
                 'Client,257881,208232,1722728,\nFII ,55396,28800,232886,\nPRO,1,2,3,\n'
                 'Note: figures are provisional,,,,\n')
        frame = self.downloader._parse_participant_oi(recent.encode(), DAY(2026, 12, 10))
        self.assertEqual(frame['Symbol'].tolist(), ['Client', 'DII', 'FII', 'Pro', 'TOTAL'])
        self.assertEqual(frame.columns.tolist(), ['Date', 'Symbol', 'Future Index Long',
                                                  'Future Stock Short', 'Total Long Contracts'])
        self.assertEqual(frame.loc[1, 'Future Stock Short'], 4538140)
        self.assertEqual(set(frame['Date']), {DAY(2026, 12, 10)})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            frame = self.downloader._parse_participant_oi(older.encode(), DAY(2012, 1, 2))
        self.assertEqual(frame['Symbol'].tolist(), ['Client', 'FII', 'Pro'])
        self.assertIn('Note: figures are provisional', output.getvalue())
        self.assertEqual(frame.columns[-1], 'Total Long Contracts')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(self.downloader._parse_participant_oi(recent.encode(), DAY(2026, 12, 11)))

    def test_gift_nifty_keeps_nifty_futures_and_awaits_the_full_day_file(self):
        bhavcopy = ('CONTRACT_D,PREVIOUS_S,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRIC,SETTLEMENT,'
                    'NET_CHANGE,OI_NO_CON,TRADED_QUA,TRD_NO_CON,TRADED_VAL\n'
                    'FUTIDXBANKNIFTY29-DEC-2026,64991,0,0,0,,64365,-.96,,0,0,0\n'
                    'FUTIDXNIFTY29-DEC-2026,26092,26139.5,26182.5,25962.5,26057,26057,-.13,,57444,57444,2994015923\n'
                    'FUTIDXNIFTY25-JAN-2027,26168.5,0,0,0,,26133.5,-.13,,0,0,0\n'
                    'FUTIDXNIFTYIT29-DEC-2026,33549,0,0,0,,33396,-.45,,0,0,0\n').encode()
        rows = self.downloader._parse_gift_nifty(bhavcopy, DAY(2026, 12, 1), 'GIFTNIFTY')
        self.assertEqual(rows['Expiry'].tolist(), [DAY(2026, 12, 29), DAY(2027, 1, 25)])
        self.assertEqual(rows['Close'].iloc[0], 26057.0)
        self.assertTrue(np.isnan(rows['Close'].iloc[1]))

        def published(full, session1):
            return lambda url, referer=None: full if '/G_T1_' in url else session1
        today = datetime.date.today()
        recent, older = today - datetime.timedelta(days=1), today - datetime.timedelta(days=10)
        with patch.object(self.downloader, '_download_file', side_effect=published(None, bhavcopy)):
            with self.assertRaisesRegex(self.module.DownloadFailedError, 'not published yet'):
                self.downloader.download_gift_nifty(recent)
            self.assertEqual(set(self.downloader.download_gift_nifty(older)['Symbol']), {'GIFTNIFTY_S1'})
        with patch.object(self.downloader, '_download_file', side_effect=published(bhavcopy, bhavcopy)):
            both = self.downloader.download_gift_nifty(recent)
        self.assertEqual(both['Symbol'].value_counts().to_dict(), {'GIFTNIFTY': 2, 'GIFTNIFTY_S1': 2})
        with patch.object(self.downloader, '_download_file', return_value=None):
            self.assertIsNone(self.downloader.download_gift_nifty(recent))

    def test_dalalos_rows_give_six_series_and_leave_out_bad_days(self):
        def row(date, fii, dii, source='nse'):
            return {'trade_date': date, 'segment': 'cash', 'source': source,
                    **dict(zip(('fii_buy', 'fii_sell', 'fii_net'), fii)),
                    **dict(zip(('dii_buy', 'dii_sell', 'dii_net'), dii))}
        rows = [row('2006-04-04', (2061.4, 1964.99, 96.41), (None, None, None), 'moneycontrol'),
                row('2007-05-28', (3.0, 1.0, 2.0), (1077.57, 1002.83, 46.94), 'moneycontrol'),
                row('2026-12-11', (13120.61, 13565.06, -444.45), (15314.1, 14041.78, 1272.32))]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            frame = self.rules._parse_fii_dii(rows)
        self.assertEqual(frame.groupby('Symbol').size().to_dict(),
                         {'FIIBUY': 3, 'FIISELL': 3, 'FIINET': 3, 'DIIBUY': 1, 'DIISELL': 1, 'DIINET': 1})
        latest = frame[frame['Date'] == pd.Timestamp('2026-12-11')]
        self.assertEqual(dict(zip(latest['Symbol'], latest['Value']))['FIINET'], -444.45)
        self.assertEqual(set(latest['Source']), {'DalalOS (NSE)'})
        self.assertEqual(set(frame.loc[frame['Date'] < pd.Timestamp('2026-01-01'), 'Source']),
                         {'DalalOS (Moneycontrol)'})
        self.assertIn('2007-05-28 DII: net 46.94 is not buy 1,077.57 minus sell 1,002.83',
                      output.getvalue())
        with self.assertRaisesRegex(self.module.DownloadFailedError, 'Unexpected DalalOS'):
            self.rules._parse_fii_dii([{'trade_date': '2026-12-11', 'fiiBuy': 1.0}])

    def test_fii_dii_windows_grow_the_stored_stretch_without_gaps(self):
        module, one_day = self.module, datetime.timedelta(days=1)
        saturday = datetime.datetime(2026, 12, 12, 14, 30, tzinfo=module.IST)

        def stored(first, last, source='DalalOS (NSE)'):
            frame = self.rules._macro_normalize(pd.DataFrame(
                {'Date': pd.bdate_range(first, last), 'Value': 1.0, 'Source': source}))
            return {symbol: frame for symbol in module.FIIDII_SYMBOLS}

        windows = self.rules._fii_dii_windows({}, saturday)
        self.assertEqual(len(windows), 21)
        self.assertEqual(windows[0], (DAY(2025, 12, 12), DAY(2026, 12, 12)))
        self.assertEqual(windows[-1][0], module.FIIDII_HISTORY_START)
        self.assertTrue(all(older[1] == newer[0] - one_day for newer, older in zip(windows, windows[1:])))
        self.assertEqual(max((end - start).days + 1 for start, end in windows), 366)
        # Newer days first, from the overlap, then older days newest first.
        windows = self.rules._fii_dii_windows(stored('2020-01-01', '2026-12-10'), saturday)
        self.assertEqual(windows[:2], [(DAY(2026, 11, 30), DAY(2026, 12, 12)),
                                       (DAY(2018, 12, 31), DAY(2019, 12, 31))])
        self.assertEqual(windows[-1][0], module.FIIDII_HISTORY_START)
        # Friday's release is held: nothing to fetch on Saturday, or before Monday's release.
        # A history lacking only its first days DalalOS cannot give is complete too.
        complete = stored('2006-04-06', '2026-12-11')
        self.assertEqual(self.rules._fii_dii_windows(complete, saturday), [])
        monday = datetime.datetime(2026, 12, 14, 20, 0, tzinfo=module.IST)
        self.assertEqual(self.rules._fii_dii_windows(complete, monday), [])
        self.assertEqual(self.rules._fii_dii_windows(complete, monday.replace(hour=21)),
                         [(DAY(2026, 12, 1), DAY(2026, 12, 14))])
        # Rows the NSE latest-day download stored are not DalalOS history.
        self.assertEqual(len(self.rules._fii_dii_windows(stored('2026-12-01', '2026-12-11', 'NSE'), saturday)), 21)
        # One DII file rebuilt only back to 2021 (a stopped rebuild): its older days keep coming.
        partial = dict(complete, DIIBUY=stored('2021-11-17', '2026-12-11')['DIIBUY'])
        windows = self.rules._fii_dii_windows(partial, saturday)
        self.assertEqual((windows[0], windows[-1][0]),
                         ((DAY(2020, 11, 16), DAY(2021, 11, 16)), module.FIIDII_DII_START))

    def test_fii_dii_spends_no_credit_on_an_nse_holiday(self):
        module, calls = self.module, []
        frame = self.rules._macro_normalize(pd.DataFrame(
            {'Date': pd.bdate_range('2006-04-04', '2026-12-24'), 'Value': 1.0, 'Source': 'DalalOS (NSE)'}))
        through_thursday = {symbol: frame for symbol in module.FIIDII_SYMBOLS}
        christmas = DAY(2026, 12, 25)  # a Friday
        saturday = datetime.datetime(2026, 12, 26, 9, 0, tzinfo=module.IST)
        self.assertEqual(len(self.rules._fii_dii_windows(through_thursday, saturday)), 1)
        self.assertEqual(self.rules._fii_dii_windows(through_thursday, saturday, {christmas}), [])
        monday = datetime.datetime(2026, 12, 28, 21, 0, tzinfo=module.IST)
        self.assertEqual(self.rules._fii_dii_windows(through_thursday, monday, {christmas}),
                         [(DAY(2026, 12, 14), DAY(2026, 12, 28))])

        # A run reads the capital-market (CM) rows of the stored NSE holiday calendar.
        due = self.rules._fii_dii_due_day(datetime.datetime.now(module.IST))
        before = self.rules._fii_dii_due_day(datetime.datetime.now(module.IST), {due})
        start, calendar = before - datetime.timedelta(days=30), self.root / 'Calendar'
        calendar.mkdir()

        def holiday_on_due(segment):
            pd.DataFrame({'Date': [due], 'Symbol': [segment], 'Description': 'Test', 'Weekday': ''}
                         ).to_parquet(calendar / module.NSE_HOLIDAYS_FILE, index=False)

        def fetch(first, last, key):
            calls.append((first, last))
            return [], 1
        with patch.object(module, 'MACRO_PROCESSED', self.root), \
                patch.object(module, 'CALENDAR_PROCESSED', calendar), \
                patch.object(module, 'FIIDII_HISTORY_START', start), \
                patch.object(self.downloader, 'download_fii_dii_window', side_effect=fetch), \
                patch.dict(os.environ, {'DALALOS_API_KEY': 'isk_live_test'}), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            for symbol in module.FIIDII_SYMBOLS:
                self.downloader._macro_write(symbol, pd.DataFrame(
                    {'Date': pd.bdate_range(start, before), 'Value': 1.0, 'Source': 'DalalOS (NSE)'}), None)
            holiday_on_due('CM')
            self.downloader.update_fii_dii_activity()
            self.assertEqual(calls, [])
            self.assertIn('no DalalOS call made (0 credits)', output.getvalue())
            holiday_on_due('FO')
            self.downloader.update_fii_dii_activity()
            self.assertEqual(len(calls), 1)

    def test_fii_dii_waits_before_asking_again_for_a_day_dalalos_has_not_posted(self):
        module, calls = self.module, []
        due = self.rules._fii_dii_due_day(datetime.datetime.now(module.IST))
        start = due - datetime.timedelta(days=30)

        def fetch(first, last, key):
            calls.append(first)
            return [], 1  # DalalOS has not posted the newest trading day yet
        with patch.object(module, 'MACRO_PROCESSED', self.root), \
                patch.object(module, 'CALENDAR_PROCESSED', self.root / 'Calendar'), \
                patch.object(module, 'FIIDII_HISTORY_START', start), \
                patch.object(self.downloader, 'download_fii_dii_window', side_effect=fetch), \
                patch.dict(os.environ, {'DALALOS_API_KEY': 'isk_live_test'}), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            for symbol in module.FIIDII_SYMBOLS:
                self.downloader._macro_write(symbol, pd.DataFrame(
                    {'Date': pd.bdate_range(start, due - datetime.timedelta(days=1)), 'Value': 1.0,
                     'Source': 'DalalOS (NSE)'}), None)
            self.downloader.update_fii_dii_activity()
            self.downloader.update_fii_dii_activity()
            self.assertEqual(len(calls), 1)
            self.assertIn(f'DalalOS had no figures for {due}', output.getvalue())
            self.downloader._macro_checks()['FIIDII'] -= datetime.timedelta(hours=module.FIIDII_RETRY_HOURS)
            self.downloader.update_fii_dii_activity()
            self.assertEqual(len(calls), 2)
            self.downloader.force_refresh = True
            self.downloader.update_fii_dii_activity()
            self.assertEqual(len(calls), 3)

    def test_fii_dii_backfill_stopped_by_the_quota_resumes_without_gaps(self):
        module, calls = self.module, []
        today = datetime.datetime.now(module.IST).date()
        start = today - datetime.timedelta(days=800)

        class Response:
            def __init__(self, status, body, credits=None):
                self.status_code, self.text, self._body = status, json.dumps(body), body
                self.headers = {} if credits is None else {'X-DalalOS-Credits-Charged': str(credits)}

            def json(self):
                return self._body

        def dalalos(url, params, headers, timeout):
            calls.append((params['from'], params['to']))
            self.assertEqual(headers['Authorization'], 'Bearer isk_live_test')
            if len(calls) == 3:
                return Response(402, {'status': 'error', 'reason_code': 'quota_exceeded',
                                      'error': 'Monthly REST quota exhausted'})
            results = [{'trade_date': f'{day:%Y-%m-%d}', 'segment': 'cash', 'source': 'nse',
                        'fii_buy': 3.0, 'fii_sell': 1.0, 'fii_net': 2.0,
                        'dii_buy': 1.0, 'dii_sell': 2.0, 'dii_net': -1.0}
                       for day in pd.bdate_range(params['from'], params['to'])]
            return Response(200, {'status': 'success', 'data': {'results': results, 'has_more': False}}, 1)

        with patch.object(module, 'MACRO_PROCESSED', self.root), \
                patch.object(module, 'FIIDII_HISTORY_START', start), \
                patch.object(module.requests, 'get', side_effect=dalalos), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            with patch.dict(os.environ, {'DALALOS_API_KEY': ''}):
                self.downloader.update_fii_dii_activity()
            self.assertIn('Not updated: set DALALOS_API_KEY', output.getvalue())
            with patch.dict(os.environ, {'DALALOS_API_KEY': 'isk_live_pasted\nacross_lines'}):
                self.downloader.update_fii_dii_activity()
            self.assertNotIn('isk_live_pasted', output.getvalue())
            self.assertEqual(calls, [])
            newest = pd.bdate_range(end=today, periods=1)[0].date()
            self.downloader._macro_write('FIINET', pd.DataFrame(
                {'Date': [newest], 'Value': [99.0], 'Source': 'NSE'}), None)
            (self.root / 'DIIBUY.parquet').write_bytes(b'not parquet')
            with patch.dict(os.environ, {'DALALOS_API_KEY': 'isk_live_test'}):
                self.downloader.update_fii_dii_activity()
                self.assertEqual(calls, [])
                self.assertIn('[DIIBUY] Stored file unreadable', output.getvalue())
                (self.root / 'DIIBUY.parquet').unlink()
                self.downloader.update_fii_dii_activity()
                self.assertEqual(len(calls), 3)
                self.assertIn('quota_exceeded', output.getvalue())
                self.assertIn('DalalOS credits used: 2.', output.getvalue())
                self.downloader.update_fii_dii_activity()
                self.assertEqual((len(calls), calls[3][0]), (4, start.isoformat()))
                self.downloader.update_fii_dii_activity()
                self.assertEqual(len(calls), 4)
                self.assertIn('Up to date through', output.getvalue())
        expected = [day.date() for day in pd.bdate_range(start, today)]
        for symbol in module.FIIDII_SYMBOLS:
            frame = pd.read_parquet(self.root / f'{symbol}.parquet')
            self.assertEqual(frame['Date'].tolist(), expected)
            self.assertEqual(set(frame['Source']), {'DalalOS (NSE)'})
        self.assertEqual(pd.read_parquet(self.root / 'FIINET.parquet')['Value'].iloc[-1], 2.0)

    def test_holiday_refresh_replaces_only_the_segment_years_it_lists(self):
        payload = {'CM': [{'tradingDate': '04-Mar-2026', 'weekDay': 'Wednesday', 'description': 'Holi'}],
                   'FO': []}
        fresh = self.rules._parse_nse_holidays(json.dumps(payload).encode())
        self.assertEqual(fresh.to_dict('records'), [{'Date': DAY(2026, 3, 4), 'Symbol': 'CM',
                                                     'Description': 'Holi', 'Weekday': 'Wednesday'}])
        stored = pd.DataFrame({'Date': [DAY(2025, 12, 25), DAY(2026, 3, 3), DAY(2026, 3, 3)],
                               'Symbol': ['CM', 'CM', 'FO'], 'Description': ['Christmas', 'Holi', 'Holi'],
                               'Weekday': ''})
        merged = self.rules._merge_holidays(stored, fresh)
        self.assertEqual(list(zip(merged['Date'], merged['Symbol'])),
                         [(DAY(2025, 12, 25), 'CM'), (DAY(2026, 3, 3), 'FO'), (DAY(2026, 3, 4), 'CM')])

    def test_event_table_keeps_two_events_on_one_date_and_rejects_repeats(self):
        path = self.root / 'events.csv'
        header = 'Date,Event,Country,Description,Source\n'
        path.write_text(header + '2022-05-04,RBI_MPC,IN,Off-cycle MPC resolution,https://rbi\n'
                                 '2022-05-04,FOMC,US,Scheduled meeting May 3-4 statement,https://fed\n')
        events = self.rules._read_macro_events(path)
        self.assertEqual(events['Symbol'].tolist(), ['FOMC', 'RBI_MPC'])
        # parquet_cleanup applies these rules to every Processed file.
        self.assertEqual(len(self.rules._deduplicate(events)), 2)
        path.write_text(header + '2022-05-04,FOMC,US,a,b\n2022-05-04,FOMC,US,c,d\n')
        with self.assertRaisesRegex(ValueError, 'more than once'):
            self.rules._read_macro_events(path)
        path.write_text(header + '2022-05-04,ECB,EU,a,b\n')
        with self.assertRaisesRegex(ValueError, 'unknown events'):
            self.rules._read_macro_events(path)

    def test_breadth_counts_eq_rows_once_per_equity_day(self):
        raw, macro = self.root / 'Raw', self.root / 'Macro'
        raw.mkdir()
        macro.mkdir()
        day = pd.DataFrame({'Date': DAY(2026, 12, 10), 'Symbol': list('ABCDEF'),
                            'Series': ['EQ', 'EQ', 'EQ', 'EQ', 'BE', 'N1'],
                            'Close': [11.0, 9.0, 10.0, 12.0, 11.0, 11.0],
                            'Prev Close': [10.0, 10.0, 10.0, np.nan, 10.0, 10.0]})
        day.to_parquet(raw / 'cm_20261210.parquet', index=False)
        day.assign(Close=99.0).to_parquet(raw / 'cm_20261210 (1).parquet', index=False)
        with patch.object(self.module, 'EQUITY_RAW', raw), patch.object(self.module, 'MACRO_PROCESSED', macro), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.downloader.update_market_breadth()
            self.downloader.update_market_breadth()
            self.assertIn('No new Equity days to count', output.getvalue())
            (macro / 'NSEDEC.parquet').unlink()  # as if its write had failed
            self.downloader.update_market_breadth()
        stored = {symbol: pd.read_parquet(macro / f'{symbol}.parquet')['Value'].tolist()
                  for symbol in self.module.BREADTH_SYMBOLS}
        self.assertEqual(stored, {'NSEADV': [1], 'NSEDEC': [1], 'NSEUNCH': [1], 'NSEADR': [1.0]})

    def test_latest_day_history_is_kept_when_the_stored_file_cannot_be_read(self):
        latest = pd.DataFrame({'Date': [pd.Timestamp('2026-12-11')], 'Symbol': 'IN10Y',
                               'Value': [6.51], 'Unit': 'Percent', 'Source': 'CCIL'})
        with patch.object(self.module, 'MACRO_PROCESSED', self.root), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.downloader._macro_write('IN10Y', pd.DataFrame({
                'Date': [DAY(2026, 12, 9), DAY(2026, 12, 10)], 'Value': [1.0, 2.0]}), None)
            saved = (self.root / 'IN10Y.parquet').read_bytes()
            with patch.object(self.module.pd, 'read_parquet', side_effect=OSError('file locked')):
                self.downloader._write_latest_rows(latest)
        self.assertEqual((self.root / 'IN10Y.parquet').read_bytes(), saved)
        self.assertIn('stored data retained', output.getvalue())

    def test_unreadable_event_calendar_copy_is_rewritten_from_the_csv(self):
        table = self.root / 'events.csv'
        table.write_text('Date,Event,Country,Description,Source\n2026-12-09,FOMC,US,a,b\n')
        (self.root / self.module.MACRO_EVENTS_FILE).write_bytes(b'not parquet')
        with patch.object(self.module, 'MACRO_EVENTS_CSV', table), \
                patch.object(self.module, 'CALENDAR_PROCESSED', self.root), contextlib.redirect_stdout(io.StringIO()):
            self.downloader.update_macro_events()
        self.assertEqual(pd.read_parquet(self.root / self.module.MACRO_EVENTS_FILE)['Symbol'].tolist(), ['FOMC'])

    def test_sector_ratio_reads_the_nse_index_close_missing_from_macro(self):
        macro, indices = self.root / 'Macro', self.root / 'Indices'
        macro.mkdir()
        indices.mkdir()
        pd.DataFrame({'Date': [DAY(2026, 12, 9), DAY(2026, 12, 10)], 'Symbol': 'NIFTY',
                      'Close': [25000.0, 26000.0]}).to_parquet(indices / 'NIFTY.parquet', index=False)
        with patch.object(self.module, 'MACRO_PROCESSED', macro), \
                patch.object(self.module, 'INDICES_PROCESSED', indices), contextlib.redirect_stdout(io.StringIO()):
            self.downloader._macro_write('NIFTYIT', pd.DataFrame({
                'Date': [DAY(2026, 12, 10)], 'Value': [52000.0], 'Frequency': 'Daily'}), None)
            self.downloader.update_macro_ratios([('NIFTYIT_NIFTY', 'NIFTYIT', 'NIFTY', 'IT / NIFTY')], 'Sector')
        stored = pd.read_parquet(macro / 'NIFTYIT_NIFTY.parquet')
        self.assertEqual(stored[['Date', 'Value']].values.tolist(), [[DAY(2026, 12, 10), 2.0]])

    def test_live_gift_nifty_quotes_keep_every_quote_time(self):
        def quote(stamp, price):
            return self.rules._parse_gift_nifty_quote(json.dumps({'giftnifty': {
                'TIMESTMP': stamp, 'EXPIRYDATE': '29-Dec-2026', 'LASTPRICE': price, 'DAYCHANGE': 1,
                'PERCHANGE': 0.1, 'CONTRACTSTRADED': 10}}).encode())
        quotes = [quote('12-Dec-2026 08:45', 26100), quote('12-Dec-2026 15:15', 26200),
                  quote('12-Dec-2026 15:15', 26200)]
        with patch.object(self.module, 'GIFTNIFTY_LIVE', self.root), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(self.downloader, 'download_gift_nifty_quote', side_effect=quotes):
            for _ in quotes:
                self.downloader.update_gift_nifty_quote()
        stored = pd.read_parquet(self.root / self.module.GIFTNIFTY_QUOTES_FILE)
        self.assertEqual(stored['Last Price'].tolist(), [26100.0, 26200.0])
        self.assertEqual(set(stored['Date']), {DAY(2026, 12, 12)})

    def test_fbil_keeps_the_selected_benchmark_and_its_latest_fixing(self):
        rows = [{'processRunDate': '2026-12-04 00:00:00', 'subProdName': 'INR / 1 USD',
                 'displayTime': '2026-12-04 13:00:00', 'rate': 93.0431},
                {'processRunDate': '2026-12-04 00:00:00', 'subProdName': 'INR / 1 EUR',
                 'displayTime': '2026-12-04 13:00:00', 'rate': 108.1},
                {'processRunDate': '2026-12-03 00:00:00', 'subProdName': 'INR / 1 USD',
                 'displayTime': '2026-12-03 15:00:00', 'rate': 92.9},
                {'processRunDate': '2026-12-03 00:00:00', 'subProdName': 'INR / 1 USD',
                 'displayTime': '2026-12-03 13:00:00', 'rate': 92.5},
                {'processRunDate': '2021-02-01 00:00:00', 'subProdName': 'INR/1 USD',
                 'displayTime': '2021-02-01 13:00:00', 'rate': 73.0}]
        frame = self.downloader._fbil_frame(rows, 'USDINRREF', 'refrates', 'subProdName', 'INR / 1 USD',
                                            'FBIL USD/INR Reference Rate', 'INR per USD')
        self.assertEqual(frame[['Date', 'Value']].values.tolist(),
                         [[DAY(2021, 2, 1), 73.0], [DAY(2026, 12, 3), 92.9], [DAY(2026, 12, 4), 93.0431]])

    def test_repo_rate_stamps_rbi_days_and_bis_restarts_from_its_own_rows(self):
        page = ('<table><tr><th> Policy Repo Rate </th><td> : 6.00% </td></tr>'
                '<tr><th> Bank Rate </th><td> : 6.25% </td></tr></table>').encode()
        self.assertEqual(self.rules._parse_rbi_rate(page, 'Policy Repo Rate'), 6.0)
        today, day = datetime.date.today(), datetime.timedelta(days=1)
        bis_last = today - 60 * day
        with patch.object(self.module, 'MACRO_PROCESSED', self.root), contextlib.redirect_stdout(io.StringIO()):
            stored = self.downloader._macro_write('INREPO', pd.DataFrame({
                'Date': [bis_last, today - day], 'Value': [5.5, 6.0], 'Source': ['BIS', 'RBI']}), None)
            with patch.object(self.downloader, 'download_bis_series',
                              return_value=pd.DataFrame({'Date': [bis_last + day], 'Value': [5.5]})) as bis, \
                    patch.object(self.downloader, 'download_rbi_rate', return_value=6.0):
                self.downloader.update_bis_series()
        self.assertEqual(bis.call_args.args[1], bis_last - 10 * day)
        stored = pd.read_parquet(self.root / 'INREPO.parquet')
        self.assertEqual(stored[['Date', 'Source', 'Value']].values.tolist(),
                         [[bis_last, 'BIS', 5.5], [bis_last + day, 'BIS', 5.5],
                          [today - day, 'RBI', 6.0], [today, 'RBI', 6.0]])

    def test_ccil_ten_year_yield_is_the_central_government_benchmark(self):
        page = ('<table id="dtTable"><tr><th>Date</th></tr>'
                '<tr><td>2026-12-11 00:00:00.0</td><td>9Y-10Y</td><td>7.10% MAHARASHTRA SGS 2036</td><td>7.5</td></tr>'
                '<tr><td>2026-12-11 00:00:00.0</td><td>9Y-10Y</td><td>6.94% GS 2036</td><td>7.2184</td></tr>'
                '</table>').encode()
        frame = self.rules._parse_ccil_10y(page)
        self.assertEqual(frame[['Date', 'Symbol', 'Value']].values.tolist(),
                         [[pd.Timestamp('2026-12-11'), 'IN10Y', 7.2184]])
        self.assertIn('6.94% GS 2036', frame['Description'].iloc[0])


class MacroFreshnessTests(unittest.TestCase):
    """Macro series are downloaded only while stale, and rewritten only when they change."""

    @classmethod
    def setUpClass(cls):
        cls.module = load_script('OGN v2.0-download.py', 'ogn_market_data_freshness')
        cls.rules = cls.module.NSEMarketDataDownloader

    def setUp(self):
        self.downloader = object.__new__(self.rules)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_freshness_follows_frequency_publication_and_revisions(self):
        fresh = self.rules._macro_is_fresh

        def at(day, hour=8):  # December 2026, IST; the 14th is a Monday
            return datetime.datetime(2026, 12, day, hour, tzinfo=self.module.IST)
        friday, monday = DAY(2026, 12, 11), DAY(2026, 12, 14)
        self.assertFalse(fresh(friday, 'Daily', None, at(14)))  # never checked
        # Friday's bar fetched Friday evening may have been a session still trading.
        self.assertFalse(fresh(friday, 'Daily', at(11, 20), at(12, 10)))
        # Settled, it needs nothing over the weekend; from Monday, a check every 6 hours.
        self.assertTrue(fresh(friday, 'Daily', at(12, 10), at(13, 10)))
        self.assertTrue(fresh(friday, 'Daily', at(14, 8), at(14, 10)))
        self.assertFalse(fresh(friday, 'Daily', at(14, 8), at(14, 15)))
        # A bar dated today is still forming: every run fetches it again.
        self.assertFalse(fresh(monday, 'Daily', at(14, 8), at(14, 9)))
        # Weekly observations are points in time: the next one is due a week later.
        self.assertTrue(fresh(DAY(2026, 12, 9), 'Weekly', at(10), at(14)))
        self.assertFalse(fresh(DAY(2026, 12, 9), 'Weekly', at(15), at(16, 9)))
        # Dated the 1st, a month runs to its end: December's value is not due before January,
        # though a week-old check is repeated for revisions.
        self.assertTrue(fresh(DAY(2026, 11, 1), 'Monthly', at(10), at(14)))
        self.assertFalse(fresh(DAY(2026, 11, 1), 'Monthly', at(1), at(14)))
        # October stored, November's value due since December: looked for once a day.
        self.assertTrue(fresh(DAY(2026, 10, 1), 'Monthly', at(14, 8), at(14, 20)))
        self.assertFalse(fresh(DAY(2026, 10, 1), 'Monthly', at(13, 8), at(14, 9)))
        # A quarter-end date ends its quarter: Q3 has been due since 30 September.
        self.assertFalse(fresh(DAY(2026, 6, 30), 'Quarterly', at(10), at(14)))
        # Discontinued (OECD India CPI ended March 2025): only the weekly revision check.
        self.assertTrue(fresh(DAY(2025, 3, 1), 'Monthly', at(13), at(14)))
        weekly = pd.DataFrame({'Date': pd.date_range('2026-09-02', periods=15, freq='7D').date,
                               'Frequency': ''})
        self.assertEqual(self.rules._macro_frequency(weekly), 'Weekly')

    def test_fresh_series_are_skipped_and_unchanged_files_are_not_rewritten(self):
        module = self.module
        days = pd.bdate_range(end=datetime.date.today() - datetime.timedelta(days=10), periods=3)
        first = pd.DataFrame({'Date': days, 'Value': [1.0, 2.0, 3.0]})
        revised = pd.DataFrame({'Date': [*days[1:], days[-1] + pd.offsets.BDay(1)], 'Value': [2.0, 3.5, 4.0]})
        path = self.root / 'US02Y.parquet'
        with patch.object(module, 'MACRO_PROCESSED', self.root), \
                patch.object(module, 'FRED_SERIES', [('US02Y', 'DGS2', 'US 2-Year Yield', 'Percent')]), \
                patch.object(self.downloader, 'download_fred_series', side_effect=[first, first, revised]) as fetch, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.downloader.update_fred_series()
            self.downloader.update_fred_series()
            self.assertEqual(fetch.call_count, 1)
            self.assertIn('Still fresh, not downloaded (1): US02Y.', output.getvalue())
            written = path.stat().st_mtime_ns
            self.downloader.force_refresh = True
            self.downloader.update_fred_series()
            self.assertEqual(path.stat().st_mtime_ns, written)
            self.assertIn('[US02Y] No change: 3 rows fetched from', output.getvalue())
            self.downloader.update_fred_series()
        self.assertIn('[US02Y] +1 new, 1 revised (3 rows fetched from', output.getvalue())
        self.assertEqual(pd.read_parquet(path)['Value'].tolist(), [1.0, 2.0, 3.5, 4.0])
        self.assertEqual(set(json.loads((self.root / module.MACRO_CHECKS_FILE).read_text())), {'US02Y'})

    def test_a_new_source_for_the_same_value_is_still_written(self):
        day = DAY(2026, 10, 19)
        with patch.object(self.module, 'MACRO_PROCESSED', self.root):
            stamped = self.downloader._macro_write('INREPO', pd.DataFrame(
                {'Date': [day], 'Value': [6.0], 'Source': 'RBI'}), None)
            combined = self.downloader._macro_write('INREPO', pd.DataFrame(
                {'Date': [day], 'Value': [6.0], 'Source': 'BIS'}), stamped)
        self.assertEqual(combined.attrs['changes'], (0, 0, 1))
        self.assertEqual(pd.read_parquet(self.root / 'INREPO.parquet')['Source'].tolist(), ['BIS'])

    def test_latest_day_sources_are_read_on_every_run(self):
        # CCIL and RBI's home page show only the current day; BIS history can wait.
        today = datetime.date.today()
        ccil = pd.DataFrame({'Date': [pd.Timestamp(today)], 'Symbol': 'IN10Y', 'Value': [7.2],
                             'Unit': 'Percent', 'Source': 'CCIL'})
        bis = pd.DataFrame({'Date': [today - datetime.timedelta(days=60)], 'Value': [5.5]})
        with patch.object(self.module, 'MACRO_PROCESSED', self.root), \
                patch.object(self.downloader, 'download_ccil_10y', return_value=ccil) as yields, \
                patch.object(self.downloader, 'download_bis_series', return_value=bis) as history, \
                patch.object(self.downloader, 'download_rbi_rate', return_value=6.0) as rbi, \
                contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                self.downloader.update_ccil_10y()
                self.downloader.update_bis_series()
        self.assertEqual((yields.call_count, rbi.call_count, history.call_count), (2, 2, 1))

    def test_force_option_downloads_fresh_series(self):
        module = load_script('OGN v2.0-download.py', 'ogn_market_data_force')
        with tempfile.TemporaryDirectory() as tmp:
            for argv, expected in (([], False), (['--force', '--japan-only'], True)):
                with self.subTest(argv=argv), patch.object(module, 'DATA_ROOT', Path(tmp)), \
                        patch.object(module.sys, 'argv', ['OGN v2.0-download.py', *argv]), \
                        patch.object(module.NSEMarketDataDownloader, '_init_session'), \
                        patch.object(module.NSEMarketDataDownloader, '_create_dirs'), \
                        patch.object(module.NSEMarketDataDownloader, 'run_incremental_update', autospec=True) as full, \
                        patch.object(module.NSEMarketDataDownloader, 'update_japan_series', autospec=True) as japan, \
                        contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                    run = full if not argv else japan
                    self.assertIs(run.call_args.args[0].force_refresh, expected)


if __name__ == '__main__':
    unittest.main()
