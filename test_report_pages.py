"""Checks for volatility guide, max pain and PCR pages, report windows and timestamped files."""

import datetime
import importlib.util
import io
import itertools
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

GUIDE_TITLES = ['Volatility Cone', 'Distribution by window', 'Rolling YangZhang (30-day window)',
                'Distribution of estimator values', 'Summary', 'Putting it together']


class VolatilityGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        spec = importlib.util.spec_from_file_location(
            'ogn_report_pages_test', Path(__file__).with_name('Option-OGN.py'))
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    @staticmethod
    def prices(periods=600):
        generator = np.random.default_rng(11)
        returns = generator.normal(0, 0.01, periods)
        returns[300:320] *= 4  # one volatility burst
        close = 20000 * np.exp(np.cumsum(returns))
        opening = np.concatenate([[close[0]], close[:-1]])
        spread = np.abs(generator.normal(0, 0.004, periods)) * close
        return pd.DataFrame({'Open': opening, 'High': np.maximum(opening, close) + spread,
                             'Low': np.minimum(opening, close) - spread, 'Close': close,
                             'Volume': 1000.0}, index=pd.bdate_range(end='2026-10-21', periods=periods))

    def profile(self, estimator='YangZhang', options=None):
        profile = self.module.compute_volatility_profile(self.prices(), estimator=estimator)
        profile['option_overlay'] = options
        return profile

    def render(self, profile):
        document = Mock(infodict=Mock(return_value={}))
        count = self.module.plot_volatility_guide(profile, 'TEST', pdf_pages=document)
        figure = document.savefig.call_args.args[0]
        texts = [text.get_text() for text in figure.texts]
        return count, figure, texts, ' '.join(texts).replace('\n', ' ')

    def assert_no_overlaps(self, figure):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer) for text in figure.texts if text.get_text()]
        for box in boxes:
            self.assertGreaterEqual(box.x0, 0)
            self.assertLessEqual(box.x1, figure.bbox.x1)
            self.assertGreaterEqual(box.y0, 0)
        for first, second in itertools.combinations(boxes, 2):
            self.assertFalse(first.overlaps(second))

    def test_guide_explains_each_graph_with_the_report_numbers(self):
        profile = self.profile()
        count, figure, texts, body = self.render(profile)
        self.assertEqual(count, len(GUIDE_TITLES))
        for title in GUIDE_TITLES:
            self.assertIn(title, texts)
        cone, rolling = profile['cone'], profile['rolling']
        latest = rolling.iloc[-1]
        rank = self.module._ordinal(self.module._percentile_rank(rolling, latest))
        self.assertIn(f'{latest * 100:.0f}% at the {rank} percentile of {len(rolling):,} readings', body)
        focus = cone['windows'].index(30)
        self.assertIn(f"30-day: min {cone['min'][focus] * 100:.0f}%, median {cone['median'][focus] * 100:.0f}%, "
                      f"max {cone['max'][focus] * 100:.0f}%", body)
        self.assertIn(f"Peak {rolling.max() * 100:.0f}% in {rolling.idxmax():%b %Y}", body)
        self.assertIn('The y-axis is logarithmic, shared with the box plot', body)
        self.assert_no_overlaps(figure)
        self.assertFalse(self.module.plt.get_fignums())

    def test_guide_follows_the_panel_registry_and_option_overlay(self):
        with patch.object(self.module, 'VOLATILITY_PANELS', ['cone', 'summary']):
            count, _, texts, _ = self.render(self.profile())
        self.assertEqual(count, 3)
        self.assertNotIn('Distribution by window', texts)

        as_of = pd.Timestamp('2026-10-21')
        points = pd.DataFrame({
            'Date': as_of, 'Option type': ['CE', 'CE', 'PE', 'PE'], 'IV': [0.14, 0.16, 0.17, 0.19],
            'Expiry': pd.to_datetime(['2026-10-27', '2026-10-27', '2026-10-27', '2026-11-03']),
            'Expiry type': ['Monthly', 'Monthly', 'Monthly', 'Weekly'], 'RV mean': 0.17,
            'Is outlier': [False, True, True, True],
            'Tenor sessions': [4, 4, 4, 9]})
        count, figure, texts, body = self.render(self.profile(options={'points': points, 'as_of': as_of}))
        self.assertEqual(count, 7)
        self.assertIn('Option IV on the cone', texts)
        self.assertIn('27 Oct expiry, 4 sessions: median CE 16%, PE 17% vs 17% realized mean.', body)
        self.assert_no_overlaps(figure)

    def test_guide_explains_live_outliers_without_overlaps(self):
        as_of, fetched = pd.Timestamp('2026-10-21'), pd.Timestamp('2026-10-22 10:40')
        stored = pd.DataFrame({'Date': as_of, 'Expiry': pd.Timestamp('2026-10-27'), 'Expiry type': 'Monthly',
                               'Option type': ['CE', 'PE'], 'IV': [0.16, 0.17], 'RV mean': 0.17,
                               'Is outlier': True, 'Tenor sessions': 4})
        live_points = pd.DataFrame({
            'Date': fetched.normalize(), 'Expiry': pd.Timestamp('2026-11-24'), 'Expiry type': 'Monthly',
            'Option type': ['CE', 'PE', 'CE', 'PE'], 'Strike Price': [26000.0, 24000.0, 25000.0, 23500.0],
            'IV': [0.15, 0.21, 0.14, 0.13], 'Smile IV': [0.14, 0.16, 0.14, 0.17], 'MAD score': [3.9, 6.4, 0.2, -4.5],
            'Is outlier': [True, True, False, True], 'Tenor sessions': 23})
        profile = self.profile(options={'points': stored, 'as_of': as_of})
        profile['live_overlay'] = {'points': live_points, 'as_of': fetched.normalize(), 'fetched': fetched,
                                   'priced_at': fetched, 'expiries': [pd.Timestamp('2026-11-24')],
                                   'diagnostics': {'estimated_iv': 96}}
        count, figure, texts, body = self.render(profile)
        self.assertEqual(count, 8)
        self.assertIn('Live option IV on the cone', texts)
        self.assertIn('snapshot of 22 Oct 10:40 IST', body)
        self.assertIn('24 Nov PE 24000: 21% vs 16% smile, MAD +6.4; 24 Nov PE 23500: 13% vs 17% smile, '
                      'MAD -4.5; 1 more on the cone.', body)
        self.assert_no_overlaps(figure)

    def test_moment_estimator_guide_stays_off_option_pricing(self):
        count, _, texts, body = self.render(self.profile(estimator='Skew'))
        self.assertNotIn('Putting it together', texts)
        self.assertNotIn('rich', body)
        self.assertNotIn('option', body.lower())
        self.assertNotIn('logarithmic', body)
        self.assertEqual(count, len(GUIDE_TITLES) - 1)

    def test_volatility_page_points_to_the_guide(self):
        for sections, expected in [(['volatility', 'volatility_guide'], True), (['volatility'], False)]:
            document = Mock()
            with patch.object(self.module, 'REPORT_SECTIONS', sections):
                self.module.plot_volatility(self.profile(), 'TEST', pdf_pages=document)
            texts = [text.get_text() for text in document.savefig.call_args.args[0].texts]
            self.assertEqual(any('Next page: how to read each graph.' in text for text in texts), expected)


class TimestampedReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        spec = importlib.util.spec_from_file_location(
            'ogn_timestamp_test', Path(__file__).with_name('Option-OGN.py'))
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_cli_accepts_single_symbol_observation_windows(self):
        window = self.module.ReportWindow
        last_250 = window('250d', last=250)
        cases = [
            (['WTI', '250d'], 'WTI_250d_Analysis.pdf', last_250),
            (['WTI', '250D'], 'WTI_250d_Analysis.pdf', last_250),
            (['--periods', '250', 'WTI'], 'WTI_250d_Analysis.pdf', last_250),
            (['WTI', '--periods', '250'], 'WTI_250d_Analysis.pdf', last_250),
            (['WTI', '350d-25d'], 'WTI_350d-25d_Analysis.pdf', window('350d-25d', last=350, skip=25)),
            (['WTI', 'jan2026'], 'WTI_Jan2026_Analysis.pdf',
             window('Jan2026', start=pd.Timestamp('2026-01-01'), end=pd.Timestamp('2026-01-31'))),
            (['WTI', 'January2026-Mar2026'], 'WTI_Jan2026-Mar2026_Analysis.pdf',
             window('Jan2026-Mar2026', start=pd.Timestamp('2026-01-01'), end=pd.Timestamp('2026-03-31'))),
        ]
        for arguments, filename, expected_window in cases:
            with self.subTest(arguments=arguments), \
                    patch.object(self.module.sys, 'argv', ['Option-OGN.py', *arguments]), \
                    patch.object(self.module, 'FnOAnalysis') as analyse:
                self.module.main()
                analyse.assert_called_once()
                options = analyse.call_args.kwargs
                self.assertEqual(options['single_scrip'], 'WTI')
                self.assertIsNone(options['compare_with'])
                self.assertEqual(options['days'], expected_window)
                self.assertEqual(options['pdf_path'], str(self.module.CHARTS_DIR / filename))

    def test_cli_preserves_default_and_pairwise_windows(self):
        cases = [
            ([], None, None, None, 'FnO_Analysis.pdf'),
            (['WTI'], 'WTI', None, None, 'WTI_Analysis.pdf'),
            (['WTI', 'US10Y'], 'WTI', 'US10Y', None, 'WTI_vs_US10Y_Analysis.pdf'),
            (['WTI', 'US10Y', '250d'], 'WTI', 'US10Y', self.module.ReportWindow('250d', last=250),
             'WTI_vs_US10Y_250d_Analysis.pdf'),
        ]
        for arguments, symbol, comparison, days, filename in cases:
            with self.subTest(arguments=arguments), \
                    patch.object(self.module.sys, 'argv', ['Option-OGN.py', *arguments]), \
                    patch.object(self.module, 'FnOAnalysis') as analyse:
                self.module.main()
                analyse.assert_called_once()
                options = analyse.call_args.kwargs
                self.assertEqual(options['single_scrip'], symbol)
                self.assertEqual(options['compare_with'], comparison)
                self.assertEqual(options['days'], days)
                self.assertEqual(options['pdf_path'], str(self.module.CHARTS_DIR / filename))

    def test_cli_single_symbol_window_keeps_custom_output_and_estimator(self):
        arguments = ['Option-OGN.py', 'custom.pdf', '--estimator', 'raw', 'WTI', '250d']
        with patch.object(self.module.sys, 'argv', arguments), \
                patch.object(self.module, 'FnOAnalysis') as analyse:
            self.module.main()
        analyse.assert_called_once()
        options = analyse.call_args.kwargs
        self.assertEqual(options['pdf_path'], 'custom.pdf')
        self.assertEqual(options['days'], self.module.ReportWindow('250d', last=250))
        self.assertEqual(options['estimator'], 'Raw')

    def test_cli_rejects_invalid_windows_and_single_symbol_comparison_options(self):
        cases = [
            (['WTI', '250'], 'Write the window as 250d'),
            (['WTI', '-250'], 'Write the window as 250d'),
            (['WTI', '0d'], 'observations must be positive'),
            (['WTI', '25d-350d'], 'the first count must exceed the second'),
            (['WTI', '25d-25d'], 'the first count must exceed the second'),
            (['WTI', 'Mar2026-Jan2026'], 'the months must run forward'),
            (['WTI', '--periods', '0'], '--periods must be positive'),
            (['WTI', '250d', '--periods', '250'], 'not both'),
            (['250d', 'WTI'], 'Give one window, after the symbols: 250d'),
            (['WTI', 'Jan2026', '250d'], 'Give one window, after the symbols: Jan2026'),
            (['250d'], 'requires a symbol'),
            (['WTI', '--compare-frequency', 'monthly'], 'require a second symbol'),
            (['WTI', '250d', '--compare-aggregation', 'last'], 'require a second symbol'),
            (['WTI', '--pdf'], "Unknown option '--pdf'"),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments), \
                    patch.object(self.module.sys, 'argv', ['Option-OGN.py', *arguments]), \
                    patch.object(self.module, 'FnOAnalysis') as analyse, \
                    patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
                self.module.main()
                analyse.assert_not_called()
                self.assertIn('[error]', output.getvalue())
                self.assertIn(message, output.getvalue())

    def test_report_windows_parse_and_select_trading_days_or_months(self):
        dates = pd.bdate_range('2025-12-01', '2026-03-31')
        frame = pd.DataFrame({'Close': np.arange(len(dates), dtype=float)}, index=dates)
        parse = self.module.parse_report_window
        self.assertEqual(parse('250d').select(frame).index.tolist(), dates.tolist())
        self.assertEqual(parse('10d').select(frame).index.tolist(), dates[-10:].tolist())
        excluded = parse('30d-5d').select(frame)
        self.assertEqual(excluded.index.tolist(), dates[-30:-5].tolist())
        self.assertEqual(parse('30d-5d').size, 25)
        january = parse('Jan2026').select(frame)
        self.assertEqual((january.index[0], january.index[-1]), (pd.Timestamp('2026-01-01'), pd.Timestamp('2026-01-30')))
        quarter = parse('jan2026-february2026').select(frame['Close'])
        self.assertEqual((quarter.index[0], quarter.index[-1]), (pd.Timestamp('2026-01-01'), pd.Timestamp('2026-02-27')))
        self.assertTrue(parse('Jun2027').select(frame).empty)
        self.assertTrue(parse('400d-300d').select(frame).empty)
        for text in ('NIFTY', 'US02Y__US10Y', 'ABC2026', 'GLD_SLV', '250'):
            self.assertIsNone(parse(text), text)
        self.assertEqual(self.module.as_report_window(72), self.module.ReportWindow('72d', last=72))
        self.assertEqual(self.module.as_report_window('350d-25d').skip, 25)
        with self.assertRaisesRegex(ValueError, 'Unknown window'):
            self.module.as_report_window('soon')

    def test_stamp_goes_before_the_suffix_and_never_overwrites(self):
        moment = datetime.datetime(2026, 10, 22, 18, 51, 49)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / 'NIFTY_Analysis.pdf'
            first = self.module.timestamped_path(base, moment)
            self.assertEqual(first.name, 'NIFTY_Analysis_20261022_185149.pdf')
            first.write_bytes(b'%PDF')
            self.assertEqual(self.module.timestamped_path(base, moment).name,
                             'NIFTY_Analysis_20261022_185149_2.pdf')
            live = self.module.timestamped_path(base, moment, live_data=True)
            self.assertEqual(live.name, 'NIFTY_Analysis_20261022_185149-live_data.pdf')
            live.write_bytes(b'%PDF')
            self.assertEqual(self.module.timestamped_path(base, moment, live_data=True).name,
                             'NIFTY_Analysis_20261022_185149_2-live_data.pdf')

    def test_reports_are_pdf_only_and_tag_referenced_live_data(self):
        frame = VolatilityGuideTests.prices(periods=120).rename_axis('Date').reset_index()
        fetched = pd.Timestamp('2026-10-22 10:40')
        expiry = pd.Timestamp('2026-11-24')
        snapshot = {
            'points': pd.DataFrame({'Date': [fetched.normalize()], 'Expiry': [expiry],
                                    'Expiry type': ['Monthly'], 'Option type': ['CE'], 'IV': [0.2],
                                    'Is outlier': [False], 'RV count': [0], 'Tenor sessions': [23]}),
            'as_of': fetched.normalize(), 'fetched': fetched, 'priced_at': fetched,
            'expiries': [expiry], 'diagnostics': {'estimated_iv': 1},
        }
        cases = [
            ('cached', False, None, [None], False, False, False),
            ('live', True, None, [snapshot], True, False, True),
            ('unavailable', True, None, [self.module.live_option_chain.LiveSnapshotError('offline')],
             True, False, False),
            ('excluded', True, '50d-5d', [snapshot], False, False, False),
            ('mixed', True, None, [snapshot, None], True, False, True),
            ('custom', True, None, [snapshot], True, True, True),
            ('skipped-page', True, None, [snapshot], True, False, True),
            ('hidden-live', True, None, [snapshot], True, False, False),
        ]
        for name, live, window, snapshots, fetch, custom, tagged in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory, \
                    patch.object(self.module, 'CHARTS_DIR', Path(directory) / 'charts'), \
                    patch.object(self.module, 'REPORT_SECTIONS', ['volatility', 'volatility_guide']
                                 if name == 'skipped-page' else ['volatility']), \
                    patch.object(self.module, 'VOLATILITY_PANELS',
                                 [panel for panel in self.module.VOLATILITY_PANELS if panel != 'cone']
                                 if name == 'hidden-live' else self.module.VOLATILITY_PANELS), \
                    patch.object(self.module, 'load_analysis_frame', return_value=(frame, 'test')), \
                    patch.object(self.module, 'build_live_option_overlay', side_effect=snapshots) as take, \
                    patch.object(self.module, 'plot_volatility_guide', side_effect=KeyError('guide unavailable')), \
                    patch.object(self.module.plt, 'show', side_effect=AssertionError('Interactive output')), \
                    patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
                base = Path(directory) / 'custom' / 'report.pdf' if custom else None
                saved = self.module.FnOAnalysis(
                    single_scrip=None if name == 'mixed' else 'NIFTY',
                    scrip_list=['NIFTY', 'BANKNIFTY'], pdf_path=base, days=window, live=live)
                saved = Path(saved)
                prefix = 'report' if custom else 'FnO_Analysis' if name == 'mixed' else 'NIFTY_Analysis'
                if window:
                    prefix = f'NIFTY_{window}_Analysis'
                suffix = '-live_data' if tagged else ''
                self.assertRegex(saved.name, rf'^{prefix}_\d{{8}}_\d{{6}}{suffix}\.pdf$')
                self.assertEqual(saved.parent, base.parent if custom else Path(directory) / 'charts')
                content = saved.read_bytes()
                self.assertTrue(content.startswith(b'%PDF'))
                self.assertTrue(content.rstrip().endswith(b'%%EOF'))
                self.assertEqual(b'/Keywords (live_data)' in content, tagged)
                self.assertEqual(list(Path(directory).rglob('*.pdf')), [saved])
                self.assertEqual(take.call_count, len(snapshots) if fetch else 0)
                self.assertIn(f'PDF saved: {saved}', output.getvalue())
                if name == 'unavailable':
                    self.assertIn('[live unavailable] LiveSnapshotError: offline', output.getvalue())
                if name == 'skipped-page':
                    self.assertIn("[volatility skipped] 'guide unavailable'", output.getvalue())
                self.assertFalse(self.module.plt.get_fignums())

    def test_pdf_write_failure_closes_the_figure_and_document(self):
        self.addCleanup(self.module.plt.close, 'all')
        frame = VolatilityGuideTests.prices(periods=120).rename_axis('Date').reset_index()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(self.module, 'REPORT_SECTIONS', ['volatility']), \
                patch.object(self.module, 'load_analysis_frame', return_value=(frame, 'test')), \
                patch.object(self.module, 'PdfPages') as document, \
                patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
            document.return_value.savefig.side_effect = OSError('disk full')
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.module.FnOAnalysis(single_scrip='NIFTY', pdf_path=Path(directory) / 'report.pdf')
        document.return_value.close.assert_called_once()
        self.assertFalse(self.module.plt.get_fignums())
        self.assertNotIn('PDF saved:', output.getvalue())

    def test_report_pdf_is_saved_under_a_timestamped_name(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(self.module, 'REPORT_SECTIONS', []), \
                patch.object(self.module, 'load_analysis_frame', side_effect=FileNotFoundError('offline')), \
                patch.object(self.module, 'PdfPages') as document:
            saved = self.module.FnOAnalysis(single_scrip='NIFTY',
                                            pdf_path=str(Path(directory) / 'NIFTY_Analysis.pdf'))
        self.assertRegex(Path(saved).name, r'^NIFTY_Analysis_\d{8}_\d{6}\.pdf$')
        self.assertEqual(Path(saved).parent, Path(directory))
        document.assert_called_once_with(saved)

    def test_standalone_comparison_defaults_to_a_timestamped_pdf(self):
        dates = pd.bdate_range('2024-01-01', periods=120)
        generator = np.random.default_rng(5)
        first = pd.Series(100 + generator.normal(size=120).cumsum(), index=dates)
        second = pd.Series(50 + generator.normal(size=120).cumsum(), index=dates)
        with tempfile.TemporaryDirectory() as directory:
            for base in (None, Path(directory) / 'COMP_A_vs_B.pdf'):
                with self.subTest(base=base), \
                        patch.object(self.module, 'CHARTS_DIR', Path(directory)), \
                        patch.object(self.module, 'resolve_comp_series',
                                     side_effect=[(first, 'A', 'Test A'), (second, 'B', 'Test B')]), \
                        patch.object(self.module, 'plot_comparison') as render, \
                        patch.object(self.module, 'PdfPages') as document:
                    self.module.compare_series('A', 'B', pdf_path=base)
                prefix = 'COMP_A_vs_B' if base else 'A_vs_B_Analysis'
                self.assertRegex(Path(document.call_args.args[0]).name, rf'^{prefix}_\d{{8}}_\d{{6}}\.pdf$')
                self.assertEqual(render.call_args.kwargs['pdf_pages'], document.return_value)
                document.return_value.close.assert_called_once()

    def test_relative_pdf_names_are_saved_and_printed_as_full_paths(self):
        moment = datetime.datetime(2026, 10, 22, 18, 51, 49)
        self.assertEqual(self.module.timestamped_path('report.pdf', moment),
                         Path(os.path.abspath('report_20261022_185149.pdf')))
        with tempfile.TemporaryDirectory() as directory:
            try:
                relative = os.path.relpath(Path(directory) / 'NIFTY_Analysis.pdf')
            except ValueError:
                self.skipTest('The temporary folder is on another drive.')
            with patch.object(self.module, 'REPORT_SECTIONS', []), \
                    patch.object(self.module, 'load_analysis_frame', side_effect=FileNotFoundError('offline')), \
                    patch.object(self.module, 'PdfPages') as document, \
                    patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
                saved = self.module.FnOAnalysis(single_scrip='NIFTY', pdf_path=relative)
        self.assertEqual(Path(saved).parent, Path(directory))
        document.assert_called_once_with(saved)
        self.assertIn(f'Saving charts to: {saved}', output.getvalue())
        self.assertIn(f'PDF saved: {saved}', output.getvalue())


class ParquetListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        spec = importlib.util.spec_from_file_location(
            'ogn_parquet_list_test', Path(__file__).with_name('Option-OGN.py'))
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        today = datetime.date.today()
        self.source = self.root / 'ABB.parquet'
        pd.DataFrame({'Date': [today - datetime.timedelta(days=3), today + datetime.timedelta(days=30), today],
                      'Symbol': ['OLDEST', 'FUTURE', 'TODAY'], 'Close': [10.5, 12.0, 11.25]}).to_parquet(
            self.source, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *arguments):
        with patch.object(self.module.sys, 'argv', ['Option-OGN.py', *arguments]), \
                patch.object(self.module, 'CHARTS_DIR', self.root / 'charts'), \
                patch.object(self.module, 'FnOAnalysis') as analyse, \
                patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
            self.module.main()
        analyse.assert_not_called()
        return output.getvalue()

    def test_list_prints_latest_rows_by_date_with_the_full_file_path(self):
        try:
            relative = os.path.relpath(self.source)
        except ValueError:
            self.skipTest('The temporary folder is on another drive.')
        output = self.run_cli('List', relative, '2')
        self.assertIn(f'File: {os.path.abspath(relative)}', output)
        self.assertIn('Rows: 3 | Columns: 3 | Showing the latest 2 by Date', output)
        self.assertIn('[warning] 1 of these rows is dated after today', output)
        rows = [line.split()[2] for line in output.splitlines() if line.strip()[:1].isdigit()]
        self.assertEqual(rows, ['TODAY', 'FUTURE'])
        self.assertNotIn('OLDEST', output)
        self.assertIn('PDF saved:', output)

    def test_list_pdf_is_timestamped_and_its_full_path_printed(self):
        output = self.run_cli('List', str(self.source), '2')
        saved = Path(re.search(r'PDF saved: (.+\.pdf)', output).group(1))
        self.assertEqual(saved.parent, self.root / 'charts')
        self.assertRegex(saved.name, r'^ABB_latest2_rows_\d{8}_\d{6}(_\d+)?\.pdf$')
        self.assertTrue(saved.read_bytes().startswith(b'%PDF'))
        custom = self.root / 'listings' / 'abb.pdf'
        output = self.run_cli('List', str(self.source), str(custom))
        self.assertIn('Showing the latest 3 by Date', output)
        saved = Path(re.search(r'PDF saved: (.+\.pdf)', output).group(1))
        self.assertEqual(saved.parent, custom.parent)
        self.assertRegex(saved.name, r'^abb_\d{8}_\d{6}\.pdf$')
        self.assertTrue(saved.is_file())

    def test_list_reports_usage_and_errors_without_writing(self):
        missing = self.root / 'missing.parquet'
        cases = [
            (['List'], 'Usage: python Option-OGN.py List'),
            (['List', str(self.source), str(self.source)], 'Usage:'),
            (['List', str(self.source), '2', '3'], 'Usage:'),
            (['List', str(self.source), '--rows', '2'], 'Usage:'),
            (['List', str(self.source), '0'], 'rows must be positive'),
            (['List', str(self.source), 'abb.pdf', 'other.pdf'], 'Usage:'),
            (['List', str(missing)], f'No such file: {missing}'),
            (['List', str(self.root)], 'is a folder'),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                self.assertIn(message, self.run_cli(*arguments))
        self.assertFalse((self.root / 'charts').exists())

    def test_list_uses_nse_reference_dates_for_derivatives_files(self):
        source = self.root / 'FO.parquet'
        pd.DataFrame({'Date': [datetime.date(2026, 10, 9), datetime.date(2026, 12, 10)],
                      'BizDt': ['2026-10-09', '2026-10-12'], 'Symbol': ['OLDER', 'LATEST']}).to_parquet(
            source, index=False)
        output = self.run_cli('List', str(source), '1')
        self.assertIn('Showing the latest 1 by Date (2026-10-12 to 2026-10-12)', output)
        self.assertIn('Corrected from NSE reference dates: Date from BizDt in 1 of these rows.', output)
        self.assertNotIn('[warning]', output)
        self.assertIn('LATEST', output)
        self.assertNotIn('OLDER', output)

    def test_list_windows_take_every_row_on_their_trading_days(self):
        source = self.root / 'FO.parquet'
        pd.DataFrame({'Date': [datetime.date(2026, 10, 9)] * 2 + [datetime.date(2026, 12, 10)] * 2,
                      'BizDt': ['2026-10-09'] * 2 + ['2026-10-12'] * 2,
                      'Symbol': ['OLDER-CE', 'OLDER-PE', 'LATEST-CE', 'LATEST-PE']}).to_parquet(source, index=False)
        output = self.run_cli('List', str(source), '1d')
        self.assertIn('Showing the 2 rows on 1 trading day in window 1d, by Date (2026-10-12 to 2026-10-12)', output)
        self.assertIn('LATEST-PE', output)
        self.assertNotIn('OLDER', output)
        output = self.run_cli('List', str(source), 'oct2026')
        self.assertIn('Showing the 4 rows on 2 trading days in window Oct2026', output)
        self.assertRegex(Path(re.search(r'PDF saved: (.+\.pdf)', output).group(1)).name,
                         r'^FO_Oct2026_rows_\d{8}_\d{6}\.pdf$')
        for arguments, message in [(['List', str(source), '2', '1d'], 'Usage:'),
                                   (['List', str(source), '25d-350d'], 'the first count must exceed the second'),
                                   (['List', str(self.root / 'none.parquet'), '1d'], 'No such file')]:
            with self.subTest(arguments=arguments):
                self.assertIn(message, self.run_cli(*arguments))

    def test_pdf_pages_repeat_column_block_headers(self):
        pages = self.module._listing_pages(['H1', 'a', 'b', 'c', 'd', '', 'H2', 'e'], 4)
        self.assertEqual(pages, [['H1', 'a', 'b', 'c'], ['H1', 'd', ''], ['H2', 'e']])

    def test_long_wide_listing_fits_every_pdf_page(self):
        frame = pd.DataFrame({f'Column {number:02d}': np.arange(150) * number + 0.5 for number in range(30)})
        dates = pd.date_range('2025-01-01', periods=150).date
        frame.insert(0, 'Date', dates)
        frame.insert(1, 'BizDt', [day.isoformat() for day in dates])
        frame.loc[148, 'Date'] = datetime.date(2025, 1, 2)  # stored day-first; BizDt corrects it
        frame.loc[149, ['Date', 'BizDt']] = [datetime.date.today() + datetime.timedelta(days=30), None]
        source = self.root / 'wide.parquet'
        frame.to_parquet(source, index=False)
        latest, total, order = self.module.latest_parquet_rows(source, 150)
        summary = self.module._listing_summary(source, latest, total, order)
        self.assertEqual(len(summary), 5)  # every optional header line, the tallest layout
        with patch.object(self.module, 'PdfPages') as document:
            saved = self.module.plot_listing(summary, latest, source, str(self.root / 'wide.pdf'))
        figures = [call.args[0] for call in document.return_value.savefig.call_args_list]
        self.assertGreater(len(figures), 3)
        self.assertRegex(Path(saved).name, r'^wide_\d{8}_\d{6}\.pdf$')
        document.return_value.close.assert_called_once()
        for figure in figures:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            boxes = [text.get_window_extent(renderer) for text in figure.texts if text.get_text()]
            for box in boxes:
                self.assertGreaterEqual(box.x0, 0)
                self.assertLessEqual(box.x1, figure.bbox.x1)
                self.assertGreaterEqual(box.y0, 0)
                self.assertLessEqual(box.y1, figure.bbox.y1)
            for first, second in itertools.combinations(boxes, 2):
                self.assertFalse(first.overlaps(second))
        self.assertFalse(self.module.plt.get_fignums())


class MaxPainPageTests(unittest.TestCase):
    STRIKES = [90, 95, 100, 105, 110]

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        spec = importlib.util.spec_from_file_location(
            'ogn_max_pain_test', Path(__file__).with_name('Option-OGN.py'))
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    @classmethod
    def chain(cls, day, expiry, call_oi, put_oi, spot=101.0, contracts=(8.0, 6.0)):
        rows = [{'Date': pd.Timestamp(day), 'Expiry': pd.Timestamp(expiry), 'Instrument': 'OPTSTK',
                 'Option type': side, 'Strike Price': float(strike), 'Open Int': float(oi),
                 'Contracts': traded, 'Underlying Price': spot}
                for side, values, traded in (('CE', call_oi, contracts[0]), ('PE', put_oi, contracts[1]))
                for strike, oi in zip(cls.STRIKES, values)]
        return pd.DataFrame(rows)

    def loader(self, frame):
        def stored(symbol, start=None, end=None):
            return frame[(frame['Date'] >= start) & (frame['Date'] <= end)].reset_index(drop=True)
        return Mock(side_effect=stored)

    def positioning(self, frame, as_of='2026-01-31', start=None):
        loader = self.loader(frame)
        with patch.object(self.module, 'load_derivatives', loader):
            return self.module.option_positioning('ABB', as_of, start=start), loader

    def sample(self):
        return pd.concat([
            self.chain('2026-01-29', '2026-02-24', [1] * 5, [1] * 5),        # an older day
            self.chain('2026-01-30', '2026-01-27', [99] * 5, [99] * 5),      # expired, still listed
            self.chain('2026-01-30', '2026-02-24', [5, 10, 20, 40, 30], [60, 40, 20, 10, 10]),
            self.chain('2026-01-30', '2026-03-30', [10] * 5, [30] * 5),      # a later expiry
            self.chain('2026-02-02', '2026-02-24', [7] * 5, [7] * 5),        # after the range
            pd.DataFrame({'Date': [pd.Timestamp('2026-01-30')], 'Expiry': [pd.Timestamp('2026-02-24')],
                          'Instrument': ['FUTSTK'], 'Option type': ['XX'], 'Open Int': [5000.0]}),
        ], ignore_index=True)

    def settled_sample(self):
        """Options around the 27 Jan 2026 expiry, which settles before the latest options of 30 Jan."""
        lopsided = ([5, 10, 20, 40, 30], [60, 40, 20, 10, 10])
        return pd.concat([
            self.chain('2026-01-23', '2026-01-27', [1] * 5, [1] * 5, spot=95.0),
            self.chain('2026-01-26', '2026-01-27', *lopsided, spot=98.0),         # the day before expiry
            self.chain('2026-01-27', '2026-01-27', [3] * 5, [3] * 5, spot=104.0),  # expiry day
            self.chain('2026-01-27', '2026-02-24', *lopsided, spot=104.0),
            self.chain('2026-01-30', '2026-02-24', *lopsided),
        ], ignore_index=True)

    def test_curve_matches_writer_payout_and_the_previous_max_pain(self):
        calls = pd.DataFrame({'Strike Price': self.STRIKES, 'Open Int': [5, 10, 20, 40, 30]})
        puts = pd.DataFrame({'Strike Price': self.STRIKES, 'Open Int': [30, 35, 25, 10, 5]})
        curve = self.module.max_pain_curve(
            pd.concat([calls, pd.DataFrame({'Strike Price': [np.nan], 'Open Int': [999]})]), puts)
        # Settling at 100: calls struck at 90 and 95 pay 5 x 10 + 10 x 5; puts at 105 and 110 the same.
        self.assertEqual(curve.loc[100.0].tolist(), [100.0, 100.0, 200.0])
        expected = {float(s): float(sum(oi * max(s - k, 0) for k, oi in zip(self.STRIKES, calls['Open Int']))
                                    + sum(oi * max(k - s, 0) for k, oi in zip(self.STRIKES, puts['Open Int'])))
                    for s in self.STRIKES}
        self.assertEqual(curve['Total'].to_dict(), expected)
        self.assertEqual(self.module.max_pain_strike(calls, puts), 100.0)
        self.assertTrue(np.isnan(self.module.max_pain_strike(calls.iloc[:0], puts.iloc[:0])))

    def test_positioning_uses_the_latest_options_and_nearest_unexpired_expiry(self):
        positioning, loader = self.positioning(self.sample())
        self.assertEqual(loader.call_args.kwargs, {'start': '2025-11-12', 'end': '2026-01-31'})
        self.assertEqual((positioning['date'], positioning['expiry'], positioning['as_of']),
                         (pd.Timestamp('2026-01-30'), pd.Timestamp('2026-02-24'), pd.Timestamp('2026-01-31')))
        self.assertIsNone(positioning['expired'])  # 27 Jan options exist only after their expiry
        self.assertEqual((positioning['max_pain'], positioning['spot']), (100.0, 101.0))
        self.assertEqual((positioning['call_oi'], positioning['put_oi']), (105.0, 140.0))
        self.assertAlmostEqual(positioning['pcr'], 140 / 105)
        self.assertAlmostEqual(positioning['pcr_all'], 290 / 155)
        self.assertAlmostEqual(positioning['pcr_volume'], 30 / 40)
        self.assertEqual([item['expiry'] for item in positioning['expiries']],
                         [pd.Timestamp('2026-02-24'), pd.Timestamp('2026-03-30')])
        self.assertEqual((positioning['all_expiries']['put_oi'], positioning['all_expiries']['call_oi']), (290.0, 155.0))
        self.assertAlmostEqual(positioning['expiries'][1]['pcr'], 3.0)

    def test_positioning_explains_missing_options_or_open_interest(self):
        sample = self.sample()
        with self.assertRaisesRegex(ValueError, 'no ABB options in the month to 31 Dec 2025'):
            self.positioning(sample, as_of='2025-12-31')
        idle = self.chain('2026-01-30', '2026-02-24', [0] * 5, [0] * 5)
        with self.assertRaisesRegex(ValueError, 'no open interest'):
            self.positioning(idle)
        with patch.object(self.module, 'load_derivatives', side_effect=FileNotFoundError('none')), \
                patch.object(self.module, 'plot_max_pain') as plot, \
                patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
            self.assertIsNone(self.module.max_pain_analysis('WTI', '2026-01-30', pdf_pages=Mock()))
        plot.assert_not_called()
        self.assertIn('No stored derivatives for WTI', output.getvalue())

    def test_positioning_adds_the_last_expiry_in_the_range_with_its_close(self):
        sample = self.settled_sample()
        positioning, loader = self.positioning(sample, start='2025-06-02')
        self.assertEqual(loader.call_args.kwargs, {'start': '2025-11-12', 'end': '2026-01-31'})
        self.assertEqual((positioning['date'], positioning['expiry']),
                         (pd.Timestamp('2026-01-30'), pd.Timestamp('2026-02-24')))
        expired = positioning['expired']
        self.assertEqual((expired['date'], expired['expiry']), (pd.Timestamp('2026-01-26'), pd.Timestamp('2026-01-27')))
        self.assertEqual((expired['max_pain'], expired['spot'], expired['close']), (100.0, 98.0, 104.0))
        self.assertEqual(expired['curve'].loc[100.0, 'Total'], 250.0)

        positioning, loader = self.positioning(sample, start='2026-01-28')  # Range starts after that expiry
        self.assertIsNone(positioning['expired'])
        self.assertEqual(loader.call_args.kwargs, {'start': '2026-01-18', 'end': '2026-01-31'})

        positioning, _ = self.positioning(sample, as_of='2026-01-27')  # Range ends on expiry day
        self.assertEqual((positioning['date'], positioning['expiry'], positioning['spot']),
                         (pd.Timestamp('2026-01-27'), pd.Timestamp('2026-02-24'), 104.0))
        self.assertEqual([item['expiry'] for item in positioning['expiries']], [pd.Timestamp('2026-02-24')])
        self.assertEqual((positioning['expired']['date'], positioning['expired']['close']),
                         (pd.Timestamp('2026-01-26'), 104.0))

        unpriced = sample[sample['Date'] != pd.Timestamp('2026-01-27')]
        with patch.object(self.module, 'load_derivatives', self.loader(unpriced)), \
                patch.object(self.module, 'plot_max_pain') as plot, \
                patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
            positioning = self.module.max_pain_analysis('ABB', '2026-01-31', pdf_pages=Mock())
        self.assertTrue(np.isnan(positioning['expired']['close']))
        plot.assert_called_once()
        self.assertIn('2026-01-26, the day before the 2026-01-27 expiry: max pain 100, no expiry-day close stored',
                      output.getvalue())

    def render(self, positioning):
        """(figure, max pain charts top to bottom, PCR gauges); gauges have their axes switched off."""
        document = Mock()
        self.module.plot_max_pain(positioning, 'ABB', pdf_pages=document)
        figure = document.savefig.call_args.args[0]
        return figure, [ax for ax in figure.axes if ax.axison], [ax for ax in figure.axes if not ax.axison]

    def needle_angle(self, gauge):
        needle = next(patch for patch in gauge.patches if isinstance(patch, self.module.matplotlib.patches.Polygon))
        tip = needle.get_xy()[0]
        return np.degrees(np.arctan2(tip[1], tip[0]))

    def assert_tidy(self, figure, charts, gauges):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        blocks = [*(chart.get_tightbbox(renderer) for chart in charts),
                  *(gauge.get_tightbbox(renderer) for gauge in gauges),
                  *(text.get_window_extent(renderer) for text in figure.texts if text.get_text())]
        for box in blocks:
            self.assertTrue(figure.bbox.x0 <= box.x0 and box.x1 <= figure.bbox.x1)
            self.assertTrue(figure.bbox.y0 <= box.y0 and box.y1 <= figure.bbox.y1)
        for first, second in itertools.combinations(blocks, 2):
            self.assertFalse(first.overlaps(second))
        for chart in charts:
            area = chart.get_window_extent(renderer)
            for text in chart.texts:
                box = text.get_window_extent(renderer)
                self.assertTrue(area.x0 <= box.x0 and box.x1 <= area.x1, text.get_text())
        for gauge in gauges:
            texts = [text.get_window_extent(renderer) for text in gauge.texts if text.get_text()]
            for first, second in itertools.combinations(texts, 2):
                self.assertFalse(first.overlaps(second))
        self.assertFalse(self.module.plt.get_fignums())

    def test_page_marks_max_pain_spot_and_pcr_gauges_per_expiry(self):
        positioning, _ = self.positioning(self.sample())
        figure, charts, gauges = self.render(positioning)
        chart, = charts  # No expiry settled in range: the latest options alone
        np.testing.assert_allclose(chart.get_position().bounds, self.module.MAX_PAIN_SINGLE)
        self.assertEqual(chart.get_title(), 'Max Pain: ABB 30-01-2026, latest options, expiry 24 Feb 2026')
        self.assertEqual(len(chart.patches), 2 * len(self.STRIKES))
        self.assertEqual([text.get_text() for text in chart.get_legend().get_texts()], ['Call pain', 'Put pain'])
        self.assertEqual({'Max pain 100', 'Spot 101.00 (30 Jan)'}, {text.get_text() for text in chart.texts})
        expected = [('All expiries', 290, 155), ('Expiry 24 Feb 2026 (max pain)', 140, 105),
                    ('Expiry 30 Mar 2026', 150, 50)]
        self.assertEqual(len(gauges), len(expected))
        for gauge, (title, put, call) in zip(gauges, expected):
            texts = {text.get_text() for text in gauge.texts}
            self.assertTrue({title, 'CALLS', 'PUTS', f'PCR {put / call:.2f}', f'Put OI {put}   /   Call OI {call}',
                             'Volume PCR 0.75'} <= texts, texts)
            self.assertAlmostEqual(self.needle_angle(gauge), 180 * (1 - (put / call) / (1 + put / call)))
        cells = [gauge.get_position(original=True) for gauge in gauges]
        self.assertEqual(len({round(cell.x0, 6) for cell in cells}), 1)  # A single column of three
        self.assertEqual([cell.y0 for cell in cells], sorted((cell.y0 for cell in cells), reverse=True))
        self.assertIn('PCR: put open interest / call open interest for all expiries',
                      ' '.join(text.get_text() for text in figure.texts))
        self.assert_tidy(figure, charts, gauges)

    def test_page_puts_the_last_settled_expiry_above_the_latest_options(self):
        positioning, _ = self.positioning(self.settled_sample())
        figure, charts, gauges = self.render(positioning)
        self.assertEqual(len(charts), 2)
        upper, lower = sorted(charts, key=lambda chart: -chart.get_position().y0)
        np.testing.assert_allclose([chart.get_position().bounds for chart in (upper, lower)],
                                   self.module.MAX_PAIN_HALVES)
        self.assertEqual(upper.get_title(), 'Max Pain: ABB 26-01-2026, the day before the 27 Jan 2026 expiry')
        self.assertEqual(lower.get_title(), 'Max Pain: ABB 30-01-2026, latest options, expiry 24 Feb 2026')
        self.assertEqual({text.get_text() for text in upper.texts},
                         {'Max pain 100', 'Spot 98.00 (26 Jan)', 'Expiry close 104.00 (27 Jan), +4.0% vs max pain'})
        self.assertEqual({text.get_text() for text in lower.texts}, {'Max pain 100', 'Spot 101.00 (30 Jan)'})
        lines = {line.get_color(): line.get_xdata()[0] for line in upper.get_lines()}
        self.assertEqual(set(lines), {'#d62728', self.module.MAX_PAIN_CLOSE_COLOUR})
        self.assertAlmostEqual(lines['#d62728'], 1.6)                           # Spot 98 between 95 and 100
        self.assertAlmostEqual(lines[self.module.MAX_PAIN_CLOSE_COLOUR], 2.8)   # Close 104 between 100 and 105
        self.assertEqual(len(lower.get_lines()), 1)
        self.assertEqual((upper.get_xlabel(), lower.get_xlabel()), ('', 'Strike (settlement price at expiry)'))
        self.assertEqual(len(gauges), 1)  # The PCR gauges follow the latest options only
        self.assertIn('Expiry 24 Feb 2026 (only expiry)', {text.get_text() for text in gauges[0].texts})
        self.assert_tidy(figure, charts, gauges)

    def test_gauge_grid_uses_one_column_up_to_three_then_two(self):
        self.assertEqual([self.module._gauge_layout(count) for count in range(1, 9)],
                         [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 3), (2, 4), (2, 4)])

    def test_many_few_or_single_expiries_fit_the_grid(self):
        expiries = pd.date_range('2026-02-03', periods=10, freq='7D')
        frames = [self.chain('2026-01-30', when, [5, 10, 20, 40, 30], [30, 35, 25, 10, 5]) for when in expiries]
        figure, charts, gauges = self.render(self.positioning(pd.concat(frames))[0])
        self.assertEqual(len(gauges), self.module.PCR_GAUGE_MAX)
        area_left, _, area_width, _ = self.module.PCR_GAUGE_AREA
        pad, cell = self.module.PCR_GAUGE_PAD, area_width / 2
        self.assertEqual({round(gauge.get_position(original=True).width, 6) for gauge in gauges},
                         {round(cell * (1 - 2 * pad), 6)})
        self.assertIn('PCR gauges show the nearest 7 of 10 expiries; All expiries includes every one.',
                      ' '.join(text.get_text() for text in figure.texts))
        self.assert_tidy(figure, charts, gauges)

        figure, charts, gauges = self.render(self.positioning(pd.concat(frames[:4]))[0])
        self.assertEqual(len(gauges), 5)
        self.assertAlmostEqual(gauges[-1].get_position(original=True).x0, area_left + (0.5 + pad) * cell)
        self.assert_tidy(figure, charts, gauges)

        figure, charts, gauges = self.render(self.positioning(frames[0])[0])
        self.assertEqual(len(gauges), 1)
        self.assertIn('Expiry 03 Feb 2026 (only expiry)', {text.get_text() for text in gauges[0].texts})
        self.assert_tidy(figure, charts, gauges)

    def test_wide_chains_draw_strikes_around_max_pain_and_spot(self):
        curve = pd.DataFrame({'Total': np.arange(100.0)}, index=pd.Index(np.arange(100.0) * 50, name='Strike'))
        window = self.module._max_pain_window
        shown = window(curve, 2500.0, 3000.0).index
        self.assertEqual(len(shown), self.module.MAX_PAIN_STRIKES)
        self.assertTrue(2500.0 in shown and 3000.0 in shown)
        self.assertEqual(window(curve, 100.0, 4900.0).index[0], 0.0)
        self.assertEqual(len(window(curve.iloc[:10], 100.0, 200.0)), 10)


class BayesianPageTests(unittest.TestCase):
    """Decision map and forecast pages 2 through 5 on the synthetic market store."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        import test_bayesian_OGN
        cls.fixtures = test_bayesian_OGN
        cls.conformal = importlib.import_module('conformal-OGN')
        cls.garch = importlib.import_module('garch-OGN')
        spec = importlib.util.spec_from_file_location(
            'ogn_bayesian_page_test', Path(__file__).with_name('Option-OGN.py'))
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data_root = self.root / 'MarketData_Parquet'
        self.fixtures.build_store(self.data_root, n=480)

    def report(self, symbol='NIFTY', batch=False, forecasts=('hybrid', 'bayesian', 'conformal', 'garch'), **options):
        """(pages in order, texts of each saved page, console) of a technical + forecasts + candlestick report."""
        frame = pd.read_parquet(self.data_root / 'Indices' / 'Processed' / 'NIFTY.parquet')
        frame = frame.assign(Date=pd.to_datetime(frame['Date']), Volume=1000.0)
        order, saved, save = [], [], self.module._save_report_page
        sections = [name for name in self.module.REPORT_SECTIONS if name in ('technical', *forecasts, 'candlesticks')]

        def record(figure, pdf_pages, live_data=False):
            saved.append(' '.join(text.get_text() for text in figure.texts))
            order.append(next(name for name in forecasts if f'{name} forecast' in saved[-1].lower()))
            save(figure, pdf_pages, live_data)

        with self.fixtures.store_root(self.root), \
                patch.object(self.module, '_bayesian_module', return_value=self.fixtures.bayes), \
                patch.object(self.conformal, 'bayes', self.fixtures.bayes), \
                patch.object(self.garch, 'bayes', self.fixtures.bayes), \
                patch.object(self.module, 'CHARTS_DIR', self.root / 'charts'), \
                patch.object(self.module, 'REPORT_SECTIONS', sections), \
                patch.object(self.module, 'load_analysis_frame', return_value=(frame, 'test')), \
                patch.object(self.module, 'plot_chart', side_effect=lambda *a, **k: order.append('technical')), \
                patch.object(self.module, 'candlestick_analysis',
                             side_effect=lambda *a, **k: order.append('candlesticks')), \
                patch.object(self.module, '_save_report_page', side_effect=record), \
                patch.object(self.module.sys, 'stdout', new_callable=io.StringIO) as output:
            self.module.FnOAnalysis(single_scrip=None if batch else symbol, scrip_list=[symbol] if batch else None,
                                    **options)
        return order, saved, output.getvalue()

    def test_page_two_leads_with_one_snapshot_and_one_update_per_engine(self):
        with patch.object(self.fixtures.bayes, 'train_and_forecast', wraps=self.fixtures.bayes.train_and_forecast) as b, \
                patch.object(self.conformal, 'train_and_forecast', wraps=self.conformal.train_and_forecast) as c, \
                patch.object(self.garch, 'train_and_forecast', wraps=self.garch.train_and_forecast) as g:
            order, saved, output = self.report()
        self.assertEqual((b.call_count, c.call_count, g.call_count), (1, 1, 1))
        self.assertIs(c.call_args.kwargs['bundle'], g.call_args.kwargs['bundle'])
        self.assertEqual(order, ['technical', 'hybrid', 'bayesian', 'conformal', 'garch', 'candlesticks'])
        decision, *saved = saved
        self.assertIn('NIFTY   /   Hybrid Forecast', decision)
        self.assertIn('Weekly = A', decision)
        self.assertEqual(decision.count('CQR median'), 2)
        self.assertEqual(decision.count('Outer close span'), 1)
        self.assertIn('Historical snapshot', decision)
        self.assertIn('Recomputing from the last scheduled retrain (2021-11-01): no saved state yet.', output)
        self.assertIn('[bayesian] forecast for 2021-11-18: A ', output)
        self.assertTrue((self.data_root / 'Bayesian' / 'Models' / 'NIFTY.npz').exists())
        logged = pd.read_csv(self.data_root / 'Bayesian' / 'forecasts.csv', dtype=str, keep_default_na=False)
        self.assertEqual(list(logged['session'].unique()), ['2021-11-18'])
        page = saved[0]
        self.assertIn('NIFTY   Bayesian Forecast   |   for Thu 18 Nov 2021', page)
        self.assertIn('first run: built from the 2021-11-01 retrain', page)
        for row in logged.itertuples():
            self.assertIn(f'{float(row.p_up):.1%}', page)
            self.assertIn(f'{float(row.p_up):.1%}', decision)
            self.assertIn(f"Bayesian   {float(row.move_low_pct):+.2f}% to {float(row.move_high_pct):+.2f}%", saved[1])
        self.assertIn('NIFTY   Conformal Forecast   |   for Thu 18 Nov 2021', saved[1])
        self.assertIn('same as A', saved[1])
        self.assertIn('x   |   Midpoint gap', saved[1])
        self.assertTrue((self.data_root / 'Conformal' / 'Models' / 'NIFTY.json').exists())
        conformal = pd.read_csv(self.data_root / 'Conformal' / 'forecasts.csv')
        self.assertEqual(list(conformal.model), ['A', 'B'])
        for row in conformal.itertuples():
            self.assertIn(f"Median move   {row.move_median_pct:+.2f}%", saved[1])
            self.assertIn(f"CQR median  {row.move_median_pct:+.2f}%", decision)
            self.assertIn(f"Conformal   {row.move_low_pct:+.2f}% to {row.move_high_pct:+.2f}%", saved[1])
        self.assertIn('NIFTY   FHS-GARCH Forecast   |   for Thu 18 Nov 2021', saved[2])
        self.assertIn('same as A', saved[2])
        self.assertEqual(saved[2].count('3-way overlap'), 3)
        self.assertTrue((self.data_root / 'GARCH' / 'Models' / 'NIFTY.json').exists())
        garch = pd.read_csv(self.data_root / 'GARCH' / 'forecasts.csv')
        self.assertEqual(list(garch.model), ['A', 'B'])
        for row in garch.itertuples():
            self.assertIn(f"FHS-GARCH   {row.move_low_pct:+.2f}% to {row.move_high_pct:+.2f}%", saved[2])
            self.assertIn(f"{row.move_low_pct:+.2f}% to {row.move_high_pct:+.2f}%", decision)
        self.assertEqual(len(list((self.root / 'charts').glob('NIFTY_Analysis_*.pdf'))), 1)

        order, saved, output = self.report(forecasts=('bayesian', 'conformal', 'garch'))
        self.assertEqual(order, ['technical', 'bayesian', 'conformal', 'garch', 'candlesticks'])
        self.assertNotIn('Recomputing', output)
        self.assertIn('NIFTY: 0 session(s) added', output)
        self.assertIn('saved models plus 0 sessions', saved[0])
        self.assertIn('0 horizons trained', saved[1])
        self.assertIn('0 filters trained, 2 reused', saved[2])

    def test_conformal_can_run_without_updating_bayesian_models(self):
        with patch.object(self.fixtures.bayes, 'train_and_forecast', side_effect=AssertionError('Bayesian fit')):
            order, saved, _ = self.report(forecasts=('conformal',))
        self.assertEqual(order, ['technical', 'conformal', 'candlesticks'])
        self.assertIn('Median move', saved[0])
        self.assertNotIn('Midpoint gap', saved[0])
        self.assertFalse((self.data_root / 'Bayesian' / 'Models').exists())

    def test_garch_can_run_without_the_other_forecasts(self):
        order, saved, output = self.report(forecasts=('hybrid', 'garch'))
        self.assertIn('[hybrid skipped]', output)
        self.assertEqual(order, ['technical', 'garch', 'candlesticks'])
        self.assertIn('GJR gamma', saved[0])
        self.assertNotIn('3-way overlap', saved[0])
        self.assertFalse((self.data_root / 'Bayesian' / 'Models').exists())
        self.assertFalse((self.data_root / 'Conformal').exists())

    def test_hybrid_uses_the_bayesian_gate_and_cqr_sign_not_a_midpoint_vote(self):
        policy = dict(long_lower=0.52, short_upper=0.48, max_width=0.25)
        for low, high, median, expected in ((0.55, 0.70, 0.001, 'Up bias'), (0.30, 0.46, -0.002, 'Down bias'),
                                             (0.30, 0.46, 0.01, 'Conflict'), (0.54, 0.65, -0.01, 'Conflict'),
                                             (0.53, 0.84, 0.01, 'No edge'), (0.34, 0.49, -0.02, 'No edge'),
                                             (0.54, 0.65, 0., 'No edge')):
            with self.subTest(low=low, high=high, median=median):
                odds = dict(tag=self.fixtures.bayes.signal_tag(low, high), low=low, high=high)
                self.assertEqual(self.module._hybrid_decision(odds, median, policy)[0], expected)

    def test_hybrid_keeps_weekly_separate_and_does_not_blend_missing_or_mismatched_ranges(self):
        with self.fixtures.store_root(self.root), patch.object(self.garch, 'bayes', self.fixtures.bayes), \
                patch.object(self.conformal, 'bayes', self.fixtures.bayes):
            base = self.fixtures.quiet(self.fixtures.bayes.train_and_forecast, 'STOCK', card=False)[0]
            b = base['summary']
            c, g = [self.fixtures.quiet(engine.train_and_forecast, 'STOCK', bundle=base['bundle'], card=False)[0]['summary']
                    for engine in (self.conformal, self.garch)]
        b['models'][0].update(move=(-0.02, 0.02), tag='GREEN', low=0.55, high=0.70, p=0.60)
        c['models'][0].update(move=(-0.01, 0.03), median=0.002)
        g['models'][0].update(move=(-0.04, 0.01), median=-0.01)
        a, intraday, week = self.module.hybrid_rows(b, c, g)
        self.assertEqual(a['call'], 'Up bias')
        self.assertEqual(a['span'], (-0.04, 0.03))
        self.assertEqual(intraday['call'], 'Incomplete')  # STOCK has no variation from open to close
        self.assertIsNone(intraday['span'])
        self.assertEqual(week['key'], 'W')
        document = Mock()
        self.module.plot_hybrid_forecast(b, document, c, g)
        figure = document.savefig.call_args.args[0]
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer) for t in figure.texts + [
            tick for ax in figure.axes for tick in ax.get_xticklabels()] if t.get_text()]
        for box in boxes:
            self.assertTrue(figure.bbox.contains(box.x0, box.y0) and figure.bbox.contains(box.x1, box.y1))
        for first, second in itertools.combinations(boxes, 2):
            self.assertFalse(first.overlaps(second))
        medians = [line.get_xdata()[0] for line in figure.axes[1].lines if line.get_marker() == 'D']
        self.assertEqual(medians, [m['median'] for m in c['models']])
        with self.assertRaisesRegex(ValueError, 'snapshots'):
            self.module.hybrid_rows(b, c, dict(g, symbol='OTHER'))
        g['models'][-1]['end'] = b['session']
        with self.assertRaisesRegex(ValueError, 'horizons'):
            self.module.hybrid_rows(b, c, g)

    def test_page_five_distinguishes_overlap_disagreement_and_missing_bands(self):
        with self.fixtures.store_root(self.root), patch.object(self.garch, 'bayes', self.fixtures.bayes):
            s = self.fixtures.quiet(self.garch.train_and_forecast, 'STOCK', card=False)[0]['summary']
        s['models'][0].update(move=(-0.01, 0.03), median=0.0)
        peers = [dict(models=[dict(m, move=band) for m in s['models']])
                 for band in ((-0.01, 0.009), (-0.015, 0.02))]
        peers[0]['models'][2]['move'] = (0.06, 0.07)
        document = Mock()
        self.module.plot_garch_forecast(s, document, *peers)
        figure = document.savefig.call_args.args[0]
        body = ' '.join(text.get_text() for text in figure.texts)
        self.assertIn('3-way overlap   -1.00% to +0.90%', body)
        self.assertIn('Midpoints: 2 up, 1 down', body)
        self.assertIn('FHS 1.14x', body)
        self.assertIn('No 3-way overlap', body)
        self.assertIn('3-way overlap unavailable', body)
        intervals = figure.axes[0].collections
        self.assertEqual(len(intervals), 1)
        np.testing.assert_allclose(intervals[0].get_segments()[0][:, 0], [-0.01, 0.009])

    def test_other_series_earlier_windows_and_batch_runs_skip_the_page(self):
        order, saved, output = self.report('SPX')
        self.assertIn("[bayesian skipped] Unknown ticker 'SPX'", output)
        self.assertIn("[conformal skipped] Unknown ticker 'SPX'", output)
        self.assertIn("[garch skipped] Unknown ticker 'SPX'", output)
        order, saved, output = self.report(days='100d-5d')
        self.assertIn('[bayesian] Skipped: the window ends', output)
        self.assertIn('[conformal] Skipped: the window ends', output)
        self.assertIn('[garch] Skipped: the window ends', output)
        order, saved, output = self.report(batch=True)
        self.assertNotIn('bayesian', output)
        self.assertEqual(order, ['technical', 'candlesticks'])
        self.assertEqual(saved, [])
        self.assertFalse((self.data_root / 'Bayesian').exists())
        self.assertFalse((self.data_root / 'Conformal').exists())
        self.assertFalse((self.data_root / 'GARCH').exists())

    def test_page_draws_the_card_numbers_without_overlaps(self):
        with self.fixtures.store_root(self.root):
            summaries = [self.fixtures.quiet(self.fixtures.bayes.train_and_forecast, ticker, card=False)[0]['summary']
                         for ticker in ('NIFTY', 'STOCK')]
        # NIFTY's forecast session is its weekly expiry, so Weekly repeats A; STOCK's week ends a day later.
        self.assertEqual([summary['models'][-1]['same_as'] for summary in summaries], ['A', None])
        for summary in summaries:
            with self.subTest(symbol=summary['symbol']):
                document = Mock()
                self.module.plot_bayesian_forecast(summary, pdf_pages=document)
                figure = document.savefig.call_args.args[0]
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                texts = [text.get_window_extent(renderer) for text in figure.texts if text.get_text()]
                blocks = texts + [axes.get_tightbbox(renderer) for axes in figure.axes]
                for box in blocks:
                    self.assertTrue(figure.bbox.x0 <= box.x0 and box.x1 <= figure.bbox.x1)
                    self.assertTrue(figure.bbox.y0 <= box.y0 and box.y1 <= figure.bbox.y1)
                for first, second in itertools.combinations(blocks, 2):
                    self.assertFalse(first.overlaps(second))
                for axes in figure.axes:
                    area = axes.get_window_extent(renderer)
                    inside = [text.get_window_extent(renderer) for text in axes.texts if text.get_text()]
                    for box in inside:
                        self.assertTrue(area.x0 - 1 <= box.x0 and box.x1 <= area.x1 + 1)
                    for first, second in itertools.combinations(inside, 2):
                        self.assertFalse(first.overlaps(second))
                scales = [axes for axes in figure.axes if any(line.get_marker() == 'D' for line in axes.get_lines())]
                self.assertEqual(len(scales), len(summary['models']))
                for axes, model in zip(scales, summary['models']):
                    estimate = next(line for line in axes.get_lines() if line.get_marker() == 'D')
                    band, = [bar for bar in axes.patches if abs(bar.get_height() - 0.4) < 1e-9]
                    self.assertAlmostEqual(estimate.get_xdata()[0], model['p'])
                    self.assertAlmostEqual(band.get_x(), model['low'])
                    self.assertAlmostEqual(band.get_width(), model['high'] - model['low'])
                body = ' '.join(text.get_text() for text in figure.texts)
                for model in summary['models']:
                    self.assertIn(f"{model['p']:.1%}", body)
                    self.assertIn(model['tag_reason'], body)
                repeat = summary['models'][-1]['same_as'] == 'A'
                chart, = [axes for axes in figure.axes if axes.get_legend() is not None]
                ranges = [text.get_text().split(':')[0] for text in chart.get_legend().get_texts()
                          if text.get_text().endswith('90% range')]
                self.assertEqual(ranges, ['A = Weekly'] if repeat else ['A', 'Weekly'])
                used = {text.get_text() for axes in figure.axes for text in axes.texts}
                self.assertEqual('none today' in used, repeat)
                self.assertFalse(self.module.plt.get_fignums())


if __name__ == '__main__':
    unittest.main()
