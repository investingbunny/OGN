"""Filtered historical simulation, pre-open updates and standalone backtests."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_bayesian_OGN as fx

garch = importlib.import_module('garch-OGN')


class FilterTests(unittest.TestCase):
    def test_empirical_shocks_and_leverage_change_the_second_day_of_each_path(self):
        state = garch.GJRFilter(mu=0, omega=0.1, alpha=0.1, gamma=0.3, beta=0.5,
                                variance=1.0, shocks=[-1., 1.])
        np.testing.assert_array_equal(state.simulate('NIFTY', '2026-12-18', 1), [-1., 1.])
        # First shock -1 gives variance 1.0; +1 gives 0.7. All four paths have different totals.
        with patch.object(garch, 'WEEKLY_PATHS', 256):
            paths = state.simulate('NIFTY', '2026-12-18', 2)
            np.testing.assert_allclose(np.unique(paths), [-2, 0, 1 - np.sqrt(0.7), 1 + np.sqrt(0.7)], atol=1e-12)
            np.testing.assert_array_equal(paths, state.simulate('NIFTY', '2026-12-18', 2))
        self.assertEqual(state.shocks, [-1., 1.])
        self.assertEqual(state.variance, 1.)


class GarchTests(fx.StoreTestCase):
    def setUp(self):
        super().setUp()
        self.days = fx.build_store(self.data_root, n=580)
        module = patch.object(garch, 'bayes', fx.bayes)
        module.start()
        self.addCleanup(module.stop)

    def test_truncated_store_and_incremental_filter_match_the_causal_replay(self):
        with fx.store_root(self.root), patch.object(fx.bayes, 'read_inputs', side_effect=AssertionError('predictors')):
            full, _ = fx.quiet(fx.bayes.build_bundle, fx.bayes.Store(), 'NIFTY', prices_only=True)
            t = full.n_hist - 1
            expected, _ = garch.walk_forward(full, t - 10, t + 1)
            fx.truncate_store(self.data_root, self.days[t - 1])
            first, _ = fx.quiet(garch.train_and_forecast, 'nifty', rebuild=True)
            self.assertEqual(first['forecast'], expected[t])
            self.assertGreater(first['forecast']['W']['h'], 1)
            with patch.object(garch.GJRFilter, 'fit', side_effect=AssertionError('unexpected refit')):
                same, _ = fx.quiet(garch.train_and_forecast, 'NIFTY')
                updated, _ = fx.quiet(garch.train_and_forecast, 'NIFTY', bundle=full)
            self.assertEqual(same['forecast'], first['forecast'])
            self.assertEqual(updated['summary']['added'], {'A': 1, 'B': 1})
            self.assertEqual(updated['forecast'], expected[t + 1])
            log = pd.read_csv(self.data_root / 'GARCH' / 'forecasts.csv')
            self.assertEqual(len(log), 6)
            self.assertFalse(log.duplicated(['session', 'model']).any())

    def test_revised_return_rebuilds_only_its_filter_and_flat_intraday_returns_are_unavailable(self):
        with fx.store_root(self.root):
            first, _ = fx.quiet(garch.train_and_forecast, 'NIFTY')
            bundle = first['bundle']
            bundle.rows['A'].r[-1] -= 0.04
            changed, _ = fx.quiet(garch.train_and_forecast, 'NIFTY', bundle=bundle)
            self.assertEqual(changed['summary']['trained'], ['A'])
            self.assertNotEqual(first['forecast']['A'], changed['forecast']['A'])
            rebuilt, _ = fx.quiet(garch.train_and_forecast, 'NIFTY', bundle=bundle, rebuild=True)
            self.assertEqual(changed['forecast'], rebuilt['forecast'])
            stock, output = fx.quiet(garch.train_and_forecast, 'STOCK')
            self.assertIn('No variation', output)
            self.assertIsNone(stock['summary']['models'][1]['move'])
            self.assertIsNotNone(stock['summary']['models'][0]['move'])

    def test_cli_backtest_obeys_holdout_and_does_not_read_or_write_live_filters(self):
        period = f'{self.days[-36]:%d%m%Y}-{self.days[-5]:%d%m%Y}'
        with fx.store_root(self.root), patch.object(garch.range_reports, 'load_cache',
                                                    side_effect=AssertionError('live state read')):
            with self.assertRaisesRegex(fx.bayes.UserError, '--holdout'):
                fx.quiet(garch.run_backtest, 'NIFTY', self.days[-36], self.days[-5])
            _, output = fx.quiet(garch.main, ['NIFTY', '--test', period, '--holdout'])
        self.assertIn('Coverage', output)
        pdf, = (self.root / 'charts').glob(f'NIFTY_GARCH_{period}_*.pdf')
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF'))
        frame = pd.read_csv(pdf.with_suffix('.csv'))
        self.assertTrue((frame.move_low <= frame.move_median).all())
        self.assertTrue((frame.move_median <= frame.move_high).all())
        self.assertTrue((frame.sigma_pct > 0).all())
        weekly = frame[frame.group == 'W']
        self.assertTrue((weekly.h > 1).all())
        self.assertTrue(np.isnan(weekly.iloc[-1].move))
        self.assertFalse((self.data_root / 'GARCH').exists())


if __name__ == '__main__':
    unittest.main()
