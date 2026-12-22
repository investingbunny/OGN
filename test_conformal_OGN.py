"""Conformal forecasts on the same temporary market store as the Bayesian tests."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_bayesian_OGN as fx

conformal = importlib.import_module('conformal-OGN')


class CalibrationTests(unittest.TestCase):
    def test_recent_misses_count_more_and_small_samples_cannot_claim_a_finite_band(self):
        self.assertEqual(conformal.correction([2.] + [0.] * 29, 10), 0.)
        self.assertEqual(conformal.correction([0.] * 29 + [2.], 10), 2.)
        self.assertTrue(np.isinf(conformal.correction([0.] * 8, 10)))

    def test_training_labels_must_resolve_before_the_first_calibration_decision(self):
        days = np.arange(120)
        rows = fx.bayes.Rows(days, days + 3, np.ones(120), np.ones(120), np.ones(120))
        train, cal = conformal.split_rows(rows, anchor=103, window=100)
        self.assertLess(rows.res[train].max(), rows.dec[cal].min())
        self.assertEqual(rows.res[cal].max(), 102)


class ConformalTests(fx.StoreTestCase):
    def setUp(self):
        super().setUp()
        self.days = fx.build_store(self.data_root, n=580)
        module = patch.object(conformal, 'bayes', fx.bayes)
        module.start()
        self.addCleanup(module.stop)

    def test_forecast_on_truncated_store_and_incremental_update_match_walk_forward(self):
        with fx.store_root(self.root, WINDOW_SESSIONS_WEEK=560):
            full = self.bundle()
            t = full.n_hist - 1
            expected, _ = conformal.walk_forward(full.engine_data(), t, t + 1)
            fx.truncate_store(self.data_root, self.days[t - 1])
            first, _ = fx.quiet(conformal.train_and_forecast, 'nifty', rebuild=True)
            self.assertEqual(first['forecast'], expected[t])
            self.assertFalse(first['forecast']['W']['reason'])
            with patch.object(conformal.lgb, 'train', side_effect=AssertionError('unexpected retrain')):
                updated, _ = fx.quiet(conformal.train_and_forecast, 'NIFTY', bundle=full)
            self.assertEqual(updated['forecast'], expected[t + 1])
            self.assertEqual(updated['forecast']['A']['calibration'], first['forecast']['A']['calibration'] + 1)
            for item in updated['forecast'].values():
                self.assertLessEqual(item['move_low'], item['move_median'])
                self.assertLessEqual(item['move_median'], item['move_high'])

    def test_revisions_refresh_scores_or_refit_only_the_affected_horizon(self):
        with fx.store_root(self.root, WINDOW_SESSIONS_WEEK=560):
            bundle = self.bundle()
            first, _ = fx.quiet(conformal.train_and_forecast, 'NIFTY', bundle=bundle)
            bundle.rows['A'].u[-12:] = 20
            revised, _ = fx.quiet(conformal.train_and_forecast, 'NIFTY', bundle=bundle)
            self.assertEqual(revised['summary']['trained'], [])
            self.assertGreater(revised['forecast']['A']['move_high'], first['forecast']['A']['move_high'])
            bundle.rows['B'].u[-100] += 2
            changed, _ = fx.quiet(conformal.train_and_forecast, 'NIFTY', bundle=bundle)
            self.assertEqual(changed['summary']['trained'], ['B'])
            fresh, _ = fx.quiet(conformal.train_and_forecast, 'NIFTY', bundle=bundle, rebuild=True)
            self.assertEqual(changed['forecast'], fresh['forecast'])
            log = pd.read_csv(self.data_root / 'Conformal' / 'forecasts.csv')
            self.assertEqual(len(log), 3)

    def test_backtest_respects_holdout_and_unresolved_week_without_touching_live_state(self):
        start, end = self.days[-36], self.days[-5]
        period = f'{start:%d%m%Y}-{end:%d%m%Y}'
        with fx.store_root(self.root, WINDOW_SESSIONS_WEEK=560), \
                patch.object(conformal, 'load_cache', side_effect=AssertionError('live state read')):
            with self.assertRaisesRegex(fx.bayes.UserError, '--holdout'):
                fx.quiet(conformal.run_backtest, 'NIFTY', start, end)
            _, output = fx.quiet(conformal.main, ['NIFTY', '--test', period, '--holdout'])
        self.assertIn('Coverage', output)
        pdf, = (self.root / 'charts').glob(f'NIFTY_Conformal_{period}_*.pdf')
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF'))
        result = pd.read_csv(pdf.with_suffix('.csv'))
        self.assertEqual(set(result.group), {'A', 'B', 'W'})
        last_week = result[result.group == 'W'].iloc[-1]
        self.assertEqual(last_week.date, str(end.date()))
        self.assertTrue(np.isfinite(last_week.move_low))
        self.assertTrue(np.isnan(last_week.move))
        self.assertFalse((self.data_root / 'Conformal').exists())


if __name__ == '__main__':
    unittest.main()
