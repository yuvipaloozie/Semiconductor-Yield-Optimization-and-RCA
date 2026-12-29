import json
import unittest

import numpy as np
import pandas as pd

from src.evaluation import POLICIES, counts, replay, select_cutoff
from src.preprocessing import ROOT, fit_preprocessor, load_records, transform
from src.reporting import tables


class EvaluationTests(unittest.TestCase):
    def test_calendar(self):
        x, y, time, fixed = load_records()
        self.assertEqual((x.shape, int(y.sum()), fixed), ((1567, 590), 104, 582))
        self.assertTrue(time.is_monotonic_increasing)

    def test_training_only(self):
        fit = pd.DataFrame({'a':[1., 2., 3.], 'dead':[1., 1., 1.]})
        imp = fit_preprocessor(fit)
        late = pd.DataFrame({'a':[np.nan, 9000.], 'dead':[3., 5.]})
        self.assertEqual(list(imp.feature_names_in_), ['a'])
        self.assertEqual(transform(imp, late).iloc[0, 0], 2.)

    def test_cutoff_and_ties(self):
        self.assertEqual(select_cutoff([0, 0], np.array([.1, .4])), 1.01)
        self.assertEqual(select_cutoff([1, 1], np.array([0., .2])), 1.01)
        self.assertEqual(select_cutoff([0]*9+[1], np.arange(10)/10), .9)
        steps = list(replay(np.zeros(100), np.arange(31)))
        self.assertEqual([i for i, (_, _, flag) in enumerate(steps, 1) if flag], [11, 21, 31])
        self.assertFalse(any(flag for _, _, flag in replay(np.ones(100), np.ones(20))))

    def test_report_parity(self):
        m = json.loads((ROOT/'reports/metrics.json').read_text())
        rows = pd.read_csv(ROOT/'reports/predictions.csv', parse_dates=['time'], float_precision='round_trip')
        self.assertEqual(len(rows), 949)
        self.assertTrue(rows.row.is_unique)
        self.assertTrue(rows.time.is_monotonic_increasing)
        self.assertTrue(rows.alarm.equals((rows.score > rows.cutoff) & rows.available))

        for key in POLICIES:
            self.assertEqual(counts(rows.actual, rows[key]), m[key])
            for fold in m['folds']:
                sub = rows[rows.period==fold['period']]
                self.assertTrue(sub.fixed.equals(sub.score >= fold['fixed_cutoff']))
                self.assertTrue((10*sub.alarm.cumsum().values < np.arange(1,len(sub)+1)).all())
                rolling = sub.score.rolling(100).apply(lambda a: np.sort(a)[-11], raw=True).shift()
                np.testing.assert_allclose(sub.cutoff.iloc[100:], rolling.iloc[100:])
                self.assertEqual(counts(sub.actual, sub[key]), fold[key])
        self.assertIn(tables(m), (ROOT/'README.md').read_text(encoding='utf8'))
