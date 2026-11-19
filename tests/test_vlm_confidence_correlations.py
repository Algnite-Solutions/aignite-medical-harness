"""Numerical checks for the offline, patient-level correlation analysis."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import pearsonr, spearmanr

MODULE = Path(__file__).resolve().parents[1] / 'scripts/analyze_vlm_confidence_correlations.py'
spec = importlib.util.spec_from_file_location('confidence_correlations', MODULE)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class CorrelationTests(unittest.TestCase):
    def points(self, x, y):
        return [dict(confidence=a, accuracy=b, complete_eight=True) for a, b in zip(x, y)]

    def test_linear_fit_and_direction(self):
        result = analysis.basic(self.points([.1, .2, .3, .4], [.8, .6, .4, .2]))
        self.assertAlmostEqual(result['pearson_r'], -1)
        self.assertAlmostEqual(result['spearman_rho'], -1)
        self.assertAlmostEqual(result['slope'], -2)
        self.assertAlmostEqual(result['intercept'], 1)
        self.assertAlmostEqual(result['r_squared'], 1)

    def test_ties_agree_with_scipy(self):
        x, y = [.2, .3, .3, .9, .7, .4], [0, 0, 0, .8, .5, 0]
        result = analysis.basic(self.points(x, y))
        self.assertAlmostEqual(result['pearson_r'], pearsonr(x, y).statistic)
        self.assertAlmostEqual(result['spearman_rho'], spearmanr(x, y).statistic)

    def test_constants_are_undefined_not_zero(self):
        result = analysis.basic(self.points([.2, .3, .4], [0, 0, 0]))
        self.assertIsNone(result['pearson_r'])
        self.assertIsNone(result['spearman_rho'])
        self.assertIsNone(result['r_squared'])
        self.assertEqual(result['slope'], 0)
        self.assertIsNone(analysis.basic([])['slope'])

    def test_missing_denominators_and_paired_sensitivity(self):
        rows = [dict(scores={'m': .9}, correct=1), dict(scores={'m': .3}, correct=None),
                dict(scores={'m': None}, correct=0), dict(scores={'m': float('nan')}, correct=0)]
        data = [dict(case_id='case1', rows=rows)]
        point = analysis.points_for(data, 'm')[0]
        self.assertAlmostEqual(point['confidence'], .6)
        self.assertAlmostEqual(point['accuracy'], 1/3)
        self.assertEqual(point['confidence_samples'], 2)
        self.assertEqual(point['labeled'], 3)
        paired = analysis.points_for(data, 'm', paired=True)[0]
        self.assertEqual(paired['accuracy'], 1)
        self.assertEqual(paired['confidence'], .9)
        self.assertEqual(analysis.points_for(data, 'm', complete_only=True), [])

    def test_minmax_scaling_does_not_change_correlation(self):
        x = np.array([.81, .82, .95, .95, .99])
        y = np.array([0, .125, .25, .5, .875])
        result = analysis.basic(self.points(x, y))
        scaled = analysis.basic(self.points((x-x.min())/np.ptp(x), (y-y.min())/np.ptp(y)))
        for key in ['pearson_r', 'spearman_rho']:
            self.assertAlmostEqual(result[key], scaled[key])

    def test_bh_adjustment_with_missing_test(self):
        adjusted = analysis.bh_adjust([.01, .04, .03, None])
        for value, expected in zip(adjusted[:3], [.03, .04, .04]):
            self.assertAlmostEqual(value, expected)
        self.assertIsNone(adjusted[3])

    def test_bootstrap_and_permutation_reproducible(self):
        points = self.points(np.linspace(.1, .9, 12), np.linspace(0, 1, 12))
        result = analysis.analyze(points, permutations=1000, bootstraps=500, seed=17)
        repeat = analysis.analyze(points, permutations=1000, bootstraps=500, seed=17)
        self.assertEqual(result, repeat)
        self.assertLess(result['pearson_permutation_p'], .01)
        self.assertAlmostEqual(result['pearson_case_bootstrap_95']['low'], 1)


if __name__ == '__main__':
    unittest.main()
