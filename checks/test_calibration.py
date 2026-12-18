"""Probability reliability metrics and input validation (no live services)."""
import math
import unittest

import numpy as np
from sklearn.metrics import brier_score_loss
from api.calibration import summarize_calibration


class CalibrationTests(unittest.TestCase):
    def test_exactly_calibrated_group(self):
        report = summarize_calibration([0, 1, 0, 1], [0.5] * 4)
        self.assertEqual(report['ece'], 0)
        self.assertEqual(report['brier_score'], 0.25)
        self.assertEqual(report['bands'][2]['count'], 4)
        self.assertIsNone(report['bands'][0]['mean_prediction'])

    def test_weighted_ece_and_brier(self):
        y, p = [0, 0, 1, 1], [0.1, 0.1, 0.6, 0.9]
        report = summarize_calibration(y, p, 5)
        self.assertAlmostEqual(report['brier_score'], brier_score_loss(y, p))
        self.assertAlmostEqual(report['ece'], (2 * .1 + .4 + .1) / 4)
        self.assertEqual(sum(b['count'] for b in report['bands']), 4)
        self.assertEqual(sum(b['defaults'] for b in report['bands']), 2)
        self.assertAlmostEqual(report['bands'][0]['gap'], -.1)
        self.assertAlmostEqual(report['bands'][3]['gap'], .4)

    def test_inclusive_endpoints_and_empty_bins(self):
        for bins in (5, 10, 20):
            report = summarize_calibration([0, 1, 1], [0, 1 / bins, 1], bins)
            self.assertEqual(report['bands'][0]['count'], 1)
            self.assertEqual(report['bands'][1]['count'], 1)
            self.assertEqual(report['bands'][-1]['count'], 1)
            self.assertEqual(len(report['bands']), bins)
            self.assertEqual(sum(b['count'] for b in report['bands']), 3)
            empty = report['bands'][2]
            self.assertEqual(empty['count'], 0)
            self.assertIsNone(empty['observed_default_rate'])
            self.assertIsNone(empty['gap'])
            self.assertTrue(math.isfinite(report['ece']))

    def test_invalid_inputs_rejected(self):
        for y, p, bins in [([], [], 5), ([1], [.1, .2], 5), ([2], [.5], 5),
                           ([np.nan], [.5], 5), ([0], [-.1], 5), ([1], [1.1], 5),
                           ([1], [np.nan], 5), ([1], [np.inf], 5), ([1], [.7], 4),
                           ([[0, 1]], [[.1, .9]], 5)]:
            with self.subTest(y=y, p=p, bins=bins), self.assertRaises(ValueError):
                summarize_calibration(y, p, bins)


if __name__ == '__main__':
    unittest.main()
