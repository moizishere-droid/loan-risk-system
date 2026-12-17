"""Monitoring tests exercise scope, aggregate distributions and real Evidently in CI."""
import importlib.util
import os
import unittest
from unittest.mock import patch

os.environ['DATABASE_URL'] = 'sqlite://'
import numpy as np
import pandas as pd
from api import monitoring


def dataset(rows=80):
    data = {field: np.arange(rows, dtype=float) + 10 for field in monitoring.NUMERIC}
    for field in monitoring.CATEGORICAL:
        data[field] = ['A', 'B'] * (rows // 2) + (['A'] if rows % 2 else [])
    return pd.DataFrame(data)


class MonitoringTests(unittest.TestCase):
    def test_insufficient_sample_skips_evidently(self):
        with patch.object(monitoring, 'evidently_scores') as scores:
            result = monitoring.compare(dataset(), dataset(2), 'workspace')
        self.assertEqual(result['status'], 'insufficient_data')
        self.assertEqual(result['current_rows'], 2)
        scores.assert_not_called()

    def test_aggregate_distribution_counts_outside_training(self):
        ref = dataset()
        cur = dataset()
        cur['person_age'] += 500
        dist = monitoring.aggregate_distribution(ref, cur, 'person_age')
        self.assertAlmostEqual(sum(r['current_pct'] for r in dist), 100)
        self.assertEqual(dist[-1]['current_pct'], 100)

    def test_only_allowed_features_are_returned(self):
        frame = dataset().assign(cnic='00000-0000000-0', loan_status=1, loan_int_rate=12)
        self.assertEqual(list(monitoring.clean_frame(frame).columns), monitoring.FEATURES)
        # Match Evidently's serialized report, not the internal metric object.
        fixture = {field: dict(drift_score=.2, stattest_threshold=.1, drift_detected=True,
                               stattest_name='distance') for field in monitoring.FEATURES}
        with patch.object(monitoring, 'evidently_scores', return_value=fixture):
            result = monitoring.compare(frame, frame, 'workspace')
        self.assertEqual(result['drifted_features'], len(monitoring.FEATURES))
        self.assertNotIn('cnic', str(result))
        self.assertNotIn('loan_status', str(result))
        self.assertTrue(result['dataset_drift'])
        self.assertTrue(all(f['threshold'] == monitoring.DISTANCE_THRESHOLD for f in result['factors']))

    def test_real_evidently_detects_deliberate_shift(self):
        if importlib.util.find_spec('evidently') is None:
            if os.getenv('REQUIRE_EVIDENTLY') == '1':
                self.fail('Evidently must be installed for the CI integration test')
            self.skipTest('Evidently not installed locally; required in CI')
        reference = dataset()
        stable = monitoring.compare(reference, reference.copy(), 'holdout')
        self.assertEqual(stable['drifted_features'], 0)
        self.assertTrue(all(f['threshold'] == monitoring.DISTANCE_THRESHOLD for f in stable['factors']))
        shifted = reference.copy()
        shifted['person_age'] += 100
        shifted['loan_intent'] = 'C'
        report = monitoring.compare(reference, shifted, 'simulated')
        by_name = {f['feature']: f for f in report['factors']}
        self.assertEqual(report['features_monitored'], len(monitoring.FEATURES))
        self.assertTrue(by_name['person_age']['drift'])
        self.assertTrue(by_name['loan_intent']['drift'])
