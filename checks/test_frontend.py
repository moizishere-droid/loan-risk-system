"""Account-free UI tests using a disposable actual API fixture."""
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from checks import test_workspace
PAYLOAD = test_workspace.PAYLOAD
from frontend.tables import csv_data

APP = str(Path(__file__).resolve().parents[1] / 'frontend' / 'app.py')


class FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_workspace.WorkspaceTests.setUpClass()

    def setUp(self):
        test_workspace.WorkspaceTests('test_no_account_tables_or_routes').setUp()
        def request(method, url, **kwargs):
            kwargs.pop('timeout', None)
            return test_workspace.WorkspaceTests.client.request(method, url.split(':8000')[-1], **kwargs)
        mock = patch('requests.request', side_effect=request)
        self.request = mock.start()
        self.addCleanup(mock.stop)
        self.ui = AppTest.from_file(APP).run(timeout=20)
        self.assertFalse(self.ui.exception)

    def button(self, label):
        return next(b for b in self.ui.button if b.label == label)

    def text(self, label):
        return next(t for t in self.ui.text_input if t.label == label)

    def workspace(self):
        self.button('Workspace').click().run()
        self.assertFalse(self.ui.exception)

    def assess(self):
        self.text('CNIC').set_value(PAYLOAD['cnic'])
        next(b for b in self.ui.button if b.label.startswith('Run assessment')).click().run()
        self.assertFalse(self.ui.exception)

    def test_landing_and_navigation(self):
        self.request.assert_not_called()
        self.assertEqual(self.ui.session_state['page'], 'Home')
        self.assertEqual(len(self.ui.button), 4)
        self.workspace()
        self.assertEqual(len([b for b in self.ui.button if b.key and b.key.startswith('nav_')]), 5)
        self.ui.button(key='theme_toggle').click().run()
        self.assertEqual(self.ui.session_state['appearance'], 'Dark')
        self.button('Home').click().run()
        self.assertEqual(self.ui.session_state['page'], 'Home')
        self.assertEqual(len(self.ui.button), 4)

    def test_both_prediction_forms_and_results(self):
        self.workspace()
        self.text('CNIC').set_value('invalid')
        next(b for b in self.ui.button if b.label.startswith('Run assessment')).click().run()
        self.assertTrue(self.ui.error)
        self.assess()
        self.assertTrue(any('Approved' in s.value for s in self.ui.success))
        self.assertTrue(any('lr-table shap' in item.value for item in self.ui.markdown))
        self.assertFalse(any('Search table' in i.label for i in self.ui.text_input))
        self.button('Existing Loan').click().run()
        self.assess()
        self.assertTrue(any(m.label == 'Assigned rate' and m.value == '12.00%' for m in self.ui.metric))

    def test_profile_and_bank_assessment_lookup(self):
        self.workspace()
        self.assess()
        self.button('Applicant Profile').click().run()
        self.text('Applicant CNIC').set_value(PAYLOAD['cnic'])
        self.button('Find applicant').click().run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any('lr-table kv' in m.value for m in self.ui.markdown))
        self.button('Bank Assessment History').click().run()
        self.text('Applicant CNIC').set_value(PAYLOAD['cnic'])
        self.button('Find assessments').click().run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any('lr-table history' in m.value for m in self.ui.markdown))
        self.ui.run()
        self.assertTrue(any('lr-table history' in m.value for m in self.ui.markdown))
        self.assertFalse(any('Search table' in i.label for i in self.ui.text_input))

    def test_fresh_browser_starts_home_and_has_no_previous_records(self):
        self.workspace()
        self.assess()
        other = AppTest.from_file(APP).run(timeout=20)
        self.assertEqual(other.session_state['page'], 'Home')
        next(b for b in other.button if b.label == 'Workspace').click().run()
        next(b for b in other.button if b.label == 'Applicant Profile').click().run()
        next(i for i in other.text_input if i.label == 'Applicant CNIC').set_value(PAYLOAD['cnic'])
        next(b for b in other.button if b.label == 'Find applicant').click().run()
        self.assertTrue(any('No applicant found' in e.value for e in other.error))

    def test_monitoring_page_and_sample_guard(self):
        self.workspace()
        self.button('Model Monitoring').click().run()
        self.assertFalse(self.ui.exception)
        self.button('Run drift analysis').click().run(timeout=20)
        self.assertFalse(self.ui.exception)
        self.assertTrue(any('Not enough data' in item.value for item in self.ui.info))

    def test_monitoring_renders_aggregate_report(self):
        self.workspace()
        self.button('Model Monitoring').click().run()
        self.ui.selectbox(key='monitoring_source').set_value('Simulated shift (demo)').run()
        fixture = {'status': 'ready', 'source': 'simulated', 'reference_rows': 1000,
                   'current_rows': 1000, 'features_monitored': 1, 'drifted_features': 1,
                   'dataset_drift': True, 'generated_at': '2026-12-17T12:00:00+00:00',
                   'factors': [{'label': 'Age', 'score': 0.5, 'threshold': 0.1, 'drift': True,
                                'method': 'Wasserstein', 'distribution': [
                                    {'label': 'Under 30', 'reference_pct': 70, 'current_pct': 10}]}]}
        with patch('api.monitoring.run_drift', return_value=fixture):
            self.button('Run drift analysis').click().run(timeout=20)
        self.assertFalse(self.ui.exception)
        self.assertTrue(any(m.label == 'Dataset drift' and m.value == 'Detected' for m in self.ui.metric))
        self.assertTrue(any('lr-table history' in item.value for item in self.ui.markdown))
        self.assertTrue(any('drift-chart' in item.value for item in self.ui.markdown))

    def test_calibration_tab_and_selected_bins(self):
        from api.calibration import summarize_calibration
        self.workspace()
        self.button('Model Monitoring').click().run()
        self.ui.radio(key='monitoring_view').set_value('Probability calibration').run()
        self.assertFalse(self.ui.exception)
        fixture = {'status': 'ready', 'source': 'holdout', 'generated_at': '2026-12-18T00:00:00+00:00',
                   **summarize_calibration([0, 1], [.1, .9], 5)}
        with patch('api.calibration.run_calibration', return_value=fixture):
            self.button('Run calibration assessment').click().run(timeout=20)
        self.assertFalse(self.ui.exception)
        self.assertTrue(any(m.label == 'Brier score' and m.value == '0.0100' for m in self.ui.metric))
        self.assertTrue(any('calibration-legend' in item.value for item in self.ui.markdown))
        self.assertTrue(any('Calibration by probability band' in item.value for item in self.ui.markdown))
        self.ui.selectbox(key='calibration_bins').set_value('10 equal-width bins').run()
        self.assertFalse(self.ui.exception)
        self.assertFalse(any(m.label == 'Brier score' for m in self.ui.metric))
        self.ui.radio(key='monitoring_view').set_value('Data drift').run()
        self.assertFalse(self.ui.exception)
        self.button('Run drift analysis')

    def test_csv_formula_safety(self):
        csv = csv_data(['A','B'], [['=1+1', -0.25]])
        self.assertIn("'=1+1,-0.25", csv)


if __name__ == '__main__':
    unittest.main()
