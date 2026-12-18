"""Isolated account-free workspaces; disposable SQLite and fixture inference."""
import hashlib
import importlib
import os
import secrets
import sys
import types
import unittest
from unittest.mock import patch

os.environ['DATABASE_URL'] = 'sqlite://'
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from database import database as db

PAYLOAD = dict(cnic='42101-1234567-1', loan_amnt=10000, loan_grade='A', loan_intent='PERSONAL',
               loan_percent_income=0.2, person_income=50000, person_age=30, person_emp_length=5,
               person_home_ownership='RENT', cb_person_default_on_file='N', cb_person_cred_hist_length=5)


def prediction(inputs, existing=False):
    return {'workflow': 'existing_loan' if existing else 'new_applicant', 'input_data': inputs,
            'prediction_data': {
                'classification': {'decision': 'APPROVED', 'default_probability': 0.084,
                                   'threshold': 0.5, 'reasons_for_default': [dict(feature='rate', readable_name='Interest Rate', feature_value=1.0, shap_impact=0.4, direction='increases default risk')], 'reasons_against_default': [dict(feature='income', readable_name='Annual Income', feature_value=1.0, shap_impact=-0.7, direction='decreases default risk')]},
                'regression': None if existing else {'predicted_interest_rate': 11.2,
                                                     'reasons_high_rate': [dict(feature='grade', readable_name='Loan Grade', feature_value=1.0, shap_impact=0.2, direction='increases interest rate')], 'reasons_low_rate': []},
                'clustering': {'cluster_id': 0, 'cluster_label': 'High Value Borrower',
                               'probabilities': {'High Value Borrower': 0.78, 'Standard Borrower': 0.22}},
                'plain_reasons': {'decision_reasons': ['No previous default.'], 'rate_reasons': []}}}



class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = types.ModuleType('api.model_loader')
        loader.is_loaded = lambda: True
        loader.get_model_status = lambda: {'database': True, 'cls_onnx': True}
        pipeline = types.ModuleType('api.pipeline')
        pipeline.run_new_applicant = prediction
        pipeline.run_existing_loan = lambda inputs: prediction(inputs, True)
        with patch.dict(sys.modules, {'api.model_loader': loader, 'api.pipeline': pipeline}):
            cls.routes = importlib.import_module('api.routes')
        cls.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        event.listen(cls.engine, 'connect', lambda conn, _: conn.execute('PRAGMA foreign_keys=ON'))
        cls.sessions = sessionmaker(bind=cls.engine)
        cls.app = FastAPI()
        cls.app.include_router(cls.routes.router)
        def dependency():
            with cls.sessions() as session:
                yield session
        cls.app.dependency_overrides[cls.routes.get_db] = dependency
        cls.client = TestClient(cls.app)

    def setUp(self):
        db.Base.metadata.drop_all(self.engine)
        db.Base.metadata.create_all(self.engine)

    @staticmethod
    def scope():
        return {'X-Workspace-Key': secrets.token_urlsafe(32)}

    def test_no_account_tables_or_routes(self):
        self.assertEqual(set(inspect(self.engine).get_table_names()), {
            'workspace_applicants', 'workspace_predictions', 'workspace_inputs',
            'workspace_explanations', 'model_metadata'})
        self.assertEqual(self.client.post('/auth/register', json={}).status_code, 404)
        self.assertEqual(self.client.get('/auth/me').status_code, 404)

    def test_no_unscoped_data(self):
        for method, path, body in [
            ('GET', '/stats', None), ('GET', '/applicant/' + PAYLOAD['cnic'], None),
            ('POST', '/assessment-history', {'cnic': PAYLOAD['cnic']}),
            ('POST', '/predict/new', PAYLOAD)]:
            self.assertEqual(self.client.request(method, path, json=body).status_code, 422)

    def test_monitoring_scope_and_latest_per_applicant(self):
        one, two = self.scope(), self.scope()
        self.client.post('/predict/new', headers=one, json=PAYLOAD)
        self.client.post('/predict/new', headers=one, json={**PAYLOAD, 'person_income': 60000})
        self.client.post('/predict/new', headers=two, json=PAYLOAD)
        resp = self.client.post('/monitoring/drift', headers=one)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()['current_rows'], 1)
        empty = self.client.post('/monitoring/drift', headers=self.scope())
        self.assertEqual(empty.json()['current_rows'], 0)
        self.assertEqual(self.client.post('/monitoring/drift').status_code, 422)
        from api.monitoring import workspace_inputs
        with self.sessions() as session:
            frame = workspace_inputs(session, hashlib.sha256(one['X-Workspace-Key'].encode()).hexdigest())
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]['person_income'], 60000)
        self.assertNotIn('cnic', frame.columns)

    def test_calibration_scope_bins_and_read_only(self):
        from api.calibration import summarize_calibration
        fixture = {'status': 'ready', 'source': 'holdout',
                   **summarize_calibration([0, 1], [.1, .9], 5)}
        self.assertEqual(self.client.post('/monitoring/calibration').status_code, 422)
        one = self.scope()
        self.assertEqual(self.client.post('/monitoring/calibration?bins=4', headers=one).status_code, 422)
        with patch('api.calibration.run_calibration', return_value=fixture) as run:
            response = self.client.post('/monitoring/calibration?bins=5', headers=one)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), fixture)
        run.assert_called_once_with(5)
        self.assertEqual(self.client.get('/stats', headers=one).json()['total'], 0)

    def test_workflows_read_only_history_and_isolation(self):
        one, two = self.scope(), self.scope()
        path = '/applicant/' + PAYLOAD['cnic']
        result = self.client.post('/predict/new', headers=one, json=PAYLOAD)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.client.get(path, headers=two).status_code, 404)
        self.assertEqual(self.client.post('/assessment-history', headers=two, json={'cnic': PAYLOAD['cnic']}).json(), {'assessments': []})
        self.assertEqual(self.client.get('/stats', headers=two).json()['total'], 0)
        second = self.client.post('/predict/existing', headers=one,
            json={**PAYLOAD, 'loan_int_rate': 12, 'loan_amnt': 20000})
        self.assertEqual(second.status_code, 200, second.text)
        profile = self.client.get(path, headers=one).json()
        self.assertEqual(profile['total_visits'], 2)
        self.assertEqual(profile['last_loan_amnt'], 20000)
        self.assertEqual(profile['last_interest_rate'], 12)
        self.assertEqual(profile['last_visit']['inputs']['cb_person_cred_hist_length'], 5)
        history = self.client.post('/assessment-history', headers=one, json={'cnic': PAYLOAD['cnic']}).json()['assessments']
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]['interest_rate'], 12)
        self.assertEqual(history[0]['assessed_by'], 'Demo workspace')
        self.assertEqual(self.client.delete(path, headers=one).status_code, 403)
        self.assertEqual(self.client.post('/predict/new', headers=two, json=PAYLOAD).status_code, 200)
        self.assertEqual(self.client.get(path, headers=two).json()['total_visits'], 1)
        self.assertEqual(self.client.get(path, headers=one).json()['total_visits'], 2)

    def test_legacy_table_never_queried(self):
        with self.engine.begin() as conn:
            conn.execute(text('CREATE TABLE IF NOT EXISTS applicants (cnic VARCHAR(15))'))
            conn.execute(text("INSERT INTO applicants VALUES ('42101-1234567-1')"))
        try:
            self.assertEqual(self.client.get('/applicant/' + PAYLOAD['cnic'], headers=self.scope()).status_code, 404)
        finally:
            with self.engine.begin() as conn:
                conn.execute(text('DROP TABLE applicants'))

    def test_normalization_and_atomic_rollback(self):
        headers = self.scope()
        response = self.client.post('/predict/new', headers=headers, json={**PAYLOAD, 'cnic': '4210112345671'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get('/applicant/' + PAYLOAD['cnic'], headers=headers).status_code, 200)
        with self.sessions() as session:
            data = prediction(PAYLOAD)
            scope = hashlib.sha256(headers['X-Workspace-Key'].encode()).hexdigest()
            with patch.object(db, 'save_explanation', side_effect=RuntimeError('test rollback')):
                with self.assertRaises(RuntimeError):
                    db.save_full_prediction(session, '99999-0000000-0', data['prediction_data'], PAYLOAD, [], scope)
            self.assertEqual(session.query(db.Applicant).count(), 1)
            self.assertEqual(session.query(db.Prediction).count(), 1)
            self.assertEqual(session.query(db.Applicant).one().workspace_key, scope)


if __name__ == '__main__':
    unittest.main()
