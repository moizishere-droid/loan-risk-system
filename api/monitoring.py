"""On-demand, aggregate input drift monitoring for the demo workspace."""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import math
import os

import numpy as np
import pandas as pd
from sqlalchemy import func
from database.database import Applicant, Input, Prediction

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / 'data/splits/X_train_cls.csv'
HOLDOUT_PATH = ROOT / 'data/splits/X_test_cls.csv'
MIN_ROWS = 30
MAX_ROWS = 1000
DISTANCE_THRESHOLD = 0.1
NUMERIC = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt',
           'loan_percent_income', 'cb_person_cred_hist_length']
CATEGORICAL = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
FEATURES = NUMERIC + CATEGORICAL
LABELS = {'person_age': 'Age', 'person_income': 'Annual income',
          'person_emp_length': 'Employment length', 'loan_amnt': 'Loan amount',
          'loan_percent_income': 'Loan-to-income ratio', 'cb_person_cred_hist_length': 'Credit history length',
          'person_home_ownership': 'Home ownership', 'loan_intent': 'Loan purpose',
          'loan_grade': 'Loan grade', 'cb_person_default_on_file': 'Previous default'}
# No monitoring calls or imports occur during assessment inference.
os.environ.setdefault('DO_NOT_TRACK', '1')


def workspace_inputs(db, scope):
    """Read only the latest input of each distinct applicant in this workspace."""
    newest = (db.query(func.max(Prediction.id).label('prediction_id'))
              .join(Applicant, Applicant.id == Prediction.applicant_id)
              .filter(Applicant.workspace_key == scope)
              .group_by(Prediction.applicant_id).subquery())
    rows = (db.query(*(getattr(Input, field) for field in FEATURES))
            .join(newest, newest.c.prediction_id == Input.prediction_id)
            .order_by(Input.prediction_id.desc()).limit(MAX_ROWS).all())
    return pd.DataFrame(rows, columns=FEATURES)


def clean_frame(frame):
    """Identical types and columns, no identifiers, targets or assigned/predicted rates."""
    frame = frame.loc[:, FEATURES].copy()
    for field in NUMERIC:
        frame[field] = pd.to_numeric(frame[field], errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    for field in CATEGORICAL:
        frame[field] = frame[field].where(frame[field].notna(), np.nan)
        frame[field] = frame[field].map(lambda v: str(v).strip().upper() if pd.notna(v) else np.nan)
    return frame.dropna().reset_index(drop=True)


def load_sample(path):
    sample = pd.read_csv(path, usecols=FEATURES)
    sample = clean_frame(sample)
    return sample.sample(n=min(MAX_ROWS, len(sample)), random_state=42).reset_index(drop=True)


def aggregate_distribution(reference, current, field):
    """Compact percentage histograms with open-ended boundary bins."""
    a, b = reference[field], current[field]
    if field in NUMERIC:
        cuts = np.unique(a.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy())
        # Open-ended bins preserve outliers that are outside the training range.
        bins = np.concatenate(([-np.inf], cuts, [np.inf]))
        left = np.histogram(a, bins=bins)[0] / len(a)
        right = np.histogram(b, bins=bins)[0] / len(b)
        labels = [f'< {cuts[0]:,.3g}'] if len(cuts) else ['All values']
        if len(cuts):
            labels += [f'{x:,.3g} to < {y:,.3g}' for x, y in zip(cuts, cuts[1:])]
            labels.append(f'>= {cuts[-1]:,.3g}')
    else:
        labels = sorted(set(a) | set(b))
        left = a.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
        right = b.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
    return [{'label': str(label), 'reference_pct': round(float(x) * 100, 2),
             'current_pct': round(float(y) * 100, 2)}
            for label, x, y in zip(labels, left, right)]


def evidently_scores(reference, current):
    """Evidently's version-pinned statistical distance metrics (not hand-built scores)."""
    from evidently import ColumnMapping
    from evidently.metrics import DataDriftTable
    from evidently.report import Report

    report = Report(metrics=[DataDriftTable(
        columns=FEATURES, num_stattest='wasserstein',
        cat_stattest='jensenshannon', stattest_threshold=DISTANCE_THRESHOLD)])
    mapping = ColumnMapping(target=None, prediction=None, datetime=None,
                            numerical_features=NUMERIC, categorical_features=CATEGORICAL)
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    result = report.as_dict()['metrics'][0]['result']['drift_by_columns']
    return result


def compare(reference, current, source):
    reference, current = clean_frame(reference), clean_frame(current)
    if len(reference) < MIN_ROWS:
        raise ValueError('The reference is incomplete.')
    if len(current) < MIN_ROWS:
        return {'status': 'insufficient_data', 'source': source, 'current_rows': len(current),
                'minimum_rows': MIN_ROWS}
    scores = evidently_scores(reference, current)
    factors = []
    for field in FEATURES:
        data = scores[field]
        score = float(data['drift_score'])
        if not math.isfinite(score):
            raise ValueError('A drift metric was not finite.')
        factors.append({'feature': field, 'label': LABELS[field], 'score': score,
                        'threshold': float(data['stattest_threshold']), 'drift': bool(data['drift_detected']),
                        'method': data['stattest_name'],
                        'distribution': aggregate_distribution(reference, current, field)})
    drifted = sum(f['drift'] for f in factors)
    return {'status': 'ready', 'source': source, 'reference_rows': len(reference),
            'current_rows': len(current), 'features_monitored': len(factors),
            'drifted_features': drifted, 'dataset_drift': drifted / len(factors) >= 0.5,
            'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'factors': factors}


@lru_cache(maxsize=1)
def reference_sample():
    return load_sample(REFERENCE_PATH)


@lru_cache(maxsize=2)
def demo_report(source):
    sample = load_sample(HOLDOUT_PATH)
    if source == 'simulated':
        # Deliberate fictional modifications to illustrate drift, not production measurements.
        sample['person_age'] = (sample['person_age'] + 15).clip(upper=99)
        sample['person_income'] *= 2
        sample['loan_amnt'] *= 1.5
        sample['loan_percent_income'] = sample['loan_amnt'] / sample['person_income']
        sample['loan_intent'] = 'VENTURE'
        sample['loan_grade'] = 'F'
    return compare(reference_sample(), sample, source)


def run_drift(db, scope, source):
    if source in ('holdout', 'simulated'):
        return demo_report(source)
    current = clean_frame(workspace_inputs(db, scope))
    if len(current) < MIN_ROWS:
        return {'status': 'insufficient_data', 'source': source, 'current_rows': len(current),
                'minimum_rows': MIN_ROWS}
    return compare(reference_sample(), current, source)
