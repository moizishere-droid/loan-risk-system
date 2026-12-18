"""Read-only assessment of the deployed classifier on its labelled held-out set.

No calibrator is fitted, no predictions are saved, and no applicant records are read.
"""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / 'data/splits/X_test_cls.csv'
OUTCOME_PATH = ROOT / 'data/splits/y_test_cls.csv'
BIN_OPTIONS = (5, 10, 20)


def summarize_calibration(outcomes, probabilities, bins=5):
    """Brier score, equal-width ECE and aggregates, including empty bins.

    Bins are [lower, upper), except that the final bin also includes 1.0.
    ECE is a sample-weighted absolute difference; the signed gap is observed
    default rate minus mean predicted probability. All rates use 0–1 units.
    """
    if bins not in BIN_OPTIONS:
        raise ValueError('Choose 5, 10 or 20 probability bins.')
    y = np.asarray(outcomes, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError('Outcomes and probabilities must be aligned nonempty vectors.')
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Probabilities must be finite and between zero and one.')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Outcomes must be binary default labels.')

    # Multiplication puts exact decimal boundaries into the bin starting there.
    membership = np.minimum(np.floor(p * bins).astype(int), bins - 1)
    rows = []
    weighted_error = 0.0
    for index in range(bins):
        selected = membership == index
        count = int(selected.sum())
        row = {'lower': index / bins, 'upper': (index + 1) / bins,
               'count': count, 'defaults': int(y[selected].sum()),
               'mean_prediction': None, 'observed_default_rate': None, 'gap': None}
        if count:
            mean = float(p[selected].mean())
            observed = float(y[selected].mean())
            gap = observed - mean
            row.update(mean_prediction=mean, observed_default_rate=observed, gap=gap)
            weighted_error += count * abs(gap)
        rows.append(row)

    return {'rows': int(len(y)), 'bin_count': bins,
            'brier_score': float(np.mean((p - y) ** 2)),
            'ece': weighted_error / len(y), 'mean_prediction': float(p.mean()),
            'observed_default_rate': float(y.mean()), 'bands': rows}


@lru_cache(maxsize=1)
def heldout_predictions():
    """Use exactly the loaded classifier, fitted transformers and release inputs.

    The holdout contains recorded interest rates (with training-fitted imputation
    for missing rates). It evaluates the classifier, not the new-applicant chain
    that feeds the regression model's predicted rate into the classifier.
    """
    from api.model_loader import (get_cls_session, get_cls_pipeline,
                                  get_cls_fe_pipeline, get_cls_features, is_loaded)

    if not is_loaded():
        raise RuntimeError('Models are not loaded.')
    raw = pd.read_csv(INPUT_PATH)
    target = pd.read_csv(OUTCOME_PATH)
    if target.columns.tolist() != ['loan_status'] or 'loan_status' in raw.columns:
        raise ValueError('Unexpected holdout feature or target schema.')
    outcomes = target['loan_status'].to_numpy(dtype=np.float64)
    if len(raw) != len(outcomes) or not len(outcomes) or set(outcomes) != {0., 1.}:
        raise ValueError('The labelled holdout is incomplete or misaligned.')

    engineered = get_cls_fe_pipeline().transform(get_cls_pipeline().transform(raw))
    if (engineered.columns.tolist() != get_cls_features() or
            len(engineered) != len(raw) or not engineered.index.equals(raw.index) or
            not np.isfinite(engineered.to_numpy()).all()):
        raise ValueError('Holdout features do not match the deployed classifier contract.')
    model = get_cls_session()
    outputs = model.run(None, {model.get_inputs()[0].name: engineered.to_numpy(dtype=np.float32)})
    probabilities = np.asarray([row[1] for row in outputs[1]], dtype=np.float64)
    # Validate once before caching; callers cannot mutate these arrays.
    summarize_calibration(outcomes, probabilities)
    outcomes.setflags(write=False)
    probabilities.setflags(write=False)
    return outcomes, probabilities


@lru_cache(maxsize=len(BIN_OPTIONS))
def run_calibration(bins=5):
    """Compute aggregate metrics on demand, reusing the fixed holdout predictions."""
    if bins not in BIN_OPTIONS:
        raise ValueError('Choose 5, 10 or 20 probability bins.')
    outcomes, predictions = heldout_predictions()
    return {'status': 'ready', 'source': 'holdout', 'workflow': 'classifier_recorded_rate',
            'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            **summarize_calibration(outcomes, predictions, bins)}
