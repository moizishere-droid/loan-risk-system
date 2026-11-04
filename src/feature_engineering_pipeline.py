"""Feature formulas verified in notebook/06_feature_engineering.ipynb."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class NotebookFeatureEngineer(BaseEstimator, TransformerMixin):
    """Preserve the exact feature space expected by the trained models."""
    def __init__(self, artifacts, task='cls'):
        self.artifacts = artifacts
        self.task = task

    def fit(self, X, y=None):
        raise RuntimeError('Use the fitted notebook artifacts; do not refit at inference')

    def transform(self, X):
        x = X.copy()
        # These formulas use standardized values because that is how the notebook
        # trained the current models. They are statistical features, not dollar ratios.
        # A future change to physical-unit ratios requires retraining all models.
        def divide(numerator, denominator):
            return numerator.div(denominator.replace(0, np.nan)).replace([np.inf,-np.inf],np.nan).fillna(0)
        x['income_to_loan_ratio'] = divide(x['person_income'], x['loan_amnt'])
        x['loan_to_age_ratio'] = divide(x['loan_amnt'], x['person_age'])
        x['income_per_emp_year'] = divide(x['person_income'], x['person_emp_length'] + 1)
        interaction = 'loan_int_rate' if self.task == 'cls' else 'loan_amnt'
        x[f'loan_grade_x_{interaction}'] = x['loan_grade'] * x[interaction]
        x['loan_grade_x_loan_percent_income'] = x['loan_grade'] * x['loan_percent_income']
        x['person_age_x_person_emp_length'] = x['person_age'] * x['person_emp_length']
        x['debt_burden_score'] = divide(x['loan_amnt'] * x['loan_grade'], x['person_income'] + 1)
        scaler = self.artifacts[f'scaler_{self.task}_fe']
        scaled = list(scaler.feature_names_in_)
        x[scaled] = scaler.transform(x[scaled])
        final = self.artifacts[f'final_features_{self.task}']
        result = x[final]
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError('Feature transformation produced non-finite values')
        return result


FINAL_FEATURES = {'cls': ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_default_on_file', 'person_home_ownership_MORTGAGE', 'person_home_ownership_OWN', 'person_home_ownership_RENT', 'loan_intent_DEBTCONSOLIDATION', 'loan_intent_EDUCATION', 'loan_intent_HOMEIMPROVEMENT', 'loan_intent_MEDICAL', 'loan_intent_PERSONAL', 'loan_intent_VENTURE', 'income_to_loan_ratio', 'loan_to_age_ratio', 'income_per_emp_year', 'loan_grade_x_loan_int_rate', 'loan_grade_x_loan_percent_income', 'person_age_x_person_emp_length', 'debt_burden_score'], 'reg': ['person_age', 'person_income', 'person_emp_length', 'loan_grade', 'loan_amnt', 'loan_percent_income', 'person_home_ownership_MORTGAGE', 'person_home_ownership_OWN', 'person_home_ownership_RENT', 'income_to_loan_ratio', 'loan_to_age_ratio', 'income_per_emp_year', 'loan_grade_x_loan_amnt', 'loan_grade_x_loan_percent_income', 'person_age_x_person_emp_length', 'debt_burden_score']}


def fit_feature_artifacts(training):
    """Fit engineered-feature scaling only on the processed training rows."""
    from sklearn.preprocessing import StandardScaler
    artifacts={}
    class Identity:
        def __init__(self,names):self.feature_names_in_=np.asarray(names)
        def transform(self,x):return x.to_numpy()
    for task,x in training.items():
        interaction='loan_grade_x_loan_int_rate' if task=='cls' else 'loan_grade_x_loan_amnt'
        columns=['income_to_loan_ratio','loan_to_age_ratio','income_per_emp_year',interaction,
            'loan_grade_x_loan_percent_income','person_age_x_person_emp_length','debt_burden_score']
        provisional={f'scaler_{task}_fe':Identity(columns),f'final_features_{task}':FINAL_FEATURES[task]}
        expanded=NotebookFeatureEngineer(provisional,task).transform(x)
        artifacts[f'scaler_{task}_fe']=StandardScaler().fit(expanded[columns])
        artifacts[f'final_features_{task}']=FINAL_FEATURES[task]
    return artifacts
