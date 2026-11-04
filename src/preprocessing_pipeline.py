"""Apply the fitted preprocessing verified in notebook/05_preprocessing.ipynb."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class NotebookPreprocessor(BaseEstimator, TransformerMixin):
    """Reuse training-fitted statistics; never fit transforms on live applicants."""
    def __init__(self, artifacts, task='cls'):
        self.artifacts = artifacts
        self.task = task

    def fit(self, X, y=None):
        raise RuntimeError('Use the fitted notebook artifacts; do not refit at inference')

    def transform(self, X):
        task, artifacts = self.task, self.artifacts
        # Select the training schema explicitly; CNIC and unknown extra columns cannot pass through.
        columns = ['person_age', 'person_income', 'person_home_ownership',
            'person_emp_length', 'loan_intent', 'loan_grade', 'loan_amnt',
            'loan_int_rate' if task == 'cls' else 'loan_status',
            'loan_percent_income', 'cb_person_default_on_file', 'cb_person_cred_hist_length']
        x = X.copy()
        if task == 'reg':
            x['loan_status'] = 0  # Training capper made this constant; excluded from final features.
        x = x[columns].copy()
        maximum = x['person_age'] - 18
        for column in ['person_emp_length', 'cb_person_cred_hist_length']:
            x[column] = x[column].clip(upper=maximum)
        x['loan_percent_income'] = x['loan_amnt'] / (x['person_income'] + 1)
        imputer = artifacts[f'simple_imputer_{task}']
        imputed = list(imputer.feature_names_in_)
        x[imputed] = imputer.transform(x[imputed])
        for column, bounds in artifacts[f'iqr_bounds_{task}'].items():
            if column in x:
                x[column] = x[column].clip(bounds['lower'], bounds['upper'])
        x['loan_grade'] = artifacts[f'ordinal_encoder_{task}'].transform(x[['loan_grade']]).ravel()
        encoder = artifacts[f'ohe_{task}']
        categoricals = list(encoder.feature_names_in_)
        encoded = encoder.transform(x[categoricals])
        if hasattr(encoded, 'toarray'):
            encoded = encoded.toarray()
        onehot = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(), index=x.index)
        x = pd.concat([x.drop(columns=categoricals), onehot], axis=1)
        x['cb_person_default_on_file'] = x['cb_person_default_on_file'].map({'Y':1,'N':0})
        scaler = artifacts[f'scaler_{task}']
        scaled = list(scaler.feature_names_in_)
        x[scaled] = scaler.transform(x[scaled])
        x = x.drop(columns=['cb_person_cred_hist_length', 'person_home_ownership_OTHER'], errors='ignore')
        # Training saved float32 processed CSVs and read them back before FE.
        # Match that decimal precision so ratios near zero use the same inputs.
        for column in x.select_dtypes(include=['float64']).columns:
            x[column] = x[column].astype(np.float32).astype(str).astype(np.float64)
        return x


def fit_preprocessing_artifacts(training):
    """Fit all learned statistics on the training partition only."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler
    artifacts={}
    for task,raw in training.items():
        x=raw.copy()
        if task=='reg':x['loan_status']=0
        for column in ['person_emp_length','cb_person_cred_hist_length']:
            x[column]=x[column].clip(upper=x.person_age-18)
        x['loan_percent_income']=x.loan_amnt/(x.person_income+1)
        columns=['person_emp_length','loan_int_rate'] if task=='cls' else ['person_emp_length']
        imputer=SimpleImputer(strategy='median').fit(x[columns])
        x[columns]=imputer.transform(x[columns]);artifacts[f'simple_imputer_{task}']=imputer
        bounds={}
        for column in x.select_dtypes(include='number'):
            q1,q3=x[column].quantile([.25,.75]);iqr=q3-q1
            bounds[column]=dict(lower=float(q1-1.5*iqr),upper=float(q3+1.5*iqr))
            x[column]=x[column].clip(bounds[column]['lower'],bounds[column]['upper'])
        artifacts[f'iqr_bounds_{task}']=bounds
        ordinal=OrdinalEncoder(categories=[list('ABCDEFG')]).fit(x[['loan_grade']])
        x['loan_grade']=ordinal.transform(x[['loan_grade']]).ravel()
        artifacts[f'ordinal_encoder_{task}']=ordinal
        categories=['person_home_ownership','loan_intent']
        encoder=OneHotEncoder(sparse_output=False,handle_unknown='ignore',categories=[
            ['MORTGAGE','OTHER','OWN','RENT'],
            ['DEBTCONSOLIDATION','EDUCATION','HOMEIMPROVEMENT','MEDICAL','PERSONAL','VENTURE']]).fit(x[categories])
        onehot=pd.DataFrame(encoder.transform(x[categories]),columns=encoder.get_feature_names_out(),index=x.index)
        x=pd.concat([x.drop(columns=categories),onehot],axis=1)
        artifacts[f'ohe_{task}']=encoder
        x['cb_person_default_on_file']=x.cb_person_default_on_file.map({'Y':1,'N':0})
        numeric=['person_age','person_income','person_emp_length','loan_amnt']
        if task=='cls':numeric+=['loan_int_rate']
        numeric+=['loan_percent_income','cb_person_cred_hist_length','loan_grade']
        artifacts[f'scaler_{task}']=StandardScaler().fit(x[numeric])
        assert 'loan_status' not in numeric
    return artifacts
