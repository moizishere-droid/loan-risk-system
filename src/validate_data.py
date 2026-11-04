"""Describe source-data quality without claiming correlation proves no leakage."""
import json
from pathlib import Path
import pandas as pd


def validate_raw_data(root):
    root=Path(root);data=pd.read_csv(root/'data/raw_data/credit_risk_dataset.csv')
    expected=['person_age','person_income','person_home_ownership','person_emp_length','loan_intent',
        'loan_grade','loan_amnt','loan_int_rate','loan_status','loan_percent_income',
        'cb_person_default_on_file','cb_person_cred_hist_length']
    assert data.columns.tolist()==expected
    result=dict(rows=len(data),columns=len(data.columns),duplicates=int(data.duplicated().sum()),
        missing={k:int(v) for k,v in data.isna().sum().items()},
        target_counts={str(k):int(v) for k,v in data.loan_status.value_counts().items()},
        invalid_age_rows=int((~data.person_age.between(18,100)).sum()),
        leakage_conclusion='Source-data correlations do not prove absence of leakage. See group, target and train-only fit checks in verification_results.json.')
    (root/'docs/raw_data_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
