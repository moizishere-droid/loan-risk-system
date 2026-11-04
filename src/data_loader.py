"""Clean, group and split applicant records before fitting any transformation."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()


class DataLoader:
    def __init__(self,config_path):
        self.config_path=Path(config_path)
        self.config=yaml.safe_load(self.config_path.read_text(encoding='utf-8'))
    def load_raw_data(self):
        return pd.read_csv(self.config_path.resolve().parent.parent/self.config['paths']['raw_data'])


def prepare_shared_splits(root):
    root=Path(root)
    raw_path=root/'data/raw_data/credit_risk_dataset.csv'
    raw=pd.read_csv(raw_path)
    data=raw.drop_duplicates().copy()
    valid=(data.person_age.between(18,100) & data.person_income.gt(0) & data.loan_amnt.gt(0)
        & data.loan_status.isin([0,1]) & data.loan_grade.isin(list('ABCDEFG')))
    invalid_rows=int((~valid).sum());data=data.loc[valid].copy()
    # Deterministic row-wise repairs do not learn population statistics.
    for column in ['person_emp_length','cb_person_cred_hist_length']:
        data[column]=data[column].clip(lower=0,upper=data.person_age-18)
    data['loan_percent_income']=data.loan_amnt/data.person_income
    data=data.drop_duplicates().reset_index(drop=True)
    # Group using only information available when a new applicant is assessed.
    # Neither loan_status nor loan_int_rate nor the derived income ratio defines a group.
    group_columns=[c for c in data if c not in ['loan_status','loan_int_rate','loan_percent_income']]
    groups=pd.util.hash_pandas_object(data[group_columns],index=False).astype(str)
    group_labels=data.assign(group=groups).groupby('group').loan_status.max()
    train_ids,temp_ids=train_test_split(group_labels.index,test_size=.30,random_state=42,stratify=group_labels)
    val_ids,test_ids=train_test_split(temp_ids,test_size=.5,random_state=42,stratify=group_labels.loc[temp_ids])
    labels=pd.Series('train',index=data.index)
    labels.loc[groups.isin(val_ids)]='val';labels.loc[groups.isin(test_ids)]='test'
    assignments=pd.DataFrame({'row_id':data.index,'applicant_group':groups,'partition':labels})
    assert assignments.groupby('applicant_group').partition.nunique().max()==1
    paths=root/'data/splits';paths.mkdir(parents=True,exist_ok=True)
    clean_path=root/'data/cleaned_data';clean_path.mkdir(exist_ok=True)
    data.to_csv(clean_path/'credit_risk_cleaned.csv',index=False)
    assignments.to_csv(root/'data/split_assignments.csv',index=False)
    summary=dict(raw_rows=len(raw),raw_duplicates=int(raw.duplicated().sum()),invalid_rows_removed=invalid_rows,
        cleaned_rows=len(data),group_columns=group_columns,unique_applicant_groups=int(groups.nunique()),
        split=dict(train=.70,val=.15,test=.15,random_state=42),group_overlap=0,partitions={},
        raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
    for task in ['cls','reg']:
        target='loan_status' if task=='cls' else 'loan_int_rate'
        summary['partitions'][task]={}
        for partition in ['train','val','test']:
            frame=data.loc[labels==partition].copy()
            if task=='reg':frame=frame.dropna(subset=['loan_int_rate'])
            # loan_status is unavailable at application time and never enters regression.
            x=frame.drop(columns=['loan_status','loan_int_rate'] if task=='reg' else ['loan_status'])
            y=frame[[target]]
            x.to_csv(paths/f'X_{partition}_{task}.csv',index=False)
            y.to_csv(paths/f'y_{partition}_{task}.csv',index=False)
            summary['partitions'][task][partition]=len(x)
    (root/'docs/data_split_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


if __name__=='__main__' and '__file__' in globals():
    print(json.dumps(prepare_shared_splits(ROOT),indent=2))
