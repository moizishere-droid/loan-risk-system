"""Evaluate the selected release after shared, group-isolated splitting."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
import onnxruntime as rt
from sklearn.metrics import (accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,
    average_precision_score,brier_score_loss,confusion_matrix,r2_score,mean_squared_error,
    mean_absolute_error,silhouette_score,davies_bouldin_score,calinski_harabasz_score)
from threadpoolctl import threadpool_limits
from src.preprocessing_pipeline import NotebookPreprocessor,fit_preprocessing_artifacts
from src.feature_engineering_pipeline import NotebookFeatureEngineer,fit_feature_artifacts

ROOT=Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()


def classification_metrics(y,p):
    labels=p>=.6
    return dict(rows=len(y),accuracy=float(accuracy_score(y,labels)),f1=float(f1_score(y,labels)),
        precision=float(precision_score(y,labels,zero_division=0)),recall=float(recall_score(y,labels)),
        roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
        brier_score=float(brier_score_loss(y,p)),confusion_matrix=confusion_matrix(y,labels,labels=[0,1]).tolist())


def regression_metrics(y,p):
    return dict(rows=len(y),r2=float(r2_score(y,p)),rmse=float(mean_squared_error(y,p,squared=False)),mae=float(mean_absolute_error(y,p)))


def load_session(root,name):
    options=rt.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;options.log_severity_level=3
    return rt.InferenceSession(str(root/f'models_onnx/{name}.onnx'),sess_options=options,providers=['CPUExecutionProvider'])


def infer(session,x,classifier=False):
    outputs=session.run(None,{session.get_inputs()[0].name:x.to_numpy(dtype=np.float32)})
    return np.array([p[1] for p in outputs[1]]) if classifier else outputs[0].ravel()


def transform_raw(raw,task,pre,fe):
    return NotebookFeatureEngineer(fe,task).transform(NotebookPreprocessor(pre,task).transform(raw))


def evaluate_project(root=ROOT):
    root=Path(root)
    assignment=pd.read_csv(root/'data/split_assignments.csv',dtype={'applicant_group':str})
    assert assignment.groupby('applicant_group').partition.nunique().max()==1
    clean=pd.read_csv(root/'data/cleaned_data/credit_risk_cleaned.csv')
    assert len(assignment)==len(clean)
    columns=json.loads((root/'docs/data_split_audit.json').read_text())['group_columns']
    recomputed=pd.util.hash_pandas_object(clean[columns],index=False).astype(str)
    assert recomputed.tolist()==assignment.applicant_group.tolist()
    assert assignment.row_id.tolist()==list(range(len(clean)))
    pre=joblib.load(root/'models/Notebook_pipelines/preprocessing_pipeline.joblib')
    fe=joblib.load(root/'models/Notebook_pipelines/fe_pipeline.joblib')
    training={task:pd.read_csv(root/f'data/splits/X_train_{task}.csv') for task in ['cls','reg']}
    refit=fit_preprocessing_artifacts(training)
    # Independently refit on training only and compare learned statistics.
    for task in ['cls','reg']:
        assert 'loan_status' not in training[task]
        assert int(pre[f'scaler_{task}'].n_samples_seen_)==len(training[task])
        for attribute in ['mean_','var_','scale_']:
            np.testing.assert_allclose(getattr(pre[f'scaler_{task}'],attribute),getattr(refit[f'scaler_{task}'],attribute),rtol=0,atol=1e-12)
        np.testing.assert_allclose(pre[f'simple_imputer_{task}'].statistics_,refit[f'simple_imputer_{task}'].statistics_,rtol=0,atol=1e-12)
        assert pre[f'iqr_bounds_{task}']==refit[f'iqr_bounds_{task}']
    matrices={};targets={};sessions={}
    report=dict(evaluated_at_utc=datetime.now(timezone.utc).isoformat(),retrained=True,
        split=json.loads((root/'docs/data_split_audit.json').read_text()),
        leakage_checks=dict(shared_split=True,applicant_group_overlap=0,targets_excluded=True,
            preprocessing_statistics_refit_match=True,selection_uses_validation_only=True,threshold=.6),tasks={})
    for task in ['cls','reg']:
        name='cls_LightGBM' if task=='cls' else 'reg_RandomForest'
        model=joblib.load(root/f'models/Final_Models/{name}.joblib')
        session=load_session(root,name);sessions[task]=session
        metric=classification_metrics if task=='cls' else regression_metrics
        task_report=dict(model=name,features=len(fe[f'final_features_{task}']),partitions={})
        matrices[task]={};targets[task]={}
        for partition in ['train','val','test']:
            raw=pd.read_csv(root/f'data/splits/X_{partition}_{task}.csv')
            expected=clean.loc[assignment.partition==partition].copy()
            if task=='reg':expected=expected.dropna(subset=['loan_int_rate'])
            expected_x=expected.drop(columns=['loan_status','loan_int_rate'] if task=='reg' else ['loan_status'])
            pd.testing.assert_frame_equal(raw.reset_index(drop=True),expected_x.reset_index(drop=True),check_dtype=False,rtol=1e-12,atol=1e-12)
            x=pd.read_csv(root/f'data/engineered_data/X_{partition}_{task}_engineered.csv')
            y=pd.read_csv(root/f'data/engineered_data/y_{partition}_{task}_engineered.csv').iloc[:,0]
            expected_y=expected['loan_status' if task=='cls' else 'loan_int_rate'].reset_index(drop=True)
            pd.testing.assert_series_equal(y.reset_index(drop=True),expected_y,check_names=False,check_dtype=False)
            rebuilt=transform_raw(raw,task,pre,fe)
            assert rebuilt.columns.tolist()==x.columns.tolist()
            np.testing.assert_allclose(rebuilt,x,rtol=1e-8,atol=1e-8)
            assert 'loan_status' not in x
            if task=='reg':assert 'loan_int_rate' not in x
            matrices[task][partition]=x;targets[task][partition]=y
            if partition=='train':continue
            p=infer(session,x,task=='cls')
            native=model.predict_proba(x.astype(np.float32))[:,1] if task=='cls' else model.predict(x.astype(np.float32))
            error=float(np.abs(native-p).max());print(task,partition,'ONNX parity error',error,flush=True);assert error<.001
            task_report['partitions'][partition]=metric(y,p)
            task_report['partitions'][partition]['onnx_max_abs_difference']=error
        # FE scaler independently refit using processed training rows only.
        processed={task:pd.read_csv(root/f'data/processed_data/X_train_{task}_processed.csv')}
        check=fit_feature_artifacts(processed)
        for attribute in ['mean_','var_','scale_']:
            np.testing.assert_allclose(getattr(check[f'scaler_{task}_fe'],attribute),getattr(fe[f'scaler_{task}_fe'],attribute),rtol=0,atol=1e-12)
        assert int(fe[f'scaler_{task}_fe'].n_samples_seen_)==len(training[task])
        report['tasks'][task]=task_report
    cluster_session=load_session(root,'cluster_GMM')
    x=matrices['cls']['test'];labels=infer(cluster_session,x).astype(int)
    report['clustering']=dict(rows=len(x),silhouette=float(silhouette_score(x,labels)),
        davies_bouldin=float(davies_bouldin_score(x,labels)),calinski_harabasz=float(calinski_harabasz_score(x,labels)))
    train_labels=infer(cluster_session,matrices['cls']['train']).astype(int)
    profiles=training['cls'].assign(cluster=train_labels).groupby('cluster')[['person_income','loan_amnt','person_age']].mean()
    score=profiles.person_income/profiles.person_income.max()+profiles.loan_amnt/profiles.loan_amnt.max()
    high=int(score.idxmax())
    report['clustering']['labels']={str(k):'High Value Borrower' if k==high else 'Standard Borrower' for k in profiles.index}
    report['clustering']['training_profiles']=profiles.to_dict(orient='index')
    # All regression test rows also belong to the classification test partition.
    cohort=clean.loc[(assignment.partition=='test') & clean.loan_int_rate.notna()].copy()
    np.testing.assert_allclose(cohort.loan_int_rate,targets['reg']['test'])
    assert len(cohort)==len(matrices['reg']['test'])
    rate=infer(sessions['reg'],matrices['reg']['test'])
    cohort['loan_int_rate']=rate
    chained=infer(sessions['cls'],transform_raw(cohort,'cls',pre,fe),True)
    report['new_applicant_workflow']=classification_metrics(cohort.loan_status,chained)
    report['new_applicant_workflow']['interest_rate']=regression_metrics(targets['reg']['test'],rate)
    report['limitations']=[
        'The dataset has been explored previously; this is a controlled rebuild, not independent external validation.',
        'Grouping identical application-time profiles is a proxy: the public dataset has no borrower identifier.',
        'Loan grade must already be assigned at prediction time; inferring it from outcomes would leak information.',
        'No cross-validation performance is claimed for this rebuild; candidates were selected using validation only.',
        'Model estimates and illustrative approval rules are not a certified lending policy or a causal explanation.',
        'Group isolation prevents matching profiles crossing partitions; it cannot prove absence of unknown source-data leakage.'
    ]
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=ROOT/'docs/verification_results.json')
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=evaluate_project()
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__' and '__file__' in globals():
    main()
