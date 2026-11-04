"""Validation-only improvement experiments on the current feature space."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score, r2_score, mean_squared_error, silhouette_score
from threadpoolctl import threadpool_limits
from functools import wraps


def limited_threads(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with threadpool_limits(limits=2):
            return function(*args,**kwargs)
    return wrapped


@limited_threads
def run_improvement_experiments(root):
    root=Path(root)
    prepared={}
    records=[]
    # Only training and validation files are opened here. Test files are deliberately absent.
    for task in ['cls','reg']:
        x=pd.read_csv(root/f'data/engineered_data/X_train_{task}_engineered.csv')
        y=pd.read_csv(root/f'data/engineered_data/y_train_{task}_engineered.csv').iloc[:,0]
        val=pd.read_csv(root/f'data/engineered_data/X_val_{task}_engineered.csv')
        yval=pd.read_csv(root/f'data/engineered_data/y_val_{task}_engineered.csv').iloc[:,0]
        prepared[task]=(x,y,val,yval)
    x,y,v,yv=prepared['cls']
    selected_cls=None; threshold=.6; best_cls=-1
    # Same threshold across candidates isolates the effect of model training.
    # Preserve 0.6; selecting on many thresholds as well would increase overfitting.
    counts=y.value_counts(); weights={k:len(y)/(2*n) for k,n in counts.items()}
    settings=[
        dict(n_estimators=242,learning_rate=.1540738920567998,num_leaves=79,max_depth=7,subsample=.8583481396183521),
        dict(n_estimators=350,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=20),
        dict(n_estimators=500,learning_rate=.035,num_leaves=31,max_depth=-1,min_child_samples=30),
        dict(n_estimators=400,learning_rate=.05,num_leaves=63,max_depth=-1,min_child_samples=20),
        dict(n_estimators=600,learning_rate=.03,num_leaves=63,max_depth=-1,min_child_samples=30),
        dict(n_estimators=400,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=20,reg_lambda=3),
        dict(n_estimators=450,learning_rate=.04,num_leaves=63,max_depth=-1,min_child_samples=30,class_weight=None),
    ]
    for index,params in enumerate(settings):
        options=dict(class_weight=weights,random_state=42,n_jobs=2,verbosity=-1)
        options.update(params)
        model=LGBMClassifier(**options).fit(x,y)
        score=f1_score(yv,model.predict_proba(v)[:,1]>=threshold)
        records.append(dict(task='classification',candidate=f'LightGBM-{index}',params=params,validation_f1=float(score),threshold=threshold))
        print('LightGBM',index,'clean validation F1',round(score,6),flush=True)
        if score>best_cls+1e-8:
            best_cls=score;selected_cls=model
    x,y,v,yv=prepared['reg']
    selected_reg=None;best_reg=-1
    settings=[
        dict(n_estimators=171,max_features="sqrt",min_samples_leaf=2,min_samples_split=8,max_depth=15),
        dict(n_estimators=250,max_features=1.0,min_samples_leaf=3,max_depth=None),
        dict(n_estimators=250,max_features=.7,min_samples_leaf=3,max_depth=None),
        dict(n_estimators=250,max_features=1.0,min_samples_leaf=8,max_depth=None),
        dict(n_estimators=250,max_features=.7,min_samples_leaf=8,max_depth=None),
        dict(n_estimators=250,max_features=1.0,min_samples_leaf=15,max_depth=None),
    ]
    for index,params in enumerate(settings):
        model=RandomForestRegressor(**params,random_state=42,n_jobs=2).fit(x,y)
        score=r2_score(yv,model.predict(v))
        records.append(dict(task='regression',candidate=f'RandomForest-{index}',params=params,validation_r2=float(score)))
        print('RandomForest',index,'clean validation R2',round(score,6),flush=True)
        if score>best_reg+1e-8:
            best_reg=score;selected_reg=model
    x,_,v,_=prepared['cls']
    # GMM is refitted reproducibly; select only on validation features, with
    # minimum cluster size to reject high-silhouette tiny outlier groups.
    selected_cluster=None;best_cluster=-1
    for covariance in ['spherical','diag','tied','full']:
        model=GaussianMixture(n_components=2,covariance_type=covariance,random_state=42,n_init=2,reg_covar=1e-5,max_iter=100).fit(x)
        labels=model.predict(v)
        fractions=np.bincount(labels,minlength=2)/len(labels)
        valid=bool(fractions.min()>=.10)
        score=float(silhouette_score(v,labels)) if valid else None
        records.append(dict(task='clustering',candidate=covariance,validation_silhouette=score,
            min_cluster_fraction=float(fractions.min()),eligible=valid))
        print('GMM',covariance,'validation silhouette',score,'smallest cluster',fractions.min(),flush=True)
        if valid and score>best_cluster:
            selected_cluster=model;best_cluster=score
    assert selected_cluster is not None
    summary=dict(selection='validation only; test not accessed during experiment selection',
        threshold=threshold,records=records,best_validation=dict(classification_f1=float(best_cls),
        regression_r2=float(best_reg),clustering_silhouette=float(best_cluster)))
    return dict(cls=selected_cls,reg=selected_reg,cluster=selected_cluster),summary


def train_selected_models(root):
    selected,summary=run_improvement_experiments(root)
    root=Path(root)
    for task,model in selected.items():
        name={'cls':'cls_LightGBM','reg':'reg_RandomForest','cluster':'cluster_GMM'}[task]
        joblib.dump(model,root/f'models/Final_Models/{name}.joblib')
    (root/'docs/training_experiments.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


if __name__=='__main__' and '__file__' in globals():
    print(json.dumps(train_selected_models(Path(__file__).resolve().parents[1]),indent=2))
