"""Reference baselines on the same current train/validation partitions."""
from pathlib import Path
import json
import pandas as pd
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,r2_score,mean_squared_error,mean_absolute_error
from threadpoolctl import threadpool_limits


def run_baselines(root):
    root=Path(root);result={}
    with threadpool_limits(limits=2):
        for task in ['cls','reg']:
            x=pd.read_csv(root/f'data/engineered_data/X_train_{task}_engineered.csv')
            y=pd.read_csv(root/f'data/engineered_data/y_train_{task}_engineered.csv').iloc[:,0]
            v=pd.read_csv(root/f'data/engineered_data/X_val_{task}_engineered.csv')
            yv=pd.read_csv(root/f'data/engineered_data/y_val_{task}_engineered.csv').iloc[:,0]
            models=({'Dummy':DummyClassifier(strategy='prior'),
                'LogisticRegression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),
                'DecisionTree':DecisionTreeClassifier(max_depth=6,min_samples_leaf=10,class_weight='balanced',random_state=42)}
                if task=='cls' else {'Dummy':DummyRegressor(),'LinearRegression':LinearRegression(),
                'DecisionTree':DecisionTreeRegressor(min_samples_leaf=10,random_state=42)})
            result[task]={}
            for name,model in models.items():
                model.fit(x,y)
                if task=='cls':
                    p=model.predict_proba(v)[:,1];labels=p>=.6
                    score=dict(f1=float(f1_score(yv,labels)),accuracy=float(accuracy_score(yv,labels)),roc_auc=float(roc_auc_score(yv,p)))
                else:
                    p=model.predict(v)
                    score=dict(r2=float(r2_score(yv,p)),rmse=float(mean_squared_error(yv,p,squared=False)),mae=float(mean_absolute_error(yv,p)))
                result[task][name]=score
                print(task,name,score,flush=True)
    (root/'models/Baseline_Results/baseline_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
