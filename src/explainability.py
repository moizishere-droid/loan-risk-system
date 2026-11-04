"""Current selected-model SHAP summaries and held-out diagnostic plots."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap
from threadpoolctl import threadpool_limits


def explain_selected_models(root):
    root=Path(root);result={}
    folder=root/'models/Project_Parameter_Files/shap_values';folder.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        for task,name in [('cls','cls_LightGBM'),('reg','reg_RandomForest')]:
            x=pd.read_csv(root/f'data/engineered_data/X_train_{task}_engineered.csv')
            model=joblib.load(root/f'models/Final_Models/{name}.joblib')
            background=x.sample(min(50,len(x)),random_state=42)
            sample=x.sample(min(32,len(x)),random_state=7).astype(np.float32)
            explainer=shap.TreeExplainer(model,background)
            values=explainer.shap_values(sample)
            if isinstance(values,list):values=values[1] if task=='cls' else values[0]
            base=np.asarray(explainer.expected_value)
            np.save(folder/f'shap_values_{task}.npy',values)
            np.save(folder/f'shap_expected_value_{task}.npy',base)
            ranking=pd.Series(np.abs(values).mean(axis=0),index=x.columns).sort_values(ascending=False)
            result[task]=dict(model=name,samples=len(sample),background_rows=len(background),
                mean_absolute_shap=ranking.to_dict(),units='raw model score contributions' if task=='cls' else 'interest-rate percentage points')
    (root/'docs/explainability_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def plot_current_evaluation(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay,RocCurveDisplay
    root=Path(root);fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    with threadpool_limits(limits=2):
        cls=joblib.load(root/'models/Final_Models/cls_LightGBM.joblib')
        reg=joblib.load(root/'models/Final_Models/reg_RandomForest.joblib')
        xc=pd.read_csv(root/'data/engineered_data/X_test_cls_engineered.csv')
        yc=pd.read_csv(root/'data/engineered_data/y_test_cls_engineered.csv').iloc[:,0]
        xr=pd.read_csv(root/'data/engineered_data/X_test_reg_engineered.csv')
        yr=pd.read_csv(root/'data/engineered_data/y_test_reg_engineered.csv').iloc[:,0]
        pc=cls.predict_proba(xc.astype(np.float32))[:,1];pr=reg.predict(xr.astype(np.float32))
    ConfusionMatrixDisplay.from_predictions(yc,pc>=.6,ax=axes[0,0],colorbar=False,cmap='Greens')
    axes[0,0].set_title('Held-out defaults · threshold 0.60')
    RocCurveDisplay.from_predictions(yc,pc,ax=axes[0,1],color='#246f60')
    axes[0,1].set_title('Held-out classification ROC')
    axes[1,0].scatter(yr,pr,s=5,alpha=.25,color='#246f60');bounds=[min(yr.min(),pr.min()),max(yr.max(),pr.max())]
    axes[1,0].plot(bounds,bounds,color='#bb6a36',linestyle='--')
    axes[1,0].set(xlabel='Actual interest rate (%)',ylabel='Predicted rate (%)',title='Held-out interest-rate predictions')
    axes[1,1].scatter(pr,yr-pr,s=5,alpha=.25,color='#246f60');axes[1,1].axhline(0,color='#bb6a36',linestyle='--')
    axes[1,1].set(xlabel='Predicted rate (%)',ylabel='Actual − predicted (percentage points)',title='Held-out regression residuals')
    fig.suptitle('Loan Risk Assessment · Current held-out evaluation',fontsize=15)
    folder=root/'docs/figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'evaluation.png',dpi=150);plt.close(fig)
