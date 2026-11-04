"""Explore the current training partition only."""
import json
from pathlib import Path
import pandas as pd


def describe_training_data(root):
    root=Path(root);x=pd.read_csv(root/'data/splits/X_train_cls.csv')
    y=pd.read_csv(root/'data/splits/y_train_cls.csv').iloc[:,0]
    result=dict(rows=len(x),missing={k:int(v) for k,v in x.isna().sum().items()},
        default_fraction=float(y.mean()),summary=x.describe(include='all').fillna('').to_dict())
    (root/'docs/training_data_profile.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for axis,column in zip(axes.flat,['person_age','person_income','loan_amnt','loan_int_rate']):
        values=x[column].dropna()
        # Display-only trimming prevents an extreme income dominating the chart.
        values=values.loc[values<=values.quantile(.99)]
        axis.hist(values,bins=30,color='#246f60',alpha=.85)
        axis.set_title(column.replace('_',' ').title()+' · ≤99th percentile')
        axis.set_ylabel('Training records')
    fig.suptitle('Loan Risk Assessment · Training data overview',fontsize=15)
    folder=root/'docs/figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'training_overview.png',dpi=150);plt.close(fig)
    return result
