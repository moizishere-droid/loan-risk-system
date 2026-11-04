"""Reproduce the notebook-verified pipeline. Retraining requires --train."""
import argparse
import json
from pathlib import Path
import sys
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args()
    if not args.train:
        raise SystemExit('Review the documented pipeline first; add --train to refit and replace the current local artifacts.')
    from src.data_loader import prepare_shared_splits
    from src.preprocessing_pipeline import NotebookPreprocessor,fit_preprocessing_artifacts
    from src.feature_engineering_pipeline import NotebookFeatureEngineer,fit_feature_artifacts
    from src.baselines import run_baselines
    from src.model import train_selected_models
    from src.export_onnx import export_selected_models
    from src.evaluate import evaluate_project
    from src.model_selection import save_current_config
    from src.explainability import explain_selected_models,plot_current_evaluation
    from checks.release_manifest import refresh_manifest
    for folder in ['models/Notebook_pipelines','models/Final_Models','models_onnx','data/processed_data','data/engineered_data','models/Baseline_Results','docs/figures']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    prepare_shared_splits(ROOT)
    raw={task:pd.read_csv(ROOT/f'data/splits/X_train_{task}.csv') for task in ['cls','reg']}
    pre=fit_preprocessing_artifacts(raw)
    joblib.dump(pre,ROOT/'models/Notebook_pipelines/preprocessing_pipeline.joblib')
    processed={task:NotebookPreprocessor(pre,task).transform(x) for task,x in raw.items()}
    for task,frame in processed.items():
        frame.to_csv(ROOT/f'data/processed_data/X_train_{task}_processed.csv',index=False)
        processed[task]=pd.read_csv(ROOT/f'data/processed_data/X_train_{task}_processed.csv')
    fe=fit_feature_artifacts(processed)
    joblib.dump(fe,ROOT/'models/Notebook_pipelines/fe_pipeline.joblib')
    for task in ['cls','reg']:
        for partition in ['train','val','test']:
            frame=pd.read_csv(ROOT/f'data/splits/X_{partition}_{task}.csv')
            x=NotebookPreprocessor(pre,task).transform(frame)
            x.to_csv(ROOT/f'data/processed_data/X_{partition}_{task}_processed.csv',index=False)
            # Match the decimal CSV boundary used by the verified notebooks.
            x=pd.read_csv(ROOT/f'data/processed_data/X_{partition}_{task}_processed.csv')
            out=NotebookFeatureEngineer(fe,task).transform(x)
            out.to_csv(ROOT/f'data/engineered_data/X_{partition}_{task}_engineered.csv',index=False)
            y=pd.read_csv(ROOT/f'data/splits/y_{partition}_{task}.csv')
            y.to_csv(ROOT/f'data/engineered_data/y_{partition}_{task}_engineered.csv',index=False)
    with threadpool_limits(limits=2):
        run_baselines(ROOT)
        train_selected_models(ROOT)
        export_selected_models(ROOT)
        result=evaluate_project(ROOT)
        (ROOT/'docs/verification_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        save_current_config(ROOT)
        explain_selected_models(ROOT)
        plot_current_evaluation(ROOT)
    refresh_manifest(ROOT)
    print('Rebuilt and verified. Republish the models before deploying this new local release.')


if __name__=='__main__':
    main()
