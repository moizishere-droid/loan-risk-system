"""Record the exact selected runtime artifacts and reproducible public training data."""
import hashlib
import json
from pathlib import Path


def refresh_manifest(root):
    root=Path(root)
    hub=['models_onnx/cls_LightGBM.onnx','models_onnx/reg_RandomForest.onnx','models_onnx/cluster_GMM.onnx',
        'models/Final_Models/cls_LightGBM.joblib','models/Final_Models/reg_RandomForest.joblib','models/Final_Models/cluster_GMM.joblib',
        'models/Project_Parameter_Files/feature_lists.json','data/engineered_data/X_train_cls_engineered.csv',
        'data/engineered_data/X_train_reg_engineered.csv']
    bundled=['models/Notebook_pipelines/preprocessing_pipeline.joblib','models/Notebook_pipelines/fe_pipeline.joblib',
        'models/Project_Parameter_Files/Evalution_result/final_model_config.json']
    training=[p.relative_to(root).as_posix() for p in sorted((root/'data').rglob('*.csv')) if p.relative_to(root).as_posix() not in hub]
    for name in bundled+['models/Project_Parameter_Files/feature_lists.json']:
        if name.endswith('.json'):
            path=root/name
            path.write_text(path.read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    manifest=dict(repo_id='Abdulmoiz123/loan-risk-models',revision=None,files={})
    for source,names in [('hub',hub),('bundled',bundled),('training',training)]:
        for name in names:
            with (root/name).open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            manifest['files'][name]=dict(sha256=checksum,source=source)
    (root/'models/artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


if __name__=='__main__' and '__file__' in globals():
    result=refresh_manifest(Path(__file__).resolve().parents[1])
    print('Selected files recorded:',len(result['files']))
