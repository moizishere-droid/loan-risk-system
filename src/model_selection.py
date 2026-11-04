"""Selected model metadata derived from the current verified run."""
import json
from pathlib import Path
import joblib

ROOT=Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
CONFIG_PATH=ROOT/'models/Project_Parameter_Files/Evalution_result/final_model_config.json'


def serializable(value):
    if isinstance(value,dict):return {str(k):serializable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serializable(v) for v in value]
    if hasattr(value,'item'):return value.item()
    return value


def save_current_config(root=ROOT):
    root=Path(root)
    result=json.loads((root/'docs/verification_results.json').read_text(encoding='utf-8'))
    config={}
    for task,name,key in [('classification','cls_LightGBM','cls'),('regression','reg_RandomForest','reg'),('clustering','cluster_GMM',None)]:
        model=joblib.load(root/f'models/Final_Models/{name}.joblib')
        item=dict(model_name=name,model_file=name+'.joblib',parameters=serializable(model.get_params()),
            selection='Highest eligible validation score among the candidates tested; test scores were not used for selection.')
        if key:
            item['metrics']=result['tasks'][key]['partitions']['test']
            item['validation_metrics']=result['tasks'][key]['partitions']['val']
        else:
            item['metrics']=result['clustering']
            item['cluster_labels']=result['clustering']['labels']
        if key=='cls':item['threshold']=.6
        config[task]=item
    config['evaluation_protocol']=dict(group_split='70/15/15',random_state=42,
        shared_task_assignment=True,training_only_preprocessing=True,threshold=.6,
        inference='ONNX model inference plus original-model SHAP',retrained=True)
    path=root/'models/Project_Parameter_Files/Evalution_result/final_model_config.json'
    path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    return config


def load_final_config(param_dir=None):
    path=Path(param_dir)/'final_model_config.json' if param_dir else CONFIG_PATH
    return json.loads(path.read_text(encoding='utf-8'))


if __name__=='__main__' and '__file__' in globals():
    print(json.dumps(save_current_config(),indent=2))
