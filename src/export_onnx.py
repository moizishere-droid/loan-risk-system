"""Export and verify the selected original estimators as ONNX."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as rt
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as LightGBMFloatTensorType
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType



def correct_lightgbm_thresholds(graph, model):
    """Preserve LightGBM's <= comparison for every finite float32 input.

    onnxmltools 1.16 rounds some float64 split thresholds upward. Apply the
    threshold-floor correction documented upstream for the unreleased 1.17:
    https://github.com/onnx/onnxmltools/blob/main/CHANGELOGS.md
    Match nodes structurally rather than guessing from rounded threshold values.
    """
    node=next(n for n in graph.graph.node if n.op_type=='TreeEnsembleClassifier')
    attributes={a.name:a for a in node.attribute}
    ids=list(attributes['nodes_nodeids'].ints)
    trees=list(attributes['nodes_treeids'].ints)
    lookup={(t,i):j for j,(t,i) in enumerate(zip(trees,ids))}
    changed=0
    def visit(tree_id,node_id,original):
        nonlocal changed
        index=lookup[(tree_id,node_id)]
        mode=attributes['nodes_modes'].strings[index]
        if 'split_index' not in original:
            assert mode==b'LEAF';return
        assert original['decision_type']=='<=' and mode==b'BRANCH_LEQ'
        assert attributes['nodes_featureids'].ints[index]==original['split_feature']
        threshold=float(original['threshold'])
        rounded=np.float32(threshold)
        assert float(attributes['nodes_values'].floats[index])==float(rounded)
        if float(rounded)>threshold:
            rounded=np.nextafter(rounded,np.float32(-np.inf))
            attributes['nodes_values'].floats[index]=float(rounded)
            changed+=1
        visit(tree_id,attributes['nodes_truenodeids'].ints[index],original['left_child'])
        visit(tree_id,attributes['nodes_falsenodeids'].ints[index],original['right_child'])
    for tree in model.booster_.dump_model()['tree_info']:
        visit(tree['tree_index'],0,tree['tree_structure'])
    return changed


def export_selected_models(root):
    root=Path(root)
    paths=root/'models/Final_Models'
    cls=joblib.load(paths/'cls_LightGBM.joblib')
    reg=joblib.load(paths/'reg_RandomForest.joblib')
    cluster=joblib.load(paths/'cluster_GMM.joblib')
    xcls=pd.read_csv(root/'data/engineered_data/X_train_cls_engineered.csv').sample(256,random_state=42)
    xreg=pd.read_csv(root/'data/engineered_data/X_train_reg_engineered.csv').sample(256,random_state=42)
    destination=root/'models_onnx';destination.mkdir(exist_ok=True)
    models={
        'cls_LightGBM':convert_lightgbm(cls,initial_types=[('float_input',LightGBMFloatTensorType([None,xcls.shape[1]]))],target_opset=15),
        'reg_RandomForest':convert_sklearn(reg,initial_types=[('float_input',FloatTensorType([None,xreg.shape[1]]))],target_opset=15),
        'cluster_GMM':convert_sklearn(cluster,initial_types=[('float_input',FloatTensorType([None,xcls.shape[1]]))],target_opset=15),
    }
    threshold_corrections=correct_lightgbm_thresholds(models['cls_LightGBM'],cls)
    print('LightGBM thresholds corrected:',threshold_corrections,flush=True)
    results={}
    options=rt.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
    for name,graph in models.items():
        import onnx
        onnx.checker.check_model(graph)
        path=destination/(name+'.onnx')
        payload=graph.SerializeToString()
        session=rt.InferenceSession(payload,sess_options=options,providers=['CPUExecutionProvider'])
        x=xreg if name.startswith('reg') else xcls
        outputs=session.run(None,{session.get_inputs()[0].name:x.to_numpy(dtype=np.float32)})
        if name.startswith('cls'):
            actual=np.array([p[1] for p in outputs[1]])
            expected=cls.predict_proba(x.astype(np.float32))[:,1]
            error=float(np.abs(actual-expected).max())
            assert np.array_equal(actual>=.6,expected>=.6)
        elif name.startswith('reg'):
            error=float(np.abs(outputs[0].ravel()-reg.predict(x.astype(np.float32))).max())
        else:
            assert np.array_equal(outputs[0].ravel(),cluster.predict(x))
            error=float(np.abs(outputs[1]-cluster.predict_proba(x)).max())
        assert error<.001,(name,error)
        path.write_bytes(payload)
        results[name]=dict(bytes=len(payload),max_absolute_difference=error,rows=len(x))
        print(name,results[name],flush=True)
    return results


if __name__=='__main__' and '__file__' in globals():
    export_selected_models(Path(__file__).resolve().parents[1])
