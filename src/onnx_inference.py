"""Standalone inference helpers for the selected ONNX release."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.evaluate import load_session,infer

ROOT=Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()


def load_onnx_sessions(root=ROOT):
    return {task:load_session(Path(root),name) for task,name in
        [('cls','cls_LightGBM'),('reg','reg_RandomForest'),('cluster','cluster_GMM')]}


def predict_cls_onnx(session,x):
    probability=infer(session,x,True)
    return (probability>=.6).astype(int),probability


def predict_reg_onnx(session,x):
    return infer(session,x)


def predict_cluster_onnx(session,x):
    output=session.run(None,{session.get_inputs()[0].name:x.to_numpy(dtype=np.float32)})
    return output[0].ravel(),output[1]
