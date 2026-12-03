"""Benchmark candidate families on the existing grouped validation split."""
import argparse
from importlib import import_module, metadata
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier,
)
from sklearn.metrics import (
    average_precision_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.60
SEED = 42


def load_split(task, split):
    folder = ROOT / "data/engineered_data"
    x = pd.read_csv(folder / f"X_{split}_{task}_engineered.csv")
    y = pd.read_csv(folder / f"y_{split}_{task}_engineered.csv").iloc[:, 0]
    return x, y


def score(task, model, x, y):
    if task == "cls":
        probabilities = model.predict_proba(x)[:, 1]
        predicted = probabilities >= THRESHOLD
        return {
            "f1": f1_score(y, predicted),
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y, probabilities),
            "average_precision": average_precision_score(y, probabilities),
        }
    predicted = model.predict(x)
    return {
        "r2": r2_score(y, predicted),
        "rmse": mean_squared_error(y, predicted) ** 0.5,
        "mae": mean_absolute_error(y, predicted),
    }


def candidate_families(task, optional):
    forest_grid = [
        {"n_estimators": 200, "max_features": features, "min_samples_leaf": leaf}
        for features in ("sqrt", 1.0) for leaf in (2, 6)
    ]
    hist_grid = [
        {"max_iter": 300, "learning_rate": rate, "max_leaf_nodes": leaves}
        for rate in (0.05, 0.10) for leaves in (15, 31)
    ]
    tree_options = {"n_jobs": 2, "random_state": SEED}
    hist_options = {"early_stopping": False, "random_state": SEED}
    if task == "cls":
        yield "Random Forest", RandomForestClassifier, tree_options, forest_grid
        yield "Extra Trees", ExtraTreesClassifier, tree_options, forest_grid
        yield "Histogram Gradient Boosting", HistGradientBoostingClassifier, hist_options, hist_grid
    else:
        from lightgbm import LGBMRegressor

        yield "Extra Trees", ExtraTreesRegressor, tree_options, forest_grid
        yield "Histogram Gradient Boosting", HistGradientBoostingRegressor, hist_options, hist_grid
        yield "LightGBM", LGBMRegressor, {**tree_options, "verbosity": -1}, [
            {"n_estimators": 300, "learning_rate": rate, "num_leaves": leaves}
            for rate in (0.05, 0.10) for leaves in (15, 31)
        ]
    if "xgboost" in optional:
        module = optional["xgboost"]
        model = module.XGBClassifier if task == "cls" else module.XGBRegressor
        yield "XGBoost", model, {**tree_options, "tree_method": "hist"}, [
            {"n_estimators": 300, "max_depth": depth, "learning_rate": rate}
            for rate in (0.05, 0.10) for depth in (4, 7)
        ]
    if "catboost" in optional:
        module = optional["catboost"]
        model = module.CatBoostClassifier if task == "cls" else module.CatBoostRegressor
        yield "CatBoost", model, {
            "thread_count": 2, "random_seed": SEED, "verbose": False, "allow_writing_files": False,
        }, [
            {"iterations": 300, "depth": depth, "learning_rate": rate}
            for rate in (0.05, 0.10) for depth in (4, 7)
        ]


def run_task(task, optional):
    x, y = load_split(task, "train")
    validation, target = load_split(task, "val")
    name, filename, metric = (
        ("LightGBM", "cls_LightGBM.joblib", "f1") if task == "cls"
        else ("Random Forest", "reg_RandomForest.joblib", "r2")
    )
    incumbent = joblib.load(ROOT / "models/Final_Models" / filename)
    reference = score(task, incumbent, validation, target)
    records = []
    fit_options = {"sample_weight": compute_sample_weight("balanced", y)} if task == "cls" else {}
    print(f"{task}: {name} incumbent {metric}={reference[metric]:.6f}", flush=True)
    for family, factory, defaults, grid in candidate_families(task, optional):
        for settings in grid:
            params = {**defaults, **settings}
            estimator = factory(**params).fit(x, y, **fit_options)
            metrics = score(task, estimator, validation, target)
            records.append({"family": family, "parameters": params, "metrics": metrics})
            print(f"{task}: {family} {settings} {metric}={metrics[metric]:.6f}", flush=True)
    best_by_family = {
        family: max((r for r in records if r["family"] == family), key=lambda r: r["metrics"][metric])
        for family in dict.fromkeys(r["family"] for r in records)
    }
    return {
        "training_rows": len(x), "validation_rows": len(validation), "feature_count": x.shape[1],
        "selection_metric": metric, "incumbent": {"family": name, "metrics": reference},
        "best_by_family": best_by_family, "candidates": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    optional, unavailable = {}, {}
    for package in ("xgboost", "catboost"):
        try:
            optional[package] = import_module(package)
        except ImportError as error:
            unavailable[package] = str(error)
    versions = {name: metadata.version(name) for name in ("lightgbm", "scikit-learn", *optional)}
    with threadpool_limits(limits=2):
        report = {
            "protocol": "Existing grouped engineered train and validation splits; no test evaluation",
            "threshold": THRESHOLD, "seed": SEED, "versions": versions,
            "unavailable_packages": unavailable,
            "classification": run_task("cls", optional), "regression": run_task("reg", optional),
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
