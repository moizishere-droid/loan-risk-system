# Phase 14 · Model saving and ONNX conversion

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Export the three selected joblib estimators to portable ONNX graphs for CPU inference in FastAPI. The application retains the original LightGBM and Random Forest for SHAP. Portability and numerical parity are demonstrated. Latency was not benchmarked against native inference.

## 2. Libraries used

| Library | Pinned version | Purpose |
| --- | --- | --- |
| ONNX | 1.15.0 | Graph serialization and integrity checking |
| ONNX Runtime | 1.17.1 | CPU predictions |
| onnxmltools | 1.16.0 | LightGBM conversion |
| skl2onnx | 1.15.0 | Random Forest and GMM conversion |
| onnxconverter-common | 1.13.0 | Shared converter utilities |

## 3. Models and graph details

Each original is saved at `models/Final_Models/<model>.joblib` and each graph at `models_onnx/<model>.onnx`. The float32 input is named `float_input`. Its second dimension matches the task's ordered feature list.

| Model | Features | Bytes | IR | Nodes | Outputs |
| --- | ---: | ---: | ---: | ---: | --- |
| `cls_LightGBM` | 23 | 1,065,823 | 4 | 5 | `label`, `probabilities` (sequence of class-to-score maps) |
| `reg_RandomForest` | 16 | 71,345,151 | 8 | 1 | `variable` (one rate per row) |
| `cluster_GMM` | 23 | 1,341 | 8 | 13 | `label`, `probabilities` (two memberships per row) |

The forest embeds all 250 trees as attributes of one ensemble node. The GMM is a two-component parametric graph. The API determines default decisions from class-1 scores at 0.60. The classifier graph's label metadata advertises one element and ONNX Runtime can warn on batches. The five-row batch below returned five labels and five scores.

## 4. Conversion procedure and rounding correction

Load the original estimators, convert with requested opset 15, check each graph with `onnx.checker`, and compare native and ONNX outputs before writing. Actual default-domain opsets are 9 for LightGBM and 15 for the other graphs. Both tree exports also import `ai.onnx.ml` version 1.

onnxmltools 1.16.0 can round a LightGBM float64 split threshold upward. That can change the branch for a float32 value at the split. The exporter matches ONNX nodes to the original tree by structure and feature, then moves upward-rounded thresholds down by one representable float32 step. An isolated rebuild of this release corrected 6,466 thresholds. See the [upstream changelog](https://github.com/onnx/onnxmltools/blob/main/CHANGELOGS.md).

## 5. Example inference and parity

First five validation rows for each task, rounded for display. GMM uses the classification matrix. Component 1 membership equals one minus component 0 membership, within float precision.

| Row | Default score native | Default score ONNX | Rate native (%) | Rate ONNX (%) | GMM component | Component 0 membership ONNX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9997314 | 0.9997314 | 15.862698 | 15.862703 | 0 | 1.000000 |
| 2 | 0.9987236 | 0.9987236 | 13.365859 | 13.365864 | 0 | 1.000000 |
| 3 | 0.9999935 | 0.9999934 | 7.482460 | 7.482461 | 0 | 0.998506 |
| 4 | 0.9993781 | 0.9993781 | 10.866664 | 10.866662 | 1 | 0.000002 |
| 5 | 0.9997454 | 0.9997454 | 18.962120 | 18.962120 | 0 | 1.000000 |

| Model | Export check, 256 training rows | Full validation max error | Full test max error |
| --- | ---: | ---: | ---: |
| LightGBM class-1 score | 1.73e-7 | 3.85e-7 | 3.16e-7 |
| Random Forest rate (pp) | 5.60e-6 | 6.10e-6 | 6.96e-6 |
| GMM membership | 1.62e-6 | — | — |

The export check uses a fixed-seed sample with an absolute error limit of 0.001. It also asserts matching 0.60 decisions for LightGBM and matching GMM labels. Full supervised parity is checked separately in notebook 09. GMM test clustering metrics use ONNX outputs.

## 6. Saved files and reproduction

[Notebook 12](../notebook/12_model_onnx_conversion.ipynb), [export source](../src/export_onnx.py), [inference helpers](../src/onnx_inference.py), [export evidence](onnx_verification.json), and [full evaluation evidence](verification_results.json). Run `python -m src.export_onnx` in an isolated copy with fitted joblib files and engineered training data to reproduce export and sample checks.
