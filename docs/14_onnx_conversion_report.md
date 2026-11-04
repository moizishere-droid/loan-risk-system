# Current ONNX conversion

All three current estimators are exported and checked with ONNX's graph checker. A stable onnxmltools 1.16.0 LightGBM threshold-rounding defect caused probability differences on a few validation records. The exporter applies the threshold-floor correction documented in the [upstream changelog](https://github.com/onnx/onnxmltools/blob/main/CHANGELOGS.md), matching original and ONNX tree nodes structurally. The upcoming converter release was not available on PyPI, so no unreleased package or modified installed library is required.

Notebook 12 checks a deterministic training sample, and notebook 09 checks every validation/test record against original estimators using the same float32 inputs. Maximum classification probability error is below 0.000001; maximum regression error is below 0.00001 percentage points. Sample-level export details are in `onnx_verification.json`; full-set errors are in `verification_results.json`.

ONNX provides a portable CPU inference representation. A speed improvement is not claimed because no comparative latency benchmark was performed. Source: `src/export_onnx.py`; task helpers: `src/onnx_inference.py`.
