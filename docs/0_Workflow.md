# Project workflow

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Use the numbered notebooks to see each phase in action and the reports below to review its decisions, inputs, and outputs. Reusable definitions live in the source files. Reports use the current shared-profile split and pinned model release.

## 2. Phase map

| Phase | Report | Main output |
| --- | --- | --- |
| 1–2 | [Project overview](1_Project_Overall.md), [problem framing](2_Problem_Framing.md) | Tasks, assumptions, and application workflows |
| 3–5 | [Data](3_data.md), [validation](4_validation_report.md), [splitting](5_splitting_report.md) | Raw audit, cleaned rows, and shared train/validation/test assignments |
| 6–8 | [EDA](6_eda_report.md), [preprocessing](7_preprocessing_report.md), [feature engineering](8_feature_engineering_report.md) | Training profile, fitted transforms, and ordered model matrices |
| 9–10 | [Baselines](9_baseline_model_report.md), [training](10_model_training_report.md) | Validation comparisons and selected fitted estimators |
| 11–14 | [Evaluation](11_model_evaluation_report.md), [explainability](12_model_explainability_report.md), [selection](13_model_selection_report.md), [ONNX](14_onnx_conversion_report.md) | Held-out scores, SHAP, selected metadata, and portable graphs |
| 15–17 | [Database](15_database_report.md), [API](16_api_report.md), [frontend](17_frontend_report.md) | Accounts, inference and persistence, and browser workflows |
| 18–19 | [Testing](18_testing_report.md), [deployment](19_docker_report.md) | Verification results and hosting configuration |

## 3. Execution order

Notebooks 01–08 cover collection through training. During a rebuild, notebook 12's export logic must run before notebook 09's final ONNX evaluation. Notebook 10 explains the selected models. Notebook 11 records the choices and metrics after selection. Notebooks 13–15 verify the database, API, and integrated application.

## 4. Reproduction and verification

Run `python checks/check_notebook_sources.py` to verify 16 exported notebook definitions against reusable source. To rebuild in an isolated checkout with the original CSV, use `python checks/reproduce.py --train`. That command writes splits, transforms, selected models, ONNX graphs, evaluation, explanations, and a refreshed manifest. Source agreement and data/model verification are distinct checks. See [testing](18_testing_report.md) for both.
