# Current preprocessing

Fit medians, IQR capping bounds, ordinal/one-hot encoders and base scalers on training only. Grade order is A–G; grade is scaled consistently with the other model inputs. Employment and credit history are capped by age minus 18. The model-compatible income ratio uses amount/(income+1). Credit-history length is used in cleaning and excluded from the predictive feature set. OTHER home ownership is represented by the omitted category.

The fitted objects are saved once in `models/Notebook_pipelines/preprocessing_pipeline.joblib`. Validation/test call `transform` only. Processed float32 values cross a decimal CSV boundary before feature engineering; the runtime reproduces this precision convention. Target values are never statistics inputs for regression. Independent training refits, fitted row counts and feature reconstruction are asserted in final evaluation. Evidence: `preprocessing_audit.json`, notebook 05 and `src/preprocessing_pipeline.py`.
