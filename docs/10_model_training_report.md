# Current retraining and validation selection

All final estimators were freshly fitted after the shared split. Seven LightGBM settings, six Random Forest settings and four GMM covariance choices were evaluated. The threshold is fixed at 0.6. Candidates read training and validation files only; no test file is opened during training or selection. A GMM must place at least 10% of validation records in each cluster to be eligible.

Best validation F1: 0.8377125; best validation regression R²: 0.9079330; best eligible validation silhouette: 0.2261297. Full per-candidate settings and values are saved in `training_experiments.json`; actual selected estimator parameters are in `final_model_config.json`.

No fresh CV score is claimed. Original CV and Optuna figures from older preprocessing/splits do not describe this rebuild and are removed from the current report. Adding CV later requires fitting transformations inside each training fold and preserving groups. Notebook 08 is the executed experiment; `src/model.py` is its verified reproduction code.
