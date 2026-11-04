# Current API

FastAPI runs privately at localhost:8000 inside the combined app. Lifespan initializes tables and loads the pinned models, fitted notebook transformers and SHAP explainers. Public routes are root and health; account, prediction, statistics and applicant routes use bearer sessions as appropriate.

The API checks finite inputs, allowed categories, canonical CNIC formatting and age/history consistency. Loan-to-income ratio is derived from amount and income. Both inference workflows use the same fitted transformations as training and require exact final feature order. New applicants predict a rate before classification; existing loans use the assigned rate. Both also receive segmentation and signed explanations.

Notebook 14 verifies real models without saving applicant records. Complete account/persistence behavior is verified separately with disposable data. Production CORS, abuse protection, password recovery and a real financial compliance process are outside the demonstrated scope.
