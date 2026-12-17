# Phase 15 · Account-free database

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

SQLAlchemy creates the account-free workspace tables in PostgreSQL. The disposable SQLite tests verify schema and persistence. No live database records or tables are deleted by startup.

| Table | Role |
| --- | --- |
| `workspace_applicants` | Applicant CNIC scoped to a hashed random workspace key; unique within the workspace |
| `workspace_predictions` | Per-assessment decision, score, rate and segment |
| `workspace_inputs` | Original loan and profile inputs, including credit history |
| `workspace_explanations` | Signed SHAP values, feature names and direction |
| `model_metadata` | Optional model metadata schema |

The former accounts, login sessions, staff memberships, audit and ownership tables are no longer part of the active model. The existing hosted database is left intact: former tables and historical records are not queried, migrated or dropped.

Both workflows save applicant, prediction, inputs and explanations atomically. The assigned interest rate is saved for existing loans and the estimated rate for new applicants. Profile, history and stats queries are scoped to the anonymous workspace. Deletion remains disabled. A refresh starts a new workspace; users must enter fictional details, not actual bank data.

[Notebook 13](../notebook/13_database_setup.ipynb) verifies the five current tables against disposable SQLite. [Database code](../database/database.py) · [Workspace tests](../checks/test_workspace.py).
