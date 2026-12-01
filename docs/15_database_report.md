# Phase 15 · Database and account ownership

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and tools

Store assessments, original inputs, and explanations with account-scoped access. SQLAlchemy defines the schema and transactions, psycopg2 connects to PostgreSQL, and disposable SQLite runs verification. Set connectivity through `DATABASE_URL` or the supported database environment fields.

## 2. Schema

| Table | Role |
| --- | --- |
| `users` | Account ID, canonical email, name and salted password hash |
| `auth_sessions` | Hashed bearer tokens with user ID and expiry |
| `applicants` | Shared canonical CNIC and applicant summary |
| `predictions` | Per-assessment decision, score, rate and cluster result |
| `prediction_owners` | Prediction-to-user ownership used by authenticated queries |
| `inputs` | Loan and profile inputs saved with the prediction |
| `explanations` | Per-feature values, impact and direction |
| `model_metadata` | Metadata schema for model records |

## 3. Save, read and delete

1. Resolve or create the applicant by canonical CNIC. Save the prediction, owner link, inputs and explanatory factors within a transaction. A failure rolls back the entire assessment.
2. Scope lookup, latest assessment and statistics to the signed-in account through ownership. Two accounts can use the same CNIC without seeing each other's assessments. Unassigned legacy rows remain outside new account views.
3. Delete owned predictions and their dependent rows. Preserve other owners' rows. Remove the shared applicant only if no predictions remain.

Both workflows persist a rate, using the estimated value for New Applicant and the supplied value for Existing Loan. The schema does not automatically populate model metadata or attach artifact lineage to each prediction.

## 4. Verification and source

[Notebook 13](../notebook/13_database_setup.ipynb) verifies the eight-table schema with an in-memory database. [Account tests](../checks/test_accounts.py) exercise owner isolation, rollback and deletion with disposable SQLite. A prior Neon check used read-only `SELECT 1`. See [database implementation](../database/database.py) and [test evidence](application_checks.json).
