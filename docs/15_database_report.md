# Current database

Eight SQLAlchemy tables: applicants, predictions, inputs, explanations, model_metadata, users, auth_sessions and prediction_owners. Accounts store salted password hashes; sessions store hashed bearer tokens with expiry. Ownership links scope records and statistics to the signed-in account, including matching CNICs assessed by different accounts. Unassigned legacy predictions are not exposed to new accounts.

Saving a prediction, input and explanations is one transaction and rolls back together. Account-scoped deletion preserves other accounts' records. New-applicant predicted rates and existing assigned rates are stored for consistent statistics. The model_metadata table exists; automatic population/monitoring is not implemented.

Notebook 13 verifies the current schema in memory. Account isolation, rollback and deletion are tested with disposable SQLite data. Neon connectivity was separately checked with read-only SELECT 1; no production records were changed during verification.
