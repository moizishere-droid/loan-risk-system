# Phase 17 · Streamlit interface

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and structure

Give users one browser interface for assessing loans and revisiting their own records. Streamlit renders native forms and uses the Python HTTP client to call FastAPI. Styling is defined in `frontend/ui/styles.css`. The application provides a public landing page, registration and login, light/dark appearance and a private workspace.

## 2. Workspace sections

| Section | User action | Displayed result |
| --- | --- | --- |
| New Applicant | Enter profile and assigned grade with no rate | Estimated rate, default score, decision, segment, and explanations |
| Existing Loan | Enter profile, assigned grade and rate | Assigned rate, default score, decision, segment, and classification explanations |
| Applicant Profile | Look up canonical CNIC | Account-owned counts and latest assessment |
| Delete Applicant | Review owned records and type DELETE | Confirmation of account-scoped deletion |

## 3. Request and display behavior

The UI calculates loan/income from the supplied amount and income and explains the grade prerequisite. The API independently checks the submission and derives its ratio. The Streamlit client attaches the session bearer token and clears the account state when authorization expires. The page displays the demo threshold and labels the rate as estimated or assigned. Segment membership and signed SHAP impacts are shown separately from the default score. The UI treats SHAP as model contributions.

## 4. Verification and source

Streamlit AppTest checks landing and workspace behavior. The integration check starts Streamlit and FastAPI and verifies both real inference paths with disposable persistence. Optional scripts support responsive browser inspection. The recorded checks do not include a new full browser viewport sweep.

[Frontend entry point](../frontend/app.py), [API client](../frontend/backend_client.py), [stylesheet](../frontend/ui/styles.css), and [UI tests](../checks/test_frontend.py).
