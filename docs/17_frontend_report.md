# Phase 17 · Streamlit interface

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

The landing page opens directly. The header provides Home, Workspace and light/dark appearance. The workspace preserves five sidebar sections without account details.

| Section | User action | Displayed result |
| --- | --- | --- |
| New Applicant | Enter a fictional profile and assigned grade | Estimated rate, default score, decision, segment and SHAP |
| Existing Loan | Enter a fictional profile, grade and rate | Assigned rate, score, decision, segment and SHAP |
| Applicant Profile | Find applicant by CNIC | Current-workspace visit summary, inputs and explanation tables |
| Bank Assessment History | Find assessments by CNIC | Current-workspace summaries with time, decision, probability and rate |
| Model Monitoring | Run manual input drift or probability calibration | Aggregate drift distributions, held-out Brier score and ECE, reliability diagram, probability bands and report downloads |

The approved tables follow the same light/dark palette as the interface, with signed contributions and direction labels. Download CSV remains available; table search is removed. Both lookup forms display a spinner with searching/fetching text. The responsive layout adapts to desktop and mobile.

The Streamlit server automatically generates a fresh random workspace key for data requests. No account form, name, email, password or logout exists. Refresh starts Home and a fresh workspace; previously stored records remain in the database but are inaccessible from other workspaces. The public UI is for fictional demo inputs only.

[Frontend](../frontend/app.py) · [Tables](../frontend/tables.py) · [Stylesheet](../frontend/ui/styles.css) · [UI tests](../checks/test_frontend.py).
