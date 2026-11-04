# Current frontend

One branded Streamlit application with a public landing page, registration/login, light/dark appearance and four private workspace sections. Native forms call the private FastAPI service. The loan-to-income ratio is derived from entered amount/income, and the grade field explains that the grade must already be lender-assigned.

Results distinguish default score, demo threshold, estimated/assigned rate, segment membership and signed SHAP effects. SHAP factors are model contributions rather than causal explanations. Profile and deletion flows are account-scoped; deletion requires reviewing records and typing DELETE.

Current UI flows are covered by native Streamlit tests and the real-model integration check. Existing optional browser scripts remain for responsive checks; no new full browser screenshot sweep is claimed. Source: `frontend/app.py`, `frontend/backend_client.py`, `frontend/ui/styles.css`.
