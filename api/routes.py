from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from api.auth import current_user
from database.database import StaffLookup, StaffMembership, User

from api.model_loader import is_loaded, get_model_status

from api.pipeline import run_new_applicant, run_existing_loan

from api.schemas import (
    NewApplicantInput, ExistingLoanInput,
    PredictionResponse, HealthResponse, StatsResponse,
    ApplicantResponse, PredictionRecord,
    InputRecord, ExplanationRecord, CnicInput
)
from database.database import (
    get_session, close_session,
    save_full_prediction, get_prediction_stats,
    get_applicant_history
)


router = APIRouter()

# Public reviewers can run either workflow on this fictional profile.
DEMO_APPLICANT = {
    'cnic': '99999-0000000-0', 'loan_amnt': 5000, 'loan_grade': 'A',
    'loan_intent': 'EDUCATION', 'loan_percent_income': 5000 / 65000,
    'person_income': 65000, 'person_age': 35, 'person_emp_length': 8,
    'person_home_ownership': 'MORTGAGE', 'cb_person_default_on_file': 'N',
    'cb_person_cred_hist_length': 10,
}


@lru_cache(maxsize=2)
def demo_assessment(workflow):
    if workflow == 'new':
        result = run_new_applicant(DEMO_APPLICANT.copy())
    else:
        result = run_existing_loan({**DEMO_APPLICANT, 'loan_int_rate': 12.0})
    return {'workflow': result['workflow'], 'regression': None, **result['prediction_data']}


@router.get('/demo/assessment/{workflow}', tags=['Portfolio Demo'])
def portfolio_demo(workflow: Literal['new', 'existing']):
    if not is_loaded():
        raise HTTPException(503, 'The assessment service is starting. Please try again.')
    return demo_assessment(workflow)


# DEPENDENCY — DB SESSION
def get_db():
    """FastAPI dependency — provides a DB session per request."""
    session = get_session()
    try:
        yield session
    finally:
        close_session(session)


# HEALTH & STATS
@router.get("/", tags=["Root"])
def root():
    """Root endpoint — API info."""
    return {
        "name"   : "Loan Risk Assessment System",
        "version": "1.0.0",
        "status" : "running"
    }

@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health(db: Session = Depends(get_db)):
    """
    Health check endpoint.
    Returns model load status and DB connection status.
    """
    try:
        db.execute(text("SELECT 1"))
        db_ok  = True
    except Exception:
        db_ok  = False

    models = get_model_status()
    models['database'] = db_ok

    return HealthResponse(
        status  = "healthy" if is_loaded() and db_ok else "unhealthy",
        version = "1.0.0",
        models  = models
    )

@router.get("/stats", response_model=StatsResponse, tags=["Stats"])
def stats(db: Session = Depends(get_db), user: User = Depends(current_user)):
    """
    Prediction statistics endpoint.
    Returns total, approved, rejected counts and averages.
    """
    return get_prediction_stats(db, user.id)


class StaffHistoryRequest(CnicInput):
    cnic: str


@router.post("/staff/assessment-history", tags=["Applicant"])
def staff_assessment_history(data: StaffHistoryRequest, db: Session = Depends(get_db),
                             user: User = Depends(current_user)):
    membership = db.get(StaffMembership, user.id)
    if membership is None or membership.slot is None:
        raise HTTPException(403, 'An active bank staff account is required.')
    applicant, history = get_applicant_history(db, data.cnic, bank=membership.bank)
    assessments = [
        {
            'prediction_id': pred.id,
            'assessed_at': pred.timestamp,
            'assessed_by': db.get(User, pred.ownership.user_id).full_name,
            'model_decision': pred.decision,
            'default_probability': pred.default_probability,
            'interest_rate': pred.interest_rate,
        }
        for pred in history
    ]
    db.add(StaffLookup(user_id=user.id, bank=membership.bank,
                       applicant_id=applicant.id if applicant else None))
    db.commit()
    return {'assessments': assessments}


# APPLICANT - GET BY CNIC
@router.get("/applicant/{cnic}", response_model=ApplicantResponse,tags=["Applicant"])
def get_applicant(cnic: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """
    Get full applicant profile by CNIC.
    Returns:
        - Applicant summary (visits, approved, rejected)
        - Last visit full detail (decision, inputs, SHAP)
        - Full prediction history
    """
    # Get applicant
    applicant, history = get_applicant_history(db, cnic, user.id)

    if not applicant:
        raise HTTPException(
            status_code=404,
            detail=f"No applicant found with CNIC: {cnic}"
        )

    # Build prediction records
    prediction_records = []
    for pred in history:
        # Get inputs for this prediction
        inp = pred.inputs[0] if pred.inputs else None
        exps = pred.explanations

        # Build input record
        input_record = InputRecord(
            loan_amnt                 = inp.loan_amnt                 if inp else None,
            loan_int_rate             = inp.loan_int_rate             if inp else None,
            loan_grade                = inp.loan_grade                if inp else None,
            loan_percent_income       = inp.loan_percent_income       if inp else None,
            loan_intent               = inp.loan_intent               if inp else None,
            person_income             = inp.person_income             if inp else None,
            person_age                = inp.person_age                if inp else None,
            person_emp_length         = inp.person_emp_length         if inp else None,
            person_home_ownership     = inp.person_home_ownership     if inp else None,
            cb_person_default_on_file = inp.cb_person_default_on_file if inp else None
        ) if inp else None

        # Build explanation records
        exp_records = [
            ExplanationRecord(
                task          = e.task,
                feature_name  = e.feature_name,
                readable_name = e.readable_name,
                shap_impact   = e.shap_impact,
                direction     = e.direction
            ) for e in exps
        ]

        prediction_records.append(PredictionRecord(
            prediction_id       = pred.id,
            decision            = pred.decision,
            default_probability = pred.default_probability,
            interest_rate       = pred.interest_rate,
            cluster_label       = pred.cluster_label,
            inputs              = input_record,
            explanations        = exp_records
        ))

    # Last visit = most recent prediction
    last_visit = prediction_records[0] if prediction_records else None

    return ApplicantResponse(
        cnic               = applicant.cnic,
        first_seen         = str(history[-1].timestamp),
        last_seen          = str(history[0].timestamp),
        total_visits       = len(history),
        total_approved     = sum(p.decision == 'APPROVED' for p in history),
        total_rejected     = sum(p.decision == 'REJECTED' for p in history),
        last_decision      = history[0].decision,
        last_loan_amnt     = last_visit.inputs.loan_amnt if last_visit.inputs else None,
        last_interest_rate = (last_visit.interest_rate if last_visit.interest_rate is not None
                              else last_visit.inputs.loan_int_rate if last_visit.inputs else None),
        last_visit         = last_visit,
        #history            = prediction_records   -> we can uncomment it but for now no
    )


@router.delete("/applicant/{cnic}", tags=["Applicant"])
def delete_applicant(cnic: str, user: User = Depends(current_user)):
    raise HTTPException(403, 'Staff assessments are read-only.')


@router.post("/predict/new", response_model=PredictionResponse, tags=["Predict"])
def predict_new(input_data : NewApplicantInput, db : Session = Depends(get_db), user: User = Depends(current_user)):
    """
    New Applicant workflow.
    - No loan_int_rate provided
    - Runs: Regression → Classification → Clustering → SHAP
    - Saves full prediction to database
    """
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Models not loaded yet. Please retry in a moment."
        )
    try:
        # Run pipeline
        result = run_new_applicant(input_data.model_dump())
        # Save to DB
        saved = save_full_prediction(
            session         = db,
            cnic            = input_data.cnic,
            user_id         = user.id,
            prediction_data = result['prediction_data'],
            input_data      = result['input_data'],
            explanations = (
                [{'task': 'classification', **r}
                for r in result['prediction_data']['classification']['reasons_for_default']] +
                [{'task': 'classification', **r}
                for r in result['prediction_data']['classification']['reasons_against_default']] +
                [{'task': 'regression', **r}
                for r in result['prediction_data']['regression']['reasons_high_rate']] +
                [{'task': 'regression', **r}
                for r in result['prediction_data']['regression']['reasons_low_rate']]
            )
        )
        # Build response
        return PredictionResponse(
            prediction_id  = saved['prediction'].id,
            workflow       = result['workflow'],
            classification = result['prediction_data']['classification'],
            regression     = result['prediction_data']['regression'],
            clustering     = result['prediction_data']['clustering'],
            plain_reasons  = result['prediction_data']['plain_reasons']
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# PREDICT — EXISTING LOAN
@router.post("/predict/existing", response_model=PredictionResponse, tags=["Predict"])
def predict_existing(input_data : ExistingLoanInput, db : Session = Depends(get_db), user: User = Depends(current_user)):
    """
    Existing Loan workflow.
    - loan_int_rate is provided
    - Runs: Classification → Clustering → SHAP
    - Regression is skipped
    - Saves full prediction to database
    """
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Models not loaded yet. Please retry in a moment."
        )
    try:
        # Run pipeline
        result = run_existing_loan(input_data.model_dump())
        # Save to DB
        saved = save_full_prediction(
            session         = db,
            cnic            = input_data.cnic,
            user_id         = user.id,
            prediction_data = result['prediction_data'],
            input_data      = result['input_data'],
            explanations = (
                [{'task': 'classification', **r}
                for r in result['prediction_data']['classification']['reasons_for_default']] +
                [{'task': 'classification', **r}
                for r in result['prediction_data']['classification']['reasons_against_default']]
            )
        )
        # Build response
        return PredictionResponse(
            prediction_id  = saved['prediction'].id,
            workflow       = result['workflow'],
            classification = result['prediction_data']['classification'],
            regression     = None,
            clustering     = result['prediction_data']['clustering'],
            plain_reasons  = result['prediction_data']['plain_reasons']
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
