from fastapi import APIRouter, Depends, HTTPException, Header
import hashlib
from threading import BoundedSemaphore
from typing import Literal
from sqlalchemy.orm import Session
from sqlalchemy import text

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


def workspace_scope(x_workspace_key: str = Header(..., pattern=r'^[A-Za-z0-9_-]{43}$')):
    """Opaque random workspace partition, generated automatically by the UI.

    No account, password, login, or user/session table exists. The private API
    hashes the partition key so stored records never contain the raw key.
    """
    return hashlib.sha256(x_workspace_key.encode('ascii')).hexdigest()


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
def stats(db: Session = Depends(get_db), scope: str = Depends(workspace_scope)):
    """
    Prediction statistics endpoint.
    Returns total, approved, rejected counts and averages.
    """
    return get_prediction_stats(db, scope)


# Bound manual analyses so a public demo cannot run multiple heavy drift reports concurrently.
_drift_slot = BoundedSemaphore(1)


@router.post('/monitoring/drift', tags=['Monitoring'])
def monitoring_drift(source: Literal['workspace', 'holdout', 'simulated'] = 'workspace',
                     db: Session = Depends(get_db), scope: str = Depends(workspace_scope)):
    if not _drift_slot.acquire(blocking=False):
        raise HTTPException(429, 'Another drift analysis is running. Please retry shortly.')
    try:
        from api.monitoring import run_drift
        return run_drift(db, scope, source)
    except ImportError:
        raise HTTPException(503, 'Evidently is not installed. Install the project requirements.')
    except (OSError, ValueError, KeyError, RuntimeError):
        raise HTTPException(503, 'Drift analysis is unavailable. Check the selected data and monitoring dependencies.')
    finally:
        _drift_slot.release()


@router.post('/monitoring/calibration', tags=['Monitoring'])
def monitoring_calibration(bins: int = 5, scope: str = Depends(workspace_scope)):
    # The fixed labelled public holdout is read-only; no database session is needed.
    from api.calibration import BIN_OPTIONS, run_calibration
    if bins not in BIN_OPTIONS:
        raise HTTPException(422, 'Choose 5, 10 or 20 probability bins.')
    if not is_loaded():
        raise HTTPException(503, 'Models are loading. Please retry shortly.')
    if not _drift_slot.acquire(blocking=False):
        raise HTTPException(429, 'Another monitoring analysis is running. Please retry shortly.')
    try:
        return run_calibration(bins)
    except (OSError, ValueError, KeyError, RuntimeError, IndexError):
        raise HTTPException(503, 'Calibration assessment is unavailable. Check the pinned holdout and model artifacts.')
    finally:
        _drift_slot.release()


class StaffHistoryRequest(CnicInput):
    cnic: str


@router.post("/assessment-history", tags=["Applicant"])
def staff_assessment_history(data: StaffHistoryRequest, db: Session = Depends(get_db),
                             scope: str = Depends(workspace_scope)):
    applicant, history = get_applicant_history(db, data.cnic, scope)
    assessments = [
        {
            'prediction_id': pred.id,
            'assessed_at': pred.timestamp,
            'assessed_by': 'Demo workspace',
            'model_decision': pred.decision,
            'default_probability': pred.default_probability,
            'interest_rate': pred.interest_rate,
        }
        for pred in history
    ]
    return {'assessments': assessments}


# APPLICANT - GET BY CNIC
@router.get("/applicant/{cnic}", response_model=ApplicantResponse,tags=["Applicant"])
def get_applicant(cnic: str, db: Session = Depends(get_db), scope: str = Depends(workspace_scope)):
    """
    Get full applicant profile by CNIC.
    Returns:
        - Applicant summary (visits, approved, rejected)
        - Last visit full detail (decision, inputs, SHAP)
        - Visit totals within the current anonymous workspace
    """
    # Get applicant
    applicant, history = get_applicant_history(db, cnic, scope)

    if not applicant:
        raise HTTPException(
            status_code=404,
            detail=f"No applicant found with CNIC: {cnic}"
        )

    pred = history[0]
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
        cb_person_default_on_file = inp.cb_person_default_on_file if inp else None,
        cb_person_cred_hist_length = inp.cb_person_cred_hist_length if inp else None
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

    last_visit = PredictionRecord(
        prediction_id       = pred.id,
        decision            = pred.decision,
        default_probability = pred.default_probability,
        interest_rate       = pred.interest_rate,
        cluster_label       = pred.cluster_label,
        inputs              = input_record,
        explanations        = exp_records
    )

    profile = ApplicantResponse(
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
    )
    return profile


@router.delete("/applicant/{cnic}", tags=["Applicant"])
def delete_applicant(cnic: str, scope: str = Depends(workspace_scope)):
    raise HTTPException(403, 'Assessments are read-only.')


@router.post("/predict/new", response_model=PredictionResponse, tags=["Predict"])
def predict_new(input_data : NewApplicantInput, db : Session = Depends(get_db), scope: str = Depends(workspace_scope)):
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
            workspace_key   = scope,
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
            detail="Prediction failed. Please retry in a moment."
        )


# PREDICT — EXISTING LOAN
@router.post("/predict/existing", response_model=PredictionResponse, tags=["Predict"])
def predict_existing(input_data : ExistingLoanInput, db : Session = Depends(get_db), scope: str = Depends(workspace_scope)):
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
            workspace_key   = scope,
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
            detail="Prediction failed. Please retry in a moment."
        )
