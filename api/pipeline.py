import json
from pathlib import Path
import numpy as np
import pandas as pd



from api.model_loader import (
    get_cls_session, get_reg_session, get_cluster_session,
    get_cls_pipeline, get_reg_pipeline,
    get_cls_fe_pipeline, get_reg_fe_pipeline,
    get_cls_explainer, get_reg_explainer,
    get_cls_features, get_reg_features
)


# CONSTANTS
BEST_THRESHOLD_CLS = 0.6
CONFIG_ROOT = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
CLUSTER_LABELS = {int(k):v for k,v in json.loads((CONFIG_ROOT / 'models/Project_Parameter_Files/Evalution_result/final_model_config.json').read_text(encoding='utf-8'))['clustering']['cluster_labels'].items()}

# PLAIN REASONS — MAPS
GRADE_MAP = {
    'A': 'A (Excellent)', 'B': 'B (Good)',     'C': 'C (Fair)',
    'D': 'D (Poor)',      'E': 'E (Very Poor)', 'F': 'F (Bad)',
    'G': 'G (Very Bad)'
}
INTENT_MAP = {
    'DEBTCONSOLIDATION': 'debt consolidation',
    'EDUCATION'        : 'education',
    'HOMEIMPROVEMENT'  : 'home improvement',
    'MEDICAL'          : 'medical expenses',
    'PERSONAL'         : 'personal use',
    'VENTURE'          : 'business venture'
}
READABLE_NAMES = {
    'person_age'                      : 'Age',
    'person_income'                   : 'Annual Income',
    'person_emp_length'               : 'Employment Length',
    'loan_amnt'                       : 'Loan Amount',
    'loan_int_rate'                   : 'Interest Rate',
    'loan_percent_income'             : 'Loan to Income Ratio',
    'loan_grade'                      : 'Loan Grade',
    'cb_person_default_on_file'       : 'Previous Default',
    'person_home_ownership_MORTGAGE'  : 'Home Ownership (Mortgage)',
    'person_home_ownership_OWN'       : 'Home Ownership (Own)',
    'person_home_ownership_RENT'      : 'Home Ownership (Rent)',
    'loan_intent_DEBTCONSOLIDATION'   : 'Loan Intent (Debt Consolidation)',
    'loan_intent_EDUCATION'           : 'Loan Intent (Education)',
    'loan_intent_HOMEIMPROVEMENT'     : 'Loan Intent (Home Improvement)',
    'loan_intent_MEDICAL'             : 'Loan Intent (Medical)',
    'loan_intent_PERSONAL'            : 'Loan Intent (Personal)',
    'loan_intent_VENTURE'             : 'Loan Intent (Venture)',
    'income_to_loan_ratio'            : 'Income to Loan Ratio',
    'loan_to_age_ratio'               : 'Loan to Age Ratio',
    'income_per_emp_year'             : 'Income per Employment Year',
    'loan_grade_x_loan_int_rate'      : 'Loan Grade x Interest Rate',
    'loan_grade_x_loan_percent_income': 'Loan Grade x Loan Income Ratio',
    'loan_grade_x_loan_amnt'          : 'Loan Grade x Loan Amount',
    'person_age_x_person_emp_length'  : 'Age x Employment Length',
    'debt_burden_score'               : 'Debt Burden Score',
}

# HELPER — PREPROCESS --> Ready Features For Onnx Model
def _preprocess(input_dict, pipeline, fe_pipeline, feature_names):
    """Apply exactly the notebook-fitted transformations, preserving feature names."""
    raw = pd.DataFrame([input_dict])
    result = fe_pipeline.transform(pipeline.transform(raw))
    if result.columns.tolist() != feature_names:
        raise ValueError('Engineered feature order does not match the model contract')
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Engineered features must be finite')
    return result.astype(np.float32)


# HELPER — INFERENCE --> output from model
def _predict_cls(X_fe):
    """Run classification ONNX inference."""
    session    = get_cls_session()
    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: X_fe.values.astype(np.float32)})
    prob       = float(np.array([p[1] for p in outputs[1]])[0])
    decision   = 'REJECTED' if prob >= BEST_THRESHOLD_CLS else 'APPROVED'
    return decision, prob

def _predict_reg(X_fe):
    """Run regression ONNX inference."""
    session    = get_reg_session()
    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: X_fe.values.astype(np.float32)})
    return round(float(outputs[0].ravel()[0]), 4)

def _predict_cluster(X_fe):
    """Run clustering ONNX inference."""
    session    = get_cluster_session()
    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: X_fe.values.astype(np.float32)})
    cluster_id    = int(outputs[0].ravel()[0])
    cluster_label = CLUSTER_LABELS[cluster_id]
    high_id = next(k for k,v in CLUSTER_LABELS.items() if v == 'High Value Borrower')
    standard_id = next(k for k,v in CLUSTER_LABELS.items() if v == 'Standard Borrower')
    prob_high = round(float(outputs[1][0][high_id]),4)
    prob_std = round(float(outputs[1][0][standard_id]),4)
    return cluster_id, cluster_label, prob_high, prob_std


# HELPER — SHAP
def _get_cls_shap(X_fe):
    """Get SHAP explanations for classification."""
    explainer   = get_cls_explainer()
    cls_features= get_cls_features()
    shap_vals   = explainer.shap_values(X_fe)
    vals        = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    shap_series = pd.Series(vals, index=cls_features)

    reasons_for = [
        {'feature'      : f,
        'readable_name': READABLE_NAMES.get(f, f),
        'feature_value': round(float(X_fe[f].values[0]), 4),
        'shap_impact'  : round(float(v), 4),
        'direction'    : 'increases default risk'}
        for f, v in shap_series[shap_series > 0.00005].nlargest(5).items()
    ]
    reasons_against = [
        {'feature'      : f,
        'readable_name': READABLE_NAMES.get(f, f),
        'feature_value': round(float(X_fe[f].values[0]), 4),
        'shap_impact'  : round(float(v), 4),
        'direction'    : 'decreases default risk'}
        for f, v in shap_series[shap_series < -0.00005].nsmallest(5).items()
    ]
    return reasons_for, reasons_against

def _get_reg_shap(X_fe):
    """Get SHAP explanations for regression."""
    explainer   = get_reg_explainer()
    reg_features= get_reg_features()
    shap_vals   = explainer.shap_values(X_fe)
    vals        = shap_vals[0][0] if isinstance(shap_vals, list) else shap_vals[0]
    shap_series = pd.Series(vals, index=reg_features)

    reasons_high = [
        {'feature'      : f,
        'readable_name': READABLE_NAMES.get(f, f),
        'feature_value': round(float(X_fe[f].values[0]), 4),
        'shap_impact'  : round(float(v), 4),
        'direction'    : 'increases interest rate'}
        for f, v in shap_series[shap_series > 0.00005].nlargest(5).items()
    ]
    reasons_low = [
        {'feature'      : f,
        'readable_name': READABLE_NAMES.get(f, f),
        'feature_value': round(float(X_fe[f].values[0]), 4),
        'shap_impact'  : round(float(v), 4),
        'direction'    : 'decreases interest rate'}
        for f, v in shap_series[shap_series < -0.00005].nsmallest(5).items()
    ]
    return reasons_high, reasons_low


# HELPER — PLAIN REASONS
def _generate_plain_reasons(decision, default_prob, predicted_rate,
                              shap_for, shap_against, shap_high, shap_low,
                              original_input, workflow):
    """Describe signed model contributions without inventing causal or category claims."""
    decision_reasons = [
        f"Demo recommendation: {decision}. Model default score: {default_prob:.1%}; "
        f"decision threshold: {BEST_THRESHOLD_CLS:.0%}."
    ]
    # An absent one-hot category can contribute too. Do not infer the person's
    # actual category, or call a raw value high/low, solely from a feature's name.
    for reason in shap_for[:3]:
        decision_reasons.append(f"{reason['readable_name']} raises the model's default score for this profile.")
    for reason in shap_against[:3]:
        decision_reasons.append(f"{reason['readable_name']} lowers the model's default score for this profile.")
    rate_reasons = []
    if workflow == 'new_applicant' and predicted_rate is not None:
        rate_reasons.append(f"Estimated interest rate: {predicted_rate:.2f}%.")
        for reason in shap_high[:2]:
            rate_reasons.append(f"{reason['readable_name']} raises the model's estimated rate.")
        for reason in shap_low[:2]:
            rate_reasons.append(f"{reason['readable_name']} lowers the model's estimated rate.")
    return {'decision_reasons': decision_reasons, 'rate_reasons': rate_reasons}


# WORKFLOW 1 — NEW APPLICANT
def run_new_applicant(input_data: dict) -> dict:
    """
    New Applicant workflow.
    Steps: Regression → Classification → Clustering → SHAP → Plain Reasons
    Args:
        input_data: dict with 10 fields (no loan_int_rate)
    Returns:
        dict: full prediction result
    """
    cls_features = get_cls_features()
    reg_features = get_reg_features()

    # Step 1 — Regression
    reg_input = {**input_data, 'loan_status': 0}
    X_fe_reg  = _preprocess(reg_input, get_reg_pipeline(),
                             get_reg_fe_pipeline(), reg_features)
    predicted_rate = _predict_reg(X_fe_reg)

    # Step 2 — Classification
    cls_input = {**input_data,
                 'loan_int_rate': predicted_rate,
                 'loan_status'  : 0}
    X_fe_cls  = _preprocess(cls_input, get_cls_pipeline(),
                             get_cls_fe_pipeline(), cls_features)
    decision, prob = _predict_cls(X_fe_cls)

    # Step 3 — Clustering
    cluster_id, cluster_label, prob_high, prob_std = _predict_cluster(X_fe_cls)

    # Step 4 — SHAP
    reasons_for,     reasons_against = _get_cls_shap(X_fe_cls)
    reasons_high,    reasons_low     = _get_reg_shap(X_fe_reg)

    # Step 5 — Plain reasons
    plain_reasons = _generate_plain_reasons(
        decision       = decision,
        default_prob   = prob,
        predicted_rate = predicted_rate,
        shap_for       = reasons_for,
        shap_against   = reasons_against,
        shap_high      = reasons_high,
        shap_low       = reasons_low,
        original_input = input_data,
        workflow       = 'new_applicant'
    )

    return {
        'workflow'       : 'new_applicant',
        'prediction_data': {
            'classification': {
                'decision'               : decision,
                'default_probability'    : round(prob, 4),
                'threshold'              : BEST_THRESHOLD_CLS,
                'reasons_for_default'    : reasons_for,
                'reasons_against_default': reasons_against
            },
            'regression': {
                'predicted_interest_rate': predicted_rate,
                'reasons_high_rate'      : reasons_high,
                'reasons_low_rate'       : reasons_low
            },
            'clustering': {
                'cluster_id'   : cluster_id,
                'cluster_label': cluster_label,
                'probabilities': {
                    'High Value Borrower': prob_high,
                    'Standard Borrower'  : prob_std
                }
            },
            'plain_reasons': plain_reasons
        },
        'input_data': input_data
    }


# WORKFLOW 2 — EXISTING LOAN
def run_existing_loan(input_data: dict) -> dict:
    """
    Existing Loan workflow.
    Steps: Classification → Clustering → SHAP → Plain Reasons
    Regression is skipped — loan_int_rate already provided.
    Args:
        input_data: dict with 11 fields (with loan_int_rate)
    Returns:
        dict: full prediction result
    """
    cls_features = get_cls_features()

    # Step 1 — Classification
    cls_input = {**input_data, 'loan_status': 0}
    X_fe_cls  = _preprocess(cls_input, get_cls_pipeline(),
                             get_cls_fe_pipeline(), cls_features)
    decision, prob = _predict_cls(X_fe_cls)

    # Step 2 — Clustering
    cluster_id, cluster_label, prob_high, prob_std = _predict_cluster(X_fe_cls)

    # Step 3 — SHAP
    reasons_for, reasons_against = _get_cls_shap(X_fe_cls)

    # Step 4 — Plain reasons
    plain_reasons = _generate_plain_reasons(
        decision       = decision,
        default_prob   = prob,
        predicted_rate = None,
        shap_for       = reasons_for,
        shap_against   = reasons_against,
        shap_high      = [],
        shap_low       = [],
        original_input = input_data,
        workflow       = 'existing_loan'
    )

    return {
        'workflow'       : 'existing_loan',
        'prediction_data': {
            'classification': {
                'decision'               : decision,
                'default_probability'    : round(prob, 4),
                'threshold'              : BEST_THRESHOLD_CLS,
                'reasons_for_default'    : reasons_for,
                'reasons_against_default': reasons_against
            },
            'clustering': {
                'cluster_id'   : cluster_id,
                'cluster_label': cluster_label,
                'probabilities': {
                    'High Value Borrower': prob_high,
                    'Standard Borrower'  : prob_std
                }
            },
            'plain_reasons': plain_reasons
        },
        'input_data': input_data
    }