"""Account-free landing and isolated demonstration workspaces."""
import html
import json
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st
from frontend.tables import render_factors, render_history, render_saved_inputs, render_table

API_URL = os.getenv('API_URL', 'http://127.0.0.1:8000').rstrip('/')
st.set_page_config(page_title='Loan Risk Assessment', page_icon='🏦', layout='wide')

def select_page(page):
    st.session_state.page = page


def api_request(method, path, **kwargs):
    """Send mutations once, with no automatic prediction/deletion retries."""
    headers = {}
    if path != '/health':
        if 'workspace_key' not in st.session_state:
            st.session_state.workspace_key = secrets.token_urlsafe(32)
        headers['X-Workspace-Key'] = st.session_state.workspace_key
    try:
        response = requests.request(method, f'{API_URL}{path}', headers=headers,
                                    timeout=kwargs.pop('timeout', 60), **kwargs)
        data = response.json()
    except (requests.RequestException, ValueError):
        st.error('The assessment service is unavailable. Please try again in a moment.')
        return None
    if response.status_code >= 400:
        detail = data.get('detail', 'We could not complete this request.') if isinstance(data, dict) else ''
        if isinstance(detail, list):
            detail = ' '.join(f"{item.get('loc', ['Input'])[-1]}: {item.get('msg', 'Invalid value')}"
                              for item in detail)
        st.error(detail or 'We could not complete this request.')
        return None
    return data


def heading(eyebrow, title, subtitle=''):
    st.markdown(f'<div class="eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def render_header():
    brand, home, workspace, theme = st.columns([5.4, 1, 1.4, 0.6])
    with brand:
        st.markdown('<div class="brand-marker"></div>', unsafe_allow_html=True)
        st.button('Loan Risk Assessment', key='brand_home', use_container_width=True,
                  on_click=select_page, args=('Home',))
    with home:
        st.button('Home', use_container_width=True, on_click=select_page, args=('Home',))
    with workspace:
        st.button('Workspace', use_container_width=True, on_click=select_page, args=('Workspace',))
    with theme:
        st.button('◐', key='theme_toggle',
                  use_container_width=True, on_click=toggle_appearance)
    st.markdown('<div class="header-rule"></div>', unsafe_allow_html=True)


def toggle_appearance():
    st.session_state.appearance = 'Dark' if st.session_state.appearance == 'Light' else 'Light'


def landing():
    left, right = st.columns([1.15, 1], gap='large')
    with left:
        st.markdown('<div class="hero"><div class="eyebrow">Clarity in every assessment</div>'
                    '<h1>Better insight.<br>Confident lending.</h1>'
                    '<p>Assess loan risk, estimate interest rates, and understand the factors '
                    'behind every prediction — in one focused workspace.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('''<div class="overview"><div class="overline">ASSESSMENT OVERVIEW <span>Illustrative data</span></div>
<div class="pill">Assessment complete</div><h2 class="approved">Approved</h2>
<p>Personal loan · $10,000</p><div class="sample-metrics">
<div><strong>8.4%</strong><small>Default probability</small></div>
<div><strong>11.2%</strong><small>Estimated rate</small></div>
<div><strong>A</strong><small>Loan grade</small></div></div>
<div class="sample-reason">No previous default <span>Lowers risk</span></div>
<div class="sample-reason">Lower loan burden <span>Lowers risk</span></div>
<small>Understand the decision, beyond a single score.</small></div>''', unsafe_allow_html=True)
    st.divider()
    for column, number, title, text in zip(st.columns(3), ['01 / Assess', '02 / Understand', '03 / Manage'],
            ['One workspace. Two workflows.', 'Reasons you can follow.', 'Keep applicant context close.'],
            ['Evaluate a new applicant or review an existing loan with its assigned interest rate.',
             'See default probability, borrower segment, and the factors shaping each prediction.',
             'Look up assessments and applicant records from your current demo workspace.']):
        with column:
            st.markdown(f'<div class="eyebrow">{number}</div>', unsafe_allow_html=True)
            st.subheader(title)
            st.caption(text)


def input_form(existing=False):
    st.markdown('#### 01 / Personal information')
    a, b = st.columns(2)
    with a:
        cnic = st.text_input('CNIC', placeholder='42101-1234567-1', max_chars=15,
                             help='Use a fictional CNIC only. Do not enter real bank or applicant information.')
        income = st.number_input('Annual income ($)', min_value=1.0, value=50000.0, step=1000.0)
        home = st.selectbox('Home ownership', ['Rent', 'Own', 'Mortgage', 'Other']).upper()
    with b:
        age = st.number_input('Age', min_value=18, max_value=99, value=30)
        employment = st.number_input('Employment length (years)', min_value=0.0, max_value=80.0, value=5.0, step=0.5)
    st.markdown('#### 02 / Loan details')
    a, b = st.columns(2)
    with a:
        amount = st.number_input('Loan amount ($)', min_value=1.0, value=10000.0, step=500.0)
        intent = st.selectbox('Loan purpose', ['Personal', 'Education', 'Medical', 'Debt consolidation',
                                              'Home improvement', 'Venture']).replace(' ', '').upper()
    with b:
        grade = st.selectbox('Loan grade', list('ABCDEFG'), help='Use the lender-assigned grade. This demo does not determine the grade.')
        ratio = amount / income
        st.caption('Loan-to-income ratio is calculated from the amount and annual income when submitted.')
        rate = st.number_input('Assigned interest rate (%)', min_value=0.1, max_value=99.9,
                               value=12.0, step=0.1) if existing else None
    st.markdown('#### 03 / Credit history')
    a, b = st.columns(2)
    with a:
        default = 'Y' if st.selectbox('Previous default', ['No', 'Yes']) == 'Yes' else 'N'
    with b:
        history = st.number_input('Credit history (years)', min_value=0.0, max_value=80.0, value=5.0, step=0.5)
    payload = dict(cnic=cnic.strip(), person_age=age, person_income=income,
                   person_emp_length=employment, person_home_ownership=home, loan_amnt=amount,
                   loan_grade=grade, loan_intent=intent, loan_percent_income=ratio,
                   cb_person_default_on_file=default, cb_person_cred_hist_length=history)
    if existing:
        payload['loan_int_rate'] = rate
    return payload


def valid_cnic(value):
    return bool(re.fullmatch(r'(?:[0-9]{13}|[0-9]{5}-[0-9]{7}-[0-9])', value))


def canonical_cnic(value):
    digits = value.replace('-', '')
    return f'{digits[:5]}-{digits[5:12]}-{digits[12]}'


def show_result(data, assigned_rate=None):
    cls, reg, cluster = data['classification'], data.get('regression'), data['clustering']
    st.subheader('Assessment results')
    st.caption('Educational model estimates. The recommendation is a demo output; segment membership is not approval probability.')
    st.caption(f"Prediction #{data['prediction_id']} · {data['workflow'].replace('_', ' ').title()}")
    message = f"{cls['decision'].title()} · Default probability: {cls['default_probability']:.1%}"
    (st.success if cls['decision'] == 'APPROVED' else st.error)(message)
    a, b, c = st.columns(3)
    a.metric('Default probability', f"{cls['default_probability']:.1%}")
    b.metric('Decision threshold', f"{cls['threshold']:.0%}")
    rate = reg['predicted_interest_rate'] if reg else assigned_rate
    c.metric('Predicted rate' if reg else 'Assigned rate', f'{rate:.2f}%' if rate is not None else '—')
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader('Why this decision?')
            reasons = data.get('plain_reasons') or {}
            for reason in reasons.get('decision_reasons', []):
                st.write(f'• {reason}')
            if not reasons.get('decision_reasons'):
                st.caption('Expand the model details below to see contributing factors.')
            if reg and reasons.get('rate_reasons'):
                st.markdown('**Interest rate factors**')
                for reason in reasons['rate_reasons']:
                    st.write(f'• {reason}')
    with b:
        with st.container(border=True):
            st.subheader('Borrower segment')
            st.write(cluster['cluster_label'])
            for label, probability in cluster['probabilities'].items():
                st.caption(f'{label} · {probability:.1%}')
                st.progress(min(1.0, max(0.0, probability)))
    with st.expander('Model explanation details (SHAP)'):
        st.caption('SHAP explains model contributions relative to a background sample. Feature values are transformed inputs; contributions do not prove causes.')
        render_factors('Decision factors', cls['reasons_for_default'] + cls['reasons_against_default'],
                       key=f"decision-{data['prediction_id']}")
        if reg:
            render_factors('Interest rate factors', reg['reasons_high_rate'] + reg['reasons_low_rate'],
                           key=f"interest-rate-{data['prediction_id']}")


def assessment(existing=False):
    heading('Assessment workspace', 'Existing loan' if existing else 'New applicant',
            'Assess risk using an existing loan’s assigned interest rate.' if existing else
            'Build an applicant profile to estimate risk and interest rate. Use fictional details only.')
    key = 'existing' if existing else 'new'
    with st.container(border=True):
        with st.form(f'{key}_assessment'):
            payload = input_form(existing)
            submitted = st.form_submit_button('Run assessment →', type='primary', use_container_width=True)
        if submitted:
            st.session_state.pop(f'{key}_result', None)
            if not valid_cnic(payload['cnic']):
                st.error('Enter a valid CNIC: 13 digits or 42101-1234567-1.')
            else:
                payload['cnic'] = canonical_cnic(payload['cnic'])
                with st.spinner('Assessing the applicant…'):
                    result = api_request('POST', f'/predict/{key}', json=payload)
                if result:
                    st.session_state[f'{key}_result'] = (result, payload.get('loan_int_rate'))
    if st.session_state.get(f'{key}_result'):
        data, rate = st.session_state[f'{key}_result']
        show_result(data, rate)


def show_profile(data):
    st.subheader('Applicant summary')
    cols = st.columns(4)
    for column, label, value in zip(cols, ['Total visits', 'Approved', 'Rejected', 'Last decision'],
            [data['total_visits'], data['total_approved'], data['total_rejected'], data['last_decision'] or '—']):
        column.metric(label, value)
    st.caption(f"First seen: {data['first_seen']} · Last seen: {data['last_seen']}")
    a, b = st.columns(2)
    a.metric('Last loan amount', f"${data['last_loan_amnt']:,.0f}" if data.get('last_loan_amnt') is not None else '—')
    b.metric('Last interest rate', f"{data['last_interest_rate']:.2f}%" if data.get('last_interest_rate') is not None else '—')
    visit = data.get('last_visit')
    if visit:
        with st.expander('Last visit: inputs and explanations', expanded=True):
            st.write(f"Prediction #{visit['prediction_id']} · {visit['decision']}")
            if visit.get('default_probability') is not None:
                st.caption(f"Default probability: {visit['default_probability']:.1%}")
            if visit.get('inputs'):
                render_saved_inputs(visit['inputs'], key=f"saved-inputs-{visit['prediction_id']}")
            if visit.get('explanations'):
                explanations = visit['explanations']
                labels = {'classification': 'Saved explanations: default risk',
                          'regression': 'Saved explanations: interest rate'}
                for task in dict.fromkeys(row.get('task') for row in explanations):
                    group = [row for row in explanations if row.get('task') == task]
                    render_factors(labels.get(task, 'Saved explanations'), group,
                                   key=f"saved-{task}-{visit['prediction_id']}")


def applicant_records():
    heading('Applicant records', 'Applicant profile',
            'Find the latest saved visit for an applicant in this demo workspace.')
    with st.container(border=True):
        with st.form('profile_search'):
            cnic = st.text_input('Applicant CNIC', placeholder='42101-1234567-1', max_chars=15)
            search = st.form_submit_button('Find applicant', type='primary')
        if search:
            st.session_state.pop('profile_data', None)
            if not valid_cnic(cnic.strip()):
                st.error('Enter a valid CNIC.')
            else:
                with st.spinner('Searching for the applicant and fetching profile details…'):
                    data = api_request('GET', f'/applicant/{quote(canonical_cnic(cnic.strip()), safe="")}')
                if data:
                    st.session_state.profile_data = data
        data = st.session_state.get('profile_data')
        if data:
            st.write(f"CNIC: {data['cnic']}")
            show_profile(data)


def select_workflow(section):
    st.session_state.workflow = section


def bank_assessments():
    heading('Applicant records', 'Bank assessment history',
            'Search assessments recorded in this demo workspace.')
    with st.form('bank_assessment_search'):
        cnic = st.text_input('Applicant CNIC', max_chars=15)
        submitted = st.form_submit_button('Find assessments', type='primary')
    if submitted:
        st.session_state.pop('bank_history_data', None)
        if not valid_cnic(cnic.strip()):
            st.error('Enter a valid CNIC: 13 digits or 42101-1234567-1.')
            return
        with st.spinner('Searching for the applicant and fetching assessment history…'):
            data = api_request('POST', '/assessment-history', json={'cnic': cnic.strip()})
        if data is not None:
            st.session_state.bank_history_data = data
    data = st.session_state.get('bank_history_data')
    if data is not None:
        if data['assessments']:
            render_history(data['assessments'], key='bank-assessment-history')
        else:
            st.info('No assessments found for this CNIC in your current workspace.')


def model_monitoring():
    heading('Assessment workspace', 'Model monitoring',
            'Monitor input distributions and assess the reliability of predicted default probabilities.')
    view = st.radio('Monitoring view', ['Data drift', 'Probability calibration'],
                    horizontal=True, label_visibility='collapsed', key='monitoring_view')
    if view == 'Probability calibration':
        calibration_monitoring()
    else:
        drift_monitoring()


def drift_monitoring():
    sources = {'Current workspace': 'workspace', 'Held-out test data (demo)': 'holdout',
               'Simulated shift (demo)': 'simulated'}
    with st.container(border=True):
        selection = st.selectbox('Data to compare', list(sources), key='monitoring_source')
        source = sources[selection]
        if source == 'workspace':
            st.caption('Latest assessment per distinct fictional applicant in this session only. '
                       'At least 30 complete profiles are needed; up to 1,000 are compared.')
        elif source == 'holdout':
            st.caption('Demonstration using the pinned held-out public dataset. Not live monitoring results.')
        else:
            st.caption('Demonstration with deliberately shifted fictional features. Not live monitoring results.')
        if st.button('Run drift analysis', type='primary', key='run_drift'):
            with st.spinner('Comparing feature distributions with Evidently…'):
                result = api_request('POST', '/monitoring/drift', params={'source': source}, timeout=90)
            if result:
                st.session_state.monitoring_report = result
                if result['status'] == 'ready' and source == 'workspace':
                    history = st.session_state.setdefault('monitoring_history', [])
                    history.append((result['generated_at'], result['current_rows'], result['drifted_features']))
                    st.session_state.monitoring_history = history[-20:]
            else:
                st.session_state.pop('monitoring_report', None)
    report = st.session_state.get('monitoring_report')
    if not report or report['source'] != source:
        st.info('Select a data source and run drift analysis to display the report.')
        return
    if report['status'] == 'insufficient_data':
        st.info(f"Not enough data: {report['current_rows']} complete profiles available; "
                f"at least {report['minimum_rows']} are required. Try the demonstration to explore the dashboard.")
        return
    cols = st.columns(3)
    cols[0].metric('Dataset drift', 'Detected' if report['dataset_drift'] else 'Not detected')
    cols[1].metric('Features monitored', report['features_monitored'])
    cols[2].metric('Features with drift', report['drifted_features'])
    st.caption(f"Reference: {report['reference_rows']:,} training rows • Comparison: "
               f"{report['current_rows']:,} rows • Report generated: {report['generated_at']}")
    st.caption('Dataset drift is flagged when at least half the monitored features drift. '
               'These are input-distribution signals, not evidence of accuracy loss or model failure.')
    rows = [(f['label'], f"{f['score']:.4f}", f"{f['threshold']:.2f}",
             'Drift detected' if f['drift'] else 'No drift', f['method']) for f in report['factors']]
    render_table('Data drift analysis', ['Feature', 'Drift score', 'Threshold', 'Status', 'Distance method'],
                 rows, key=f'drift-{source}', kind='history')
    st.markdown('#### Feature distribution')
    selected = st.selectbox('Compare feature', [f['label'] for f in report['factors']], key='drift_feature')
    feature = next(f for f in report['factors'] if f['label'] == selected)
    st.markdown('<div class="drift-legend"><span class="drift-ref-key"></span> Training reference '
                '<span class="drift-current-key"></span> Comparison data</div>', unsafe_allow_html=True)
    bars = []
    for row in feature['distribution']:
        label = html.escape(str(row['label']))
        a, b = (max(0, min(100, float(row[k]))) for k in ('reference_pct', 'current_pct'))
        bars.append(f'<div class="drift-row"><div class="drift-bin">{label}</div>'
                    f'<div class="drift-pair"><div><div class="drift-track"><div class="drift-ref" style="width:{a:.2f}%"></div></div><small>{a:.1f}%</small></div>'
                    f'<div><div class="drift-track"><div class="drift-current" style="width:{b:.2f}%"></div></div><small>{b:.1f}%</small></div></div></div>')
    st.markdown('<div class="drift-chart">' + ''.join(bars) + '</div>', unsafe_allow_html=True)
    if source == 'workspace' and st.session_state.get('monitoring_history'):
        render_table('Workspace monitoring history (this session)',
                     ['Generated at', 'Profiles', 'Drifting features'],
                     list(reversed(st.session_state.monitoring_history)), key='drift-history', kind='history')
    st.download_button('Download full report (JSON)', json.dumps(report, indent=2),
                       file_name=f'drift-{source}.json', mime='application/json')
    st.caption('Input monitoring does not require retraining. Model performance monitoring requires actual loan outcome labels.')


def calibration_chart(bands):
    """Theme-aware reliability diagram, using the same values as the CSV table."""
    import altair as alt

    dark = st.session_state.get('appearance') == 'Dark'
    paper, text, muted, line, accent = (
        ('#1c2420', '#edf4ef', '#adbbb2', '#36483d', '#99d9c8') if dark else
        ('#ffffff', '#202e28', '#65756c', '#dfe7e2', '#246f60'))
    axis = alt.Axis(format='.0%', tickCount=6, labelColor=muted, titleColor=text,
                    gridColor=line, domainColor=muted, tickColor=muted, labelFontSize=11)
    x = alt.X('mean_prediction:Q', title='Mean predicted default probability',
              scale=alt.Scale(domain=[0, 1]), axis=axis)
    y = alt.Y('observed_default_rate:Q', title='Observed default rate',
              scale=alt.Scale(domain=[0, 1]), axis=axis)
    ideal = alt.Chart(alt.Data(values=[{'mean_prediction': 0, 'observed_default_rate': 0},
                                       {'mean_prediction': 1, 'observed_default_rate': 1}])).mark_line(
        color=muted, strokeDash=[6, 5], strokeWidth=1.5).encode(x=x, y=y)
    points = [b for b in bands if b['count']]
    series = alt.Chart(alt.Data(values=points)).encode(
        x=x, y=y, order='lower:Q',
        tooltip=[alt.Tooltip('count:Q', title='Records', format=',d'),
                 alt.Tooltip('mean_prediction:Q', title='Mean prediction', format='.2%'),
                 alt.Tooltip('observed_default_rate:Q', title='Observed default', format='.2%')])
    chart = alt.layer(ideal, series.mark_line(color=accent, strokeWidth=2.5),
                      series.mark_circle(color=accent, size=75, opacity=1)).properties(height=320)
    chart = chart.configure(background=paper).configure_view(stroke=None).configure_axis(
        labelFont='Inter, sans-serif', titleFont='Inter, sans-serif', titleFontSize=11)
    st.markdown('<div class="calibration-legend"><span class="calibration-ideal-key"></span> Perfect calibration '
                '<span class="calibration-model-key"></span> Model probabilities</div>', unsafe_allow_html=True)
    st.altair_chart(chart, use_container_width=True, theme=None)
    st.caption('Above diagonal: risk underestimated. Below diagonal: risk overestimated. '
               'Empty probability bands have no plotted points.')


def calibration_monitoring():
    options = {'5 equal-width bins': 5, '10 equal-width bins': 10, '20 equal-width bins': 20}
    st.info('Held-out classifier evaluation. The recorded-rate inputs and actual default labels '
            'come from the fixed public test set; this is not live monitoring or an assessment of the new-applicant chain.')
    with st.container(border=True):
        source, grouping = st.columns([1, 1])
        with source:
            st.selectbox('Evaluation dataset', ['Held-out test data'], disabled=True,
                         key='calibration_source')
        with grouping:
            selection = st.selectbox('Probability bins', list(options), key='calibration_bins')
        bins = options[selection]
        if st.button('Run calibration assessment', type='primary', key='run_calibration'):
            with st.spinner('Evaluating model probabilities against observed outcomes.'):
                result = api_request('POST', '/monitoring/calibration', params={'bins': bins}, timeout=90)
            if result:
                st.session_state.calibration_report = result
            else:
                st.session_state.pop('calibration_report', None)
        st.caption('Default-risk classifier · Original probabilities · No retraining or threshold changes')

    report = st.session_state.get('calibration_report')
    if not report or report.get('bin_count') != bins:
        st.caption('Run calibration assessment to display the report for the selected probability bands.')
        return

    metrics = st.columns(3)
    for column, label, value, detail in zip(metrics,
            ['Brier score', 'Expected calibration error', 'Evaluation records'],
            [f"{report['brier_score']:.4f}", f"{report['ece'] * 100:.2f} pp", f"{report['rows']:,}"],
            ['Lower is better', 'Weighted absolute probability gap', 'Held-out test set']):
        with column:
            with st.container(border=True):
                st.metric(label, value)
                st.caption(detail)
    st.caption(f"{bins} equal-width bins · Report generated: {report['generated_at']} · pp = percentage points")

    with st.container(border=True):
        st.markdown('#### Reliability diagram')
        st.caption('Compare predicted default probability with the observed default rate.')
        calibration_chart(report['bands'])

    def rate(value):
        return '—' if value is None else f'{value:.2%}'

    rows = [(f"{b['lower']:.0%}–{'<' if b['upper'] < 1 else ''}{b['upper']:.0%}",
             f"{b['count']:,}", rate(b['mean_prediction']), rate(b['observed_default_rate']),
             '—' if b['gap'] is None else f"{100 * b['gap']:+.2f}") for b in report['bands']]
    render_table('Calibration by probability band',
                 ['Probability band', 'Records', 'Mean prediction', 'Observed default', 'Gap (pp)'],
                 rows, key=f'calibration-{bins}', kind='history', export_records=report['bands'])
    st.caption('CSV exports raw fractions (0–1), counts and default counts for reproducibility. '
               'Gap = observed minus predicted probability. ECE depends on the bin selection.')
    st.info('Calibration measures probability reliability, not classification accuracy or fairness. '
            'Small or empty bins need careful interpretation. This previously explored public test set '
            'is not independent external validation; future observed loan outcomes are required for live performance monitoring.')


def workspace():
    with st.sidebar:
        st.markdown('<div class="eyebrow">Your workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-heading">Loan management</div>', unsafe_allow_html=True)
        section = st.session_state.setdefault('workflow', 'New Applicant')
        for label, key in [('New Applicant', 'nav_new'), ('Existing Loan', 'nav_existing'),
                           ('Applicant Profile', 'nav_profile'), ('Bank Assessment History', 'nav_bank'),
                           ('Model Monitoring', 'nav_monitoring')]:
            st.button(label, key=key, use_container_width=True,
                      type='primary' if section == label else 'secondary',
                      on_click=select_workflow, args=(label,))
        st.markdown('<div class="sidebar-note-rule"></div>', unsafe_allow_html=True)
        st.caption('Authorized staff at your bank can review assessments in a secured deployment.')
        st.caption('Demo only. Use fictional CNICs and details. Records are accessible only in this session.')
    if section in ['New Applicant', 'Existing Loan']:
        # A healthy model service does not need another database readiness check
        # on every widget rerun. Failures are checked again on the next attempt.
        if time.monotonic() - st.session_state.get('ready_at', float('-inf')) >= 15:
            health = api_request('GET', '/health', timeout=10)
            if health is None:
                return
            if health.get('status') != 'healthy' or not health.get('models') or not all(
                    value is True for value in health['models'].values()):
                st.info('The prediction service is starting. Please retry in a moment.')
                st.button('Retry connection')
                return
            st.session_state.ready_at = time.monotonic()
        assessment(section == 'Existing Loan')
    elif section == 'Bank Assessment History':
        bank_assessments()
    elif section == 'Model Monitoring':
        model_monitoring()
    else:
        applicant_records()


def main():
    st.session_state.setdefault('page', 'Home')
    appearance = st.session_state.setdefault('appearance', 'Light')
    css = (Path(__file__).parent / 'ui' / 'styles.css').read_text(encoding='utf-8')
    palette = '''--lr-bg:#151a18;--lr-paper:#1c2420;--lr-text:#edf4ef;--lr-muted:#adbbb2;
    --lr-line:#36483d;--lr-accent:#99d9c8;--lr-accent-hover:#b8eddf;--lr-soft:#253e33;--lr-on:#123428;
    --lr-warn-bg:#453125;--lr-warn:#f7bf8d;color-scheme:dark;''' if appearance == 'Dark' else '''
    --lr-bg:#f7f9f8;--lr-paper:#fff;--lr-text:#202e28;--lr-muted:#65756c;
    --lr-line:#dfe7e2;--lr-accent:#246f60;--lr-accent-hover:#18584b;--lr-soft:#edf5f1;--lr-on:#fff;
    --lr-warn-bg:#fff3e7;--lr-warn:#8d4b13;color-scheme:light;'''
    st.markdown(f'<style>:root{{{palette}}}{css}</style>', unsafe_allow_html=True)
    render_header()
    page = st.session_state.page
    if page == 'Home':
        landing()
    else:
        workspace()
    st.markdown('<div class="footer">Loan Risk Assessment System <span>Assess · Understand · Manage</span></div>',
                unsafe_allow_html=True)


main()
