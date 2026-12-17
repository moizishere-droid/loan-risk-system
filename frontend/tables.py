"""Theme-aware semantic tables with CSV exports and escaped cell content."""

import csv
import html
import io
import math

import streamlit as st


def _text(value):
    return 'Not provided' if value is None else str(value)


def _csv_value(value):
    # Prevent formula injection when a CSV is opened in a spreadsheet.
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def csv_data(columns, rows):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows([_csv_value(value) for value in row] for row in rows)
    return buffer.getvalue()


def raw_csv(records):
    """Preserve every original data field, including model feature identifiers."""
    columns = list(dict.fromkeys(key for record in records for key in record))
    return csv_data(columns, ([record.get(col) for col in columns] for record in records))


def render_table(title, columns, rows, *, key, kind='generic', export_records=None):
    """Render a responsive table and an export button; deliberately no search box."""
    rows = list(rows)
    left, right = st.columns([3, 1.15], gap='small')
    with left:
        st.markdown(f'<div class="lr-table-title">{html.escape(title)}</div>',
                    unsafe_allow_html=True)
    with right:
        data = raw_csv(export_records) if export_records else csv_data(columns, rows)
        st.download_button('Download CSV', data, file_name=f'{key}.csv',
                           mime='text/csv', key=f'csv_{key}', use_container_width=True)

    head = ''.join(f'<th scope="col">{html.escape(col)}</th>' for col in columns)
    body = []
    for row in rows:
        cells = []
        for col, val in zip(columns, row):
            cell_class = ''
            content = html.escape(_text(val))
            if col == 'SHAP impact' and isinstance(val, (int, float)) and math.isfinite(val):
                cell_class = 'lr-number'
                if val > 0:
                    cell_class += ' lr-up'
                elif val < 0:
                    cell_class += ' lr-down'
                content = f'{val:+.4f}' if val else '0.0000'
            elif col == 'Direction' and val:
                direction = str(val).lower()
                tone = 'up' if direction.startswith('increases') else 'down' if direction.startswith('decreases') else ''
                content = f'<span class="lr-direction {tone}">{html.escape(str(val).capitalize())}</span>'
            elif col == 'Status' and val in ('Drift detected', 'No drift'):
                tone = 'up' if val == 'Drift detected' else 'down'
                content = f'<span class="lr-direction {tone}">{html.escape(str(val))}</span>'
            elif col == 'Model decision' and val:
                decision = str(val).upper()
                tone = 'down' if decision == 'APPROVED' else 'up' if decision == 'REJECTED' else ''
                content = f'<span class="lr-direction {tone}">{html.escape(str(val).title())}</span>'
            elif col in ('Default probability', 'Interest rate', 'Assessment ID'):
                cell_class = 'lr-number'
            if col == 'Factor':
                # Row headings make the table easier to navigate with assistive technology.
                cells.append(f'<th scope="row" data-label="{html.escape(col, quote=True)}" class="lr-factor">{content}</th>')
            else:
                cells.append(f'<td data-label="{html.escape(col, quote=True)}" class="{cell_class}">{content}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    if not rows:
        body.append(f'<tr><td colspan="{len(columns)}">No records available.</td></tr>')
    st.markdown(
        f'<div class="lr-table-frame"><table class="lr-table {kind}" aria-label="{html.escape(title, quote=True)}">'
        '<thead><tr>' + head + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_factors(title, records, *, key):
    rows = [
        (row.get('readable_name') or row.get('feature_name') or row.get('feature'),
         row.get('shap_impact'), row.get('direction'))
        for row in records
    ]
    render_table(title, ['Factor', 'SHAP impact', 'Direction'], rows,
                 key=key, kind='shap', export_records=records)


INPUT_LABELS = {
    'loan_amnt': 'Loan amount', 'loan_int_rate': 'Assigned interest rate',
    'loan_grade': 'Loan grade', 'loan_percent_income': 'Loan-to-income ratio',
    'loan_intent': 'Loan purpose', 'person_income': 'Annual income',
    'person_age': 'Age', 'person_emp_length': 'Employment length',
    'person_home_ownership': 'Home ownership',
    'cb_person_default_on_file': 'Previous default',
    'cb_person_cred_hist_length': 'Credit history length',
}
PURPOSE_LABELS = {'DEBTCONSOLIDATION': 'Debt consolidation', 'HOMEIMPROVEMENT': 'Home improvement'}


def _input_value(key, value):
    if value is None:
        return 'Not provided'
    if key in ('loan_amnt', 'person_income'):
        return f'${float(value):,.2f}'
    if key == 'loan_int_rate':
        return f'{float(value):.4g}%'
    if key == 'loan_percent_income':
        return f'{float(value):.1%}'
    if key in ('person_age', 'person_emp_length', 'cb_person_cred_hist_length'):
        return f'{float(value):g} years'
    if key == 'cb_person_default_on_file':
        return {'Y': 'Yes', 'N': 'No'}.get(value, value)
    if key == 'loan_intent':
        return PURPOSE_LABELS.get(value, str(value).title())
    if key == 'person_home_ownership':
        return str(value).title()
    return value


def render_saved_inputs(inputs, *, key):
    records = [{'Field': field, 'Value': value} for field, value in inputs.items()]
    rows = [(INPUT_LABELS.get(field, field.replace('_', ' ').title()), _input_value(field, value))
            for field, value in inputs.items()]
    render_table('Saved applicant inputs', ['Field', 'Value'], rows,
                 key=key, kind='kv', export_records=records)


def render_history(assessments, *, key):
    def number(value, fmt):
        return format(value, fmt) if isinstance(value, (int, float)) else 'Not provided'

    rows = [
        (f"#{row['prediction_id']}", str(row.get('assessed_at') or 'Not provided').replace('T', ' '),
         row.get('assessed_by'), row.get('model_decision'),
         number(row.get('default_probability'), '.2%'),
         number(row.get('interest_rate'), '.4f') + '%' if row.get('interest_rate') is not None else 'Not provided')
        for row in assessments
    ]
    render_table('Assessment history',
                 ['Assessment ID', 'Assessed at', 'Assessed by', 'Model decision',
                  'Default probability', 'Interest rate'], rows,
                 key=key, kind='history', export_records=assessments)
