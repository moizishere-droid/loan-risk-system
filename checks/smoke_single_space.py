"""Local integration check using existing models and a disposable SQLite DB.
Run with: python checks/smoke_single_space.py
Requires the model files already downloaded. Does not use the configured Neon DB.
"""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import requests
from download_models import BASE_DIR, FILES
from frontend.backend_client import wait_for_api


def main():
    if not all((BASE_DIR / p).is_file() for _, p in FILES):
        raise RuntimeError('Download model files first: python download_models.py')
    def free_port():
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0))
            return probe.getsockname()[1]
    api_port, ui_port=free_port(),free_port()
    base=f'http://127.0.0.1:{api_port}'
    os.environ['API_URL']=base
    with tempfile.TemporaryDirectory(prefix='loan-risk-check-', dir=ROOT) as tmp:
        env = os.environ.copy()
        env.update(DATABASE_URL='sqlite:///' + (Path(tmp) / 'check.db').as_posix(),
                   HF_HUB_OFFLINE='1', PYTHONIOENCODING='utf-8',
                   LOAN_API_PORT=str(api_port),LOAN_UI_PORT=str(ui_port),LOAN_STOP_FILE=str(Path(tmp)/"stop"))
        log_path = Path(tmp) / 'services.log'
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, 'start_space.py'], cwd=ROOT,
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                assert wait_for_api(base, max_wait=180), 'API did not become ready'
                print('API and model/database readiness: PASS', flush=True)
                response = requests.get(f'http://127.0.0.1:{ui_port}/_stcore/health', timeout=10)
                assert response.status_code == 200, response.text
                print('Streamlit server: PASS', flush=True)
                from streamlit.testing.v1 import AppTest
                ui = AppTest.from_file(str(ROOT / 'frontend/app.py')).run(timeout=30)
                assert not ui.exception, ui.exception
                assert any('Better insight' in item.value for item in ui.markdown)
                base = f'http://127.0.0.1:{api_port}'
                client = requests.Session()
                for workflow in ('new', 'existing'):
                    demo = client.get(f'{base}/demo/assessment/{workflow}', timeout=60)
                    assert demo.status_code == 200, demo.text
                    assert (demo.json()['regression'] is None) == (workflow == 'existing')
                print('Public sample assessments: PASS', flush=True)
                issued = subprocess.check_output(
                    [sys.executable, '-m', 'checks.manage_staff', 'invite', 'smoke-bank',
                     'smoke@example.com', '--slot', 'STAFF-01'], cwd=ROOT, env=env, text=True)
                invite_code = issued.strip().splitlines()[-1].rsplit(' ', 1)[-1]
                registration = client.post(f'{base}/auth/register', json={
                    'email': 'smoke@example.com', 'full_name': 'Smoke Check',
                    'password': 'test-password-123', 'invite_code': invite_code}, timeout=10)
                assert registration.status_code == 201, registration.text
                token = registration.json()['token']
                client.headers['Authorization'] = f'Bearer {token}'
                ui.session_state['token'] = token
                ui.session_state['page'] = 'Workspace'
                ui.run(timeout=30)
                assert not ui.exception, ui.exception
                assert len([b for b in ui.button if b.key and b.key.startswith('nav_')]) == 4
                print('Landing, account creation, and four workspace sections: PASS', flush=True)
                payload = dict(cnic='99999-0000000-0', loan_amnt=5000,
                               loan_grade='A', loan_intent='EDUCATION', loan_percent_income=0.08,
                               person_income=65000, person_age=35, person_emp_length=8.0,
                               person_home_ownership='MORTGAGE', cb_person_default_on_file='N',
                               cb_person_cred_hist_length=10.0)
                base = f'http://127.0.0.1:{api_port}'
                for path, data in [('new', payload), ('existing', {**payload, 'loan_int_rate': 12.0})]:
                    response = client.post(f'{base}/predict/{path}', json=data, timeout=60)
                    assert response.status_code == 200, response.text
                    result = response.json()
                    assert result['classification']['decision'] in ('APPROVED', 'REJECTED')
                    cls=result['classification']
                    assert all(r['shap_impact']>0 for r in cls['reasons_for_default'])
                    assert all(r['shap_impact']<0 for r in cls['reasons_against_default'])
                    assert result['regression'] is not None if path == 'new' else result['regression'] is None
                    print(f'{path} prediction with ONNX and SHAP: PASS', flush=True)
                response = client.get(f'{base}/applicant/{payload["cnic"]}', timeout=10)
                assert response.status_code == 200 and response.json()['total_visits'] == 2, response.text
                response = client.delete(f'{base}/applicant/{payload["cnic"]}', timeout=10)
                assert response.status_code == 403, response.text
                history = client.post(f'{base}/staff/assessment-history', json={'cnic': payload['cnic']}, timeout=10)
                assert history.status_code == 200 and len(history.json()['assessments']) == 2, history.text
                print('Applicant persistence and read-only bank history: PASS', flush=True)
            except BaseException:
                print(log_path.read_text(encoding='utf-8', errors='replace')[-7000:])
                raise
            finally:
                # SIGTERM permits supervisor cleanup on Linux; Windows uses Ctrl+Break
                # only with a process group, so explicitly stop descendants on Windows.
                (Path(tmp) / 'stop').touch()
                process.wait(timeout=30)
                # Windows can release descendant SQLite handles after taskkill returns.
                for attempt in range(50):
                    try:
                        (Path(tmp) / 'check.db').unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if attempt == 49:
                            raise
                        time.sleep(0.1)


if __name__ == '__main__':
    main()
