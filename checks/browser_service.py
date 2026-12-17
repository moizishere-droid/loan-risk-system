"""Local browser-check API. Disposable in-memory records; ML outputs are fixtures.

Run only for UI checks: python -m checks.browser_service
Then point Streamlit's API_URL at http://127.0.0.1:18001.
"""
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from checks.test_workspace import WorkspaceTests


class Handler(BaseHTTPRequestHandler):
    def handle_request(self):
        if self.path.startswith(("/applicant/", "/assessment-history")):
            time.sleep(1.5)
        data = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        response = WorkspaceTests.client.request(self.command, self.path, content=data,
                                               headers=dict(self.headers))
        self.send_response(response.status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(response.content)

    do_GET = handle_request
    do_POST = handle_request
    do_DELETE = handle_request

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    WorkspaceTests.setUpClass()
    WorkspaceTests('test_no_account_tables_or_routes').setUp()
    print('Disposable UI-check API: http://127.0.0.1:18001 (fixture predictions)', flush=True)
    HTTPServer(('127.0.0.1', 18001), Handler).serve_forever()
