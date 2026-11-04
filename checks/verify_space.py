"""Read-only check of the live Space and its exact selected model release."""
import json
import os
from pathlib import Path
import time
from dotenv import dotenv_values
from huggingface_hub import HfApi
import requests

ROOT=Path(__file__).resolve().parents[1]
SPACE_ID='Abdulmoiz123/loan-risk-app'
APP_URL='https://abdulmoiz123-loan-risk-app.hf.space'


def main():
    manifest=json.loads((ROOT/'models/artifact_manifest.json').read_text(encoding='utf-8'))
    revision=manifest.get('revision')
    if not revision:
        print('Publish models first, then upload the Space.');return 2
    token=os.getenv('HF_TOKEN') or dotenv_values(ROOT/'.env').get('HF_TOKEN')
    api=HfApi(token=token)
    stage=api.get_space_runtime(SPACE_ID).stage
    print('Space stage:',stage)
    if stage!='RUNNING':return 2
    response=requests.get(APP_URL+'/_stcore/health',timeout=20)
    response.raise_for_status()
    matched=False;loaded=False;started=time.monotonic()
    headers={'Authorization':f'Bearer {token}'} if token else {}
    try:
        with requests.get(f'https://huggingface.co/api/spaces/{SPACE_ID}/logs/run',headers=headers,
                          stream=True,timeout=(10,20)) as logs:
            logs.raise_for_status()
            for line in logs.iter_lines(chunk_size=1,decode_unicode=True):
                if isinstance(line,bytes):line=line.decode('utf-8',errors='replace')
                if f'Model release: {revision}' in line:matched=True
                if 'All models loaded successfully' in line:loaded=True
                if matched and loaded:break
                if time.monotonic()-started>30:break
    except requests.RequestException:
        pass
    if not (matched and loaded):
        print('UI is reachable; exact release/model startup is not confirmed yet. Inspect Space build/run logs and retry.');return 2
    print('Public UI, model/database startup and selected model revision: PASS')
    print('Model revision:',revision)
    print('Review both workflows in the browser:',APP_URL)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
