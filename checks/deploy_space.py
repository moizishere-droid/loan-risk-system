"""User-operated Docker Space upload. Review-only unless --upload is supplied."""
import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT=Path(__file__).resolve().parents[1]
SPACE_ID='Abdulmoiz123/loan-risk-app'
PATTERNS=['Dockerfile','README.md','.dockerignore','.gitattributes','requirements.txt',
    'download_models.py','start_space.py','api/*.py','database/*.py','src/*.py',
    'frontend/*.py','frontend/ui/*.css','models/artifact_manifest.json',
    'models/Notebook_pipelines/*.joblib','models/Project_Parameter_Files/feature_lists.json',
    'models/Project_Parameter_Files/Evalution_result/final_model_config.json',
    'docs/**','notebook/*.ipynb','checks/*.py','requirements-dev.txt','config/config.yaml','pyproject.toml','LICENSE']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upload',action='store_true')
    parser.add_argument('--keep-space-secrets', action='store_true',
                        help='Upload code using HF_TOKEN; leave existing Space secrets untouched.')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'models/artifact_manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('revision'):
        raise SystemExit('Publish models first: python checks/publish_models.py --upload')
    print('Space:',SPACE_ID,'Model revision:',manifest['revision'])
    if not args.upload:
        print('Review only. Add --upload to publish the selected app files.')
        return 0
    load_dotenv(ROOT/'.env')
    token=os.getenv('HF_TOKEN') or None
    database_url=os.getenv('DATABASE_URL','')
    if not args.keep_space_secrets and not database_url.startswith(('postgresql://','postgresql+psycopg2://')):
        raise SystemExit('Set the PostgreSQL DATABASE_URL in .env before deployment.')
    if args.keep_space_secrets and not token:
        raise SystemExit('HF_TOKEN is required when uploading from CI.')
    api=HfApi(token=token)
    api.whoami()
    if api.space_info(SPACE_ID).sdk!='docker':
        raise SystemExit('The target Space must use the Docker SDK.')
    if not args.keep_space_secrets:
        api.add_space_secret(SPACE_ID,key='DATABASE_URL',value=database_url)
        if token:
            api.add_space_secret(SPACE_ID,key='HF_TOKEN',value=token)
    else:
        print('Keeping existing Space secrets; uploading application code only.')
    result=api.upload_folder(repo_id=SPACE_ID,repo_type='space',folder_path=str(ROOT),
        allow_patterns=PATTERNS,
        delete_patterns=['requirements.api.txt','requirements.frontend.txt',
            'requirements.space.txt','requirements_frozen.txt','Dockerfile.api','Dockerfile.frontend',
            'SINGLE_SPACE_GUIDE.md','api/auth.py','frontend/session_component/index.html','checks/test_accounts.py'],commit_message='Deploy verified loan risk portfolio release')
    print('Space commit:',result.oid)
    print('https://huggingface.co/spaces/'+SPACE_ID)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
