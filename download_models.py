"""Download exactly the model release recorded in the artifact manifest."""
import hashlib
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

BASE_DIR=Path(__file__).resolve().parent
load_dotenv(BASE_DIR/'.env')
MANIFEST_PATH=BASE_DIR/'models/artifact_manifest.json'


def read_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))


MONITORING_DATA = {'data/splits/X_train_cls.csv', 'data/splits/X_test_cls.csv',
                   'data/splits/y_test_cls.csv'}
FILES=[(p,p) for p,metadata in read_manifest()['files'].items()
       if metadata['source']=='hub' or p in MONITORING_DATA]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def download_all():
    manifest=read_manifest()
    print('Model release:',manifest.get('revision') or 'local-unpublished',flush=True)
    for name,metadata in manifest['files'].items():
        if metadata['source']=='training' and name not in MONITORING_DATA:
            continue
        destination=BASE_DIR/name
        if destination.is_file():
            if digest(destination)!=metadata['sha256']:
                raise RuntimeError(f'Artifact integrity check failed: {name}. Restore the selected release; do not mix model versions.')
            print('VERIFIED',name,flush=True)
            continue
        if metadata['source']=='bundled':
            raise FileNotFoundError(f'Required bundled training transformer is missing: {name}')
        if not manifest.get('revision'):
            raise RuntimeError('Publish the selected model release with checks/publish_models.py --upload before deploying.')
        destination.parent.mkdir(parents=True,exist_ok=True)
        hf_hub_download(repo_id=manifest['repo_id'],repo_type='model',filename=name,
            revision=manifest['revision'],token=os.getenv('HF_TOKEN') or None,local_dir=str(BASE_DIR))
        if digest(destination)!=metadata['sha256']:
            raise RuntimeError(f'Downloaded artifact does not match its manifest: {name}')
        print('DOWNLOADED AND VERIFIED',name,flush=True)
    print('All model artifacts verified',flush=True)


if __name__=='__main__':
    download_all()
