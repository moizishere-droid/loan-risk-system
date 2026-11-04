"""User-operated model release upload. No upload occurs without --upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upload',action='store_true')
    args=parser.parse_args()
    path=ROOT/'models/artifact_manifest.json'
    manifest=json.loads(path.read_text(encoding='utf-8'))
    names=list(manifest['files'])
    for name in names:
        with (ROOT/name).open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=manifest['files'][name]['sha256']:
            raise SystemExit(f'Integrity mismatch: {name}. Rerun the release verification before uploading.')
        print(name)
    if not args.upload:
        print('Review only. Add --upload to publish these selected assets to',manifest['repo_id'])
        return 0
    load_dotenv(ROOT/'.env')
    api=HfApi(token=os.getenv('HF_TOKEN') or None)
    api.whoami()  # Validate credentials before making changes.
    existing=set(api.list_repo_files(manifest['repo_id'],repo_type='model'))
    operations=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(ROOT/name)) for name in names]
    operations.append(CommitOperationAdd(path_in_repo='README.md',path_or_fileobj=str(ROOT/'docs/MODEL_CARD.md')))
    # Remove only the four superseded fitted pipelines; current transformers ship with code.
    old=[f'models/Production_pipelines/{name}.joblib' for name in
        ['cls_pipeline','reg_pipeline','cls_fe_pipeline','reg_fe_pipeline']]
    operations.extend(CommitOperationDelete(path_in_repo=name) for name in old if name in existing)
    result=api.create_commit(repo_id=manifest['repo_id'],repo_type='model',operations=operations,
        commit_message='Publish notebook-verified loan risk model release')
    manifest['revision']=result.oid
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Model release published:',result.oid)
    print('Local manifest updated. Include models/artifact_manifest.json in your GitHub and Space uploads.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
