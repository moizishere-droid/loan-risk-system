"""Check that exported source exactly matches its verified notebook cell."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    checked=0
    for path in sorted((ROOT/'notebook').glob('*.ipynb')):
        notebook=json.loads(path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            target=cell.get('metadata',{}).get('export_to')
            if not target:
                continue
            if cell.get('execution_count') is None or any(o.get('output_type')=='error' for o in cell.get('outputs',[])):
                raise SystemExit(f'Exported cell has not passed execution: {path.name} -> {target}')
            source=''.join(cell['source'])
            if (ROOT/target).read_text(encoding='utf-8')!=source:
                raise SystemExit(f'Notebook/source mismatch: {path.name} -> {target}')
            checked+=1
            print(path.name,'->',target,'PASS')
    if not checked:
        raise SystemExit('No verified notebook exports found')
    print('Verified notebook/source matches:',checked)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
