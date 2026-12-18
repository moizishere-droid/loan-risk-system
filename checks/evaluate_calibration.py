"""Reproduce the calibration assessment with pinned artifacts; no database or upload."""
import argparse
import json
from pathlib import Path

from api.calibration import BIN_OPTIONS, run_calibration
from api.model_loader import load_all_models
from download_models import BASE_DIR, digest, read_manifest, MONITORING_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=BASE_DIR / 'docs/calibration_results.json')
    args = parser.parse_args()
    manifest = read_manifest()
    for name, info in manifest['files'].items():
        if info['source'] != 'training' or name in MONITORING_DATA:
            file = BASE_DIR / name
            if not file.is_file() or digest(file) != info['sha256']:
                raise RuntimeError(f'Pinned artifact missing or changed: {name}. Run download_models.py first.')
    load_all_models()
    report = {'model_revision': manifest['revision'], 'model': 'cls_LightGBM.onnx',
              'assessment': 'recorded-rate classifier on the fixed labelled held-out split',
              'reports': {str(bins): run_calibration(bins) for bins in BIN_OPTIONS}}
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for bins, result in report['reports'].items():
        print(f"{bins} bins: {result['rows']:,} records; Brier {result['brier_score']:.4f}; "
              f"ECE {result['ece'] * 100:.2f} pp")


if __name__ == '__main__':
    main()
