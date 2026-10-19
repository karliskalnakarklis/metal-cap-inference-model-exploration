"""Decide OK/NOK from the stored not-rotated heat maps at a threshold distance you type (validate.py for NOT-ROTATED/).

Reads src/inferenced-results/<DESIGN>-not-rotated/heatmaps.json (written by infer-not-rotated.py). A cap's distance is its
worst spot inside the cap found in the frame; any cap further than the threshold is NOK.
Run:  python src/common/validation/validate-not-rotated.py 1.87     (set DESIGN below; leave the number out to be asked)
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
pnr = importlib.import_module('patchcore-not-rotated')

DESIGN = 'jagermeister'
RESULTS = SRC / 'inferenced-results' / f'{DESIGN}-not-rotated' / 'heatmaps.json'


def load_results():
    """Stored heat maps -> dict with files, folders, paths, info and each cap's distance."""
    r = json.loads(RESULTS.read_text(encoding='utf-8'))
    caps, info = r['caps'], r['info']
    heatmaps = np.array([c['heatmap'] for c in caps], dtype=np.float32)
    return {'files': np.array([c['file'] for c in caps]), 'folders': np.array([c['folder'] for c in caps]),
            'defects': np.array([c.get('defect', '') for c in caps]),
            'paths': [c['path'] for c in caps], 'heatmaps': heatmaps,
            'info': info, 'distances': pnr.cap_distances(heatmaps, info['frame_size'], [c['cap'] for c in caps], info['config'])}


def ask_threshold():
    return float(sys.argv[1]) if len(sys.argv) > 1 else float(input('threshold distance: '))


def main():
    res = load_results()
    info, d, is_nok = res['info'], res['distances'], res['folders'] == 'NOK'
    s_ok, s_nok = d[~is_nok], d[is_nok]
    print(f'heat maps:  {RESULTS.name} from bank {info["bank"]} (built {info["built"]}), {info["ms_per_cap"]} ms per cap')
    print(f'caps:       {len(s_ok)} OK, {len(s_nok)} NOK\n')
    threshold = ask_threshold()

    print(f'\ntypical distance  OK {np.median(s_ok):.2f}   NOK {np.median(s_nok):.2f}')
    print(f'AUROC             {roc_auc_score(is_nok, d):.3f}\n')
    a, b = (s_ok <= threshold).sum(), (s_nok > threshold).sum()
    print(f'at threshold {threshold:.2f}:')
    print(f'  OK caps correct   {a}/{len(s_ok)} ({a / len(s_ok):.0%})')
    print(f'  NOK caps correct  {b}/{len(s_nok)} ({b / len(s_nok):.0%})')
    for defect in dict.fromkeys(res['defects'][is_nok]):   # per defect class, in stored order
        s = d[res['defects'] == defect]
        print(f'    {defect:22s}{(s > threshold).sum():>4d}/{len(s)} ({(s > threshold).mean():.0%})')
    print()

    print(f'nearby:  {"threshold":>9s}  {"OK correct":>15s}  {"NOK correct":>16s}')
    for t in threshold + np.arange(-0.3, 0.31, 0.1):
        a, b = (s_ok <= t).sum(), (s_nok > t).sum()
        print(f'         {t:9.2f}  {a:>3d}/{len(s_ok)} ({a / len(s_ok):4.0%})  {b:>3d}/{len(s_nok)} ({b / len(s_nok):4.0%})')


if __name__ == '__main__':
    main()
