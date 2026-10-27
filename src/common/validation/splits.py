"""AUROC of one cap design averaged over 5 random splits of its good caps: the value the README and report.html show.

One split's AUROC depends a lot on which few good caps end up in validation, so the good caps are split at random
5 times (3/4 for the bank, 1/4 for validation; split 0 is the one in src/training-data/<DESIGN>/). For each split a
bank is built from NUM_GOOD caps (as build_bank.py) and scored on that split's validation caps.
Writes src/inferenced-results/<DESIGN>/splits.json, which visualize.py reads.
Run:  python src/common/validation/splits.py      (DESIGN is taken from validate.py)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from validate import DESIGN, RESULTS, SRC

sys.path.insert(0, str(SRC / 'common'))
from build_bank import CORESET_RATIO, NUM_GOOD  # noqa: E402
from patchcore import PatchCore, cap_distances, list_images  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]   # 0 = the split in src/training-data/
OUT = RESULTS.parent / 'splits.json'


def split(seed):
    """Good caps for the bank, validation files and their labels (True = NOK) for one split."""
    data = SRC / 'training-data' / DESIGN
    train, val_ok = list_images(data / 'train' / 'OK'), list_images(data / 'validation' / 'OK')
    if seed:
        ok = sorted(train + val_ok, key=lambda p: p.name)
        perm = np.random.default_rng(seed).permutation(len(ok))
        n_train = len(ok) - len(ok) // 4
        train = sorted((ok[i] for i in perm[:n_train]), key=lambda p: p.name)
        val_ok = sorted((ok[i] for i in perm[n_train:]), key=lambda p: p.name)
    nok = [f for c in sorted(p for p in (data / 'validation' / 'NOK').iterdir() if p.is_dir()) for f in list_images(c)]
    return train, val_ok + nok, np.array([False] * len(val_ok) + [True] * len(nok))


def main():
    model = PatchCore({'coreset_ratio': CORESET_RATIO})
    aurocs = []
    for seed in SEEDS:
        train, files, is_nok = split(seed)
        golden = train if len(train) <= NUM_GOOD else \
            [train[round(i * (len(train) - 1) / (NUM_GOOD - 1))] for i in range(NUM_GOOD)]   # as build_bank.py
        t0 = time.perf_counter()
        model.build_bank(golden)
        aurocs.append(float(roc_auc_score(is_nok, cap_distances(model.raw_heatmaps(files), model.config))))
        print(f'{DESIGN}  split {seed}: AUROC {aurocs[-1]:.3f}  ({len(golden)} good caps, '
              f'{(~is_nok).sum()} OK + {is_nok.sum()} NOK, {time.perf_counter() - t0:.0f} s)')
    OUT.write_text(json.dumps({'design': DESIGN, 'num_good': NUM_GOOD, 'img_size': model.config['img_size'],
                               'seeds': SEEDS, 'aurocs': aurocs, 'auroc': float(np.mean(aurocs))}, indent=1))
    print(f'average AUROC {np.mean(aurocs):.3f}\nsaved: {OUT.relative_to(SRC)}')


if __name__ == '__main__':
    main()
