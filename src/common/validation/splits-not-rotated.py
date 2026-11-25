"""Can PatchCore skip turning the caps upright? Jagermeister, the same 5 random splits and good caps as splits.py.

For each split and each number of good caps (picked evenly, as build_bank.py), four banks are scored on that split's
validation caps:
  upright      ROTATED/ (turned upright by V5), 641 px, bank = 5% of the tiles: the method of README section 7
  raw          NOT-ROTATED/ (the camera frame, cap at any angle), 640 x 480, bank = 5% of the tiles
  raw x24      as raw, each good cap also turned every 15 degrees (24 copies), bank = 5% of the tiles of all copies
  raw x72      as raw x24, every 5 degrees (72 copies); 35 caps take about an hour per split
ROTATED/ and NOT-ROTATED/ hold the same 271 caps; a cap is paired by its part id at the end of the file name.
Writes src/inferenced-results/jagermeister-not-rotated/splits.json.
Run:  python src/common/validation/splits-not-rotated.py
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
from patchcore import PatchCore, cap_distances, list_images  # noqa: E402

pnr = importlib.import_module('patchcore-not-rotated')

DESIGN = 'jagermeister'
DATA = SRC.parent / 'data' / 'printed-metalic-caps' / f'print-{DESIGN}'
SEEDS = [0, 1, 2, 3, 4]
NUM_GOOD = [5, 10, 35]
ARMS = [('upright', None, NUM_GOOD), ('raw', 0, NUM_GOOD), ('raw x24', 15, NUM_GOOD), ('raw x72', 5, NUM_GOOD)]
OUT = SRC / 'inferenced-results' / f'{DESIGN}-not-rotated' / 'splits.json'


def part_id(p):
    return p.name.split('_', 3)[3]


def split(seed):
    """As splits.split for jagermeister: good caps for the bank, validation files, labels (True = NOK)."""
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


def pick(train, n):
    return train if len(train) <= n else [train[round(i * (len(train) - 1) / (n - 1))] for i in range(n)]


def main():
    raw_file = {part_id(p): p for p in (DATA / 'NOT-ROTATED').rglob('*.png')}
    to_raw = lambda files: [raw_file[part_id(f)] for f in files]  # noqa: E731
    results = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    done = {(r['arm'], r['num_good'], r['seed']) for r in results}
    upright = PatchCore({'coreset_ratio': 0.05})
    for seed in SEEDS:
        train, files, is_nok = split(seed)
        frames = [pnr.load_frame(f) for f in to_raw(files)]
        caps = [pnr.locate_cap(f) for f in frames]
        for arm, step, counts in ARMS:
            for n in counts:
                if (arm, n, seed) in done:
                    continue
                golden = pick(train, n)
                t0 = time.perf_counter()
                if step is None:
                    upright.build_bank(golden)
                    d = cap_distances(upright.raw_heatmaps(files), upright.config)
                    bank = len(upright.bank)
                else:
                    model = pnr.new_model(rotation_step=step)
                    pnr.build_bank(model, to_raw(golden), None, step)
                    d = pnr.cap_distances(pnr.raw_heatmaps(model, frames), frames[0].shape[:2], caps, model.config)
                    bank = len(model.bank)
                results.append({'arm': arm, 'num_good': len(golden), 'seed': seed, 'bank_tiles': bank,
                                'auroc': float(roc_auc_score(is_nok, d)), 'seconds': round(time.perf_counter() - t0)})
                print(results[-1], flush=True)
                OUT.parent.mkdir(parents=True, exist_ok=True)
                OUT.write_text(json.dumps(results, indent=1), encoding='utf-8')

    print(f'\n{"arm":8s} ' + ' '.join(f'{n:>6d}' for n in NUM_GOOD) + '   (AUROC, mean of the splits)')
    for arm, _, _ in ARMS:
        row = [[r['auroc'] for r in results if r['arm'] == arm and r['num_good'] == n] for n in NUM_GOOD]
        print(f'{arm:8s} ' + ' '.join(f'{np.mean(a):6.3f}' if a else '     -' for a in row))


if __name__ == '__main__':
    main()
