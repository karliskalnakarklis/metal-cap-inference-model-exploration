"""Split one cap design's caps into train / validation folders.

Reads data/printed-metalic-caps/print-<DESIGN> (left untouched) and copies each image into
src/training-data/<DESIGN>/train or validation. Fixed seed, so the same data always gives the same split.
Run:  python src/common/split_data.py      (set DESIGN below first)
"""
import csv
import shutil
from pathlib import Path

import numpy as np

DESIGN = 'man-blob'   # folder name under data/printed-metalic-caps, without the 'print-' prefix

SRC = Path(__file__).resolve().parents[1]
SOURCE = SRC.parent / 'data' / 'printed-metalic-caps' / f'print-{DESIGN}'
OUT = SRC / 'training-data' / DESIGN
SEED = 0


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.png', '.bmp', '.jpg'})


def main():
    ok_files, nok_files = list_images(SOURCE / 'OK'), list_images(SOURCE / 'NOK')
    perm = np.random.default_rng(SEED).permutation(len(ok_files))
    n_train = len(ok_files) - len(ok_files) // 4   # 3/4 of the good caps, as the operator's golden pile

    groups = {
        ('train', 'OK'): [ok_files[i] for i in perm[:n_train]],          # builds the bank
        ('validation', 'OK'): [ok_files[i] for i in perm[n_train:]],     # never seen by the bank
        ('validation', 'NOK'): nok_files,                                # never seen by the bank
    }

    for old in ['train', 'validation']:   # clear the previous split
        shutil.rmtree(OUT / old, ignore_errors=True)

    rows = []
    for (group, label), files in groups.items():
        out = OUT / group / label
        out.mkdir(parents=True)
        for f in files:
            shutil.copy2(f, out / f.name)
            rows.append({'group': group, 'label': label, 'file': f.name})
        print(f'{DESIGN}  {group:10s} {label:4s} {len(files):4d}')

    with open(OUT / 'split.csv', 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['group', 'label', 'file'])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
