"""Split one cap design's caps into train / validation folders.

Reads data/printed-metalic-caps/print-<DESIGN> (or its ROTATED/ subfolder if present; left untouched) and copies each image into
src/training-data/<DESIGN>/train or validation. Bad caps keep their defect class subfolder: validation/NOK/<defect class>/. Fixed seed, so the same data always gives the same split.
Run:  python src/common/split_data.py      (set DESIGN below first)
"""
import csv
import shutil
from pathlib import Path

import numpy as np

DESIGN = 'text-custom-font'   # folder name under data/printed-metalic-caps, without the 'print-' prefix

SRC = Path(__file__).resolve().parents[1]
SOURCE = SRC.parent / 'data' / 'printed-metalic-caps' / f'print-{DESIGN}'
if (SOURCE / 'ROTATED').is_dir():   # designs kept in both orientations (jagermeister): ROTATED/ and NOT-ROTATED/
    SOURCE = SOURCE / 'ROTATED'
OUT = SRC / 'training-data' / DESIGN
SEED = 0


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.png', '.bmp', '.jpg'})


def main():
    ok_files = list_images(SOURCE / 'OK')
    perm = np.random.default_rng(SEED).permutation(len(ok_files))
    n_train = len(ok_files) - len(ok_files) // 4   # 3/4 of the good caps, as the operator's golden pile

    groups = {
        ('train', 'OK'): [ok_files[i] for i in perm[:n_train]],          # builds the bank
        ('validation', 'OK'): [ok_files[i] for i in perm[n_train:]],     # never seen by the bank
    }
    for defect in sorted(p.name for p in (SOURCE / 'NOK').iterdir() if p.is_dir()):
        groups[('validation', f'NOK/{defect}')] = list_images(SOURCE / 'NOK' / defect)   # never seen by the bank

    for old in ['train', 'validation']:   # clear the previous split
        shutil.rmtree(OUT / old, ignore_errors=True)

    rows = []
    for (group, label), files in groups.items():
        out = OUT / group / label
        out.mkdir(parents=True)
        for f in files:
            shutil.copy2(f, out / f.name)
            rows.append({'group': group, 'label': label.split('/')[0], 'defect': label.partition('/')[2], 'file': f.name})
        print(f'{DESIGN}  {group:10s} {label:24s} {len(files):4d}')

    with open(OUT / 'split.csv', 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['group', 'label', 'defect', 'file'])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
