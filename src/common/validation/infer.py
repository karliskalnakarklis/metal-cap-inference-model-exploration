"""Run a bank on every validation cap of one design and store the raw heat maps. Nothing is decided here.

Writes src/inferenced-results/<DESIGN>/heatmaps.json:
  info   bank file, when it was built, its settings, inference time per cap
  caps   one entry per cap:
           file     image file name
           folder   OK or NOK (the manual sort)
           defect   defect class of a NOK cap (its NOK/ subfolder), empty for OK
           path     image path, relative to src/
           heatmap  81 x 81 grid: each tile's distance to the nearest tile in the bank
OK/NOK decisions are made later from these numbers (validate.py, visualize.py).
Run:  python src/common/validation/infer.py      (set DESIGN and ACTIVE_BANK below first)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
from patchcore import DEV, DTYPE, PatchCore, list_images  # noqa: E402

DESIGN = 'text-custom-font'
ACTIVE_BANK = SRC / 'banks' / 'text-custom-font_v1.pt'
DATA = SRC / 'training-data' / DESIGN / 'validation'
RESULTS = SRC / 'inferenced-results' / DESIGN / 'heatmaps.json'


def main():
    model, state = PatchCore.load(ACTIVE_BANK)
    files = list_images(DATA / 'OK')
    folders, defects = ['OK'] * len(files), [''] * len(files)
    classes = sorted((p.name for p in (DATA / 'NOK').iterdir() if p.is_dir()), key=lambda d: (d != 'smudge-scratch', d))
    for defect in classes:
        found = list_images(DATA / 'NOK' / defect)
        files += found
        folders += ['NOK'] * len(found)
        defects += [defect] * len(found)
    print(f'bank:  {ACTIVE_BANK.name} (built {state["built"]}, {tuple(model.bank.shape)} from {len(state["train_files"])} caps)')
    print(f'caps:  {folders.count("OK")} OK + {folders.count("NOK")} NOK ('
          + ', '.join(f'{defects.count(d)} {d}' for d in classes) + ')')

    model.raw_heatmaps(files[:4])   # warm-up
    if DEV == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    heatmaps = model.raw_heatmaps(files)
    if DEV == 'cuda':
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / len(files) * 1000

    info = {'design': DESIGN, 'bank': ACTIVE_BANK.name, 'built': state['built'], 'bank_tiles': int(model.bank.shape[0]),
            'config': model.config, 'ms_per_cap': round(ms, 1), 'device': DEV, 'precision': str(DTYPE).split('.')[1]}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    caps = [{'file': f.name, 'folder': folder, 'defect': defect, 'path': f.relative_to(SRC).as_posix(),
             'heatmap': np.round(h.astype(float), 4).tolist()} for f, folder, defect, h in zip(files, folders, defects, heatmaps)]
    RESULTS.write_text(json.dumps({'info': info, 'caps': caps}, separators=(',', ':')), encoding='utf-8')
    print(f'heat maps: {heatmaps.shape} in {ms:.1f} ms per cap on {DEV} ({str(DTYPE).split(".")[1]})')
    print(f'saved:     {RESULTS.relative_to(SRC)}')


if __name__ == '__main__':
    main()
