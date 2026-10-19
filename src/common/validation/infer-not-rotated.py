"""Run a not-rotated bank on every raw validation frame of one design and store the raw heat maps (infer.py for NOT-ROTATED/).

Writes src/inferenced-results/<DESIGN>-not-rotated/heatmaps.json, as infer.py, plus per cap:
  cap      [centre y, centre x, radius] of the cap found in the frame, in pixels
and the heat map is the frame's own grid (60 x 80 at 640 x 480). OK/NOK decisions are made later (validate-not-rotated.py).
Run:  python src/common/validation/infer-not-rotated.py      (set DESIGN and ACTIVE_BANK below first)
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
from patchcore import DEV, DTYPE, PatchCore, list_images  # noqa: E402

pnr = importlib.import_module('patchcore-not-rotated')

DESIGN = 'jagermeister'
ACTIVE_BANK = SRC / 'banks' / 'jagermeister-not-rotated_v1.pt'
DATA = SRC / 'training-data' / f'{DESIGN}-not-rotated' / 'validation'
RESULTS = SRC / 'inferenced-results' / f'{DESIGN}-not-rotated' / 'heatmaps.json'


def validation_files(data):
    """-> files, folders (OK/NOK), defect classes of every validation cap, OK first."""
    files = list_images(data / 'OK')
    folders, defects = ['OK'] * len(files), [''] * len(files)
    classes = sorted((p.name for p in (data / 'NOK').iterdir() if p.is_dir()), key=lambda d: (d != 'smudge-scratch', d))
    for defect in classes:
        found = list_images(data / 'NOK' / defect)
        files += found
        folders += ['NOK'] * len(found)
        defects += [defect] * len(found)
    return files, folders, defects


def timed_heatmaps(model, frames):
    """-> raw heat maps of all frames, ms per cap (frames already in memory, as from the camera)."""
    pnr.raw_heatmaps(model, frames[:4])   # warm-up
    if DEV == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    heatmaps = pnr.raw_heatmaps(model, frames)
    if DEV == 'cuda':
        torch.cuda.synchronize()
    return heatmaps, (time.perf_counter() - t0) / len(frames) * 1000


def main():
    model, state = PatchCore.load(ACTIVE_BANK)
    files, folders, defects = validation_files(DATA)
    print(f'bank:  {ACTIVE_BANK.name} (built {state["built"]}, {tuple(model.bank.shape)} from {len(state["train_files"])} caps)')
    print(f'caps:  {folders.count("OK")} OK + {folders.count("NOK")} NOK')

    frames = [pnr.load_frame(f) for f in files]
    heatmaps, ms = timed_heatmaps(model, frames)

    info = {'design': f'{DESIGN}-not-rotated', 'bank': ACTIVE_BANK.name, 'built': state['built'],
            'bank_tiles': int(model.bank.shape[0]), 'config': model.config, 'frame_size': list(frames[0].shape[:2]),
            'ms_per_cap': round(ms, 1), 'device': DEV, 'precision': str(DTYPE).split('.')[1]}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    caps = [{'file': f.name, 'folder': folder, 'defect': defect, 'path': f.relative_to(SRC).as_posix(),
             'cap': [round(v, 1) for v in pnr.locate_cap(frame)], 'heatmap': np.round(h.astype(float), 4).tolist()}
            for f, folder, defect, frame, h in zip(files, folders, defects, frames, heatmaps)]
    RESULTS.write_text(json.dumps({'info': info, 'caps': caps}, separators=(',', ':')), encoding='utf-8')
    print(f'heat maps: {heatmaps.shape} in {ms:.1f} ms per cap on {DEV} ({str(DTYPE).split(".")[1]})')
    print(f'saved:     {RESULTS.relative_to(SRC)}')


if __name__ == '__main__':
    main()
