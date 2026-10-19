"""Build one cap design's memory bank from its raw, not-rotated good caps (build_bank.py for NOT-ROTATED/).

Reads src/training-data/<DESIGN>-not-rotated/train (from split_data-not-rotated.py) and writes BANK_PATH. The frames stay
at their own size; each good cap goes into the bank turned to every ROTATION_STEP degrees, so caps can be checked at any
angle without the rotator tool. The operator still picks NUM_GOOD caps; only the bank grows.
Run:  python src/common/build_bank-not-rotated.py      (set DESIGN and BANK_PATH below first)
"""
import importlib
import time
from datetime import datetime
from pathlib import Path

from patchcore import list_images

pnr = importlib.import_module('patchcore-not-rotated')

DESIGN = 'jagermeister'
SRC = Path(__file__).resolve().parents[1]
BANK_PATH = SRC / 'banks' / 'jagermeister-not-rotated_v1.pt'
CORESET_RATIO = 0.05   # share of the tiles of the NUM_GOOD unrotated caps, as in build_bank.py
BANK_SCALE = 4         # the bank keeps BANK_SCALE x that many tiles, picked from all rotated copies
ROTATION_STEP = 5      # degrees between rotated copies: 360 / 5 = 72 copies per good cap (0 = no copies)
NUM_GOOD = 40          # use this many good caps, spread evenly over train/OK (None = all)


def pick_golden(folder, num_good):
    golden = list_images(folder)
    if num_good and num_good < len(golden):
        golden = [golden[round(i * (len(golden) - 1) / (num_good - 1))] for i in range(num_good)]
    return golden


def bank_size(model, golden, ratio, scale):
    """BANK_SCALE x ratio x the tiles of the unrotated good caps (80 x 60 = 4,800 per 640 x 480 frame)."""
    h, w = model.describe_tiles(pnr.enlarge(pnr.to_input([pnr.load_frame(golden[0])]), model.config)).shape[-2:]
    return int(scale * ratio * len(golden) * h * w)


def main():
    model = pnr.new_model(coreset_ratio=CORESET_RATIO, rotation_step=ROTATION_STEP, bank_scale=BANK_SCALE)
    golden = pick_golden(SRC / 'training-data' / f'{DESIGN}-not-rotated' / 'train' / 'OK', NUM_GOOD)

    t0 = time.perf_counter()
    n_all, _ = pnr.build_bank(model, golden, bank_size(model, golden, CORESET_RATIO, BANK_SCALE), ROTATION_STEP)
    print(f'memory bank: {tuple(model.bank.shape)} from {n_all} tiles of {len(golden)} {DESIGN} caps '
          f'x {360 // ROTATION_STEP if ROTATION_STEP else 1} angles in {time.perf_counter() - t0:.1f} s')

    model.save(BANK_PATH,
               design=f'{DESIGN}-not-rotated',
               train_files=[f.name for f in golden],
               built=datetime.now().isoformat(timespec='seconds'))
    print(f'saved:       {BANK_PATH.relative_to(SRC)}')


if __name__ == '__main__':
    main()
