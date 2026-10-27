"""Build one cap design's memory bank from the good caps in src/training-data/<DESIGN>/train.

Writes BANK_PATH (the bank + the settings it was built with). No weights are trained; the bank is a
forward pass through a frozen network. The OK/NOK threshold is not part of the bank: it is a business
choice made later on the distances (see validation/).
Run:  python src/common/build_bank.py      (set DESIGN and BANK_PATH below first)
"""
import time
from datetime import datetime
from pathlib import Path

from patchcore import PatchCore, list_images

DESIGN = 'text-custom-font'
SRC = Path(__file__).resolve().parents[1]
BANK_PATH = SRC / 'banks' / 'text-custom-font_v1.pt'
CORESET_RATIO = 0.05   # keep 5% of all tiles in the bank (common default is 10%)
NUM_GOOD = 35          # use this many good caps, spread evenly over train/OK (None = all); the same for every design
                      # (jagermeister has 36 in train); more caps give about the same AUROC with a larger, slower bank


def main():
    model = PatchCore({'coreset_ratio': CORESET_RATIO})
    golden = list_images(SRC / 'training-data' / DESIGN / 'train' / 'OK')
    if NUM_GOOD and NUM_GOOD < len(golden):
        golden = [golden[round(i * (len(golden) - 1) / (NUM_GOOD - 1))] for i in range(NUM_GOOD)]

    t0 = time.perf_counter()
    model.build_bank(golden)
    print(f'memory bank: {tuple(model.bank.shape)} from {len(golden)} {DESIGN} caps in {time.perf_counter() - t0:.1f} s')

    model.save(BANK_PATH,
               design=DESIGN,
               train_files=[f.name for f in golden],
               built=datetime.now().isoformat(timespec='seconds'))
    print(f'saved:       {BANK_PATH.relative_to(SRC)}')


if __name__ == '__main__':
    main()
