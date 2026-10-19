"""Does the rotator tool matter? ROTATED/ caps vs raw NOT-ROTATED/ frames with rotated copies in the bank (see ROTATED-VS-NOT-ROTATED.md).

For 5, 10 and 40 good caps picked by the operator (same caps, same validation set in every arm):
  A  ROTATED/: rotator tool, resized to 641 x 641, bank = 5% of the tiles (build_bank.py + infer.py, unchanged)
  B  NOT-ROTATED/ at 640 x 480, no rotated copies, bank = 5% of the tiles
  C  NOT-ROTATED/ at 640 x 480, each good cap turned every STEP degrees, bank = SCALE x the size of B's
  C-all  turned every 15 degrees, the bank keeps 5% of the tiles of all copies (24x the bank of B), as A and B do
  D-all  as C-all, turned every 5 degrees (72 copies)
  D  as C, turned every 1 degree (360 copies per good cap)
Controls for image size (the rotator crop is enlarged 351 -> 641 px, i.e. 1.83x, before the network):
  A-351     ROTATED/ at its own 351 x 351, not enlarged
  enlarged  as C, but the frames enlarged 1.83x, so the cap is tiled as finely as in A
Needs split_data.py (ROTATED, jagermeister) and split_data-not-rotated.py run first. Banks are kept in memory only.
Writes src/inferenced-results/<DESIGN>-not-rotated/compare.json and prints a table.
Run:  python src/common/validation/compare-not-rotated.py            (all arms)
      python src/common/validation/compare-not-rotated.py D          (only these arms, added to compare.json)
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
sys.path.insert(0, str(SRC / 'common' / 'validation'))
from patchcore import DEV, PatchCore, cap_distances  # noqa: E402

pnr = importlib.import_module('patchcore-not-rotated')
bnr = importlib.import_module('build_bank-not-rotated')
inr = importlib.import_module('infer-not-rotated')

DESIGN = 'jagermeister'
NUM_GOOD = [5, 10, 40]
ROTATED_ARMS = [   # name, image size
    ('A', 641),
    ('A-351', 351),
]
ARMS = [   # name, rotation step (degrees, 0 = none), bank scale (x 5% of the unrotated tiles; None = 5% of all copies), enlargement
    ('B', 0, 1, 1.0),
    ('C 5° x1', 5, 1, 1.0),
    ('C 5° x4', 5, 4, 1.0),
    ('C 15° x4', 15, 4, 1.0),
    ('C-all 15°', 15, None, 1.0),
    ('D-all 5°', 5, None, 1.0),
    ('D 1° x1', 1, 1, 1.0),
    ('enlarged 5° x1', 5, 1, 641 / 351),
]
RESULTS = SRC / 'inferenced-results' / f'{DESIGN}-not-rotated' / 'compare.json'


def scores(d, is_nok, n_boot=2000):
    """AUROC, its 95% bootstrap interval, and the share of NOK caps caught when every validation OK cap passes."""
    rng = np.random.default_rng(0)
    ok, nok = np.where(~is_nok)[0], np.where(is_nok)[0]
    boot = [roc_auc_score(is_nok[idx], d[idx]) for idx in
            (np.concatenate([rng.choice(ok, len(ok)), rng.choice(nok, len(nok))]) for _ in range(n_boot))]
    return {'auroc': round(roc_auc_score(is_nok, d), 3), 'ci': [round(float(np.percentile(boot, q)), 3) for q in (2.5, 97.5)],
            'nok_caught_all_ok_pass': round(float((d[is_nok] > d[~is_nok].max()).mean()), 3)}


def sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def run_rotated(name, img_size, num_good):
    """Arm A: the existing pipeline on ROTATED/, as build_bank.py + infer.py do it."""
    data = SRC / 'training-data' / DESIGN
    golden = bnr.pick_golden(data / 'train' / 'OK', num_good)
    model = PatchCore({'coreset_ratio': 0.05, 'img_size': img_size})
    t0 = time.perf_counter()
    model.build_bank(golden)
    sync()
    build_s = time.perf_counter() - t0
    files, folders, _ = inr.validation_files(data / 'validation')
    model.raw_heatmaps(files[:4])
    sync()
    t0 = time.perf_counter()
    raw = model.raw_heatmaps(files)
    sync()
    ms = (time.perf_counter() - t0) / len(files) * 1000
    d = cap_distances(raw, model.config)
    is_nok = np.array(folders) == 'NOK'
    return {'arm': name, 'num_good': len(golden), 'bank_tiles': len(model.bank), 'build_s': round(build_s, 1),
            'ms_per_cap': round(ms, 1), **scores(d, is_nok)}


def run_not_rotated(name, step, scale, upscale, num_good, frames, caps, is_nok):
    data = SRC / 'training-data' / f'{DESIGN}-not-rotated'
    golden = bnr.pick_golden(data / 'train' / 'OK', num_good)
    model = pnr.new_model(rotation_step=step, bank_scale=scale, upscale=upscale)
    t0 = time.perf_counter()
    size = scale and bnr.bank_size(model, golden, model.config['coreset_ratio'], scale)
    n_all, _ = pnr.build_bank(model, golden, size, step)
    sync()
    build_s = time.perf_counter() - t0
    raw, ms = inr.timed_heatmaps(model, frames)
    size = frames[0].shape[:2]
    cap = scores(pnr.cap_distances(raw, size, caps, model.config), is_nok)
    whole = scores(pnr.cap_distances(raw, size, caps, model.config, whole_frame=True), is_nok)
    return {'arm': name, 'num_good': len(golden), 'tiles_seen': n_all, 'bank_tiles': len(model.bank),
            'build_s': round(build_s, 1), 'ms_per_cap': round(ms, 1), **cap,
            'whole_frame': whole}


def save(results):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')


def main():
    only = sys.argv[1:]   # arm name prefixes; empty = all
    wanted = lambda name: not only or any(name.split()[0] == o for o in only)  # noqa: E731
    results = json.loads(RESULTS.read_text(encoding='utf-8')) if only and RESULTS.exists() else []
    for name, img_size in ROTATED_ARMS:
        for n in NUM_GOOD if wanted(name) else []:
            results.append(run_rotated(name, img_size, n))
            print(results[-1], flush=True)
            save(results)

    files, folders, _ = inr.validation_files(SRC / 'training-data' / f'{DESIGN}-not-rotated' / 'validation')
    frames = [pnr.load_frame(f) for f in files]
    caps = [pnr.locate_cap(f) for f in frames]
    is_nok = np.array(folders) == 'NOK'
    for name, step, scale, upscale in ARMS:
        for n in NUM_GOOD if wanted(name) else []:
            results.append(run_not_rotated(name, step, scale, upscale, n, frames, caps, is_nok))
            print(results[-1], flush=True)
            save(results)

    print(f'\n{"arm":10s} {"good":>4s} {"bank":>7s} {"ms/cap":>7s} {"AUROC":>6s}  {"95% interval":>13s}  {"whole frame":>11s}')
    for r in results:
        whole = r.get('whole_frame', {}).get('auroc', '')
        print(f'{r["arm"]:10s} {r["num_good"]:4d} {r["bank_tiles"]:7d} {r["ms_per_cap"]:7.1f} {r["auroc"]:6.3f}  '
              f'{r["ci"][0]:.3f}-{r["ci"][1]:.3f}  {whole:>11}')


if __name__ == '__main__':
    main()
