"""Check build_model.py against the PyTorch code it stands in for (run at the office: needs PyTorch and CUDA).

Each test builds a model with build_model.py (in this Python, with freshly exported features/template) and compares:
  same bank     the built ONNX file vs PyTorch (export_onnx.CapScorer) with the same bank: shows that template.onnx
                is filled correctly; distances differ ~0.01 at most (16-bit)
  PyTorch bank  vs a bank PyTorch builds from the same caps (16-bit GPU features, its own random picks): not identical
                to the bundle's (32-bit CPU features), so the distances differ a little; verdicts should mostly agree
  production    src/banks/jagermeister_v1.onnx (bank from 36 caps, if it is there) on the same images
Verdicts are at the threshold in settings.json, on the taught caps and on jagermeister validation caps (OK and NOK),
all prepared as V5 sends them (build_model.line_image).
Tests: the taught caps (default E:\\neuron\\patchcore), and 10 jagermeister training caps.
Run:  python src/production-deployable/test_build_model.py [taught image folder]
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_models  # noqa: E402  (also puts src/common and src/export on the path)
import build_model  # noqa: E402
from export_onnx import CapScorer, from_line  # noqa: E402
from patchcore import DEV, MEAN, STD, PatchCore, select_coreset  # noqa: E402

JAGER = export_models.SRC / 'training-data' / 'jagermeister'
PRODUCTION = export_models.SRC / 'banks' / 'jagermeister_v1.onnx'
NUM_TRAIN = 10        # caps taught in the jagermeister test
NUM_VALIDATION = 30   # validation caps per group (OK, NOK) at most


def spread(files, n):
    return [files[round(i * (len(files) - 1) / (n - 1))] for i in range(n)] if len(files) > n else files


def run_onnx(path, images):
    session = ort.InferenceSession(str(path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    out = [session.run(None, {'input': images[i:i + 8]}) for i in range(0, len(images), 8)]
    return [np.concatenate(o) for o in zip(*out)]


@torch.no_grad()
def run_torch(scorer, images):
    out = [scorer(torch.from_numpy(images[i:i + 8]).to(DEV)) for i in range(0, len(images), 8)]
    return [torch.cat(o).cpu().numpy() for o in zip(*out)]


def test(name, taught, validation, work, settings):
    print(f'\n=== {name}: {taught}')
    out = work / f'{name}.onnx'
    t0 = time.perf_counter()
    build_model.build(taught, out, work / f'{name}.onnx.tmp')
    build_s = time.perf_counter() - t0

    stored = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(out)).graph.initializer}
    threshold, size, margin = settings['threshold'], settings['line_size'], settings['line_margin']
    groups = {'taught': build_model.list_images(taught), **{f'validation {k}': v for k, v in validation.items()}}
    images = {g: np.stack([build_model.line_image(f, size, margin) for f in files]) for g, files in groups.items()}

    config = export_models.model_config(settings)
    same = PatchCore(config, bank=torch.from_numpy(stored['bank']).float())
    tiles = same.describe_tiles(from_line(torch.from_numpy(images['taught']).to(DEV), config['img_size'], MEAN, STD))
    torch_bank = select_coreset(tiles.permute(0, 2, 3, 1).reshape(-1, tiles.shape[1]).float(), config['coreset_ratio'])
    own = PatchCore(config, bank=torch_bank)
    print(f'bank:      bundle {stored["bank"].shape[0]}, PyTorch {own.bank.shape[0]} tiles; built in {build_s:.0f} s')

    print(f'{"":20s} {"caps":>4s}  {"bundle OK/NOK":>13s}  {"PyTorch OK/NOK":>14s}  {"production OK/NOK":>17s}  '
          f'{"same bank: diff":>15s}  {"PyTorch bank: diff":>18s}')
    for g, x in images.items():
        bundle = run_onnx(out, x)
        ref = run_torch(CapScorer(same, threshold).eval(), x)
        mine = run_torch(CapScorer(own, threshold).eval(), x)
        prod = run_onnx(PRODUCTION, x)[1] if PRODUCTION.exists() else np.zeros(len(x))
        d_same = np.abs(bundle[0] - ref[0]).max() * 2 * threshold   # as distances
        d_own = np.abs(bundle[0] - mine[0]).max() * 2 * threshold
        if not np.array_equal(bundle[1], ref[1]) or d_same > 0.02:
            print(f'           !! {g}: the built model differs from PyTorch with the same bank')
        nb, nt, npr = int(bundle[1].sum()), int(mine[1].sum()), int(prod.sum())
        print(f'{g:20s} {len(x):4d}  {len(x) - nb:6d}/{nb:<6d}  {len(x) - nt:7d}/{nt:<6d}  {len(x) - npr:10d}/{npr:<6d}  '
              f'{d_same:15.4f}  {d_own:18.3f}')
        print(f'{"":20s} bundle distances {" ".join(f"{d:.2f}" for d in bundle[0] * 2 * threshold)}')


def main():
    taught = Path(sys.argv[1] if len(sys.argv) > 1 else r'E:\neuron\patchcore')
    ort.preload_dlls()   # the CUDA / cuDNN libraries that come with torch
    settings = export_models.load_settings()
    nok = [f for d in sorted((JAGER / 'validation' / 'NOK').iterdir()) if d.is_dir() for f in build_model.list_images(d)]
    validation = {'OK': spread(build_model.list_images(JAGER / 'validation' / 'OK'), NUM_VALIDATION),
                  'NOK': spread(nok, NUM_VALIDATION)}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        export_models.export(work)   # build_model reads features/template/settings from its own folder
        shutil.copy(export_models.SETTINGS, work / 'settings.json')
        build_model.HERE = work
        test('taught', taught, validation, work, settings)
        jager = work / 'jagermeister-train'
        jager.mkdir()
        for f in spread(build_model.list_images(JAGER / 'train' / 'OK'), NUM_TRAIN):
            shutil.copy(f, jager / f.name)
        test('jagermeister', jager, validation, work, settings)


if __name__ == '__main__':
    main()
