"""Build a new line model from the good caps V5 has just taught: images in, a ready-to-use ONNX file out.

Runs on the line PC with the bundle's own Python (numpy, onnxruntime, onnx, Pillow; no PyTorch, no GPU needed):
  1. every image is prepared exactly as V5 hands it to the model at inspection (line_image): scaled to line_size and
     put on a black canvas with a line_margin px black edge,
  2. features.onnx describes every tile of every cap (it resizes to img_size inside, like the finished model),
  3. the most representative coreset_ratio of all tiles is kept as the memory bank (+ what the fast search needs),
  4. the bank and the threshold from settings.json fill the empty slot in template.onnx, saved as --out.
The finished model takes any image size and resizes it to img_size inside, like src/banks/jagermeister_v1.onnx.
V5 runs it at the size in its image_size metadata: line_size, 640, as for the hand-made models. This assumes the step's
scaling setting is not "never": V5 then scales every image to 640 before inspection, as line_image does here.
Run:  python\\python.exe build_model.py --images E:\\neuron\\patchcore-staging --out <V5 config>\\neuron\\<name>.onnx
Exit code 0: the model is saved at --out. 1: error, printed on the last line; nothing is left at --out.
2: wrong arguments.
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image

HERE = Path(__file__).resolve().parent
IMAGE_TYPES = {'.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'}


def log(message):
    print(message, flush=True)


def list_images(folder):
    """Image files in natural order (part_2 before part_10); other files (e.g. desktop.ini) are skipped."""
    files = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES]
    return sorted(files, key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', p.name)])


def line_image(file, size, margin):
    """One image file -> float32 [3, size, size], 0-1, as V5 hands it to the model at inspection:
    - scaled so its longer side is `size` (Neuron2RuntimeWorkspace.processImageInternal, bilinear),
    - placed at the top left of a black size x size canvas, the outer `margin` px black (MilImage.cpp, toColorFloat).
    Gray images get the same value in all three colours."""
    img = Image.open(file).convert('RGB')
    scaling = size / max(img.size)
    if scaling != 1:
        img = img.resize((round(img.width * scaling), round(img.height * scaling)), Image.BILINEAR)
    img = np.asarray(img)
    img = img[margin:img.shape[0] - margin, margin:img.shape[1] - margin]
    canvas = np.zeros((3, size, size), np.float32)
    canvas[:, margin:margin + img.shape[0], margin:margin + img.shape[1]] = img.transpose(2, 0, 1) / 255
    return canvas


def describe(files, settings):
    """Image files -> every tile's fingerprint [N * h * w, C], float32."""
    options = ort.SessionOptions()
    options.log_severity_level = 3   # errors only
    session = ort.InferenceSession(str(HERE / 'features.onnx'), options, providers=['CPUExecutionProvider'])
    tiles = None
    t0 = time.perf_counter()
    for i, f in enumerate(files):
        fp = session.run(None, {'input': line_image(f, settings['line_size'], settings['line_margin'])[None]})[0][0]
        per_cap = fp.reshape(fp.shape[0], -1).T   # [h * w, C], tiles row by row
        if tiles is None:
            tiles = np.empty((len(files) * len(per_cap), per_cap.shape[1]), np.float32)
        tiles[i * len(per_cap):(i + 1) * len(per_cap)] = per_cap
    log(f'described: {len(files)} images in {time.perf_counter() - t0:.1f} s')
    return tiles


def select_coreset(tiles, ratio, dims, seed):
    """Greedy k-center (as patchcore.select_coreset): repeatedly keep the tile farthest from all tiles kept so far,
    measured on a random shortening of each tile to `dims` numbers."""
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(len(tiles) * ratio))
    small = tiles @ (rng.standard_normal((tiles.shape[1], dims), dtype=np.float32) / np.float32(np.sqrt(dims)))
    sq = (small ** 2).sum(1)
    picked = [int(rng.integers(len(small)))]
    dist = sq - 2 * (small @ small[picked[0]]) + sq[picked[0]]   # squared distance to the kept tiles
    for _ in range(n_keep - 1):
        i = int(np.argmax(dist))
        picked.append(i)
        np.minimum(dist, sq - 2 * (small @ small[i]) + sq[i], out=dist)
    return tiles[picked]


def squared_norms(x):
    """|x|^2 of every row, summed in 32-bit, stored in x's precision (as patchcore.squared_norms)."""
    return (x.astype(np.float32) ** 2).sum(1).astype(x.dtype)


def search_values(bank, dims):
    """What the fast search needs from the bank (as patchcore.shortened_bank): the PCA recipe [C, dims], the shortened
    bank [B, dims] and its |b|^2 [B]."""
    b = bank.astype(np.float32)
    centred = b - b.mean(0)
    _, vecs = np.linalg.eigh(centred.T @ centred / (len(b) - 1))   # least to most variation
    recipe = np.ascontiguousarray(vecs[:, ::-1][:, :dims])
    short = (b @ recipe).astype(bank.dtype)
    return recipe.astype(bank.dtype), short, squared_norms(short)


def fill_template(values, props, path):
    """template.onnx with its empty slot filled by `values` ({name: array}) and `props` added to its metadata."""
    model = onnx.load(str(HERE / 'template.onnx'))
    stored = {t.name: t for t in model.graph.initializer}
    for name, value in values.items():
        dtype = onnx.helper.tensor_dtype_to_np_dtype(stored[name].data_type)   # the bank etc. stay 16-bit
        stored[name].CopyFrom(numpy_helper.from_array(np.asarray(value, dtype), name))
    onnx.helper.set_model_props(model, {**{p.key: p.value for p in model.metadata_props}, **props})
    onnx.save(model, str(path))


def build(images, out, tmp):
    settings = json.loads((HERE / 'settings.json').read_text(encoding='utf-8'))
    t0 = time.perf_counter()
    if not Path(images).is_dir():
        raise FileNotFoundError(f'image folder not found: {images}')
    files = list_images(images)
    if len(files) < settings['min_images']:
        raise ValueError(f'{len(files)} images in {images}, at least {settings["min_images"]} are needed')
    w, h = Image.open(files[0]).size
    log(f'images:    {len(files)} in {images} ({w} x {h} px, scaled to {settings["line_size"]} px as V5 does)')

    tiles = describe(files, settings)
    t1 = time.perf_counter()
    bank = select_coreset(tiles, settings['coreset_ratio'], settings['coreset_dims'], settings['seed'])
    bank = bank.astype(np.float16)   # the template's bank is 16-bit, as in PatchCore on the GPU
    recipe, short_bank, short_norm = search_values(bank, settings['search_dims'])
    log(f'bank:      {bank.shape[0]} of {tiles.shape[0]} tiles in {time.perf_counter() - t1:.1f} s')

    threshold = settings['threshold']
    now = datetime.now().isoformat(timespec='seconds')
    fill_template({'bank': bank, 'recipe': recipe, 'short_bank': short_bank, 'short_norm': short_norm,
                   'threshold': threshold, 'scale': 0.5 / threshold},
                  {'image_size': str(settings['line_size']), 'creation_date': now, 'built': now, 'bank': out.name,
                   'threshold': str(threshold), 'train_files': ','.join(f.name for f in files)}, tmp)
    onnx.checker.check_model(str(tmp))
    os.replace(tmp, out)   # the file appears at --out only once it is complete
    log(f'saved:     {out} ({out.stat().st_size / 1e6:.0f} MB), threshold {threshold}, '
        f'{time.perf_counter() - t0:.0f} s in total')


def main():
    parser = argparse.ArgumentParser(description='Build a line model (ONNX) from taught good caps.')
    parser.add_argument('--images', required=True, type=Path, help='folder with the good cap images')
    parser.add_argument('--out', required=True, type=Path, help='the ONNX file to write')
    args = parser.parse_args()
    out = args.out.resolve()
    tmp = out.with_name(out.name + '.tmp')
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        build(args.images, out, tmp)
        return 0
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        tmp.unlink(missing_ok=True)
        log(f'ERROR: {type(e).__name__}: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
