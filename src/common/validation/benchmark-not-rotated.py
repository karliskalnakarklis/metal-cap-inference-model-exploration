"""Time per cap on the GPU, step by step, for runs A (rotated), B (random rotations), C and D (duplicated every 15 / 5 degrees).

As on the line: one cap at a time, the image already on the GPU (as from the camera), every step on the GPU, timed with
CUDA events. 30 caps of warm-up, then 300 timed caps; prints the median and the slowest 5% (p95) per step.
The search time depends only on the bank's size, not on which tiles are in it, so each bank is filled with real good tiles
picked at random, to the size the same run has in compare.json (no slow coreset needed).
Run:  python src/common/validation/benchmark-not-rotated.py      (nothing else on the GPU)
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / 'common'))
from patchcore import DEV, MEAN, STD, PatchCore, cap_mask, list_images, nearest_distance_short  # noqa: E402

pnr = importlib.import_module('patchcore-not-rotated')

DESIGN = 'jagermeister'
COMPARE = SRC / 'inferenced-results' / f'{DESIGN}-not-rotated' / 'compare.json'
RUNS = [('A', 'A'), ('B', 'B'), ('C', 'C-all 15°'), ('D', 'D-all 5°')]   # name here, arm in compare.json
WARMUP, TIMED = 30, 300


def frame_on_gpu(file):
    """uint8 image [H, W, 3] on the GPU, as the camera hands it over."""
    return torch.as_tensor(pnr.load_frame(file)).to(DEV)


@torch.no_grad()
def random_bank(model, frames, n_tiles, seed=0):
    """A bank of n_tiles real good tiles (from the given frames, picked at random, repeats allowed)."""
    tiles = torch.cat([model.describe_tiles(prepare(f, model.config['img_size'])).permute(0, 2, 3, 1).reshape(-1, 1536)
                       for f in frames])
    idx = torch.randint(len(tiles), (n_tiles,), generator=torch.Generator(device=DEV).manual_seed(seed), device=DEV)
    model.set_bank(tiles[idx].float())


def prepare(frame, img_size):
    """uint8 frame on the GPU -> normalised input; A enlarges the 351 px crop to img_size, B and C use the frame as is."""
    x = frame.permute(2, 0, 1)[None].float() / 255
    if img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode='bilinear', align_corners=False)
    return (x - MEAN) / STD


def score(raw, size, mask, config):
    """Raw heat map [1, h, w] -> the cap's distance: full-size, smoothed, worst spot inside the cap."""
    m = F.interpolate(raw[None].float(), size=size, mode='bilinear', align_corners=False)
    m = torchvision.transforms.functional.gaussian_blur(m, config['blur_kernel'], config['blur_sigma'])
    return (m[0, 0] * mask).max()


@torch.no_grad()
def benchmark(model, frames, mask):
    c = model.config
    size = (c['img_size'], c['img_size']) if c['img_size'] else tuple(frames[0].shape[:2])
    steps = ['prepare', 'describe', 'search', 'score']
    times = {s: [] for s in steps}
    for i in range(WARMUP + TIMED):
        frame = frames[i % len(frames)]
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(steps) + 1)]
        ev[0].record()
        x = prepare(frame, c['img_size'])
        ev[1].record()
        fp = model.describe_tiles(x)
        ev[2].record()
        _, C, H, W = fp.shape
        dist = nearest_distance_short(fp.permute(0, 2, 3, 1).reshape(1, H * W, C), model.bank, *model.short)
        ev[3].record()
        score(dist.view(1, H, W), size, mask, c)
        ev[4].record()
        torch.cuda.synchronize()
        if i >= WARMUP:
            for s, a, b in zip(steps, ev, ev[1:]):
                times[s].append(a.elapsed_time(b))
    times['total'] = list(np.sum([times[s] for s in steps], axis=0))
    return {s: (float(np.median(t)), float(np.percentile(t, 95))) for s, t in times.items()}


def main():
    assert DEV == 'cuda', 'needs the GPU'
    compare = json.loads(COMPARE.read_text(encoding='utf-8'))
    print(f'{torch.cuda.get_device_name(0)}, one cap at a time, {TIMED} caps, median / p95 in ms\n')
    print(f'{"run":4s} {"good":>4s} {"tiles/cap":>9s} {"bank":>7s}   {"prepare":>11s} {"describe":>11s} {"search":>11s} '
          f'{"score":>11s} {"total":>11s}')
    results = []
    for name, arm in RUNS:
        rotated = name == 'A'
        data = SRC / 'training-data' / (DESIGN if rotated else f'{DESIGN}-not-rotated')
        val = [frame_on_gpu(f) for f in list_images(data / 'validation' / 'OK')]
        good = [frame_on_gpu(f) for f in list_images(data / 'train' / 'OK')]
        model = PatchCore({'coreset_ratio': 0.05}) if rotated else pnr.new_model()
        if rotated:
            mask = torch.as_tensor(cap_mask(model.config), device=DEV)
        else:   # the cap found in the first validation frame (finding it is CPU work done once per frame, not timed here)
            cy, cx, r = pnr.locate_cap(val[0].cpu().numpy())
            yy, xx = torch.meshgrid(torch.arange(val[0].shape[0], device=DEV), torch.arange(val[0].shape[1], device=DEV),
                                    indexing='ij')
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2 <= (r * model.config['cap_margin']) ** 2).float()
        for row in [x for x in compare if x['arm'] == arm]:
            random_bank(model, good, row['bank_tiles'])
            t = benchmark(model, val, mask)
            tiles = model.describe_tiles(prepare(val[0], model.config['img_size'])).shape
            results.append({'run': name, 'num_good': row['num_good'], 'bank_tiles': row['bank_tiles'], 'ms': t})
            print(f'{name:4s} {row["num_good"]:4d} {tiles[2] * tiles[3]:9d} {row["bank_tiles"]:7d}   '
                  + ' '.join(f'{m:5.2f} /{p:5.2f}' for m, p in t.values()), flush=True)
    (COMPARE.parent / 'benchmark.json').write_text(json.dumps(results, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
