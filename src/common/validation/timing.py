"""Time per cap of each design, one cap at a time, as V5 runs it: for the report's spread of inference times.

For every design, image size and number of good caps in the bank, a bank is built from split 0's good caps (as
build_bank.py) and every validation cap of that split is checked one at a time, twice. Each cap is timed from its
pixels in memory to its score and 81 x 81 heat map back on the CPU: copy to the GPU, network, nearest-tile search,
full-size smoothed heat map and worst spot inside the cap (all on the GPU, as in the ONNX model V5 runs). Reading the
image file is timed apart and not included. The first 20 caps of each run warm up the GPU and are not kept.
Writes src/inferenced-results/timing.json, and with --plot draws from it (no GPU):
  timing_size.png   bell curve (mean, standard deviation) of the time per cap at 320 and 641 px
                    (35 good caps, all designs together)
  timing_bank.png   bell curve (mean, standard deviation) of the time per cap with 5, 10 and 35 good caps
                    (641 px, all designs together)
Run:  python src/common/validation/timing.py            (all four designs, 641 px with 5/10/35 caps, 320 px with 35)
      python src/common/validation/timing.py --plot
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

import splits
from validate import SRC
from patchcore import DEV, MEAN, STD, PatchCore, cap_mask, load_image, nearest_distance, nearest_distance_short  # noqa: E402
from build_bank import CORESET_RATIO  # noqa: E402

DESIGNS = ['text-custom-font', 'man-blob', 'bear-detailed', 'jagermeister']
RUNS = [(641, 5), (641, 10), (641, 35), (320, 35)]   # (image size, good caps in the bank)
PASSES, WARMUP = 2, 20
OUT = SRC / 'inferenced-results' / 'timing.json'


@torch.no_grad()
def check_one(model, pixels, mask):
    """One cap's pixels [H, W, 3] uint8 in memory -> (score, raw heat map on the CPU), as the ONNX model does."""
    c = model.config
    x = torch.from_numpy(pixels[None]).to(DEV)
    x = (x.permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    fp = model.describe_tiles(x)
    N, C, H, W = fp.shape
    tiles = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
    dist = (nearest_distance_short(tiles, model.bank, *model.short) if model.short
            else nearest_distance(tiles, model.bank, model.bank_norm)).view(N, 1, H, W)
    full = F.interpolate(dist, size=c['img_size'], mode='bilinear', align_corners=False)
    full = torchvision.transforms.functional.gaussian_blur(full, c['blur_kernel'], c['blur_sigma'])
    score = (full[0, 0] * mask).max()
    return float(score), dist[0, 0].cpu()


def time_run(design, img_size, num_good):
    splits.DESIGN = design
    train, files, _ = splits.split(0)
    golden = train if len(train) <= num_good else \
        [train[round(i * (len(train) - 1) / (num_good - 1))] for i in range(num_good)]   # as build_bank.py
    model = PatchCore({'coreset_ratio': CORESET_RATIO, 'img_size': img_size})
    model.build_bank(golden)
    mask = torch.from_numpy(cap_mask(model.config)).to(DEV)

    t0 = time.perf_counter()
    pixels = [load_image(f, img_size) for f in files]
    load_ms = (time.perf_counter() - t0) / len(files) * 1000

    ms = []
    for p in pixels[:WARMUP]:
        check_one(model, p, mask)
    for _ in range(PASSES):
        for p in pixels:
            t0 = time.perf_counter()
            check_one(model, p, mask)          # ends with the heat map copied to the CPU, so the GPU work is done
            ms.append((time.perf_counter() - t0) * 1000)
    ms = np.array(ms)
    r = {'design': design, 'img_size': img_size, 'num_good': len(golden), 'bank_tiles': int(model.bank.shape[0]),
         'caps': len(files), 'ms': [round(float(x), 3) for x in ms], 'mean': float(ms.mean()), 'std': float(ms.std()),
         'p99': float(np.percentile(ms, 99)), 'max': float(ms.max()), 'load_ms': load_ms}
    print(f'{design:17s} {img_size} px, {len(golden):2d} good caps ({r["bank_tiles"]:6d} tiles): '
          f'{r["mean"]:5.2f} ± {r["std"]:.2f} ms  (99%: {r["p99"]:.2f}, max {r["max"]:.2f}; reading the file {load_ms:.1f} ms)')
    return r


# the same style as the ROC figure (roc.py): thin lines and text in one ink, the area under a curve in light grey
INK = '#191919'
GREY = '#ebebeb'
LINE = 0.9
FONT = 7.5


def style(plt):
    plt.rcParams.update({'font.family': 'Arial', 'font.size': FONT, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6})


def pooled(runs, img_size, num_good):
    """Every timed cap of the four designs at this image size and bank size -> (mean, standard deviation) in ms."""
    ms = np.concatenate([r['ms'] for r in runs if r['img_size'] == img_size and r['num_good'] == num_good])
    return ms.mean(), ms.std()


STEP = 0.1          # the y axis gives the share of caps in each STEP ms of time (said in the captions)
Y_LABEL = 'share of caps (%)'
Y_TICKS = [0, 10, 20, 30]


def bell(ax, x, m, s):
    """Normal curve of mean m and standard deviation s along x, as the % of caps in each STEP ms; grey below."""
    y = np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * STEP * 100
    ax.fill_between(x, y, color=GREY, linewidth=0)
    ax.plot(x, y, color=INK, linewidth=LINE)
    ax.set_yticks(Y_TICKS)
    ax.set_ylim(0, Y_TICKS[-1])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return y


def plot(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)

    # one bell curve per image size, 35 good caps: the normal curve of the mean and standard deviation of all caps of
    # the four designs, stacked in panels 4 ms wide and as large as the bank figure's, so 1 ms looks the same in both
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 2.22), sharey=True, gridspec_kw={'hspace': 0.5})
    for ax, size, name, (lo, hi) in zip(axes, (320, 641), ('~320 px', '641 px'), ((1.5, 5.5), (7, 11))):
        m, s = pooled(runs, size, 35)
        x = np.linspace(lo, hi, 1001)
        y = bell(ax, x, m, s)
        right = m < (lo + hi) / 2   # the label goes on the emptier side of the curve, as in the bank figure
        ax.annotate(f'{name}: {m:.1f} ms', (m + 3.2 * s if right else m - 3.2 * s, y.max() * 0.5),
                    ha='left' if right else 'right', va='center', color=INK, fontsize=FONT)
        ax.set_xlim(lo, hi)
        ax.set_xticks(np.arange(np.ceil(lo), hi + 0.01, 1))
    axes[-1].set_xlabel('time per cap (ms)')
    fig.supylabel(Y_LABEL, fontsize=FONT, x=0.06)
    path = OUT.parent / 'timing_size.png'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f'figure: {path.relative_to(SRC)}')

    # one bell curve per bank size (5, 10, 35 good caps), 641 px: the normal curve of the mean and standard deviation
    # of all caps of the four designs, each in its own panel on shared axes (each curve holds the same share of caps)
    banks = [5, 10, 35]
    fig, axes = plt.subplots(len(banks), 1, figsize=(5.6, 3.2), sharex=True, sharey=True, gridspec_kw={'hspace': 0.3})
    x = np.linspace(7, 11, 2001)
    for ax, n in zip(axes, banks):
        m, s = pooled(runs, 641, n)
        y = bell(ax, x, m, s)
        right = m < 9   # the label goes on the emptier side of the curve
        ax.annotate(f'{n} good caps: {m:.1f} ms', (m + 3.2 * s if right else m - 3.2 * s, y.max() * 0.5),
                    ha='left' if right else 'right', va='center', color=INK, fontsize=FONT)
    axes[1].set_ylabel(Y_LABEL)
    axes[-1].set_xlim(7, 11)
    axes[-1].set_xticks(np.arange(7, 11.01, 1))
    axes[-1].set_xlabel('time per cap (ms)')
    path = OUT.parent / 'timing_bank.png'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f'figure: {path.relative_to(SRC)}')


def main():
    if '--plot' in sys.argv:
        plot(json.loads(OUT.read_text()))
        return
    print(torch.cuda.get_device_name(0) if DEV == 'cuda' else 'CPU')
    out = [time_run(d, size, n) for d in DESIGNS for size, n in RUNS]
    OUT.write_text(json.dumps(out))
    print(f'saved: {OUT.relative_to(SRC)}')


if __name__ == '__main__':
    main()
