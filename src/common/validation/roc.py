"""ROC curve of one cap design over the 5 splits of splits.py, with every cap's score kept.

Rebuilds the 5 splits exactly as splits.py (same seeds, --good caps per bank, as build_bank.py), scores every validation
cap and saves the scores to src/inferenced-results/<DESIGN>/roc.json. Then draws roc.png next to it: the ROC curve of
each split and their average, and with --threshold the point that threshold gives.
Run:  python src/common/validation/roc.py man-blob --good 10                     (design, good caps per bank)
      python src/common/validation/roc.py jagermeister --threshold 1.63          (default: NUM_GOOD of build_bank.py)
      python src/common/validation/roc.py man-blob --plot                        (redraw from roc.json, no GPU)
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

import splits
from validate import DESIGN, SRC
from patchcore import PatchCore, cap_distances  # noqa: E402  (splits.py puts src/common on the path)
from build_bank import CORESET_RATIO, NUM_GOOD  # noqa: E402

# all lines and text in one ink; the only grey is the area under the curve
INK = '#191919'


def score_splits(design, num_good):
    """Build the bank of each split and score its validation caps, as splits.py does."""
    splits.DESIGN = design
    model = PatchCore({'coreset_ratio': CORESET_RATIO})
    out = []
    for seed in splits.SEEDS:
        train, files, is_nok = splits.split(seed)
        golden = train if len(train) <= num_good else \
            [train[round(i * (len(train) - 1) / (num_good - 1))] for i in range(num_good)]   # as build_bank.py
        t0 = time.perf_counter()
        model.build_bank(golden)
        d = cap_distances(model.raw_heatmaps(files), model.config)
        out.append({'seed': seed, 'auroc': float(roc_auc_score(is_nok, d)),
                    'scores': [round(float(x), 4) for x in d], 'nok': [bool(x) for x in is_nok]})
        print(f'{design}  split {seed}: AUROC {out[-1]["auroc"]:.3f}  ({len(golden)} good caps, '
              f'{(~is_nok).sum()} OK + {is_nok.sum()} NOK, {time.perf_counter() - t0:.0f} s)')
    return {'design': design, 'num_good': num_good, 'img_size': model.config['img_size'], 'splits': out,
            'auroc': float(np.mean([s['auroc'] for s in out]))}


def mean_curve(res, smooth=0.04, n=1001):
    """Average ROC curve of the splits on a common grid of good-caps-rejected shares, then a moving average over
    `smooth` (share of the x axis; 0 = the exact average of the step curves). Returns grid, curve, area."""
    grid = np.linspace(0, 1, n)
    tprs = []
    for s in res['splits']:
        fpr, tpr, _ = roc_curve(s['nok'], s['scores'])
        tprs.append(tpr[np.searchsorted(fpr, grid, side='right') - 1])   # the step curve's value at each x
    mean = np.mean(tprs, axis=0)
    if smooth:
        k = max(1, int(round(smooth * (n - 1))) | 1)
        padded = np.pad(mean, k // 2, mode='edge')
        mean = np.maximum.accumulate(np.convolve(padded, np.ones(k) / k, mode='valid'))
    return grid, np.clip(mean, 0, 1), float(np.trapezoid(mean, grid))


def plot(res, threshold, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
    fig, b = plt.subplots(figsize=(3.4, 3.0))

    # average ROC curve of the splits, lightly smoothed; the area under it in light grey
    grid, mean, area = mean_curve(res)
    _, _, exact = mean_curve(res, smooth=0)
    x, y = np.r_[0, grid], np.r_[0, mean]   # from (0, 0), up the y axis to where the curve starts
    b.fill_between(x, y, color='#ebebeb', linewidth=0)
    b.plot(x, y, color=INK, linewidth=0.9)
    b.plot([0, 1], [0, 1], color=INK, linewidth=0.6, linestyle=(0, (4, 3)))
    b.text(0.62, 0.30, f'AUROC {res["auroc"]:.2f}', color=INK, fontsize=8, ha='center', va='center')
    b.text(0.70, 0.62, 'guessing\n(AUROC 0.5)', color=INK, fontsize=7, ha='left', va='top')
    note = f'  (area: smoothed {area:.3f}, exact average {exact:.3f}, mean of split AUROCs {res["auroc"]:.3f})'
    if threshold is not None:   # the point one threshold gives, over all splits
        scores = np.concatenate([s['scores'] for s in res['splits']])
        nok = np.concatenate([s['nok'] for s in res['splits']])
        fp, tp = (scores[~nok] > threshold).mean(), (scores[nok] > threshold).mean()
        b.plot(fp, tp, 'o', markersize=7, markerfacecolor=INK, markeredgecolor='white', markeredgewidth=1.5, zorder=5)
        b.annotate(f'threshold {threshold:.2f}', (fp, tp), xytext=(8, -12), textcoords='offset points', color=INK,
                   fontsize=8, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
        note += f'  (threshold {threshold}: {fp:.0%} of good caps rejected, {tp:.0%} of defective caught)'
    b.set_xlim(0, 1)
    b.set_ylim(0, 1.005)
    b.set_xlabel('good caps rejected (share)')
    b.set_ylabel('defective caps caught (share)')
    for side in ('top', 'right'):
        b.spines[side].set_visible(False)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f'figure: {path.relative_to(SRC)}{note}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('design', nargs='?', default=DESIGN)
    ap.add_argument('--good', type=int, default=NUM_GOOD, help='good caps per bank')
    ap.add_argument('--threshold', type=float, help='mark the point this threshold distance gives')
    ap.add_argument('--plot', action='store_true', help='redraw from roc.json, no GPU')
    a = ap.parse_args()
    out = SRC / 'inferenced-results' / a.design
    data = out / 'roc.json'
    if a.plot:
        res = json.loads(data.read_text())
    else:
        res = score_splits(a.design, a.good)
        data.write_text(json.dumps(res))
        print(f'average AUROC {res["auroc"]:.3f}\nsaved: {data.relative_to(SRC)}')
    plot(res, a.threshold, out / 'roc.png')


if __name__ == '__main__':
    main()
