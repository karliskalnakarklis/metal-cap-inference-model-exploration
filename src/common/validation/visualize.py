"""Show the stored heat maps in the browser at a threshold distance you type. No bank or GPU needed.

Reads src/inferenced-results/<DESIGN>/heatmaps.json (written by infer.py) and writes img/ + report.html next to it.
The page links to the other designs' reports in src/inferenced-results/ (run this script once per design).
DESIGN is taken from validate.py.
The threshold can also be changed in the page itself.
Run:  python src/common/validation/visualize.py 1.87     (leave the number out to be asked)
"""
import json
import webbrowser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from validate import DESIGN, RESULTS, SRC, ask_threshold, load_results
from patchcore import cap_mask, full_heatmaps

OUT = RESULTS.parent
IMG_PX = 480                         # saved image size
HEAT_RGB = np.array([235, 104, 52])  # orange: "far from anything in the bank"


def defect_rings(heat, mask, threshold):
    """(x, y, r) of a ring around each separate spot further than the threshold, centred on the spot.
    No spot that far: one ring on the worst spot, where the cap's distance comes from."""
    r_min = heat.shape[0] // 20
    spots, n = ndimage.label((heat > threshold) & mask)
    rings = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(spots == k)
        y, x = ys.mean(), xs.mean()
        rings.append((x, y, max(r_min, np.hypot(ys - y, xs - x).max() + 6)))
    if not rings:
        y, x = np.unravel_index(np.argmax(heat * mask), heat.shape)
        rings.append((x, y, r_min))
    return rings


def overlay(img, heat, mask, lo, hi, threshold):
    """Cap image with the heat map painted on top: transparent at distance lo, solid orange at hi."""
    alpha = np.clip((heat - lo) / (hi - lo), 0, 1)[..., None] * 0.8 * mask[..., None]
    out = Image.fromarray((img * (1 - alpha) + HEAT_RGB * alpha).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    for x, y, r in defect_rings(heat, mask, threshold):
        draw.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=3)
    return out


def main():
    res = load_results()
    info, d = res['info'], res['distances']
    threshold = ask_threshold()
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    mask = np.asarray(Image.fromarray(cap_mask(info['config'])).resize((IMG_PX, IMG_PX)))
    lo, hi = np.percentile(d, [10, 90])   # same heat colour scale for every cap

    caps = []
    for i, (name, folder, defect, path) in enumerate(zip(res['files'], res['folders'], res['defects'], res['paths'])):
        stem = f'{folder}_{Path(name).stem}'
        heat = full_heatmaps(res['heatmaps'][i:i + 1], info['config'])[0]
        heat = np.asarray(Image.fromarray(heat).resize((IMG_PX, IMG_PX), Image.BILINEAR))
        img = np.asarray(Image.open(SRC / path).convert('RGB').resize((IMG_PX, IMG_PX), Image.BILINEAR)).astype(float)
        Image.fromarray(img.astype(np.uint8)).save(OUT / 'img' / f'{stem}.jpg', quality=85)
        overlay(img, heat, mask, lo, hi, threshold).save(OUT / 'img' / f'{stem}_heat.jpg', quality=85)
        caps.append({'name': str(name), 'label': str(folder), 'defect': str(defect), 'score': round(float(d[i]), 4),
                     'img': f'img/{stem}.jpg', 'heat': f'img/{stem}_heat.jpg'})
        print(f'images: {i + 1}/{len(d)}', end='\r')
    print()

    designs = sorted(p.parent.name for p in OUT.parent.glob('*/heatmaps.json'))   # for the design switcher
    data = {'design': DESIGN, 'designs': designs, 'bank': info['bank'], 'built': info['built'], 'tiles': info['bank_tiles'], 'threshold': threshold,
            'auroc': float(roc_auc_score(res['folders'] == 'NOK', d)), 'caps': caps}
    html = (Path(__file__).resolve().parent / 'report_template.html').read_text(encoding='utf-8')
    report = OUT / 'report.html'
    report.write_text(html.replace('__DATA__', json.dumps(data)), encoding='utf-8')
    print(f'report: {report}')
    webbrowser.open(report.as_uri())


if __name__ == '__main__':
    main()
