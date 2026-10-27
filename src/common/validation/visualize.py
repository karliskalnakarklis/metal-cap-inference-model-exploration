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
from PIL import Image
from sklearn.metrics import roc_auc_score

from validate import DESIGN, RESULTS, SRC, ask_threshold, load_results
from patchcore import cap_mask, full_heatmaps

OUT = RESULTS.parent
IMG_PX = 480                         # saved image size
# thermal ramp for the heat: dark red -> red -> orange -> pale yellow, at distance lo .. hi
HEAT_STOPS = np.array([0.0, 0.35, 0.7, 1.0])
HEAT_RGB = np.array([[90, 10, 10], [220, 40, 30], [255, 140, 40], [255, 225, 150]], dtype=float)


def thermal(t):
    """0..1 -> RGB on the thermal ramp."""
    return np.stack([np.interp(t, HEAT_STOPS, HEAT_RGB[:, c]) for c in range(3)], axis=-1)


def overlay(img, heat, mask, lo, hi):
    """Dark grey cap (inverted if the cap is light) with the heat map on top: invisible at distance lo, red -> orange -> pale yellow at hi.
    The colour is shaded by the cap's own pixels and never fully opaque, so the defect stays visible through it."""
    grey = img.mean(axis=2)
    p1, p99 = np.percentile(grey[mask > 0], [1, 99])
    inv = 1 - np.clip((grey - p1) / (p99 - p1), 0, 1)                      # inverted, stretched to the cap's own range
    if np.median(inv[mask > 0]) > 0.5:                                      # dark cap (e.g. jagermeister): don't invert,
        inv = 1 - inv                                                       # so the cap surface is always the dark part
    base = (25 + 110 * inv) * np.where(mask, 1.0, 0.3)                      # dark; outside the cap darker still
    t = np.clip((heat - lo) / (hi - lo), 0, 1) * mask
    a = (0.8 * t ** 1.0)[..., None]                                        # see-through at the edge, mostly solid at the centre
    heat_rgb = thermal(t) * (0.75 + 0.25 * inv)[..., None]                  # print shows as brighter strokes inside the glow
    out = base[..., None] * (1 - a) + heat_rgb * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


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
        overlay(img, heat, mask, lo, hi).save(OUT / 'img' / f'{stem}_heat.jpg', quality=85)
        caps.append({'name': str(name), 'label': str(folder), 'defect': str(defect), 'score': round(float(d[i]), 4),
                     'img': f'img/{stem}.jpg', 'heat': f'img/{stem}_heat.jpg'})
        print(f'images: {i + 1}/{len(d)}', end='\r')
    print()

    designs = sorted(p.parent.name for p in OUT.parent.glob('*/heatmaps.json'))   # for the design switcher
    auroc_split = float(roc_auc_score(res['folders'] == 'NOK', d))
    splits = json.loads((OUT / 'splits.json').read_text()) if (OUT / 'splits.json').exists() else None   # splits.py
    data = {'design': DESIGN, 'designs': designs, 'bank': info['bank'], 'built': info['built'], 'tiles': info['bank_tiles'], 'threshold': threshold,
            'auroc': splits['auroc'] if splits else auroc_split, 'auroc_splits': len(splits['aurocs']) if splits else 0,
            'auroc_split': auroc_split, 'caps': caps}
    html = (Path(__file__).resolve().parent / 'report_template.html').read_text(encoding='utf-8')
    report = OUT / 'report.html'
    report.write_text(html.replace('__DATA__', json.dumps(data)), encoding='utf-8')
    print(f'report: {report}')
    webbrowser.open(report.as_uri())


if __name__ == '__main__':
    main()
