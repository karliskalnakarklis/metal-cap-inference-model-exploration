"""FFT rotation on alu cans. In each dataset the first CANS good cans are turned to one reference can.

The FFT is FFTRotation from ../fft_graph.py, the same model that is exported to V5. Each can goes through these steps.

  1. Find the can. A circle is fitted to the bright ring around the opening.
  2. Line the cans up. Each can is shifted onto the average can, to a fraction of a pixel.
  3. Crop a CROP px square around it.
  4. Subtract the average can.
  5. Scale to 320 px with the outer 5 px black. Same as V5's model input.
  6. FFTRotation(can, reference) gives the can's angle in deg, counter-clockwise.
  7. Turn the can back by that angle. Then it should look like the reference.

The reference goes through steps 1 to 5 too. The datasets and their reference are set in DATASETS below.

Why step 4. The average can is the mean crop of the first CANS cans. The print is at a different angle on every can, so
it averages out. What is left is what every image has at the same place: the rings, the lighting, the camera.
Without step 4 the FFT matches on those and finds 0 deg for almost every can.

Why step 2. Step 4 only removes the rings if every can sits at exactly the same place. The circle fit of step 1 is up
to about 10 px off. On a bright ring (0003's white shoulder) that leaves half-moons along its edges, and the FFT
matches on those instead of the print.

usage: python align.py          all datasets
       python align.py 0003     only the datasets named
writes for viewer.py, per dataset, all at once when the dataset is done (a stopped run leaves the last results):
  results/<dataset>/alignment.json     the reference and each turned can's angle and score
  results/<dataset>/reference.jpg      the reference crop
  results/<dataset>/turned/<id>.jpg    each turned can's crop, turned back by the angle FFT found
  results/datasets.json                the names in DATASETS, for the viewer's switch
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fft_graph import FFTRotation  # noqa: E402

ALU = HERE.parents[2] / "data" / "alu-cans-rotation"
DATASETS = {           # name: folder of good cans, reference (a file name in that folder)
    "0018": (ALU / "0018" / "53x173_TR01_L10000" / "OK", "000377.bmp"),
    "0003": (ALU / "0003" / "good", "000000.bmp"),
}
CROP = 1500            # px. The printed shoulder and the groove around it, not the outer rim.
CANS = 100             # The first this many cans of each dataset (by file name) make the average and are turned.
LINE_UP_PASSES = 3     # Step 2: each pass shifts every can onto the average and rebuilds the average.
MODEL_SIZE = 320       # V5 scales the crop to the model's image_size.
MARGIN = 5             # Black border V5 puts around every model input.
VIEW_SIZE = 512        # px of the images saved for viewer.py.
RESULTS = HERE / "results"


def fit_circle(x, y):
    """Least-squares circle through the points (x, y). Returns (cx, cy, r)."""
    a = np.stack([x, y, np.ones_like(x)], 1)
    c = np.linalg.lstsq(a, x * x + y * y, rcond=None)[0]
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, np.sqrt(c[2] + cx * cx + cy * cy)


def find_can(img, threshold=200, step=2):
    """Centre (cx, cy) of the can in a gray PIL image.
    The bright ring around the opening is the brightest thing near the image centre. A circle is fitted to its pixels.
    Three refits keep only pixels near the circle. That drops glints on the print."""
    g = np.asarray(img)[::step, ::step]
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    bright = (g > threshold) & (np.hypot(xx - w / 2, yy - h / 2) < 0.3 * w)
    x, y = xx[bright].astype(np.float64), yy[bright].astype(np.float64)
    cx, cy, r = fit_circle(x, y)
    for _ in range(3):
        near = np.abs(np.hypot(x - cx, y - cy) - r) < 0.08 * r
        cx, cy, r = fit_circle(x[near], y[near])
    return cx * step, cy * step


def crop(img, centre):
    """CROP x CROP square around centre, which can fall between pixels. Black where it leaves the image."""
    x0, y0 = centre[0] - CROP / 2, centre[1] - CROP / 2
    return img.transform((CROP, CROP), Image.AFFINE, (1, 0, x0, 0, 1, y0), resample=Image.BILINEAR)


def average_can(images, centres, ids):
    """Mean crop of the cans ids, each crop centred on its own can."""
    total = np.zeros((CROP, CROP), np.float64)
    for k in ids:
        total += np.asarray(crop(images[k], centres[k]))
    return (total / len(ids)).astype(np.float32)


def shift_to(a, b, device, step=2):
    """(dx, dy) in px by which the can in crop a sits further right and down than in crop b.
    Phase correlation at half size with a round window. The peak is refined to a fraction of a pixel.
    The cans are round, so only the shift matches, not the print's turn."""
    a, b = (torch.from_numpy(np.ascontiguousarray(c[::step, ::step])).to(device) for c in (a, b))
    n = a.shape[0]
    yy, xx = torch.meshgrid(torch.arange(n, device=device) - n / 2, torch.arange(n, device=device) - n / 2,
                            indexing="ij")
    window = torch.clamp((0.47 * n - torch.hypot(xx, yy)) / (0.06 * n), 0, 1)
    r = torch.fft.fft2((a - a.mean()) * window) * torch.fft.fft2((b - b.mean()) * window).conj()
    peak = torch.fft.ifft2(r / (r.abs() + 1e-6)).real.cpu().numpy()
    py, px = np.unravel_index(np.argmax(peak), peak.shape)

    def refine(before, at, after):
        d = before - 2 * at + after
        return 0.5 * (before - after) / d if d else 0.0

    dy = py + refine(peak[py - 1, px], peak[py, px], peak[(py + 1) % n, px])
    dx = px + refine(peak[py, px - 1], peak[py, px], peak[py, (px + 1) % n])
    return [(d - n if d > n / 2 else d) * step for d in (dx, dy)]


def line_up(images, centres, ids, device):
    """Step 2. Moves every centre so its crop lines up with the average crop of the cans ids. Returns that average."""
    for _ in range(LINE_UP_PASSES):
        average = average_can(images, centres, ids)
        for k, img in images.items():
            dx, dy = shift_to(np.asarray(crop(img, centres[k]), np.float32), average, device)
            centres[k] = (centres[k][0] + dx, centres[k][1] + dy)
    return average_can(images, centres, ids)


def model_input(taken, average):
    """Crop minus the average can as float32 [1, 3, 320, 320]. Scaled to 320 px, outer 5 px black, gray in all 3
    channels. 0.5 is added so the values sit around the middle of 0-1 like a normal input.
    The FFT removes the mean anyway."""
    diff = Image.fromarray((np.asarray(taken, np.float32) - average) / 255 + 0.5)     # float image, no clipping
    small = np.asarray(diff.resize((MODEL_SIZE, MODEL_SIZE), Image.BILINEAR))
    x = np.zeros((1, 3, MODEL_SIZE, MODEL_SIZE), np.float32)
    x[..., MARGIN:-MARGIN, MARGIN:-MARGIN] = small[MARGIN:-MARGIN, MARGIN:-MARGIN]
    return torch.from_numpy(x)


def turned_back(img, centre, angle):
    """The can's crop turned by -angle about its centre.
    The whole image is turned first, so the corners are not black."""
    return crop(img.rotate(-angle, Image.BILINEAR, center=centre), centre)


def save(img, path):
    img.resize((VIEW_SIZE, VIEW_SIZE), Image.BILINEAR).save(path, quality=90)


def replace(target, new):
    """Put the finished folder new in place of target."""
    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    new.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def align(name, model, device):
    """Turn the first CANS cans of one dataset to its reference. Writes results/<name>."""
    folder, reference_file = DATASETS[name]
    ref_path = folder / reference_file
    if not ref_path.is_file():
        raise SystemExit(f"{name}: no reference image {ref_path}")
    in_folder = len(list(folder.glob("*.bmp")))
    files = sorted(folder.glob("*.bmp"))[:CANS]
    new = RESULTS / f"{name}.new"
    shutil.rmtree(new, ignore_errors=True)                   # left over from a stopped run
    (new / "turned").mkdir(parents=True)

    print(f"{name}: finding and lining up {len(files)} cans", flush=True)
    ids = [p.stem for p in files]
    images = {p.stem: Image.open(p).convert("L") for p in files + [ref_path]}
    centres = {k: find_can(img) for k, img in images.items()}
    average = line_up(images, centres, ids, device)

    ref = ref_path.stem
    save(crop(images[ref], centres[ref]), new / "reference.jpg")
    reference = model_input(crop(images[ref], centres[ref]), average).to(device)

    cans = []
    for i, k in enumerate(ids, 1):
        if k == ref:
            continue
        x = model_input(crop(images[k], centres[k]), average).to(device)
        with torch.no_grad():
            angle, score, _ = model(x, reference)[0, 0].tolist()
        save(turned_back(images[k], centres[k], angle), new / "turned" / f"{k}.jpg")
        cans.append({"id": k, "angle": round(angle, 2), "score": round(score, 3)})
        if i % 25 == 0:
            print(f"{name}: {i}/{len(ids)} cans turned", flush=True)

    result = {"dataset": name, "data": folder.relative_to(ALU).as_posix(), "reference": ref_path.stem,
              "crop": CROP, "cans_in_folder": in_folder, "cans": cans}
    (new / "alignment.json").write_text(json.dumps(result, indent=1))
    replace(RESULTS / name, new)
    print(f"{name}: done, {len(cans)} cans", flush=True)


def main():
    names = sys.argv[1:] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset {', '.join(unknown)}; the datasets are {', '.join(DATASETS)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FFTRotation(MODEL_SIZE).eval().to(device)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "datasets.json").write_text(json.dumps(list(DATASETS)))
    for name in names:
        align(name, model, device)
    print(f"results in {RESULTS}")


if __name__ == "__main__":
    main()
