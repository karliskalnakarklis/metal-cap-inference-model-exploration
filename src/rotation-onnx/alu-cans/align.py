"""FFT rotation on alu cans. In each dataset every can, OK and NOK, is turned to one reference can.

The FFT is ../models/fft_rotation.onnx, the file that goes to V5, run by ONNX Runtime. Every image step runs on the GPU.
Each can goes through these steps.

  1. Find the can. A circle is fitted to the bright ring around the opening.
  2. Line the cans up. Each can is shifted onto the average can, to a fraction of a pixel.
  3. Crop a CROP px square around it.
  4. Subtract the average can, or divide by it if the dataset says divide.
  5. Subtract the can's own rings: the mean at each radius and the first WAVES waves around each circle. Then keep at
     each angle only the median over the ring's radius.
  6. Keep only the dataset's ring. The rest is set to 0.
  7. Scale to 320 px with the outer 5 px black. Same as V5's model input. The contrast is set to CONTRAST.
  8. fft_rotation.onnx(can, reference) gives the can's angle in deg, counter-clockwise.
  9. Turn the can back by that angle. Then it should look like the reference.

The reference goes through steps 1 to 7 too. The datasets, their reference and ring are set in DATASETS below.

Why step 4. The average can is the mean crop of the first AVERAGE_CANS OK cans. The print is at a different angle on
every can, so it averages out. What is left is what every image has at the same place: the rings, the lighting, the
camera.
Without step 4 the FFT matches on those and finds 0 deg for almost every can.

Why step 2. Step 4 only removes the rings if every can sits at exactly the same place. The circle fit of step 1 is up
to about 10 px off. On a bright ring (0003's white shoulder) that leaves half-moons along its edges, and the FFT
matches on those instead of the print.

Why step 5. Step 4 only cancels the rings of a can that matches the average in size and brightness. Many NOK cans do
not. On 0018 the rings left over then outweigh the print, and the FFT finds a wrong angle. The mean at each radius is
everything that is round, so subtracting it removes the rings of every can and keeps the print.

Why the waves in step 5. On 0010 the only thing that turns with the can is one thin dark line. Arcs along the ring's
edges and a wide shading arc stay where they are in the camera image on every can. The FFT's last step weighs them as
much as the line, so it picks the quarter turn that turns the can least: the line ends a quarter or a half turn off.
The arcs change slowly around the circle, the line does not. Subtracting the first waves removes the arcs only.

Why the median in step 5. On 0010's NOK cans scratches outweigh the line: they are long and bright, and the FFT weighs
every frequency the same. A short scratch that points out from the centre even looks like the line. The line crosses
the whole ring, a scratch only part of it. The median over the radius at each angle keeps the line and drops the
scratch.

Why step 6. After step 4 the edges of the rings still leave thin bright or dark arcs. On 0003 the outer edge of the
white shoulder does, and the FFT matches on that arc instead of the bar. The ring keeps only the white shoulder.
On 0018 it keeps only the printed shoulder.

Why the contrast in step 7. The FFT's last step divides by the size of each frequency plus 1e-3. On a dark can with a
faint print (0010) most frequencies are smaller than that 1e-3, so the step stops working the way it does on a bright
can (0003), and the FFT often picks the wrong quarter turn. Setting every can to the same contrast avoids that.

usage: python align.py          all datasets
       python align.py 0003     only the datasets named
needs a CUDA GPU, onnxruntime-gpu and ../models/fft_rotation.onnx (python ../export_onnx.py builds it).
writes for viewer.py, per dataset, all at once when the dataset is done (a stopped run leaves the last results):
  results/<dataset>/alignment.json     the reference, and each turned can's angle and score, OK and NOK
  results/<dataset>/reference.jpg      the reference crop
  results/<dataset>/ok/<id>.jpg        each OK can's crop, turned back by the angle FFT found
  results/<dataset>/nok/<id>.jpg       the same for each NOK can
  results/datasets.json                the names in DATASETS, for the viewer's switch
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort   # after torch: torch loads the CUDA libraries that ONNX Runtime's CUDA provider uses
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "models" / "fft_rotation.onnx"   # The file that goes to V5. Built by ../export_onnx.py.
DEVICE = "cuda"
ALU = HERE.parents[2] / "data" / "alu-cans-rotation"
DATASETS = {
    "0018": dict(ok=ALU / "0018/53x173_TR01_L10000/OK", nok=ALU / "0018/53x173_TR01_L10000/NOK",
                 reference="000377.bmp", ring=(370, 570)),
    "0003": dict(ok=ALU / "0003/good", nok=ALU / "0003/bad", reference="000000.bmp", ring=(385, 495)),
    "0010": dict(ok=ALU / "0010/53x202_PL31R_L10000/OK", nok=ALU / "0010/53x202_PL31R_L10000/NOK",
                 reference="000187.bmp", ring=(370, 575)),
    "0014": dict(ok=ALU / "0014/45x150_OGIVR10_L8000_2/OK", nok=ALU / "0014/45x150_OGIVR10_L8000_2/NOK",
                 reference="000000.bmp", ring=(300, 415)),
    "0016": dict(ok=ALU / "0016/50x156_OGIVR10_L9000/OK", nok=ALU / "0016/50x156_OGIVR10_L9000/NOK",
                 reference="000064.bmp", ring=(330, 470)),
    "0023": dict(ok=ALU / "0023/50x190_BDF02R20_L9000_2/OK", nok=ALU / "0023/50x190_BDF02R20_L9000_2/NOK",
                 reference="001144.bmp", ring=(320, 720), divide=True),
}
# ok, nok: folders of OK and NOK cans, subfolders included. reference: a file in ok.
# divide (optional, default False): step 4 divides by the average can instead of subtracting it. For lighting that is
#   brighter on one side, like 0023's: it makes the print as strong on the dim side as on the bright side.
# ring: steps 5 and 6. (inner, outer) radius in px of the crop. The FFT only sees the can between them.
CROP = 1500            # px. The printed shoulder and the groove around it, not the outer rim.
AVERAGE_CANS = 100     # The first this many OK cans of each dataset (by file name) make the average. All are turned.
LINE_UP_PASSES = 3     # Step 2: each pass shifts every can onto the average and rebuilds the average.
MODEL_SIZE = 320       # V5 scales the crop to the model's image_size.
MARGIN = 5             # Black border V5 puts around every model input.
CONTRAST = 0.08        # Step 7: std of the model input inside the ring, in 0-1. About twice what 0003 has without it.
DARK = 10              # Step 4 with divide: the darkest average the can is divided by.
WAVES = 8              # Step 5: waves 1 to this many around each circle are subtracted.
RADIAL_ANGLES = 720    # Step 5: the median is taken at this many angles around the can.
RADIAL_EDGE = 15       # px. Step 5: the median leaves out this much of the ring at each edge (its arcs).
VIEW_SIZE = 512        # px of the images saved for viewer.py.
RESULTS = HERE / "results"


# All images are torch tensors on the GPU: a loaded image is uint8 [H, W], a crop is float32 [CROP, CROP] in 0-255.

def load(path):
    """Gray image as uint8 [H, W] on the GPU."""
    return torch.from_numpy(np.array(Image.open(path).convert("L"))).to(DEVICE)


def fit_circle(x, y):
    """Least-squares circle through the points (x, y). Returns (cx, cy, r)."""
    a = torch.stack([x, y, torch.ones_like(x)], 1)
    c = torch.linalg.solve(a.T @ a, a.T @ (x * x + y * y))
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, torch.sqrt(c[2] + cx * cx + cy * cy)


def find_can(img, threshold=200, step=2, enough=1000):
    """Centre (cx, cy) of the can in an image.
    The bright ring around the opening is the brightest thing near the image centre. A circle is fitted to its pixels.
    Three refits keep only pixels near the circle. That drops glints on the print.
    On a dark image (96 of 0003's NOK cans) fewer than enough pixels pass threshold. Then the threshold is 80% of the
    brightest pixels instead. Every OK can has at least 1800 pixels above 200."""
    g = img[::step, ::step]
    h, w = g.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float64),
                            torch.arange(w, device=DEVICE, dtype=torch.float64), indexing="ij")
    near_centre = torch.hypot(xx - w / 2, yy - h / 2) < 0.3 * w
    bright = (g > threshold) & near_centre
    if bright.sum() < enough:
        bright = (g > 0.8 * torch.quantile(g[near_centre].float(), 0.995)) & near_centre
    x, y = xx[bright], yy[bright]
    cx, cy, r = fit_circle(x, y)
    for _ in range(3):
        near = torch.abs(torch.hypot(x - cx, y - cy) - r) < 0.08 * r
        cx, cy, r = fit_circle(x[near], y[near])
    return cx.item() * step, cy.item() * step


def region(img, x, y, w, h):
    """img[y:y+h, x:x+w] as float32. 0 where it leaves the image."""
    out = torch.zeros(h, w, device=DEVICE)
    xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if xa < xb and ya < yb:
        out[ya - y:yb - y, xa - x:xb - x] = img[ya:yb, xa:xb]
    return out


def crop(img, centre):
    """CROP x CROP square around centre, which can fall between pixels (bilinear). Black where it leaves the image.
    The centre lands on pixel CROP / 2 of the crop."""
    x0, y0 = centre[0] - CROP / 2, centre[1] - CROP / 2
    ix, iy = math.floor(x0), math.floor(y0)
    fx, fy = x0 - ix, y0 - iy
    r = region(img, ix, iy, CROP + 1, CROP + 1)
    top = r[:-1, :-1] * (1 - fx) + r[:-1, 1:] * fx
    bottom = r[1:, :-1] * (1 - fx) + r[1:, 1:] * fx
    return top * (1 - fy) + bottom * fy


def average_can(images, centres, ids):
    """Mean crop of the cans ids, each crop centred on its own can."""
    return sum(crop(images[k], centres[k]) for k in ids) / len(ids)


def shift_to(a, b, step=2):
    """(dx, dy) in px by which the can in crop a sits further right and down than in crop b.
    Phase correlation at half size with a round window. The peak is refined to a fraction of a pixel.
    The cans are round, so only the shift matches, not the print's turn."""
    a, b = a[::step, ::step], b[::step, ::step]
    n = a.shape[0]
    yy, xx = torch.meshgrid(torch.arange(n, device=DEVICE) - n / 2, torch.arange(n, device=DEVICE) - n / 2,
                            indexing="ij")
    window = torch.clamp((0.47 * n - torch.hypot(xx, yy)) / (0.06 * n), 0, 1)
    r = torch.fft.fft2((a - a.mean()) * window) * torch.fft.fft2((b - b.mean()) * window).conj()
    peak = torch.fft.ifft2(r / (r.abs() + 1e-6)).real
    py, px = divmod(int(torch.argmax(peak)), n)
    # Only the peak and its 4 neighbours come back from the GPU.
    up, at, down = peak[[py - 1, py, (py + 1) % n], px].tolist()
    left, _, right = peak[py, [px - 1, px, (px + 1) % n]].tolist()

    def refine(before, at, after):
        d = before - 2 * at + after
        return 0.5 * (before - after) / d if d else 0.0

    dy, dx = py + refine(up, at, down), px + refine(left, at, right)
    return [(d - n if d > n / 2 else d) * step for d in (dx, dy)]


def line_up(images, centres, ids):
    """Step 2. Moves every centre so its crop lines up with the average crop of the cans ids. Returns that average."""
    for _ in range(LINE_UP_PASSES):
        average = average_can(images, centres, ids)
        for k, img in images.items():
            dx, dy = shift_to(crop(img, centres[k]), average)
            centres[k] = (centres[k][0] + dx, centres[k][1] + dy)
    return average_can(images, centres, ids)


def line_up_one(img, centre, average):
    """Step 2 for a can that is not in the average. Shifts its centre onto the average LINE_UP_PASSES times."""
    for _ in range(LINE_UP_PASSES):
        dx, dy = shift_to(crop(img, centre), average)
        centre = (centre[0] + dx, centre[1] + dy)
    return centre


def without_rings(img):
    """Step 5. img [CROP, CROP] minus its mean at each radius, in 1 px steps from the crop's centre. Also minus waves
    1 to WAVES around each circle: the cos and sin of k times the angle, with their size at that radius."""
    yy, xx = torch.meshgrid(torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2,
                            torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2, indexing="ij")
    r = torch.hypot(xx, yy).round().long().ravel()
    n = int(r.max()) + 1
    count = torch.bincount(r, minlength=n)
    flat = img.ravel()
    out = flat - (torch.zeros(n, device=DEVICE).index_add_(0, r, flat) / count)[r]
    angle = torch.atan2(yy, xx).ravel()
    for k in range(1, WAVES + 1):
        for wave in (torch.cos(k * angle), torch.sin(k * angle)):
            size = torch.zeros(n, device=DEVICE).index_add_(0, r, flat * wave) * 2 / count
            out = out - size[r] * wave
    return out.reshape(CROP, CROP)


def radial_median(img, ring):
    """Step 5. At each of RADIAL_ANGLES angles the median of img over the ring's radius, painted back over
    every radius of the crop. A scratch covers only some of the radii, so it does not move the median."""
    inner, outer = ring
    a = (torch.arange(RADIAL_ANGLES, device=DEVICE) + 0.5) * 2 * math.pi / RADIAL_ANGLES
    r = torch.arange(inner + RADIAL_EDGE, outer - RADIAL_EDGE + 1, device=DEVICE, dtype=torch.float32)
    x = (CROP - 1) / 2 + r[None] * torch.cos(a)[:, None]                 # [angle, radius], counter-clockwise on screen
    y = (CROP - 1) / 2 - r[None] * torch.sin(a)[:, None]
    grid = torch.stack([(2 * x + 1) / CROP - 1, (2 * y + 1) / CROP - 1], -1)[None]
    profile = F.grid_sample(img[None, None], grid, mode="bilinear", align_corners=False)[0, 0].median(1).values
    yy, xx = torch.meshgrid(torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2,
                            torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2, indexing="ij")
    i = torch.atan2(-yy, xx) % (2 * math.pi) * RADIAL_ANGLES / (2 * math.pi) - 0.5   # angle of each pixel, in steps
    i0 = torch.floor(i)
    f = i - i0
    i0 = i0.long() % RADIAL_ANGLES
    return profile[i0] * (1 - f) + profile[(i0 + 1) % RADIAL_ANGLES] * f


def ring_mask(ring, soft=8):
    """Step 6. 1 between the ring's radii, 0 outside, a soft edge of soft px."""
    yy, xx = torch.meshgrid(torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2,
                            torch.arange(CROP, device=DEVICE) - (CROP - 1) / 2, indexing="ij")
    r = torch.hypot(xx, yy)
    inner, outer = ring
    return torch.clamp((r - inner) / soft + 0.5, 0, 1) * torch.clamp((outer - r) / soft + 0.5, 0, 1)


def resize(img, size):
    """Bilinear resize with antialiasing, like PIL's BILINEAR."""
    return F.interpolate(img[None, None], size=(size, size), mode="bilinear", antialias=True, align_corners=False)[0, 0]


def changed(taken, average, d):
    """Steps 4 and 5. Crop minus the average can, minus its own rings, then the median over the ring's radius at each
    angle. d: the dataset's entry in DATASETS.
    divide: step 4 divides by the average can instead. The change from the average in percent takes the place of the
    difference in gray levels. Where the average is darker than DARK it divides by DARK, so black areas add no noise."""
    change = (taken / average.clamp(min=DARK) - 1) * 100 if d.get("divide", False) else taken - average
    return radial_median(without_rings(change), d["ring"])


def model_input(taken, average, mask, d):
    """Steps 4 to 7. changed() times the ring mask, as float32 [1, 3, 320, 320] numpy. d: the dataset's DATASETS entry.
    Scaled to 320 px, outer 5 px black, gray in all 3 channels. 0.5 is added so the values sit around the middle of
    0-1 like a normal input. The FFT removes the mean anyway."""
    c = changed(taken, average, d) * mask
    c = c * (CONTRAST * 255 / (c[mask > 0.5].std() + 1e-6))
    small = resize(c / 255 + 0.5, MODEL_SIZE)
    x = torch.zeros(1, 3, MODEL_SIZE, MODEL_SIZE, device=DEVICE)
    x[..., MARGIN:-MARGIN, MARGIN:-MARGIN] = small[MARGIN:-MARGIN, MARGIN:-MARGIN]
    return x.cpu().numpy()


def turned_back(img, centre, angle):
    """The can's crop turned by -angle about its centre (clockwise on screen).
    Sampled from the whole image, so the corners are not black."""
    a = math.radians(angle)
    u = torch.arange(CROP, device=DEVICE, dtype=torch.float32) - CROP / 2
    v = u[:, None]
    # Pixel of the image that each pixel of the turned crop comes from.
    x = centre[0] + u * math.cos(a) + v * math.sin(a)
    y = centre[1] - u * math.sin(a) + v * math.cos(a)
    h, w = img.shape
    grid = torch.stack([(2 * x + 1) / w - 1, (2 * y + 1) / h - 1], -1)[None]
    return F.grid_sample(img[None, None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]


def save(img, path):
    view = resize(img, VIEW_SIZE).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    Image.fromarray(view).save(path, quality=90)


def replace(target, new):
    """Put the finished folder new in place of target."""
    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    new.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def align(name, model):
    """Turn every OK and NOK can of one dataset to its reference. Writes results/<name>."""
    d = DATASETS[name]
    ref_path = d["ok"] / d["reference"]
    if not ref_path.is_file():
        raise SystemExit(f"{name}: no reference image {ref_path}")
    files = {kind: sorted(d[kind].rglob("*.bmp")) for kind in ("ok", "nok")}
    for kind, fs in files.items():
        if len({p.stem for p in fs}) < len(fs):              # The turned images are saved by file name.
            raise SystemExit(f"{name}: two {kind} cans with the same file name in {d[kind]}")
    new = RESULTS / f"{name}.new"
    shutil.rmtree(new, ignore_errors=True)                   # left over from a stopped run
    new.mkdir(parents=True)

    # The average from the first AVERAGE_CANS OK cans. Only these are kept in memory.
    first = files["ok"][:AVERAGE_CANS]
    print(f"{name}: average of {len(first)} OK cans", flush=True)
    images = {p.stem: load(p) for p in first + [ref_path]}
    centres = {k: find_can(img) for k, img in images.items()}
    average = line_up(images, centres, [p.stem for p in first])

    ref = ref_path.stem
    save(crop(images[ref], centres[ref]), new / "reference.jpg")
    mask = ring_mask(d["ring"])
    reference = model_input(crop(images[ref], centres[ref]), average, mask, d)
    del images

    # Every can, read one at a time. The first AVERAGE_CANS OK cans keep their centres from line_up.
    result = {"dataset": name, "reference": ref, "crop": CROP, "ring": d["ring"]}
    for kind, fs in files.items():
        print(f"{name}: turning {len(fs)} {kind.upper()} cans", flush=True)
        (new / kind).mkdir()
        cans = []
        for i, p in enumerate(fs, 1):
            k = p.stem
            if p == ref_path:
                continue
            img = load(p)
            known = kind == "ok" and k in centres
            centre = centres[k] if known else line_up_one(img, find_can(img), average)
            taken = crop(img, centre)
            x = model_input(taken, average, mask, d)
            angle, score, _ = model.run(None, {"images": x, "reference": reference})[0][0, 0].tolist()
            save(turned_back(img, centre, angle), new / kind / f"{k}.jpg")
            can = {"id": k, "angle": round(angle, 2), "score": round(score, 3)}
            if p.parent != d[kind]:
                can["folder"] = p.parent.relative_to(d[kind]).as_posix()
            cans.append(can)
            if i % 250 == 0:
                print(f"{name}: {i}/{len(fs)} {kind.upper()} cans turned", flush=True)
        result[kind] = {"data": d[kind].relative_to(ALU).as_posix(), "cans": cans}

    (new / "alignment.json").write_text(json.dumps(result, indent=1))
    replace(RESULTS / name, new)
    print(f"{name}: done, {len(result['ok']['cans'])} OK and {len(result['nok']['cans'])} NOK cans", flush=True)


def session(name):
    """ONNX Runtime on the GPU with MODEL."""
    path = MODEL
    if not path.is_file():
        raise SystemExit(f"no {path}: run python ../export_onnx.py first")
    model = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
    if model.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("ONNX Runtime can not use the GPU here: is onnxruntime-gpu installed?")
    return model


def main():
    names = sys.argv[1:] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset {', '.join(unknown)}; the datasets are {', '.join(DATASETS)}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: align.py runs every step on the GPU")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "datasets.json").write_text(json.dumps(list(DATASETS)))
    for name in names:
        align(name, session(name))
    print(f"results in {RESULTS}")


if __name__ == "__main__":
    main()
