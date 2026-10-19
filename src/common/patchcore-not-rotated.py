"""PatchCore on the raw, not-rotated camera frames (e.g. print-jagermeister/NOT-ROTATED): no rotator tool on the line.

Tiles are described and searched exactly as in patchcore.py (imported from it). What differs:
  - frames are used at their own size (640 x 480), not resized to a square
  - the bank can hold each good cap turned to every ROTATION_STEP degrees, so the cap's angle on the line does not matter
  - the bank keeps a fixed number of tiles instead of a share, so the rotated copies need not slow the search down
  - the cap is not centred in a raw frame, so it is found per frame and a cap's distance is its worst spot inside it
Scripts import it with importlib.import_module('patchcore-not-rotated') (the '-' rules out a plain import).
"""
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms.functional import InterpolationMode, rotate

from patchcore import DEV, DTYPE, MEAN, STD, PatchCore, nearest_distance, nearest_distance_short, squared_norms

NATIVE_CONFIG = {
    'img_size': 0,           # 0 = every frame at its own size (640 x 480 -> 80 x 60 tile grid)
    'coreset_ratio': 0.05,   # bank size = BANK_SCALE x this share of the tiles of the unrotated good caps
    'rotation_step': 0,      # degrees between the rotated copies of each good cap in the bank (0 = no copies)
    'cap_margin': 1.07,      # cap mask radius / found cap radius (patchcore.py: 0.45 / 0.42)
    'upscale': 1.0,          # frames are enlarged by this before the network (1.83 = the cap as finely tiled as ROTATED/ at 641 px)
}


def load_frame(file):
    """One image file -> RGB pixels [H, W, 3] at the camera's own size."""
    img = Image.open(file)
    return np.asarray(img if img.mode == 'RGB' else img.convert('RGB'))


def to_input(frames):
    """uint8 frames [N, H, W, 3] -> tensor [N, 3, H, W] on the GPU, normalised for the network."""
    x = torch.as_tensor(np.stack(frames)).to(DEV)
    return (x.permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def enlarge(x, config):
    """Normalised frames [N, 3, H, W] -> enlarged by config['upscale'] (bilinear), as load_images enlarges ROTATED/ crops."""
    s = config.get('upscale', 1.0)
    return x if s == 1 else F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)


def locate_cap(frame):
    """Frame -> (centre y, centre x, radius) of the cap in pixels: the bright disc on the dark belt (Otsu threshold)."""
    g = ndi.gaussian_filter(frame.mean(2, dtype=np.float32), 3)
    p = np.histogram(g, 256, (0, 256))[0] / g.size
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    threshold = np.argmax((m[-1] * w - m) ** 2 / (w * (1 - w) + 1e-9))
    labels, n = ndi.label(ndi.binary_fill_holes(g > threshold))
    disc = labels == 1 + np.argmax(ndi.sum(np.ones_like(g), labels, range(1, n + 1)))
    cy, cx = ndi.center_of_mass(disc)
    return float(cy), float(cx), float(np.sqrt(disc.sum() / np.pi))


@torch.no_grad()
def rotated_tiles(model, frames, caps, angles):
    """Each frame turned around its cap's centre by each angle -> the tiles that hold only real pixels [T, C].

    Turning leaves empty (black) corners; a tile is kept only if its 3 x 3 neighbourhood lies fully inside the picture.
    """
    images, inside = [], []
    for frame, (cy, cx, _) in zip(frames, caps):
        x = to_input([frame])[0]
        ones = torch.ones_like(x[:1])
        for a in angles:
            images.append(rotate(x, float(a), InterpolationMode.BILINEAR, center=[cx, cy]) if a else x)
            inside.append(rotate(ones, float(a), InterpolationMode.NEAREST, center=[cx, cy]) if a else ones)
    fp = model.describe_tiles(enlarge(torch.stack(images), model.config))
    full = F.interpolate(torch.stack(inside), size=fp.shape[-2:], mode='area')
    keep = (-F.max_pool2d(-full, 3, 1, 1) > 0.999).flatten()
    return fp.permute(0, 2, 3, 1).reshape(-1, fp.shape[1])[keep]


@torch.no_grad()
def greedy_coreset(small, n_keep, seed=0):
    """Greedy k-center on shortened tiles [N, d] (as select_coreset in patchcore.py) -> indices of the n_keep picked."""
    torch.manual_seed(seed)
    norms = torch.cat([squared_norms(c).float() for c in small.split(1 << 22)])   # in chunks: one 32-bit copy can exceed GPU memory
    picked = [int(torch.randint(len(small), (1,)))]
    dist = torch.full((len(small),), float('inf'), device=small.device)
    for _ in range(n_keep):
        p = small[picked[-1]]
        dist = torch.minimum(dist, norms - 2 * (small @ p).float() + norms[picked[-1]])
        picked.append(int(torch.argmax(dist)))
    return torch.tensor(picked[:n_keep], device=small.device)


@torch.no_grad()
def build_bank(model, files, bank_tiles, rotation_step=0, frames_per_batch=None, proj_dim=128):
    """Good caps (+ their rotated copies) -> a bank of bank_tiles tiles (None = coreset_ratio of all tiles of all copies).

    All tiles of all copies do not fit in GPU memory (36 caps x 72 angles = 12 M tiles x 1536 numbers), so this runs twice:
    pass 1 keeps only a 128-number shortening of each tile and picks the coreset on it, pass 2 recomputes the tiles and
    keeps the picked ones.
    """
    angles = np.arange(0, 360, rotation_step) if rotation_step else np.array([0])
    frames_per_batch = frames_per_batch or max(1, 16 // len(angles))
    frames = [load_frame(f) for f in files]
    caps = [locate_cap(f) for f in frames]
    batches = [range(i, min(i + frames_per_batch, len(files))) for i in range(0, len(files), frames_per_batch)]

    chunk = max(1, int(16 / model.config['upscale'] ** 2))

    def tiles_in(batch):   # angles are split into chunks of 16 images (fewer when enlarged) so GPU memory stays flat
        return torch.cat([rotated_tiles(model, [frames[i]], [caps[i]], angles[j:j + chunk])
                          for i in batch for j in range(0, len(angles), chunk)])

    torch.manual_seed(model.config['seed'])
    proj = small = None
    n_all = 0
    for batch in batches:
        t = tiles_in(batch)
        if proj is None:   # one array for the shortened tiles of every copy, sized from the first batch (no extra copy)
            proj = (torch.randn(t.shape[1], proj_dim, device=DEV) / proj_dim ** 0.5).to(DTYPE)
            small = torch.empty(int(len(t) / len(batch) * len(files) * 1.05), proj_dim, device=DEV, dtype=DTYPE)
        if n_all + len(t) > len(small):   # more tiles than estimated (rare): grow
            small = torch.cat([small, torch.empty(len(small) // 10 + len(t), proj_dim, device=DEV, dtype=DTYPE)])
        small[n_all:n_all + len(t)] = t @ proj
        n_all += len(t)
    small = small[:n_all]
    bank_tiles = bank_tiles or int(model.config['coreset_ratio'] * n_all)
    picked = greedy_coreset(small, min(bank_tiles, n_all), model.config['seed']).sort().values
    del small

    bank, start = [], 0
    for batch in batches:
        t = tiles_in(batch)
        sel = picked[(picked >= start) & (picked < start + len(t))] - start
        bank.append(t[sel])
        start += len(t)
    model.set_bank(torch.cat(bank).float())
    return n_all, caps


@torch.no_grad()
def raw_heatmaps(model, frames, batch_size=None):
    """uint8 frames -> raw heat maps [N, h, w] (60 x 80 at 640 x 480): each tile's distance to the nearest bank tile."""
    # the search table (tiles per frame x bank tiles) grows with upscale^2 and with the bank: keep it under ~2 GB
    batch_size = batch_size or max(1, min(8, int(2e9 / (2 * 4800 * model.config['upscale'] ** 2 * len(model.bank)))))
    maps = []
    for i in range(0, len(frames), batch_size):
        fp = model.describe_tiles(enlarge(to_input(frames[i:i + batch_size]), model.config))
        N, C, H, W = fp.shape
        tiles = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
        dist = (nearest_distance_short(tiles, model.bank, *model.short) if model.short
                else nearest_distance(tiles, model.bank, model.bank_norm))
        maps.append(dist.view(N, H, W).cpu())
    return torch.cat(maps).numpy()


@torch.no_grad()
def cap_distances(raw, frame_size, caps, config, whole_frame=False):
    """Raw heat maps -> one distance per cap: the worst spot on the full-size, smoothed heat map inside the found cap
    (or anywhere in the frame with whole_frame=True)."""
    H, W = frame_size
    yy, xx = np.mgrid[:H, :W]
    out = []
    for raw_map, (cy, cx, r) in zip(raw, caps):
        m = F.interpolate(torch.as_tensor(raw_map)[None, None].float(), size=(H, W), mode='bilinear', align_corners=False)
        m = torchvision.transforms.functional.gaussian_blur(m, config['blur_kernel'], config['blur_sigma'])[0, 0].numpy()
        out.append(float(m.max() if whole_frame else m[(yy - cy) ** 2 + (xx - cx) ** 2 <= (r * config['cap_margin']) ** 2].max()))
    return np.array(out)


def new_model(**config):
    return PatchCore({**NATIVE_CONFIG, **config})
