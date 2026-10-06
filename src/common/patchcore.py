"""PatchCore core shared by every cap design: frozen feature extractor, memory bank, scoring.

Building a bank and checking caps must describe tiles in exactly the same way, so both go through this module.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEV == 'cuda' else torch.float32   # 16-bit on the GPU: 2-4x faster, scores change < 0.01

# settings stored in every model file (the notebook used img_size 384)
DEFAULT_CONFIG = {
    'backbone': 'wide_resnet50_2',
    'weights': 'IMAGENET1K_V1',
    'layers': ['layer2', 'layer3'],
    'img_size': 641,         # the camera's full resolution (no downsizing); gives an 81 x 81 tile grid
    'coreset_ratio': 0.10,   # keep the 10% most representative tiles
    'cap_radius': 0.45,      # fraction of image size; the cap itself is ~0.42
    'blur_kernel': 33,
    'blur_sigma': 4.0,
    'seed': 0,
}

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)   # ImageNet colour statistics
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def list_images(folder):
    """Only real image files (folders may also contain e.g. desktop.ini)."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.png', '.bmp', '.jpg'})


def load_image(file, img_size):
    """One image file -> RGB pixels [img_size, img_size, 3]; resized only if it is not that size already."""
    img = Image.open(file)
    img = img if img.mode == 'RGB' else img.convert('RGB')
    img = img if img.size == (img_size, img_size) else img.resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(img)


def load_images(files, img_size):
    """Image files -> tensor [N, 3, img_size, img_size] on the GPU, normalised for the network.

    The 8-bit pixels are copied to the GPU as they are (4x less data) and normalised there.
    """
    x = torch.from_numpy(np.stack([load_image(f, img_size) for f in files])).to(DEV)
    return (x.permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


class _LastLayerReached(Exception):
    """Raised by the hook on the last needed layer to stop the forward pass there."""


class PatchCore:
    """Frozen backbone + one design's memory bank = the inference model for that design."""

    def __init__(self, config=None, bank=None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.bank = None if bank is None else bank.to(DEV, DTYPE)
        c = self.config
        self.network = getattr(torchvision.models, c['backbone'])(weights=c['weights']).eval().to(DEV, DTYPE)
        self._outputs = {}
        for name in c['layers']:
            getattr(self.network, name).register_forward_hook(self._keep_output(name, last=name == c['layers'][-1]))
        self.cap_mask = cap_mask(c)

    def _keep_output(self, name, last):
        """Forward hook that stores a layer's output; at the last needed layer it stops the network, so the layers
        after it (e.g. layer4 and the ImageNet classifier) never run. Same as the PatchCore reference code."""
        def hook(module, inp, out):
            self._outputs[name] = out
            if last:
                raise _LastLayerReached
        return hook

    # --- Step A: describe each tile ---
    @torch.no_grad()
    def describe_tiles(self, images):
        """images [N, 3, H, W] -> fingerprints [N, C, h, w] (one vector per tile)."""
        try:
            self.network(images.to(DEV, DTYPE))
        except _LastLayerReached:
            pass
        feats = [F.avg_pool2d(self._outputs[name], 3, 1, 1) for name in self.config['layers']]
        size = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=size, mode='bilinear', align_corners=False) for f in feats[1:]]
        return torch.cat(feats, dim=1)

    def describe_files(self, files, batch_size=16):
        return torch.cat([self.describe_tiles(load_images(files[i:i + batch_size], self.config['img_size']))
                          for i in range(0, len(files), batch_size)])

    # --- Step B: build the memory bank ---
    @torch.no_grad()
    def build_bank(self, golden_files, batch_size=8):
        torch.manual_seed(self.config['seed'])
        all_tiles = None
        for i in range(0, len(golden_files), batch_size):
            fp = self.describe_tiles(load_images(golden_files[i:i + batch_size], self.config['img_size']))
            tiles = fp.permute(0, 2, 3, 1).reshape(-1, fp.shape[1])
            if all_tiles is None:   # one array for every tile of every cap, filled batch by batch (no extra copy)
                per_cap = tiles.shape[0] // fp.shape[0]
                all_tiles = torch.empty(len(golden_files) * per_cap, tiles.shape[1], device=DEV, dtype=DTYPE)
            all_tiles[i * per_cap:i * per_cap + len(tiles)] = tiles
        self.bank = select_coreset(all_tiles.float(), self.config['coreset_ratio']).to(DTYPE)
        return self.bank

    # --- Step C: check caps ---
    @torch.no_grad()
    def raw_heatmaps(self, files, batch_size=None):
        """files -> raw heat maps [N, h, w] (81 x 81 at 641 px): each tile's distance to the nearest tile in the bank.

        This is the only step that needs the bank; everything after it works on these numbers alone.
        """
        c, maps = self.config, []
        # tiles per cap and bank size both grow with img_size, so shrink the batch to keep GPU memory in check
        batch_size = batch_size or max(1, int(16 * (384 / c['img_size']) ** 4))
        for i in range(0, len(files), batch_size):
            fp = self.describe_tiles(load_images(files[i:i + batch_size], c['img_size']))
            N, C, H, W = fp.shape
            tiles = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
            dist = nearest_distance(tiles, self.bank)
            maps.append(dist.view(N, H, W).cpu())
        return torch.cat(maps).numpy()

    def heatmaps(self, files):
        return full_heatmaps(self.raw_heatmaps(files), self.config)

    def cap_score(self, maps):
        """Full-size heat maps -> one score per cap = the worst spot inside the cap."""
        return (maps * self.cap_mask).max(axis=(1, 2))

    def score_files(self, files):
        return cap_distances(self.raw_heatmaps(files), self.config)

    def check_caps(self, files, threshold):
        """Verdicts 'OK'/'NOK' at a given threshold distance, scores, heat maps."""
        maps = self.heatmaps(files)
        scores = self.cap_score(maps)
        return np.where(scores > threshold, 'NOK', 'OK'), scores, maps

    # --- model file ---
    def save(self, path, **extra):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': self.config, 'bank': self.bank.float().cpu(), **extra}, path)

    @classmethod
    def load(cls, path):
        """Returns (model, the full saved dict)."""
        state = torch.load(path, map_location='cpu')
        return cls(state['config'], state['bank']), state


def nearest_distance(tiles, bank):
    """tiles [N, T, C], bank [B, C] -> each tile's distance to its nearest bank tile [N, T].

    |t - b|^2 = |t|^2 - 2 t.b + |b|^2: the t.b product and |b|^2 run in the network's precision (16-bit on the GPU),
    |t|^2 and the square root in 32-bit.
    """
    cross_min = (bank.float().pow(2).sum(1).to(bank.dtype) - 2 * tiles @ bank.T).min(dim=-1).values
    return (cross_min.float() + tiles.float().pow(2).sum(-1)).clamp_min(0).sqrt()


# --- working on stored raw heat maps (no bank or GPU needed) ---
def cap_mask(config):
    """Circle covering the cap; spots outside it (dark background, dust) are ignored."""
    yy, xx = np.mgrid[:config['img_size'], :config['img_size']] / config['img_size'] - 0.5
    return (xx ** 2 + yy ** 2) <= config['cap_radius'] ** 2


@torch.no_grad()
def full_heatmaps(raw, config):
    """Raw heat maps [N, h, w] -> full-size, smoothed heat maps [N, img_size, img_size]."""
    m = F.interpolate(torch.as_tensor(raw)[:, None].float(), size=config['img_size'], mode='bilinear', align_corners=False)
    m = torchvision.transforms.functional.gaussian_blur(m, config['blur_kernel'], config['blur_sigma'])
    return m[:, 0].numpy()


def cap_distances(raw, config, batch_size=32):
    """Raw heat maps -> one distance per cap: the worst spot inside the cap on the full-size heat map."""
    mask = cap_mask(config)
    return np.concatenate([(full_heatmaps(raw[i:i + batch_size], config) * mask).max(axis=(1, 2))
                           for i in range(0, len(raw), batch_size)])


@torch.no_grad()
def select_coreset(fingerprints, ratio, proj_dim=128):
    """Greedy k-center: repeatedly pick the fingerprint farthest from everything picked so far."""
    n_keep = max(1, int(len(fingerprints) * ratio))
    small = fingerprints @ torch.randn(fingerprints.shape[1], proj_dim, device=fingerprints.device) / proj_dim ** 0.5
    picked = [int(torch.randint(len(small), (1,)))]
    dist_to_picked = torch.cdist(small, small[picked]).squeeze(1)
    for _ in range(n_keep - 1):
        i = int(torch.argmax(dist_to_picked))
        picked.append(i)
        dist_to_picked = torch.minimum(dist_to_picked, torch.cdist(small, small[i:i + 1]).squeeze(1))
    return fingerprints[picked]
