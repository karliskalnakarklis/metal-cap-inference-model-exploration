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

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet colour statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def list_images(folder):
    """Only real image files (folders may also contain e.g. desktop.ini)."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.png', '.bmp', '.jpg'})


def load_images(files, img_size):
    """Image files -> tensor [N, 3, img_size, img_size], normalised for the network."""
    x = np.stack([np.asarray(Image.open(f).convert('RGB').resize((img_size, img_size), Image.BILINEAR)) for f in files])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD


class PatchCore:
    """Frozen backbone + one design's memory bank = the inference model for that design."""

    def __init__(self, config=None, bank=None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.bank = None if bank is None else bank.to(DEV)
        c = self.config
        self.network = getattr(torchvision.models, c['backbone'])(weights=c['weights']).eval().to(DEV)
        self._outputs = {}
        for name in c['layers']:
            getattr(self.network, name).register_forward_hook(
                lambda module, inp, out, name=name: self._outputs.__setitem__(name, out))
        self.cap_mask = cap_mask(c)

    # --- Step A: describe each tile ---
    @torch.no_grad()
    def describe_tiles(self, images):
        """images [N, 3, H, W] -> fingerprints [N, C, h, w] (one vector per tile)."""
        self.network(images.to(DEV))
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
                all_tiles = torch.empty(len(golden_files) * per_cap, tiles.shape[1], device=DEV)
            all_tiles[i * per_cap:i * per_cap + len(tiles)] = tiles
        self.bank = select_coreset(all_tiles, self.config['coreset_ratio'])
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
            dist = torch.cdist(tiles, self.bank.unsqueeze(0)).min(dim=-1).values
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
        torch.save({'config': self.config, 'bank': self.bank.cpu(), **extra}, path)

    @classmethod
    def load(cls, path):
        """Returns (model, the full saved dict)."""
        state = torch.load(path, map_location='cpu')
        return cls(state['config'], state['bank']), state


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
