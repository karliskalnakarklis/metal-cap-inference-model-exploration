"""Turn one design's bank into a single ONNX file: frozen network + bank + scoring, what runs on the line.

Reads src/banks/<design>_v1.pt, writes src/banks/<design>_v1.onnx next to it, then checks that the ONNX file gives
the same scores as PatchCore on a few validation caps.
  input    image    float32 [N, 3, H, W], RGB, 0-1 (resized to the bank's img_size inside, if it is not that already)
  outputs  nok      int64 [N]            1 = NOK (score above the threshold), 0 = OK
           score    float32 [N]          the cap's distance: its worst spot inside the cap
           heatmap  float32 [N, 81, 81]  each tile's distance to the nearest tile in the bank
The threshold comes from thresholds.json next to this script (one per design) and is built into the file (also
readable in its metadata); changing it means exporting again.
Run:  python src/export/export_onnx.py      (set BANK below first, or pass the bank file name: jagermeister_v1.pt)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torchvision.transforms._functional_tensor import _get_gaussian_kernel2d

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / 'common'))
from patchcore import DEV, DTYPE, MEAN, STD, PatchCore, cap_mask, list_images, load_image, nearest_distance_short  # noqa: E402

BANK = SRC / 'banks' / (sys.argv[1] if len(sys.argv) > 1 else 'jagermeister_v1.pt')
THRESHOLDS = Path(__file__).resolve().parent / 'thresholds.json'   # {"<design>": threshold distance}
NUM_CHECK = 8   # validation caps to compare ONNX against PatchCore on
OPSET = 17


class CapScorer(torch.nn.Module):
    """PatchCore's check of a cap as one network: raw image in, verdict, score and raw heat map out."""

    def __init__(self, model, threshold):
        super().__init__()
        c = model.config
        self.model = model   # describe_tiles runs model.network, registered below so it is exported
        self.network = model.network
        self.img_size, self.blur_pad, self.threshold = c['img_size'], c['blur_kernel'] // 2, threshold
        self.register_buffer('mean', MEAN)
        self.register_buffer('std', STD)
        self.register_buffer('bank', model.bank)
        self.register_buffer('recipe', model.short[0])
        self.register_buffer('short_bank', model.short[1])
        self.register_buffer('short_norm', model.short[2])
        self.register_buffer('mask', torch.from_numpy(cap_mask(c)).float().to(DEV))
        # torchvision's gaussian_blur builds its kernel from the input's shape, which ONNX cannot export: build it once
        k = [c['blur_kernel']] * 2
        self.register_buffer('blur', _get_gaussian_kernel2d(k, [c['blur_sigma']] * 2, torch.float32, DEV)[None, None])

    def forward(self, image):
        x = F.interpolate(image, size=self.img_size, mode='bilinear', align_corners=False)
        fp = self.model.describe_tiles((x - self.mean) / self.std)
        N, C, H, W = fp.shape
        tiles = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
        heatmap = nearest_distance_short(tiles, self.bank, self.recipe, self.short_bank, self.short_norm).view(N, H, W)
        # same as patchcore.full_heatmaps + cap_score
        m = F.interpolate(heatmap[:, None], size=self.img_size, mode='bilinear', align_corners=False)
        m = F.conv2d(F.pad(m, [self.blur_pad] * 4, mode='reflect'), self.blur)   # = gaussian_blur in full_heatmaps
        score = (m[:, 0] * self.mask).amax(dim=(1, 2))
        return (score > self.threshold).long(), score, heatmap


def check(onnx_path, model, design, threshold):
    """ONNX verdicts and scores vs PatchCore on a few validation caps."""
    import onnxruntime as ort
    ort.preload_dlls()   # use the CUDA / cuDNN libraries that come with torch
    session = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    folder = SRC / 'training-data' / design / 'validation'
    files = (list_images(folder / 'OK')[:NUM_CHECK // 2]
             + [f for d in sorted((folder / 'NOK').iterdir()) if d.is_dir() for f in list_images(d)][:NUM_CHECK // 2])
    if not files:
        print(f'check:     skipped, no validation caps in {folder.relative_to(SRC)}')
        return

    expected = model.score_files(files)
    images = np.stack([load_image(f, model.config['img_size']) for f in files])
    images = (images.transpose(0, 3, 1, 2) / 255).astype(np.float32)
    session.run(None, {'image': images[:1]})   # warm-up
    t0 = time.perf_counter()
    out = [session.run(['nok', 'score'], {'image': images[i:i + 1]}) for i in range(len(images))]
    noks, scores = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    ms = (time.perf_counter() - t0) / len(images) * 1000
    print(f'check:     {len(files)} caps on {session.get_providers()[0]}, {ms:.1f} ms per cap')
    for f, e, s, n in zip(files, expected, scores, noks):
        print(f'           {f.parent.name:>14s}/{f.name[:30]:30s} PatchCore {e:.3f}   ONNX {s:.3f} -> {"NOK" if n else "OK"}')
    print(f'           largest difference {np.abs(expected - scores).max():.4f}; '
          f'verdicts agree with PatchCore at {threshold}: {np.array_equal(noks == 1, expected > threshold)}')


def main():
    model, state = PatchCore.load(BANK)
    onnx_path = BANK.with_suffix('.onnx')
    threshold = json.loads(THRESHOLDS.read_text(encoding='utf-8'))[state['design']]
    print(f'bank:      {BANK.name} (built {state["built"]}, {tuple(model.bank.shape)}), {str(DTYPE).split(".")[1]} on {DEV}')

    c = model.config
    example = torch.rand(1, 3, c['img_size'], c['img_size'], device=DEV)
    with torch.no_grad():
        torch.onnx.export(CapScorer(model, threshold).eval(), (example,), str(onnx_path), dynamo=False,
                          opset_version=OPSET, input_names=['image'], output_names=['nok', 'score', 'heatmap'],
                          dynamic_axes={'image': {0: 'N', 2: 'H', 3: 'W'}, 'nok': {0: 'N'}, 'score': {0: 'N'},
                                        'heatmap': {0: 'N'}})
    m = onnx.load(str(onnx_path))   # record what is built in, readable without running the model
    onnx.helper.set_model_props(m, {'design': state['design'], 'bank': BANK.name, 'built': state['built'],
                                    'threshold': str(threshold)})
    onnx.save(m, str(onnx_path))
    print(f'saved:     {onnx_path.relative_to(SRC)} ({onnx_path.stat().st_size / 1e6:.0f} MB), threshold {threshold}')

    check(onnx_path, model, state['design'], threshold)


if __name__ == '__main__':
    main()
