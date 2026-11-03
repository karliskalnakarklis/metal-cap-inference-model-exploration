"""Turn one design's bank into a single ONNX file: frozen network + bank + scoring, what runs on the line.

Reads src/banks/<design>_v1.pt, writes src/banks/<design>_v1.onnx next to it, then checks that the ONNX file gives
the same scores as PatchCore on a few validation caps. Inputs and outputs follow IMD Vista's Neuron2 Anomaly step
(branch SOFTV-7903), which reads the outputs by position:
  input    input        float32 [N, 3, H, W], RGB, 0-1 (resized to the bank's img_size inside; the line sends 640 with
                        a 5 px black border, refilled inside from the pixels next to it)
  outputs  pred_score   float32 [N]             distance / threshold * 0.5, capped to 0-1: 0.5 = the threshold
           pred_label   int64 [N]               1 = NOK (distance above the threshold), 0 = OK
           anomaly_map  float32 [N, 1, 81, 81]  each tile's distance on the same scale, 0 outside the cap
           pred_mask    uint8 [N, 1, 81, 81]    1 where anomaly_map is above 0.5
The line shows pred_score * 100, so a tolerance of 50 on it is the threshold from thresholds.json (one per design).
The threshold is also in the metadata, so the distance is pred_score * 2 * threshold (below the cap of 1).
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
OUTPUTS = ['pred_score', 'pred_label', 'anomaly_map', 'pred_mask']   # this order: the line reads them by position
LINE_SIZE = 640     # image size the line sends (Neuron2ModelSize), stored as image_size
LINE_MARGIN = 5     # black border the line puts around every image (Neuron2RuntimeWorkspace.MARGIN)
# what V5 reads from every model (Neuron2MetaData): version 3.0 or higher makes it a PatchCore model, fed through the
# input named 'input'; V5 knows no 'patchcore' type, so type only shows in its log
METADATA = {'batch_size': '1', 'type': 'patchcore', 'version': '3.0', 'creator': 'metal-cap-inference-model-exploration'}


def from_line(image, img_size, mean, std):
    """The line's image [N, 3, H, W], 0-1 -> the network's input [N, 3, img_size, img_size].

    The line blacks out the outer LINE_MARGIN px, which the bank never saw (AUROC 0.87 -> 0.65 on jagermeister):
    they are refilled from the nearest pixels inside.
    """
    m = LINE_MARGIN
    image = F.pad(image[:, :, m:-m, m:-m], [m] * 4, mode='replicate')
    x = F.interpolate(image, size=img_size, mode='bilinear', align_corners=False)
    return (x - mean) / std


class CapScorer(torch.nn.Module):
    """PatchCore's check of a cap as one network: raw image in, score, verdict and heat map out."""

    def __init__(self, model, threshold):
        super().__init__()
        c = model.config
        self.model = model   # describe_tiles runs model.network, registered below so it is exported
        self.network = model.network
        self.img_size, self.blur_pad = c['img_size'], c['blur_kernel'] // 2
        # stored values (not constants), so the line's build_model.py can swap them like the bank
        self.register_buffer('threshold', torch.tensor(threshold, dtype=torch.float32, device=DEV))
        self.register_buffer('scale', torch.tensor(0.5 / threshold, dtype=torch.float32, device=DEV))   # threshold -> 0.5
        self.register_buffer('mean', MEAN)
        self.register_buffer('std', STD)
        self.register_buffer('bank', model.bank)
        self.register_buffer('recipe', model.short[0])
        self.register_buffer('short_bank', model.short[1])
        self.register_buffer('short_norm', model.short[2])
        self.register_buffer('mask', torch.from_numpy(cap_mask(c)).float().to(DEV))
        grid = model.describe_tiles(torch.zeros(1, 3, c['img_size'], c['img_size'], device=DEV)).shape[-1]
        self.register_buffer('tile_mask', torch.from_numpy(cap_mask({**c, 'img_size': grid})).float().to(DEV))
        # torchvision's gaussian_blur builds its kernel from the input's shape, which ONNX cannot export: build it once
        k = [c['blur_kernel']] * 2
        self.register_buffer('blur', _get_gaussian_kernel2d(k, [c['blur_sigma']] * 2, torch.float32, DEV)[None, None])

    def forward(self, image):
        fp = self.model.describe_tiles(from_line(image, self.img_size, self.mean, self.std))
        N, C, H, W = fp.shape
        tiles = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
        heatmap = nearest_distance_short(tiles, self.bank, self.recipe, self.short_bank, self.short_norm).view(N, H, W)
        # same as patchcore.full_heatmaps + cap_score
        m = F.interpolate(heatmap[:, None], size=self.img_size, mode='bilinear', align_corners=False)
        m = F.conv2d(F.pad(m, [self.blur_pad] * 4, mode='reflect'), self.blur)   # = gaussian_blur in full_heatmaps
        distance = (m[:, 0] * self.mask).amax(dim=(1, 2))
        anomaly_map = (heatmap[:, None] * self.tile_mask * self.scale).clamp(0, 1)
        return ((distance * self.scale).clamp(0, 1), (distance > self.threshold).long(), anomaly_map,
                (anomaly_map > 0.5).to(torch.uint8))


def as_line_images(files, size, margin=0):
    """Image files -> float32 [N, 3, size, size], 0-1, with a black border of `margin` px like the line adds."""
    images = (np.stack([load_image(f, size) for f in files]).transpose(0, 3, 1, 2) / 255).astype(np.float32)
    if margin:
        border = np.ones((size, size), bool)
        border[margin:-margin, margin:-margin] = False
        images[:, :, border] = 0
    return images


def check(onnx_path, model, design, threshold):
    """ONNX outputs vs PatchCore on a few validation caps: as PatchCore sees them, then as the line sends them.
    Scores differ slightly from PatchCore's, as the outer border is refilled inside the ONNX file."""
    import onnxruntime as ort
    ort.preload_dlls()   # use the CUDA / cuDNN libraries that come with torch
    session = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    folder = SRC / 'training-data' / design / 'validation'
    files = (list_images(folder / 'OK')[:NUM_CHECK // 2]
             + [f for d in sorted((folder / 'NOK').iterdir()) if d.is_dir() for f in list_images(d)][:NUM_CHECK // 2])
    if not files:
        print(f'check:     skipped, no validation caps in {folder.relative_to(SRC)}')
        return
    names = [i.name for i in session.get_inputs()], [o.name for o in session.get_outputs()]
    print(f'check:     input {names[0]}, outputs {names[1]}')

    expected = model.score_files(files)
    for label, images in [(f'{model.config["img_size"]} px', as_line_images(files, model.config['img_size'])),
                          (f'{LINE_SIZE} px + {LINE_MARGIN} px border (as on the line)',
                           as_line_images(files, LINE_SIZE, LINE_MARGIN))]:
        session.run(None, {'input': images[:1]})   # warm-up
        t0 = time.perf_counter()
        out = [session.run(None, {'input': images[i:i + 1]}) for i in range(len(images))]
        ms = (time.perf_counter() - t0) / len(images) * 1000
        scores, noks = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        distances = scores * 2 * threshold
        print(f'           {label}: {len(files)} caps on {session.get_providers()[0]}, {ms:.1f} ms per cap, '
              f'shapes {[(o.shape, o.dtype.name) for o in out[0]]}')
        for f, e, d, n in zip(files, expected, distances, noks):
            print(f'           {f.parent.name:>14s}/{f.name[:30]:30s} PatchCore {e:.3f}   ONNX {d:.3f} '
                  f'(line {d / threshold * 50:5.1f}) -> {"NOK" if n else "OK"}')
        print(f'           largest difference {np.abs(expected - distances).max():.4f}; '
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
                          opset_version=OPSET, input_names=['input'], output_names=OUTPUTS,
                          dynamic_axes={'input': {0: 'N', 2: 'H', 3: 'W'}, **{o: {0: 'N'} for o in OUTPUTS}})
    m = onnx.load(str(onnx_path))   # what the line reads (METADATA, image_size) + what is built in
    onnx.helper.set_model_props(m, {**METADATA, 'image_size': str(LINE_SIZE),
                                    'creation_date': state['built'], 'design': state['design'], 'bank': BANK.name,
                                    'built': state['built'], 'threshold': str(threshold)})
    onnx.save(m, str(onnx_path))
    print(f'saved:     {onnx_path.relative_to(SRC)} ({onnx_path.stat().st_size / 1e6:.0f} MB), threshold {threshold} '
          f'= line score 50')

    check(onnx_path, model, state['design'], threshold)


if __name__ == '__main__':
    main()
