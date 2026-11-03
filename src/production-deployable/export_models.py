"""Export the two fixed ONNX files of the bundle (run at the office: needs PyTorch and CUDA).

  features.onnx  the line's image -> tile fingerprints [N, C, 81, 81], 32-bit, so it runs on any CPU (build_model.py)
  template.onnx  the finished line model, made exactly like src/export/export_onnx.py, with an empty slot that
                 build_model.py fills: the bank and what the search needs from it, the threshold and the score scale
Both take the line's image at any size and prepare it with the same from_line() (edge refilled, resized to img_size),
so the bank and the line describe tiles alike.
package.py calls export(); to run it alone:  python src/production-deployable/export_models.py <output folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path[:0] = [str(SRC / 'common'), str(SRC / 'export')]
from patchcore import DEFAULT_CONFIG, DEV, MEAN, STD, PatchCore, combine_layers, make_network  # noqa: E402
from export_onnx import LINE_MARGIN, LINE_SIZE, METADATA, OPSET, OUTPUTS, CapScorer, from_line  # noqa: E402

SETTINGS = HERE / 'settings.json'
SLOT = ['bank', 'recipe', 'short_bank', 'short_norm', 'threshold', 'scale']   # filled in by build_model.py


def load_settings():
    settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
    if settings['line_margin'] != LINE_MARGIN:
        raise ValueError(f'settings.json line_margin differs from export_onnx.py ({LINE_MARGIN})')
    if settings['line_size'] != LINE_SIZE:
        raise ValueError(f'settings.json line_size differs from export_onnx.py ({LINE_SIZE})')
    return settings


def model_config(settings):
    """PatchCore's settings for a line model: the defaults, with what settings.json sets."""
    return {**DEFAULT_CONFIG, **{k: settings[k] for k in ('img_size', 'cap_radius', 'coreset_ratio', 'search_dims',
                                                           'seed')}}


class FeatureNet(torch.nn.Module):
    """The line's image [N, 3, H, W], 0-1 -> fingerprints [N, C, h, w]: PatchCore.describe_tiles, in 32-bit."""

    def __init__(self, config):
        super().__init__()
        self.img_size = config['img_size']
        self.network = make_network(config)
        self.register_buffer('mean', MEAN.cpu())
        self.register_buffer('std', STD.cpu())

    def forward(self, image):
        return combine_layers(self.network(from_line(image, self.img_size, self.mean, self.std)).values())


def export_features(config, settings, path):
    example = torch.rand(1, 3, settings['line_size'], settings['line_size'])
    with torch.no_grad():
        torch.onnx.export(FeatureNet(config).eval(), (example,), str(path), dynamo=False, opset_version=OPSET,
                          input_names=['input'], output_names=['features'],
                          dynamic_axes={'input': {0: 'N', 2: 'H', 3: 'W'}, 'features': {0: 'N'}})


def export_template(config, settings, path):
    """CapScorer exported around a stand-in bank, which is then emptied. Constant folding is off so the slot stays
    as named values (folding would bake e.g. short_bank.T into a new unnamed one)."""
    model = PatchCore(config)
    channels = model.describe_tiles(torch.zeros(1, 3, 64, 64, device=DEV)).shape[1]
    torch.manual_seed(0)
    model.set_bank(torch.randn(4 * config['search_dims'], channels))
    example = torch.rand(1, 3, settings['line_size'], settings['line_size'], device=DEV)
    with torch.no_grad():
        torch.onnx.export(CapScorer(model, settings['threshold']).eval(), (example,), str(path), dynamo=False,
                          opset_version=OPSET, input_names=['input'], output_names=OUTPUTS, do_constant_folding=False,
                          dynamic_axes={'input': {0: 'N', 2: 'H', 3: 'W'}, **{o: {0: 'N'} for o in OUTPUTS}})

    m = onnx.load(str(path))
    found = {t.name: t for t in m.graph.initializer}
    missing = [name for name in SLOT if name not in found]
    if missing:
        raise RuntimeError(f'template.onnx has no stored value named {missing}')
    for name in SLOT:   # empty the slot: one row of zeros where the bank goes, zero threshold
        value = numpy_helper.to_array(found[name])
        value = np.zeros(value.shape if name == 'recipe' else (1,) * value.ndim, value.dtype)
        found[name].CopyFrom(numpy_helper.from_array(value, name))
    del m.graph.value_info[:]   # sizes recorded for the stand-in bank; the runtime works them out again
    onnx.helper.set_model_props(m, METADATA)   # build_model.py keeps it and adds image_size
    onnx.save(m, str(path))


def export(folder):
    """Writes features.onnx and template.onnx to `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    config = model_config(settings)
    export_features(config, settings, folder / 'features.onnx')
    export_template(config, settings, folder / 'template.onnx')
    for name in ('features.onnx', 'template.onnx'):
        print(f'exported:  {name} ({(folder / name).stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    export(sys.argv[1] if len(sys.argv) > 1 else HERE / 'models')
