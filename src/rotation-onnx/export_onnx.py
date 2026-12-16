"""Export the FFT rotation graph (fft_graph.py) as one fixed ONNX file: models/fft_rotation.onnx.

Built once, then copied to V5 (C:\\IMDv5\\v5\\cfg\\neuron\\). Nothing in it depends on a cap design: the taught cap comes
in as the second input. Metadata as V5's Neuron2MetaData reads it: image_size 320, batch_size 1, no version (so V5
feeds the input named 'images' and passes the [1, 1, 3] output through as three raw values).
usage: python export_onnx.py
"""
from datetime import date
from pathlib import Path

import onnx
import torch

from fft_graph import FFTRotation

MODEL = Path(__file__).resolve().parent / "models" / "fft_rotation.onnx"
MODEL_SIZE = 320   # V5 scales the cap crop to the model's image_size
OPSET = 17         # as the PatchCore models; ONNX Runtime 1.16 (V5) supports up to 19


def main():
    model = FFTRotation(MODEL_SIZE).eval()
    x = torch.rand(1, 3, MODEL_SIZE, MODEL_SIZE)
    MODEL.parent.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (x, x.flip(-1)), str(MODEL), opset_version=OPSET, dynamo=False,
                          input_names=["images", "reference"], output_names=["result"], do_constant_folding=True)
    m = onnx.load(str(MODEL))
    meta = {"image_size": str(MODEL_SIZE), "batch_size": "1", "type": "rotation", "creator": "rotation-onnx",
            "creation_date": date.today().isoformat(),
            "description": "FFT registration: angle of 'images' relative to 'reference' (deg, counter-clockwise), "
                           "phase-correlation score, score of the next best quarter turn"}
    for k, v in meta.items():
        m.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
    onnx.checker.check_model(m)
    onnx.save(m, str(MODEL))
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"{MODEL.name}: {MODEL.stat().st_size / 1e6:.1f} MB, opset {OPSET}, {len(m.graph.node)} nodes")
    print("ops:", ", ".join(ops))


if __name__ == "__main__":
    main()
