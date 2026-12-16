# FFT rotation as one ONNX model

```
rotation-onnx/
├── fft_graph.py            the model: FFT registration as a PyTorch module, built only from ops that run on the GPU
├── export_onnx.py          turns fft_graph.py into models/fft_rotation.onnx and adds the metadata V5 reads
└── models/
    └── fft_rotation.onnx   the output, copied to V5 (not in git: rebuild it with export_onnx.py)
```

That is all that is needed to build the model. The checks against FFTReg, the evaluation against V5's Pattern Matcher, the run on V5's ONNX Runtime 1.16 and the web app were removed after they passed; they are in git history up to commit `f8780ae`.

## What it does

Finds a cap's angle from one taught upright cap, for the V5 step that replaces the Pattern Matcher in front of Rotate. It is FFT registration (`FFTReg` in `src/rotation/exp.py`) as one fixed ONNX file with two inputs: the cap and the reference. The file is built once and is the same for every cap design; teaching only stores the reference image.

| | |
|---|---|
| File | `models/fft_rotation.onnx`, 6.3 MB, opset 17 |
| Inputs | `images` (the cap) and `reference` (the taught cap): float32 [1, 3, 320, 320], RGB 0–1, outer 5 px black, as V5 sends them |
| Output | `result`, float32 [1, 1, 3]: angle (0–360°, counter-clockwise, as the Pattern Matcher's `ANGLE`), score, score of the next best quarter turn |
| Metadata | `image_size` 320, `batch_size` 1, `type` rotation, no `version` (so V5 feeds the input named `images` and passes the output through as three raw values) |
| Ops | MatMul, Gather, ArgMax, reductions and element-wise ops; no DFT, GridSample or Resize, so every node runs on CUDA and TensorRT |

## How it works (`fft_graph.py`)

1. Both images to gray, resized to 256 px.
2. Mean removed, round window, 2-D FFT.
3. Log magnitude, high-pass, sampled on 48 radii × 512 angles over half a turn.
4. Correlation over the angle with the reference: the angle, modulo 180°.
5. The cap turned by that angle + 0, 90, 180 and 270°, each phase-correlated with the reference: the highest peak decides. FFTReg checks only + 0 and 180°; a print whose main shape repeats every 90° (MUP's rounded square) also needs + 90 and 270°.

Every step that would normally be a special op is a fixed table built once in `constants()` and stored in the model: the resize, the FFTs and the correlation over the angle are matrices (MatMul); the polar sampling and the turn are bilinear lookups (Gather).

## Build

From the repository root:

```powershell
.venv\Scripts\python.exe src\rotation-onnx\export_onnx.py
```

Then copy `src\rotation-onnx\models\fft_rotation.onnx` to `C:\IMDv5\v5\cfg\neuron\`.
