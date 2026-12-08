# FFT rotation as one ONNX model

Finds a cap's angle from one taught upright cap, for a V5 step that replaces the Pattern Matcher in front of Rotate. It is FFT registration (`FFTReg` in `src/rotation/exp.py`) as one fixed ONNX file with two inputs, the cap and the reference. The file is built once and is the same for every cap design; teaching only stores the reference image. Every node runs on the GPU.

## The model

| | |
|---|---|
| File | `models/fft_rotation.onnx`, 6.3 MB, opset 17 |
| Inputs | `images` (the cap) and `reference` (the taught cap): float32 [1, 3, 320, 320], RGB 0–1, outer 5 px black, as V5 sends them |
| Output | `result`, float32 [1, 1, 3]: angle (0–360°, counter-clockwise, as the Pattern Matcher's `ANGLE`), score, score of the other half turn |
| Metadata | `image_size` 320, `batch_size` 1, `type` rotation, no `version` |
| Ops | MatMul, Gemm, Gather, ArgMax, reductions and element-wise ops; no DFT, GridSample or Resize |

The steps are those of FFTReg:

1. Both images to gray at 256 px, mean removed, round window, 2-D FFT.
2. Log magnitude, sampled on 48 radii × 512 angles over half a turn.
3. Correlation over the angle with the reference: the angle, modulo 180°.
4. The cap turned by that angle + 0, 90, 180 and 270°, each phase-correlated with the reference: the highest peak decides. FFTReg checks only + 0 and 180°; a print whose main shape repeats every 90° (MUP's rounded square) also needs + 90 and 270°.

The FFTs, the resize and the correlation over the angle are fixed matrices (MatMul). The polar sampling and the turn are bilinear lookups (Gather).

## Results

NVIDIA RTX A4500, ONNX Runtime 1.22, CUDA provider:

| Check | Result |
|---|---|
| Same as FFTReg in PyTorch | 188 cases (47 caps × 4 turns): max difference 0.000° |
| On the GPU | All 27 op types on CUDA; loads with CPU fallback disabled |
| TF32 on against off | Max difference 0.000° |
| Time per call, both inputs from host memory | 2.49 ms median, 12.85 ms p99 |
| FFTReg in PyTorch | 1.00 ms median |

The 47 Jägermeister caps as the camera took them (`NOT-ROTATED/OK`), against the angle V5's Pattern Matcher gave the same cap (measured from its upright image in `ROTATED/OK`). Reference: cap 0002 from `ROTATED/OK`.

| Caps | Median difference | 95 % below | Max | Over 2° |
|---|---|---|---|---|
| 47 | 0.19° | 0.66° | 0.72° | 0 |

Score of the chosen quarter turn: 0.19 or higher. Score of the next best: 0.17 or lower.

On V5's own runtime (ONNX Runtime 1.16.1 for Java, CUDA 11.8, TensorRT 8.6), with V5's session options, the same 47 caps:

| Providers | Angles against ONNX Runtime 1.22 | Time per call | Model load |
|---|---|---|---|
| TensorRT, then CUDA (V5's default) | max difference 0.005° | 1.34 ms median | 12 s (TensorRT engine) |
| CUDA | max difference 0.005° | 2.82 ms median | 0.1 s |

## Files

| File | What it does |
|---|---|
| `caps.py` | The test caps; finds the cap in the camera frame, crops 351 px around it, prepares V5's model input |
| `fft_graph.py` | FFT registration as a PyTorch module of MatMul, Gather and element-wise ops |
| `export_onnx.py` | Writes `models/fft_rotation.onnx` |
| `runtime.py` | ONNX Runtime session on CUDA |
| `check_onnx.py` | Compares with FFTReg, checks GPU placement, TF32 and time; writes `results/check.json` |
| `evaluate.py` | The camera images against V5; writes `results/evaluation.json` |
| `v5-runtime/` | The same caps on V5's ONNX Runtime 1.16.1: `write_inputs.py` writes them as model inputs, `OrtCheck.java` runs them |
| `app/` | Web app: every cap as the camera took it, turned upright by the model, and V5's upright image; any cap can be turned by an extra angle and run again on the GPU |

## Run

From the repository root, in this order:

```powershell
.venv\Scripts\python.exe src\rotation-onnx\export_onnx.py
.venv\Scripts\python.exe src\rotation-onnx\check_onnx.py
.venv\Scripts\python.exe src\rotation-onnx\evaluate.py
.venv\Scripts\python.exe src\rotation-onnx\app\server.py
```

The app runs at http://127.0.0.1:8770. `runtime.py` imports PyTorch before ONNX Runtime: the venv has no CUDA of its own, and PyTorch brings the CUDA 12 and cuDNN 9 libraries that ONNX Runtime needs.

On V5's runtime, with the ONNX Runtime 1.16.1 jar from the Gradle cache as `$jar`:

```powershell
.venv\Scripts\python.exe src\rotation-onnx\v5-runtime\write_inputs.py
javac -cp $jar -d src\rotation-onnx\results\v5-runtime src\rotation-onnx\v5-runtime\OrtCheck.java
java -Donnxruntime.native.path=D:/IMDprograms/ONNX/v1.16.1 -cp "$jar;src\rotation-onnx\results\v5-runtime" OrtCheck src\rotation-onnx\results\v5-runtime src\rotation-onnx\models\fft_rotation.onnx trt
```
