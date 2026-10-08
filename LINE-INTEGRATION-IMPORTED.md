# Line Integration: Imported Model for IMD Vista

A ready-made model for one cap design, exported once and imported into the vision system. No retraining on the line.

## Approach

The model is trained on good caps only. Defects are not learned as a class. They are detected as deviation from the golden reference. This is a one-class (cold-start) setup.

## Deployment

Everything is baked into one ONNX file: the base network, the Jägermeister bank, the scoring and the threshold. The System feeds it an image and gets OK or NOK back. Nothing else is needed on the line apart from ONNX Runtime (`onnxruntime-gpu`).

```
                ┌─────────────────────────────── jagermeister_v1.onnx ───────────────────────────────┐
                │                                                                                    │
                │   ┌───────────────────┐     ┌─────────────────────┐     ┌──────────────────────┐   │
camera image ──►│   │      network      │ ──► │  compare with bank  │ ──► │    score > 1.63 ?    │   │──► OK / NOK
                │   │  wide_resnet50_2  │     │  11,809 good tiles  │     │  threshold built in  │   │
                │   └───────────────────┘     └─────────────────────┘     └──────────────────────┘   │
                │                                                                                    │
                └────────────────────────────────────────────────────────────────────────────────────┘
```

The file is made with `python src/export/export_onnx.py jagermeister_v1.pt`, with the threshold taken from `src/export/thresholds.json`; a new threshold means exporting again.

## Assumptions

1. Libraries: ONNX Runtime with GPU support (`onnxruntime-gpu`, built for the line machine's CUDA version).
2. Input: `image`, float32 `[N, 3, H, W]`, RGB, 0–1, not yet normalised (641 × 641 px; other sizes are resized inside the model).
3. Output: `nok`, int64 `[N]`, 1 = NOK, 0 = OK.
