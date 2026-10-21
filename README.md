# Finding print defects on metal caps with PatchCore: from exploration to retraining on the line

## Abstract

Every printed metal cap has to be judged good or bad in 5–10 ms, and bad caps are rare and all different, so the model may only learn from good caps. We compared approaches on four cap designs and chose **PatchCore**: a frozen image network describes small tiles of the cap, a memory bank keeps the tiles of good caps, and a cap is bad when one of its tiles is far from every good tile. It reaches AUROC 0.81–0.91 on all four designs in about 10 ms per cap; on jagermeister it rejects 63% of the bad caps, against 0.4% for the classic V5 program, while passing all good caps. The jagermeister model runs in IMD Vista V5 as one ONNX file. The line can now also build its own model: the operator teaches good caps, V5 starts a self-contained Python program, and a new ONNX model appears in V5's model list in about 5 seconds.

## 1. Problem

- The line runs about 1600 caps per minute, so one cap has 5–10 ms, on a local PC with a graphics card.
- Bad caps are rare and every defect looks different: the model learns from good caps only, and a defect is anything that does not look like them.
- Camera images of four designs (man-blob, bear-detailed, text-custom-font, jagermeister) were sorted by hand into good (`OK/`) and bad (`NOK/<defect class>/`). Bad caps are used only to measure.

## 2. Preprocessing in V5

PatchCore needs every cap in the same position, so V5 prepares the image in four steps before the model runs. The whole program has five steps:

| # | V5 step | What it does |
|---|---|---|
| 1 | `GRAYSCALE` | Gray image, to find the cap and the print |
| 2 | `CIRCLE_FINDER` | Finds the cap |
| 3 | `CIRCULAR_PATTERN_MATCHER` | Finds the print's angle |
| 4 | `ROTATE` | Turns the cap upright |
| 5 | Neuron step with the PatchCore model | Good or bad, a score and a heat map |

The images in this project are the output of step 4.

## 3. Method

One process for all designs, in `src/common/` (paths in this repository start at `C:\metal-cap-inference-model-exploration\`):

1. **Split** the caps into train and validation (`split_data.py`).
2. **Build the bank** (`build_bank.py`): a frozen `wide_resnet50_2` cuts each good cap into 81 × 81 tiles of 1,536 numbers; the most representative 5% of all tiles are kept.
3. **Score** each validation cap: every tile's distance to its closest good tile gives a heat map; the cap's score is its worst spot inside the cap.
4. **Measure** AUROC (1.0 = perfect separation of good and bad) and the time per cap; pick the OK/NOK threshold.

## 4. Results

**PatchCore works for every design, at full image size.** Halving the image is about 3× faster but blurs away small details, which costs a lot on the intricate designs:

| Cap | 641 px (used) | ~320 px |
|---|---|---|
| text-custom-font | 7.9 ms · AUROC 0.899 | 3.2 ms · AUROC 0.889 |
| man-blob | 13.4 ms · AUROC 0.913 | 3.7 ms · AUROC 0.909 |
| bear-detailed | 8.2 ms · AUROC 0.810 | 3.3 ms · AUROC 0.709 |
| jagermeister | 11.7 ms · AUROC 0.871 | 4.4 ms · AUROC 0.703 |
| **Average** | **10.3 ms · AUROC 0.873** | **3.7 ms · AUROC 0.803** |

**Few good caps are enough.** Average AUROC over the four designs is 0.856 with 5 good caps in the bank, 0.870 with 10 and 0.867 with 40.

**PatchCore against the classic V5 program** on jagermeister (`CLASSIC-VS-PATCHCORE.md`):

| | Good caps passed | Bad caps rejected | Steps in V5 |
|---|---|---|---|
| Classic V5 program | 11/11 | 1/224 (0.4%) | 15, with hand-set tolerances |
| **PatchCore (36 good caps)** | **11/11** | **141/224 (63%)** | 5 (section 2) |

Several caps the model "got wrong" were sorted into the wrong folder by hand, so the true AUROC is likely somewhat higher.

## 5. Deployment

There are two ways to get a model into V5. Both give the same kind of ONNX file, and V5 runs both the same way.

### 5.1 Manual: export the ONNX file and place it in V5

This is the way the jagermeister model is deployed, and it is fully valid for production. `src/export/export_onnx.py` turns the bank into one ONNX file, `src/banks/jagermeister_v1.onnx`, which is copied by hand to `D:\projects\imdvista-v5\config\Karl-Config\neuron\jagermeister_v1.onnx` and selected in V5.

- **Input:** the cap image after preprocessing (section 2), as V5 sends it, at any size; the model refills V5's 5 px black edge and resizes to 641 px inside.
- **Outputs:** `pred_score` (0.5 at the threshold, shown by V5 as 50), `pred_label` (1 = bad), `anomaly_map` (81 × 81 heat map) and `pred_mask`.
- **Threshold:** 1.63, stored in the model.

### 5.2 Retraining on the line

The line builds its own model from the good caps the operator teaches, with no manual step. Nothing in it is specific to one cap design.

**The memory bank builder.** `src/production-deployable/` holds the source; `package.py` makes the memory bank builder in `src/bundle/`, a self-contained folder of 300 MB that is copied as it is to the line PC. It brings its own Python, so nothing is installed.

| In the memory bank builder | Size | What it is |
|---|---|---|
| `python\` | 156 MB | Python 3.12.10 with numpy, onnxruntime (CPU), onnx and Pillow; no PyTorch |
| `features.onnx` | 95 MB | The frozen network that describes the tiles |
| `template.onnx` | 50 MB | The finished model with an empty slot for the bank and the threshold |
| `build_model.py` | < 0.1 MB | Reads the images, builds the bank, writes the ONNX file |
| `settings.json` | < 0.1 MB | The fixed threshold (1.63), the image sizes and how much of the bank to keep |

**Directories on the machine:**

| What | Where |
|---|---|
| The memory bank builder (started by V5) | `D:\IMDprograms\Neuron\PatchCore\` |
| Images of the model being built (deleted on failure) | `E:\neuron\patchcore-staging\` |
| Images of the last model built (replaced on success) | `E:\neuron\patchcore\` |
| The new ONNX models (selected in V5) | `D:\projects\imdvista-v5\config\Karl-Config\neuron\` |
| RT log with the build output | `E:\debuglog\log\rtLog2.log` |

**The flow in V5.** The operator presses Teach on the Neuron2 anomaly step; the step's scaling setting must not be "never".

![How retraining on the line fits together](docs/retraining-on-the-line.svg)

**Steps 1–4: one process that has to finish.** After the last taught part, the RT backend runs one background task, step by step, and teaching is only done when the whole task has finished (about 5 s for 10 caps):

1. **Save images:** the RT backend saves the taught images to `E:\neuron\patchcore-staging\`.
2. **Start builder:** the RT backend starts the memory bank builder (`build_model.py` with its own Python) and writes its output to the RT log.
3. **Read images:** the builder reads the images and builds the memory bank.
4. **Write model:** the builder writes the new model, named after the date and time, to `D:\projects\imdvista-v5\config\Karl-Config\neuron\`.

If the task succeeds, the taught images replace `E:\neuron\patchcore\` and teaching is done. If any step fails, the new images and any partly written model are deleted and teaching fails; the previous images and models stay as they were.

**Step 5: load model.** The new model appears in the dropdown the next time the step is opened. It is not made active until the operator selects it; then the Neuron2 anomaly step loads it.
