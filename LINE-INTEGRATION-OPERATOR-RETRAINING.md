# Line Integration: Operator Retraining for IMD Vista

A retraining solution (MLOps) used by the operator of the vision system.

## Approach

The model is trained on good caps only. Defects are not learned as a class. They are detected as deviation from the golden reference. This is a one-class (cold-start) setup.

## Operator Sequence

### Prerequisite: The Jägermeister line is running with at least 100 images

### Step 1: The Operator selects 10-50 good images from the line's history and initiates training

The System already supports this.

### Step 2: The System trains a new model in seconds and saves it to disk

New: the System needs a place for the base network and the script that builds the image bank, plus the libraries they need (PyTorch). The result is saved as one ONNX file per design.

### Step 3: The Operator picks out the just trained model from a list

The list must show the new ONNX files next to the existing YOLO models.

### Step 4: The System starts inferencing every new image on the line with a default threshold

The System already supports this. The ONNX model returns one score per image; a score above the threshold means NOK, otherwise OK.

### Step 5: The Operator adjusts the threshold if needed to set how intense a defect is

New: a threshold per design that the Operator can change, saved next to the model.


### What needs to be added to the System

1. Libraries: torch (runs the network on the GPU), torchvision (provides the base network), numpy (array maths), pillow (reads the images), onnx (exports the model to .onnx)

```
operator-retraining-model/
├── build_bank.py                       2. the script: good images → bank (.pt) → model (.onnx)
├── wide_resnet50_2-95faca4d.pth           the base network it uses (138 MB, so no internet download)
└── banks/                              3. one bank per design
    ├── jagermeister_v1.pt                 the bank, kept so the model can be exported again
    ├── jagermeister_v1.onnx               network + bank + scoring: what runs on the line
    └── thresholds.json                 4. one threshold per design, e.g. {"jagermeister": 1.87}
```
