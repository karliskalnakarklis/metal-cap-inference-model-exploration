# Production deployable: retraining on the machine

## Current flow

1. A new model is built here in this repository: `src/common/build_bank.py` builds the memory bank from the good caps and `src/export/export_onnx.py` turns it into `src/banks/<design>_v1.onnx`.
2. Only that ONNX file goes to the line: it is copied to V5 (`config\Karl-Config\neuron\jagermeister_v1.onnx`), which imports it as is. This is fully valid for production.

## Next: retraining on the machine

The next step is to let the line build its own model: IMD Vista V5 saves 10 good cap images, starts one program, and gets a new `jagermeister_v1.onnx` back.

That program has two forms:

- **Source: `src/production-deployable/`.** The code we write and maintain to make the bundle: the build script, an export script that uses PyTorch to make the ONNX files, tests, and a package script. It is never copied to the machine.
- **Bundle: `src/bundle/`.** The finished, self-contained folder that the package script exports from the source when it is done. No code is written in this folder by hand. It is copied over as it is to `D:\IMDprograms\Neuron\PatchCore\` on the machine. It brings its own Python, so nothing extra is installed: no Python, no Docker, no internet (see Requirements on the machine below). Images go in, a ready-to-use ONNX file comes out.

## Directories on the machine

| What | Where |
|---|---|
| The 10 good cap images (saved by V5, read by the bundle) | `E:\neuron\patchcore\` |
| The bundle (started by V5) | `D:\IMDprograms\Neuron\PatchCore\` |
| The new ONNX file (written by the bundle, loaded by V5) | `D:\projects\imdvista-v5\config\Karl-Config\neuron\jagermeister_v1.onnx` |

## What is in the bundle

| In the bundle | What it is |
|---|---|
| `python\` | A private copy of Python that only this folder uses. Nothing gets installed on the PC. |
| `build_model.py` | The script with the steps: read images, build the bank, write the ONNX. |
| `features.onnx` | The frozen network that turns an image into numbers. It never changes. |
| `template.onnx` | The finished model with an empty slot where the bank goes. |
| `settings.json` | Image size, how much of the bank to keep, and the threshold rule. |

## Requirements on the machine

- **Microsoft Visual C++ Redistributable (x64, 2015–2022).** A standard Windows component that the bundled Python and onnxruntime need to run. It is not part of the bundle. V5 already runs ONNX Runtime on the line PC for inference, which needs the same component, so it is expected to be there already; running the bundle once on the target PC confirms it.

Python itself does not need to be installed: the bundle carries its own copy, which runs from its folder without an installer, PATH or registry entries.

## Changes needed in V5

V5 already has the trigger: `TeachNeuron2Anomaly` (`RT/src/main/java/ch/imd/imdvista/v5/rt/test/steps/neuron2anomaly/TeachNeuron2Anomaly.java`) saves each taught part as a PNG and, once all parts are taught, starts an external Python training process. It needs a few small edits to start the bundle instead:

- **Command.** It now runs `python D:/IMDprograms/Neuron/PatchCore/train.py --datapath <images>`, which needs Python installed on the PC. It should run the bundle's own Python instead: `D:\IMDprograms\Neuron\PatchCore\python\python.exe D:\IMDprograms\Neuron\PatchCore\build_model.py`, with the image folder and the ONNX output path as arguments.
- **Result.** The process output is redirected but never read, so the result of the build is lost, and a process that prints a lot can block. V5 should read the output and the exit code.
- **Loading the new model.** `onTeachDone()` is called before the build has finished. After a successful build V5 has to load the new ONNX file; on failure it keeps the old one.
