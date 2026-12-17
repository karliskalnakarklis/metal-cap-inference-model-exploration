# FFT rotation on alu cans

Every can of a dataset, OK and NOK, is turned to one reference can with the FFT rotation model `fft_rotation.onnx`.

```
alu-cans/
├── align.py               turns every can of each dataset and writes results/
├── preprocessing.py       saves the FFT's input for every NOK can, into results/<dataset>/preprocessing/
├── viewer.py              web server for the two pages below
├── index.html             per dataset: the reference and every can turned to it, OK or NOK
├── preprocessing.html     per dataset: each NOK can's FFT input next to the turned can
├── fft_rotation.onnx      the FFT rotation model, a copy of ../models/fft_rotation.onnx
├── data/                  the can images, one folder per dataset (0003, 0010, 0014, 0016, 0017, 0018, 0023)
│   └── <dataset>/<can>/   OK/ and NOK/ with the .bmp images, a .txt with the can's shape, size and coating,
│                          and two photos of the can (.jpg). 0003 has good/ and bad/ directly instead.
└── results/               written by align.py and preprocessing.py, read by viewer.py
    ├── datasets.json      the datasets in align.py, for the viewer's list
    └── <dataset>/
        ├── alignment.json the reference, and each can's angle and score
        ├── reference.jpg  the reference can
        ├── ok/  nok/      each can, turned to the reference
        └── preprocessing/ written by preprocessing.py
```

0017 is not in align.py's datasets yet.

## fft_rotation.onnx

| | Name | Type and shape | What it is |
|---|---|---|---|
| Input | `images` | float32 [1, 3, 320, 320] | the can, values 0–1, outer 5 px black |
| Input | `reference` | float32 [1, 3, 320, 320] | the reference can, prepared the same way |
| Output | `result` | float32 [1, 1, 3] | angle of `images` against `reference` in deg (0–360, counter-clockwise), score of that angle, score of the next best quarter turn |

align.py prepares both inputs the same way: the 1500 px crop around the can, minus the average can (divided by it for 0023), its rings removed, the median across the ring at each angle, only the dataset's ring kept, scaled to 320 px, gray in all 3 channels. The can is then turned back by the angle (clockwise) to match the reference.

## Requirements

A CUDA GPU and Python 3.12 with these packages (the versions it runs with):

| Package | Version |
|---|---|
| torch | 2.6.0, CUDA 12.4 build |
| onnxruntime-gpu | 1.22.0 |
| pillow | 12.3.0 |
| numpy | 2.5.2 |

```powershell
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

```powershell
pip install onnxruntime-gpu==1.22.0 pillow==12.3.0 numpy==2.5.2
```

`viewer.py` alone needs only Python, no packages and no GPU.

## Run

```powershell
python align.py
```

```powershell
python viewer.py
```

Then open http://127.0.0.1:8771, or http://127.0.0.1:8771/preprocessing.html. `python align.py 0010` runs one dataset.
