# PatchCore cap inspection

One process for every cap design. The code lives once in `common/`; each design only adds its own data, bank and results.

## Folder structure

```
metal-cap-inference-model-exploration/
├── README.md                             this file
├── OVERVIEW.md                           background: the task and the data
├── data/                                 the manually sorted source images (read-only for the code)
│   └── printed-metalic-caps/
│       ├── print-man-blob/
│       │   ├── OK/                       good caps
│       │   └── NOK/
│       │       └── smudge-scratch/       scratches, dark spots, blob- or line-like marks
│       ├── print-bear-detailed/
│       │   ├── OK/                       good caps
│       │   └── NOK/
│       │       └── smudge-scratch/       scratches, dark spots, blob- or line-like marks
│       └── print-text-custom-font/
│           ├── OK/                       good caps
│           └── NOK/
│               ├── smudge-scratch/       scratches, dark spots, blob- or line-like marks
│               ├── over-print/           extra print, e.g. a line printed on past where it should end
│               ├── missing-print/        part of the print faded out
│               └── distorted-stretched/  letters stretched or distorted by the print machine
└── src/                                  the code and everything it produces
    ├── common/                           the process, the same for every design
    │   ├── patchcore.py                  the method
    │   ├── split_data.py                 splits a design's caps into train/ and validation/
    │   ├── build_bank.py                 builds a design's bank
    │   └── validation/
    │       ├── infer.py                  runs a bank on the validation caps, stores the heat maps
    │       ├── validate.py               OK/NOK from the heat maps at a threshold you type (terminal)
    │       ├── visualize.py              same, as a report in the browser
    │       └── report_template.html      the page visualize.py fills in
    ├── banks/                            one bank file per design
    │   ├── man-blob_v1.pt
    │   ├── bear-detailed_v1.pt
    │   └── text-custom-font_v1.pt
    ├── training-data/                    one folder per design
    │   └── man-blob/
    │       ├── split.csv                 which cap went where
    │       ├── train/OK/                 good caps: build the bank
    │       └── validation/               good + bad caps the bank never sees: OK/ and NOK/<defect class>/
    └── inferenced-results/               one folder per design
        ├── man-blob/
        │   ├── heatmaps.json             the raw heat map of every validation cap (the only inference output)
        │   ├── img/                      each cap's image and heat map picture (visualize.py)
        │   └── report.html               the list view in the browser (visualize.py)
        ├── bear-detailed/                same, for the bear
        └── text-custom-font/             same, for the text cap
```

Each `report.html` has a switch at the top to the other designs' reports.

## How to run

Set the design at the top of each script first: `DESIGN = 'man-blob'`, plus the bank file name in `build_bank.py` (`BANK_PATH`) and `infer.py` (`ACTIVE_BANK`). From the repo root, with `.venv` active:

```
python src/common/split_data.py                 # 1. split the caps into training-data/<design>/
python src/common/build_bank.py                 # 2. build banks/<design>_v1.pt (~10 min)
python src/common/validation/infer.py           # 3. store the heat maps (~1 min, GPU)
python src/common/validation/validate.py 1.87   # 4. OK/NOK at threshold 1.87 (seconds, no GPU)
python src/common/validation/visualize.py 1.87  # 5. same, in the browser
```

The images in `training-data`, the bank files and `inferenced-results` are not in git. After a fresh clone, run steps 1–3 to recreate them. Leave out the threshold in steps 4–5 to be asked for it.

To add a design, e.g. the bear: set `DESIGN = 'bear-detailed'` (and a bank name like `bear-detailed_v1.pt`) and run the same steps. The source images come from `data/printed-metalic-caps/print-<design>`. The bad caps are sorted into one folder per defect class under `NOK/`. Files are named `print-<design>-001.png` in `OK/` and `print-<design>-<defect class>-001.png` in `NOK/`, e.g. `print-text-custom-font-smudge-scratch-001.png`. `split_data.py` copies every class into `validation/NOK/<defect class>/`, and the reports show NOK caps correct per class.

## What each step does

1. **Split (`split_data.py`)**: copies the design's caps from the repo's main `data` folder (left untouched) into `train/` (good caps only) and `validation/` (good and bad caps the bank never sees).
2. **Build the bank (`build_bank.py`)**: only good caps are used, and no weights are trained.
   - **2.1** PatchCore cuts every `train/` cap into tiles and describes every tile. The most representative 5% of tile descriptions (`CORESET_RATIO`) are kept as the **memory bank**: what good looks like.
   - **2.2** The bank and the settings it was built with are saved in `banks/`. There is no threshold in it.
3. **Heat maps (`infer.py`)**: each validation cap is cut into an 81 × 81 grid of tiles, and each tile gets its **distance** to the closest tile in the bank. That grid is the cap's **heat map**: where it looks unusual. The heat maps are stored in `inferenced-results/<design>/heatmaps.json` and nothing is decided yet. This is the only step after the build that needs the bank.
4. **Decide (`validate.py`, `visualize.py`)**:
   - **4.1 Distance per cap.** A cap's distance is the highest value on its heat map inside the cap: its most unusual spot.
   - **4.2 Threshold.** The business choice, typed when running: any cap further than this distance is NOK.
   - **4.3 Results.** `validate.py` prints AUROC and OK and NOK caps correct at the threshold and at nearby distances. `visualize.py` opens the list view in the browser, where the threshold can be typed or slid. Click a cap to see its image and heat map.
