# Inference model for printed metal caps

This part of the project answers one question: **which model should run on the line to find print defects on metal caps?** The answer is PatchCore at full image size, and it works for all four designs tested.

## Summary

**The task.** Every printed cap has to be judged OK or NOK in 5–10 ms (the line runs about 1600 caps per minute), on a local machine with a graphics card. Bad caps are rare and every defect looks different, so the model may only learn from good caps. A defect is anything that looks different from them (see `LINE-INTEGRATION-IMPORTED.md` and `LINE-INTEGRATION-OPERATOR-RETRAINING.md`).

**What we did.**

1. Sorted the camera images of four cap designs by hand into good (`OK/`) and bad (`NOK/<defect class>/`): man-blob, bear-detailed, text-custom-font and jagermeister.
2. Built one process for all designs (`src/common/`): split the caps, build a memory bank of good tiles, compute a heat map for every validation cap, and pick a threshold. Only good caps go into the bank; bad caps are used for validation only.
3. Measured each design's AUROC (how well the score separates good from bad, 1.0 = perfect) and the time per cap.
4. Tested what can be changed for speed: the image size and the number of good images in the bank.

**What we found.**

- **PatchCore works for every design.** AUROC is between 0.81 and 0.91 on all four designs, with no defect examples in the bank and no training.
- **The image must stay at full size (641 px).** Halving it makes inference about 3× faster, but it blurs away small details. On the simple designs (text, man-blob) the loss is negligible; on the intricate ones it is large (bear 0.81 → 0.71, jagermeister 0.87 → 0.70). Since the real designs are intricate, full size is kept for all of them.
- **A few good caps are already enough.** 5 good images already give a usable bank; 40 help most on the intricate bear.
- **Speed is close to the target.** About 8–12 ms per cap at full size on the GPU, not counting reading the image from disk.
- **Some errors are label errors.** Several caps the model "got wrong" turned out to be sorted into the wrong OK/NOK folder by hand, so the true AUROC is likely somewhat higher than measured.

**Where things live.**

- `data/printed-metalic-caps/print-<design>/` — the hand-sorted source images.
- `src/common/` — the process, the same for every design.
- `src/banks/<design>_v1.pt` — one bank per design.
- `src/training-data/<design>/` — the train/validation split.
- `src/inferenced-results/<design>/` — the heat maps and `report.html` (with a switch to the other designs' reports).

## What each step does

```
┌────────────────┐    ┌────────────────┐    ┌────────────────┐    ┌────────────────┐
│ 1. Split       │    │ 2. Build bank  │    │ 3. Heat maps   │    │ 4. Decide      │
│                │───►│                │───►│                │───►│                │
│ train: good    │    │ good caps only │    │ distance of    │    │ max distance   │
│ validation:    │    │ → tiles of     │    │ each tile to   │    │ > threshold?   │
│ good + bad     │    │   "good"       │    │ nearest good   │    │ → NOK          │
└────────────────┘    └────────────────┘    └────────────────┘    └────────────────┘
  split_data.py         build_bank.py         infer.py              validate.py
                                                                    visualize.py
```

1. **Split**: copy the caps into `train/` (good only) and `validation/` (good and bad, never seen by the bank).
2. **Build the bank**: cut every good cap into small tiles, describe each tile, and keep the most representative 5% as the **memory bank** of what good looks like. Nothing is trained and no threshold is stored.
3. **Heat maps**: run inference on every new cap: cut it into tiles and measure each tile's **distance** to the closest good tile in the bank. The grid of distances is the cap's heat map, stored in `heatmaps.json`.
4. **Decide**: a cap's score is its highest distance (its most unusual spot). Think of the threshold as a circle around the good tiles: if any tile falls outside the circle, the cap is **NOK**, otherwise **OK**. `validate.py` prints the results; `visualize.py` shows them in the browser with a threshold slider.

## Performance

The example here is the text-custom-font cap.

### **~8.5 ms per cap · AUROC 0.90**

| Step | What happens | Time (one cap at a time) |
|---|---|---|
| 1. Read the image | The image is loaded from disk and prepared for the network (CPU). Not counted in the total: on the line the camera feeds the image directly. | ~5 ms |
| 2. Describe the tiles | The network cuts the cap into 6,561 tiles and turns each into 1,536 numbers (GPU). | ~6 ms |
| 3. Search | Each of the 6,561 tiles is compared with the 13,122 good tiles in the bank to find the closest one (GPU). | ~2.5 ms |

| Setting | What it does and how it can be changed | Value now |
|---|---|---|
| Image size | Sets how finely each cap is cut into tiles; it can be lowered for speed, at the cost of missing small defects. Tested: a lower size gives a noticeably worse AUROC, so it stays at full size. | 641 × 641 px → 81 × 81 = 6,561 tiles per cap |
| Number of good images | Sets which good caps the bank is built from; more can be added to cover more normal variation, at the cost of a slower search. | 40 images → 262,440 tiles |
| Share of tiles kept in the bank | Sets how many of those tiles the bank keeps; it can be lowered for speed, at the cost of gaps in the picture of "good". | 5% → 13,122 tiles |
| Network | Turns each tile into a list of numbers; it can be swapped for a smaller, faster one such as `resnet18` if that still finds the defects. | `wide_resnet50_2` (ImageNet weights, frozen) |

If more speed is ever needed, halving the image size gives the biggest drop in time (about 3× faster), at a cost in AUROC that differs per cap:

| Cap | 641 px (now) | ~320 px |
|---|---|---|
| text-custom-font | 7.9 ms · AUROC 0.899 | 3.2 ms · AUROC 0.889 |
| man-blob | 13.4 ms · AUROC 0.913 | 3.7 ms · AUROC 0.909 |
| bear-detailed | 8.2 ms · AUROC 0.810 | 3.3 ms · AUROC 0.709 |
| jagermeister | 11.7 ms · AUROC 0.871 | 4.4 ms · AUROC 0.703 |
| **Average** | **10.3 ms · AUROC 0.873** | **3.7 ms · AUROC 0.803** |

For the simple designs (text, man-blob) the AUROC change is negligible, but for the intricate bear it drops by more than 10%. That makes sense: a lower resolution blurs away small details, and on a detailed print the defects are small compared with the print around them.

The number of good images the bank is built from, at 641 px:

| Cap | 5 images | 10 images | 40 images (now) |
|---|---|---|---|
| text-custom-font | 8.3 ms · AUROC 0.898 | 8.5 ms · AUROC 0.893 | 10.1 ms · AUROC 0.899 |
| man-blob | 8.5 ms · AUROC 0.901 | 8.6 ms · AUROC 0.905 | 9.6 ms · AUROC 0.877 |
| bear-detailed | 8.3 ms · AUROC 0.773 | 8.5 ms · AUROC 0.790 | 9.8 ms · AUROC 0.822 |
| jagermeister | 9.2 ms · AUROC 0.852 | 10.5 ms · AUROC 0.892 | 11.7 ms · AUROC 0.871 |
| **Average** | **8.6 ms · AUROC 0.856** | **9.0 ms · AUROC 0.870** | **10.3 ms · AUROC 0.867** |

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
