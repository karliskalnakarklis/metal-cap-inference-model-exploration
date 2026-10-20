# Inference model for printed metal caps

This part of the project answers one question: **which model should run on the line to find print defects on metal caps?** The answer is PatchCore at full image size, and it works for all four designs tested.

> **Only one file from this repository goes to production: `src/banks/jagermeister_v1.onnx`.** Everything else (images, scripts, `.pt` banks, heat maps, reports) is for development only and is not used on the line.

> **Next: retraining on the machine.** For now only the ONNX file is deployed. A retraining program will be developed in `src/production-deployable/` and exported as a small self-contained bundle to `src/bundle/`, so that the line can build a new model from 10 good images itself (see `PRODUCTION-DEPLOYABLE.md`). This does not replace the current file: `jagermeister_v1.onnx` as it is now is fully valid for production.

## Deployment

- **What V5 gets.** The ONNX file, exported from this repository with `src/export/export_onnx.py` and matching the current V5 contract. V5 imports it as is.
- **Input.** The full-size, rotated cap image, exactly as V5 sends it.
- **Output.** The verdict for the cap: `good` or `bad` (`pred_label` 0 or 1 in the ONNX file, plus a score and a heat map).
- **No retraining in V5.** For the first deployment the model is not retrained on the line. A new model is built here, exported to ONNX again and re-imported.

## Summary

**The task.** Every printed cap has to be judged OK or NOK in 5–10 ms (the line runs about 1600 caps per minute), on a local machine with a graphics card. Bad caps are rare and every defect looks different, so the model may only learn from good caps. A defect is anything that looks different from them.

**What we did.**

1. Sorted the camera images of four cap designs by hand into good (`OK/`) and bad (`NOK/<defect class>/`): man-blob, bear-detailed, text-custom-font and jagermeister.
2. Built one process for all designs (`src/common/`): split the caps, build a memory bank of good tiles, compute a heat map for every validation cap, and pick a threshold. Only good caps go into the bank; bad caps are used for validation only.
3. Measured each design's AUROC (how well the score separates good from bad, 1.0 = perfect) and the time per cap.
4. Tested what can be changed for speed: the image size and the number of good images in the bank.

**What we found.**

- **PatchCore works for every design.** AUROC is between 0.81 and 0.91 on all four designs, with no defect examples in the bank and no training.
- **The image must stay at full size (641 px).** Halving it makes inference about 3× faster, but it blurs away small details. On the simple designs (text, man-blob) the loss is negligible; on the intricate ones it is large (bear 0.81 → 0.71, jagermeister 0.87 → 0.70). Since the real designs are intricate, full size is kept for all of them.
- **The caps must be rotated upright first.** On jagermeister, rotated caps give AUROC 0.85–0.90. Unrotated caps stay at 0.50–0.60 (no better than chance), even when the bank holds each good cap turned every 5° (see `ROTATED-VS-NOT-ROTATED.md`).
- **A few good caps are already enough.** 5 good images already give a usable bank; 40 help most on the intricate bear.
- **Speed is close to the target.** About 8–12 ms per cap at full size on the GPU, not counting reading the image from disk.
- **Some errors are label errors.** Several caps the model "got wrong" turned out to be sorted into the wrong OK/NOK folder by hand, so the true AUROC is likely somewhat higher than measured.

## Performance

The example here is the text-custom-font cap.

### **~8.5 ms per cap · AUROC 0.90**

| Step | What happens | Time (one cap at a time) |
|---|---|---|
| 1. Describe the tiles | The network cuts the cap into 6,561 tiles and turns each into 1,536 numbers (GPU). | ~6 ms |
| 2. Search | Each of the 6,561 tiles is compared with the 13,122 good tiles in the bank to find the closest one (GPU). | ~2.5 ms |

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
