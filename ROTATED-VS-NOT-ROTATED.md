# Rotated vs not-rotated caps (jagermeister)

## Hypothesis

The jagermeister results in `INFERENCE-MODEL.md` use `ROTATED/` images: a rotator tool turns every cap upright before inference. The idea was that the rotator is not needed. If the bank holds each good cap turned to every angle, a cap at any angle should find its match. The operator still picks the same 5, 10 or 36 good caps; only the number of images the bank is built from grows. The raw camera frames (640 × 480, `NOT-ROTATED/`) are used at their own size.

## Result

AUROC (time per cap · time to build the bank):

| | Images per cap in the bank | 5 good caps | 10 good caps | 36 good caps |
|---|---|---|---|---|
| **A.** Rotated | ×1 | **0.853** (8.3 ms · 1 s) | **0.897** (8.4 ms · 3 s) | **0.884** (10.0 ms · 26 s) |
| **B.** Random rotations | ×1 | 0.532 (6.0 ms · 1 s) | 0.559 (6.1 ms · 1 s) | 0.601 (7.0 ms · 3 s) |
| **C.** Random rotations, duplicated every 15° | ×24 | 0.511 (8.2 ms · 11 s) | 0.495 (11.3 ms · 41 s) | 0.593 (24.3 ms · 5.4 min) |
| **D.** Random rotations, duplicated every 5° | ×72 | 0.509 (ms pending · 62 s) | 0.529 (ms pending · 3.7 min) | running (≈40 min) |

### Rotated caps reach their best AUROC with as few as 5–10 good caps, while random rotations stay far below however many are added: PatchCore ignores where a tile is, so once the bank holds every piece of the print at every angle, a scratch or smudge looks like some rotated part of the print and scores as low as a good cap.
