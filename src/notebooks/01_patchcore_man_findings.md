# Finding bad caps by learning only what good caps look like

A beginner's explanation of the first experiment on the **man** cap design (`print-man-blob`).
The code is in `01_patchcore_man_sketch.ipynb` in this folder. It follows the same structure: **Part 0** holds Steps A + B as one reusable function (`describe_tiles`), **Part 1** is PatchCore (Step C `build_bank`, Step D `check_caps`), and **Part 2** is the evaluation.

---

## 1. The problem in one sentence

We want a computer to look at a photo of a printed metal cap and say **OK** or **NOK**, but we have almost no examples of bad caps when a new design starts. Bad caps are also different every time, with a new speck, smear or scratch.

## 2. The trick: don't learn "bad", learn "normal"

A normal classifier needs many examples of both classes. We turn it around:

> Show the computer only **good** caps. Anything that doesn't look like them is suspicious.

This is how a human inspector works on their first day. They are handed a few perfect caps and told "reject anything that looks different from these". They don't need a catalogue of every possible defect.

This setup is called **anomaly detection** or **one-class learning**. The good caps are called **golden** caps.

## 3. How the computer "looks" at a cap

### Step A: Chop the image into small tiles (patches)

The image is resized to 384 × 384 pixels and described as a **48 × 48 grid of small tiles** (2,304 tiles per cap). Each tile covers a little area of the cap: a bit of the face edge, a bit of the background texture, and so on.

### Step B: Describe each tile with numbers, using a pretrained network

We don't train any neural network ourselves. We borrow one called **WideResNet-50** [2] that was already trained on millions of everyday photos (ImageNet [3]). That network learned general visual building blocks such as edges, corners, textures, dots and lines.

We feed the cap image through it and take out its internal "description" of every tile. This is a list of **1,536 numbers** per tile, called a **feature vector**. You can think of it as a fingerprint of what that tile looks like.

* Two tiles that look alike have fingerprints that are **close** to each other.
* A tile with a speck on it has a fingerprint that is **far** from any clean tile.

Because the network is **frozen** (never changed), the same one can be reused for every cap design.

### Step C: Build the "memory bank" of good tiles

We take the golden caps, collect the fingerprints of all their tiles, and store them. That is the **reference bank**. It is the computer's memory of what every normal part of a good cap looks like.

Storing every tile would be large and slow, so we keep the **10% most representative** ones. The method is called *coreset selection* [4]: it picks tiles that are as different from each other as possible, so the kept 10% still covers the full variety.

**No training happens here.** It is just "run the images through the network and save the result". For 54 caps, running them through the network took **0.4 s**. Picking the representative 10% took **14 s**, which is a one-off cost per design.

### Step D: Check a new cap

For a new cap:

1. Compute the fingerprint of each of its 2,304 tiles.
2. For each tile, find the **closest** fingerprint in the memory bank and measure the distance.
   * Small distance: "I've seen something like this on a good cap."
   * Large distance: "I've never seen anything like this."
3. Paint those distances as a **heat map** over the image. This shows where the cap looks unusual.
4. The **cap score is the worst tile**. One bad spot is enough to flag the cap.

```
 new cap ──► frozen network ──► 2,304 tile fingerprints
                                         │
                                         ▼
                     compare each with the memory bank of good tiles
                                         │
                                         ▼
                  heat map (where is it odd?)  +  score (how odd is the worst spot?)
                                         │
                                         ▼
                        score > threshold ?  ──►  NOK   else  OK
```

This method is called **PatchCore** [1]. It is one of the best-known anomaly detection methods for industrial inspection. On the standard industrial benchmark, MVTec AD [5], it reaches about 99% AUROC using only good images.

Our notebook is a **simplified PatchCore**. It follows the paper's recipe (frozen WideResNet-50, `layer2` + `layer3` features, 3 × 3 neighbourhood averaging, greedy coreset, worst-patch score) but skips two small refinements: shortening the fingerprints and re-weighting the score by how dense the bank is around the match. It also uses 384 px images instead of the paper's 224 px, because our defects are small. The anomalib library [6] has a complete implementation.

## 4. Why this works

* **Good caps are very alike.** Same print, same lighting, same camera, so their tiles form a tight "cloud" of fingerprints.
* **Defects are local.** A speck changes a few tiles, and those tiles fall outside the cloud.
* **The pretrained network already "sees" texture and shape differences**, so we don't need defect examples to teach it.
* **Nearest-neighbour matching is forgiving.** A tile only needs *one* similar tile anywhere in the bank. Normal variation (slight shifts, lighting differences) is absorbed as long as the bank has seen something similar.

## 5. The threshold, or "tolerance"

The score is just a number, so we need a cut-off above which a cap is NOK.

We set it **using only good caps**. We score a separate group of 27 good caps (the *calibration* set) and put the threshold at a percentile of their scores:

* **25th percentile**: very strict. About 75% of good caps score above it and would be rejected.
* **50th**: half the good caps are rejected.
* **75th / 90th**: a more realistic range.
* **99th / max**: very tolerant. Almost every good cap passes.

A higher tolerance means fewer good caps are thrown away (**false rejects**), but more bad caps slip through (**escapes**). There is no free lunch. The percentile picks the balance.

## 6. How we checked it

The good caps were split so no cap does two jobs: **54** build the bank, **27** set the threshold, and **27** are kept for testing. All **471** bad caps are test only. Your OK/NOK folders are the ground truth.

**AUROC** is one number for "do bad caps score higher than good caps?": 1.0 is perfect and 0.5 is a coin flip.

## 7. Results

### The proof: it separates good from bad

| | |
|---|---|
| Typical score, good caps | 1.28 |
| Typical score, bad caps | 1.58 |
| **AUROC** | **0.91** (0.86 if the background is not ignored) |

That comes with no training and no defect examples.

### Tolerance table

| Tolerance | Distance threshold | Good caps passed | Bad caps caught |
|---|---|---|---|
| 25% | 1.25 | 5/27 (19%) | 455/471 (97%) |
| 50% | 1.28 | 15/27 (56%) | 443/471 (94%) |
| 75% | 1.33 | 23/27 (85%) | 414/471 (88%) |
| **90%** | **1.38** | **25/27 (93%)** | **376/471 (80%)** |
| 99% | 1.51 | 27/27 (100%) | 277/471 (59%) |
| 100% | 1.54 | 27/27 (100%) | 258/471 (55%) |

A stricter tolerance catches more bad caps but throws away more good ones. **75–90%** looks like the sensible range for now.

### What else we learned

* **Ignore the background.** Dust in the dark corners around the cap made good caps look bad. Only looking inside the cap raised AUROC from 0.86 to 0.91.
* **The heat maps point at real specks**, so the operator can see *why* a cap was rejected.
* **Some bad caps look clean.** The lowest-scoring NOK caps show no visible defect at 384 px. Either the defect is too small for this resolution or the manual label is questionable, so check them by eye.
* **Very few golden caps are needed.** 3 caps give 0.87, 10 give 0.90, and it levels off around 20–40 caps (0.91–0.92).
* **Speed is not there yet.** About 18 ms per cap against a target of 5–10 ms, with no optimisation yet.

### Caveats

* Only one random split was tested; another split gave 100% / 69% at tolerance 90%.
* Only 27 calibration caps set the threshold, so the high tolerances are rough.
* Only the man design has been tested.

## 8. Is the idea good?

**Yes.** The approach in the README holds up on real data:

* It needs only good caps, which the operator can easily provide.
* It adapts to a new design by building a new bank in seconds, without retraining.
* It explains its decisions with heat maps.
* Its tolerance knob is easy to understand.

The open risks are **tiny defects** (resolution), **label consistency**, and **speed**. These are engineering problems, not flaws in the idea.

## 9. Next steps

1. **Proper cap mask.** Replace the fixed circle with a detected cap outline, or a print-region mask from the camera.
2. **Higher resolution.** Try the full 641 px image, or cut it into tiles, to catch the smallest specks. Re-check the "clean-looking" NOK caps.
3. **Repeat with several random splits** (e.g. 5) and report the average and spread instead of one number.
4. **Simulate the operator loop from the README.** Start with 5 golden caps, review only caps near the threshold, add confirmed good ones to the bank, and measure how fast false rejects drop.
5. **Other designs.** Run the same notebook on `print-bear-detailed` (only 54 OK caps) and `print-text-custom-font`.
6. **Speed.** Try half-precision (fp16), TensorRT, a smaller backbone, and batching to get under 10 ms per cap.

## 10. Mini glossary

| Term | Meaning |
|---|---|
| **Golden cap** | A cap the operator confirms is good; used as reference. |
| **Anomaly detection** | Finding things that differ from "normal", without examples of the abnormal. |
| **Pretrained / frozen network** | A neural network trained by someone else on generic photos, used as-is without changes. |
| **Patch / tile** | A small area of the image. |
| **Feature vector / fingerprint** | A list of numbers describing what a patch looks like. |
| **Memory bank** | The stored fingerprints of all good patches. |
| **Coreset** | A small, representative subset of the memory bank. |
| **Heat map** | An image showing where a cap looks unusual. |
| **Threshold / tolerance** | The score above which a cap is rejected. |
| **False reject** | A good cap wrongly thrown away. |
| **Escape** | A bad cap wrongly passed. |
| **AUROC** | One number (0.5–1.0) for how well scores separate good from bad. |

## 11. References

1. K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. **Towards Total Recall in Industrial Anomaly Detection** (PatchCore). *CVPR 2022*. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265) · code: [amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)
2. S. Zagoruyko, N. Komodakis. **Wide Residual Networks**. *BMVC 2016*. [arXiv:1605.07146](https://arxiv.org/abs/1605.07146)
3. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. **ImageNet: A Large-Scale Hierarchical Image Database**. *CVPR 2009*.
4. O. Sener, S. Savarese. **Active Learning for Convolutional Neural Networks: A Core-Set Approach**. *ICLR 2018*. [arXiv:1708.00489](https://arxiv.org/abs/1708.00489). This is the greedy k-center coreset selection used by PatchCore.
5. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. **MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection**. *CVPR 2019*.
6. S. Akçay, D. Ameln, A. Vaidya, B. Lakshmanan, N. Ahuja, U. Genc. **Anomalib: A Deep Learning Library for Anomaly Detection**. *ICIP 2022*. [arXiv:2202.08341](https://arxiv.org/abs/2202.08341) · code: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
