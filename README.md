# Finding print defects on metal caps with PatchCore: from exploration to retraining on the line

**Karlis Kalnakarklis**<br>Research: EPRP project, BFH (Berner Fachhochschule) · Integration: working student at IMD Vista

<figure class="lead"><img src="docs/images/jager-headliner.png" alt="A jagermeister cap with a small defect at the lower left, and its heat map"><figcaption>A small defect at the lower left of a jagermeister cap, easy to miss by eye, found by the model. Left: the cap. Right: the model's heat map, where red to yellow marks what looks like no good cap it has seen.</figcaption></figure>

## Abstract

Metal screw caps for wine and spirit bottles carry a printed logo or text on top, and the print is inspected by a camera on the production line. Every cap has to be judged good or bad within 10–15 ms, and bad caps are rare and all different, so the model may only learn from good caps. We tested **PatchCore** [[1]](#ref-1) on four cap designs: it remembers small tiles of good caps, and a cap is bad when one of its tiles looks like none of them. It separates good from bad caps on all four designs (AUROC 0.81–0.91, where 1.0 is perfect and 0.5 is guessing) in about 10 ms per cap. The model runs in IMD Vista V5, and the line can now also build its own: the operator teaches good caps, and about 5 seconds later the new model appears in V5's model list.

## 1. Introduction

<figure class="photo"><img src="docs/images/caps-photo.jpg" alt="Printed metal screw caps" width="400"><figcaption>Printed metal screw caps. The print on top is what is inspected; the jagermeister design is in the middle and the text-custom-font design on the right.</figcaption></figure>

IMD Vista currently supplies classic machine vision for inspecting the print on metal caps, a problem it does not work well for. The classic program has 15 steps: the same 4 steps that find the cap and turn it upright, then 11 steps that check the print, and every new cap design needs these 11 steps set up and tuned by hand.

Customers therefore ask for an inspection that is easy to configure for each new design and works from the first day, with only good caps, before any bad caps have been collected (the cold-start problem). This work tests whether PatchCore [[1]](#ref-1) can be that solution, under the conditions of the line:

- The line runs about 1600 caps per minute; the model's inference on the local PC's graphics card should take 10–15 ms per cap.
- Bad caps are rare and every defect looks different: the model learns from good caps only, and a defect is anything that does not look like them.

**What the model has to find.** Four types of defects: smudges or scratches on the cap surface, overprint (print where there should be none), missing print, and distorted print.

## 2. Scope

The work went from a local sandbox to the production line in four stages:

1. **Data:** about 1,500 camera images of four cap designs, sorted by hand into good and bad caps and by defect type.
2. **PatchCore in a sandbox:** written from scratch in Python, with a memory bank built for each design; measured for AUROC and time per cap, and tuned for speed at full camera resolution.
3. **ONNX model in V5:** the whole model, from image to score and heat map, exported as one ONNX file and placed in V5 on the customer's machine as a trial.
4. **Integration in V5:** retraining on the line. A self-contained memory bank builder, developed in the sandbox and placed on the line PC's local drive, is started by V5 when the operator teaches good caps, and produces a new model in about 5 seconds.

## 3. Background: PatchCore

**What it is.** PatchCore is a method for finding defects in images, published in 2022 by Roth et al. at Amazon [[1]](#ref-1). It is a recipe, not a product: the authors released reference code in Python, and open-source libraries such as anomalib include it.

**The idea.** Learn what good looks like, and call anything that does not look like it a defect. PatchCore stores small pieces (tiles) of good images; for a new image it checks whether each of its tiles has a close match among them. A tile without a close match is a defect.

**Why we use it.** It fits what customers ask for:

- It needs only good caps, no bad ones, so it works from the first day.
- It needs no training: setting up a new design is one pass of a ready-made network over the good caps, which takes seconds.
- It is among the most accurate methods on the standard benchmark for industrial defects, MVTec AD [[3]](#ref-3), with an image AUROC of up to 99.6%.
- Its time per image is fixed, and it shows where the defect is with a heat map.

**How it works.** The method has two phases: building a memory bank from good caps, and scoring each new cap against it.

![How PatchCore builds a memory bank and scores a cap](docs/patchcore.svg)

**Tile descriptions.** A network trained on ImageNet [[5]](#ref-5) is used as it is, never retrained. PatchCore takes the outputs of two middle layers (`layer2` and `layer3` of `wide_resnet50_2` [[2]](#ref-2)): early layers see only edges, late layers see whole objects and are biased to ImageNet, the middle ones describe local texture and shape. Each output position is averaged with its 3 × 3 neighbours, so a tile also knows a little of its surroundings, and the smaller `layer3` grid is enlarged to the `layer2` grid. Joining both gives one description per tile: at 641 × 641 px an 81 × 81 grid of tiles with 512 + 1,024 = 1,536 numbers each.

**Memory bank and coreset.** All tiles of all good caps together are far too many to search in a few milliseconds, and most of them are near copies of each other. PatchCore keeps a small subset that still covers all good tiles (greedy *k*-center coreset [[4]](#ref-4)): start with one tile, then again and again add the tile that is farthest from everything kept so far. The distances for this selection are measured on a random projection of each tile to 128 numbers, which makes it fast and keeps distances about the same.

## 4. Data and preprocessing

Each design has good and bad caps; the bad caps are used only to measure.

| Cap | Good caps | Bad caps |
|---|---|---|
| text-custom-font | 117 | 316 |
| man-blob | 275 | 305 |
| bear-detailed | 54 | 179 |
| jagermeister | 47 | 224 |

PatchCore needs every cap in the same position, so V5 prepares the image in four steps before the model runs. These four steps are the same as in the classic program; after them, PatchCore is one step where the classic program has 11:

| # | V5 step | What it does |
|---|---|---|
| 1 | `GRAYSCALE` | Gray image, to find the cap and the print |
| 2 | `CIRCLE_FINDER` | Finds the cap |
| 3 | `CIRCULAR_PATTERN_MATCHER` | Finds the print's angle |
| 4 | `ROTATE` | Turns the cap upright |
| 5 | Neuron step with the PatchCore model | Good or bad, a score and a heat map |

The images in this project are the output of step 4.

## 5. From heat map to decision

This is how the model judges one cap, and what the score and the threshold are.

1. **Tile distances.** Each of the 81 × 81 tiles of the cap gets one number: its distance to the closest good tile in the bank. A tile that looks like some good tile has a small distance; a tile that looks like nothing in the bank has a large one.
2. **Heat map.** These numbers, laid out as the 81 × 81 grid, are the heat map. It is enlarged to the image size and smoothed (Gaussian, sigma 4) so that it lies over the cap.
3. **Score.** The cap's score is the highest value of the heat map inside the cap circle: its worst spot. One bad spot is enough to make a cap bad, however good the rest is.
4. **Threshold.** The cap is rejected when its score is above the threshold.

**What the score means.** The score has no unit: it is a distance measured on the 1,536 numbers that describe a tile. 0 would mean every tile of the cap has an exact copy among the good tiles. Good caps never score 0, because each has its own small flaws, so good caps score in a range above 0 and bad caps mostly higher; the threshold is set between the two. V5 shows the score rescaled so that the threshold is 50.

**Defect types.** The examples below are text-custom-font caps, with the threshold at 1.90, so all four are rejected. Each image shows the cap after preprocessing (left) and its heat map (right): red to yellow marks the tiles with the largest distances, and the number is the cap's score.

<div class="gallery">
<figure><img src="docs/images/smudge.png" alt="Smudge, score 3.09"><figcaption><b>Smudge or scratch</b> · score 3.09 · real<br>Dirt, ink or a scratch on the cap surface. Here a smudge below the print.</figcaption></figure>
<figure><img src="docs/images/overprint.png" alt="Overprint, score 2.20"><figcaption><b>Overprint</b> · score 2.20 · generated<br>Print where there should be none: the top bar of the last character runs too far to the right.</figcaption></figure>
<figure><img src="docs/images/missing-print.png" alt="Missing print, score 3.03"><figcaption><b>Missing print</b> · score 3.03 · generated<br>Parts of the print are missing: the first and third characters are only faint, broken traces.</figcaption></figure>
<figure><img src="docs/images/distorted-print.png" alt="Distorted print, score 2.66"><figcaption><b>Distorted print</b> · score 2.66 · generated<br>The print is smeared: every character is repeated with a sideways shift.</figcaption></figure>
</div>

Smudges and scratches are real defects from the line (the `smudge-scratch` class). The other three types were not in the line images; they were tested on images generated with Gemini, which are not part of the AUROC.

## 6. Implementation

PatchCore is written from scratch in Python with PyTorch (`src/common/patchcore.py`), so that every step can be fitted to the caps and the result exported as one ONNX file that V5 can run. One process for all designs, in `src/common/`:

<ol start="0">
<li><b>Sort</b> the caps by hand: the camera images were inspected visually, and perfect caps were separated (<code>OK/</code>) from caps with light to severe defects (<code>NOK/&lt;defect class&gt;/</code>).</li>
<li><b>Split</b> the caps into train and validation (<code>split_data.py</code>): train holds only good caps (3/4 of them, at random); validation holds the other good caps and all bad caps.</li>
<li><b>Build the bank</b> (<code>build_bank.py</code>): a frozen <code>wide_resnet50_2</code> cuts each good cap into 81 × 81 tiles of 1,536 numbers; the most representative 5% of all tiles are kept.</li>
<li><b>Score</b> each validation cap: every tile's distance to its closest good tile gives a heat map; the cap's score is its worst spot inside the cap.</li>
<li><b>Measure</b> AUROC (1.0 = perfect separation of good and bad) and the time per cap; pick the OK/NOK threshold.</li>
</ol>

The threshold is picked by hand for each design: `validation/validate.py` shows how many good and bad caps are judged right at a chosen threshold and at values near it. Times were measured on an NVIDIA RTX A4500.

**Where this differs from the paper [[1]](#ref-1):**

| | Paper | This work |
|---|---|---|
| Image size | 224 px (MVTec AD) | 641 px, the full camera image |
| Numbers per tile | shortened to 1,024 | all 1,536 kept |
| Bank size | 1–25% of the tiles | 5% |
| Nearest-tile search | full search | rough search on 256 numbers (PCA of the bank), then the exact distance to that one tile; same AUROC, about 3× faster |
| Score | worst tile, reweighted by how crowded its nearest bank tile is | worst spot of the smoothed heat map, only inside the cap circle |
| Runtime | PyTorch | one ONNX file in V5 |

## 7. Results

**How the results are measured.** The main measure is AUROC (area under the ROC curve). It answers one question: take one good and one bad cap at random; how often does the bad cap get the higher score? 1.0 means always, so some threshold separates good from bad perfectly; 0.5 means no better than tossing a coin. AUROC does not depend on where the threshold is set, so it measures the model itself rather than one setting of it. AUROC is measured only on real caps from the line, sorted by hand. A count of rejected caps would depend on the chosen threshold and on the hand sorting, so it is not reported.

**PatchCore works for every design, at full image size.** Halving the image is about 3× faster but blurs away small details, which costs a lot on the intricate designs:

| Cap | 641 px (used) | ~320 px |
|---|---|---|
| text-custom-font | 7.9 ms · AUROC 0.899 | 3.2 ms · AUROC 0.889 |
| man-blob | 13.4 ms · AUROC 0.913 | 3.7 ms · AUROC 0.909 |
| bear-detailed | 8.2 ms · AUROC 0.810 | 3.3 ms · AUROC 0.709 |
| jagermeister | 11.7 ms · AUROC 0.871 | 4.4 ms · AUROC 0.703 |
| **Average** | **10.3 ms · AUROC 0.873** | **3.7 ms · AUROC 0.803** |

**Simple designs can run at half size.** The text-custom-font and man-blob prints have few fine details, so halving the image barely changes the result (AUROC 0.899 → 0.889 and 0.913 → 0.909), while the time per cap drops about 3×, to under 4 ms. For bear-detailed and jagermeister the AUROC falls by 0.10–0.17, so they need the full size. The image size can therefore be chosen for each design: smaller for simple prints when the line needs more speed.

**The labels are uncertain.** The caps were sorted into good and bad by hand, and for many of them the call is ambiguous: light defects are hard to judge even by eye. Looking again at the caps the model "got wrong", many turned out to be in the wrong folder. The AUROC values are therefore a rough estimate, and the true values are likely somewhat higher.

### How many good caps are needed

Few good caps are enough. The bank was built from 5, 10 and 40 good caps of each design, at 641 px:

| Cap | 5 good caps | 10 good caps | 40 good caps |
|---|---|---|---|
| text-custom-font | AUROC 0.898 | AUROC 0.893 | AUROC 0.899 |
| man-blob | AUROC 0.901 | AUROC 0.905 | AUROC 0.877 |
| bear-detailed | AUROC 0.773 | AUROC 0.790 | AUROC 0.822 |
| jagermeister | AUROC 0.852 | AUROC 0.892 | AUROC 0.871 |
| **Average** | **AUROC 0.856** | **AUROC 0.870** | **AUROC 0.867** |

10 good caps give about the same AUROC as 40. The simple designs are already at their best with 5; only bear-detailed, the most intricate print, still gains from more caps. A larger bank also takes longer to search: on average 8.6 ms per cap with 5 good caps and 10.3 ms with 40.


## 8. Deployment

There are two ways to get a model into V5. Both give the same kind of ONNX file, and V5 runs both the same way.

### 8.1 Manual: export the ONNX file and place it in V5

This is how the jagermeister model is deployed, as a trial: we connect to the customer's machine and place the model by hand. The result is the same model as with retraining on the line, but the steps are not made for the operator. `src/export/export_onnx.py` turns the bank into one ONNX file, `src/banks/jagermeister_v1.onnx`, which is copied by hand to `D:\projects\imdvista-v5\config\Karl-Config\neuron\jagermeister_v1.onnx` and selected in V5.

- **Input:** the cap image after preprocessing, as V5 sends it, at any size; the model refills V5's 5 px black edge and resizes to 641 px inside.
- **Outputs:** `pred_score` (0.5 at the threshold, shown by V5 as 50), `pred_label` (1 = bad), `anomaly_map` (81 × 81 heat map) and `pred_mask`.
- **Threshold:** 1.63, stored in the model.

### 8.2 Retraining on the line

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

**Architecture in V5.** How the parts in V5 work together during retraining:

![How retraining on the line fits together](docs/retraining-on-the-line.svg)

**Steps 1–4: one process that has to finish.** After the last taught part, the RT backend runs one background task, step by step, and teaching is only done when the whole task has finished (about 5 s for 10 caps):

1. **Save images:** the RT backend saves the taught images to `E:\neuron\patchcore-staging\`.
2. **Start builder:** the RT backend starts the memory bank builder (`build_model.py` with its own Python) and writes its output to the RT log.
3. **Read images:** the builder reads the images and builds the memory bank.
4. **Write model:** the builder writes the new model, named after the date and time, to `D:\projects\imdvista-v5\config\Karl-Config\neuron\`.

If the task succeeds, the taught images replace `E:\neuron\patchcore\` and teaching is done. If any step fails, the new images and any partly written model are deleted and teaching fails; the previous images and models stay as they were.

**Step 5: load model.** The new model appears in the dropdown the next time the step is opened. It is not made active until the operator selects it; then the Neuron2 anomaly step loads it.

## 9. Limitations

**Threshold.** The main limitation is setting an accurate threshold that rejects bad caps and tolerates good ones. Every cap has some small flaw, so by the nature of this method there is always a gray zone in the middle; by visual assessment, about 10% of the caps in this research fell into it.

For example, a good cap and a bad cap can score almost the same. Here the threshold for text-custom-font is set to 1.90: the good cap (1.88) passes and the scratched cap (1.91) is rejected. At 1.92 the scratch would pass; at 1.87 the good cap would be rejected. The good cap is not flawless either: its heat map shows a small spot at the top left. Where to draw the line has to be decided for each line.

<div class="gallery">
<figure><img src="docs/images/ok.png" alt="Good cap, score 1.88"><figcaption><b>Good cap</b> · score 1.88 · passes<br>A small spot at the top left, below the threshold.</figcaption></figure>
<figure><img src="docs/images/scratch.png" alt="Scratch, score 1.91"><figcaption><b>Scratch</b> · score 1.91 · rejected<br>A thin scratch at the left of the print, just above the threshold.</figcaption></figure>
</div>

**Teaching.** The model takes whatever the operator teaches as good. If the operator teaches bad caps, their defects go into the memory bank as normal tiles, and the same kind of defect is no longer rejected. Even one taught cap with a mild defect can ruin the model, so the operator has to select good caps only.

**Alignment.** Every cap has to be turned upright by V5, and the pattern matcher is not perfect. A taught cap turned to the wrong angle still goes into the bank as good: the bank then holds tile fingerprints that are not normal, and a cap that resembles them is no longer far enough from the bank to be rejected.

**Same position for every image.** The cap has to sit at the same position and size in every image, so that the mask covers the same area. The preprocessing in V5 has to be set up well.

## 10. Conclusion

PatchCore separates good from bad caps on all four designs (AUROC 0.81–0.91) at full resolution in about 10 ms per cap, using only good caps. The model runs in V5 as one ONNX file, and the line can build a new one from taught good caps in about 5 seconds. This answers what customers ask for: a new design needs only good caps taught by the operator, not a hand-tuned program.

## References

1. <a id="ref-1"></a>K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
2. <a id="ref-2"></a>S. Zagoruyko, N. Komodakis. *Wide Residual Networks.* BMVC 2016. [arXiv:1605.07146](https://arxiv.org/abs/1605.07146)
3. <a id="ref-3"></a>P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019. [doi:10.1109/CVPR.2019.00982](https://doi.org/10.1109/CVPR.2019.00982)
4. <a id="ref-4"></a>O. Sener, S. Savarese. *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR 2018. [arXiv:1708.00489](https://arxiv.org/abs/1708.00489)
5. <a id="ref-5"></a>J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848)
