# Finding print defects on metal caps with PatchCore: from exploration to retraining on the line

**Karlis Kalnakarklis**<br>Research: EPRP project, BFH (Berner Fachhochschule) · Integration: working student at IMD Vista

<figure class="lead"><img src="docs/images/jager-headliner.png" alt="A jagermeister cap with a small defect at the lower left, and its heat map"><figcaption>A small defect at the lower left of a jagermeister cap, easy to miss by eye but found by the model. Left: the cap. Right: the model's heat map, where red to yellow marks the defect.</figcaption></figure>

## Abstract

Metal screw caps for wine and spirit bottles carry a printed logo or text on top, and the print is inspected by a camera on the production line. Every cap has to be sorted for defects within 10–15 ms, and defects are uniquely different, so the model should only learn from good caps. We tested **PatchCore** [[1]](#ref-1) on four cap designs: it remembers small tiles of good caps, and a cap has a defect when one of its tiles looks like none of them. It separates good caps from defective ones on all four designs (AUROC 0.77–0.90, where 1.0 is perfect and 0.5 is guessing) in about 10 ms per cap. These values are measured against the author's strict hand sorting, since cosmetic defects have no objective OK/NOK line; against such a sorting, 1.0 cannot be reached. The model runs in IMD Vista V5, and the line can now also build its own model: the operator teaches good caps, and about 5 seconds later the new model appears in V5's model list. A model built this way inspected 8,005 caps in V5 at 11 ms per cap on average, within the 10–15 ms. In a live demonstration on a turntable at IMD, a model taught on the line from 5 good caps rejected every cap scratched on purpose; IMD's experts approved the system, and a trial at the Jägermeister factory is set for mid-January.

## 1. Introduction

<figure class="photo"><img src="docs/images/caps-photo.jpg" alt="Printed metal screw caps" width="400"><figcaption>Printed metal screw caps. The model inspects the print on top; the jagermeister design is in the middle and the custom printed font cap on the right.</figcaption></figure>

IMD Vista currently supplies classic machine vision for inspecting the print on metal caps, a problem it is not well suited for: it catches only severe defects, such as a print that is missing entirely or shifted mostly off the cap. The classic program has 15 steps: 4 steps that find the cap and turn it upright (`GRAYSCALE`, `CIRCLE_FINDER`, `PATTERN_MATCHER` and `ROTATE`), then 11 steps that check the print, and every new cap design needs these 11 steps set up and tuned by hand. PatchCore keeps the first 4 steps as they are and replaces the 11 with one ([section 4](#4-data-and-preprocessing)).

Customers therefore ask for an inspection that is easy to configure for each new design and works from the first day, with only good caps, before any defective caps have been collected (the cold-start problem). The line adds two conditions. It runs about 1600 caps per minute, so the inspection on the local PC's graphics card should take 10–15 ms per cap. Defective caps are rare and every defect looks different, so the inspection has to learn from good caps only and treat anything that does not look like them as a defect. The defects are of four types: smudges or scratches on the cap surface, overprint (print where there should be none), missing print, and distorted print.

This leads to the research question: can print defects on real caps be found in V5 within 10–15 ms per cap, learning from good caps only, with a model the operator retrains on the line? This work shows that PatchCore [[1]](#ref-1) can do this.

## 2. Scope

The work went from a local sandbox to the production line in six stages:

1. **Data:** about 1,500 camera images of four cap designs, sorted by hand into good and defective caps and by defect type.
2. **PatchCore in a sandbox:** written from scratch in Python, with a memory bank built for each design; measured for AUROC and time per cap, and tuned for speed at full camera resolution.
3. **ONNX model in V5:** the whole model, from image to score and heat map, exported as one ONNX file and placed in V5 on the customer's machine as a trial.
4. **Integration in V5:** retraining on the line. A self-contained memory bank builder, developed in the sandbox and placed on the line PC's local drive, is started by V5 when the operator teaches good caps, and produces a new model in about 5 seconds.
5. **Measurement in V5:** a model built on the line inspected 8,005 caps in V5 at 2,000 caps per minute, in 11 ms per cap on average.
6. **Live demonstration:** on a turntable in the IMD innovation room at 720 caps per minute, taught from 5 good caps on the line, the system rejected every scratched cap; IMD approved a trial at the Jägermeister factory for mid-January.

## 3. Background: PatchCore

**What it is.** PatchCore is a method for finding defects in images, published in 2022 by Roth et al. at Amazon [[1]](#ref-1). It is a recipe, not a product: the authors released reference code in Python, and open-source libraries such as anomalib include it.

**The idea.** Learn what good looks like, and call anything that does not look like it a defect. PatchCore stores small pieces (tiles) of good images; for a new image it checks whether each of its tiles has a close match among them. A tile without a close match is a defect.

**Why we use it.** It meets customer requirements:

- It only needs good caps, not defective ones, so it works from day one.
- It does not require training: setting up a new design is one pass of a ready-made network over the good caps, which takes seconds.
- It is among the most accurate methods on the standard benchmark for industrial defects, MVTec AD [[3]](#ref-3), with an image AUROC of up to 99.6%.
- Its time per image is fixed, and it shows where the defect is with a heat map.

**How it works.** The method has two phases: building a memory bank from good caps, and scoring each new cap against it.

![How PatchCore builds a memory bank and scores a cap](docs/patchcore.svg)

**ResNet-50, the engine underneath.** A human inspector does not check a cap pixel by pixel. They see letters, lines and textures, and notice when one of them looks wrong. ResNet-50, a neural network that has learned to recognise images, gives the computer a similar way of seeing: it turns each small area of a cap into a description of what is there. PatchCore stores these descriptions of good caps in its memory bank and compares the descriptions of every new cap against them.

A neural network for images is a chain of steps, called layers. Each layer combines what the layer before it found into something a little more complex: the first layers react to edges and changes in brightness, the middle layers to textures and shapes such as the stroke of a letter, and the last layers to whole objects. In 2015, ResNet [[6]](#ref-6) solved a problem that held these networks back: adding more layers often made them worse instead of better. In ResNet, each block of layers passes its input straight on through a shortcut and only learns the difference to add to it, the residual, much like editing a text instead of rewriting it. Extra layers then no longer hurt, and much deeper networks can be trained.

ResNet-50 is the version with 50 layers, grouped into four stages (`layer1` to `layer4` in the code). It was trained on ImageNet [[5]](#ref-5), about 1.2 million everyday photos in 1,000 classes such as dogs, cars and cups. To tell these apart, its layers had to learn to see edges, textures and shapes in general, which is why ResNet became a standard starting point across computer vision. This work uses the wide version, `wide_resnet50_2` [[2]](#ref-2), as the PatchCore authors do: the same 50 layers, with twice as many numbers inside each block.

PatchCore uses the network for feature extraction. The network is never retrained (it is *frozen*), and its final answer, such as "this is a dog", is not used. PatchCore only takes what two of its middle stages, `layer2` and `layer3`, compute on the way there. These stages describe texture and shape at the scale at which print defects appear, such as a smudge across a letter or a missing stroke. The first stage, `layer1`, sees little more than edges and grain, and the last, `layer4`, thinks in ImageNet's object classes, which say little about a cap. Because the network has already learned to see, nothing has to be trained for a new design: a few good caps are enough to build the memory bank.

**Tile descriptions.** Two good caps never match pixel for pixel: the cap sits a pixel or two differently, the light changes and the camera adds noise. So PatchCore does not compare pixels. It lets a neural network describe each small area of the cap, a tile, with a list of numbers, chosen so that tiles that look alike get lists that are close. This takes four ideas:

1. **A network that has already learned to see.** The cap, at 641 × 641 px, goes through the frozen `wide_resnet50_2` described above. The network is never retrained.
2. **The middle layers.** Only `layer2` and `layer3` are used. Each turns the image into a grid, where every cell describes one area of the image with a list of numbers (its *features*): `layer2` gives an 81 × 81 grid (one cell every 8 px) with 512 numbers per cell, and `layer3` a coarser 41 × 41 grid (one cell every 16 px) with 1,024 numbers per cell.
3. **A little context.** Each cell's numbers are averaged with those of its 3 × 3 neighbours. A tile then also knows a little of its surroundings, so a shift of a pixel or two changes its description only slightly.
4. **One description per tile.** The `layer3` grid is enlarged to 81 × 81 and joined to `layer2`. Every tile now has 512 numbers for fine detail and 1,024 for the wider context: 1,536 numbers in all.

A cap is thus 81 × 81 = 6,561 tiles, each described by 1,536 numbers. In the rest of this paper, the *distance* between two tiles is the straight-line (Euclidean) distance between their two lists of numbers: small when the tiles look alike, large when they do not.

**Memory bank and coreset.** All tiles of all good caps together are far too many to search in a few milliseconds, and most of them are near copies of each other. PatchCore keeps a small subset that still covers all good tiles (greedy *k*-center coreset [[4]](#ref-4)): start with one tile, then again and again add the tile that is farthest from everything kept so far. The distances for this selection are measured on a random projection of each tile to 128 numbers, which makes it fast and keeps distances roughly the same.

## 4. Data and preprocessing

Each design has good and defective caps; the defective caps are used only to measure.

| Cap | Good caps | Defective caps |
|---|---|---|
| Custom Font Text | 117 | 316 |
| Man Silhouette | 275 | 304 |
| Bear on Bicycle | 54 | 179 |
| Jägermeister | 47 | 224 |

PatchCore needs every cap in the same position, so V5 prepares the image in four steps before the model runs. These four steps are the same as in the classic program; after them, PatchCore is one step where the classic program has 11:

| # | V5 step | What it does |
|---|---|---|
| 1 | `GRAYSCALE` | Gray image, to find the cap and the print |
| 2 | `CIRCLE_FINDER` | Finds the cap |
| 3 | `PATTERN_MATCHER` | Finds the print's angle |
| 4 | `ROTATE` | Turns the cap upright |
| 5 | Neuron step with the PatchCore model | Defect or not, a score and a heat map |

The images in this project are the output of step 4.

## 5. From heat map to decision

This is how the model judges one cap, and how the score and the threshold are defined.

1. **Tile distances.** Each of the 81 × 81 tiles of the cap gets one number: its distance to the closest good tile in the bank. A tile that looks like some good tile has a small distance; a tile that looks like nothing in the bank has a large one.
2. **Heat map.** These numbers, laid out as the 81 × 81 grid, are the heat map. It is enlarged to the image size and smoothed (Gaussian, sigma 4) so that it lies over the cap.
3. **Score.** The cap's score is the highest value of the heat map inside the cap circle: its worst spot. One defective spot is enough to reject the cap, however good the rest is.
4. **Threshold.** The cap is rejected when its score is above the threshold. What the score means and how the threshold is set on the line are in [section 8](#8-the-threshold).

**Defect types.** The examples below are custom printed font caps, with the threshold at 1.90, so all four are rejected. Each image shows the cap after preprocessing (left) and its heat map (right): red to yellow marks the tiles with the largest distances, and the number is the cap's score.

<div class="gallery">
<figure><img src="docs/images/smudge.png" alt="Smudge, score 3.14"><figcaption><b>Smudge or scratch</b> · score 3.14 · real<br>Dirt, ink or a scratch on the cap surface. Here a smudge below the print.</figcaption></figure>
<figure><img src="docs/images/overprint.png" alt="Overprint, score 2.13"><figcaption><b>Overprint</b> · score 2.13 · generated<br>Print where there should be none: the top bar of the last character runs too far to the right.</figcaption></figure>
<figure><img src="docs/images/missing-print.png" alt="Missing print, score 3.04"><figcaption><b>Missing print</b> · score 3.04 · generated<br>Parts of the print are missing: the first and third characters are only faint, broken traces.</figcaption></figure>
<figure><img src="docs/images/distorted-print.png" alt="Distorted print, score 2.66"><figcaption><b>Distorted print</b> · score 2.66 · generated<br>The print is smeared: every character is repeated with a sideways shift.</figcaption></figure>
</div>

Smudges and scratches are real defects from the line (the `smudge-scratch` class). The other three types were not in the line images; they were tested on images generated with Gemini, 3 of each in the custom printed font cap's validation set. Whether such images are a fair test of the model is an open question ([section 11](#11-limitations)).

## 6. Implementation

PatchCore is written from scratch in Python with PyTorch (`src/common/patchcore.py`), so that every step can be fitted to the caps and the result exported as one ONNX file that V5 can run. One process for all designs, in `src/common/`:

<ol start="0">
<li><b>Sort</b> the caps by hand: the author inspected the camera images by eye and separated perfect or almost perfect caps (<code>OK/</code>) from caps with slight to severe defects (<code>NOK/&lt;defect class&gt;/</code>).</li>
<li><b>Split</b> the caps into train and validation (<code>split_data.py</code>): train holds only good caps (3/4 of them, at random); validation holds the other good caps and all defective caps.</li>
<li><b>Build the bank</b> (<code>build_bank.py</code>): a frozen <code>wide_resnet50_2</code> cuts each good cap into 81 × 81 tiles of 1,536 numbers; the most representative 5% of all tiles are kept.</li>
<li><b>Score</b> each validation cap (<code>validation/infer.py</code>): every tile's distance to its closest good tile gives a heat map; the cap's score is its worst spot inside the cap.</li>
<li><b>Measure</b> (<code>validation/splits.py</code>) AUROC (1.0 = perfect separation of good and defective caps) and the time per cap.</li>
</ol>

Times were measured on an NVIDIA RTX A4500.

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

**How the results are measured.** The main measure is the AUROC (area under the receiver operating characteristic curve). It comes from a simple picture. The model gives every cap a score, and every cap above a threshold is rejected. For one threshold, two shares can be counted: the share of defective caps that are caught, and the share of good caps that are wrongly rejected. A very high threshold rejects nothing; a very low one rejects everything. Moving the threshold from one end to the other traces a curve, the ROC curve, with the share of good caps rejected across and the share of defective caps caught upwards. A good model catches defective caps before it starts rejecting good ones, so its curve rises steeply and stays close to the top-left corner, where every defective cap is caught and no good cap is rejected. The AUROC is the area under this curve: 1.0 for a perfect model, 0.5 for one that is no better than guessing. The area can also be counted directly: pair every good cap with every defective cap and check which of the two scores higher. The AUROC is the share of pairs in which the defective cap scores higher, a tie counting as half.

**Why AUROC.** It covers every threshold at once, so it measures the model itself rather than one setting of it. It is the measure the PatchCore authors and the MVTec AD benchmark report. And it is not distorted by uneven numbers of good and defective caps: a model that rejected every cap would still be right for 304 of the 372 Man Silhouette validation caps (82%), but its AUROC would be 0.5.

**A business decision.** Where on the curve a line runs is a business decision, not a property of the model. Every good cap rejected is wasted product; every defective cap missed reaches the customer. A customer who cannot accept complaints sets a lower threshold and rejects more good caps; one who cannot afford waste sets a higher threshold and lets more slight defects pass. The model decides how good these trade-offs are; the customer picks one of them when the threshold is set on the line ([section 8](#8-the-threshold)).

**An example.** The figure below shows the curve for the Man Silhouette caps. Without rejecting a single good cap, the model already catches 42% of the defective caps: those whose worst spot scores higher than every good cap. If 20% of the good caps may be rejected, 80% of the defective caps are caught. The last few cost much more: catching 99% of the defective caps would reject about 70% of the good caps, because those defective caps score like good ones. The curve is the average of the 5 splits described below, each with a bank of 10 good caps and 68 good and 304 defective caps to test, lightly smoothed. Each split thus has 68 × 304 = 20,672 pairs of a good and a defective cap. In the five splits, the defective cap scored higher in 90.5%, 90.2%, 92.1%, 89.7% and 86.8% of these pairs, and the average of these five shares, 0.90, is the AUROC (0.897 in the tables below). Every AUROC in this paper is such a share of correctly ranked pairs, averaged over several splits of the good caps.

<figure class="photo"><img src="docs/images/man-defect-heatmap.png" alt="A defective Man Silhouette cap and its heat map" style="margin-bottom: 12px"><img src="docs/images/roc-man-silhouette.png" alt="ROC curve of the Man Silhouette caps, AUROC 0.90"><figcaption>A defective Man Silhouette cap with its heat map (top) and the ROC curve of the Man Silhouette caps (bottom).</figcaption></figure>

**What the test is compared against.** Cosmetic defects have no objective ground truth: where a slight mark becomes a reject is the customer's decision, not a property of the cap. The only reference here is the hand sorting of section 6, done by eye by the author with a strict rule: `OK` for perfect or almost perfect caps and `NOK` for anything with even a slight defect. For many caps the call is ambiguous, and looking again at the caps the model "got wrong", many turned out to be borderline or in the wrong folder. The AUROC values therefore say how well the model's ranking agrees with the author's sorting, not how often it is right. Borderline caps fall on both sides of such a sorting, so no model can reach an AUROC of 1.0 against it. A count of rejected caps would depend on the threshold and this sorting, so it is not reported.

**No baseline from the classic program.** The classic program catches only severe defects ([section 1](#1-introduction)), and most defects in these images are smaller than that, so it gives no result to compare with.

**PatchCore works for every design, at full image size.** Halving the image is about 3× faster but blurs away small details, which costs a lot on the intricate designs. Which good caps end up in the bank and which in validation changes the AUROC, most for the designs with few good caps. So the good caps of each design were split at random 5 times (3/4 for the bank, 1/4 for validation, as in section 6). For each split a bank was built from 35 of its bank caps and scored on that split's validation caps (`src/common/validation/splits.py`). Repeated runs of the same split can differ slightly: the network runs in 16-bit on the graphics card, and the library that runs it may choose a different way of computing each layer in every run. For Jägermeister with 35 good caps, the average over the 5 splits ranged from 0.769 to 0.784 between runs. The time per cap was measured on the first split: every validation cap was checked one at a time, as in V5, from its pixels in memory to its score and heat map (`src/common/validation/timing.py`). Each AUROC below is the average of the 5 splits, with the mean time per cap in brackets:

| Cap | 641 px (used) | ~320 px |
|---|---|---|
| Custom Font Text | AUROC 0.876 (9.6 ms) | AUROC 0.847 (3.5 ms) |
| Man Silhouette | AUROC 0.897 (9.7 ms) | AUROC 0.893 (3.4 ms) |
| Bear on Bicycle | AUROC 0.825 (9.6 ms) | AUROC 0.744 (3.5 ms) |
| Jägermeister | AUROC 0.769 (9.7 ms) | AUROC 0.624 (3.3 ms) |
| **Average** | **AUROC 0.842 (9.7 ms)** | **AUROC 0.777 (3.4 ms)** |

**Simple designs can run at half size.** The Custom Font Text cap and the Man Silhouette cap have few fine details, so halving the image changes the result little (AUROC 0.876 → 0.847 and 0.897 → 0.893), while the time per cap drops almost 3×, to about 3.4 ms. For Bear on Bicycle and Jägermeister the AUROC falls by 0.08–0.15, so they need the full size. The image size can therefore be chosen for each design: smaller for simple prints when the line needs more speed.

**The time per cap does not depend on the design.** At each image size the four designs differ by less than 0.2 ms. The figure shows their average: 3.4 ms at ~320 px and 9.7 ms at 641 px.

<figure class="lead"><img src="docs/images/time-image-size.png" alt="Bell curves of the time per cap: 3.4 ms at about 320 px, 9.7 ms at 641 px" width="640"><figcaption>Time per cap at ~320 px and 641 px, with 35 good caps in the bank: normal curves from the mean and standard deviation of all caps of the four designs, as the share of caps per 0.1 ms.</figcaption></figure>

### How many good caps are needed

Few good caps are enough for the simple designs. The bank was built from 5, 10 and 35 good caps of each design, at 641 px, averaged over the same 5 splits, with the mean time per cap in brackets:

| Cap | 5 good caps | 10 good caps | 35 good caps |
|---|---|---|---|
| Custom Font Text | AUROC 0.868 (7.9 ms) | AUROC 0.875 (8.2 ms) | AUROC 0.876 (9.6 ms) |
| Man Silhouette | AUROC 0.894 (8.2 ms) | AUROC 0.897 (8.2 ms) | AUROC 0.897 (9.7 ms) |
| Bear on Bicycle | AUROC 0.791 (8.0 ms) | AUROC 0.812 (8.2 ms) | AUROC 0.825 (9.6 ms) |
| Jägermeister | AUROC 0.682 (8.1 ms) | AUROC 0.743 (8.2 ms) | AUROC 0.769 (9.7 ms) |
| **Average** | **AUROC 0.809 (8.0 ms)** | **AUROC 0.832 (8.2 ms)** | **AUROC 0.842 (9.7 ms)** |

On the simple designs, 5 or 10 good caps give about the same AUROC as 35. Bear on Bicycle and Jägermeister, the most intricate prints, still gain from more caps. A larger bank also takes longer to search: on average 8.0 ms per cap with 5 good caps, 8.2 ms with 10 and 9.7 ms with 35.

<figure class="lead"><img src="docs/images/time-good-caps.png" alt="Bell curves of the time per cap: 8.0 ms with 5 good caps, 8.2 ms with 10, 9.7 ms with 35" width="640"><figcaption>Time per cap by number of good caps in the bank, 641 px: normal curves from the mean and standard deviation of all caps of the four designs, as the share of caps per 0.1 ms.</figcaption></figure>


## 8. The threshold

The threshold turns the ranking into pass or reject. It is the one value of the model that is not learned from caps: it is set for each line by the person who configures the system ([section 8.3](#83-setting-the-threshold-on-the-line)).

### 8.1 Why there is no right value

**What the score means.** The score has no unit: it is a distance measured on the 1,536 numbers that describe a tile. 0 would mean every tile of the cap has an exact copy among the good tiles. Good caps never score 0, because each has its own small flaws, so good caps score in a range above 0 and defective caps mostly higher; the threshold is set between the two. V5 shows the score rescaled so that the threshold is 50.

**There is always a gray zone.** Every cap has some small flaw, so by the nature of this method the scores of good caps and of caps with slight defects overlap in the middle; clear defects score well above it. For example, a good cap and a defective cap can score almost the same. With the threshold at 1.90, the good custom printed font cap below (1.87) passes and the scratched one (1.92) is rejected. At 1.93 the scratch would pass; at 1.86 the good cap would be rejected. The good cap is not flawless either: its heat map shows a small spot at the top left.

<div class="gallery">
<figure><img src="docs/images/ok.png" alt="Good cap, score 1.87"><figcaption><b>Good cap</b> · score 1.87 · passes<br>A small spot at the top left, below the threshold.</figcaption></figure>
<figure><img src="docs/images/scratch.png" alt="Scratch, score 1.92"><figcaption><b>Scratch</b> · score 1.92 · rejected<br>A thin scratch at the left of the print, just above the threshold.</figcaption></figure>
</div>

**How strict to be is a choice.** Because `NOK` includes even slight defects, many `NOK` caps carry defects that a customer may accept. A lower threshold rejects even these, and more good caps with them; a higher threshold tolerates more of the slight defects and rejects fewer good caps. No offline test can say which is right: it depends on what the customer counts as a defect.

**The same holds for the classic program.** Its tolerances are also set by hand on the line, against the same judgement. PatchCore does not remove that judgement; it reduces it from 11 tuned steps to one setting. Where to draw the line has to be decided for each line.

### 8.2 Try it yourself

The validation caps of all four designs can be browsed at any threshold in the [interactive threshold explorer](https://karliskalnakarklis.github.io/metal-cap-inference-model-exploration/docs/threshold/text-custom-font/report.html). Move the slider, and the page shows which good caps would be rejected and which defective caps would pass, each with its heat map. The caps carry the labels of the hand sorting, so the counts on the page show agreement with that sorting, not what is right ([section 7](#7-results)). The page is made by `src/common/validation/visualize.py` from the stored heat maps, and uses the designs' names from the code.

### 8.3 Setting the threshold on the line

The threshold is what gets deployed, and the person who configures the system sets it:

- **Stored in the model.** Every model carries a threshold distance in its ONNX file: 1.63 for the jagermeister model (`src/export/thresholds.json`, [section 9.1](#91-manual-export-the-onnx-file-and-place-it-in-v5)) and for every model built on the line (`settings.json`, [section 9.2](#92-retraining-on-the-line)).
- **Shown as 50 in V5.** The model gives V5 the score rescaled so that the stored threshold is 0.5, and V5 shows it × 100. A score of 50 is exactly at the stored threshold, and scores stop at 100, twice the stored threshold (a distance of 3.26 at 1.63).
- **Set as a tolerance.** In the Neuron2 anomaly step, a cap is rejected when its score is above the tolerance. 50 keeps the stored threshold, a lower value is stricter and a higher one tolerates more. A distance of 1.90, for example, is a tolerance of about 58 on a model with 1.63 stored. The model does not have to be rebuilt.
- **Set by looking at caps.** There is no right value to look up (section 8.1), so the tolerance is set for each design and line by looking at the rejected caps and the passed caps near it, until the rejects match what the customer counts as a defect.

## 9. Deployment

There are two ways to get a model into V5. Both give the same kind of ONNX file, and V5 runs both the same way.

### 9.1 Manual: export the ONNX file and place it in V5

This is how the jagermeister model is deployed, as a trial. We connect to the customer's machine and place the model by hand. The result is the same model as with retraining on the line, but the steps are not made for the operator. `src/export/export_onnx.py` turns the bank into one ONNX file, `src/banks/jagermeister_v1.onnx`, which is copied by hand to `C:\IMDv5\v5\cfg\neuron\jagermeister_v1.onnx` and selected in V5.

- **Metadata:** what V5 reads when it loads the model: `version` 3.0, which marks it as a PatchCore model, and `image_size` 640, the size V5 scales every cap to.
- **Input:** the cap image after preprocessing, as V5 sends it; the model refills V5's 5 px black edge and resizes to 641 px inside.
- **Outputs:** `pred_score` (0.5 at the threshold, shown by V5 as 50), `pred_label` (1 = defect), `anomaly_map` (81 × 81 heat map) and `pred_mask`.
- **Threshold:** 1.63, stored in the model and shown by V5 as 50 ([section 8.3](#83-setting-the-threshold-on-the-line)).

### 9.2 Retraining on the line

The line builds its own model from the good caps the operator teaches, with no manual step. Nothing in it is specific to one cap design.

**The memory bank builder.** `src/production-deployable/` holds the source; `package.py` makes the memory bank builder in `src/bundle/`, a self-contained folder of 300 MB that is copied as it is to the line PC. It brings its own Python, so nothing is installed. `test_build_model.py` checks its models against PyTorch.

| In the memory bank builder | Size | What it is |
|---|---|---|
| `python\` | 156 MB | Python 3.12.10 with numpy, onnxruntime (CPU), onnx and Pillow; no PyTorch |
| `features.onnx` | 95 MB | The frozen network that describes the tiles (`export_models.py`) |
| `template.onnx` | 50 MB | The finished model with an empty slot for the bank and the threshold (`export_models.py`) |
| `build_model.py` | < 0.1 MB | Reads the images, builds the bank, writes the ONNX file |
| `settings.json` | < 0.1 MB | The stored threshold (1.63), the image sizes and how much of the bank to keep |

**Directories on the machine:**

| What | Where | On a new machine |
|---|---|---|
| The memory bank builder (started by V5) | `D:\IMDprograms\Neuron\PatchCore\` | **Copied** as it is |
| Images of the model being built (deleted on failure) | `E:\neuron\patchcore-staging\` | Created by V5 while teaching |
| Images of the last model built (replaced on success) | `E:\neuron\patchcore\` | Created by V5 with the first model |
| The new ONNX models (selected in V5) | `C:\IMDv5\v5\cfg\neuron\` | Created by V5 with the first model |
| RT log with the build output | `E:\debuglog\log\rtLog2.log` | Written by V5 |

**Architecture in V5.** How the parts in V5 work together during retraining:

![How retraining on the line fits together](docs/retraining-on-the-line.svg)

**Steps 1–4: one process that has to finish.** After the last taught part, the RT backend runs one background task, step by step, and teaching is only done when the whole task has finished (about 5 s for 10 caps):

1. **Save images:** the RT backend saves the taught images to `E:\neuron\patchcore-staging\`.
2. **Start builder:** the RT backend starts the memory bank builder (`build_model.py` with its own Python) and writes its output to the RT log.
3. **Read images:** the builder reads the images and builds the memory bank.
4. **Write model:** the builder writes the new model, named after the date and time, to `C:\IMDv5\v5\cfg\neuron\`.

If the task succeeds, the taught images replace `E:\neuron\patchcore\` and teaching is done. If any step fails, the new images and any partly written model are deleted and teaching fails; the previous images and models stay as they were.

**Step 5: load model.** The new model appears in the dropdown the next time the step is opened. It is not made active until the operator selects it; then the Neuron2 anomaly step loads it and reads its metadata, as for a model placed by hand ([section 9.1](#91-manual-export-the-onnx-file-and-place-it-in-v5)).

## 10. ONNX performance in production

Section 9 describes how a model gets into V5. This section runs one: a model built on the line inspects 8,005 caps in V5, and V5 measures the time of every cap.

### 10.1 The test

- **Demo mode.** V5 runs in demo mode on a development PC with an NVIDIA RTX A4500, as in section 6. In demo mode V5 reads saved camera images from a folder instead of from the camera; the inspection itself runs as on the line. The folder holds 8,005 images of the top of a cap, exported from a line. The cap design was not part of the research.
- **Trained on the line.** The model was not exported by hand: V5 built it from 23 taught good caps, as in [section 9.2](#92-retraining-on-the-line), and named it `03-11-2026-13-34-24-neuron-model-001.onnx`. It was then selected in the Neuron2 anomaly step.

### 10.2 What is measured

V5 measures the *Neuron duration* of every cap: the time of the model call itself, the short arrow inside step D below. The image goes to the graphics card, the model runs, and the score and heat map come back. The camera, the other steps of the module and the time to the valve are not in it.

<figure class="lead"><img src="docs/images/v5-neuron-duration-definition.png" alt="V5's timing diagram of one part, with the Neuron duration inside one step of the module" width="600"><figcaption>V5's timing of one part. The Neuron duration is only the model call inside one step (D) of the module.</figcaption></figure>

### 10.3 The result

V5 ran all 8,005 caps, at 2,000 caps per minute:

| Caps | Average | Minimum | 99.9% of the caps below |
|---|---|---|---|
| 8,005 | 11.02 ms | 8.47 ms | 13.36 ms |

<figure class="lead"><img src="docs/images/v5-neuron-duration-30ms.png" alt="V5 histogram of the Neuron duration of 8,005 caps, average 11.02 ms" width="600"><figcaption>V5's histogram of the Neuron duration of all 8,005 caps.</figcaption></figure>

The average of 11.02 ms is within the 10–15 ms the line allows, and about 15–20% more per cap than in the sandbox ([section 7](#7-results)). Why V5 is slower is not fully clear: possible causes are that V5 runs the ONNX model instead of PyTorch, and that the rest of V5 runs on the same PC at the same time; neither was measured separately. The speed in V5 was not measured for every design: in the sandbox all four designs take the same time, and V5 stays close to the sandbox. Two of the 8,005 caps took longer than 42 ms, the longest 208 ms.

### 10.4 One setting on the line PC

By default the graphics card lowers its clock when it has little to do, and the model then runs slower. On the line PC the *Power management mode* in the NVIDIA Control Panel is therefore always set to *Prefer maximum performance*, so that the clock is never reduced. With it, V5 measures the same time on a slow line too: 10.98 ms at 200 caps per minute.

<figure class="lead"><img src="docs/images/nvidia-power-management-mode.png" alt="NVIDIA Control Panel, Manage 3D settings, with the Power management mode set to Prefer maximum performance" width="600"><figcaption>NVIDIA Control Panel → Manage 3D settings → Power management mode: Prefer maximum performance.</figcaption></figure>

## 11. Limitations

**Threshold.** The line between OK and NOK cannot be tested offline: there is no objective reference, only the author's strict sorting ([section 8](#8-the-threshold)). The threshold can only be set, and checked, on the line, against what the customer counts as a defect.

**Teaching.** The model takes whatever the operator teaches as good. If the operator teaches defective caps, their defects go into the memory bank as normal tiles, and the same kind of defect is no longer rejected. Even one taught cap with a mild defect can ruin the model, so the operator has to select good caps only.

**Alignment.** Every cap has to be turned upright by V5, and the pattern matcher is not perfect. A taught cap turned to the wrong angle still goes into the bank as good: the bank then holds tile fingerprints that are not normal, and a cap that resembles them is no longer far enough from the bank to be rejected.

**Same position for every image.** The cap has to sit at the same position and size in every image, so that the mask covers the same area. The preprocessing in V5 has to be set up well. On more complex, colourful designs, the Pattern Matcher that turns the caps upright is also too slow: 17.7 ms on average and up to 40.6 ms, as long as PatchCore itself. A faster way to turn the caps, not yet in V5, is in [Appendix A](#appendix-a-turning-caps-upright).

**Generated test images.** Three of the four defect types were tested only on images generated by Google Gemini ([section 5](#5-from-heat-map-to-decision)). Whether generated images can test a solution like this reliably is an open question. Images made by generative models may carry a faint pattern that the human eye cannot see but a model can. PatchCore flags anything that does not look like the good caps, so it could reject a generated cap partly because of this pattern and not only because of its defect. In the examples of section 5 the heat maps mark the defect, which suggests that the model reacts mainly to the defect, but a faint pattern could still raise the score a little. The bachelor thesis that follows this project will take this question up.

## 12. System Demonstration at the IMD innovation room

The last step before deployment was to run the whole system live on a machine. In the IMD innovation room it runs on a turntable at 720 caps per minute.

<figure class="video"><video src="docs/videos/imd-turntable.mp4" poster="docs/images/imd-turntable.jpg" controls muted playsinline preload="metadata"><a href="docs/videos/imd-turntable.mp4"><img src="docs/images/imd-turntable.jpg" alt="The turntable in the IMD innovation room running the system live; click to play the video"></a></video><figcaption>The turntable in the IMD innovation room, inspecting caps live.</figcaption></figure>

**Test.** 40 good caps were placed on the turntable, and the model was taught on the line from 5 of them. Some caps were then scratched on purpose with a paper knife and put back on the turntable. Every scratched cap was rejected.

<div class="gallery">
<figure><img src="docs/images/imd-scratch-1.jpg" alt="A cap scratched with a paper knife, as V5 shows it on the turntable"><figcaption><b>Scratched cap</b><br>Scratches made with a paper knife, across the print.</figcaption></figure>
<figure><img src="docs/images/imd-scratch-2.jpg" alt="The heat map of the same scratched cap in V5"><figcaption><b>Heat map</b> · rejected<br>The same cap: the scratches light up in the heat map.</figcaption></figure>
</div>

**Outcome.** With this demonstration the solution was presented to IMD, and a trial at the Jägermeister factory was approved for mid-January.

## 13. Conclusion

PatchCore separates good caps from defective ones on all four designs (AUROC 0.77–0.90) at full resolution in about 10 ms per cap, using only good caps. The model runs in V5 as one ONNX file, and the line can build a new one from taught good caps in about 5 seconds; a model built this way inspected 8,005 caps in V5 at 11 ms per cap on average, within the 10–15 ms the line allows. In a live demonstration at IMD it rejected every scratched cap, and IMD approved a trial at the Jägermeister factory for mid-January. This meets customer requirements: the operator only teaches the model good caps, with no hand-tuned program. The OK/NOK line itself is a setting, not a result: it has no objective reference, so it is set on each line to what the customer counts as a defect.

## Acknowledgements

Being able to do this research at IMD was a truly great experience. The engineers here carry know-how built up over more than 20 years, and working on-site for most of the week let me learn from them directly. I not only did a research project, but also integrated the solution on IMD's demo machines and set everything up for a real-life trial at one of the factories where the systems are deployed. The work went beyond a normal student research project, to something that works in real life, with all the messy details and practical problems I overcame along the way. I am truly grateful for the experience and look forward to continuing at IMD with my bachelor thesis.

## References

1. <a id="ref-1"></a>K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
2. <a id="ref-2"></a>S. Zagoruyko, N. Komodakis. *Wide Residual Networks.* BMVC 2016. [arXiv:1605.07146](https://arxiv.org/abs/1605.07146)
3. <a id="ref-3"></a>P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019. [doi:10.1109/CVPR.2019.00982](https://doi.org/10.1109/CVPR.2019.00982)
4. <a id="ref-4"></a>O. Sener, S. Savarese. *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR 2018. [arXiv:1708.00489](https://arxiv.org/abs/1708.00489)
5. <a id="ref-5"></a>J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848)
6. <a id="ref-6"></a>K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

## Appendix A. Turning caps upright

On the line, every cap reaches the camera at a random angle. Before PatchCore checks a cap, V5 turns it upright in two steps ([section 4](#4-data-and-preprocessing)): `PATTERN_MATCHER` finds the print's angle and `ROTATE` turns the cap. This appendix shows that PatchCore needs these steps, and how finding the angle can be made faster where the Pattern Matcher is too slow. The faster methods are not in V5 yet.

### A.1 Can PatchCore skip it?

The test: skip `PATTERN_MATCHER` and `ROTATE`, and give PatchCore the caps at the random angle they have in the camera image. PatchCore compares small pieces of a cap with pieces of good caps it has stored and does not look at where on the cap a piece sits, so a bank that holds each good cap turned to every angle could match a cap at any angle. On Jägermeister, the bank held each good cap at its own angle only, or turned every 15° (24 copies), or every 5° (72 copies). The splits and good caps are those of [section 7](#7-results):

| Jägermeister bank | 5 good caps | 10 good caps | 35 good caps |
|---|---|---|---|
| Caps turned upright | AUROC 0.682 | AUROC 0.743 | AUROC 0.769 |
| Caps as they come | AUROC 0.474 | AUROC 0.481 | AUROC 0.476 |
| Each cap turned every 15° (×24) | AUROC 0.528 | AUROC 0.515 | AUROC 0.577 |
| Each cap turned every 5° (×72) | AUROC 0.525 | AUROC 0.520 | – |

All four designs, with 10 good caps and the method of [A.3](#a3-how-it-was-measured):

| Cap | Caps turned upright | Caps at a random angle |
|---|---|---|
| Custom Font Text | AUROC 0.880 | AUROC 0.655 |
| Man Silhouette | AUROC 0.910 | AUROC 0.802 |
| Bear on Bicycle | AUROC 0.792 | AUROC 0.596 |
| Jägermeister | AUROC 0.690 | AUROC 0.563 |

Without turning, every design loses AUROC, and on Jägermeister more copies do not help. Once the bank holds every part of the print at every angle, a scratch or smudge looks like some turned part of the print and scores as low as a good cap. A cap with no graphics looks the same at every angle and can skip turning. The code is `src/common/validation/splits-not-rotated.py`.

### A.2 When the Pattern Matcher is too slow

The Pattern Matcher finds the cap's angle by brute force. It compares the cap with many rotated copies of a taught pattern, and the Accuracy setting decides how many copies it tries: about 9 at Low, 30 at Medium, 90 at High, and more beyond that. Simple designs work at Low or Medium. Colourful designs such as the CAPrint plastic cap only work at High, and then the Pattern Matcher becomes very slow: over 94,582 caps it took 17.7 ms on average and up to 40.6 ms. That is as long as the whole defect check by PatchCore.

<figure class="lead"><img src="docs/images/v5-pattern-matcher-problem.png" alt="Left: the Pattern Matcher's Accuracy setting, Low to Extreme. Right: Pattern Matcher step duration on the CAPrint design at Accuracy High, 94,582 caps, average 17.7 ms, maximum 40.6 ms" width="900"><figcaption>Left: the Pattern Matcher's Accuracy setting, from Low to Extreme. Right: how long it takes on the CAPrint design at Accuracy High: 17.7 ms on average, up to 40.6 ms.</figcaption></figure>

For these designs, four faster methods were compared. FFT registration (1.3 ms) and a small CNN (2.2 ms) find defects as well as the Pattern Matcher (AUROC 0.694 and 0.697 against 0.690 on Jägermeister).

### A.3 How it was measured

1. We took the 271 Jägermeister caps (47 good, 224 defective), already turned upright by V5.
2. Each method learned from the first good cap (the CNN from the first five), which was left out of the test. Nothing was tuned.
3. To imitate caps coming from the camera at any angle, each upright cap was turned by a random angle. Each method then had to turn it back upright.
4. PatchCore learned from 10 good caps turned upright by the method and checked all the others. The score is AUROC, from 0.5 (guessing) to 1.0 (every defective cap told apart from every good one), averaged over three different sets of learning caps.
5. For comparison, PatchCore was run the same way on the caps as the Pattern Matcher turned them, and on caps not turned at all.

### A.4 The four methods

| Method | How it works |
|---|---|
| FFT registration | Turns the cap's image into a frequency pattern. The pattern rotates with the cap but does not change when the cap moves sideways, so comparing it with the taught cap's pattern gives the angle in one step. |
| Keypoint matching (SIFT and ORB; AKAZE and BRISK tested too) | Finds distinctive corners and spots on the cap, finds the same points on the taught cap, and works out the rotation between them. |
| CNN | A small neural network (ResNet-18) is shown the taught caps at many random angles for about a minute and learns to say how far a cap is turned. |
| CNN rotation bank | Needs no training. It stores how a pretrained network (the one PatchCore uses) sees the taught cap at every degree, and gives a new cap the angle of the stored view it resembles most. |

### A.5 Results on Jägermeister

| | Time per cap | Learns from | PatchCore AUROC |
|---|---|---|---|
| *No rotation (baseline)* | – | – | *0.563* |
| Pattern Matcher (today) | 7–18 ms on average, up to 41 ms (CPU) | 1 cap | 0.690 |
| **FFT registration** | **1.3 ms** (GPU) | **1 cap** | **0.694** |
| Keypoint matching (SIFT) | 3.0 ms (CPU) | 1 cap | 0.651 |
| Keypoint matching (ORB) | 1.4 ms (CPU) | 1 cap | 0.535 |
| CNN | 2.2 ms (GPU) | 5 caps, plus 1 minute of training | **0.697** |
| CNN rotation bank | 3.6 ms (GPU) | 1 cap | 0.635 |

After each method turned the caps back, the methods that turn caps the right way (Pattern Matcher, FFT registration, CNN) reach the same AUROC. Keypoint matching and the rotation bank sometimes find no angle or turn a cap upside down, and fall towards the result without rotation. Turning caps the wrong way or not at all is what costs AUROC. The other three metal designs show the same, except that FFT does slightly worse on the smooth Man Silhouette print (0.897 against 0.910), where the CNN matches the Pattern Matcher (0.911).

### A.6 Conclusion

FFT registration and the CNN can both replace the Pattern Matcher: 1 to 2 ms, and PatchCore finds defects as well as with the Pattern Matcher. Both can run in V5 as an ONNX model, like PatchCore, and be taught on the line ([section 9.2](#92-retraining-on-the-line)). FFT is easier to teach: one cap, done in seconds by the builder as it is. The CNN needs five caps and a minute of training, which needs PyTorch in the builder. Keypoint matching and the CNN rotation bank turn some caps the wrong way, and that is what costs PatchCore its accuracy.

The code and results are in `src/rotation/`: `exp.py` holds FFT registration (`FFTReg`) and the CNNs, `kp.py` the keypoint methods, `pc_eval.py` runs the PatchCore check for every method, `bank_eval.py` the same for the CNN rotation bank, and `metal.py` the timings. The keypoint methods need OpenCV, installed next to the scripts with `pip install --target src/rotation/pylibs opencv-python-headless==4.10.0.84`.

## Appendix B. The heat map in V5

V5 showed the whole heat map in one colour: green when the cap passed, red when it was rejected. The spots behind the score were hard to see. V5 now draws the heat map as in this paper's figures: the cap in dark gray, and on it only the top of the heat map, from a score of 45 to 65 (50 = the stored threshold, [section 8.3](#83-setting-the-threshold-on-the-line)), from dark red to pale yellow. Lower values are not drawn. The colours depend only on the heat map, not on the tolerance or whether the cap passed. The change is on a V5 feature branch, not yet in a release.

<div class="gallery">
<figure><img src="docs/images/v5-heatmap-cap.png" alt="A good cap in V5, as the camera sees it"><figcaption><b>The cap</b><br>A good cap as V5 shows it.</figcaption></figure>
<figure><img src="docs/images/v5-heatmap-display.png" alt="The same cap with the PatchCore heat map: dark gray cap, two small orange spots"><figcaption><b>The heat map</b><br>The same cap: only its two highest spots are coloured.</figcaption></figure>
</div>
