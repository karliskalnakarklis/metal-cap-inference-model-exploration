# Finding print defects on metal caps with PatchCore: from exploration to retraining on the line

**Karlis Kalnakarklis**<br>Research: EPRP project, BFH (Berner Fachhochschule) · Integration: working student at IMD Vista

<figure class="lead"><img src="docs/images/jager-headliner.png" alt="A jagermeister cap with a small defect at the lower left, and its heat map"><figcaption>A small defect at the lower left of a jagermeister cap, easy to miss by eye but found by the model. Left: the cap. Right: the model's heat map, where red to yellow marks the defect.</figcaption></figure>

## Abstract

Metal screw caps for wine and spirit bottles carry a printed logo or text on top, and the print is inspected by a camera on the production line. Every cap has to be sorted for defects within 10–15 ms, and defects are uniquely different, so the model should only learn from good caps. We tested **PatchCore** [[1]](#ref-1) on four cap designs: it remembers small tiles of good caps, and a cap has a defect when one of its tiles looks like none of them. It separates good caps from defective ones on all four designs (AUROC 0.77–0.90, where 1.0 is perfect and 0.5 is guessing) in about 10 ms per cap. These values are measured against one expert's strict hand sorting, since cosmetic defects have no objective OK/NOK line. The model runs in IMD Vista V5, and the line can now also build its own model: the operator teaches good caps, and about 5 seconds later the new model appears in V5's model list.

## 1. Introduction

<figure class="photo"><img src="docs/images/caps-photo.jpg" alt="Printed metal screw caps" width="400"><figcaption>Printed metal screw caps. The model inspects the print on top; the jagermeister design is in the middle and the custom printed font cap on the right.</figcaption></figure>

IMD Vista currently supplies classic machine vision for inspecting the print on metal caps, a problem it is not well suited for. The classic program has 15 steps: 4 steps that find the cap and turn it upright (`GRAYSCALE`, `CIRCLE_FINDER`, `CIRCULAR_PATTERN_MATCHER` and `ROTATE`), then 11 steps that check the print, and every new cap design needs these 11 steps set up and tuned by hand. PatchCore keeps the first 4 steps as they are and replaces the 11 with one ([section 4](#4-data-and-preprocessing)).

Customers therefore ask for an inspection that is easy to configure for each new design and works from the first day, with only good caps, before any defective caps have been collected (the cold-start problem). This work tests whether PatchCore [[1]](#ref-1) can be that solution, under the conditions of the line:

- The line runs about 1600 caps per minute; the model's inference on the local PC's graphics card should take 10–15 ms per cap.
- Defective caps are rare and every defect looks different: the model learns from good caps only, and a defect is anything that does not look like them.

**What the model has to find.** Four types of defects: smudges or scratches on the cap surface, overprint (print where there should be none), missing print, and distorted print.

## 2. Scope

The work went from a local sandbox to the production line in four stages:

1. **Data:** about 1,500 camera images of four cap designs, sorted by hand into good and defective caps and by defect type.
2. **PatchCore in a sandbox:** written from scratch in Python, with a memory bank built for each design; measured for AUROC and time per cap, and tuned for speed at full camera resolution.
3. **ONNX model in V5:** the whole model, from image to score and heat map, exported as one ONNX file and placed in V5 on the customer's machine as a trial.
4. **Integration in V5:** retraining on the line. A self-contained memory bank builder, developed in the sandbox and placed on the line PC's local drive, is started by V5 when the operator teaches good caps, and produces a new model in about 5 seconds.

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

**Tile descriptions.** Two good caps never match pixel for pixel: the cap sits a pixel or two differently, the light changes and the camera adds noise. So PatchCore does not compare pixels. It lets a neural network describe each small area of the cap, a tile, with a list of numbers, chosen so that tiles that look alike get lists that are close. This takes four ideas:

1. **A network that has already learned to see.** `wide_resnet50_2` [[2]](#ref-2) is an image-recognition network trained on ImageNet [[5]](#ref-5), about 1.2 million everyday photos in 1,000 classes. PatchCore uses it as it is and never retrains it (it is *frozen*). Its final answer, such as "this is a dog", is not used; only what it computes on the way there.
2. **The middle layers.** The network works in a chain of stages called layers. Each layer turns the image into a grid, where every cell describes one area of the image with a list of numbers (its *features*). Early layers react to simple things such as edges and grain; late layers react to whole objects from ImageNet's classes, which say little about a cap. The middle layers, `layer2` and `layer3`, describe local texture and shape, such as the stroke of a letter or the corner of a logo: the scale at which print defects appear. At 641 × 641 px, `layer2` gives an 81 × 81 grid (one cell every 8 px) with 512 numbers per cell, and `layer3` a coarser 41 × 41 grid (one cell every 16 px) with 1,024 numbers per cell.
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
| 3 | `CIRCULAR_PATTERN_MATCHER` | Finds the print's angle |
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

Smudges and scratches are real defects from the line (the `smudge-scratch` class). The other three types were not in the line images; they were tested on images generated with Gemini, 3 of each in the custom printed font cap's validation set.

## 6. Implementation

PatchCore is written from scratch in Python with PyTorch (`src/common/patchcore.py`), so that every step can be fitted to the caps and the result exported as one ONNX file that V5 can run. One process for all designs, in `src/common/`:

<ol start="0">
<li><b>Sort</b> the caps by hand: the camera images were inspected visually, and perfect or almost perfect caps were separated (<code>OK/</code>) from caps with slight to severe defects (<code>NOK/&lt;defect class&gt;/</code>).</li>
<li><b>Split</b> the caps into train and validation (<code>split_data.py</code>): train holds only good caps (3/4 of them, at random); validation holds the other good caps and all defective caps.</li>
<li><b>Build the bank</b> (<code>build_bank.py</code>): a frozen <code>wide_resnet50_2</code> cuts each good cap into 81 × 81 tiles of 1,536 numbers; the most representative 5% of all tiles are kept.</li>
<li><b>Score</b> each validation cap: every tile's distance to its closest good tile gives a heat map; the cap's score is its worst spot inside the cap.</li>
<li><b>Measure</b> AUROC (1.0 = perfect separation of good and defective caps) and the time per cap.</li>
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

**How the results are measured.** The model does not decide OK or NOK by itself: it ranks caps by how unusual they look, and the threshold turns that ranking into a decision. The main measure, AUROC (area under the ROC curve), tests the ranking. It answers one question: take one good and one defective cap at random; how often does the defective cap get the higher score? 1.0 means always, so some threshold separates good from defective caps perfectly; 0.5 means no better than tossing a coin. AUROC does not depend on where the threshold is set, so it measures the model itself rather than one setting of it.

**What the test is compared against.** Cosmetic defects have no objective ground truth: where a slight mark becomes a reject is the customer's decision, not a property of the cap. The only reference here is the hand sorting of section 6: real caps from the line, sorted by eye by one person with a strict rule, `OK` for perfect or almost perfect caps and `NOK` for anything with even a slight defect. For many caps the call is ambiguous, and looking again at the caps the model "got wrong", many turned out to be borderline or in the wrong folder. The AUROC values therefore say how well the model's ranking agrees with one strict inspector, not how often it is right; with the folder errors corrected they would likely be somewhat higher. A count of rejected caps would depend on both the chosen threshold and this sorting, so it is not reported.

**PatchCore works for every design, at full image size.** Halving the image is about 3× faster but blurs away small details, which costs a lot on the intricate designs. Which good caps end up in the bank and which in validation changes the AUROC, most for the designs with few good caps. So the good caps of each design were split at random 5 times (3/4 for the bank, 1/4 for validation, as in section 6). For each split a bank was built from 35 of its bank caps and scored on that split's validation caps. Each value below is the average of the 5 results:

| Cap | 641 px (used) | ~320 px |
|---|---|---|
| Custom Font Text | 10.3 ms · AUROC 0.876 | 4.5 ms · AUROC 0.847 |
| Man Silhouette | 9.9 ms · AUROC 0.897 | 4.0 ms · AUROC 0.893 |
| Bear on Bicycle | 9.8 ms · AUROC 0.825 | 3.9 ms · AUROC 0.744 |
| Jägermeister | 10.9 ms · AUROC 0.769 | 2.8 ms · AUROC 0.624 |
| **Average** | **10.2 ms · AUROC 0.842** | **3.8 ms · AUROC 0.777** |

**Simple designs can run at half size.** The Custom Font Text cap and the Man Silhouette cap have few fine details, so halving the image changes the result little (AUROC 0.876 → 0.847 and 0.897 → 0.893), while the time per cap drops more than 2×, to about 4 ms. For Bear on Bicycle and Jägermeister the AUROC falls by 0.08–0.15, so they need the full size. The image size can therefore be chosen for each design: smaller for simple prints when the line needs more speed.

### How many good caps are needed

Few good caps are enough for the simple designs. The bank was built from 5, 10 and 35 good caps of each design, at 641 px, averaged over the same 5 splits:

| Cap | 5 good caps | 10 good caps | 35 good caps |
|---|---|---|---|
| Custom Font Text | AUROC 0.868 | AUROC 0.875 | AUROC 0.876 |
| Man Silhouette | AUROC 0.894 | AUROC 0.897 | AUROC 0.897 |
| Bear on Bicycle | AUROC 0.791 | AUROC 0.812 | AUROC 0.825 |
| Jägermeister | AUROC 0.682 | AUROC 0.743 | AUROC 0.769 |
| **Average** | **AUROC 0.809** | **AUROC 0.832** | **AUROC 0.842** |

On the simple designs, 5 or 10 good caps give about the same AUROC as 35. Bear on Bicycle and Jägermeister, the most intricate prints, still gain from more caps. A larger bank also takes longer to search: on average 8.5 ms per cap with 5 good caps and 10.2 ms with 35.


## 8. The threshold

The threshold turns the ranking into pass or reject. It is the one value of the model that is not learned from caps: it is set for each line by the person who configures the system ([section 8.3](#83-setting-the-threshold-on-the-line)).

### 8.1 Why there is no right value

**What the score means.** The score has no unit: it is a distance measured on the 1,536 numbers that describe a tile. 0 would mean every tile of the cap has an exact copy among the good tiles. Good caps never score 0, because each has its own small flaws, so good caps score in a range above 0 and defective caps mostly higher; the threshold is set between the two. V5 shows the score rescaled so that the threshold is 50.

**There is always a gray zone.** Every cap has some small flaw, so by the nature of this method the scores of good and defective caps overlap in the middle; by visual assessment, about 10% of the caps in this research fell into it. For example, a good cap and a defective cap can score almost the same. With the threshold at 1.90, the good custom printed font cap below (1.87) passes and the scratched one (1.92) is rejected. At 1.93 the scratch would pass; at 1.86 the good cap would be rejected. The good cap is not flawless either: its heat map shows a small spot at the top left.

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

- **Stored in the model.** Every model carries a threshold distance in its ONNX file: 1.63 for the jagermeister model ([section 9.1](#91-manual-export-the-onnx-file-and-place-it-in-v5)) and for every model built on the line (`settings.json`, [section 9.2](#92-retraining-on-the-line)).
- **Shown as 50 in V5.** The model gives V5 the score rescaled so that the stored threshold is 0.5, and V5 shows it × 100. A score of 50 is exactly at the stored threshold, and scores stop at 100, twice the stored threshold (a distance of 3.26 at 1.63).
- **Set as a tolerance.** In the Neuron2 anomaly step, a cap is rejected when its score is above the tolerance. 50 keeps the stored threshold, a lower value is stricter and a higher one tolerates more. A distance of 1.90, for example, is a tolerance of about 58 on a model with 1.63 stored. The model does not have to be rebuilt.
- **Set by looking at caps.** There is no right value to look up (section 8.1), so the tolerance is set for each design and line by looking at the rejected caps and the passed caps near it, until the rejects match what the customer counts as a defect.

## 9. Deployment

There are two ways to get a model into V5. Both give the same kind of ONNX file, and V5 runs both the same way.

### 9.1 Manual: export the ONNX file and place it in V5

This is how the jagermeister model is deployed, as a trial. We connect to the customer's machine and place the model by hand. The result is the same model as with retraining on the line, but the steps are not made for the operator. `src/export/export_onnx.py` turns the bank into one ONNX file, `src/banks/jagermeister_v1.onnx`, which is copied by hand to `D:\projects\imdvista-v5\config\Karl-Config\neuron\jagermeister_v1.onnx` and selected in V5.

- **Metadata:** what V5 reads when it loads the model: `version` 3.0, which marks it as a PatchCore model, and `image_size` 640, the size V5 scales every cap to.
- **Input:** the cap image after preprocessing, as V5 sends it; the model refills V5's 5 px black edge and resizes to 641 px inside.
- **Outputs:** `pred_score` (0.5 at the threshold, shown by V5 as 50), `pred_label` (1 = defect), `anomaly_map` (81 × 81 heat map) and `pred_mask`.
- **Threshold:** 1.63, stored in the model and shown by V5 as 50 ([section 8.3](#83-setting-the-threshold-on-the-line)).

### 9.2 Retraining on the line

The line builds its own model from the good caps the operator teaches, with no manual step. Nothing in it is specific to one cap design.

**The memory bank builder.** `src/production-deployable/` holds the source; `package.py` makes the memory bank builder in `src/bundle/`, a self-contained folder of 300 MB that is copied as it is to the line PC. It brings its own Python, so nothing is installed.

| In the memory bank builder | Size | What it is |
|---|---|---|
| `python\` | 156 MB | Python 3.12.10 with numpy, onnxruntime (CPU), onnx and Pillow; no PyTorch |
| `features.onnx` | 95 MB | The frozen network that describes the tiles |
| `template.onnx` | 50 MB | The finished model with an empty slot for the bank and the threshold |
| `build_model.py` | < 0.1 MB | Reads the images, builds the bank, writes the ONNX file |
| `settings.json` | < 0.1 MB | The stored threshold (1.63), the image sizes and how much of the bank to keep |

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

**Step 5: load model.** The new model appears in the dropdown the next time the step is opened. It is not made active until the operator selects it; then the Neuron2 anomaly step loads it and reads its metadata, as for a model placed by hand ([section 9.1](#91-manual-export-the-onnx-file-and-place-it-in-v5)).

## 10. ONNX performance in production

The 10 ms per cap of [section 7](#7-results) was measured in the sandbox, with PyTorch. This section measures the ONNX model where it is used, inside V5, on 8,005 caps. It also explains why V5 can show 64 ms for the same model, when that happens, and the one driver setting that prevents it.

### 10.1 The test

- **The caps.** A cap design that was not part of the research: 25,331 parts exported from a line as V5 part files, in `E:\images\ImageExport25kJAGER\image_Export_3.3`. 8,005 of them hold an image of the top of the cap (camera 2).
- **The model.** Built on the line from 23 taught good caps ([section 9.2](#92-retraining-on-the-line)): `03-11-2026-13-34-24-neuron-model-001.onnx`, with a bank of 7,545 tiles and an image size of 512 px in its metadata.
- **The PC.** V5 runs locally on a development PC with an NVIDIA RTX A4500 (driver 596.72), as in section 6.
- **Demo mode.** V5 reads the parts from the folder instead of from the camera, each part once. In demo mode the *process interval* in the system settings is the time between two caps: 30 ms, the lowest value, is 2,000 caps per minute.

<div class="gallery">
<figure><img src="docs/images/v5-demo-mode.png" alt="Demo mode settings in V5 with the image folder"><figcaption><b>Demo mode</b><br>V5 reads the parts from the folder, all once.</figcaption></figure>
<figure><img src="docs/images/v5-process-interval.png" alt="System settings in V5 with the process interval at 30 ms"><figcaption><b>Process interval</b><br>The time between two caps in demo mode, here 30 ms.</figcaption></figure>
</div>

**What is measured.** Only the *Neuron duration* of the step "Kamera 2 Druckbild - Neuron v2 Anomaly": the time of the model call itself, the short arrow inside step D below. The camera, the other steps of the module and the time to the valve are not in it. In V5's code the timer runs around one call of the model: the image goes to the graphics card, the model runs, and the score and heat map come back.

<figure class="lead"><img src="docs/images/v5-neuron-duration-definition.png" alt="V5's timing diagram of one part, with the Neuron duration inside one step of the module"><figcaption>V5's timing of one part. The Neuron duration is only the model call inside one step (D) of the module.</figcaption></figure>

### 10.2 Two speeds for the same model

The same model, the same images and the same PC give two very different times, depending only on the process interval:

| Process interval | Caps per minute | Caps measured | Average | Minimum | Maximum |
|---|---|---|---|---|---|
| 30 ms | 2,000 | 8,005 | 11.02 ms | 8.47 ms | 208.27 ms |
| 300 ms | 200 | 1,282 | 64.3 ms | 9.3 ms | 336.8 ms |

<div class="gallery">
<figure><img src="docs/images/v5-neuron-duration-30ms.png" alt="V5 histogram of the Neuron duration at a process interval of 30 ms, average 11.02 ms"><figcaption><b>Process interval 30 ms</b> · average 11.02 ms<br>All 8,005 caps. 99.9% of them take less than 13.36 ms.</figcaption></figure>
<figure><img src="docs/images/v5-neuron-duration-300ms.png" alt="V5 histogram of the Neuron duration at a process interval of 300 ms, average 64.3 ms"><figcaption><b>Process interval 300 ms</b> · average 64.3 ms<br>1,282 caps. Only a few caps are still near 10 ms.</figcaption></figure>
</div>

At 30 ms the ONNX model in V5 is as fast as PyTorch in the sandbox (10.9 ms for Jägermeister in section 7). At 300 ms the caps arrive 10 times less often and each one takes about 6 times longer, although the work per cap is the same.

### 10.3 Why: the graphics card slows down when it has little to do

**How V5 runs the model.** The RT backend loads the ONNX file once with ONNX Runtime 1.16.1, using TensorRT on the graphics card, and warms it up with a few test images. After that every cap is one call of the model. The process interval does not change this call; in demo mode it only sets how long V5 waits before the next cap. So the extra time is spent inside the call, on the graphics card.

**Simulation outside V5.** `src/performance/GpuIdleBench.java` does the same without V5: the same ONNX Runtime files, the same model, 200 of the 8,005 camera images, one image per call at a fixed interval, timed like the Neuron duration. During each run the state of the graphics card was logged every 100 ms with `nvidia-smi`. V5 was not running caps at the same time. The images go in without V5's alignment steps; the model does the same amount of work for every image.

<figure class="lead"><img src="docs/images/gpu-idle-sweep.png" alt="Inference time of every cap at intervals from 0 to 1000 ms; the mean rises from 10 ms to 68 ms"><figcaption>The simulation at nine intervals. Up to 30 ms every cap takes about 10 ms. From 500 ms most caps take 60–80 ms, as in V5.</figcaption></figure>

| Interval between caps | Caps per minute | Average time | GPU load | GPU power |
|---|---|---|---|---|
| 0 ms (no wait) | n/a | 9.7 ms | 93% | 162 W |
| 30 ms | 2,000 | 10.4 ms | 35% | 125 W |
| 50 ms | 1,200 | 16.1 ms | 34% | 69 W |
| 100 ms | 600 | 28.7 ms | 36% | 55 W |
| 150 ms | 400 | 28.8 ms | 27% | 58 W |
| 200 ms | 300 | 25.8 ms | 19% | 60 W |
| 300 ms | 200 | 42.0 ms | 21% | 55 W |
| 500 ms | 120 | 60.1 ms | 11% | 42 W |
| 1000 ms | 60 | 67.9 ms | 12% | 49 W |

The simulation shows the same two speeds as V5: about 10 ms at 30 ms, and 60–68 ms from 500 ms. At 300 ms the simulation jumps between fast and slow caps (42 ms on average) where V5 stays slow (64.3 ms); where exactly the change happens depends on what else uses the graphics card, such as V5's own screen.

**The cause is the power saving of the graphics card.** The driver lowers the clock of the card when it is mostly idle, and raises it again under load. This shows in the table: between 30 and 100 ms the card stays about 35% busy while its power falls from 125 W to 55 W. It does not finish early and wait; it runs slower. Sorting the caps of the simulation by the state the card was in gives three speeds:

| State of the card | Memory clock | Core clock | Time per cap (median) |
|---|---|---|---|
| P2, full speed | 7,601 MHz | about 1,700 MHz | 10.1 ms |
| P3 | 5,001 MHz | about 650 MHz | 23.7 ms |
| P5 | 810 MHz | about 700 MHz | 69.3 ms |

The slow state is the one V5 shows at 300 ms: the memory clock falls to about a tenth, and the same model takes 6–7 times longer. Nothing is wrong with the model or with V5.

<figure class="lead"><img src="docs/images/gpu-idle-timeline.png" alt="Inference time and GPU memory clock over 45 seconds: 30 ms, then 300 ms, then 30 ms between caps"><figcaption>One run: 30 ms between caps, then 300 ms, then 30 ms again. Top: the time of every cap. Bottom: the memory clock of the graphics card. The time follows the clock.</figcaption></figure>

After the change to 300 ms the card takes about 4 seconds to step down. Back at 30 ms it is at full speed again after 3 to 7 caps.

### 10.4 What it means for the line

This is what the line sees with the driver at its default setting.

**At line speed the card stays fast.** The line runs about 1,600 caps per minute ([section 1](#1-introduction)). The simulation around that speed:

| Caps per minute | Interval between caps | Average time |
|---|---|---|
| 2,000 | 30 ms | 10.3 ms |
| 1,600 | 38 ms | 11.4 ms |
| 1,400 | 43 ms | 14.0 ms |
| 1,200 | 50 ms | 16.5 ms |
| 1,000 | 60 ms | 13.6 ms |
| 750 | 80 ms | 22.1 ms |

At 1,600 caps per minute the model takes 11.4 ms. Below that the card starts to save power: 14.0 ms at 1,400 caps per minute and 22.1 ms at 750. A slower line also leaves more time between two caps.

**After a pause the first caps are slow.** When the caps stop, the card steps down; the first 3 to 7 caps after the pause take 20–60 ms each. After a long pause a single cap can take more than 200 ms, which fits the maximum values in V5's two histograms (208 ms and 337 ms).

**Measure in demo mode at 30 ms.** V5's default process interval is 250 ms. A model tested in demo mode at that setting shows the slow time, about 6 times more than the line would see at full speed, unless the driver setting of section 10.5 is on.

### 10.5 The fix: one driver setting

**Power management mode.** In the NVIDIA Control Panel, under Manage 3D settings → Global Settings, the *Power management mode* is *Normal* by default. Set to *Prefer maximum performance*, the card keeps its clock also when it has little to do. Nothing changes in V5 or in the model.

<figure class="photo"><img src="docs/images/nvidia-power-management-mode.png" alt="NVIDIA Control Panel, Manage 3D settings, with the Power management mode at Normal" width="400"><figcaption>The setting in the NVIDIA Control Panel, here still at its default, Normal.</figcaption></figure>

The same simulation with both settings:

| Interval between caps | Normal | Prefer maximum performance |
|---|---|---|
| 30 ms | 10.4 ms · 125 W | 10.0 ms · 133 W |
| 50 ms | 16.1 ms · 69 W | 10.1 ms · 103 W |
| 100 ms | 28.7 ms · 55 W | 10.5 ms · 89 W |
| 300 ms | 42.0 ms · 55 W | 10.4 ms · 77 W |
| 500 ms | 60.1 ms · 42 W | 10.4 ms · 74 W |
| 1000 ms | 67.9 ms · 49 W | 9.9 ms · 73 W |

<figure class="lead"><img src="docs/images/gpu-idle-fix.png" alt="Inference time of every cap at intervals from 0 to 1000 ms, with the power management mode at Normal and at Prefer maximum performance"><figcaption>The simulation with both settings. Left: Normal, the times rise with the interval. Right: Prefer maximum performance, every interval stays at about 10 ms.</figcaption></figure>

With *Prefer maximum performance* the card stays at full speed (memory clock 7,601 MHz) at every interval, and the model takes about 10 ms whether a cap comes every 30 ms or once a second. No cap took longer than 13.2 ms. At line speeds, from 750 to 2,000 caps per minute, it takes 9.9–10.1 ms.

**Confirmed in V5.** The run of section 10.2 at a process interval of 300 ms, repeated with the setting on:

| Power management mode | Caps measured | Average | Minimum | Maximum |
|---|---|---|---|---|
| Normal | 1,282 | 64.3 ms | 9.3 ms | 336.8 ms |
| Prefer maximum performance | 1,607 | 10.98 ms | 8.68 ms | 32.83 ms |

<div class="gallery">
<figure><img src="docs/images/v5-neuron-duration-300ms.png" alt="V5 histogram of the Neuron duration at a process interval of 300 ms with the power management mode at Normal, average 64.3 ms"><figcaption><b>Normal</b> · average 64.3 ms<br>Process interval 300 ms, as in section 10.2.</figcaption></figure>
<figure><img src="docs/images/v5-neuron-duration-300ms-max-performance.png" alt="V5 histogram of the Neuron duration at a process interval of 300 ms with the power management mode at Prefer maximum performance, average 10.98 ms"><figcaption><b>Prefer maximum performance</b> · average 10.98 ms<br>The same process interval. The few values between 12 and 33 ms: the simulation was using the same card during part of this run.</figcaption></figure>
</div>

- **The price is power.** With few caps the card draws about 75 W instead of 40–55 W. With no caps at all it stays at about 75 W, where it dropped to about 30 W before.
- **It is a setting of the PC.** It has to be set once on every line PC, and it is not part of the model or of V5.

**Without the driver setting.** The software can keep the card busy instead: run the model on an empty image while waiting for the next cap. Measured in the simulation at 300 ms between caps, with the driver at *Normal*:

| Empty image while waiting | Average time per cap | GPU power |
|---|---|---|
| none | 35–44 ms | 53–61 W |
| every 100 ms | 24.7 ms | 55 W |
| every 50 ms | 22.0 ms | 63 W |
| every 20 ms | 13.2 ms | 82 W |

Only an empty image every 20 ms brings the time close to 10 ms. It costs about as much power as the driver setting, helps less, and needs a change in V5.

## 11. Limitations

**Threshold.** The line between OK and NOK cannot be tested offline: there is no objective reference, only one person's strict sorting ([section 8](#8-the-threshold)). The threshold can only be set, and checked, on the line, against what the customer counts as a defect.

**Teaching.** The model takes whatever the operator teaches as good. If the operator teaches defective caps, their defects go into the memory bank as normal tiles, and the same kind of defect is no longer rejected. Even one taught cap with a mild defect can ruin the model, so the operator has to select good caps only.

**Alignment.** Every cap has to be turned upright by V5, and the pattern matcher is not perfect. A taught cap turned to the wrong angle still goes into the bank as good: the bank then holds tile fingerprints that are not normal, and a cap that resembles them is no longer far enough from the bank to be rejected.

**Same position for every image.** The cap has to sit at the same position and size in every image, so that the mask covers the same area. The preprocessing in V5 has to be set up well.

## 12. Conclusion

PatchCore separates good caps from defective ones on all four designs (AUROC 0.77–0.90) at full resolution in about 10 ms per cap, using only good caps. The model runs in V5 as one ONNX file, and the line can build a new one from taught good caps in about 5 seconds. This meets customer requirements: the operator only teaches the model good caps, with no hand-tuned program. What stays open is the OK/NOK line itself: it has no objective reference, so it is set on each line to what the customer counts as a defect.

## References

1. <a id="ref-1"></a>K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
2. <a id="ref-2"></a>S. Zagoruyko, N. Komodakis. *Wide Residual Networks.* BMVC 2016. [arXiv:1605.07146](https://arxiv.org/abs/1605.07146)
3. <a id="ref-3"></a>P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019. [doi:10.1109/CVPR.2019.00982](https://doi.org/10.1109/CVPR.2019.00982)
4. <a id="ref-4"></a>O. Sener, S. Savarese. *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR 2018. [arXiv:1708.00489](https://arxiv.org/abs/1708.00489)
5. <a id="ref-5"></a>J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848)
