# Classic V5 inspection vs PatchCore (jagermeister)

||Good caps passed|Bad caps rejected|
|-|-|-|
|Classic V5 program (≈50 steps, incl. segmentation)|11/11 (100%)|1/224 (0.4%)|
|**PatchCore (5 steps, 36 good caps in bank)**|**11/11 (100%)**|**141/224 (63%)**|

|#|V5 step|What it does|
|-|-|-|
|1|`GRAYSCALE`|Gray image|
|2|`CIRCLE_FINDER`|Finds the cap|
|3|`CIRCULAR_PATTERN_MATCHER`|Finds the print's angle|
|4|`ROTATE`|Turns the cap upright|
|**5**|**Neuron step with `jagermeister_v1.onnx`**|**PatchCore: good or bad, a score and a heat map**|

The classic (feature-engineered) program, as set up in V5 for this cap:

|#|V5 step|What it does|
|-|-|-|
|1|Grayscale Circle|Gray image for finding the cap|
|2|Grayscale Pattern|Gray image for finding the print|
|3|Circle Finder|Finds the cap|
|4|Circular Pattern Matcher|Finds the print's rough angle|
|5|Rotate Rough|Turns the cap roughly upright|
|6|Pattern Matcher Left|Finds a reference point on the left of the print|
|7|Pattern Matcher Right|Finds a reference point on the right of the print|
|8|Locator Combiner|Combines both points into one position|
|9|Calculator|Computes the exact angle and offset|
|10|Rotate Color|Turns the color image to that exact position|
|11|Print Inspector|Compares the print with the taught average (wizard)|
|12|Default Region Center|Segmented region: tolerances for blobs counted and pixel area|
|13|Default Region In|Segmented region: tolerances for blobs counted and pixel area|
|14|Default Region Out|Segmented region: tolerances for blobs counted and pixel area|
|15|Background Color|Tolerances for color difference and Delta E|

The Print Inspector has a wizard: the operator goes through the good caps and the step learns their average print. Each region (center, in, out, background) then gets its own tolerances, which have to be set by hand.



