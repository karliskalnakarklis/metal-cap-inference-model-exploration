# Operator Retraining Solution for IMD Vista

A retraining solution (MLOps) used by the operator of the vision system.

## Approach

The model is trained on good caps only. Defects are not learned as a class. They are detected as deviation from the golden reference. This is a one-class (cold-start) setup.

## Operator Sequence

1. The operator starts the line.
2. The first caps go by without inference.
3. The operator pulls out the golden ones.
4. The reference bank is built. This is a forward pass, not training.
5. The model is deployed with a conservative threshold.
6. The operator reviews only the caps scoring near the threshold. Confirmed good caps join the bank. Confirmed bad caps join the validation set.
7. Steps 5 and 6 repeat until the review band is quiet and the escape rate on the held-out set is acceptable. The bank and threshold are then frozen and deployed.

Acceptable defects are set by example. If the operator judges a given smear shippable, that cap enters the bank and anything worse than it is rejected. The threshold sets overall strictness. The exemplars shape what kind of deviation is tolerated.

## Requirements

- 5 to 10 ms inference per cap. The line runs roughly 1600 caps per minute.
- Inference runs locally on a machine with a graphics card.

## Architecture

PatchCore is the method. It holds a frozen base model shared across every cap design, plus one reference bank per design. The two together form the inference model for that design.

```
                           cap image
                           |
                           v
    +---------------------------------------------+
    |              PATCHCORE (method)             |
    |                                             |
    |         +-------------------------+         |
    |         |        BASE MODEL       |         |
    |         |         (frozen)        |         |
    |         +-------------------------+         |
    |                     |                       |
    |                     v                       |
    |         +-------------------------+         |
    |         |        CAP DESIGN       |         |
    |         |      reference bank     |         |
    |         +-------------------------+         |
    |                                             |
    +---------------------------------------------+
                           |
                           v
                    INFERENCE MODEL
```

The base model turns pixels into patch features, a grid of vectors each describing a small region of the cap. The bank holds those features for the design's golden caps. An incoming cap is matched against the bank, giving a heat map of where it deviates and a score taken from the worst region.

Adding a cap design means collecting its golden caps and building one more bank. The base model is untouched.

## Current Progress

In the data directory I have manually sorted images that look OK and that look NOK similar to how an operator would. The good/bad in the filenames can be completely ignored it is fake information.

I have prepared this readme file with the method in my opinion easiest to use for the operator and most likely to work.



