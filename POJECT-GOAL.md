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
