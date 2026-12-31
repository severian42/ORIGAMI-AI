"""Offline fixture showing a model that distinguishes requests but misuses the signal."""

import numpy as np

from origami.evolve import contrast_profile
from origami.evolve.harness_scores import strategy_shift

# Actions in canonical order after scoring each request separately.
# 0 = count shipments, 1 = sum the units, 2 = list each quantity.
# A. How many deliveries arrived?  B. How many units arrived in total?
# Two formats for each question. These are illustrative logits, not model output.
targets = [[0, 1]]
scores = np.array([[[[5, 0, 1], [5, 0, 1]], [[3, 2, 0], [3, 1, 0]]]])
guided = scores + np.array([-2, 2, 0])

for name, data in [("plain", scores), ("guided", guided)]:
    result = contrast_profile(data, targets)[0]
    print(name, result.correct, "of 4", result.diagnosis, result.margins)

shift, share = strategy_shift(scores.reshape(-1, 3), guided.reshape(-1, 3))
print("Mean shift", shift, "shared fraction", share)
assert share == 1
assert contrast_profile(scores, targets)[0].separated
assert contrast_profile(guided, targets)[0].complete
