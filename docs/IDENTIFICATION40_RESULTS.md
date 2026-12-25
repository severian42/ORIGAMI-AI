# Evolve 4.0 · What can a single observation reveal?

**On a fresh set of 64 generated systems, ORIGAMI reconstructed useful predictors for 63 with clean observations and 51 with noisy observations.** The most convincing evidence concerns small machines with hidden states. We could check every possible sequence mathematically after learning. For continuous systems a useful predictor frequently had the wrong number of coordinates.

[Reproduce the final studies](../examples/identification40/README.md) · [Interface and acceptance rules](IDENTIFICATION40.md) · [Simulators](../examples/identification40/systems.py)

## Decision and scope

Ship an optional system identification API. Keep scalar curve fitting opt-in. The learner induces transitions, selects a predictive dimension and fits transformations. It knows which types of explanation it can try. The experiment supports discovery of behavior inside that search space. It leaves open the invention of an arbitrary new mathematical family, transfer to a live device and improvement of an LLM's weights.

## What was hidden

The learner got three labels (`u`, `v`, `w`), a resettable terminal observation, a price function, a 2,400-unit allowance and an objective of predicting future observations. The separate worker received only replies, a policy name, a seed and a budget. It had no access through the interface to intermediate observations, source parameters, generator identity, hidden dimension, noise condition or final labels. Process separation is a protocol boundary, not a security sandbox. The same project designed both generators and learner. This is an internal study.

We fixed the criteria before scoring. Charge `1 + floor(length/5) + 1[v occurs]` per call, including repetitions, selection, verification and short protective checks. Evaluate the same 64 independent systems in clean and noisy conditions. Noise was a 10% independent bit flip or additive Gaussian measurement noise with SD 0.01, paired across policies by system, input and repetition. Each executable and its measurements were sealed before scoring. The final 256 distinct sequences per system comprised 128 each at lengths 36 and 64. We checked for overlap with every measurement. Some paid checks also reach length 64, so this tests new sequences within a verified horizon.

Count one solve per system only if the learner accepted the program and it predicted all bits correctly, or its numeric RMSE divided by `max(0.01, SD of clean test targets)` was at most 0.15. Evaluate against clean targets in both conditions. Abstentions count as failures. The feasibility target was 75% clean. The comparison required at least five percentage points over the strongest rival with a positive lower paired 95% bound. Resample systems within each generator group 10,000 times. The 256 sequences are repeated observations of one system.

## First failure and fresh evaluation

The initial version solved 58/64 clean and 48/64 noisy. It admitted 61 and 52 respectively, including three clean and four noisy mistakes. An extra pair exposed the failure sharply. Both simulators answer whether the final command is `v` through step 32. One flips the answer thereafter. Short checks admitted that model and **all 256 long predictions were wrong**.

We kept those records, added paid checks up to the requested horizon, more short branches and cycles, a cheap screen for noisy counterexamples and rejection of unfinished state splits. We locked the revision and generated 64 new systems from the same populations. Changes between panels cannot be attributed to a single fix. The delayed example is now a regression test. The revised gate declined it and accepted its ordinary twin. Six reused Python `fnmatchcase` patterns also passed. These eight fixtures are outside the primary denominator.

| Fresh systems | Clean solved | Noisy solved |
|---|---:|---:|
| Finite machines with 3–12 states, cycles and irreversible operations | 20/20 | 9/20 |
| Stable affine transformations, 1–4 dimensions | 16/16 | 16/16 |
| Nonlinear transformations with square terms, 1–2 dimensions | 16/16 | 16/16 |
| Reversible signed grid programs, two dimensions | 11/12 | 10/12 |
| **Total** | **63/64** | **51/64** |

All remaining cases were declined. No admitted program failed the final criterion on this panel. A later stress test below did expose another false admission.

### Which structure was recovered?

**Finite systems.** Starting at the true and learned initial states, follow every command from every reachable pair. If outputs agree on all such pairs, every finite input yields the same bit by induction on its length. The evaluator did this for all 20 clean and all nine admitted noisy finite machines. A second implementation refined output classes on the union of both graphs and agreed. State counts matched the minimal observable counts. This equivalence uses privileged simulator access only after fitting and applies to the recovered tables. The API still limits predictions to the requested horizon.

**Continuous systems.** The selected dimension matched the simulator on 30/32 clean and 7/32 noisy systems, although all 32 met the predictive threshold in both conditions. Clean fits chose affine models on 15/16 affine sources and quadratic models on 16/16 nonlinear sources. With noise these counts fell to 10/16 and 11/16. Rotations, weakly observable coordinates and redundant features can obscure the generating dimension. An accurate fit alone does not identify the internal implementation.

## What explained performance?

| Method | Clean solved | Noisy solved | Total units clean / noisy | Fit seconds clean / noisy |
|---|---:|---:|---:|---:|
| Integrated | 63 | 51 | 126,923 / 140,546 | 4.61 / 5.24 |
| Same options, ignore prices when ordering queries | 63 | 51 | 126,984 / 140,510 | 4.50 / 5.24 |
| Conventional active finite learner or SVD polynomial fit | 52 | 39 | 114,135 / 124,031 | 1.05 / 1.58 |
| Linear predictive fit only | 35 | 33 | 142,784 / 142,879 | 1.24 / 1.85 |
| Fixed repeated voting for noisy bits | — | 43 | — / 142,277 | — / 5.25 |

All rows have 64 opportunities per reported condition, with the same per-system observation cap. Times sum worker fitting and endpoint calls on an Apple M4 Max CPU, excluding final scoring, startup and independent audit. The conventional arm uses less time and spends less. This is an equal allowance comparison with no wall-clock match.

- **No win over the strongest control.** Price-aware ordering tied ignoring price, with negligible spend differences. The paired interval was zero in both conditions. More elaborate price optimization has no demonstrated benefit on this tariff.
- **Prior knowledge mattered.** All 11 additional clean solves over the conventional arm were grid systems covered by the specialized 3.9 solver. A grid-only arm solved 11 clean and 10 noisy grid cases. The conventional comparison changes multiple features, so credit for the full difference cannot go to a new geometry technique.
- **Noise handling helped here.** The integrated policy beat fixed voting by 8/64 on the noisy panel, a paired gain of 12.5 points with a 95% interval of 4.7 to 21.9 points. The voting control changes both repetition and noisy screening. Eleven noisy finite machines remained unresolved.

Across the two main panels, [check.py](../examples/identification40/check.py) rechecked 1,424 fits and 893,696 logged observations, including controls. A separate interpreter reproduced 61,952 accepted integrated predictions, including stress cases. The audit shares the observation generator. It is a cross-check of execution and accounting, not independent external replication.

## Could the learner cope with missing formulas?

A separate locked experiment used 48 new clean scalar systems with unfamiliar equations. The current reading itself was sufficient state. Every method received **identical measurements**, checked sequence by sequence. Same allowance and final criterion.

| Generator | Default | Add learned curves | Ordinary interpolation |
|---|---:|---:|---:|
| Oscillatory | 11/12 | 12/12 | 12/12 |
| Fractional saturation | 12/12 | 12/12 | 12/12 |
| Irregular smooth functions | 0/12 | 0/12 | 0/12 |
| Threshold | 6/12 | 10/12 | 10/12 |
| **Total** | **29/48** | **34/48** | **34/48** |

Curve expansion includes ordinary interpolation among its choices. Both admitted 35 systems. One threshold fit passed internal checks but failed the independent test with normalized error 0.161. Irregular smooth systems defeated all three methods. Approximating a function from its effects is possible without knowing its formula. The data do not establish a special advantage over interpolation.

## Can later experiments teach new operations?

A six-page kiosk and a continuous level control each learned four more named commands over two rounds. Base identification cost 379 and 1,001 unit-price calls. Extending them used 98 + 92 and 320 + 320 further calls respectively. A second implementation scored 1,024 mixed sequences of length 48. All met absolute error below `1e−7`. No prior prediction changed by more than `1e−8` across 1,024 comparisons. All 13 tested order swaps with different outcomes were correctly distinguished.

The kiosk learned permutations, merges and a reset. The level control combined affine, constant and quadratic operations. The simulators executed supplied phrases such as “square the setting”. The learner acquired their effects. Two fixtures give limited evidence for cumulative grounding and none for interpreting arbitrary prose without help.

**Next independent test.** Have a separate developer supply a resettable simulator with undisclosed delayed memory and genuinely different operations. Give each policy the same cost limit, reserve long adversarial sequences and judge both abstention and error. The practical question is whether an additional observation can resolve histories that otherwise look identical.
