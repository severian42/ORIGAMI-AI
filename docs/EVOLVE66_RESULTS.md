# Evolve 6.6 · Can the model find the question that matters?

**Useful with a trusted checker. Autonomous open-ended consequence discovery remains unproven.** In a replay of [6.5](EVOLVE65_RESULTS.md), Evolve stopped some mistaken links between nearby actions. A simpler disagreement ranking stopped more. Removing the easy question cues largely erased the adaptive advantage.

[API and assumptions](EVOLVE66.md) · [Reproduce](../examples/consequence66/README.md)

## Which old mistakes would a check have stopped?

| Two reviews available | Qwen2.5-0.5B | SmolLM2-360M |
| --- | ---: | ---: |
| Previous false links among 60 changed actions | 40 | 52 |
| Confirmed counterexamples to those links, adaptive | 24 | 27 |
| Confirmed counterexamples, independent disagreement | 32 | 39 |
| Old false links still unchecked or unresolved with disagreement | 8 | 13 |

These are counterfactual vetoes of the packed 6.5 decisions. No memory or weights changed. The consequence log is an authored closed-world fixture. A lesson gets credit only if the event describes teaching. Watching someone swim alone earns no teaching record. Other reasonable log conventions can give different answers. These fixtures ignore participant order. A successful veto identifies a difference under that convention, without diagnosing the correct relation label.

## Search and prediction are separate

Thirty reused transfer families, two participant assignments each. Six additional families selected the conventional rival separately for each model. Every question bank contains four paired effects, exactly one of which separates the two actions. Keys, sentence order and polarity are randomized. The model sees no answers until it requests a review. Each review reveals both log entries. All rows below use the same frozen native profiles. Each model's readouts were calibrated on 202 COPA training effects. No learning on these transfer cases.

| Changed actions, out of 60 | Qwen | SmolLM |
| --- | ---: | ---: |
| Random expectation, one / two checks | 15 / 30 | 15 / 30 |
| Adaptive, one / two checks | 20 / 40 | 18 / 33 |
| Adaptive with no calibration, two | 30 | 31 |
| Same mixture without feedback | 35 | 32 |
| Mean forward likelihood | 26 | 30 |
| Total forward likelihood | 27 | 34 |
| Inverse likelihood | 28 | 31 |
| Label-order contrast | 43 | 35 |
| Word overlap | 36 | 36 |
| Uncertainty | 48 | 37 |
| Joint probability gap | 49 | 34 |
| Independent disagreement | 49 | 43 |
| Adaptive found the check and predicted both outcomes | **9** | **17** |

Adaptive spent 100 and 102 reviews out of 120 available. Disagreement spent 92 and 93. In the loan versus gift cases both models found the decisive field twice. Qwen predicted identical outcomes on that field both times. SmolLM forecast both correctly. Qwen's first checks and SmolLM's first checks found 20 and 18 differences. The second checks added 20 and 15, of which changing the weights after feedback accounted for a net five and one.

The primary adaptive hit rate was 66.7% (95% family bootstrap 51.7–81.7%) and 55.0% (40.0–70.0%). Compared with the development pick (total forward for Qwen, mean forward for SmolLM), paired changes were +21.7 points [0.0, 41.7] and +5.0 [−15.0, 25.0]. The locked two-model targets required a gain of at least ten points over random and five over the selected rival, each with a positive lower interval. Neither joint claim passed. The disagreement result is a comparison observed after opening the panel. It needs a fresh prospective test. Intervals use 10,000 resamples of 30 families with both assignments kept together. They exclude uncertainty in the model and the choice of the six development families.

The verifier returned unresolved on all 60 inverse-wording controls per model, including role swaps outside this receiver's scope. It also did so with all separating questions removed and with one answer withheld throughout. This checks the gate given a correct observer. It gives no estimate of protection against an incorrect observer.

## When shortcuts stop working

**Fixed banks.** Each paragraph describes four events. Exactly one changes while the other three are reworded. Across four trials the same four substantive questions and reference paragraph stay fixed, and each question becomes decisive once. There are 30 overlapping banks. A fixed two-question ranking reaches 60/120.

| Found within two checks, out of 120 | Qwen | SmolLM |
| --- | ---: | ---: |
| Adaptive | 60 | 63 |
| Static mixture | 63 | 63 |
| Independent disagreement | 74 | 71 |
| Total forward likelihood | 77 | 66 |
| Largest clause wording differences | 17 | 17 |
| Smallest clause wording differences, exploratory | 103 | 103 |

The inverse paraphrases often changed more words than the different action. Simply inverting the clause baseline after seeing this did exceptionally well. It uses clause alignment. Treat this as evidence of fixture bias. A text-only shortcut remains even in this harder test.

**Relative transfer.** Among adaptive hits in the original study, the relative order of the scores was correct for 32/40 and 27/33. This finding was exploratory and conditioned on hits. We then locked a separate ledger test, scoring the true changed field even if it was never selected. Four transfers share the same names. Exactly one reverses. SQLite computes the resulting balances using the fixture transactions. It checks arithmetic independently, while English-to-transaction correspondence comes from the author.

| Mirrored ledger | Qwen | SmolLM |
| --- | ---: | ---: |
| Higher score on the correct side | 33/48 | 28/48 |
| Both absolute decisions correct | 8/48 | 3/48 |
| Correct relative order on both mirrored trials | 12/24 | 12/24 |
| Found within two and ordered correctly | 21/48 | 15/48 |
| Structural control, choose second mentioned recipient | 26/48 | 26/48 |

A changed-clause comparison identified the relevant item on all 48, because the other clauses stayed identical. Neither model passed the target of 32/48 relative and 16/24 mirrored successes together. Constructions share six banks.

## Executable and public checks

**Hidden catalog thresholds.** Given four candidate attributes, the reader ranked axes from a policy description before any calls. SQLite executed two parameterized rules at each new integer point. Twenty-four rule changes increased one hidden threshold by one. Each permitted ten paired checks against a 128-point domain. An exhaustive audit identified exactly one witness in every changed case and none in eight unchanged cases. All confirmed witnesses matched enumeration. No thresholds or future checks were prompt inputs.

| Verified products found, out of 24 | Qwen | SmolLM |
| --- | ---: | ---: |
| Adaptive ranking and bisection | 14 | 14 |
| Disagreement and bisection | 15 | 15 |
| Forward ranking and bisection | 7 | 20 |
| Fixed axes and bisection | 9 | 9 |
| Random axis order and bisection, exact expectation | 12 | 12 |
| Adaptive ranking and a fixed five-point grid per axis | 1 | 2 |

The adaptive runs spent 190 and 176 paired checks on changed rows. The grid spent 238 and 233. The reliable mechanism here is feedback-guided integer search once a useful axis is inspected. Simple bisection supplies that part. This test provides no clear evidence of a unique neural advantage. It assumes monotonicity and a supplied schema.

**COPA.** On all 48 validation effect questions, the joint readout answered 39 and 35 correctly, the initial mixture 38 and 35, and mean forward likelihood 33 and 35. Each example supplies two possible effects. No search and no external action. These are effect-only validation results, outside the full benchmark protocol. Earlier project work used the corpus. [Original task](https://commonsensereasoning.org/2011/papers/Roemmele.pdf)

## Compute and decision

Frozen MLX 0.32.5 and mlx-lm 0.32.2. Setup was 1.78 / 0.33 seconds in run order. A calibration pass cost 1,212 sequences, 38,724 / 43,884 padded positions and 2.95 / 3.13 seconds. Development measurements took 2.52 / 2.62 seconds. The study repeated calibration and checked equality before testing. The 120 main and control cases cost 5,760 sequences, 111,848 / 119,112 real input tokens and 162,912 / 186,240 padded positions. All rankings and control replays shared those reads. Elapsed time was 13.30 / 14.44 seconds. The public check took 0.77 / 0.79 seconds, catalog 5.09 / 5.11, rotating banks 28.21 / 28.24 and ledger 10.85 / 11.08, excluding setup and calibration.

For the 60 changed-action rows, an alternating warm timing run compared full verification against standalone forward ranking with its own packing. Full verification used 48 sequences per row and took 6.13 / 6.24 seconds. Forward scoring used 16 and took 1.70 / 1.67. Its hits were 28 / 30. Qwen's independently packed run changed one hit relative to the locked shared panel. Keep batching fixed for exact replay. The cheap timing excludes the dictionary lookup and uses no fit. Real external calls can dominate these local timings. A two-credit ceiling equalizes the maximum reviews, not end-to-end compute.

**Use it to ask for evidence before a costly merge.** Keep the verifier opt-in. The most informative next test is an independently maintained application with genuine old and new policies, ambiguous language and hidden transaction logs. Freeze the disagreement policy against a structural comparator before seeing those logs. Measure wrong vetoes when the observer itself has missing or stale information.

## What if we already audited the old service?

**Exploratory follow-up with extra access.** In each of the ten catalog misses per model, substituting the first policy for the second preserved every answer the reader had checked. In the first case both models spent all ten checks on warranty and sales. A product with customer rating 9, and the other fields at 31, passed only the second service. Without an actual test of that difference, the transcript was consistent with identical behavior.

We then let the engine query the first service alone before comparing versions. It learned and explicitly checked each adjacent failing and passing pair. This cost 480 single-service reads for 24 changed cases and 160 for eight equal controls. On reuse it tested those points against both services, with eight paired checks available per case.

| With previously measured cutoffs | Qwen | SmolLM | Fixed axis order |
| --- | ---: | ---: | ---: |
| Confirmed changes | 24/24 | 24/24 | 24/24 |
| Paired checks to find them | 102 | 94 | 128 |
| Spurious witnesses on equal controls | 0/8 | 0/8 | 0/8 |
| Paired checks for those controls | 64 | 64 | 64 |

The cutoffs explain coverage. Learned ranking saved 26 and 34 paired calls against this fixed order on the changed fixtures. A fixed order needs no decoder. Whether ranking is worth it depends on the cost of a real service call. A one-time comparison from scratch costs substantially more with capture. Do not compare 24/24 directly with the cold search as an equal-cost gain. The catalog panel contains four simple monotone axes and no interacting exceptions.

[Run the follow-up](../examples/consequence66/boundaries.py) · [API and assumptions](EVOLVE66.md#save-an-audited-rule-for-the-next-change)
