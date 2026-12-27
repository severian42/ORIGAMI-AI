# Evolve 6.3 · What should a new lesson change?

[Use the engine](EVOLVE63.md) · [Reproduce locally](../examples/arc63/README.md)

**The joint claim failed.** Adaptive consolidation solved 1,271 of 1,920 opposing pairs on the final shared receiver. The two independently trained alternatives solved 1,148 and 1,209. With the same selective updates, memory alone scored 1,262 and equal averaging scored 1,272. The adaptive controller lost 46 earlier correct answers. We cannot claim that the adaptive mixture is superior or prevents forgetting.

## The main result is about where to apply a change

Three comparisons hold the learned experts fixed and change the set of allowed updates. A global replacement has to work for every request. The selective controller can also propose using the new reader just for requests that resemble the current lesson, leaving the older receiver available elsewhere. Both face the same checks and vetoes.

| Answer source | Global replacements only | Can also update selectively | Difference |
| --- | ---: | ---: | ---: |
| Dynamic Engram | 938 | 1,262 | +324 pairs |
| LoRA | 928 | 1,216 | +288 pairs |
| Adaptive controller | 1,118 | 1,271 | +153 pairs |

The last difference is +7.97 percentage points, descriptive paired 95% interval [+3.70, +12.40]. The six stream differences were +47, +50, +14, +27, +5 and +10. Allowing a partial change also increased the number of accepted lessons from 59 to 89. This measures the full selection policy including more proposals. It does not isolate the superiority of a particular similarity function over other region classifiers.

## Equal computation and independent alternatives

The first set of comparisons changes only the decision rule for a shared, fixed computation. Every policy can use the same candidate states, calibration observations and protection budget. The logged shared prediction pass computes all trained experts. This measures the effect of using their information. Standalone costs differ, especially when no LoRA is trained.

| Policy | Qwen / 960 | SmolLM / 960 | Final / 1,920 | Immediate / 1,920 | Old losses at any later stage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen A/B receiver | 158 | 258 | 416 | 416 | 0 / 1,659 |
| Dynamic Engram with region checks | 637 | 625 | 1,262 | 1,275 | 36 / 2,332 |
| LoRA with region checks | 628 | 588 | 1,216 | 1,219 | 51 / 2,317 |
| Select either expert on checks | 635 | 612 | 1,247 | 1,261 | 48 / 2,326 |
| Equal average with region checks | 646 | 626 | **1,272** | 1,278 | 48 / 2,327 |
| Fitted global weight | 638 | 630 | 1,268 | 1,271 | 53 / 2,327 |
| Local weight only | 636 | 624 | 1,260 | 1,274 | 57 / 2,336 |
| Permuted calibration relations | 632 | 622 | 1,254 | 1,265 | 45 / 2,329 |
| Adaptive without request-specific mixture | 642 | 626 | 1,268 | 1,273 | 44 / 2,336 |
| **Adaptive consolidation** | **650** | **621** | **1,271** | **1,279** | **46 / 2,341** |
| Independent direct Engram, 18 teaching pairs | 611 | 537 | 1,148 | 1,110 | 36 / 2,183 |
| Independent LoRA, 18 pairs and 64 steps | 599 | 610 | 1,209 | 1,150 | 61 / 2,213 |

Qwen means Qwen2.5-0.5B and SmolLM means SmolLM2-360M. The direct and longer LoRA alternatives train independently under the same five-second maximum. They have no region selector. They use six additional teaching pairs in place of mixture calibration. Both their training and acceptance policies differ from the shared controls.

| Adaptive minus comparator | Net pairs | Percentage points | Descriptive paired 95% interval |
| --- | ---: | ---: | ---: |
| Matched memory | +9 | +0.47 | [−1.98, +3.02] |
| Matched LoRA | +55 | +2.86 | [+1.30, +4.48] |
| Equal average | −1 | −0.05 | [−0.47, +0.31] |
| Independent direct memory | +123 | +6.41 | [−0.36, +12.86] |
| Independent longer LoRA | +62 | +3.23 | [−0.10, +6.72] |

The primary rule required at least three percentage points over each of the four single-source comparisons, a positive difference for each backbone, positive lower resampling endpoints, no immediate acquisition deficit and zero later losses. The four linked exposures of a pair are kept together. Intervals enumerate all 46,656 ordered resamples of the six parent streams. The sample of streams is small. Intervals are descriptive and multiple exploratory comparisons share these data.

## Which relationships transferred?

| Test group | Adaptive | Memory with regions | LoRA with regions | Equal average |
| --- | ---: | ---: | ---: | ---: |
| BANKING77 contrasts / 640 | 601 | 591 | 566 | 602 |
| CLINC contrasts / 640 | 585 | 564 | 575 | 582 |
| Language judgments / 320 | 53 | 65 | 47 | 53 |
| Constructed role changes / 320 | 32 | 42 | 28 | 35 |

Performance was concentrated in intent classification. The combined controller passed 19/80 PAWS paraphrase pairs, 13/80 WiC meaning pairs, 6/80 WinoGrande pairs and 15/80 entailment pairs. On the four constructed tasks with new phrasing, it passed 8 ownership, 8 ordering, 9 supervision and 7 route pairs out of 80 each. Two independent fair coin flips would average 25% complete pairs. The two harder groups fell below that reference. This is evidence against broad relational generalization under this teaching budget.

The two hard groups each contained **225 of 320 pairs where the engine gave the same answer to both opposing requests**. In the constructed group the engine was right on only 289/640 individual requests, down from the frozen model's 336/640. A forced ranking that could see both sides would place the correct A prompt above the B prompt on only 149/320 constructed pairs. The hidden problem extends beyond a poorly chosen threshold. Ranking is a diagnostic and never a production input.

## Did the learned mixture help?

Of 96 lesson decisions, 41 chose local weights, 17 memory, 13 LoRA, 12 averaging, six a global fitted coefficient and seven preservation. A locally weighted answer and a region-limited update are separate operations. A global update can contain a request-specific mixture, and a memory-only update can apply selectively.

Of 3,840 final individual answers, 2,192 used a nontrivial mixture with both coefficients strictly positive. There were 3,081 correct answers (80.23%). Of the 605 cases where the matched single-source policies differed, adaptive got 327 right. They have different promotion histories. Some of the hybrid's gains and losses therefore come from different decisions retained earlier.

To isolate the coefficient itself, we forced each newly fitted candidate on the current lesson before any admission decision. Memory solved 1,311 pairs, LoRA 1,250, equal mixing 1,299, global mixing 1,293, local mixing 1,297 and permuted local correction 1,276. Local weighting beat permuting the calibration relationships by 21 pairs. On 502 individual disagreements local weighting picked 261 correctly, averaging 260 and the permuted version 241. Removing the local option from the full adaptive controller cost only three final pairs. The improvement over the negative control does not establish superiority over a conventional blend.

## What was forgotten?

We follow every initially correct external answer on a lesson with at least one remaining update. This includes answers after a veto. A later recovery never erases an earlier failure. On Qwen the adaptive path lost 26/1,170 at least once. On SmolLM it lost 20/1,171. In total 38 of the 46 remained wrong at the end. Among the 911 eligible answers newly fixed relative to the original model, 30 later failed. The corresponding counts were 27/890 for matched memory and 20/906 for matched LoRA. These are different sets of examples.

The protection panel itself lost zero previously correct answers at admission. On new requests, 39 first losses followed whole-receiver replacements and seven followed regional updates. There were 33 of each after the first opportunity, plus six vetoes. These choices occurred on different inputs, so this comparison is observational. Relative to the frozen baseline, 332 previously correct answers were wrong at the end, including changes during initial acquisition. Global competence outside these tasks was not measured.

### What the decision means in practice

For a new binary workflow start by checking the memory-only regional policy and the equal mixture. Require a domain-specific reason to pay for adaptive routing. Version pinning is available for known historical rules. It uses explicit caller knowledge and is excluded from the autonomous results.

The next useful experiment would separate a **change of rule** from a **change in wording** under deliberately similar contexts. Give the system the same words under two distinct policies, vary only the evidence that disambiguates them and evaluate whether the update boundary follows that evidence. This tests a failure of access that an average score on intent classification cannot diagnose.

## What the API costs

All times are cumulative wall seconds on the same laptop. Serving counts the 40 new prompts per stage, batched. Rechecking old answers for the external audit is separate. The shared comparison spent 73.03 seconds fitting and evaluating the whole candidate pool. Serving every controlled option together took 15.38 seconds for those requests. That is a common computation for attribution. It overstates the work necessary for many standalone policies.

After locking the study we reran each of the first three public strategies separately, including training and verification. Their full histories reproduced all 28,800 shared decisions. A further 960 queries per strategy were pinned to the first version after lesson four and matched the original binary decisions. Pinning uses a version hint, so none of those results count toward autonomous retention.

| Policy | Fit and protection | Serving | Total |
| --- | ---: | ---: | ---: |
| Memory with regions, no gradient updates | 19.96 | 9.57 | 29.53 |
| LoRA with regions | 82.77 | 14.21 | 96.99 |
| Adaptive consolidation | 89.51 | 14.14 | 103.65 |
| Independent direct memory in primary study | 17.75 | 10.33 | 28.09 |
| Independent longer LoRA in primary study | 78.14 | 11.76 | 89.90 |

These are serial measurements, one timing per traversal. No idle padding. The training alternatives have the same five-second ceiling per lesson, different actual work and different serving costs. Model loading, installation, data preparation, archiving and the one-time experimental replay are separate. There is no claim of equal FLOPs or comparable speed across devices.

## Reproducibility and cost

We used a local M4 Max with Python 3.12, MLX 0.32.5 and mlx-lm 0.32.2. The dense checkpoints were Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` and SmolLM2-360M revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`.

- Six streams of four tasks were each run forward and backward, with seeds 631 and 947. The same tasks, examples and answer contract were used for both models. There were **480 distinct external pairs**, each seen four times. No task ID or partner answer was supplied. Within each task the queries were shuffled and their pairing restored for grading. External inputs never reached training, selection or the checker.
- Per lesson the engine used 12 teaching, six calibration, eight protection and 20 external pairs with externally provided labels. All 2,208 prompts passed normalized text and model token disjointness checks. Exact normalized inputs differ from the 6.1 and 6.2 panels, although these datasets have been used before. Synthetic pairs change wording. Most public pairs are opposing labels drawn from a dataset, with no guarantee they differ in just one causal feature.
- A shared base prefix feeds the memory and the last two LoRA blocks. Each update tries two AdamW trajectories, one fresh at 0.002 and one warm when available at 0.0007, for 24 updates apiece. The warm branch inherits the last calibration winner even after a serving veto. Moments restart. Eight paired contrasts are drawn per batch. Steps 8, 16 and 24 compete on accumulated calibration cases by individual count plus twice complete pairs with logistic loss breaking ties. The 32-step standalone trajectories compete at 10, 21 and 32 on checks with the protection gate and warm starts from accepted states. Across both protocols the experiment made 10,752 optimizer updates.
- The five-second per-method cap includes encoding, fitting and checking after model load. The longest stage took 2.17 seconds for the shared trial, 2.07 for longer LoRA and 0.55 for direct memory. All stages completed. The run took 177.53 seconds including 7.31 seconds of shared setup and study overhead. The separate audit took 185.78 seconds including replay, old-task scoring and new-request serving. Storage and model downloads are outside the comparison.
- Training and scoring used separate processes. All four fit ledgers were sealed before external scoring. Every selected weight file, protection decision and public prediction was checked on replay. A separate implementation recomputed 150 aggregate outcome counts from the raw margins. Frozen-prefix features matched ordinary forward passes exactly on the smoke test, and the cached LoRA margin discrepancy stayed below 0.00001.
- This is an incremental binary classification study with externally checked examples. There is no autonomous label generation, general generation benchmark or claim of parameter-level fusion. A protection veto is a measured decision on a finite panel. It does not provide a mathematical guarantee against forgetting.
