# Can two separately learned skills work together?

[How to use it](EVOLVE70.md) · [Reproduction scripts](../examples/latent70/README.md) · [Earlier discrete transport](EVOLVE69_RESULTS.md)

**Yes, for a structured matching task.** Both frozen models could pick a handler for a new combination of requests. The only information about those requests entering the final decoder pass was continuous. The paired examples significantly shaped what the system could distinguish. Direct cosine matching was competitive and cheaper. Use it first if you only need to choose a record.

## A case where one skill is guaranteed to fail

A handler specializes in two different kinds of request. Each specialty alone leaves two possible handlers. Show all four combinations of two alternatives in each field, then change just one part of the request at a time. The only way to answer all four correctly is to use information about both. Reassign every handler's name and repeat.

The texts are real English utterances from BANKING77 and CLINC150. Pairing independent requests, assigning handlers and remapping the names are experimental constructions. This is a test of matching two fields, outside either dataset's standard benchmark. There is no requirement that one request logically imply the other.

## Results

Each cell in the first two numeric columns is out of 768 answers per frozen base model. Each row uses 192 groups of four decisions, including repeats and remappings. Random independent choice would average 25% per answer.

| Test | Qwen2.5-0.5B | SmolLM2-360M | All four right, Qwen / SmolLM | Both name assignments right, out of 384 |
| --- | ---: | ---: | ---: | ---: |
| New combinations, familiar topics | 715 (93.1%) | 685 (89.2%) | 165 / 152 | 355 / 342 |
| Neither topic seen in fitting | 574 (74.7%) | 549 (71.5%) | 94 / 92 | 278 / 269 |

The final token must win over the **whole vocabulary**. An off-list token or tied maximum scores zero. There were 1 and 0 off-list predictions on familiar topics, then 3 and 1 on new topics. No title or class code was generated between skills. The final answer still has a discrete name.

### What caused the gains?

Exact accuracy in percent. Every internal row uses the same field texts, assignments and number of decoder positions. External methods reuse the source states and skip that decoder pass.

| Method | Familiar Qwen | Familiar SmolLM | New Qwen | New SmolLM |
| --- | ---: | ---: | ---: | ---: |
| **Paired maps through native attention** | **93.1** | **89.2** | **74.7** | **71.5** |
| Remove bank field | 48.7 | 48.2 | 43.8 | 43.2 |
| Remove CLINC field | 45.2 | 44.8 | 40.5 | 39.6 |
| Constant vectors | 25.0 | 25.0 | 25.0 | 25.0 |
| Same coordinate permutation on both sides | 93.1 | 89.5 | 74.9 | 71.0 |
| Permute one side only | 29.0 | 25.3 | 26.4 | 27.5 |
| Rank-matched PCA | 77.0 | 75.5 | 59.2 | 56.6 |
| Shift training partners by 17 pairs | 49.6 | 47.8 | 53.1 | 55.5 |
| One sign per field | 46.4 | 41.5 | 40.1 | 40.5 |
| Replace each vector with its nearest teaching vector | 91.7 | 90.4 | 47.8 | 46.4 |
| External cosine, same learned maps | 93.2 | 89.1 | 72.9 | 70.6 |
| External cosine, centered full features | 79.4 | 76.0 | 75.3 | 72.9 |

- **Each skill mattered.** Neither single-field control got all four right even once. Preserving relative coordinates kept accuracy within half a point. Breaking the alignment erased most of the benefit. Shifting partners keeps the same input texts and training cost. Some displaced partners may still share a topic.
- **The pair links helped at fixed rank.** Across the four columns, 95% paired intervals for the gain over PCA were [10.0, 22.7], [7.0, 21.1], [8.5, 22.8] and [10.0, 19.7] percentage points. All lower bounds against shifted links exceeded ten points.
- **Continuous transfer has limits.** Using the nearest teaching vector was competitive on familiar topics and fell sharply on new ones. A single sign is a weak discrete control. This comparison cannot exclude a better discrete interface. Full centered features were slightly ahead on new topics, with intervals compatible with either method winning.
- **Native attention earned no efficiency or accuracy claim.** The paired intervals against direct learned cosine were [−0.52, 0.26], [0, 0.39], [0.26, 3.65] and [−0.39, 2.47] points. Both paths implement closely related matching rules. A full-text prompt without paired supervision scored 25.9%, 12.5%, 24.0% and 9.8% with open output, and 28.1%, 26.3%, 27.2% and 26.2% when restricted to four names. That reference has different access and cost.

## What the model actually did

Each map learned a regularized paired projection from three depths of the frozen model. No joint examples entered either fit. The decoder received a fixed name template. We wrote continuous request queries and candidate keys in eight calibrated blocks, indexed from zero at 16–23 for Qwen and 22–29 for SmolLM. The existing value projections and language head produced the output. [The equation](EVOLVE70.md) makes the equal weighting of fields explicit. The developer supplies the field boundaries, matching objective and candidate descriptions.

In a separate check we captured actual rotary-adjusted attention, reconstructed the native computation and compared final states. Peak absolute discrepancy from the intended name logits was below 0.235 in the checked cases. With identical visible token IDs, the first new-topic group gave Lucy, Bob, Tom and Alice correctly on both models. Holding the second vector fixed and moving the first in sixteen normalized steps changed Lucy to Tom at step 13. This is a synthetic path between two observations.

The first familiar-topic group failed on both models. They returned Alice, Bob, Alice, Bob in place of Lucy, Tom, Alice, Bob. The same sweep never left Alice. Reliable routing of vectors does not guarantee useful distinctions.

## Evidence and budget

- **Inputs.** 2,688 distinct normalized utterances. We excluded texts from the preceding studies. Per field, 28 topics supplied 224 verified same-topic training pairs from 448 utterances. The fitter saw only the links. Another 28 topics supplied unfamiliar categories. In each stratum four topics per field were reserved for development and 24 for the final comparison. Each topic contributed eight fresh training-split reference texts and eight official test-split requests. Unseen means absent from our skill fitting. Pretraining exposure is unknown.
- **Selection.** Development compared ranks 16 and 31 and ridge values 0.03, 0.3, 3 and 30. We fixed 31 and 0.03 for both models. Synthetic routing calibration used 24 probes per candidate layer range with separate output names. We locked code, panel and criteria before scoring. The full comparison used MLX. A rerun from an installed wheel reproduced all decisions, stored vectors and map tensors. Map header order can vary.
- **Uncertainty.** Per model and stratum, 12 disjoint topic groups each contain eight repeats, two assignments and four crossings. We resampled the 12 groups together across arms 10,000 times with seed 70127. These descriptive percentile intervals do not represent 768 independent trials. The models use the same examples.
- **Criteria.** Both models in both strata cleared 65% exact, 25% complete, a 15-point advantage over either erasure and at most five points of change after shared permutation. Neither erasure yielded a complete case. Both also cleared five points over PCA and shifted links with positive lower bounds. The stronger criterion of three points over direct matching, positive lower bound and no extra time failed.
- **Costs.** The first run took 160 seconds for the whole matrix including controls. A cache-limited repeat took 104 seconds on the same Mac. For Qwen / SmolLM, first-run loading took 2.22 / 0.44 seconds, calibration 0.37 / 0.30, training input encoding 1.43 / 11.29, map fitting 0.048 / 0.047 and held-out encoding 2.40 / 5.53. After encoding and projection, native decoding took about 2.21 seconds per model over 1,536 answers versus under 1 ms for vectorized direct matching. Those last two figures exclude shared work. Each internal arm consumed 29,184 final-pass token positions per model. Cache pressure affected timing. No equal wall-clock advantage was demonstrated.
- **API checks.** Independently fitted the maps in reverse order, removed a skill and verified unchanged encodings for its neighbor. Installed MLX singleton requests matched the batch study on 384/384 cases for each of the native and direct methods. A PyTorch MPS run exposed a half-precision overflow with zero-padded SmolLM batches. We changed padding and excluded pad states before pooling, then verified finite features for every input on both models and matched all 32 native spot checks. This is a portability check. The full study was not rerun on PyTorch.

**Next decisive test.** Use records where the answer depends on the interaction of the fields, so adding two independent similarities cannot resolve the choice. Require a learned composition rule to generalize to unseen crossings and compare it against the same frozen features with a conventional interaction model. This experiment establishes a controlled two-field capability. It leaves automatic decomposition, order-sensitive reasoning and lasting changes in the base model open.
