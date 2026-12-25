# Can a frozen model support a better receiver?

[Use the API](SYNTHESIS37.md) · [Reproduce both studies](../examples/synthesis37/README.md) · [Recount outcomes](../examples/synthesis37/verify37.py)

**Two of sixteen proposals passed.** Both were spatial tasks in the selective follow-up. They used input embeddings. A small word-count classifier came close. No language-task replacement passed all checks.

## Reading the measurements

**Existing** is the development leader among all eight frozen score readouts from 3.6. All readouts use the same two prompts at inference. A new format permits no choice between templates. We exclude fine-tuned weights here. These studies address a different question from the [earlier comparison with adapter training](RECEIVER36_RESULTS.md). Their accuracy numbers cannot be compared directly.

**Conventional** uses a matched search over ordinary ridge probes including polynomial interactions. **Proposed** is the selected new transformation before verification. **Gated** is the actual decision after an independent screen, falling back to Existing for rejected candidates. A pass retains a classifier in the local session only. Nothing is deployed.

Tables count individual question orientations. Each source is tested twice on both models. **Fixed** and **Broke** compare the proposed answer with Existing. **New** counts the narrower set where all eight frozen readouts miss that orientation. This set can be empty. A recovery here is specific to this menu and input. Even a deliberately corrupted model occasionally hits by chance. The headline metric is net accuracy with the previously registered vetoes.

## 1 · Replace the readout for a whole task

The existing reader stayed below the 90% development criterion in every cell. Every new candidate improved development accuracy. Only two passed the gain check in a new format and **none passed preservation**. The counterfactual replacements fixed 750 individual decisions, broke 948 and recovered 113 of 484 orientations all eight existing readouts had missed. The proposed macro difference was −2.73 percentage points against the existing method, with a paired 95% interval from −4.46 to −0.99. The gate retained the existing method in all eight cases.

The failure on SmolLM3 sentiment is informative. The new reader improved the verification format by 13.54 points but lost 14 previously correct protected decisions and dropped 11.70 points on the last format. One successful rephrasing is insufficient evidence of generality.

The input embedding control reached 67.64%, above the contextual proposal at 59.07%. The proposed search beat the 96-setting comparator, but its gain over the 48-setting conventional subset was only 0.14 points. Removing the projection from the selected recipe cost just 0.21 points with an interval spanning zero. Misaligning the teaching formats cost 3.46 points. A deliberately broken fit does not establish a unique advantage over a simpler intact one.

In this table a plus sign marks a projection removing directions that vary across the two teaching formats. `first` reads the first prompt's last state, `last` both final states, `mean` both pooled contextual states, and `joint` both channels. `Dev Δ` and `Verify Δ` are proposal gains in percentage points. Guard losses use previously correct individual answers as the denominator.

| Challenge | Sources | Existing | Conventional | Proposed | Gated | Fixed | Broke | All missed, recovered / total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 · MRPC | 408 | 68.38 | 67.65 | 68.63 | 68.38 | 42 | 40 | 0 / 0 |
| Qwen3 · Routes | 256 | 55.86 | 53.52 | 54.30 | 55.86 | 62 | 70 | 47 / 180 |
| Qwen3 · RTE | 277 | 45.49 | 51.62 | 54.87 | 45.49 | 184 | 132 | 0 / 0 |
| Qwen3 · SST-2 | 872 | 65.83 | 70.18 | 70.18 | 65.83 | 208 | 132 | 3 / 57 |
| SmolLM3 · MRPC | 408 | 68.38 | 53.68 | 68.14 | 68.38 | 0 | 2 | 0 / 0 |
| SmolLM3 · Routes | 256 | 53.12 | 30.47 | 30.47 | 53.12 | 44 | 160 | 28 / 193 |
| SmolLM3 · RTE | 277 | 48.01 | 49.10 | 48.38 | 48.01 | 120 | 118 | 26 / 37 |
| SmolLM3 · SST-2 | 872 | 89.33 | 77.64 | 77.64 | 89.33 | 90 | 294 | 9 / 17 |

| Task | Incumbent | Input | Fit | Dev Δ | Verify Δ | Sign p | Guard losses | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 · MRPC | ridge | mean | linear | 3.65 | 0.52 | 0.5 | 16 / 96 | verification, protection |
| Qwen3 · Routes | ridge | joint + | linear | 4.69 | -22.40 | 1 | 10 / 78 | verification, protection |
| Qwen3 · RTE | product | first + | linear | 7.29 | -0.52 | 0.875 | 30 / 70 | verification, protection |
| Qwen3 · SST-2 | pool | mean | linear | 4.17 | 28.13 | 1.35e-08 | 14 / 100 | protection |
| SmolLM3 · MRPC | ridge | last + | quadratic | 6.77 | 1.56 | 0.291 | 8 / 96 | verification, protection |
| SmolLM3 · Routes | ridge | mean | linear | 6.25 | -1.56 | 0.75 | 24 / 82 | verification, protection |
| SmolLM3 · RTE | product | first + | quadratic | 5.21 | 0.00 | 0.75 | 18 / 70 | verification, protection |
| SmolLM3 · SST-2 | ridge | joint + | linear | 2.60 | 13.54 | 1.49e-08 | 14 / 118 | protection |

| Readout | Individual % | Both % | Fixed | Broke | New | Proposed minus row, pp [95%] |
|---|---:|---:|---:|---:|---:|---:|
| aligned | 58.74 | 58.74 | 576 | 1046 | 136 | 0.33 [-0.43, 1.07] |
| embedding | 67.64 | 67.64 | 624 | 382 | 214 | -8.56 [-10.45, -6.66] |
| existing | 61.80 | 61.80 | 0 | 0 | 0 | -2.73 [-4.46, -0.98] |
| gated | 61.80 | 61.80 | 0 | 0 | 0 | -2.73 [-4.46, -0.98] |
| no_drift_pair | 55.62 | 55.62 | 692 | 1170 | 105 | 3.46 [2.46, 4.47] |
| no_projection | 58.86 | 58.86 | 740 | 932 | 114 | 0.21 [-0.35, 0.78] |
| ordinary96 | 56.73 | 56.73 | 758 | 1100 | 98 | 2.34 [1.16, 3.53] |
| permuted | 47.26 | 47.26 | 1148 | 2448 | 135 | 11.82 [9.76, 13.91] |
| probe | 58.94 | 58.94 | 686 | 876 | 101 | 0.14 [-0.82, 1.09] |
| proposal | 59.08 | 59.08 | 750 | 948 | 113 | — |
| raw | 47.08 | 20.09 | 789 | 1766 | 0 | 12.00 [10.07, 13.89] |
| wrong_reverse | 51.45 | 51.45 | 626 | 1312 | 73 | 7.63 [6.32, 8.97] |

**Resources**

| Model | Prompts | Tokens | Padded | Capture s | Peak GiB | All fits s | Proposed s | Conventional s | Apply ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 9258 | 474096 | 489414 | 122.3 | 3.9 | 1.07 | 0.424 | 0.363 | 26.89 |
| SmolLM3 | 9258 | 467242 | 481758 | 239.29 | 6.63 | 1.11 | 0.422 | 0.35 | 39.95 |


## 2 · Correct an answer only when the evidence clears a threshold

**Follow-up prompted by the first failure.** The first experiment exposed excessive churn and a strong embedding baseline. This new design includes input embeddings among the candidates, considers how swapping views changes a prediction and learns a per-example fallback on development. The two studies have different challenge sets. Comparing their absolute accuracies would be misleading.

Only the two spatial receivers passed. On the final 320 longer routes, Qwen3 went from 162 to 271 fully correct routes and SmolLM3 from 121 to 272. The selected model in each case read differences in mean token embeddings with a quadratic term, using 4,376,648 bytes of new array storage. Both passed confirmation on a different 11-step format. The 96-route protection sets lost zero previously correct answers. The separate 12–13 step challenge exposed **one new error for Qwen3 and six for SmolLM3**. The guard did its job on the supplied panel and cannot certify future preservation.

The two models shared the same 320 challenge routes. On 53 routes both models recovered the complete answer although every existing score reader had failed both orientations on both models. Across all 503 individual route orientations where all eight existing readers failed, the new readers recovered 416. These orientation counts are dependent. The fitted inverse determines both answers from one estimate.

No language-task candidate passed. Macro accuracy of the **gated** system was 62.62%, a gain of 10.16 points over Existing [8.98, 11.33] and 2.62 points over the matched 36-setting conventional search [1.33, 3.91]. The entire gain over Existing came from spatial composition. The conventional search also had a per-example threshold, but its row is the ungated development leader. The closest like-for-like proposal comparison is +3.55 points [2.27, 4.80] before either side uses the independent vetoes. The embedding-only selective control matched the gated result within 0.04 points. Always applying the proposed candidates scored higher in aggregate and broke 658 previously correct answers, compared with 14 for the gated system. The choice depends on the cost of a new error.

For this study a plus sign indicates the inverse-constrained difference fit. `embedding` uses input vectors before contextual attention.

| Challenge | Sources | Existing | Conventional | Proposed | Gated | Fixed | Broke | All missed, recovered / total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 · MRPC | 320 | 68.44 | 70.31 | 62.19 | 68.44 | 30 | 70 | 0 / 0 |
| Qwen3 · Routes | 320 | 50.62 | 66.56 | 84.69 | 84.69 | 220 | 2 | 160 / 208 |
| Qwen3 · RTE | 320 | 47.19 | 47.19 | 47.19 | 47.19 | 0 | 0 | 0 / 0 |
| Qwen3 · SST-2 | 320 | 51.56 | 66.56 | 65.31 | 51.56 | 100 | 12 | 0 / 0 |
| SmolLM3 · MRPC | 320 | 68.44 | 68.44 | 68.44 | 68.44 | 0 | 0 | 0 / 0 |
| SmolLM3 · Routes | 320 | 37.81 | 65.31 | 85.00 | 85.00 | 314 | 12 | 256 / 295 |
| SmolLM3 · RTE | 320 | 47.19 | 47.19 | 47.19 | 47.19 | 2 | 2 | 0 / 0 |
| SmolLM3 · SST-2 | 320 | 48.44 | 48.44 | 48.44 | 48.44 | 0 | 0 | 0 / 0 |

| Task | Incumbent | Input | Fit | Dev Δ | Verify Δ | Sign p | Guard losses | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 · MRPC | ridge | mean + | linear | 4.17 | 1.04 | 0.377 | 0 / 118 | verification |
| Qwen3 · Routes | ridge | embedding + | quadratic | 21.88 | 31.25 | 6.5e-16 | 0 / 118 | accepted |
| Qwen3 · RTE | product | mean + | linear | 1.04 | -1.56 | 0.887 | 0 / 92 | verification |
| Qwen3 · SST-2 | pool | mean | linear | 4.17 | -1.56 | 0.969 | 10 / 148 | verification, protection |
| SmolLM3 · MRPC | ridge | last + | linear | 4.17 | 0.00 | 1 | 2 / 118 | verification, protection |
| SmolLM3 · Routes | ridge | embedding + | quadratic | 33.85 | 37.50 | 2.62e-19 | 0 / 108 | accepted |
| SmolLM3 · RTE | product | embedding | linear | 3.12 | -4.69 | 0.965 | 2 / 94 | verification, protection |
| SmolLM3 · SST-2 | ridge | embedding | linear | 0.52 | -2.08 | 1 | 6 / 176 | verification, protection |

| Readout | Individual % | Both % | Fixed | Broke | New | Proposed minus row, pp [95%] |
|---|---:|---:|---:|---:|---:|---:|
| aligned | 61.84 | 61.84 | 564 | 84 | 416 | 1.72 [1.17, 2.27] |
| always | 66.29 | 66.29 | 1366 | 658 | 416 | -2.73 [-4.88, -0.59] |
| embedding | 62.58 | 62.58 | 544 | 26 | 416 | 0.98 [0.20, 1.76] |
| existing | 52.46 | 52.46 | 0 | 0 | 0 | 11.09 [9.69, 12.50] |
| gated | 62.62 | 62.62 | 534 | 14 | 416 | 0.94 [0.20, 1.72] |
| ordinary36 | 60.00 | 60.00 | 460 | 74 | 245 | 3.55 [2.27, 4.80] |
| permuted | 43.24 | 43.24 | 164 | 636 | 21 | 20.31 [18.67, 21.95] |
| probe | 59.84 | 59.84 | 438 | 60 | 245 | 3.71 [2.50, 4.92] |
| proposal | 63.55 | 63.55 | 666 | 98 | 416 | — |
| raw | 39.63 | 1.05 | 927 | 1584 | 0 | 23.93 [21.60, 26.27] |
| static_always | 65.43 | 65.43 | 1170 | 506 | 416 | -1.88 [-3.83, 0.04] |
| wrong_reverse | 57.54 | 57.54 | 494 | 234 | 291 | 6.02 [4.53, 7.54] |

**Resources**

| Model | Prompts | Tokens | Padded | Capture s | Peak GiB | All fits s | Proposed s | Conventional s | Apply ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 8448 | 421488 | 436104 | 110.51 | 3.88 | 1.45 | 0.787 | 0.9 | 9.92 |
| SmolLM3 | 8448 | 414810 | 428056 | 223.97 | 6.38 | 1.45 | 0.777 | 0.891 | 9.14 |


### Can simpler mathematics explain the spatial result?

Yes. After opening the challenge outcomes we ran [two attribution checks](../examples/synthesis37/attribution37.py). They do not change the original decisions.

- **Conventional augmentation.** Standard polynomial kernel ridge trained on each normalized difference and its negative, with reversed targets and the doubled ridge penalty for twice the sample count, reproduced the selected scores within 5 × 10⁻¹³ on both models. The linear and quadratic parts split naturally into odd and even components. The implementation exposes this structure directly. This comparison provides no evidence for a new class of estimator.
- **Word counts.** Tokenize with a word regular expression and use normalized counts over the 14 teaching words. Fit the same correction family with no direction dictionary. The standalone classifier got 267/320 routes right (83.44%) without a model. The model-based receivers got 271 and 272. This post-hoc difference is too small to attribute the gain to contextual reasoning. The spatial task depends on counts, so an exact vector-addition solver with the rule supplied would be preferable for this task alone.

The operational result is narrower and useful. The controller discovered a viable decision function from paired examples and refused several attractive but unsafe replacements. The strongest evidence comes from a structured setting with an explicit inverse. Contextual states alone failed the first study. Neither experiment establishes broad language improvement, exact diagnosis of internal model computation, absence of future regressions or a general advantage over conventional augmentation.

## Protocol and what to reproduce

- **Units and splits.** Two local frozen checkpoints, Qwen3-1.7B and SmolLM3-3B, [same revisions as 3.6](RECEIVER36_RESULTS.md#inputs-and-scoring). One fixed split, no parameter-update seeds. Each task uses 128 teaching and 96 development sources in two formats. The same training rows and development rows are reused for the follow-up. Score 192 different sources in a new verification format, 64 (then 96) protected sources in a familiar format and an independent final format. The supplied reversal is known. The controller is given no spatial addition rule.
- **Sources.** Initial natural-language challenges use public GLUE SST-2 and MRPC and SuperGLUE RTE validation sets. The later 320 per task are new exact-sentence-disjoint examples from the corresponding public training files. The latter evaluation is exploratory. Prior studies and pretraining may have exposed sources. These are custom paired questions, not standard leaderboard scores. Initial spatial paths have 3–4 moves for teaching, 5 for development, 7 for verification, 6 for protection and 10 for testing. Follow-up verification and test lengths are 11 and 12–13. The protection set uses new six-step routes. Exclude shared route multisets up to inversion.
- **Work.** MLX on one 64 GiB Apple Silicon Mac. Each policy can use both prompts from one format per new question. All candidates reuse the same hidden states and logits. The conventional comparison has the same number of fits (96 or 36) with extra ridge penalties replacing the relational branch. Input-only or score-only deployments could be cheaper. Timings measure shared captures and individual CPU searches, not equal latency, energy, tuning history or independent full executions. Padded counts exclude numerical spot checks. Capture seconds include setup, writing files and the numerical checks. Peak is the reported MLX peak, not total system RAM. All fits includes loading, controls and compiling. Proposed and conventional search times overlap on common fits. Apply is the extra CPU time to read all cached final challenge batches, excluding capture.
- **Controls.** `probe` and `aligned` are the unrestricted and transformed submenus. `no_projection` holds the selected recipe fixed without format removal. `no_drift_pair` mismatches teaching wordings only for learning the removed basis. `wrong_reverse` displaces reverse teaching features. `permuted` scrambles teaching targets for the chosen fit and retains the original incumbent. `always` removes the selective fallback. `static_always` removes it from the embedding-only selection. `raw` is the original label scoring. None are prompted generative answers.
- **Evidence.** Freeze all predictions before verification, save decisions before challenge scoring. [Gate details and mathematics](SYNTHESIS37.md#how-it-works). Macro means give each model and task equal weight. Require at least two points with positive paired lower bound for an aggregate accuracy claim. Resample connected sentence groups or route sources 10,000 times, sharing draws across the two models and keeping orientations together. Intervals condition on models, prompts and splits. Multiple descriptive intervals are unadjusted. The follow-up was designed after the first result. All local labels, checks and hashes are procedural controls within one project. No independent external replication.
- **Next falsifier.** Test two inputs with exactly the same word counts but different correct answers under different orders, such as turns relative to a changing orientation. Hold the vocabulary fixed, include an ordinary augmented probe and require transfer to unseen phrasing without any lost protected success. This would separate contextual composition from the count-based solution.

[Commands and data sources](../examples/synthesis37/README.md) · [Search](../src/origami/evolve/synthesis.py) · [Selective search](../src/origami/evolve/selective_receiver.py) · [Scoring](../examples/synthesis37/report37.py)
