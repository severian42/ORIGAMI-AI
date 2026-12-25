# Did choosing a teaching method improve transfer?

**No on this test.** The controller selected different recipes for Qwen3 and SmolLM3. Both fell behind the frozen checkpoint on the main measure. In this search space even choosing with hindsight left little headroom. More search alone looks unpromising.

[Using the controller](ADAPTIVE32.md) · [Qwen3 aggregates](../benchmarks/adaptive32/qwen3.json) · [SmolLM3 aggregates](../benchmarks/adaptive32/smollm3.json) · [Recount](../examples/adaptive32/report.py)

## The question

Could a developer with time for four fits get better performance by trying several teaching strategies than by tuning the learning rate for one? We also tested a second hypothesis. Does the chosen training change what a model's final layer can use from the layer before it?

These are local reformulations of public data. We sampled 100 validation examples per task, with no filtering on gold label or model performance. The tasks were [PAWS labeled_final](https://huggingface.co/datasets/google-research-datasets/paws) for paraphrases, [SuperGLUE WiC](https://huggingface.co/datasets/aps/super_glue) for word sense and [WinoGrande XL](https://huggingface.co/datasets/allenai/winogrande) for filling a blank. They are new to this study. Pretraining exposure is unknown. These are not official leaderboard scores.

Each source was presented as a dialogue, JSON record and a form listing B before A. Each appeared again with the choices swapped. A strict pass required **six correct first tokens**. The best token in the full vocabulary had to win. The ordinary column counts each of the 1,800 responses individually. A familiar layout was measured separately on the same 300 sources. Neither benchmark metric checks answer termination.

## Four trials per decision

| Candidate menu | Qwen3 all six | Qwen3 ordinary | SmolLM3 all six | SmolLM3 ordinary |
| --- | ---: | ---: | ---: | ---: |
| Frozen reference, zero fits | 0.33% | 51.89% | **22.33%** | 59.61% |
| Grouped augmentation | **0.67%** | **53.39%** | 20.67% | 59.44% |
| Consistency | 0.00% | 45.17% | 19.33% | 59.00% |
| Weakest margin | 0.00% | 42.72% | 20.00% | 59.22% |
| Relational target | 0.00% | 43.72% | 22.00% | **59.72%** |
| Adaptive across objectives | 0.00% | 44.28% | 20.50% | 59.26% |

The four fixed methods used the same development selector as the mixed menu. Each fixed method tried four learning rates. A mixed menu tried one of each loss and one of each rate. We used all four cyclic assignments and averaged their results. Each menu represents one four-fit decision. The table gives its average performance, without combining answers or picking a favorable rotation. Rates and names are in [the selection code](../examples/adaptive32/decide.py). There is one training seed. The rotations reuse the same 16 adapters and 300 validation sources.

- Relative to the strongest fixed method under this selector, the change was **−0.67 percentage points** for Qwen3 (95% source interval −1.67 to 0.00) and **−1.50** for SmolLM3 (−2.92 to −0.17). Against frozen the changes were −0.33 and −1.83 points.
- Ranking the mixed menus by ordinary development accuracy instead gave 0.00% and 21.67% strict. Removing the margin contribution gave exactly the same mixed choices as the adaptive rule. A straightforward joint-correctness selector matched them too.
- With access to validation answers after the fact, the best single branch out of all 16 reached 2/300 on Qwen3 and 68/300 on SmolLM3. The corresponding frozen scores were 1 and 67. This oracle is diagnostic only. It places an upper bound on any policy choosing one of these specific branches for the whole model.
- The strict endpoint had a floor problem. Of SmolLM3's 67 frozen passes, 63 were PAWS, four WiC and zero WinoGrande. The average matched choice passed 60.25%, 0.50% and 0.75% on the three tasks. Averaging over those tasks hides the imbalance. Ordinary accuracy and individual failures matter here.

The predeclared goal was at least two points and a positive 95% lower confidence bound against every fixed method, improvement over frozen, no newly lost protected first tokens and no more than a one-point familiar-layout loss against the strongest fixed method. Both models failed. Intervals use 10,000 paired bootstrap samples of whole sources within tasks, after averaging menu outcomes. They condition on these models, templates, tasks and seed.

## Did the representation improve?

We locked one candidate per model using **all 16 development trials** for this separate experiment. Qwen3 selected the relational target at 0.00012. SmolLM3 selected weakest margin at 0.00006. We switched their two learned block updates independently, keeping the input and frozen backbone fixed. In the earlier-only condition the entire changed sequence enters the original final block. In the later-only condition the final block receives the original sequence. The captured inputs to that block matched exactly between conditions sharing the same earlier update.

| Enabled updates | Qwen3 all six | Qwen3 ordinary | SmolLM3 all six | SmolLM3 ordinary |
| --- | ---: | ---: | ---: | ---: |
| Neither | 1/300 | 51.89% | 67/300 | 59.61% |
| Penultimate block only | 0/300 | 48.78% | 67/300 | 59.22% |
| Final block only | 0/300 | 50.00% | 58/300 | 59.00% |
| Both | 0/300 | 43.72% | 60/300 | 59.22% |

For SmolLM3 the final update alone fixed two cases and broke eleven. The earlier update alone fixed one and broke one. Enabling both fixed two and broke nine. These interventions locate part of the interference for this adapter. They do not identify a general mechanism of forgetting.

We also recorded the residual vector at the last prompt token entering the final block. Relative RMS change equals the norm of the difference divided by the norm of the baseline across all captured activations. For each task we subtracted the vectors of reversed options from the original order and fitted one nearest-centroid classifier on the first development layout. We held that direction and threshold fixed on the three new layouts and report task-macro balanced accuracy.

| Measurement | Qwen3 | SmolLM3 |
| --- | ---: | ---: |
| Relative RMS movement | 9.58% | 2.10% |
| Frozen probe transfer | 53.89% | 56.55% |
| Adapted probe transfer | 53.50% | 56.84% |
| Single shuffled-label control after adaptation | 54.68% | 44.43% |
| Exploratory 500-shuffle central 95% band after adaptation | 43.55–56.23% | 42.42–58.12% |

The small differences do not support a claim of better internal organization. Neither adapted probe exceeded its permutation band. Nor did the upstream update improve strict performance through the unchanged final layer. These probes address one readout at one boundary and leave other possible representations unresolved.

## Why the output contract matters

The full-search Qwen3 candidate improved from 56.33% to 60.33% on the familiar layout. On the three held-out layouts it produced 322 invalid first tokens versus 40 frozen. On JSON alone, 254 of the 600 answers began with `</think>` and one more was outside A/B. Under a forced A/B comparison, counting logit ties as misses, accuracy moved from 52.50% to 52.67%. This explains much of the discrepancy between conditional preference and actual output. A forced score cannot count as an emitted answer.

The raw comparison used 36 starter validation probes (all available for the three skills, fewer than the 48 initially anticipated) and 96 separate test probes covering reasoning, coding and knowledge. All matched choices retained the 96 Qwen3 and 95 SmolLM3 baseline first-token hits. This is a narrow preservation check. The separate [developer workflow](ADAPTIVE32.md) checks complete responses and vetoes new format failures. That safeguard was added after the observed failure. It has no effect on the benchmark table.

## Setup and costs

- One mixed training task used 16 balanced training sources per dataset, 48 total. Development used an additional 32 per task. We used a seeded shuffle and excluded repeated normalized contexts and overlapping six-word context fragments across selected sources. We reserved validation text first to enforce this exclusion. The controller saw only training-split outcomes before its choices were saved and checked.
- Each candidate saw all 384 training presentations once, four teaching layouts and both answer orders. Native MLX applied rank-eight updates to the last two blocks over 24 steps of 16. The same model initialization, training seed 3201, protection samples and batches were shared across objectives and learning rates 0.00003, 0.00006, 0.00012 and 0.00024. Separate development layouts tested both answer orders. The raw study ranked even unpromoted adapters to expose regressions. It authorized no exports.
- All four-trial menus spent 96 optimizer updates with identical position counts within each model. Per fit, Qwen3 processed 40,760 padded training positions and SmolLM3 40,464, including replay. Four-fit times after shared setup were 13.9–14.1 seconds and 21.1–21.7 seconds respectively. The full study used 32 fits and 768 updates. Setup and fits together took 66.7 / 106.7 seconds, development scoring 21.6 / 35.9 seconds and final measurements 117.8 / 203.4 seconds, in Qwen3 / SmolLM3 order. Both models passed 31 spot checks against uncached forward passes. Shared prefix computation saves time across recipes. Equal updates do not imply identical wall time.
- The next useful test is a stronger set of teaching methods that can clear the frozen baseline across varied layouts, including non-letter failures. Require a development-only indication of such headroom before investing in a larger selector. Reserve new tasks and natural user questions for an independent replication.

## Reproduce on Apple Silicon

Install a matching checkout with `python -m pip install ".[apple,benchmark]"`. Use the local unquantized [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) and [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1) snapshots in `QWEN` and `SMOL`. Run from the repository root. Use fresh output directories. Omit `--download` when all six pinned Parquet files are already present.

~~~sh
python examples/adaptive32/prepare.py data prepared32 --download
python examples/adaptive32/fit.py "$QWEN" prepared32 q3 --arch q3
python examples/adaptive32/fit.py "$SMOL" prepared32 s3 --arch s3
python examples/adaptive32/observe.py dev "$QWEN" prepared32 q3 --arch q3
python examples/adaptive32/observe.py dev "$SMOL" prepared32 s3 --arch s3
python examples/adaptive32/observe.py eval "$QWEN" prepared32 q3 --arch q3
python examples/adaptive32/observe.py eval "$SMOL" prepared32 s3 --arch s3
python examples/adaptive32/report.py q3 prepared32
python examples/adaptive32/report.py s3 prepared32
~~~

The last two commands use CPU and the base install. They verify the selection, input hashes, adapter files and work counts, then recompute scores from token IDs and saved hidden states. Keep all generated weights, vectors, inputs and item-level records private. Only aggregate summaries are included in the source distribution.
