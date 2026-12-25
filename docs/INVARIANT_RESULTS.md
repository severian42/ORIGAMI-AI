# Can Evolve learn through a change in question format?

**We found a useful training option on SmolLM3. The proposed relational penalty did not clear the comparison on either model.** On SmolLM3, training against the weakest presentation transferred better than conventional augmentation. On Qwen3, the frozen model had the best strict score. Existing Evolve defaults remain unchanged.

[Use the feature](INVARIANT.md) · [Qwen3 measurements](../benchmarks/invariant31/qwen3.json) · [SmolLM3 measurements](../benchmarks/invariant31/smollm3.json) · [Recount code](../examples/invariant/report.py)

## Same meaning, six chances to get it wrong

A source passes only when the correct first token wins in three new layouts **and** both orders of A and B. Each column uses the same 400 questions. Scores average two training seeds. The last two columns score each of the 2,400 decisions separately, showing how an average can hide failures. All values are percentages.

| Training | Qwen3 1.7B all six | SmolLM3 3B all six | Qwen3 per answer | SmolLM3 per answer |
| --- | ---: | ---: | ---: | ---: |
| Frozen | **10.25** | 34.25 | **64.29** | 68.38 |
| Shuffled augmentation | 7.75 | 31.38 | 59.88 | 72.13 |
| Grouped augmentation | 9.38 | 31.63 | 62.29 | 72.02 |
| Consistency | 9.63 | 28.63 | 64.19 | 71.94 |
| Weakest margin | 10.00 | **37.25** | 60.52 | 70.29 |
| Relational target | 9.38 | 33.13 | 61.35 | **72.31** |

**What the additional penalty contributed.** Compare the relational target to ordinary cross-entropy with exactly the same grouping.

| Model | Change in points | 95% source interval | Seed 42 / 73 | Fixed / broken across 800 case-seed pairs |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 | 0.00 | −0.63 to +0.63 | +0.50 / −0.50 | 3 / 3 |
| SmolLM3 | +1.50 | +0.25 to +2.75 | +4.00 / −1.00 | 23 / 11 |

Against shuffled augmentation the changes were +1.63 and +1.75 points. Both models reversed direction across seeds. SmolLM3 also trailed its development-selected competitor, weakest margin, by 4.13 points. Neither model met the advance criteria below.

**What seems worth keeping.** For SmolLM3 the weakest-margin control improved over grouped augmentation on both seeds (+6.25 and +5.00 points). A secondary paired comparison gives +5.63 points overall (95% interval +2.88 to +8.38), with 69 fixes and 24 regressions. It exceeded frozen by 3.00 points (+0.50 to +5.50). This comparison is exploratory. The objective also gave up 3.67 points of familiar-layout accuracy against grouped augmentation and missed many cases. Qwen3 saw only +0.63 points over grouped augmentation (−0.38 to +1.63). Use `format_objective="worst"` as a candidate in development, never as automatic permission to serve an adapter. These numbers do not establish a benefit specific to ORIG.

## Familiar layout on the complete public validation sets

Each source appears once per model run in its original option order. Macro accuracy weights the four tasks equally. MRPC F1 is separate.

| Model and training | SST-2 (872) | MRPC (408) | MRPC F1 | RTE (277) | COPA (100) | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 frozen | 88.53 | 67.40 | 79.51 | 79.06 | 85.00 | 80.00 |
| Qwen3 grouped | 88.82 | 67.03 | 79.67 | 79.24 | 83.50 | 79.65 |
| Qwen3 weakest | 88.93 | 67.03 | 79.76 | 78.34 | 80.50 | 78.70 |
| Qwen3 relational | 88.70 | 67.28 | 79.67 | 78.70 | 83.50 | 79.55 |
| SmolLM3 frozen | 90.83 | 55.15 | 58.50 | 80.87 | 83.00 | 77.46 |
| SmolLM3 grouped | 91.63 | 64.09 | 72.43 | 84.12 | 90.50 | 82.58 |
| SmolLM3 weakest | 91.06 | 56.37 | 60.84 | 81.23 | 87.00 | 78.91 |
| SmolLM3 relational | 91.34 | 63.48 | 71.73 | 82.85 | 90.00 | 81.92 |

The best familiar-layout SmolLM3 macro accuracy came from consistency (82.92%). That same run had the lowest all-six score (28.63%). The extra training did change the model’s behavior. The definition of success determines which update you would choose.

## Where the answers broke

- **Position can drown out the answer.** On frozen Qwen3, 41/400 cases passed all six. Another 170 failed despite the correct choice having a positive order-averaged margin in every layout. The remaining 189 had at least one weak or reversed contrast. Frozen SmolLM3 had 137 passes, 85 order-related misses and 178 weak or reversed contrasts.
- **Two reads can expose a preference.** Subtracting the two A-minus-B margins for a layout recovered the correct sign across all three layouts for 211/400 frozen Qwen3 cases and 222/400 frozen SmolLM3 cases. This is a forced binary choice with two reads per layout. The success criterion differs from six raw generations. It does not prove semantic understanding or an inference advantage at equal cost.
- **A format can break the output contract.** For Qwen3, the share of JSON responses beginning with something besides A or B rose from 0.75% frozen to 18.69% under relational training. Treating a forced A/B decision as an emitted answer would have hidden that.
- **The protection panel was narrow.** Qwen3 retained all 96 correct first tokens and SmolLM3 retained 95/95 previously correct first tokens, with one persistent miss. All five methods preserved these hits. Complete generated answers require a separate audit.

## Costs and scope

The local sweep trained 40 adapters for 1,280 steps in total. Half the fits were tuning. Qwen3 used about 73 seconds fitting development candidates, 127 seconds fitting final candidates and 209 seconds scoring. SmolLM3 used about 118, 204 and 362 seconds respectively. Timings include shared setup within those trials. Additional model setup, pilot runs and failed checks are outside these totals. Qwen3's stored wall timer resumed after development fitting. Use the per-stage totals for that model. No speed claim follows from these measurements.

The next independent test should freeze the model-specific choice on training-only data, hold out entirely new tasks and human-authored phrasings, and measure exact generated answers. Test whether the order diagnostic can predict failures prospectively, including cases where both orders agree on the wrong meaning.

## What was measured

The [GLUE](https://huggingface.co/datasets/nyu-mll/glue) tasks were movie sentiment (SST-2) and paraphrase detection (MRPC). The [SuperGLUE](https://huggingface.co/datasets/aps/super_glue) tasks were entailment (RTE) and causal reasoning (COPA). We used each dataset's public training and validation split. These are local two-choice reformulations of known datasets. The layout challenge, chat template, answer format and grading differ from official leaderboard protocols. Public validation items may be familiar to the base models or to previous project studies.

- **Teaching.** A seeded shuffle and a 6–78 word filter selected 48 training sources per class and task, plus 12 per class for development. We excluded training and development contexts with matching normalized full text or six-word fragments against each other and public validation. This filter uses validation text, never the validation answer key for selection. It cannot eliminate paraphrases or pretraining exposure. Row numbers are local to each original dataset split. We trained on 8 cases per class and task, 64 total. Every arm saw exactly 512 supervised rows, covering all four layouts and both orders once, and used the same pool of 44 anchor rows.
- **Tuning.** Each of five methods got two learning rates, 0.00003 and 0.00012, and seed 17. We ranked them on 96 separate training-split cases using two development layouts, first by all four decisions correct, then by pairs, then individual decisions. Lower learning rate breaks exact ties. We froze those choices before scoring each model on validation. Qwen3 used the lower rate for consistency. All other runs used the higher rate. The best development control was grouped augmentation for Qwen3 and the worst-margin objective for SmolLM3.
- **Stress test.** We took the first 100 deterministically shuffled validation rows per task, including all of COPA. The three new layouts were dialogue, a JSON record and a form that lists B first. Every underlying question appeared in both option orders per layout. Each trial read the actual full-vocabulary top token. Any non-answer token failed. We did not require a stop. This tests layout and option-order transfer within known tasks. It does not test unseen domains or unrestricted paraphrases.
- **Decision rule.** On the 400 sources, require at least +2 percentage points against shuffled augmentation, grouped augmentation and the development winner, a positive effect on each seed and a paired 95% lower bound above zero. Also require at most a one-point macro loss on the familiar layout and no aggregate protected loss against the development winner. We averaged paired differences over seeds 42 and 73 before 10,000 stratified bootstrap resamples of source cases within tasks. Intervals condition on these models, seeds, tasks and layouts. Related source texts can make them optimistic.
- **Accuracy and preservation.** The familiar layout used the published choice order and the `lines` template on all 1,657 public validation cases. This overlaps the stress subset. MRPC F1 treats paraphrase as positive. Protection used all 96 available starter prompts for reasoning, coding and knowledge, 32 each, instead of the 36 anticipated in the plan. These short probes check only the first token. They cannot establish preservation of general capabilities.
- **Controls.** The backbone stayed frozen. Each adapter used native MLX Evolve training with rank 8 in the final two blocks, 32 updates of 16 supervised rows, replay, drift monitoring and bounded updates. The matched control used the same grouped batches as the relational, consistency and worst-margin losses. The independently shuffled control preserved answer-order pairs but changed batching and padding. Each extra loss used coefficient 0.35. These raw branches bypass the ordinary promotion, routing and export gates so a veto cannot hide regressions. No benchmark adapter is approved for use.
- **Integrity and cost.** Training and scoring shared frozen prefixes, with exact comparisons to full model calls on selected batches and checks on saved adapter identity. Earlier development exposed a padding mismatch and a signed sentinel conversion error. We discarded the affected implementation, kept the fitted Qwen3 development adapters, and restarted scoring with signed output indices. Earlier small-model pilots were development checks only. No evaluation examples were used to tune the objective. Runs match supervised examples and optimizer steps. Wall time and padded token counts differ. The public summaries include prefix work, fit positions and evaluation times. Position counts include extra cache verification for the run building a cache. They are workload counters, a partial account of costs rather than FLOPs.

## Reproduce

Use a matching checkout, Python 3.12 on an Apple Silicon Mac with sufficient memory and local unquantized [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) and [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1) snapshots. Set `QWEN` and `SMOL` to those directories. The sweep uses architecture-specific MLX internals. The ordinary [library API](INVARIANT.md) supports both MLX and PyTorch. Only the MLX path was benchmarked here.

~~~sh
python -m pip install ".[apple,benchmark]"
python examples/invariant/data.py snapshots prepared --download
python examples/invariant/run.py "$QWEN" prepared qwen-run --arch q3
python examples/invariant/run.py "$SMOL" prepared smol-run --arch s3
python examples/invariant/report.py qwen-run prepared
python examples/invariant/report.py smol-run prepared
~~~

Omit `--download` if the eight pinned `{task}-{split}.parquet` files are already in `snapshots`. Use new directories for prepared data and both runs. Keep the trial weights, predictions and data local. The last two commands require only the base install and the output directories. They recount logged outcomes and selection, check split integrity and verify budget counters. They cannot authenticate a run or reproduce missing model outputs.
