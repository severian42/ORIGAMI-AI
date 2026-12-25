# What the demos establish

[Does practice compound?](UNIFIED50_RESULTS.md) compares four local dispatch runs, independent grading, wrong writes, branch transfer, routing and teaching strategies.

[Discovering which measurements work together](OBSERVATION41_RESULTS.md) compares synchronized joint measurements, single sensors, direct task learning and spectral discovery. Includes label-free checks, noisy failures and costs for diagnosing unknown starting states.

[Reconstructing unfamiliar systems](IDENTIFICATION40_RESULTS.md) covers clean and noisy observations, irreversible transitions, new scalar laws, paid command grounding and a failed check on long sequences.

[Learning commands from endpoint checks](DYNAMICS39_RESULTS.md) tests symbolic composition, the number of questions needed, and held-out language on two frozen models. Includes the cost of a separate interactive fallback.

[Same words, different answer](CONTEXT38_RESULTS.md) tests four kinds of order dependence on Qwen3 and SmolLM3. Includes matched ridge and a post-hoc text-only control.

[Can a new receiver help?](SYNTHESIS37_RESULTS.md) compares hidden-state probes and selective corrections on frozen models. Includes every rejected proposal and every protected loss.

[Preserve, calibrate or train](RECEIVER36_RESULTS.md) compares automatic choices on frozen and adapted receivers with a matched conventional selector, including protected completions.

[Choosing a training strategy](DISCOVERY_RESULTS.md) compares fixed training and budgeted pilots on longer spatial paths and sentiment reviews. Read the preservation checks alongside accuracy.

[Receiver-guided mastery](MASTERY_RESULTS.md) separates learning a sentence, using its inverse, composing known steps in the model and composing them in an external solver.

[Composing unseen spatial relationships](CURRICULUM_RESULTS.md) tests the difference between what an adapter writes, what a simple readout recovers and what the model answers unaided.

[Public SuperGLUE results](BENCHMARKS.md) cover the opt-in SmolLM2 training pipeline. The frozen-model studies below answer different questions.

## Two similar scores can hide different problems

[Refund test](USE_CASES.md#1-debug-a-support-bot) includes four synthetic tickets, each shown in two orders. SmolLM2 and Qwen2.5 each got four of eight first reads right. SmolLM2 always chose the second position. Qwen2.5 always chose Pending. Both failed the complete acceptance test. The [recorded stages](../src/origami/workbench/refunds.json) include the separate edited pick and final decision.

## A repeatable intervention

The [recording](../src/origami/workbench/examples.json) contains synthetic prompts evaluated on five local checkpoints. On SmolLM3, three red-to-blue pairs and a new boat prompt give the following greedy next tokens.

| Measured block | Strength 0 | Strength 0.5 | Clean logits returned |
|---|---|---|---|
| 9 | red | red | Yes |
| 18 | red | red | Yes |
| 27 | red | blue | Yes |

At block 27 the probability of the token for blue rose from 0.36% to 55.43%. The original top token for red fell from 69.44% to 0.29%. This is deliberately a bad answer to a simple question. It shows how to detect interference. It cannot identify a unique circuit for color.

The three direction presets, five checkpoints and three layers produced 45 restoration checks. All matched. Each sweep reuses a single prompt across strengths. These are correlated software checks. They do not estimate success on unseen tasks. Three passage presets add 15 reader traces. For Boat color the SmolLM3, Qwen3 and LFM3 protected readers quoted red. SmolLM2 and Qwen2.5 abstained while cosine selected red. These are separate unedited reads.

[Try the steps](WORKBENCH.md) or, with all [five checkpoints](PORTABLE.md) installed, run **python tools/record_workbench.py fresh.json**. Compare by alias, preset and layer. The recorder uses fixed, artificial inputs. It excludes timing and local paths. The [fixture tests](../tests/test_workbench.py) check the data shape, probability bounds, restoration and quote offsets. The [backend tests](../tests/test_portable_hf.py) also check parameters and cleanup after an exception.

## Does the reader make better decisions?

A separate earlier study compared readers on SQuAD 2.0. We fit shared scoring profiles using 64 training questions from 19 articles, with five frozen models per question. Held evaluation used 35 other articles from the public development split. Each contributed two multiword, one single-word and one unanswerable question. Five models gave 700 outputs. This is a deliberately balanced sample, not an official benchmark score. Pretraining exposure is unknown.

| Policy | Multiword exact / 350 | Multiword F1 | Correct refusals / 175 |
|---|---:|---:|---:|
| Native draft | 140 | 57.2 | 77 |
| Pointer | 141 | 54.2 | 63 |
| Cosine | 146 | 56.4 | 62 |
| Full relational | 142 | 53.9 | 62 |

All policies used the same greedy draft of up to 12 tokens. Span ranking adds computation. SQuAD normalization applies to exact match and token overlap F1. Full relational gained 19 exact matches and lost 17 against the native draft. It also answered 113 of the 175 unsupported questions. Paired F1 differences were −3.38 points against native (95% interval −8.06 to +1.43) and −2.59 against cosine (−5.51 to +0.59). Resampling kept each article’s questions and model results together across 20,000 draws. The independent unit was the article.

**Follow-up.** After seeing those results, we added draft preservation. On 20 additional articles from the same dataset’s training split, disjoint from the earlier samples, protected relational got 93/200 multiword cases exactly right, protected cosine 92 and native 88. The F1 difference against protected cosine was +0.45 points (−0.85 to +1.85). The protected reader correctly refused 38/100 unsupported questions, down from 49 without preservation. Neither accuracy superiority nor a unique benefit from the additional geometry was established.

Use these results to decide when to compare policies and when to require human review. They evaluate extraction from a supplied passage. They do not measure the accuracy of activation steering, long-form chat, retrieval or training.

[Primary sample and scoring commands](READOUT.md) · [Sampler](../examples/portable/document_sample.py) · [Scorer](../examples/portable/document_score.py). The follow-up is a historical summary, independent of the primary replication commands. No benchmark text, private logs or weights are distributed here.
