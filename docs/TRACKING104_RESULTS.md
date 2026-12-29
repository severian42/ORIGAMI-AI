# Can Evolve identify a useful, safe checkpoint?

**Qwen3-4B · MLX · 10.4 development study** · [Use the tracker](TRACKING104.md) · [Frozen plan](../examples/tracking104/PLAN.md) · [Reproduce](../examples/tracking104/README.md) · [Counts](../benchmarks/tracking104.json)

The relational rule passed the internal gate in **3/3** runs. On the separate outside panel it improved complete reminder families while preserving every earlier correct answer in **0/3**. It did **not** meet the prespecified requirement to beat both lowest-loss rules. Training loss alone chose the identical adapter on the first two shuffles.

A capture here means an internally qualified, cold-reloaded adapter with at least one more complete reminder family than the parent and no previously correct earlier response lost outside. Perfect performance on every new request is a stricter question. The best tracked candidate answered 36/40 reminders and completed 8/10 reminder families. This is one command distinction on one model.

## What the assistant kept

We added reminder lookup versus modification to a six-skill adapter for shopping, calendars, to-do lists, short Python expressions, SVG shapes and parcel JSON. Serving used one adapter with external memory disconnected. No calls or writes were executed.

The starting adapter scored **233/280**, with 230 correct old responses out of 240, 3/40 reminders and 52/70 complete families. The table shows retained outcomes in order 1041, 1042 and 1043. A blocked run keeps the parent. Earlier losses count individual previously correct answers, even when a different new success keeps the total constant.

| Selector | Gate passes | Captures | Correct / 280 | Complete families / 70 | Earlier losses | Mean seconds |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Capability tracking | 3 | 0 | 263, 261, 258 | 61, 58, 54 | 4, 6, 2 | 307.7 |
| Development loss | 2 | 0 | 233, 261, 267 | 52, 58, 61 | 0, 6, 2 | 300.1 |
| Training loss | 2 | 0 | 263, 261, 233 | 61, 58, 52 | 4, 6, 0 | 302.3 |

**Where did the higher average come from?** Counting every proposed answer across the three runs, tracking scored 782/840, development loss 783/840 and training loss 779/840. After rejected runs fell back to the parent, those totals became 782, 761 and 757. That is **93.1%, 90.6% and 90.1%** respectively. The main difference came from which candidates cleared the gate. These are repeated measurements of 280 requests. The extra probe work did not establish a better selector.

## Which old answers broke?

Across three tracked adapters we observed 12 regressions on eight distinct old requests. Ten turned a lookup into an edit. Two went in the reverse direction. Eight were calendar requests, two concerned to-do lists and two involved shopping. No old Python, SVG or parcel JSON response broke on the outside panel.

| Shuffle | Earlier answers kept / 230 | New reminders / 40 | Reminder families / 10 | Lost lookups | Lost edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1041 | 226 | 36 | 8 | 4 | 0 |
| 1042 | 224 | 35 | 7 | 6 | 0 |
| 1043 | 228 | 28 | 0 | 0 | 2 |

[Checking the two presentations separately](../examples/tracking104/boundaries.py) revealed that all 12 losses occurred on the familiar prompt format. The parent got 118 familiar old requests and 112 reworded old requests right. Every tracked adapter preserved those 112 reworded successes. A regression check restricted to the unfamiliar presentation would have missed every loss. This breakdown is exploratory. It does not imply that rewording a broken lookup will repair it.

## Paired decision rule

We required at least one extra family on average and wins on two of three shuffles against each control. We also required no old losses on any retained shuffle and gains on the new skill in at least two. The same underlying data and starting model were used throughout.

| Tracking minus control | Family differences | Mean | Task sensitivity range | All criteria |
| --- | --- | ---: | --- | --- |
| Development loss | 9, 0, -7 | +0.67 | +0.00 to +2.00 | No |
| Training loss | 0, 0, 2 | +0.67 | +0.00 to +1.33 | No |

The range resamples all seven skill blocks jointly across the paired runs with replacement, 20,000 draws and seed 104. It describes sensitivity to this task mix. It does not quantify uncertainty across new models or unrelated datasets. Recount from a checkout with `python examples/tracking104/recount.py`.

## What was actually nominated

These are the raw proposals, including rejected ones. The selector saw no outside answer when it made its decision. A complete family requires four correct responses across two opposing requests and two presentations. A perfect transfer score on a few development families cannot certify an application.

| Shuffle | Selector | Nominees | Chosen | Dev / 56 | Audit / 56 | Gate | Outside / 280 | Families / 70 | Old lost | Reminders / 40 | Reminder families / 10 | Seconds |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1041 | Capability tracking | 5, 23, 29 | 29 | 55 | 55 | Pass | 263 | 61 | 4 | 36 | 8 | 294.5 |
| 1041 | Development loss | 5, 14, 33 | 14 | 54 | 54 | Block | 255 | 55 | 7 | 28 | 3 | 274.7 |
| 1041 | Training loss | 2, 23, 29 | 29 | 55 | 55 | Pass | 263 | 61 | 4 | 36 | 8 | 317.8 |
| 1042 | Capability tracking | 1, 23, 25 | 23 | 55 | 54 | Pass | 261 | 58 | 6 | 35 | 7 | 317.9 |
| 1042 | Development loss | 11, 23, 25 | 23 | 55 | 54 | Pass | 261 | 58 | 6 | 35 | 7 | 314.0 |
| 1042 | Training loss | 5, 23, 27 | 23 | 55 | 54 | Pass | 261 | 58 | 6 | 35 | 7 | 303.0 |
| 1043 | Capability tracking | 4, 20, 33 | 4 | 53 | 54 | Pass | 258 | 54 | 2 | 28 | 0 | 310.6 |
| 1043 | Development loss | 6, 22, 35 | 22 | 55 | 55 | Pass | 267 | 61 | 2 | 35 | 6 | 311.6 |
| 1043 | Training loss | 2, 21, 33 | 2 | 53 | 54 | Block | 255 | 53 | 2 | 27 | 2 | 286.0 |

Both vetoes followed lost JSON transfer answers. The relational and training-loss choices were identical at step 29 on shuffle 1041. All three selectors agreed at step 23 on shuffle 1042. On 1043, the relational rule nominated step 4, development loss chose 22 and training loss chose 2. Any apparent advantage must be interpreted in light of these repeated choices.

## Does a margin predict what breaks?

**It predicted overall correctness much better than it predicted forgetting.** This secondary analysis used actual generations from the 20 distinct development nominees, deduplicating repeated adapter identities. There were 1,120 comparisons. A positive margin means every expected token beat the alternatives when the earlier correct tokens were supplied. An actual success requires the application checker to accept an unaided generation.

| Check | Detected | Missed | False alerts | Correct negatives |
| --- | ---: | ---: | ---: | ---: |
| Correct development response | 1,060 | 26 | 1 | 33 |
| Previously correct old response lost | 0 | 9 | 25 | 926 |
| Same loss prediction using graded parent success | 9 | 0 | 26 | 925 |

All nine missed losses arose from **one JSON example across nine nominees**. Its parent margin was zero, yet ordinary generation answered correctly. Strictly positive margins excluded it from protection. Changing only the reference mask to the graded parent answer caught these nine in hindsight and added one false alert. This diagnostic did not retrain, rerank or test a replacement policy.

Of the 25 original false alerts, 24 came from space before an SVG closing slash. The predicted string differed from one canonical spelling but the shape checker accepted it. In one calendar case a tie still decoded correctly. These cases explain why preserving individual answers and using a real checker both matter. Compare your own application with `result.capability_calibration(**panels)`. The diagnostics were added after observing internal decisions and were excluded from the primary test.

## Cost and separation

- **Same training.** All nine serial runs used an Apple M4 Max with 64 GB, a frozen Qwen3-4B base, an identical rank-eight LoRA parent on four blocks and fresh AdamW. The learning rate was 0.0003. Each run performed 36 updates over three epochs. Every candidate-state identifier, boundary identifier, batch, loss trace and fixed probe matched across selectors within shuffle. No weights are included.
- **Same selection budget.** We measured 56 aligned development requests at the parent and 33 interior states, totaling 1,904 reads per run. These added 67,728 forward positions and 11,696 vocabulary projections. Optimization itself used 20876, 20890, 20904 positions by shuffle. All methods generated the same number of development panels and paid for the probes. An ordinary training-loss-only installation could omit this extra work. We have not demonstrated a speedup.
- **Independent decisions.** Each nominee faced generation on development. One winner per arm reached 56 audit, 84 transfer and eight protected prompts. No retries. The outside key stayed closed until 8 cold replays reproduced all 2,240 responses exactly, counting repeated exports. No gated outcome was reversed after scoring.
- **Actual cost.** The nine runs took 2,730.1 seconds in total including loading, selection, verification, any local export and outside generation. Each stayed under 720 seconds. Decoding ranged from 36,164 to 40,774 positions. Peak MLX allocation was 9.38 GB. Cold checks took another 411.7 seconds and overlapped software tests. Total end-to-end FLOPs and latency were not identical.
- **Splits.** The same 10.2 teaching pairs were used. Earlier command utterances from the course and the 10.1–10.3 panels were excluded from the new splits. Outside requests used fresh CLINC150 test utterances in four command tasks, plus three generated tasks. The second presentation changed the instruction or wording. These are custom task scores. The dataset is not an independent sample of seven deployment domains.
- **Development evidence only.** On an earlier 1032 replay the new probes reproduced all 36 weight identifiers and nominated step 21 within the previously observed 20–22 window. Development chose step 26 instead. That replay stopped before audit, took about 100 seconds inside fitting, and is excluded from all group results.

## Validation notes

The act of choosing the best epoch used actual development generation before breaking ties by selector. A raw minimum across all training steps is a different comparison. The calibration script counts the 20 distinct nominees only. Most intermediate states never faced an outside evaluation, so this study cannot establish whether a better unselected window existed on any shuffle.

After the training runs, a regression test found a variable naming collision in the verifier for the older mode that compares two different initializations. The repaired verifier reproduced all nine study decisions. Each study arm used a single inherited initialization. The compatibility fix, reporting additions and post-hoc diagnostics did not modify any training trajectory or gate.

## Practical decision

Keep the existing schedule by default. Use the tracker as an opt-in diagnostic when you have trusted paired development requests. Recheck the specific old actions that matter to your application, particularly those with several valid answers. A useful next experiment would lock in a checker-verified parent reference and support multiple accepted representations, then test on fresh data and charge for any extra model calls. The current data cannot establish that improvement.
