# Did fast memory become a durable skill?

**Qwen3-4B · MLX · development study** · [Use the controller](HOMEOSTASIS102.md) · [Study code](../examples/homeostasis102/README.md) · [Prior course](CONSOLIDATION_RESULTS.md)

**Two useful paths worked.** The automatic controller offered 24 corrections with zero optimizer steps. The original 10.1 relational rehearsal method kept 26 corrections inside one adapter with memory disconnected. Both kept all 189 previously correct answers on the six older skills. The integrated strict controller rejected every update. We found no advantage from stacking every protection mechanism.

## What was tested

A six-skill adapter could already write simple Python, return shopping, calendar and to-do commands, express a parcel state in JSON and draw simple SVG shapes. We added reminder lookup versus update. All methods began at that same verified adapter, with fresh optimizer state, a frozen base and no inference router for the consolidated weights.

The primary question was whether an approved shared adapter could gain at least one complete reminder family while keeping every earlier correct answer after removing memory. Success required a cold reload. The strict integrated system also needed to beat every simpler retained alternative on complete families without additional losses for a claim of integration advantage. The [plan](../examples/homeostasis102/PLAN.md) preceded scoring.

Each task had eight outside families. A family requires four correct answers, both opposing requests under each of two wordings. There were 192 earlier requests and 32 reminder requests. The panel uses disjoint CLINC150 training utterances for four command tasks plus generated Python, JSON and SVG scenarios. Each family uses a familiar form and a form absent from this continuation. Some training examples and the parent came from the earlier project. This is a controlled continuation on one model, seed and task order. It is not an official CLINC score.

## What the adapters could do with memory disconnected

| Method | Internal gate | Proposed correct / 224 | Earlier losses | Reminder families / 8 | Proposed families / 56 | Retained families / 56 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original parent | Reference | 193 | 0 | 0 | 45 | 45 |
| Equal replay | Blocked | 214 | 1 | 4 | 49 | 45 |
| Relational replay | Pass | 219 | 0 | 6 | 51 | 51 |
| Replay + anchor | Blocked | 214 | 2 | 4 | 49 | 45 |
| Replay + Engram | Pass | 212 | 2 | 4 | 48 | 48 |
| Replay + forecast | Blocked | 193 | 0 | 0 | 45 | 45 |
| Strict controller | Blocked | 193 | 0 | 0 | 45 | 45 |
| Strict without Engram | Blocked | 193 | 0 | 0 | 45 | 45 |
| Epoch recovery † | Blocked | 193 | 0 | 0 | 45 | 45 |

Blocked rows show the candidate that was rejected. Retained scores revert to the parent in those rows. The outside labels played no role in choosing or releasing a checkpoint. A held-out failure remains a failure even after an internal pass.

The 10.1 relational method was the only memory-free arm to meet the primary goal. Reminder accuracy rose from 4/32 to 30/32 and from zero to six complete reminder families. It answered 110/112 familiar and 109/112 new wordings correctly across all skills. The six extra families all came from the new skill.

The Engram-guided adapter passed the internal gate with 41/42 audit answers and no measured losses there. **It broke a calendar answer and a to-do answer on the outside set.** Its 212/224 total conceals those two losses. That adapter failed the study's retention criterion. We would keep it out of a live assistant. Neither it nor any other study weights ship with the library.

## What fast memory contributed

The automatic controller chose fast memory when the parent plus calibrated memory got all the development answers right. It took **zero optimizer steps**, then passed the independent memory gate. The 27,916-byte private teaching artifact held 168 examples. Reopening it rebuilds a table from frozen model features, which costs compute and additional working memory. A read can require both parent generation and a feature pass. The serialized size does not measure serving cost.

| Path | Correct / 224 | Reminders / 32 | Families / 56 | Earlier losses |
| --- | ---: | ---: | ---: | ---: |
| Parent | 193 | 4 | 45 | 0 |
| Parent plus fast memory | 217 | 28 | 50 | 0 |
| Engram-guided adapter alone | 212 | 25 | 48 | 2 |
| Engram-guided adapter plus memory, diagnostic only | 216 | 29 | 50 | 2 |
| Relational rehearsal alone | 219 | 30 | 51 | 0 |

Every one of the 24 changed automatic answers corrected a reminder mistake. Detaching memory restored the original parent. This shows a useful external recall effect. The training ablation changed gradient weights using pair support and did worse on this panel. There is no evidence here that adding the table helped internalization. A separately approved combination of a new adapter with this memory would require another test.

As a descriptive sensitivity check, resampling the seven paired skill totals 20,000 times with seed 731 gave a 95% range of zero to three complete families for the relational adapter's one-family lead over automatic memory. The observed difference came from one skill. These seven deliberately chosen tasks cannot establish a population-wide advantage.

## Where strict preservation failed

On the full controller all nine groups of four optimizer proposals triggered an alarm. All 36 block-level anchor distances decreased. None of the 36 single-block alternatives beat restoring the segment start. The selected adapter had the same weight identifier as the starting adapter. Both the forecast-only arm and the full controller without memory also rolled back every segment.

| Controller | Correct alarms | False alarms | Missed losses | Correct negatives | Block trials | Complete rollbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Predictive check alone | 15 | 1 | 0 | 200 | 0 | 9 |
| Strict | 16 | 0 | 0 | 200 | 36 | 9 |
| Strict without memory | 16 | 0 | 0 | 200 | 36 | 9 |
| Epoch recovery † | 20 | 0 | 0 | 196 | 36 | 3 |

These counts are **sign predictions on 24 development examples reused nine times**. The predictor extrapolated from the midpoint of an already proposed update, before anchor or repair. Its target was a drop to a nonpositive worst-token margin under the correct prefix. The underlying caller may still see another answer. Repeated correct predictions do not establish an ability to forecast long-term forgetting on new requests.

† We specified [one additional experiment](../examples/homeostasis102/RECOVERY.md) after observing the stall and before opening the outside key. It deferred complete rollback until the end of each epoch and prioritized gaining correct signs over restoring the full safety margin. It selected block 35 five times and block 34 once. At step 28, restoring block 35 removed the last old sign loss and kept all four new signs positive. That state did not survive until step 36. Only epoch endpoints were eligible. No intermediate checkpoint was tested on the audit, retained or served. The experiment identifies a place to measure future learning, without establishing that a shorter checkpoint interval would have passed.

## What this cost

All training arms had a 600-second cap and attempted 36 AdamW steps at 0.0003, rank eight on four blocks, seed 1021. There were three epochs of twelve batches. Each batch contained one opposing pair per task. Four original skills each replayed four complete, verified practice pairs alongside eight teaching pairs. The other three had twelve teaching pairs each. The automatic path is an additional engineering check with no optimizer steps.

| Method | Seconds | Fit and probe positions | Decode positions | Peak MLX GiB |
| --- | ---: | ---: | ---: | ---: |
| Equal replay | 147.4 | 20,722 | 26,443 | 8.82 |
| Relational replay | 156.8 | 20,722 | 29,626 | 8.73 |
| Replay + anchor | 156.9 | 20,722 | 26,439 | 8.73 |
| Replay + Engram | 193.8 | 37,500 | 29,645 | 8.95 |
| Replay + forecast | 178.8 | 39,494 | 26,360 | 8.73 |
| Strict controller | 233.9 | 105,772 | 26,360 | 8.95 |
| Strict without Engram | 236.9 | 88,994 | 26,360 | 8.95 |
| Epoch recovery † | 254.9 | 105,772 | 26,360 | 8.95 |
| Automatic memory | 95.5 | 17,130 | 13,066 | Unrecorded |

These times include model setup, training, checks, optional serialization and outside predictions. The same exposure order and optimizer proposal count do not equalize actual FLOPs or elapsed time. Some proposals require many more forward passes. Fit positions include frozen feature reads. Decode positions include the serving checks for qualified proposals. Peak MLX allocation omits host memory. Separate cold rechecks are excluded.

## Verification and limits

Every training arm used two development pairs per skill. The independent internal gate used three different pairs per skill, two further transfer families per skill and eight protected copy and addition cases. The transfer gate checks against both the parent and any earlier named skill. The outside set is separate again. The study kept the scoring key in a separate private file. This is procedural separation within one project, with no outside custodian.

We replayed the schedule and decisions, then reloaded the parent, two qualified adapters and four qualified memory exports in seven separate model sessions. All 1,568 answers matched the stored outputs exactly before outside scoring. The memory sessions repeated the same intervention and do not count as independent replications. A second scorer checked the raw Boolean outcome matrices. These checks took place locally. CPU regression tests overlapped part of the cold verification, outside the timed comparisons.

The audit challenge detected 19 inconsistent edits to a copy of the strict run, one at a time, even with a recalculated record hash. These included a false approval, omitted block trial, altered loss, wrong restored state and false work count. This checks consistency. It cannot validate fabricated ground truth. Store trusted hashes separately.

**Practical choice.** Use automatic memory when storing examples is acceptable and zero optimizer steps matter. For a standalone adapter, keep the existing relational rehearsal path as the reference, qualify it with fresh transfer families and check a separate application panel. Do not silently fall through from a failed audit to more training on the same audit. The most informative next test would freeze a rule for saving a promising within-epoch state and evaluate just one selected candidate on entirely fresh families.
