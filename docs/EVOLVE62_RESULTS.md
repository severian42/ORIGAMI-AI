# Dynamic Relational Engram · continual learning audit

[Mechanism and API](EVOLVE62.md) · [Local reproduction](../examples/engram62/README.md)

**The combined target failed.** The new controller beat a small trainable Engram retrofit on both frozen backbones. LoRA learned substantially more under the same time allowance. The controller changed 25 previously correct held-out answers to wrong at least once. It stays opt-in.

## One shared decision across four consecutive lessons

A model learns a sequence of binary distinctions. A request contains the question alone, followed by a fixed decision suffix. The receiver must choose A or B even after other skills have been added. There is no oracle task router. A complete pair requires both opposing requests to be correct. Rejection or failure to learn leaves the current behavior in the score.

| Final complete pairs | Qwen2.5-0.5B / 640 | SmolLM2-360M / 640 | Combined / 1,280 | Correct answers / 2,560 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 58 | 124 | 182 (14.2%) | 1,250 |
| Pooled hidden ridge | 250 | 220 | 470 (36.7%) | 1,575 |
| Character centroid | 257 | 249 | 506 (39.5%) | 1,583 |
| Engram retrofit | 186 | 196 | 382 (29.8%) | 1,470 |
| Dynamic Engram | 267 | 290 | **557 (43.5%)** | 1,687 |
| Direct joint memory | 264 | 339 | 603 (47.1%) | 1,753 |
| LoRA | **392** | **339** | **731 (57.1%)** | **1,918** |

The 16 skills comprise three streams of four BANKING77 intent contrasts and one mixed stream of SST-2 sentiment, identifying a sender, classifying a HotpotQA question as bridge or comparison, and following a state change. The two constructed tasks use changed wording at test. HotpotQA measures question type only. The binary banking tasks are easier than 77-way classification. The frozen row shows what the same bare output contract does without learning a codebook. It is a weak control for this task.

Each skill supplies 12 teaching, eight development and 20 external pairs. Each model traverses all four streams forward and in reverse, with different seeds (621, 827). Examples recur across models and traversal orders. **320 distinct external pairs** produce 1,280 paired exposures. The same four streams are the units of uncertainty. Twenty-four banking labels differ from the 6.1 panel, but the dataset and a local sentiment slice were used previously. Nothing here establishes general language skill retention.

### Where it worked

Dynamic beat Engram by 174 pairs on banking (497 vs 323 of 960) and one on the mixed stream (60 vs 59 of 320). The corresponding LoRA scores were 646 and 85. Dynamic recovered only 1/80 sender pairs and 4/80 state-change pairs. A local decision memory can exploit intent cues. Robust transfer of role and update rules remains unresolved.

## Preservation and acquisition

| Method | Writes / 64 | Pairs immediately / 1,280 | Old answers ever lost / eligible | Still lost at end | Immediate fixes vs base still correct at end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engram retrofit | 26 | 381 | 27 / 1,156 | 27 | 647 / 664 |
| Dynamic Engram | 28 | 522 | 25 / 1,348 | 19 | 734 / 747 |
| Direct joint memory | 30 | 579 | 29 / 1,376 | 25 | 827 / 839 |
| LoRA | 44 | 708 | 49 / 1,557 | 40 | 976 / 993 |
| Pooled ridge | 21 | 434 | 14 / 1,248 | 14 | 711 / 716 |
| Character centroid | 24 | 480 | 14 / 1,280 | 14 | 690 / 696 |

Eligible means correct immediately after the first opportunity to learn a skill with at least one subsequent lesson. This counts correct answers even after vetoes. The final column includes last lessons and therefore includes fixes with no opportunity for later loss. A previously wrong answer becoming correct cannot cancel a loss.

**Fewer raw regressions can reflect less learning.** Dynamic lost 11/676 on Qwen and 14/672 on SmolLM. LoRA lost 35/810 and 14/747 respectively. Restricting to newly corrected answers with later exposure, Dynamic lost 15/647 (2.32%) at least once, LoRA 19/844 (2.25%) and Engram 17/543 (3.13%). These are different sets of examples. The data do not establish a retention advantage over LoRA. Against the original frozen responses, 332 previously correct answers were wrong at the end under Dynamic, including those changed during first acquisition. The longitudinal test protects a narrower quantity.

### Protocol and budget

The locked primary rule required a gain of at least three percentage points over each fitted rival, positive on both models, a positive lower paired bootstrap endpoint, no immediate acquisition deficit and zero old external losses at any later step. The dynamic advantage over Engram was +13.67 points, with a descriptive 95% resampling interval of [+3.83, +25.63]. Against LoRA it was −13.59 [−26.72, −0.47]. These enumerate 256 resamples of four parent streams with replacement. Four clusters and two linked orders are too few for broad inference.

Every method could spend up to five seconds per lesson on the same M4 Max after loading. The clock included checking, model feature extraction, fitting, rehearsal and selection. Each method retained all verified examples for future proposals even after vetoes. Promotion requires improvement on at least one new development count, no decrease in either, and zero old correct development answers broken. New counts are ranked by correct answers plus twice complete pairs, followed by the corresponding old score. Gradient ties use lower logistic loss. Dynamic ties prefer compact, then pruned, then full. It selected those forms 18, 3 and 7 times respectively and preserved 36 times.

| Cumulative wall seconds | Adapt and select | Serve 40 new queries per lesson | Total |
| --- | ---: | ---: | ---: |
| Dynamic Engram | 28.24 | 10.20 | 38.44 |
| LoRA | 73.06 | 6.13 | 79.18 |
| Engram retrofit | 74.39 | 6.23 | 80.62 |
| Direct joint memory | 15.06 | 5.64 | 20.70 |
| Pooled ridge | 13.03 | 5.47 | 18.50 |
| Character centroid | 14.68 | 5.59 | 20.27 |

These are equal allowances with different actual spending. No run exceeded the cap. No idle padding. LoRA and Engram completed all 6,144 optimizer steps each. Total fit job wall time was 221.0 seconds including 1.85 seconds of shared setup and the study's bookkeeping. Replaying every old task and the diagnostic interventions took 227.8 seconds, including the serving measurements above. Dataset preparation and model downloads are outside these numbers. The conventional text control went through the shared feature pipeline and can be implemented more cheaply alone. Dynamic needs two backbone passes while active, so its cheaper adaptation does not imply faster serving.

### Similar actual spending, secondary analysis

The original time allowance left unequal spending. After seeing the primary results we used the timing curves to set a shorter schedule for each backbone. We recorded those schedules before running the sensitivity check. This reuses the same panel and gives no new independent confirmation. Two learning rates, eight-step intermediate evaluation, the cold and warm branches and the same promotion rule were retained. Each branch now ran 12 steps on Qwen and 15 on SmolLM. The original dynamic predictions and timing are unchanged.

| Method | Qwen pairs / 640 | SmolLM pairs / 640 | Combined / 1,280 | Adapt + serve | Old answers ever lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamic Engram | 267 | 290 | 557 (43.5%) | 38.44 s | 25 / 1,348 |
| Short LoRA | 273 | 289 | 562 (43.9%) | 39.97 s | 30 / 1,370 |
| Short Engram | 179 | 132 | 311 (24.3%) | 41.77 s | 11 / 1,035 |

The target was within 10% per backbone on total fit plus serving. LoRA spent 4.66% more on Qwen and 3.30% more on SmolLM. Engram spent 8.43% and 8.89% more. This is approximate elapsed-time matching on one device. FLOPs, training parameters and exact wall seconds differ. All 36 secondary aggregate accuracy and loss counts were independently recomputed from saved margins.

The dynamic gap to short LoRA is −0.39 points [−5.47, +4.69] and the gap to short Engram is +19.22 [+6.56, +33.98]. The similar totals for LoRA and Dynamic hide 304 answers only Dynamic got right and 332 only LoRA got right. This suggests a future study of whether a receiver can choose correctly between the two before the answer is known. It does not establish equivalence or the performance of an actual router.

The primary direct joint readout achieved 603 pairs for 20.70 seconds. This makes it an attractive simple choice for binary routing, with a different tradeoff on Qwen (264 pairs vs 267 for Dynamic) and SmolLM (339 vs 290). Selecting it after seeing this study is exploratory. The table reports the research control's measured cost.

### What contributed

The deployment rows include different accepted histories. To isolate operations, the scorer also forces a refit from identical cumulative teaching examples at each encounter. These diagnostic scores measure **immediate** performance without protection. They cannot be substituted for the continual result.

| Forced operation | Complete pairs / 1,280 |
| --- | ---: |
| LoRA, best development snapshot unconstrained by protection | 947 |
| Engram retrofit, same selection | 559 |
| Full joint kernel, last block | 905 |
| Same joint prediction, read directly | 908 |
| Same signal applied at normalized readout | 903 |
| Full strength with gating disabled | 903 |
| Additive reweighting without the product term | 903 |
| Drop pair-difference penalty | 915 |
| Dense compact projection | 870 |
| Pruned joint memory | 900 |
| Local token and character kernel alone | 911 |
| Randomly reassign prompts to supervision positions | 404 |
| Reverse the intervention evidence | 50 |

Holding the full memory fixed, intervening before the last block repaired 23 individual errors and broke 21 relative to reading the sign directly. The difference was minus three complete pairs. Shuffling or reversing evidence hurts badly. Correct supervision matters. Neither the pair penalty nor hidden-state steering demonstrated an incremental benefit here. The gap between the forced joint score of 905 and the controller's immediate 522 also includes candidate selection and earlier decisions. It cannot all be attributed to the veto. A useful next test is to isolate the smallest proposed change that preserves old responses while allowing new decisions to move, keeping an independent external check.

## Implementation and audit details

- MLX 0.32.5, mlx-lm 0.32.2 and NumPy 2.5.5. Model snapshots Qwen2.5-0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987` and SmolLM2-360M `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`.
- The Engram arm is a small locally trained implementation of the published conditional memory mechanism. Six normalized-token hash heads over orders 2–4 feed a learned 24,692 × 8 table, projected keys and values, RMS-based context gating and a dilated causal depthwise convolution before the last two frozen blocks. Its capacity, placement and training differ from jointly pretraining a large model. [Original paper](https://arxiv.org/abs/2601.07372) · [Authors' demonstration](https://github.com/deepseek-ai/Engram/blob/main/engram_demo_v1.py).
- Rank-8 LoRA updates the last two blocks. Both gradient arms cache the frozen prefix and sample eight complete pairs per step using the same seeded batches. Compare 48 steps afresh and 48 from the last accepted state when available, otherwise a second fresh start. Evaluate at steps 8, 16, 32 and 48. Learning rates are 0.002 and 0.0007 for LoRA, 0.012 and 0.004 for Engram. Rate and warm start are coupled. No claim of globally optimal hyperparameters.
- Teaching labels are external. The experimental checker is a lookup in the supplied labels. It checks consistency and cannot prove that the labels are true. Neither answer tokens nor test pair order enter the predictor. Each task's test requests are permuted before inference, with pairs restored for scoring. Normalized text and token overlap checks do not prevent near paraphrases.
- Synthetic controls showed nonzero updates in the trainable table, keys, values, convolution and LoRA. Cached suffix margins agreed with full computation within 0.000009. Disabling intervention restored the original states on both backbones. All four training ledgers were fixed before scoring. The first replay stopped before external predictions because the audit compared an evidence count with an active checkpoint index. The two counters were checked separately on replay using the unchanged artifacts. A separate script recounted all 42 aggregate accuracy and loss counts from raw margins.
