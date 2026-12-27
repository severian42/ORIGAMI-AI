# Evolve 6.8 · What changed inside the receiver?

[Use the adapter](EVOLVE68.md) · [Reproduce the study](../examples/consolidate68/README.md) · [The earlier failure](EVOLVE67_RESULTS.md)

**Both models resumed learning. Both still forgot answers.** The new adapter changes the final prompt token before the last transformer block. Each course presented eight successive two-choice skills to one shared parameter vector. On the new courses, neither model completed a full run with positive gains on all eight lessons and zero subsequent losses under our primary policy. Keeping answers correct on a small guard set was insufficient.

### Can the model keep learning after a domain change?

The original 6.7 diagnostic taught four shipping policies, then four customer intents. Qwen and SmolLM both rejected all four intent updates. We reproduced that course separately. Below, admissions count accepted intent lessons out of four. Gain is the net change on the 160 intent requests from stage four to eight. Loss counts the earlier shipping requests correct at stage four that failed at least once afterward. Total is the final number correct out of 320.

| Method | Qwen admissions | Gain | Loss | Total | SmolLM admissions | Gain | Loss | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6.7 invariant LoRA | 0 | +0 | 0 | 178 | 0 | +0 | 0 | 195 |
| 6.8 internal, flexible | 3 | +54 | 26 | 232 | 4 | +55 | 52 | 226 |
| Same fit, pin previous controls | 4 | +59 | 4 | 245 | 4 | +70 | 14 | 258 |
| Ordinary replay with projection | 4 | +36 | 33 | 255 | 4 | +70 | 32 | 264 |
| Rigid fit with pinning | 4 | +64 | 13 | 260 | 4 | +62 | 19 | 243 |
| Numeric + flexible | 4 | +74 | 5 | 302 | 4 | +68 | 21 | 293 |
| Numeric + pin | 4 | +70 | 18 | 298 | 4 | +64 | 6 | 305 |
| Numeric + ordinary replay | 3 | +66 | 17 | 292 | 4 | +91 | 30 | 259 |
| Numeric + rigid fit | 4 | +70 | 20 | 297 | 4 | +65 | 10 | 302 |

Using the hidden states alone helped the models learn again. It failed the zero-loss condition. The alternative with numeric features made the biggest difference on this example. Each input with a unique decimal number received word indicators and their products with the standardized value. This is additional structure supplied by the application, with no cutoff, task ID or direction. Reusing the old problem makes it a regression check. The following results come from separate courses.

### Does flexibility beat a strong alternative?

Each model saw eight courses and two orders per course. There are **2,560 complete-pair opportunities** per method on each model, comprising 1,280 distinct pairs seen in both orders. A successful pair needs both opposing decisions correct. An old loss counts a single earlier correct answer that failed at least once on a later version. A repaired answer still counts. Denominators differ with how much the methods learned. Times are total warm training seconds for 16 courses, including the rejected attempts.

| Method | Qwen pairs | Lost / old | Rate | Seconds | SmolLM pairs | Lost / old | Rate | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6.8 internal, flexible | 1,821 | 405/3,890 | 10.4% | 11.11 | 1,832 | 299/3,881 | 7.7% | 12.07 |
| Same fit, pin previous controls | 1,857 | 205/3,870 | 5.3% | 10.73 | 1,751 | 185/3,771 | 4.9% | 11.65 |
| Rigid fit with pinning | 1,909 | 224/3,895 | 5.8% | 10.82 | 1,826 | 187/3,831 | 4.9% | 11.82 |
| Ordinary replay with projection | 1,805 | 338/3,827 | 8.8% | 10.17 | 1,870 | 171/3,786 | 4.5% | 11.19 |
| No projection | 1,741 | 97/3,622 | 2.7% | 10.73 | 1,571 | 109/3,516 | 3.1% | 11.63 |
| Protect only complete pairs | 1,821 | 405/3,890 | 10.4% | 11.15 | 1,832 | 299/3,881 | 7.7% | 12.15 |
| Pair guard without projection | 1,750 | 119/3,629 | 3.3% | 10.73 | 1,571 | 109/3,516 | 3.1% | 11.67 |
| No projection or veto | 1,980 | 313/4,013 | 7.8% | 10.74 | 1,871 | 280/3,905 | 7.2% | 11.67 |
| Uncalibrated, same ridge | 1,847 | 375/3,856 | 9.7% | 10.20 | 1,870 | 171/3,786 | 4.5% | 11.26 |
| Numeric + flexible | 2,285 | 211/4,265 | 4.9% | 13.07 | 2,239 | 232/4,187 | 5.5% | 12.24 |
| Numeric + pin | 2,283 | 130/4,231 | 3.1% | 12.62 | 2,221 | 128/4,194 | 3.1% | 11.74 |
| Numeric + ordinary replay | 2,279 | 213/4,280 | 5.0% | 11.85 | 2,227 | 215/4,187 | 5.1% | 11.22 |
| Numeric + rigid fit | 2,249 | 146/4,219 | 3.5% | 12.54 | 2,219 | 138/4,217 | 3.3% | 11.76 |
| Numeric without projection | 2,111 | 97/4,132 | 2.3% | 12.53 | 1,979 | 97/3,918 | 2.5% | 11.76 |
| 6.7 invariant LoRA | 1,561 | 166/3,458 | 4.8% | 46.87 | 1,603 | 218/3,644 | 6.0% | 37.17 |
| 6.7 logit distillation | 1,430 | 144/3,367 | 4.3% | 46.91 | 1,425 | 192/3,490 | 5.5% | 37.22 |

The frozen models scored 350 and 394 complete pairs. The primary policy admitted 113/128 proposals on Qwen and 111/128 on SmolLM. It lost no previously correct check answers during promotion. Of the earlier *newly corrected* external answers, 1,645/1,774 and 1,585/1,684 remained correct at the end. Across all initially correct earlier answers, 300 and 191 were still broken at the end. The measured losses are within the taught skills only.

**What drove the regressions?** On courses entirely about intents, Qwen lost 56/2,150 old answers (2.6%) and SmolLM 68/2,133 (3.2%). On mixed courses, losses rose to 349/1,740 (20.1%) and 231/1,748 (13.2%). The mixed courses include easier-to-forget numeric rules. These groups alone do not isolate the causal effect of a domain switch.

**Against 6.7.** At the common four-second warm cap the primary adapter gained 10.16 percentage points on Qwen and 8.95 on SmolLM over 6.7 invariant LoRA. The paired intervals were +4.14 to +15.16 and +5.86 to +12.85 points. The primary adapter also had higher old loss rates on both. With the extra numeric view and pinned controls, final performance reached 2,283/2,560 and 2,221/2,560 pairs. Of earlier answers newly corrected by their own lesson, 2,010/2,062 and 1,972/2,039 remained correct. This combination uses extra features and was highlighted after evaluation. It is an engineering lead for similar data.

**Primary comparison.** Development selected the rigid fit for Qwen and ordinary replay with projection for SmolLM. Qwen's flexible adapter trailed by 3.44 percentage points (paired 95% interval −7.34 to −0.16). SmolLM trailed by 1.48 points (−3.24 to +1.02). On answers correct just after teaching under both contenders, Qwen lost 356 versus 204 of 3,750, SmolLM 247 versus 155 of 3,693. The preset goal of a three-point gain, a positive lower confidence bound, no higher old loss rate and no reversal on equal time failed.

**One change at a time.** Replacing the flexible projection with a target of zero change at the old protected controls kept the fit, supervision and guard fixed. Flexibility cost Qwen 36 pairs, gained SmolLM 81 pairs and increased old losses in both. Movement at the check prompts is distinct from preserving the checked answers. Dropping the projection altogether reduced the number of changes admitted. It gave up gains and reduced forgetting. Relaxing the veto to protect only complete pairs yielded the same primary totals. Prior correct individual checks still constrained the projection.

**Input features mattered most.** With no numeric view, the flexible fit solved 117 and 104 of 640 rule pairs. The numeric version solved 520 and 508. On the 1,920 natural intent pairs the corresponding change was 1,704 to 1,765 and 1,728 to 1,731. The numeric feature map also helped the simpler replay approach. The numeric and pinned combination is an interesting candidate for deployment testing, selected after inspecting the comparison. It lost about 3.1% of old answers in each model. Direct execution remains preferable when a trusted exact rule is available.

### Does the final transformer block contribute?

The direct control takes the sign of the same adapter's scalar before injection. Reversal changes only its direction. Wins and losses compare the actual final model with using the scalar directly, counted on complete pairs. Drift is the mean relative change in the final normalized hidden vector on earlier questions correct at their own teaching step and at the end. Centered kernel alignment (CKA) compares within-lesson relationships at those stages. A value close to one indicates similar geometry.

| Model | Input | Final pairs | Direct | Reversed | Wins | Losses | Drift | Mean CKA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen | primary | 1821 | 1825 | 41 | 44 | 48 | 1.61% | 0.9971 |
| qwen | typed_primary | 2285 | 2276 | 0 | 64 | 55 | 1.45% | 0.9991 |
| smol | primary | 1832 | 1835 | 21 | 71 | 74 | 0.95% | 0.9993 |
| smol | typed_primary | 2239 | 2251 | 2 | 48 | 60 | 1.13% | 0.9987 |

With internal features, 1,917/3,590 stable Qwen answers and 1,223/3,690 stable SmolLM answers had more than 1% relative movement. The reversed intervention sharply reduced success. The direct control scored almost identically overall. Thus the direction controls the output, but the evidence for a downstream reasoning advantage is weak. The small local movement and high alignment do not support a claim of large-scale reorganization. The intervention is rank one and task-specific. The earlier representations and all pretrained weights stay fixed.

#### A larger movement can preserve the answer

The historical diagnostic contains two useful counterexamples. For each model we selected the largest displacement among consistently correct early shipping answers and the smallest displacement among answers that ended up wrong. Motion compares the final normalized hidden vector after that request's own lesson with the vector at stage eight.

| Model | Shipping request | Relative motion | Signed margin then → final | Answer |
| --- | --- | ---: | ---: | --- |
| Qwen | South, 10 kg | 5.98% | +0.94 → +7.17 | Still correct |
| Qwen | West, 10 kg | 1.36% | +0.33 → −1.10 | Lost |
| SmolLM | West, 9 kg | 6.09% | +0.30 → +8.55 | Still correct |
| SmolLM | East, 5 kg | 0.98% | +0.42 → −0.96 | Lost |

These deliberately selected examples show why a scalar limit on representation movement cannot by itself certify preservation. At the last normalized state, the change in the logit gap is the inner product of the displacement and the difference of the label rows. Knowing its length omits the sign and alignment of that movement and the starting distance to the decision boundary.

### Separate classifier references

Independent joint ridge classifiers use the identical hidden features and the replay regularizer. The typed variant also gets the numeric view. The text control uses character TF-IDF centroids without any transformer. These controls refit from all teaching pairs without a guard and never see its examples. They operate outside the LLM and query the same evaluation prompts. Times cover their training path, including feature extraction where applicable, excluding model load and auditing. The measurements are separate system comparisons.

| Model | Readout | Pairs | Intents | Rules | Lost / old | Fit seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen | native | 1938 | 1794 | 144 | 337/4028 | 5.22 |
| qwen | typed | 2380 | 1800 | 580 | 126/4353 | 5.34 |
| qwen | text | 1822 | 1682 | 140 | 441/4000 | 1.03 |
| smol | native | 1944 | 1774 | 170 | 326/4012 | 5.73 |
| smol | typed | 2386 | 1800 | 586 | 137/4351 | 5.86 |
| smol | text | 1822 | 1682 | 140 | 441/4000 | 1.03 |

**For a binary classifier, start with the simpler tool.** With the numeric view, direct ridge reached 2,380 and 2,386 pairs at less fitting cost than any of the internal adapters. Its old losses were 126/4,353 and 137/4,351. This is also learning from the model's hidden features. It has no previous-check veto. The evidence supports making native intervention opt-in when measuring or controlling the model's own state is the point.

### Compute and quality checks

Each course provides 192 teaching and 64 check requests, with 512 verification calls. Evolve 6.8 tests three strengths plus the incumbent, with measured local response probes where required. Old checks can affect the next fit. Evolve 6.7 instead rehearses four old pairs per skill and selects among six LoRA checkpoints per lesson. Its two-block rank-eight adapters use 192 AdamW steps per course. It has the same inputs but different access to earlier checks, different parameter counts and different optimization costs. It is a historical reference.

The time caps charge verification, calibration, solver time, every reread and unsuccessful attempt. At each cap we count the whole last completed version. A partially completed lesson consumes time but earns no gain. The one-second and four-second columns are pair counts, including untouched future tasks. The next two columns count how many of 16 courses finished within each limit. This reconstruction of a time budget uses synchronized local observations. It is not a live deadline guarantee or equal FLOPs.

| Model | Method | 1 s pairs | 4 s pairs | Done at 1 s | Done at 4 s | Audit seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen | distill | 886 | 1430 | 0 | 16 | 8.57 |
| qwen | fixed | 1909 | 1909 | 16 | 16 | 4.87 |
| qwen | invariant | 880 | 1561 | 0 | 16 | 8.53 |
| qwen | primary | 1821 | 1821 | 16 | 16 | 4.85 |
| qwen | replay | 1805 | 1805 | 16 | 16 | 4.86 |
| qwen | typed_pin | 2283 | 2283 | 16 | 16 | 5.64 |
| qwen | typed_primary | 2285 | 2285 | 16 | 16 | 5.63 |
| smol | distill | 885 | 1425 | 0 | 16 | 6.21 |
| smol | fixed | 1826 | 1826 | 16 | 16 | 4.37 |
| smol | invariant | 919 | 1603 | 0 | 16 | 6.25 |
| smol | primary | 1832 | 1832 | 16 | 16 | 4.35 |
| smol | replay | 1870 | 1870 | 16 | 16 | 4.34 |
| smol | typed_pin | 2221 | 2221 | 16 | 16 | 4.35 |
| smol | typed_primary | 2239 | 2239 | 16 | 16 | 4.38 |

In the native primary comparison, Qwen used 76,944 padded prefix positions plus 571,536 last-block positions. SmolLM used 83,792 plus 625,200. The prefix and final block have different costs. A separate evaluation cache supplies the repeated audit and is inaccessible to training. Audit seconds exclude building that common cache. Native development fits cost 16.04 and 16.80 seconds. Numeric development added 16.64 and 16.86 seconds. Initial model loads took 1.68 and 0.34 seconds. Data preparation, preliminary development, independent classification and installation checks are separate. The new adapter has 3,585 or 3,841 coefficients plus 4,096 when numeric inputs are enabled. Training state includes examples encoded as feature rows, checks, caches and rollback vectors.

**Padding check.** The earlier 6.7 runner padded all audit requests to the longest one, whereas 6.8 used the longest request in each group of 16. Two frozen Qwen answers differed on the old diagnostic. Before starting the 6.7 runs, we added a second read of the exact same checkpoints using the 6.8 batch layout. On the separate evaluation, switching the layout changed 14 frozen Qwen decisions and 38 frozen SmolLM decisions out of 5,120 each. With matching padding, all frozen decisions agreed. On 6.7 invariant adapters the original widths gave 1,560 and 1,604 complete pairs, compared with 1,561 and 1,603 using local widths. The comparison uses the matched scores. Both sets are retained. This extra measurement followed a discrepancy in the previous benchmark. No fitting or selection changed.

### Limits and reproduction

- Two pretrained base models with MLX 0.32.5, mlx-lm 0.32.2 and NumPy 2.5.5. The HF PyTorch path gets a functional test. The comparative results are Apple MLX only.
- Four courses use only BANKING77 and CLINC150 binary subsets. Four more combine four generated SQLite-verified shipping policies with four intents. The 96 selected intent IDs exclude those sampled in 6.3 and 6.7. These are new classes from familiar datasets, with no leaderboard claim. The generated rules use fresh names and limits from familiar template families. Each lesson uses 12 training pairs, four checks and 20 evaluation pairs. Reversed orders share prompts.
- Two development courses selected ridge strength from 0.003, 0.08 and 0.35, using final complete pairs and then individual scores. Joint refitting beat the elastic training variant for both models, with native regularization 0.08 for Qwen and 0.35 for SmolLM. The prior-check projection remained flexible. The same strict veto applied throughout the primary comparison. Trial selection precedes evaluation. A preliminary development failure motivated the projection and a separate numeric option before opening any new evaluation results.
- The 95% paired percentile intervals resample eight whole course groups 10,000 times, stratified by course type with both orders together. Seed 68068. Only four groups per type make intervals descriptive. Results do not establish general retention outside these tasks, long-run recursive improvement or language generation quality.
- The next decisive check is a new set of independently authored task changes with varying context formats. Compare the direct readout, the pinned internal adapter and a deterministic executor. Require stable answers across changed wording, and separately measure failure on unrelated capabilities.
