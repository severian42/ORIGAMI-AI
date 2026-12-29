# The correction survived review. Did it survive a rewrite?

**Only partially on Inkling. No net gain on Qwen. Neither receiver qualified for deployment.** The lesson is clearest on Qwen3-4B. In familiar wording, the new receiver solved 68 opposing pairs instead of 56. Require the same incidents to work in both unseen wordings and the result is 17 instead of 17. Four pairs were gained and four were lost. Checking only the familiar template would have given the wrong impression.

[Workflow](INVARIANT113.md) · [Study plan](../examples/invariant113/PLAN.md) · [Fixed methods](../examples/invariant113/METHODS.md) · [Aggregate evidence](../benchmarks/invariant113.json) · [Reproduce](../examples/invariant113/README.md)

## What the learner actually did

We reused the first scheduled NEXUS learning path and 11.1 isolation from each frozen local MLX model. The adjustable quantity is how strongly to apply that learned yes/no correction to a single normalized final representation. The new fit uses one shared direction and offset per model. It has no test-time task identifier, paired prompt, review lookup or extra generation. It cannot teach a third answer or change the underlying decoder.

Each policy saw 216 incidents in three supplied forms. The active selector saw 39 incidents with a strict disagreement on Inkling and 179 on Qwen. It chose eight, receiving 24 checked expressions and 48 Boolean verifier calls. No refusals. Views came from application templates. Model agreement never supplied a label. The original 360 calibration decisions are separate from those 648 support reads.

| What was measured | Inkling 2 Mini 8-bit | Qwen3-4B |
|---|---:|---:|
| Correct on the 24 reviewed expressions, before → after | 12 → 19 | 13 → 23 |
| Reviewed expressions where either endpoint could be right | 19 | 23 |
| Same incident in a fourth wording, before → after | 6 → 6 of 8 | 3 → 4 of 8 |
| Fourth wording of the other 208 incidents, before → after | 153 → 154 | 137 → 139 |
| Both unseen forms right for a new individual case, out of 360 | 199 → 201 | 151 → 133 |
| Complete new opposing pairs, out of 180 | 49 → 50 | 17 → 17 |
| New answers to old skills, out of 176 | 133 → 133 | 125 → 127 |
| Old fixes / old losses relative to prior | 0 / 0 | 7 / 5 |

Every reachable reviewed expression was correct. That fact alone says little about transfer. Across the 720 unfamiliar prompts in the main study, Inkling fixed six and lost four. Its one extra complete pair involved text-message intent. Qwen fixed 41 and lost 43. It gained three complete inventory pairs and one pass-expiry pair, losing two delegation pairs, one timer pair and one baggage pair. Out of 360 decisions, opposite yes/no answers across phrasings went from 107 to 105 for Inkling and 135 to 166 for Qwen. Four additional Qwen cases differed by abstention. We count ties as wrong.

## What the controls isolate

**Protection worked on measured directions.** Holding the chosen incidents and labels fixed, dropping the historical projection cost one old calibration success on Inkling and 51 on Qwen. With projection the losses were zero on each. It protected the 37 and 131 recorded switch or tie directions to numerical precision. On fresh old tasks Qwen lost three invoice answers, one preference and one exception despite its net increase of two. Inkling preserved all prior successes. But its prior already missed three old successes of the frozen model and one of the full correction. All four remained missing. Qwen missed 33 old successes in the union of protected references. Neither candidate met the stronger preservation rule.

**The specific invariance penalty remains unproven.** Compared with removing only the penalty, each model solved one more complete pair. Shuffling which phrasings belonged together in the penalty yielded 50 and 16 pairs, close to the real grouping. Ordinary augmentation with its own acquisition gave 50 and 14. The strongest observed alternatives used the new selector's exact reviews. A ridge classifier solved 53 pairs on Inkling but lost a prior old answer. On Qwen, fitting just one disputed expression from each selected incident solved 19 but lost six old answers. These are hybrid controls. They do not independently establish the value of the selector.

| Difference in complete pairs, with descriptive 95% interval | Inkling | Qwen |
|---|---:|---:|
| 11.3 minus prior | +1 [0, 3] | 0 [−7, 8] |
| 11.3 minus 11.2 on this bank | +3 [0, 6] | +4 [−3, 12] |
| 11.3 minus ordinary augmentation | 0 [−3, 3] | +3 [−6, 12] |
| 11.3 minus strongest observed alternative | −3 [−6, 0] | −2 [−7, 2] |

The plan required two extra pairs and strictly positive lower bounds against both prior and strongest competitor, no drop in either form, and preservation. Neither passed. Resampling used 10,000 draws of 18 whole families, seed 113. Intervals describe this panel, without correction for comparator selection. Reusing one checkpoint, learning path and set of templates per model limits inference.

At four, eight and sixteen reviews the primary robust totals were 49, 50, 50 and 15, 17, 17 respectively. Qwen lost nine old answers at sixteen. Ten random seeds ranged from 48 to 50 and 13 to 17. In the [conditional influence check](../examples/invariant113/ATTRIBUTION.md), removing Qwen's second review with the other seven fixed would recover four old successes but lose another and remove one net new pair. The effects interact. This diagnostic cannot be used to choose a safer update on these test cases.

## Why the models need different repairs

Inkling has only seven more potentially solvable pairs within this strength family. A useful next intervention would need access to a different decision direction on cases where both endpoints fail. Qwen has 72 missed pairs within the per-prompt bound. Of 89 potentially solvable pairs, 67 require using different endpoints somewhere among the four answers. This is distinct from requiring opposite actions across two wordings of **the same** answer, which occurred zero times for Qwen. A more informative Qwen experiment would test whether selected reviews help separate the two opposing cases under unseen phrasing while protecting fresh examples from invoice, preference and exception tasks. Do not promote any of these research candidates.

## Head-to-head

Both active and conventional learners start from the same observations. All review arms get eight incidents with three checks each, each check in both directions. The first three rows require no reviews. Single-view 11.2 uses the same support bank and spends one review per incident. It removes siblings after asking about one disputed row. The timing column covers cached preparation of the new features, selection, fitting and scoring. Capture costs are shared and reported below.

### Inkling 2 Mini

| Method | Complete¹ / 180 | A / 360 | B / 360 | Old / 176 | Old fixes / losses² | Anchor losses | CPU stage (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 49 | 259 | 247 | 130 | 3 / 6 | 26 | 0.0184 |
| Full correction | 47 | 262 | 233 | 132 | 1 / 2 | 10 | 0.0183 |
| Prior isolated | 49 | 261 | 244 | 133 | 0 / 0 | 0 | 0.019 |
| Active 11.2 | 47 | 261 | 245 | 134 | 1 / 0 | 0 | 0.032 |
| Evolve 11.3 | 50 | 261 | 246 | 133 | 0 / 0 | 0 | 0.0618 |
| Ordinary augmentation | 50 | 261 | 246 | 134 | 1 / 0 | 0 | 0.0387 |
| Uncertainty | 49 | 261 | 244 | 133 | 0 / 0 | 0 | 0.0547 |
| Variance reduction | 50 | 261 | 247 | 134 | 1 / 0 | 0 | 0.0573 |
| Random | 49 | 261 | 245 | 134 | 1 / 0 | 0 | 0.0547 |
| Ridge on transfer queries | 53 | 264 | 250 | 134 | 2 / 1 | 0 | 0.0658 |
| Ridge on uncertainty queries | 45 | 261 | 234 | 133 | 1 / 1 | 0 | 0.0606 |
| Same reviews, no penalty | 49 | 261 | 248 | 134 | 1 / 0 | 0 | 0.0639 |
| First disputed form only | 49 | 261 | 248 | 133 | 0 / 0 | 0 | 0.0639 |
| Shuffled penalty | 50 | 261 | 247 | 133 | 0 / 0 | 0 | 0.0797 |
| Same reviews, no shield | 50 | 261 | 243 | 133 | 0 / 0 | 1 | 0.0753 |

### Qwen3-4B

| Method | Complete¹ / 180 | A / 360 | B / 360 | Old / 176 | Old fixes / losses² | Anchor losses | CPU stage (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 6 | 209 | 187 | 131 | 20 / 14 | 66 | 0.02 |
| Full correction | 16 | 233 | 201 | 109 | 15 / 31 | 63 | 0.0202 |
| Prior isolated | 17 | 232 | 205 | 125 | 0 / 0 | 0 | 0.0208 |
| Active 11.2 | 13 | 235 | 197 | 124 | 7 / 8 | 0 | 0.0595 |
| Evolve 11.3 | 17 | 238 | 197 | 127 | 7 / 5 | 0 | 0.1231 |
| Ordinary augmentation | 14 | 240 | 199 | 126 | 2 / 1 | 0 | 0.0957 |
| Uncertainty | 14 | 231 | 206 | 127 | 12 / 10 | 0 | 0.0827 |
| Variance reduction | 14 | 231 | 202 | 124 | 12 / 13 | 0 | 0.1039 |
| Random | 15 | 233 | 196 | 123 | 2 / 4 | 0 | 0.081 |
| Ridge on transfer queries | 16 | 233 | 204 | 133 | 19 / 11 | 8 | 0.1352 |
| Ridge on uncertainty queries | 17 | 233 | 194 | 130 | 18 / 13 | 9 | 0.0972 |
| Same reviews, no penalty | 16 | 233 | 199 | 124 | 7 / 8 | 0 | 0.1421 |
| First disputed form only | 19 | 241 | 199 | 123 | 4 / 6 | 0 | 0.1414 |
| Shuffled penalty | 16 | 236 | 198 | 126 | 6 / 5 | 0 | 0.1675 |
| Same reviews, no shield | 12 | 228 | 206 | 127 | 8 / 6 | 51 | 0.1515 |

¹ One count per opposing pair with both answers right in both unfamiliar forms. ² Old changes compare to the previous isolated receiver individually. Deployment also protects every answer correct under frozen or full correction. Anchor loss counts any earlier success lost across the three references. These risks can be invisible in an average. Unsupported controls are measured for attribution only.

## Understanding the limits

| Receiver | Solved | Available but missed | Impossible by scaling | Exactly 3 of 4 right | Opposite actions required / 360 |
|---|---:|---:|---:|---:|---:|
| Inkling | 50 | 7 | 123 | 49 | 1 |
| Qwen | 17 | 72 | 91 | 48 | 0 |

The first three counts partition 180 pairs. “Available” assigns credit if at least one endpoint can supply each correct answer, allowing an oracle to choose differently on every prompt. A single shared rule may fall short of that bound. Three-of-four and opposite-action counts overlap these categories.

| Receiver | Rules / 120 | Intent / 60 | No review family / 48 | Same wording / 180 | Individual changes in A+B | Different correctness across A and B / 360 |
|---|---:|---:|---:|---:|---:|---:|
| Inkling Prior isolated | 30 | 19 | 9 | 71 | 0 / 0 | 107 |
| Inkling Evolve 11.3 | 30 | 20 | 10 | 76 | 6 / 4 | 105 |
| Qwen Prior isolated | 5 | 12 | 10 | 56 | 0 / 0 | 135 |
| Qwen Evolve 11.3 | 7 | 10 | 11 | 68 | 41 / 43 | 169 |

The middle columns separate unseen incidents in review-eligible task families, entirely unreviewed families in this study, and new incidents asked in the first review template. Changes are fixes / losses relative to the isolated prior. The separate fourth wording on 216 support incidents never enters a transfer count.

## Cost and reproducibility

| Checkpoint | Tokens | Capture wall s | Peak MLX GiB | Rebuild prior s | Public update s | Public score s | Qualification s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inkling | 119631 | 908.44 | 16.44 | 0.137 | 0.04 | 0.086 | 0.329 |
| Qwen | 94439 | 186.42 | 7.56 | 0.14 | 0.11 | 0.092 | 0.348 |

The public update, individual scoring and qualification times are separate replay checks on cached observations. They are not added to any one comparison arm. Capture wall is the final logged time through the last read, excluding the final file write and checkpoint rehash. The earlier receiver and its calibration are prerequisites. Neither model received a new base-weight update. The evidence budget is matched across active learners. Wall times and arithmetic counts differ. The offline verifier is a local lookup, so deployment with human reviewers will have different costs.

## Evidence boundaries

The support and evaluation templates were constructed before the model captures. Each checkpoint received the identical 2,312 prompts, 648 for support, 216 diagnostic rephrasings, 1,080 in the primary families including 360 familiar forms, 192 in six families without review opportunities, and 176 from eleven previous skills. Twelve primary task families use executable rules such as inventory counts, handoffs and admission boundaries. Six use CLINC150 intent contrasts with held-out utterances. For those utterances we change the question surrounding the same user text. The four cold executable tasks keep their inner facts and questions and change presentation. These are controlled application probes, not benchmark leaderboard results. Historical tasks, related intents or pretraining examples may overlap conceptually.

The [historical search](../examples/invariant113/DEVELOPMENT.md) used archived 11.2 observations only. It took 1.90 s over 192 fits. All settings had negative combined utility against preservation alone. The best penalized and ordinary settings scored −136 and −216. The original plan, chosen settings and evaluation code were hashed before fresh fitting. Before fitting, the audit was extended to report unreachable pairs and opposing actions. This did not change selection, fitting or the gate. Each model's policies and replay journal were pinned before fresh test labels were read. This is a procedural separation in one local workspace. The verifier uses the same underlying records as the application, not a second independent source of truth.

We reconstructed the optimality equations for the measured update independently, with stationarity residuals below 4 × 10⁻¹⁰. All fresh scores from the private session matched the batched calculation to 10⁻⁸ and agreed in sign. Qualification used the 180 main and 48 additional pairs in both forms plus 88 old pairs once. Both export attempts were refused. Undo recovered the prior on all 1,664 held prompts per checkpoint. Both received the same five-second host budget per comparison and used less than 0.17 s on cached observations. Historical tuning, diagnostic prefixes, leave-one-out analysis and repeat verification are separate costs.

The aggregate JSON stores per-family counts in the listed family order. Each arm's a, b, familiar and old entries are correct answers followed by complete pairs. The fields reviewed and rest are correct answers followed by denominators. The check arrays rules and intent give frozen, full, prior, candidate and oracle-bound complete pairs. Influence arrays contain fixes followed by losses, conditional on all other queries. No candidate, user utterance or activation record is included.
