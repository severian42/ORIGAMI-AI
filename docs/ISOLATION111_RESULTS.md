# Which corrections survive a new question?

**The seven Inkling regressions could all be removed on the reviewed panel. The resulting policy still broke fresh answers.** The same algorithm could fit Qwen3-4B using a different control, but did not reliably predict interference on new tasks. Both application exports were refused.

[How it works](ISOLATION111.md) · [Frozen plan](../examples/isolation111/PLAN.md) · [Counts and controls](../benchmarks/isolation111.json) · [Replication](../examples/isolation111/README.md) · [Original experiment](NEXUS11_RESULTS.md)

## One update, two quite different problems

The study reused the first scheduled NEXUS receiver on each frozen local model. A fix turns a wrong or tied frozen response into a correct one. A regression loses a previously correct answer, including by abstaining. Each question is asked alone. A complete pair requires **both** opposing answers to be correct.

| Original challenge, now calibration | Inkling 2 Mini 8-bit | Qwen3-4B |
|---|---:|---:|
| Frozen correct / 176 | 137 | 116 |
| Full correction, fixes / losses | 11 / 7 | 38 / 48 |
| Strength needed for the last fix | > 0.573285 | > 0.852825 |
| Strength allowed by first loss | < 0.745256 | < 0.025788 |
| Most fixes possible at zero loss with one strength | 11 | 4 |
| Fitted policy, fixes / losses | 11 / 0 | 38 / 0 |
| Fitted correct / 176 | 148 | 154 |
| Complete pairs, frozen → full → fitted / 88 | 56 → 60 → 66 | 33 → 18 → 66 |

Inkling's original regressions came from five tool questions and two invoice questions. At a strength of 0.659271 all seven go away. The Qwen interval is empty. The same Inkling setting applied directly to Qwen keeps 32 fixes but breaks 38 answers. Qwen needs a different decision for different prompts to fit all switches. We fitted one additional hidden-state direction. An ordinary isotropic direction and shuffled contrasts also fit the reviewed examples exactly.

**Did the repair predict anything?** In retrospective tests using only the 60 earlier development pairs, it kept 10 of 11 Inkling gains with zero losses, but 38 of 38 Qwen gains with all 48 losses. Withholding each historical skill in turn and pooling only out-of-fold answers yielded 11 / 0 and 18 / 14. The original failures informed this design. These checks are diagnostic.

## The interference that a narrow test missed

The primary policy calibrated only on the 88 reviewed pairs. Outside them it lost **one earlier correct answer on Inkling and 20 on Qwen** compared with the full receiver. We recorded this failure before opening fresh scores. The original policy stayed fixed. A separate guarded policy added the 92 prior check and protection pairs, with the same access for its controls. These observations now count as calibration.

Neither model admits a single safe strength across that enlarged panel. A conditional direction kept all earlier successes and all 11 or 38 reviewed fixes. Overall it kept 26 of 26 and 66 of 66 gains against frozen with zero regressions across the combined 360 answers. This is the opt-in library path. Its independent test follows.

## Fresh evidence

All cells below count **fixes / regressions against the same frozen checkpoint**. The first two columns compare identical observations. The guarded policy has access to more historical evidence. No arm gets the other member of a pair at inference.

| Model and fresh panel | Full update | Primary isolation | Guarded isolation | Guarded correct vs frozen | Guarded pairs vs frozen |
|---|---:|---:|---:|---:|---:|
| Inkling, changed wording and values, 264 | 10 / 15 | 9 / 12 | 8 / 6 | 200 vs 198 | 75 vs 75 |
| Inkling, new executable tasks, 256 | 4 / 2 | 1 / 2 | 3 / 2 | 177 vs 176 | 52 vs 49 |
| Inkling, new CLINC contrasts, 240 | 2 / 2 | 2 / 2 | 2 / 2 | 187 vs 187 | 68 vs 69 |
| Qwen, changed wording and values, 264 | 49 / 55 | 17 / 14 | 20 / 21 | 185 vs 186 | 67 vs 65 |
| Qwen, new executable tasks, 256 | 5 / 2 | 5 / 1 | 5 / 1 | 185 vs 181 | 58 vs 53 |
| Qwen, new CLINC contrasts, 240 | 23 / 2 | 8 / 1 | 19 / 2 | 158 vs 141 | 42 vs 28 |

The 496 unfamiliar questions include glob matching, queues, calendar checks, rounding, CSV, ZIP membership, counting and weekday arithmetic, plus ten binary contrasts from CLINC150 test utterances. The latter use dataset intent labels projected into yes/no questions. They are a real-language slice with possible ambiguity, not standard CLINC150 accuracy. New tasks are unseen by this experiment's learner. Pretraining exposure is unknown. The 264 rewritten questions are from familiar generators.

**Most encouraging result** — On Qwen's eight executable tasks, isolation kept every one of five fixes and halved the two losses. But even a conservative scalar control kept two fixes with zero losses. On the two new strata together the guarded version kept 24 of 28 fixes and prevented just one of four regressions. The unmodified update got 346 of 496 correct, guarded isolation 343 and frozen 322. On Inkling the corresponding totals were 365, 364 and 363. Neither model met the target of retaining at least 80% of fixes, no regressions and no decrease in complete pairs on each fresh stratum.

## Attribution and failure bounds

The prespecified utility is fixes minus twice regressions. Compare the primary rule with the highest observed alternative at the same information budget. The interval resamples 18 entire task families 10,000 times, seed 111. It measures variation across these families, conditional on the recorded models, fitted policies and chosen rival. It does not account for rival selection, training seed or checkpoint uncertainty. Some tasks are related.

| Policy on 496 unseen questions | Utility | Rival | Difference per 100 questions, 95% interval |
|---|---:|---|---:|
| Inkling primary | −5 | Frozen, 0 | −1.01 [−3.23, +0.79] |
| Inkling guarded | −3 | Frozen, 0 | −0.60 [−3.02, +1.61] |
| Qwen primary | 9 | Full update, 20 | −2.22 [−4.64, −0.20] |
| Qwen guarded | 18 | Full update, 20 | −0.40 [−1.48, +0.77] |

Forcing a directional fit exposes the contribution of the pairing metric. On Inkling the true, isotropic and rotated controls made identical decisions on the 496 unfamiliar prompts. On Qwen the primary directional fit scored 9 utility points versus 8 isotropic and 9 rotated. The guarded scores were 18, 19 and 17. **No stable advantage from the paired metric emerged.** On the shifted Qwen panel the plain guarded control kept 21 fixes for 17 losses compared with 20 for 21 using the paired geometry. Neither qualified. The aggregate file also includes half-strength, first-risk scalar, utility-optimized scalar, confidence regression and five-neighbor voting.

A separate after-the-fact sweep tested every open interval between crossings and both endpoints. On the **496 new questions**, with answers in hand, one strength could retain at most 0 of 6 Inkling fixes or 11 of 28 Qwen fixes without losses. This rules out a global dose for perfect separation on this sample. It places no such bound on a conditional policy. The strongest next test is to ask for independently verified counterexamples only when the two endpoints disagree, then check transfer on new groups. Any such verification must be charged to the controller.

## Cost and audit

| Additional frozen MLX capture | Inkling | Qwen |
|---|---:|---:|
| Single-question reads | 760 | 760 |
| Prompt tokens | 38,820 | 29,823 |
| Capture including setup | 264.16 s | 66.33 s |
| MLX peak | 16.44 GiB | 7.57 GiB |
| Observed swap growth | 0 GiB | 0 GiB |
| Primary / guarded fit on cached rows | 0.80 / 6.75 ms | 5.16 / 10.98 ms |
| Added coefficients, primary / guarded | 1 / 2,305 | 2,561 / 2,561 |

Run costs are incremental to the [11.0 study](NEXUS11_RESULTS.md). Each policy is charged the same fresh reads. The application would need 176 calibration reads and 184 previous answers for the guarded policy if none were cached. Fits and rescoring replayed existing observations on CPU. Guarded scoring of all 936 cached rows took under 1 ms per model in a vectorized pass, excluding extraction, policy loading from disk, verification and reporting. These single timings are descriptive. Work is matched on decoder reads, not exact CPU time or memory. A direction needs one additional dot product per question and roughly 18 or 20 KiB of float64 coefficients, excluding serialization. The neighbor baseline stores whole conflict vectors. The MLX peak is not total system memory or a guarantee about another run.

Labels were held out from fitting by separate scripts and file locks. Evaluation was local, without third-party custody. All reported first-path event receipts and vectors replayed exactly. The integrated session reproduced the signs of all 440 reviewed and reworded margins per model within 1e−8 absolute margin tolerance. Independent row counting and primal optimality checks passed, with maximum stationarity or feasibility residual below 4e−12. Replaying the 132-pair disjoint gate blocked both serving exports. The benchmark used two frozen binary receivers. It did not train decoder weights or demonstrate general recursive capability growth.
