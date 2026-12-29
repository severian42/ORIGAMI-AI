# Active discovery preserved recorded switches, then failed the transfer test

**Eight verified reviews changed zero of the 432 held-out answer choices from review-eligible tasks on either model.** The scores moved, but the earlier controller made the same decisions. Both candidates lost correct answers on fresh versions of earlier skills. Neither passed the export gate.

[Try it locally](ACTIVE112.md) · [Plan](../examples/active112/PLAN.md) · [Method lock](../examples/active112/METHODS.md) · [Counts](../benchmarks/active112.json) · [Replication](../examples/active112/README.md)

## Where protection worked

The learner used the first shared decision vector from Evolve 11.0, with the guarded strength controller from 11.1. Within the 360 historical calibration answers, projection constrained 37 earlier switch or tie rows on Inkling 2 Mini and 131 on Qwen3-4B. Neither lost a previously correct answer there. Both retained all eight verified review decisions.

**Holding the exact same review prompts and answers fixed**, omitting the historical projection lost 14 earlier successes on Inkling and 60 on Qwen. This isolates a benefit of protecting measured directions. It does not show that protecting those directions preserves a skill on another input.

| 220 fresh old-skill answers | Frozen correct | Prior isolated correct | Active correct | Prior answers recovered / lost |
|---|---:|---:|---:|---:|
| Inkling | 173 | 167 | 173 | 7 / 1 |
| Qwen | 149 | 161 | 158 | 11 / 14 |

Inkling brought back seven frozen successes at the cost of a newly learned preference answer. Relative to frozen it gained zero and lost zero. An aggregate comparison with the base would have hidden the loss. Qwen gained 26 and lost 17 versus frozen. Its losses versus the prior receiver included composition, exceptions, invoices and tools. Undo restored the previous decision function in both sessions.

## Did the extra reviews improve unfamiliar answers?

Each entry is fixes / losses relative to the untouched decoder. The earlier isolated controller had no new evidence. All review selectors received the same hidden states from unpaired requests. Each chose eight, with subsequent evaluation performed from one fresh observation per prompt and no oracle, paired prompt or task ID.

| Fresh panel | Full correction | Prior isolation | Active | Active correct / complete pairs |
|---|---:|---:|---:|---:|
| Inkling, ten executable tasks (240) | 11 / 12 | 9 / 7 | 9 / 7 | 143 / 32 |
| Inkling, eight CLINC contrasts (192) | 2 / 1 | 1 / 0 | 1 / 0 | 154 / 58 |
| Inkling, eight families excluded from review (192) | 5 / 0 | 5 / 0 | 4 / 0 | 114 / 18 |
| Qwen, ten executable tasks (240) | 38 / 29 | 38 / 29 | 38 / 29 | 127 / 8 |
| Qwen, eight CLINC contrasts (192) | 13 / 2 | 7 / 0 | 7 / 0 | 147 / 53 |
| Qwen, eight families excluded from review (192) | 42 / 39 | 36 / 33 | 42 / 39 | 115 / 21 |

On the families excluded from review, Inkling retained four of five opportunities with zero frozen regressions, but its parent had all five. Qwen gained six additional correct answers while losing six parent successes. Performance on families denied review cannot establish whether selection was effective on the eligible pool.

The controller found 35 strict disagreements among 432 review prompts for Inkling and 67 for Qwen. The verifier favored the full update on three of eight Inkling questions and four of eight Qwen questions. Both controllers concentrated all eight checks in three executable task families apiece. No CLINC request was selected. We evaluated all 18 eligible families anyway. These are binary contrasts over held-out CLINC150 test utterances, not the standard multiclass benchmark. Their interpretation is limited by the label mapping. Unseen means unseen in the experiment's learning data. The checkpoints' original training data are unknown.

## Selection versus alternative uses of eight checks

The primary utility was fixes minus twice regressions on 432 evaluation questions. Ties are errors. We kept one common calibration strength across methods, fixed on historical data. Utility is computed per arm, with no post-hoc choice of a different candidate for each family.

| Eight-check method | Inkling fixes / losses | Qwen fixes / losses |
|---|---:|---:|
| Predicted consequences | 10 / 7 | 45 / 29 |
| Near the switch threshold | 10 / 4 | 45 / 29 |
| Integrated variance reduction | 7 / 2 | 44 / 29 |
| Largest remaining direction | 4 / 4 | 44 / 29 |
| Uniform random, seed 112 | 9 / 7 | 45 / 29 |
| Same queries, no historical projection | 11 / 9 | 6 / 8 |
| Score and hidden-state ridge classifier, uncertainty queries | 7 / 2 | 45 / 29 |

Against the best matched selector the utility difference per 100 questions was −1.62 for Inkling (95% interval −4.63 to 0) and 0 for Qwen (0 to 0). A zero interval here reflects identical observed family effects. Ten random seeds averaged −1.6 and −12.2 utility points over 432, compared with −4 and −13 for the proposed selector. Qwen's strongest unrestricted utility was zero from leaving it frozen. Changing the earlier pair metric to plain geometry or rotating partners did not show a consistent advantage for true pairing.

Intervals use 10,000 paired resamples of 18 whole families with a fixed observed rival, seed 112. They omit checkpoint and rival-selection uncertainty. This is evidence from two models and one prior learning trajectory each. The 16-review Qwen prefix reached 279 correct versus 274 at eight reviews but lost 19 prior successes on the separate old-skill panel. We retained the eight-review result as specified.

## Why did the active controller make no additional corrections there?

[Exploratory follow-up](../examples/active112/DIAGNOSTIC.md) · [All measured ranges and controls](../benchmarks/active112_format.json)

We froze both fitted controllers. First we asked whether *any* combination of the eight verdicts on the same selected identities could change an eligible test answer. Of 26 Inkling endpoint switches or ties, 25 were reachable. Of 85 Qwen cases, 43 were reachable. This is a per-request upper bound. Different requests can need incompatible verdicts. None of the hypothetical verdicts is a license to change a verified answer.

The **actual** verdicts changed the signed margin by more than 1e−7 on 432 Inkling and 249 Qwen examples, yet changed no final choice versus the isolated parent. The same updates changed 10 and 25 answers on the new old-skill checks. A controller can influence a nearby group of requests while leaving the intended decisions unchanged.

Then we changed just the surrounding wording of all 432 cases back to the review style. We kept the questions, labels, checkpoints, chosen evidence and policies fixed. All comparisons below are against 11.1 **in the same wording**.

| Review-style wording | Changed choices | Newly correct | Previously correct lost | Net |
|---|---:|---:|---:|---:|
| Inkling | 15 | 7 | 8 | −1 |
| Qwen | 58 | 22 | 35 | −13 |

A switch between a tie and another incorrect response can change a decision without changing correctness. These are repeated measures on the same examples. The intervention establishes sensitivity to the presentation. It does not isolate which token or internal layer caused it. The most informative next design would use multiple wordings per reviewed incident and test whether the *direction of benefit* agrees across views before making a change, charging every extra read.

The private **review_range** diagnostic was added after this observation. We compared it against all 256 fixed-identity verdict combinations on the 844 original test inputs and 432 reformatted inputs per model. Every reachability decision agreed. The largest absolute discrepancy at a margin endpoint was below 5 × 10⁻¹¹. The diagnostic is not used to select the reported policy.

## Cost and integrity

| Work per model | Inkling | Qwen |
|---|---:|---:|
| Fresh review and test reads | 1,276 | 1,276 |
| Tokens | 65,174 | 49,287 |
| Initial capture wall time | 476.25 s | 95.45 s |
| MLX peak during initial capture | 16.45 GiB | 7.56 GiB |
| Additional matched wording reads | 432 | 432 |
| Extra capture wall time | 145.23 s | 33.47 s |

Each matched arm is charged all 432 review-pool and 844 evaluation reads and eight outcomes. Each observation bank was physically captured once and reused. Each model ran separately. Peak observed swap growth was zero. All primary arms took under 40 ms for cached selection, common pool setup and vectorized scoring, within a two-second CPU allowance. These are per-run measurements, not guaranteed latency. The 360 historical answers and inherited vectors were identical across comparisons and reused from prior studies. A new user must also obtain that evidence, train or restore a receiver, and run qualification. All ablations and sensitivity seeds together cost more than any single policy. Review cost here is label count from a simulated local oracle, not human time. Checking the opposite answer against the same record does not supply a second independent observation.

The design had a common decoder, review and CPU cap. Actual elapsed costs vary. No-change and static controls use zero new reviews. A caller with an approved receiver could skip the selection pool entirely. The controller adds no serving-time model pass. The optional private sensitivity calculation needs extra dot products. Serving uses the same representation width as 11.1.

Fit locks precede the first new test join. The independent rectangular solve matched the selected coefficients within 3 × 10⁻¹² and all 844 signs per model. The larger read limit used to fit and audit the sessions reproduced all original training receipts and weights. No model weights changed. File locks are local change detection, not independent third-party custody. This study establishes neither unrestricted autonomous improvement nor a unique advantage from ORIG's question selector.
