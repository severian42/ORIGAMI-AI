# Evolve 7.4 · What stayed after the archive was removed?

**Two small models learned a customer’s usual destination from investigated records. They often repeated it when the customer asked for something else.** Keep the learned operation narrow.

[Try the course](../examples/internalize74/README.md) · [Read the implementation contract](EVOLVE74.md)

## The cold restart

Each model saw three separate courses of 16 fictional accounts with randomly assigned, balanced shipping preferences. Each account had ten teaching phrasings and one separate validation question. The resolver had to identify a missing preference from the same ambiguous message. The app supplied the account ID, available files, reference event semantics, task vocabulary and an independent checking function. All outcomes were simulated. No personal history was used.

After training, a separate Python process loaded the local base and an approved numeric skill. It received questions with account names. No investigator, training archive, answer table, resolver, grading key or previous KV state was loaded. It measured the approved change and restored the base before opening experimental controls. Eight new phrasings per account gave 384 decisions per model and backend. These test **new wording about known accounts**. We did not test inferring an unseen person's preference.

| Model and backend | Frozen → retained, two choices | Fixed / broke | Gain in points, paired 95% interval | Exact first token, all vocabulary |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B MLX | 192 → **337** | 167 / 22 | +37.8 [28.1, 47.4] | 0 → 118 |
| SmolLM2-360M MLX | 190 → **294** | 119 / 15 | +27.1 [16.7, 37.8] | 1 → 50 |
| Qwen2.5-0.5B PyTorch | 194 → **333** | 166 / 27 | +36.2 [27.3, 45.1] | 0 → 119 |
| SmolLM2-360M PyTorch | 190 → **294** | 118 / 14 | +27.1 [16.7, 37.5] | 1 → 47 |

The two choices are single tokens with leading spaces, home and store. The unrestricted column counts exact next tokens, not generated sentences. The paired bootstrap resamples 16 subjects within each course, retaining their eight readings together, 10,000 draws with seed 740. The limits are conditional on three shared fits and the chosen phrasings. The two backends are technical replications. The predefined useful difference was 10 points with a positive lower bound.

MLX course results out of 128 were 114, 120, 103 for Qwen and 117, 114, 63 for SmolLM. On both backends SmolLM rejected course three because one previously correct validation answer was lost. The base was scored on all 128 questions in that course. Only 17/48 Qwen accounts and 15/48 SmolLM accounts were right on every new wording on MLX. On one previously taught form the MLX counts were 48/48 and 40/48.

## What caused the improvement?

| Same verified training data and native features | Qwen MLX | SmolLM MLX | Qwen PyTorch | SmolLM PyTorch |
|---|---:|---:|---:|---:|
| Direct ridge write | 301 | 303 | 296 | 303 |
| Ridge with soft rehearsal | 327 | 324 | 325 | 320 |
| Hard protected projection, before admission | 337 | 331 | 333 | 332 |
| Hard projection, after admission | 337 | 294 | 333 | 294 |
| Permuted whole-account lessons, before admission | 218 | 224 | 219 | 225 |

Compare the three ungated candidates to isolate the projection. Direct ridge omits protection. Soft rehearsal targets zero change on the same anchors. On MLX the raw hard projection gained 10 and 7 additional answers over soft rehearsal. The **shipped-policy simulation** beat raw rehearsal on Qwen and lost to it on SmolLM. Controls were never authorized for deployment. A stronger claim of general superiority would require equivalent deployment gates and more tasks. Most of the gain was achievable with simple verified supervision. Direct ridge actually generated more exact unrestricted first tokens than the retained path on both models.

The update modifies the computation of the last MLP down projection via a rank-one Evolve branch. Export holds one vector, 4,864 floats on Qwen or 2,560 on SmolLM, plus digests. The model supplies the other direction. Removing the branch exactly restored every baseline decision, gap and first token. The source checkpoint stayed unchanged. These experiments establish an association carried in learned parameters. They do not establish a general reasoning improvement, autonomous creation of truth or compounding across successive courses. A stored dictionary with the confirmed preferences and account IDs could answer all 48 direct lookups without training, if retention of that table is acceptable.

## Where the learned default interfered

| Challenge | Qwen MLX | SmolLM MLX | Qwen PyTorch | SmolLM PyTorch |
|---|---:|---:|---:|---:|
| Follow an explicit exception, out of 48 | 47 → 11 | 47 → 17 | 47 → 10 | 48 → 17 |
| Identify the destination to avoid, out of 48 | 24 → 0 | 24 → 8 | 24 → 0 | 24 → 9 |
| Unrelated first tokens changed, out of 384 | 73 | 37 | 76 | 37 |
| Guard first tokens changed in a different batch, out of 24 | 3 | 0 | 0 | 0 |

Unrelated prompts are a reused local set of 128 BANKING77 and CLINC150 utterances per course. A changed continuation is a measure of interference, not automatically an accuracy loss. Eight protected prompts were projected out and checked at fitting. Qwen MLX still changed three first tokens when these were batched differently on restart. We cannot claim preservation. A single high-confidence rule also made mistakes. Requiring the unrestricted token to match the pair choice at gap ≥5 gave Qwen MLX 9 errors in 126 attempts and SmolLM MLX 2 in 52.

## A narrower deployment test

After those failures, we implemented `recall`. A trusted application must explicitly authorize the subject, operation and skill receipt. Two fresh formulations must agree at absolute logit gap ≥5. Otherwise the app has to investigate. This uses two constrained readings. The app already knows whether the request is for a default, an exception or another task.

In exploratory replay, 34/48 Qwen and 19/48 SmolLM MLX defaults were answered with no observed mistake. We then fixed the procedure and tested **32 further accounts** in two new MLX courses. No tuning on these people. No answer table in the cold process.

| Fresh accounts | Answered correctly | Wrong | Needed investigation |
|---|---:|---:|---:|
| Qwen | 19 | 0 | 13 |
| SmolLM | 17 | 0 | 15 |

For each model all 96 denied operations returned no learned answer and incurred no learned read. This protection is provided by the application contract. These small counts cannot establish a zero error rate or autonomous intent detection. The experiment measures how often help could be skipped, not the elapsed time saved compared with an indexed lookup.

## Discovery and reliability

Across the main courses each model and backend saw 48 ordinary cases, plus eight adverse patterns repeated three times. On the ordinary cases, 48 of 96 native decisions were correct before investigation. All 96 proposed outcomes were correct after investigation, including a second order in the opposite context using the learned observation. Each account required one historical probe, two verified order outcomes and on average 2.25 charged file examinations after indexing. Of the eight adverse patterns, five lacked support, three produced a plausible proposal, and none was taught. The latter included shared false evidence, a missing check and a contradicted check. Simulated event truth and validation labels are external supervision.

A separate 512-case source stress test used five simulated independent channels and two additional mirrors, with historical correctness estimated from 100 other cases per channel.

| Policy | Correct | Wrong | Deferred | File charges |
|---|---:|---:|---:|---:|
| Count every file | 388 | 124 | 0 | 3,584 |
| One vote per independent source | 487 | 25 | 0 | 2,560 |
| Majority of the three strongest channels | 496 | 16 | 0 | 1,536 |
| Calibrated search, cap 3 | 426 | 3 | 83 | 1,107 |
| Calibrated search, cap 7 | 489 | 8 | 15 | 1,274 |

Simple three-way voting solved more cases. Selective search made fewer wrong calls at the price of deferrals. With shared upstream errors every policy made the same **135 mistakes**. Independent verification cannot be replaced by counting copies.

## Costs and audit

Seconds on one local Apple Silicon host, sequential runs. Acquisition includes model setup, calibration, archive construction, indexing, probing and adjudication. Fit includes loading the teaching model, extraction and the gate. Cold audit includes baseline, retained, rollback and four experimental readings. Tuning, repeat checks and packaging are separate. These timings do not establish speed superiority.

| Model | Acquisition | Fit | Control fitting | Cold audit |
|---|---:|---:|---:|---:|
| Qwen MLX | 19.82 | 1.95 | 1.42 | 11.76 |
| SmolLM MLX | 10.36 | 1.73 | 1.26 | 10.60 |
| Qwen PyTorch | 69.63 | 3.47 | 2.20 | 25.70 |
| SmolLM PyTorch | 37.37 | 3.23 | 2.14 | 53.67 |

Fitting processed 6,966 Qwen and 7,314 SmolLM input tokens per backend. A PyTorch/MPS half-precision batch produced non-finite output in untouched SmolLM. Individual rows and full precision succeeded. The first attempt was discarded before scoring. The corrected cold reader retried 105 affected batches as singletons across all arms, including baseline and rollback. All other model/backend combinations reproduced their original scores, gaps and tokens exactly without retries. An independent recount checked every native outcome and the structure of the ten retained skill files. See [reproduction instructions](../examples/internalize74/README.md).
