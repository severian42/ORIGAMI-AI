# Evolve 7.3 · Does the model know what information it needs?

**A useful question can replace a full set of restatements in this controlled task.** With one off-target observation, Qwen and SmolLM corrected more errors than they introduced. Both still occasionally broke a correct answer. At a full question budget a conventional classifier with the same access tied or beat the hybrid. The most useful product feature was the ability to identify which cases were worth investigating.

[Local demo and reproduction](../examples/resolution73/README.md) · [API and equations](EVOLVE73.md) · [The original failure](EVOLVE72_RESULTS.md)

## What the observer knows

The test pairs a BANKING77 utterance with a CLINC150 utterance. A simulated policy decides which of four outcome descriptions fits that pair. Two different policies can assign different answers to the same texts. A frozen backbone provides representations and a native vocabulary readout. The app learns small external maps, interactions and historical response profiles from verified examples. There is no language-model weight update.

We excluded previously used normalized text, created 4,416 distinct study descriptions and fitted fresh maps for two disjoint panels. These reuse source domains and some older intent categories. Unused official train and test utterances were pooled. This is a controlled decision task using real text, not an official intent score or general reasoning benchmark.

Each panel has 16 live concepts per input role and four additional reference concepts per side. Each of the four policy books contains 1,088 training triples covering 272 distinct concept pairs, with two offsets held out. There are separate development, confirmation, protection, new-combination and practiced-combination texts. Every new 4 × 4 block contains each answer exactly once per row and column. There are 4 books × 4 blocks × 5 wordings × 16 cells × 2 token layouts = 2,560 readings per model and backend. Two token assignments of the same question are dependent.

The controller constructs checks using training records. The simulated service knows the independently annotated concept membership of an utterance and uses a historical response on a different pair. Every probe has at least one reference-only input. The service returns one Boolean. It has no access to the current pair's correct answer. Knowing membership is strong side information. The model does not invent missing facts. The operator alone, the passive baseline and the final answer checker have different access and must be interpreted separately.

## 1 · Before any final answer verification

The main comparison holds the learned geometry constant. The passive route already has verified groups, recovered prototypes and a native readout. The active route additionally chooses one yes/no check. Both are evaluated before any final veto. Corrections and regressions are relative to the passive route on each model.

| Frozen model | No question | One selected question | Fixed / lost | Net gain | Same task, practiced pairings |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B · MLX | 2,331 | **2,469** | 140 / 2 | +5.39 pp | 1,471 → 1,504 |
| Qwen2.5-0.5B · PyTorch | 2,330 | **2,470** | 142 / 2 | +5.47 pp | 1,471 → 1,504 |
| SmolLM2-360M · MLX | 2,265 | **2,417** | 154 / 2 | +5.94 pp | 1,457 → 1,511 |
| SmolLM2-360M · PyTorch | 2,264 | **2,418** | 156 / 2 | +6.02 pp | 1,457 → 1,510 |

Practiced columns have 1,536 readings each. The active route lost no practiced Qwen readings and one practiced SmolLM reading per backend. On the 1,024 protection readings it lost none on either backend. The predeclared gain target was two points with no net practiced decline. Both models passed. The separate zero-loss criterion failed.

The original 7.1-style operator scored 1,117 and 1,158 on MLX. Most of the gap from that baseline comes from adding verified concept groups and reconstruction. The contribution of this acquisition step is measured against the much stronger passive row above.

## 2 · Which question, and when?

Each active strategy can spend one bit. The quarter-budget comparison uses the 80 highest-priority cases in each 320-case book. Unselected cases retain the same passive prediction. The ranks use only pre-response quantities. We replayed separately logged independent reads at smaller budgets. They are counterfactual budgets, not measured savings from a production queue.

| MLX acquisition method | Qwen · 100% | Qwen · 25% | SmolLM · 100% | SmolLM · 25% |
|---|---:|---:|---:|---:|
| No extra evidence | 2,331 | 2,331 | 2,265 | 2,265 |
| Random check | 2,351 | 2,333 | 2,286 | 2,269 |
| Most balanced binary check by entropy | 2,477 | 2,433 | 2,413 | 2,356 |
| Expected value with ridge and neighborhood completion | 2,470 | 2,460 | 2,428 | 2,410 |
| Expected value with inverse relational reconstruction | 2,469 | **2,469** | 2,417 | 2,395 |

The conventional expected-value route uses the same reference labels, availability, output labels and native decoder. The 25% comparison for that rival is an additional analysis using the same passive fallback. On PyTorch the quarter-budget hybrid reached 2,470 and 2,396. With the single-request utility floor of 0.05 set from development, MLX asked on 778 and 782 of 2,560 readings respectively and matched the counts from always asking. The two alias layouts reuse the same underlying question. Real-world savings depend on feature and review costs.

For MLX, descriptive 95% intervals on the paired gain over passive were +2.62 to +8.28 points for Qwen and +3.59 to +8.09 for SmolLM. For the hybrid minus conventional ridge they were −0.82 to +0.63 and −1.45 to +0.23. Comparing the quarter-budget hybrid against entropy gave −0.23 to +3.59 and +0.16 to +3.28. We used 10,000 resamples of eight panel-by-left-topic blocks, nesting the two worlds, wordings and aliases together. The rosters and some contexts are shared. Treat the intervals as conditional. Backends are technical replications, not independent data. There is no established unique win for the inverse geometry.

### Why this requires trustworthy evidence

With every selected reply inverted, the hybrid reached **24/2,560** on Qwen and **6/2,560** on SmolLM on MLX. An informative question can be especially harmful when its answer is false. Under an independent identical sign-flip model the expected gain over passive reaches zero at about 5.6% and 6.3% flips when always asking. At the quarter budget those crossing points are 24.1% and 24.5%. This is an interpolation of the true and inverted arms, not a measured safety guarantee for correlated errors.

The runtime requires an independent answer check before changing a live output. An ideal scorer acting as that check requested 2,553 Qwen and 2,551 SmolLM reviews on MLX when validating all supported proposals for possible reuse. It accepted 2,466 and 2,415. With fallback to the original operator the guarded results were 2,491 and 2,454. Zero losses relative to that operator follow by construction from a perfect checker. A separate fact check is also required for storage. Verifier cost and failure rate are real application dependencies.

## 3 · Does a verified observation transfer?

We used only diagonal cases of each block for fact acquisition and verified their proposed decisions independently. The remaining twelve cells use different partner combinations and require a different answer from the corresponding diagonal. They had no additional probes and supplied no training labels. The memory retains predicates on an exact text in scope. It never stores a final answer for reuse.

| Model and backend | Cold | Reused facts | Fixed / lost | Fresh question on every follow-up |
|---|---:|---:|---:|---:|
| Qwen · MLX | 1,753 | **1,846** | 95 / 2 | 1,852 |
| Qwen · PyTorch | 1,752 | **1,846** | 96 / 2 | 1,852 |
| SmolLM · MLX | 1,703 | **1,816** | 115 / 2 | 1,809 |
| SmolLM · PyTorch | 1,703 | **1,816** | 115 / 2 | 1,810 |

Each row has 1,920 readings. The initial 640 diagonal readings cost one probe each. On MLX the controllers requested 637 and 638 decision reviews and retained 600 and 604 distinct facts across isolated layout runs. At least one retained observation applied to 1,552 and 1,530 follow-ups. Multiple facts can apply at once. Reversing stored evidence reduced Qwen to 641 correct and SmolLM to 583. These are raw memory-based proposals. No claim extends to semantic matching of arbitrary new phrasings, unrelated skills, or indefinite retention.

## 4 · What changed in the original failure?

In an exploratory replay of 7.2's ambiguous transaction text, we contrasted the two leading interpretations on the first historical context with different verified consequences. The one-bit response left unknown historical cells admissible. Before that update, the direct inverse ranking got two of four associated Qwen contexts right and none of the SmolLM contexts. Afterward both got all four right on both backends. This targeted, post-hoc diagnostic used a known failing input and direct scores. It is separate from the primary native evaluation.

## Resources and limitations

The local Apple M4 Max has 64 GB of unified memory. Initial map fitting and feature capture took 14.8 and 11.3 seconds for Qwen and SmolLM on MLX and 35.6 and 20.3 seconds on PyTorch. The seven-route native sweeps including calibration took 86.7 and 81.3 seconds on MLX, 144.7 and 142.3 on PyTorch. One cached route for all new readings took about 3.6–3.9 seconds on MLX and 6.1–6.4 seconds on PyTorch. Planning and reconstruction for that panel took approximately 0.12–0.15 seconds per active model versus 0.015–0.017 seconds for passive reconstruction in the vectorized study. The scalar API also computes the original output and enforces verification. These figures exclude dataset provisioning, previous studies, human review and real source latency. The comparisons match probe ceilings and native route counts. They do not demonstrate equal wall time or faster end-to-end deployment.

The biggest open question is reliability of naturally occurring observations. An appropriate next test would use a real application with a time-stamped independent event log, an unavailable or ambiguous observation path and a separate future outcome as truth. Fix a joint observation and review budget before collecting outcomes.
