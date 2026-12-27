# Evolve 7.1 · Does the learned relationship change the answer?

[Developer guide](EVOLVE71.md) · [Reproduction](../examples/operators71/README.md) · [Why 7.0 needed a harder task](EVOLVE70_RESULTS.md)

**Both models used a learned interaction to solve unfamiliar combinations.** The same model, utterances and roster produced different decisions under different learned policies. Substituting the other policy sent performance back near 25% chance. A conventional low-rank network came close. The harder word-meaning benchmark did not meet the transfer criterion.

## The comparison that matters

The measured models are frozen Qwen2.5-0.5B and SmolLM2-360M base checkpoints. Each predicts a continuous outcome vector before receiving candidate descriptions. The operator runs outside the frozen model using its hidden features. In the native route we then write the predicted vector and outcome keys into calibrated attention layers. Both methods use the same decoder, vocabulary, candidate names, field encodings and training triples.

| Four-way hidden policy | MLX Qwen | MLX SmolLM | PyTorch Qwen | PyTorch SmolLM |
| --- | ---: | ---: | ---: | ---: |
| **Learned operator, native route** | **62.14%** | **58.11%** | **62.27%** | **57.96%** |
| Tuned factor network, native route | 61.07% | 57.45% | 60.99% | 57.54% |
| Substitute the wrong learned policy, native | 25.57% | 25.07% | 25.76% | 25.08% |
| Learned operator, direct similarity | 62.47% | 57.94% | 62.34% | 57.81% |
| Tuned factor network, direct similarity | 61.30% | 57.36% | 61.20% | 57.36% |

Each model answered 3,072 policy cases, each rendered under two assignments of the answer names. MLX was primary. Its decoder got **3,818 and 3,570 of 6,144** token decisions right. Direct decisions are independent of names and counted once. A tied or off-list top vocabulary token fails. There were 9 and 11 such misses. The same four names and two alias layouts are used by the learned operator and its conventional rival for each panel. No output masking.

**How often did the policy really change the answer correctly?** Of 1,536 paired cases, the correct outcome switched on 1,120. Counting both name assignments gives 2,240 opportunities to answer both sides correctly. Qwen achieved 931 (41.6%) and SmolLM 805 (35.9%). This is more demanding than answering one side. Performance is still insufficient to automate consequential policy decisions.

**How often did a whole grid work?** For each fixed statement the other text varied four ways. Qwen solved all four in 335/1,536 rows and 262/1,536 columns. SmolLM did so in 225 and 170. Across 384 rendered grids, just 2 and 5 respectively had all 16 answers correct. Averages conceal incomplete mastery.

**Uncertainty.** The primary native gains over the tuned factor network were +1.07 and +0.65 percentage points. Descriptive paired 95% intervals were [−0.16, +2.38] and [−1.07, +2.44]. We used 10,000 resamples of 12 held-out topic groups, nesting repeats, policies and alias layouts together. Each model shares a fit and endpoint descriptions within each panel. These intervals describe variation among those groups. The 6,144 predictions are correlated. The predeclared three-point superiority criterion failed.

## Where the signal came from

| MLX control | Qwen | SmolLM |
| --- | ---: | ---: |
| Matched-rank PCA, native | 23.52% | 25.91% |
| Shuffle verified outcomes and refit, native | 25.02% | 25.31% |
| Remove the fitted interaction terms, native | 23.78% | 24.89% |
| Remove either input, direct | 25.00% | 25.00% |
| Separately refit an additive model, direct | 24.22% | 24.97% |
| Full product kernel, direct | 23.83% | 25.29% |
| Full centered feature kernel, direct | 24.25% | 24.38% |
| Gaussian kernel, direct | 24.51% | 25.85% |
| GELU neural network, direct | 40.27% | 37.50% |

The response-guided subspaces outperformed variance-selected axes under the same rank constraint. The equally supervised factor network also learned the interaction. This supports conditional learning as the source of the gain. Neither the existence of an interaction nor its useful low rank is exclusive to this algorithm. The extra decoder pass did not consistently improve on direct matching.

### Why the simple 7.0 explanation fails here

In every 4×4 grid, each of the four answers occurs once per row and once per column. The exact same utterance takes every possible answer as the other input changes. Holding the roster fixed, a method with only one input cannot exceed 25%. A general additive scorer can exceed 25% on some grids, but cannot strictly win every cell. For scores of the form `a(input, answer) + b(context, answer)`, summing the correct score over the grid gives exactly the sum of the four-answer average scores. If the correct answer strictly won everywhere, its sum would have to be larger.

The fitter never receives this rule, a category ID, or a hidden lookup table. The experimental harness constructs the two worlds using separate random permutations of topics and modular addition. A user supplies two fields and verified outcome examples. The method learns a conditional mapping from those triples. The data generator knows the true rule. If you already have the underlying topic IDs and rule, use the exact rule.

## External stress test

We also used all 638 SuperGLUE Word-in-Context validation examples. The task asks whether a marked word means the same thing in two sentences. The two classes were assigned opaque endpoint descriptions. We tested both assignments to output names, giving 1,276 token decisions. This is a custom readout evaluated against the original labels, outside a standard leaderboard submission.

| Word meaning | MLX Qwen | MLX SmolLM | PyTorch Qwen | PyTorch SmolLM |
| --- | ---: | ---: | ---: | ---: |
| **Learned operator, native** | **59.25%** | **57.21%** | **59.25%** | **56.50%** |
| Tuned conventional pair model, native | 58.93% | 57.84% | 59.09% | 57.84% |
| Learned operator, direct | 59.25% | 56.27% | 59.72% | 56.90% |
| Conventional pair model, direct | 59.25% | 58.31% | 58.93% | 58.15% |
| Majority class | 50% | 50% | 50% | 50% |

The transfer gate required 60% native accuracy and a three-point advantage with positive lower bounds over the majority and the development-selected alternative in both models. It failed. The MLX operator used additional aligned features on this task. Matched-rank PCA with those same features scored 59.25% and 57.99% in the decoder. This leaves no evidence for a general word-meaning advantage from the response-guided basis.

## Protocol and scope

- **Policy data.** Two panels each used 24 BANKING77 topics, 24 CLINC150 topics and four separate CLINC150 response topics. Across panels, 4,560 distinct normalized utterances were checked against source metadata and earlier exclusions. The utterances are real. The pairings and outcomes are artificial. Each topic occurs in training, while test crosses and their texts are new. This is different from generalization to wholly new topics.
- **Design.** Group each field into six sets of four topics. Fit independently on offsets 2–5 between groups. Reserve offset 1 for development and offset 0 for test. For each of two policies per panel, fit on 1,536 triples, select using 192 and evaluate 768 before remapping. The base skill maps use separate verified within-topic pairs. Every method gets the same continuous target labels. A model can learn the rule without guessing the survey designer's strings.
- **Language data.** For WiC, an independent set of 256 positive training pairs fits a shared skill. Fit the operator on 2,048 pairs and develop on 822, using 840 and 48 normalized words respectively. The validation split contains 599 other normalized words. Word groups are the resampling unit. This corpus was used in earlier work. Pretraining exposure is unknown.
- **Selection.** Aggregate direct accuracy over development cases for each model and task. Keep the first maximum within each family. Select the strongest conventional family the same way. The operator and the factor network each had 36 configurations after expanding the development comparison. Both selected rank three for the policy task. The three-step refinement used whitening shrinkage 0.015 and ridge 0.08 for Qwen or 1.0 for SmolLM. The selected factor networks used 150 epochs. All hyperparameters were fixed before final scoring. Refit the selected configurations on PyTorch encodings without retuning.
- **Acceptance.** Both MLX models cleared 45% native, 10% complete rows and columns, a positive gain over applying the wrong operator and ten points over additive and shuffled controls with positive paired lower bounds. They cleared the five-point attribution criterion against PCA. Neither the stronger superiority claim nor external transfer cleared the required criteria.
- **Portability.** On the same policy cases, switching from MLX to PyTorch changed 124 Qwen decisions and 46 SmolLM decisions. It fixed 42 and 9 while losing 34 and 18 previously correct answers. Similar averages do not imply interchangeable checkpoints. Bind maps and operators to the same model and backend.

## Compute, access and use

This comparison matches examples, independent source reads, outcome descriptions and native decoder positions. Wall time and floating-point operations can differ. Each native policy method used 116,736 final-pass positions per model, including both remappings. Inference from fresh text also needs input and candidate encodings. Each saved policy operator was 20,472 bytes in addition to its three separately reusable skill maps and the frozen model.

| First MLX run, seconds | Qwen | SmolLM |
| --- | ---: | ---: |
| Shared development capture, including both tasks, loading, skills and calibration | 21.24 | 17.66 |
| Shared test capture, including both tasks and reload | 5.94 | 4.05 |
| Operator fit and prediction, four policy books from cached features | 0.19 | 0.19 |
| Factor network fit and prediction, same books | 4.42 | 1.73 |
| Operator through frozen decoder | 8.93 | 9.04 |
| Factor network through frozen decoder | 8.90 | 9.01 |

The first network fit includes library startup. Direct matching skips the last two rows. The model forward passes dominate once inputs are included. The time advantage observed in the small CPU fit should not be extrapolated to a full training run. Development search was separate. The retained 36-configuration policy grids took about 6.9 seconds per model for the operator and 35–41 seconds for the factor network, excluding prior exploratory trials, other families and shared preparation. Training the operator is deterministic for fixed numerical inputs and settings. GPU precision, batching and platform differences can still change answers.

For an application, first try direct matching and measure errors on a private independent test. Use the native route when understanding the decoder or working with its internal computation is a requirement. The missing test is whether a verified operator transfers to a new population with a genuinely different policy and outcome language. The existing work does not show general semantic mastery, automatic discovery of the verifier, or durable changes to the frozen base model.

### Additional checks after the locked run

With imported dependencies warm, four alternating-order repetitions on identical cached policy inputs reproduced the original direct decisions. Fitting and predicting all four books took about **0.19 seconds** with the operator versus **1.68 seconds** with the factor network per model. That difference concerns the selected CPU implementations. It excludes encoding, model startup, search and the native decoder.

The installed public API refit and reopened all five operators for each model and backend. For 448 sampled single-case calls, direct and native choices each reproduced their respective batch decisions. The synthesized vectors were numerically close, with some batching differences. This is a replay check on the study data.

The first shipping demo failed all four backend/model combinations by choosing the same person every time. We kept the study locked, revised the separate fixture and distinguished withheld pairs from unfamiliar wording. [See the demo notes](../examples/operators71/README.md#what-the-shipping-fixture-tests). Demo results are development evidence only.
