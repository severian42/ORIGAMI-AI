# Evolve 3.6 · When should you spend an update?

**The receiver changed what worked. The adaptive rule did not beat strong conventional selection.** Across 24 model, task and seed combinations, the full controller scored 73.04% on individual answers. Plain fine-tuning with fallback reached 63.55%. Letting an ordinary development selector use the same paired evidence, templates and checkpoints raised that to 73.12%. The paired difference against this stronger alternative was −0.07 percentage points, with a 95% interval from −0.89 to +0.73. The predeclared two-point advantage failed. All differences use unrounded scores.

## What the decisions tell a developer

* **Check the readout first.** The adaptive controller kept the base weights and changed the readout in 21 runs. Fifteen used ordinary ridge regression, three used averaging, and three used the relational residual. No run chose the original readout unchanged. Preservation is exercised in [tests](../tests/test_receiver36.py). We have no estimate of how reliably it is selected in naturally occurring cases where it is optimal.
* **The same task can call for different interventions.** For the spatial task SmolLM3 gained 18.03 points over its best development-selected frozen readout. These three runs account for the entire 2.25-point macro gain over frozen search. Qwen3 used frozen calibration on this task. Its nine candidate checkpoints each broke a previously correct development anchor. This says which candidate was eligible under the protection rule. It does not establish what an unrestricted adapter would have achieved.
* **Training less often and spending less compute are separate outcomes.** Full adaptive selected trained weights 3 times, conventional selection 12 times. Each full strategy was charged 2,688 updates and 6,125,328 padded input positions for fitting and monitoring. The early screen avoided three SmolLM3 sentiment training runs, reducing this to 2,496 updates (−7.14%) and 5,788,356 positions, with identical final scores. One live run reproduced the early choice with zero updates. The remaining early decisions are replays. Equivalent savings from giving a conventional method the same screen are possible.
* **Protection was useful but incomplete.** Plain training passed the development filter and still lost a previously correct held-out completion in each of two Qwen3 paraphrase jobs. The adaptive and both conventional selectors had zero such losses. Twenty-one adaptive choices had no active adapter, so unchanged unrelated answers there were expected. Only three trained choices faced the final check. This is limited evidence about forgetting.
* **The decision has a ceiling.** The adaptive choice tied the best held-out score among the eligible action leaders in 15 of 24 runs, missing it in all three SmolLM3 entailment runs. Even hindsight selection among those leaders averaged only 73.89%. The 0.85-point remaining gap is smaller than the target gain. This ceiling is specific to these candidates and splits. Testing stronger transformations or new problem types is more informative here than retuning a cutoff.

## What can we attribute to ORIG?

On SmolLM3 paraphrases, the learned residual reached 69.61% versus 68.30% without it. Across all tasks, removing just this option cost 0.16 points with an interval spanning zero. Deliberately mismatching its teaching pairs cost 0.78 points. That control can change which method is selected and a damaged candidate can lose to a simpler menu. It supports careful pairing, without proving superiority to conventional calibration. Removing the decision thresholds actually raised the mean by 0.24 points. There is no demonstrated accuracy advantage from those gates.

For developers, start with a frozen comparison when training is expensive. The full trial is useful for measuring what additional training buys and which skills it risks. Keep the experimental receiver opt-in. These results concern paired, constrained decisions with a supplied inverse. They do not show broad reasoning improvements, autonomous discovery of the inverse, or changes to the model's underlying knowledge.

[Use the API](RECEIVER36.md) · [Reproduce the comparison](../examples/receiver36/README.md)

## Generalization by task

Mean individual accuracy in percent across three seeds. Each source has two orientations. The last column uses the best test-scoring action among the eligible development leaders per seed. It is a hindsight reference.

| Task | Original | Plain | Conventional | Products | Frozen search | Adaptive | Hindsight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 · paths | 12.01 | 12.01 | 54.69 | 48.05 | 54.69 | 54.69 | 54.69 |
| Qwen3 · SST-2 | 50.00 | 75.25 | 87.96 | 87.96 | 87.16 | 87.16 | 88.11 |
| Qwen3 · MRPC | 50.00 | 67.20 | 75.25 | 75.25 | 75.25 | 75.25 | 75.25 |
| Qwen3 · RTE | 51.08 | 64.44 | 68.23 | 68.23 | 68.23 | 68.23 | 71.36 |
| SmolLM3 · paths | 12.79 | 56.93 | 61.39 | 63.02 | 43.36 | 61.39 | 61.39 |
| SmolLM3 · SST-2 | 83.43 | 89.93 | 91.86 | 91.86 | 91.86 | 91.86 | 92.70 |
| SmolLM3 · MRPC | 51.84 | 68.06 | 68.79 | 69.28 | 69.61 | 69.61 | 69.85 |
| SmolLM3 · RTE | 68.77 | 74.61 | 76.77 | 78.10 | 76.17 | 76.17 | 77.74 |

## What each comparison cost

Accuracy is an equal-weight mean over eight model and task combinations. Differences are full-budget adaptive minus the indicated row in percentage points. Intervals are paired 95% bootstrap intervals. Updates and held-out protection vetoes are totals across 24 jobs. Columns share trajectories.

| Method | Individual % | Both % | Difference | Interval | Updates | Vetoes |
|---|---:|---:|---:|---:|---:|---:|
| Original response | 47.49 | 19.25 | 25.55 | [23.92, 27.19] | 0 | 0 |
| Aligned logit average | 55.02 | 55.02 | 18.02 | [16.08, 19.98] | 0 | 0 |
| Plain training with fallback | 63.55 | 51.93 | 9.49 | [8.07, 10.94] | 2688 | 2 |
| Conventional selector | 73.12 | 71.79 | -0.07 | [-0.89, 0.73] | 2688 | 0 |
| Conventional plus products | 72.72 | 71.85 | 0.33 | [-0.66, 1.30] | 2688 | 0 |
| Same gates, no residual | 72.88 | 72.88 | 0.16 | [-0.40, 0.72] | 2688 | 0 |
| Mismatched correction fit | 72.27 | 72.27 | 0.78 | [0.15, 1.39] | 2688 | 0 |
| Same menu, no gates | 73.29 | 72.83 | -0.24 | [-0.99, 0.50] | 2688 | 0 |
| Frozen calibration | 70.79 | 70.79 | 2.25 | [1.67, 2.83] | 0 | 0 |
| Adaptive, early exit | 73.04 | 73.04 | 0.00 | [0.00, 0.00] | 2496 | 0 |
| Adaptive, full budget | 73.04 | 73.04 | 0.00 | [0.00, 0.00] | 2688 | 0 |

Mean seconds per job. Fit includes setup, probes, training where requested and observation of available development checkpoints. Select times include policy computation and checks on the recorded arrays. Read is one selected test pass, audit is the separate protected check. These are reconstructed single-policy costs with shared prefixes charged per policy. Numerical spot checks and cache sharing affect timing.

| Method | Fit (s) | Select (ms) | Read (s) | Audit (s) | Preserve | Calibrate | Train |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original response | 16.07 | 0.71 | 22.87 | 2.0 | 24 | 0 | 0 |
| Aligned logit average | 16.07 | 0.72 | 22.87 | 2.0 | 0 | 24 | 0 |
| Plain training with fallback | 30.67 | 2.56 | 22.11 | 1.92 | 3 | 0 | 21 |
| Conventional selector | 30.67 | 1.71 | 21.24 | 2.0 | 0 | 12 | 12 |
| Conventional plus products | 30.67 | 2.48 | 21.25 | 2.0 | 0 | 12 | 12 |
| Same gates, no residual | 30.67 | 1.71 | 21.29 | 2.0 | 0 | 20 | 4 |
| Mismatched correction fit | 30.67 | 2.64 | 21.29 | 2.0 | 0 | 19 | 5 |
| Same menu, no gates | 30.67 | 2.59 | 21.24 | 2.0 | 0 | 12 | 12 |
| Frozen calibration | 16.07 | 0.73 | 21.28 | 2.0 | 0 | 24 | 0 |
| Adaptive, early exit | 29.36 | 2.34 | 21.28 | 2.0 | 0 | 21 | 3 |
| Adaptive, full budget | 30.67 | 2.65 | 21.28 | 2.0 | 0 | 21 | 3 |

## Paired effects and seed variation

The three adaptive accuracies are for seeds 3601, 3607 and 3613. The difference is against the conventional selector in percentage points. Hits count matches to the hindsight ceiling including ties, out of three. Frozen outcomes can repeat exactly.

| Task | Sources | Clusters | Adaptive % by seed | Difference | Interval | Hits |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 · paths | 512 | 512 | 54.69, 54.69, 54.69 | 0.00 | [0.00, 0.00] | 3 |
| Qwen3 · SST-2 | 872 | 872 | 87.16, 87.16, 87.16 | -0.80 | [-1.87, 0.23] | 2 |
| Qwen3 · MRPC | 408 | 399 | 75.25, 75.25, 75.25 | 0.00 | [0.00, 0.00] | 3 |
| Qwen3 · RTE | 277 | 262 | 68.23, 68.23, 68.23 | 0.00 | [0.00, 0.00] | 1 |
| SmolLM3 · paths | 512 | 512 | 62.11, 62.30, 59.77 | 0.00 | [0.00, 0.00] | 3 |
| SmolLM3 · SST-2 | 872 | 872 | 91.86, 91.86, 91.86 | 0.00 | [0.00, 0.00] | 1 |
| SmolLM3 · MRPC | 408 | 399 | 69.61, 69.61, 69.61 | 0.82 | [-3.41, 4.98] | 2 |
| SmolLM3 · RTE | 277 | 262 | 76.17, 76.17, 76.17 | -0.60 | [-5.50, 4.26] | 0 |


## Study design

**Question.** Under an equal training and monitoring budget, can the extra residual receiver and paired decision thresholds improve unseen answers beyond a conventional development selector? Separately, can an early screen avoid updates? This is a local engineering experiment on paired classification. Training recipes, prompts, allowed relations and costs were supplied by the experimenter. The controller does not know a model or task name when it chooses.

**Locked design.** The primary target was at least two percentage points of macro individual accuracy above both default-form plain training and the conventional selector. Require a paired lower 95% bound above zero and no additional protected-panel vetoes. We also required beating the nonlinear comparator added before locking decisions. A pre-training protocol, an amendment for that control, code hashes and per-run receipts are retained locally. Choices were sealed before decoding. The controller never reads validation labels. The dataset builder handles them, so this is procedural separation within one project. Some public datasets were used in past studies. Pretraining exposure is unknown. No public leaderboard submission.

### Inputs and scoring

* [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) and [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1) on one 64 GiB M4 Max. MLX 0.32.5, MLX LM 0.32.2, Python 3.12.2, NumPy 2.5.5. Three paired seeds 3601, 3607, 3613 vary adapter initialization and batch order. All seeds share one split. Frozen-only choices can be identical across seeds.
* [Spatial course](MASTERY_RESULTS.md). One to three steps for 64 teaching examples, four or five for 64 development examples. Test on 256 new eight-step and 256 new nine-step direction multisets grouped up to inversion and rendered in random order. Invert every step for the paired question. Self-inverse multisets excluded. Verify labels by vector addition. Evaluate the nine direction words through single-token logits with no external solver.
* [GLUE SST-2 and MRPC](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c) and [SuperGLUE RTE](https://huggingface.co/datasets/aps/super_glue/tree/3de24cf8022e94f4ee4b9d55a6f539891524d646) use all 872, 408 and 277 public validation examples respectively. Reverse answer assignments while keeping meaning fixed. Each task uses 64 teaching and 64 development sources sampled from the training file with length filters, no exact shared normalized sentences across splits and no artificial class balancing. No truncation or test-to-training token duplicates. Development sampling and class mix need not represent another population.
* Two templates per question, two directions per template. Fit each calibration on the same teaching rows used for the adapter. Select on development only. The final task is the conditional first-token decision among the allowed labels. For a new source a selected receiver gets the two directions of **one** template. A tie fails the item. Complete pairs require both correct. Methods reconstructing the second answer by a known inverse get structural consistency by design. Individual accuracy is primary.
* An independent scalar check recounts item and pair scores, protected answer losses, raw label assignment, direction arithmetic, trial identities and budget. It uses the saved choices and logits. It cannot authenticate a run or rule out an error in the original prompts.

### Which computation is being compared?

All paid selectors see the same trajectory. The initial baseline has no adapter effect. Train a rank-eight adapter on the final four blocks' query, value, attention output, gate and down projections. The trainable counts are 884,736 and 1,179,648 respectively. AdamW uses paired cross-entropy, a global gradient cap of one, a cosine schedule down to 5% and a per-sweep relative norm limit of 0.04. Each batch has eight pairs. Both orientations are always present and each example alternates wording across sweeps. Spatial checkpoints occur at 4, 16 and 32 sweeps with peak rate 0.00065. Language checkpoints occur at 1, 4 and 8 with peak rate 0.00025.

The full comparison sets `sufficient=None`, so it always observes all three trained checkpoints and charges all updates including rejected ones. The standard API defaults to an early exit at 90% development item accuracy. The study simulates this option from exactly the available prefix and separately exercises a live early stop. Only a decision that stops before optimization can save that work. A post-trial decision to calibrate saves deployment of the adapter.

**Alternatives and attribution.** All methods share base weights, source IDs, model inputs, labels, adapter settings, fitted-data access, eligibility guards and test scoring. The primary conventional selector searches independent logits, forward-only and reverse-only decisions expanded by the supplied inverse, aligned logit averaging, centering, template choice and joint ridge classification. The additional nonlinear selector also considers an elementwise product method. The adaptive controller adds the [residual correction and paired gate](RECEIVER36.md#what-is-being-fit). We separately remove that correction, disable the gate and shift only the reverse teaching scores used to fit the correction. These last checks address mechanism attribution. They do not remove the paired question design or repeated observations.

**Known-answer checks.** The first synthetic test accidentally encoded the target in the magnitude of either view and survived reverse shuffling. We retained that failure in the study notes. The corrected [fixture](../tests/test_receiver36.py) balances each sign marginal and sets the answer by sign agreement. The residual and conventional product readouts both solve the interaction. A linear ridge fit cannot separate it. This confirms the implementation can use a relationship, without establishing unique access to one.

**Protection.** At each checkpoint an adapter that breaks even one previously correct answer among 44 separate starter anchors is ineligible. The independent final panel has 96 starter completions across reasoning, coding and knowledge. Require the highest-logit token at every gold prefix, excluding EOS. A single loss blocks promotion. This audit measures the side effects of the retained adapter outside the routed class decision. It cannot certify preservation on other skills or answers generated autoregressively. No skill was deployed.

**Uncertainty.** Average paired item differences over seeds before resampling. Group exact repeated normalized sentences and connected pairs within each task. Keep all views of each original source together. Use the same cluster samples for both models, 10,000 percentile resamples with seed 36. Macro means weight each of the eight model-by-task cells equally. These intervals condition on the exact trained models and splits. They do not quantify model-population or seed uncertainty. Comparisons are unadjusted for multiplicity.

**Timing.** The optimized runner caches the frozen prefix and uses direct label-column projections on training and development. It tests sample batches against full uncached forwards. Predictions use a full vocabulary projection followed by the allowed-token restriction. All required distinct decisions are evaluated once and reused. Both wordings are padded to the same width within a held-out batch, and a single selected wording is charged. Trial costs include model setup as a cold job, prefill, protected checks, training, snapshots and development measurements. Repeated policies are counterfactual replays of shared work, not additional physical training runs. Position counts are padded model inputs, excluding separate numerical checks. Elapsed time includes numerical checks within the respective phases, excludes some logging and does not establish equal energy or latency. Unused MLX buffers were capped at 1 GiB during SmolLM3 decoding after increased swap use. Both model arms used the same scoring rules.

[Reproduce](../examples/receiver36/README.md) · [Implementation](../src/origami/evolve/receiver.py) · [Scoring](../examples/receiver36/report36.py) · [Verification](../examples/receiver36/verify36.py)
