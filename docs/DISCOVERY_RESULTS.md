# Does picking a training strategy pay for itself?

**No on this study.** Evolve 3.5 can run a bounded competition and resume the winner. Its persistence score produced exactly the same final checkpoints as selecting by the latest complete-pair accuracy across all 16 model/task/seed combinations. Keep discovery opt-in. For this panel, start with plain paired training and compare it with the frozen model. Do not ship the Qwen3 spatial adapters.

## Paid comparison

Percentage of held-out sources with **both** prompts answered correctly. Each cell averages four matched seeds. Higher is better. The last column gives the difference from plain training in percentage points and the paired 95% interval. The winner of a row was not known in advance.

| Model and source | Frozen | Plain | Harder side | Fixed active | Discovery | Difference from plain |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 · 1,024 paths | 6.64 | 58.25 | **59.33** | 58.06 | 58.81 | +0.56 [−0.17, +1.29] |
| SmolLM3 · 1,024 paths | 6.05 | **49.54** | 47.83 | 49.00 | 47.58 | −1.95 [−2.98, −0.90] |
| Qwen3 · 872 reviews | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| SmolLM3 · 872 reviews | 73.74 | **74.17** | 73.77 | 73.19 | 73.42 | −0.75 [−1.38, −0.14] |

**Zero of four comparisons met the predeclared threshold.** The large gains over frozen on longer spatial paths occur with all three recipes. They establish learning on this task. They don't establish an advantage from discovery. On Qwen3 reviews every policy returned the frozen checkpoint because no visited trial improved complete development pairs. The zeroes measure that readout and fallback. They do not measure each rejected adapter's test accuracy.

The unit matters. Across the four seeds, discovery fixed 126 plain-training errors and lost 103 successes on Qwen3 paths. The corresponding counts were 213 and 293 on SmolLM3 paths, 29 and 55 on SmolLM3 reviews, and zero each on Qwen3 reviews. These are paired seed-by-source counts with repeated subjects.

| Difference vs plain, points | 3501 | 3503 | 3509 | 3511 |
|---|---:|---:|---:|---:|
| Qwen3 paths | +0.29 | +1.95 | 0 | 0 |
| SmolLM3 paths | −3.22 | −1.95 | +3.32 | −5.96 |
| Qwen3 reviews | 0 | 0 | 0 | 0 |
| SmolLM3 reviews | 0 | −1.15 | −2.18 | +0.34 |

## Why the selector missed

| Model and source | Latest individual | Latest pairs | Wrong pairing | Other model's choice | Discovery | Hindsight best with eight blocks |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 paths | 58.81 | 58.81 | 58.81 | 58.18 | 58.81 | 59.35 |
| SmolLM3 paths | 46.75 | 47.58 | 47.58 | 48.24 | 47.58 | 50.78 |
| Qwen3 reviews | 0 | 0 | 0 | 0 | 0 | 0 |
| SmolLM3 reviews | 73.42 | 73.42 | 73.39 | 74.00 | 73.42 | 74.25 |

* On SmolLM3 paths the chosen recipe missed the best eight-block option on all four seeds. Even a perfect choice among the three development-selected short trials would have gained only 1.24 points over fixed plain. The ceiling relative to plain was +1.10 on Qwen3 paths, +0.08 on SmolLM3 reviews and zero on Qwen3 reviews. The original three-point goal was outside the observed menu. This bound applies only to these trials and this checkpoint rule.
* Giving the chosen recipe the full twelve blocks and reselecting by development would have changed the four row means by −0.02, −0.61, 0 and 0 points, respectively. Extra late practice did not repair the choice. Development selection can itself prefer a worse checkpoint. This comparison is retrospective.
* Reverse-row shuffling barely changed the output. Swapping the strategies between models helped on both SmolLM3 panels. There is no robust evidence here for a distinct advantage from temporal persistence, correctly paired pilot scores or model personalization. This control changes selection alone. The underlying paired training and final checkpoint rule remain in force.
* Discovery chose hard, hard, plain, plain on Qwen3 paths and hard, hard, active, active on SmolLM3 paths. SmolLM3 reviews chose plain followed by three active trials. A strategy can win a pilot while failing to produce a deployable update.

## What changed and what broke?

The Qwen3 baseline got 86 of 96 protected completions and SmolLM3 got 76. Every selected Qwen3 path adapter lost previously correct coding completions, respectively 2, 3, 3 and 3. All four would be vetoed. All three fixed training recipes also lost coding answers in every Qwen3 path seed. We observed zero losses for the selected SmolLM3 checkpoints. Qwen3 reviews retained the starting model. No adapter was promoted.

With discovery, pair accuracy at six and seven steps was 60.35% and 57.28% on Qwen3 and 47.22% and 47.95% on SmolLM3. Removing the label restriction and checking the top vocabulary token instead gave 53.66% and 47.97% over both lengths. For reviews, unconstrained first-token complete pairs fell to 0% and 0.14%, respectively. A natural-language answer that begins with another token fails this diagnostic. No claim about free-form generation follows.

## Resource accounting

The main study ran 48 complete trajectories, 576 saved training blocks and 11,520 optimizer steps. One policy uses 384 updates and 221,952 padded suffix positions on paths or 96 updates and 179,712 positions on reviews. Positions count training and monitoring calls once each, without multiplying for backward passes. The trial prefix includes all paid pilot work. Losing pilots are charged, including the ones from which no candidate was retained.

| Mean seconds per job | Setup | Discovery fit | Plain fit | Hard fit | Active fit | Discovery final read |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 paths | 2.60 | 16.88 | 16.93 | 17.17 | 17.00 | 9.87 |
| SmolLM3 paths | 4.30 | 26.17 | 26.17 | 26.51 | 26.24 | 20.41 |
| Qwen3 reviews | 4.65 | 10.58 | 10.69 | 10.59 | 10.59 | 18.74 |
| SmolLM3 reviews | 8.58 | 16.80 | 16.57 | 16.57 | 16.91 | 36.63 |

Setup counts opening the model and building training features as a cold job. Timed blocks include synchronized training, feedback, development scores and array snapshots. They exclude JSON writes. Controller replay took under 5 ms per discovery job on average for each panel. Final read counts a full test prefill and one selected suffix. The study shared identical prefixes and repeated selections across policies. The four complete evaluation passes together took about 232 seconds including checkpoint checks, retained-skill checks and shared inference, excluding model loading. Training blocks across the whole control grid took about 848 seconds. These sums exclude preflight, data preparation, live replication, diagnostics, packaging and CPU analysis. No equal-wall-time or energy claim.

The live controller then ran the first seed on all four model/task combinations, using 960 additional updates for validation. It trained only the affordable prefixes. All four receipts, including checkpoint identities, matched their replays exactly. The live runs took 17.61 and 12.98 seconds for Qwen3 paths and reviews, and 27.10 and 21.13 seconds for SmolLM3, with feature extraction included and model loading excluded.

## Follow-up · Is the receiver stuck on one letter?

This analysis was added after the development failure and before opening the scoring labels. It cannot change the primary results. Qwen3's plain trial on seed 3501 ended with 60 of 64 complete teaching pairs, yet the development format produced zero. Even the frozen model chose A on **all 1,744 held-out review prompts**. Individual accuracy was exactly 50%, with zero complete pairs.

We rendered the same 64 development reviews twice for the frozen model. In the teaching template Qwen3 got 28 complete pairs. In the development template it got zero. Combining the two orientations by summing aligned logits gave 56 and 31 correct review decisions, respectively. Removing the space before the answer letter still yielded zero complete development pairs. This shows a format-sensitive receiver. It cannot establish that Qwen3 lacks the underlying skill.

| Frozen review model, 872 sources | First only | Reverse only | Both independently | Both after median centering | One pooled answer | Wrong reverse control |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | 428 | 444 | 0 | 42 | 480 | 478 |
| SmolLM3 | 743 | 712 | 643 | 514 | 739 | 576 |

The first and reverse columns are extra single-query checks added during analysis. Requiring two independent correct answers is harder than decoding a single consistent answer. Centering subtracts the development median logit gap. Pooling aligns answer identities and sums logits, equivalent to a conventional two-view ensemble. Shifting the backward view one row breaks its link to the review. On Qwen3 the mismatched control came within two answers of pooling. SmolLM3 used the pairing, yet pooling lost four answers to the first order alone. The selected SmolLM3 adapters scored 745, 742, 737 and 743 pooled. No new training advantage follows.

**Product decision.** Show choice collapse, ties and paired recoverability before recommending more training. Keep the automatic selector experimental. The most informative next test is whether a short, charged check of prompt format and answer tokenization on separate development sources can prevent wasted trials. Compare it against a conventional prompt sweep and freeze both before a new test. This study did not run that optimization.

## What the study can tell you

This asks whether a short demonstration of learning transfers to the rest of **one** training budget. The candidate set, labels, budgets, metric and decision rule were written by people. The selector sees paired development logits and named successes. It receives no model ID or final answers. No optimizer synthesis, verifier generation, cross-task meta-training, weight deployment or open-ended self-improvement is involved.

### Design fixed before training

* Two full local checkpoints, [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) and [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1). MLX 0.32.5, MLX LM 0.32.2, Python 3.12.2, NumPy 2.5.5, M4 Max with 64 GB. Four matched training seeds 3501, 3503, 3509 and 3511. Seeds change initialization and sample order. They share one split.
* **Directions.** A synthetic transfer panel built from the [3.4 StepGame-derived course](MASTERY_RESULTS.md). Train 64 groups of one to three steps and validate on 16 triples plus 16 four-step groups. The new test has 512 six-step and 512 seven-step multisets, grouped modulo inversion. Randomize their sequence, then invert every step. No external solver at prediction. Both directions checked against coordinate addition. This measures length transfer in a controlled language.
* **Reviews.** 64 train and 64 development reviews from the [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) training file. Equal class counts, 5–14 words, exclude exact normalized matches and shared five-word sequences with validation or previously selected reviews. Score all 872 public validation reviews twice, swapping the letter assignments. Development and validation share a prompt format different from training. Prior work used SST-2 and shorter paths. Pretraining exposure is unknown. This is a paired reformulation outside the official leaderboard.
* **Training.** Rank 8 adapters on query, value, output, gate and down projections across the last four blocks, with 884,736 trainable parameters on Qwen3 and 1,179,648 on SmolLM3. AdamW, gradient norm cap 1, cosine decay to 5% of the initial rate over the full horizon, per-sweep relative update limit 0.04. Use 0.00065 for directions and 0.00025 for sentiment. Frozen earlier layers cached. Trained logits use the corresponding output columns. Final scoring takes those columns from a full vocabulary projection. The public general-purpose API uses full forwards.
* **Paired training controls.** Plain averages the two cross-entropies. Hard averages plain loss with the mean worse-direction loss. Active uses [3.4 reciprocal loss and rehearsal](MASTERY.md). At two classes reciprocal loss equals the worse cross-entropy since there is only one competing class after reversing. With more classes, different rivals can be hardest in each direction. Active also changes rehearsal, so a difference between arms cannot be assigned to the loss alone.
* **Budget.** Every paid block has eight pairs per batch and equal padded positions, updates, train feedback and development reads. Directions have four sweeps per block, reviews one. Fixed branches receive 12 blocks. Discovery pays two for each of three pilots and six more for one continuation. The winner has eight blocks. No restarted optimizer, free refit or unused pilot refund. Conventional fixed training could omit some instrumentation. Compute here means matched model work with monitoring. Device time, host overhead, memory and energy need separate accounting.
* **Decision.** The [predeclared rule](DISCOVERY.md#how-selection-works) uses two consecutive observations. All strategies select among their own eligible checkpoints with the same development tie-breaking and preservation fallback. Pilot-only negative controls shift reverse rows by one. Swapping borrows the other model's chosen recipe within task and seed, then uses the target's own eight-block trajectory. This diagnostic assumes that choice is available. A hindsight best among all shorter trials is an upper bound for this menu, unavailable to the live controller.
* **Primary outcome.** Correct highest logit in both orientations, ties wrong. First-token forced choice without pooling or external tools. Require at least +3 percentage points vs plain, paired 95% lower bound above zero, and no loss against either hard or active per model and task. Simpler selectors test attribution. Average the four paired correctness differences for each source before 10,000 paired bootstrap resamples, random seed 35. Intervals condition on these models, runs and panels. They do not cover architecture choice, new training sets, multiple comparisons or dependence between related reviews.
* **Preservation.** A separate audit checks 32 reasoning, 32 coding and 32 knowledge completions on the starter panel. Every token must be the top prediction at its gold prefix, without scoring EOS. One lost previously correct completion blocks promotion. This is limited coverage and does not test free-running generation. Protected answers were withheld from the selector for this study. The interactive trainer also accepts explicit development protections.
* **Integrity.** Smoke-test every arm on both models first. Generate complete trajectories for fixed controls. Replay only affordable prefixes, seal decisions before held-out decoding, reload adapter files and require development logits to reproduce exactly. Compare cached and full inference on sample batches. Score after all four panels are decoded. A separate scalar implementation recounts pilot utilities and all complete-pair totals and checks every adapter hash. File integrity is local and does not prove independent authorship.

[Reproduction commands](../examples/discovery/README.md) · [API](DISCOVERY.md) · [Controller](../src/origami/evolve/discovery.py) · [Scalar checks](../examples/discovery/verify.py)
