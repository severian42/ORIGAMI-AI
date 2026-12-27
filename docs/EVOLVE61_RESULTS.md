# Evolve 6.1 | Does predicting inheritance help?

**The selector lost the shared-budget comparison on both local models.** A short trial was good at finding an adapter that already knew how to emit A or B. That was a poor predictor of which training start would learn the new routing decision. Keep predictive inheritance opt-in.

[Try it](EVOLVE61.md) · [Reproduce the study](../examples/inheritance61/README.md)

## Decision for developers

For a short-text routing job, test a character classifier and a frozen readout first. When you need a generative adapter, plain supervised LoRA was the strongest standard training option here. The results below measure forced use of the training candidates. The actual Evolve product can reject them or serve a frozen alternative. This experiment does not measure retention of old skills, longitudinal self-improvement, or unrestricted generation.

## Locked comparison

Every row covers 1,152 pair exposures. The first two numeric columns give successful pairs on each checkpoint out of 576. The next three give totals under different constraints. The three-second column is primary. Seconds show total measured adaptation time used by completed checkpoints in that column. The final column includes separate evaluation, model reads and adapter loading as applicable. It is the time to grade all 2,304 requests, not time per request. Costs are equivalent standalone paths reconstructed from the same runs.

| Strategy | Qwen | SmolLM | 3 s cap | 40 update cap | 30 main updates | Fit s | Evaluation s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Predictive inheritance** | **388** | **283** | **671** | 772 | 772 | 121.8 | 25.3 |
| Same trials, token loss alone | 363 | 283 | 646 | 742 | 742 | 121.7 | 25.4 |
| Predictions rotated within parent | 360 | 278 | 638 | 753 | 753 | 121.6 | 25.4 |
| Neither | 379 | 215 | 594 | 795 | 716 | 123.9 | 25.1 |
| Previous teaching pair only | 428 | 275 | 703 | 887 | 821 | 124.2 | 25.0 |
| Previous LoRA weights only | 389 | 308 | 697 | 793 | 743 | 120.0 | 25.9 |
| Both | 404 | 314 | 718 | 809 | 771 | 119.7 | 25.2 |
| **Supervised LoRA** | **479** | **390** | **869** | 924 | 831 | 124.9 | 25.2 |
| Supervised LoRA with previous pair | 449 | 346 | 795 | 862 | 780 | 124.7 | 25.3 |
| Supervised with all practice labels supplied | 489 | 411 | 900 | 935 | 887 | 125.0 | 25.3 |
| Unchanged model | 0 | 0 | 0 | 0 | 0 | 0 | 21.8 |
| Four demonstrations | 3 | 21 | 24 | 24 | 24 | 0 | 33.5 |
| Frozen hidden-state ridge | 446 | 474 | 920 | 920 | 920 | 0 | 8.6 |
| Character TF-IDF centroids | 470 | 470 | 940 | 940 | 940 | 0 | 0.2 |

Frozen methods have no gradient updates. Fitting or acquiring their readouts is counted in evaluation. They directly choose from known labels, while generative methods must also emit the requested format and terminate. The text classifier never calls a language model. It sees the same 20 teaching requests. It repeats the same decisions on relabeled data and across models, so it has 288 distinct pairs. The unchanged base got zero individual requests right under this output contract. That is a weak reference for preservation. The extra-label supervised method is a privileged control.

**Compared with plain LoRA**, prediction solved 58.2% versus 75.4% of pairs. It won 114 pairs and lost 312. On individual requests it corrected 185 errors and broke 439 correct answers (1,736 versus 1,990 correct). The four-block paired interval on the difference was −21.6 to −13.5 percentage points. All four blocks were negative.

**Compared with token loss alone**, adding the weaker-side penalty helped by 25 pairs, or 2.17 points. It changed only 3 of 48 decisions, all on Qwen. Those changes gained 20, 2 and 3 pairs. The interval was 0 to 5.73 points. SmolLM made identical choices under both rules. The 33-pair gain over rotated decisions had an interval of −0.87 to 7.03 points. This is weak evidence for attribution.

## Did the selector predict the winning start?

At 30 main updates the selector tied or won on **13/48** decisions. Uniform random choice would average 16 hits including ties. Just using examples would hit 21. Among the 33 decisions with a unique winner, prediction found four. It chose weights alone 33 times, both 12 times, examples twice and neither once. The best per-task assignment in hindsight would have solved 949 pairs versus 772 for prediction. That gap is a diagnostic and requires knowledge of the answers.

At the same 30-step horizon, replacing the current reference pair with the parent's pair while starting fresh helped 31 targets and hurt 15. Inheriting only weights helped 24 and hurt 22. Their effects did not simply add. The interaction summed to −77 pairs (both − weights − examples + neither), with mixed signs across targets. Examples alone had the best fixed result among the four recursive starts. The strongest training baseline still won.

## Follow-up after scoring | why a short trial can mislead

Both tokenizers encoded each answer as one letter plus one stop token. This permits an exact decomposition for this task. Let Y be the correct letter and q the prompt. The model's sequence loss is the sum of these three terms.

~~~text
−log P(Y | q, letter is A or B)     choosing between the two labels
−log P(A or B | q)                  entering the allowed answer set
−log P(stop | q, Y)                 ending the answer correctly
~~~

The last two terms measure format. The first depends only on the signed margin between the two letters. These are averages in nats per sequence over held-out teaching rows after two updates. Small rounding differences are expected.

| Trial start | Whole answer | Format | Choice between A and B |
|---|---:|---:|---:|
| Neither | 12.120 | 11.313 | 0.807 |
| Examples | 12.110 | 11.303 | 0.808 |
| Weights | 1.411 | 0.008 | 1.404 |
| Both | 1.591 | 0.008 | 1.583 |

An inherited adapter strongly reduced the cost of emitting a legal answer. Its average loss on the actual distinction was **higher**. This explains why whole-answer loss can reward transfer even as the new discrimination gets worse. It does not establish the cause of every later training difference.

**The budget also limited the possible gain.** We reloaded 44 additional snapshots to compute the last affordable state for every alternative after charging trial time. Even choosing the best of these four per task using the external answers gave only 802 pairs (Qwen 460, SmolLM 342). The same hindsight calculation with no trial charge and up to four rounds gave 886. These are ceilings for the recorded actions and checkpoint rule, with no guarantee for other schedules.

An exploratory selector using only conditional choice loss scored 850 at the 30-step horizon, versus 831 for supervised LoRA. Under the primary time cap it scored **641**, behind the original selector. It was devised after observing results and has no independent validation. A future test should use an untouched task family and a substantially cheaper estimate of choice quality.

## What was locked before training

Twelve binary support-routing problems drawn from the standard BANKING77 train and test splits. Each of four parent tasks has three unrelated child label pairs. All 32 intent IDs are distinct. Filter empty, short and long texts, remove duplicates after case and punctuation normalization, and shuffle within each class. The tasks share the support domain. These are constructed binary problems using real requests. This is not the 77-way leaderboard.

The first seed uses the same code convention across parent and children. The second reverses the child code convention while changing the seed. The requests remain fixed. No separate effect of the code reversal is identifiable. In each run the four parents supply 16 teaching pairs each. Each target uses ten teaching pairs, four practice pairs, eight development pairs and 24 external test pairs. The two members of a pair are distinct requests with opposite labels. These are balanced pairs, not minimal edits or two messages by the same person.

One M4 Max, local base Qwen2.5-0.5B and SmolLM2-360M, MLX backend, rank 8, depth 4, batch 8, learning rate 0.001. Seeds 113 and 287. Each parent is trained once per model and seed with supervised LoRA. Every sibling sees the same parent state and the same first teaching pair from that parent. Parent access is forced in this component study, including if the kept state is the base. This isolates training from earlier route selection. No branch is deployed.

The selector commits to a choice before fitting any full branch. It uses two steps on each of four starts, testing the remaining four teaching pairs. A control uses the identical trial outputs with the weaker-margin penalty removed. The full branches then run in seeded random order for four rounds of ten steps each. Candidate snapshots must improve on development data without reducing exact accuracy or complete pairs, and remain within the relative norm limit of 0.09. Each round retains the best state so far. Independent scoring reloads those snapshots in a new process after all choices are fixed. The target test set is absent from the training script.

**Primary rule.** Count a pair only if both answers are correct. Compare the prediction with the strongest pooled fixed training policy, including supervised LoRA and supervised replay. Require at least five absolute percentage points, positive differences on both checkpoints, a positive lower endpoint of the paired parent-block bootstrap interval and a positive advantage over the token-only pilot. Frozen alternatives and supervised training with all practice labels supplied are reported separately. Repeated tasks across models and seeds stay in the same block. Four blocks give only descriptive uncertainty. The 1,152 pair exposures represent 288 distinct pairs and 576 distinct external requests.

**Compute.** Use the last complete checkpoint before three seconds per target on the measured learning curve. This counts mounting the in-memory start, trial work, practice generation, fitting and development checks. If none fits, use the unchanged base. A pilot reserves one round, leaving at most 30 main updates plus eight trials. Fixed methods can spend 40. The update-only analysis drops the clock limit. The equal-horizon analysis compares predictions with all four starts after 30 main updates, excluding trial overhead only for this diagnostic. Parent preparation, experiment-only snapshot I/O, model setup and external scoring are outside the adaptation cap. A retrospective common cap does not establish identical joules, live interruption latency or throughput.

## Accounting and checks

The four serial jobs took 1,317.0 seconds including setup (10.7 s), shared parent fitting (47.5 s), every alternative, discarded trials, extra rounds, and snapshot round trips. All 16 parent fits met the development thresholds. The study spent 14,464 optimizer steps across all alternatives. The primary predictive path took 1,274 steps including 384 discarded trial steps and 24.9 s of trials. It completed one, two or three main rounds on 10, 35 and 3 decisions. Plain LoRA completed three or four rounds on 29 and 19 decisions, spending 1,630 steps. The controls share the trial bank. The update-only comparison allowed 38 versus 40 updates and used 173.8 versus 146.4 seconds respectively. A pre-existing parent is assumed. If building the parent bank solely for this experiment, charge its cost to methods that require it.

Separate external scoring took 378.6 seconds including loading and verification. The two synthetic development controls added 576 updates and 37.1 seconds. A separate recount reproduced all 48 locked choices and 78 aggregate counts directly from predictions. An initial follow-up audit (27.3 s) failed a digest check because the diagnostic code added observations to its in-memory copy of the primary score object before computing the binding. The stored primary data stayed unchanged. The corrected follow-up (26.1 s) used an isolated mapping and reproduced the exact same additional observations. Neither follow-up trained the models.

The binary tasks, parent assignments, hyperparameters and decision rule were fixed before target training. No external labels enter the training process. The scoring process reads them only after the fitting jobs finish. The paired bootstrap enumerates all 256 ordered resamples of four equally sized parent blocks. Treat these intervals as descriptive, especially for the strongest comparator selected from the table. Timing is from one laptop and includes ordinary system variability. The design gives evidence about the training choice on this panel. It does not show that the earlier adapter, any particular readout or the procedure for learning improves recursively.
