# Can a model learn to compose relationships?

[Guide](MASTERY.md) · [Reproduce](../examples/mastery/README.md)

**There is a model-specific win.** Trained only on shorter direction lists, SmolLM3 answered both directions of longer lists correctly 54.6% of the time with adaptive rehearsal, 47.2% with ordinary training and 52.1% with a hard-pair control. Qwen3 did better with conventional training. Transfer to new English wording remained difficult. We keep the new training objective opt-in.

For deployment, distinguish the decoder from the application. Correctly recognized directions can be composed exactly by an external solver. That result says nothing about whether the decoder can do it on its own. Neither full-generation integration run qualified for export.

[Verified teacher](#what-can-three-verified-examples-establish) · [Unseen wording](#can-a-decoder-recognize-a-relationship-expressed-in-new-language) · [Decoder-only chains](#did-the-language-models-learn-composition-themselves) · [Costs](#training-budget-and-integrity)

## What can three verified examples establish?

Assume a complete 3×3 unit grid with four known inversion pairs and a known neutral symbol. Allow a query to name two steps and return their combined direction. Preserve counts until the end of a path. This is a finite, noiseless identification problem.

**Three adaptive queries are necessary and sufficient in the worst case. Four fixed queries are necessary and sufficient.** The [exhaustive certificate](../examples/mastery/certificate.py) enumerates 384 assignments (4! × 2⁴). The 48 distinct answer tables each contain eight assignments related by signed axis permutations. These transformations commute with addition and componentwise sign, so the surviving convention yields identical answers at every length.

1. Repeated steps, cancellations and moves with the neutral symbol are already determined. Each of the other 24 unordered probes has only six possible answers. Two adaptive probes yield at most 36 histories and cannot separate all 48 tables.
2. An explicit depth-three tree separates all 48. [Independent library verification](../examples/mastery/identification.py) used 128 observations total, with zero disagreements on 48 × 729 ordered triples. Greedy splitting also resolved all 48 within three probes. Choosing the first informative probe resolved 42.
3. All 2,024 possible fixed triples of informative probes leave ambiguity. The best produces 46 distinct histories, with 44 uniquely identified cases. Uniform fixed triples identify 71,424 of 97,152 cases. Four fixed questions suffice. The certificate prints an indistinguishable pair, a separating question and a working four-question set.

This is a benefit of adapting the observations within a known family. It does not establish that the minimax implementation is uniquely necessary. A Gaussian kernel ridge model on symbol counts, augmented with inverse examples, identities and cancellations, answered 10,272 of 34,992 triples. That control lacks the exact grid prior. Known arithmetic on the correct coordinates is perfect.

**A wrong review can survive.** In each world, replace the first reply with the first possible wrong symbol and answer the next two honestly. The planner detected 37 contradictions. The other 11 worlds yielded a unique incorrect map. An independent verifier and an audit outside the search loop remain essential.

## Can a decoder recognize a relationship expressed in new language?

[StepGame](https://ojs.aaai.org/index.php/AAAI/article/view/21383) is synthetic. From the [pinned training data](https://huggingface.co/datasets/michaelszx/StepGame/tree/6d859381dfd518cae3f073b268aaa323bf4dcf04), replace the first and second entities of a single-relation statement with A and B. Ask for A's direction from B, then exchange the names and ask again. Exclude 60 malformed training examples and two conflicting template groups from supervised splitting. Split the 206 remaining wordings by reversal family with seed 3401. Teach 134 pairs, choose checkpoints on 32 and reserve 40. Each pair is one sample, even if evaluated under two seeds.

The base checkpoints were Qwen3-1.7B and SmolLM3-3B. Fit rank-eight LoRA to the query, value, attention output, gate and down projections of the last four blocks. The remaining parameters stay frozen. For the primary task, the real decoder competes among nine single-token direction names. Report unrestricted top tokens separately. This constrained research harness isolates the objective. The ordinary `RSI.mastery` path uses full completion training, replay, stopped answers and deployment gates. These are different tests.

All arms see the same pairs in the same order within each seed. Plain uses mean cross-entropy. Hard averages plain loss and the worse directional cross-entropy per pair. Guided takes the worse directional margin for **each competing label** before log-sum-exp. Checkpoints must sustain at least 95% complete teaching pairs over two epochs to unlock familiar wording, plus 75% on development pairs to suggest transfer. Select by gate level, development pairs, development items, teaching pairs, lower worse-side loss and earliest tie. Keep all 64 epochs even after passing. Score every branch offline, including blocked ones.

| Model | Objective | Teaching /268 | Unseen /80 | Unrestricted /80 | Two-view /80 | Lost old /192 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 | Plain | 266 | 45 | 27 | 56 | 5 |
| Qwen3 | Hard | 268 | **51** | **29** | **60** | 4 |
| Qwen3 | Guided | 268 | 49 | 22 | 58 | 2 |
| SmolLM3 | Plain | 261 | 29 | **10** | **43** | 0 |
| SmolLM3 | Hard | 268 | **30** | 9 | 40 | 0 |
| SmolLM3 | Guided | 264 | 27 | 7 | **43** | 0 |

Every pair requires two correct answers. The denominator of 80 covers 40 templates × two runs. Unrestricted means the unmasked first token only. All arms eventually reached 134/134 on teaching pairs. Eleven of twelve selected checkpoints passed only the familiar-language gate. The sole higher promotion (Qwen3, plain, seed 3413) scored 24/32 on development and **26/40** on held-out wording. The gate is a rehearsal heuristic. Its threshold did not transfer reliably.

The planned win required at least +5 percentage points against plain per model, a positive lower confidence bound and no loss against hard. For guided versus plain, Qwen3 gained 12 pairs and lost 8 (+5.0 points, 95% paired bootstrap −7.5 to +16.25). SmolLM3 gained 5 and lost 7 (−2.5, −11.25 to +5.0). Against hard, differences were −2.5 and −3.75 points. The criterion failed. Intervals resample templates 10,000 times after averaging within template over the two seeds. They do not characterize model-to-model variance.

**Where was the signal usable?** Remove the later two adapted blocks at inference, retaining only earlier deltas. Guided yields 34/80 on Qwen3 and 32/80 on SmolLM3, versus 49 and 27 with all four. Keeping only the later two gives 5 and 24. This intervention implicates different interactions at the decoder. It cannot recover a unique internal mechanism. The same earlier-only check gives 31 and 30 for plain, 34 and 31 for hard.

A separate selector compares direct logits, pooling each prompt with the reversed logits of its partner, and centered, normalized ridge readouts on the final four layers (regularization 0.003, 0.1, 1, with or without pooling). It fits on teaching only and ranks by a 95% teaching floor, development pairs, development items and menu order. **All twelve trained branches selected simple pooling.** Pooling can use two evaluations for one directional answer. It enforces opposite predictions when there is a unique winner and can be consistently wrong. The paired trial already computed both views for every method. Deployment costs depend on whether both are available.

### Public end-to-end results with an external composer

Use all 100,000 StepGame test records, 10,000 per declared stratum. The 3.3 study touched a subset, so this is an exploratory repeat. The question endpoints and mentions define a graph. A shortest path follows source order to break ties. Entity renaming, a finite sentence vocabulary, reversal labels and the additive grid family are explicit inputs. The language model assigns each oriented edge a direction once. Only 416 model prompts are needed per branch. An external program follows the graph and combines these predictions. This is a structured pipeline score, **not free-form LLM accuracy on 100,000 independent prompts**.

The learner saw three checked two-edge training outcomes (zero-based source rows 10329, 10240, 10060). They reduced the possible encodings 48 → 8 → 2 → 1. A separately written formula using the actual coordinates matched the recovered solver on every scored path. This comparison identifies a way to acquire a missing map. A known correct map needs no training.

| Model | Objective | Direct + solver | Pooled + solver | Pooled, new wording on path |
|---|---|---:|---:|---:|
| Qwen3 | Plain | 79.03% | 82.18% | 67.38% |
| Qwen3 | Hard | 81.31% | **83.23%** | **70.75%** |
| Qwen3 | Guided | 80.34% | 81.77% | 68.04% |
| SmolLM3 | Plain | 69.70% | **74.75%** | **54.65%** |
| SmolLM3 | Hard | 71.20% | 73.08% | 51.68% |
| SmolLM3 | Guided | 69.54% | 73.80% | 54.01% |

Scores average both seeds. There were 40,171 direct routes, 59,128 routes of at least two steps and 701 unreachable questions counted wrong. The rightmost column covers 29,507 multi-step paths involving at least one of the 40 reserved forms. A separate script verified labels, oriented edges and shortest lengths against the original records. The private audit records numerators by stratum and actual length.

- **Known wording.** On all 14,908 multi-step paths entirely in the teaching vocabulary, exact lookup plus the solver and every pooled trained method scored 100%. The solver alone explains perfect composition given correctly identified steps.
- **Controls.** Across all rows, lookup with abstention scored 40.38%, character n-gram ridge 61.81%, and lookup backed by that ridge 65.40%. Frozen nine-token logits gave 10.79% and 21.17%. A selected linear probe on the frozen model with pooling scored 64.23% and 72.29%. Supplying the labels of every unambiguous template scored 94.14%. This last control uses privileged information. Conflicting templates and graph limitations remain.
- **Preservation.** Check every token of each reference completion under its correct prefix, excluding EOS. On 96 old reasoning, coding and knowledge prompts, frozen Qwen3 solved 86 and SmolLM3 solved 76. Guided Qwen3 gained one and lost one in each run. The unchanged net score hides two regressions. All six Qwen3 branches also lost at least one of 44 separate anchor completions, so the retention-aware replay declined to proceed. SmolLM3 lost none on either panel. This is a small diagnostic panel with neither free generation nor a general guarantee against forgetting.

## Did the language models learn composition themselves?

To separate composition from recognizing English phrasing, train fresh adapters on lists such as `Steps: east east west` followed by `Net direction:`. Only the three recovered training responses and the known symmetry family supply the teacher's composition rule. The teacher supplies **a full generated training set**, so counting this as three-example language-model training would be misleading.

Enumerate multisets of one to five nonzero moves and group each with its opposite. Shuffle with seed 3409, pick one order per group, and include the corresponding reversed directions in that order. Teach four single, twenty double and forty triple groups. Reserve twenty other triples for development and every four- and five-move group for the longer test (170 + 396). No repeated multiset or opposite crosses splits. Independent arithmetic scores every generated label. The model sees direction names as input. It receives neither coordinates nor a solver output at inference.

All recipes run 512 updates per seed. **Adaptive** adds the receiver-driven `MasterySchedule` to guided training. A quarter of each sweep is available to weak pairs from the earliest stage below 95% and its prerequisites. All branches measure every teaching example after every epoch. Adaptive requested 66 and 84 reviews on Qwen3, 85 and 88 on SmolLM3 out of 4,096 slots per run. Once the current vocabulary was learned, the schedule reverted to ordinary shuffling.

| Decoder | Training | Four /340 | Five /792 | Both /1,132 | Individual /2,264 | Unrestricted /1,132 | Pooled /1,132 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | Plain | 212 | 525 | **737** | 1,668 | 704 | **869** |
| Qwen3 | Hard | 213 | 524 | **737** | 1,655 | **706** | 851 |
| Qwen3 | Guided | 206 | 498 | 704 | 1,581 | 669 | 802 |
| Qwen3 | Adaptive | 208 | 505 | 713 | 1,612 | 691 | 836 |
| SmolLM3 | Plain | 155 | 379 | 534 | 1,367 | 532 | 739 |
| SmolLM3 | Hard | 168 | 422 | 590 | 1,421 | 589 | 738 |
| SmolLM3 | Guided | 149 | 386 | 535 | 1,364 | 534 | 725 |
| SmolLM3 | Adaptive | 176 | 442 | **618** | **1,429** | **619** | **746** |

**SmolLM3 improved on the primary decoder-only metric.** Adaptive scored 307 and 311 of 566 versus 259 and 275 for plain, 284 and 306 for hard, and 288 and 247 for the same objective without the scheduler. This is +7.42 percentage points over plain (135 recovered, 51 lost, paired interval +4.86 to +10.07), +2.47 over hard (+0.35 to +4.60), and +7.33 over guided (+4.86 to +9.89). The advantage over hard shrinks to eight extra individual answers out of 2,264. More of the correct answers occur together. The frozen model solved 65/566. None of the eight SmolLM3 chain checkpoints lost an old completion on the small panels.

**Qwen3 went the other way.** Adaptive trailed plain by 2.12 points (46 recovered, 70 lost, interval −3.89 to −0.35). It gained only 0.80 over guided (−1.15 to +2.83). Both adaptive seeds solved 17/20 development triples, more than the 16/20 under plain. That ranking reversed on longer chains. Frozen Qwen3 solved 48/566. The adaptive checkpoints lost four old completions across two runs and each lost one anchor. Better development performance did not certify length transfer or retention. The cross-model win criterion failed.

These intervals describe resampling the 566 groups with the two seeds kept together. The groups are a census under this grammar with one sampled ordering, and share many subpaths. They are **not** 1,132 independent generalization trials. The test concerns additive direction strings, not unconstrained reasoning or all word orders.

**A useful failure case.** Compressing the position to a sign after every step gives a wrong answer in 187/566 groups. On those groups, adaptive SmolLM3 solved 152/374 pair attempts versus 116 for plain. The same comparison favored plain on Qwen3 (189 versus 200). Knowing the actual moves and retaining counts solves all groups exactly. Use that inexpensive external solver whenever the inputs and assumptions permit it.

### Does pooling create new answers?

A post-hoc [diagnostic](../examples/mastery/diagnose.py) copies the direction with the larger gap between first and second place, inverting it for the partner. On unfamiliar language this matched the model-specific best pooled results of 60/80 and 43/80. For adaptive SmolLM3 on longer strings, the confidence rule got 748/1,132 versus pooling's 746. For plain Qwen3 pooling got 869 versus 856, including 10 cases where both original predictions were wrong. Two views help, but much of the gain is simple consistency. Even unanimous views can fail. Adaptive SmolLM3 agreed on 790 pairs and was wrong on 172 of them.

### How much came from targeting particular examples?

After seeing SmolLM3's gain, we [replayed its two adaptive runs](../examples/mastery/control.py). The learning trajectories and best weight identifiers matched exactly. In the 18 epochs per seed that included extra reviews, we then applied a fixed permutation without fixed points within each path length to all example indices. This retains each batch slot's difficulty, the within-sweep duplication pattern and the original order in the other 46 epochs. A second comparison used the online schedule with plain cross-entropy.

| SmolLM3 control | Seed 3407 | Seed 3413 | Both /1,132 | Pooled /1,132 |
|---|---:|---:|---:|---:|
| Guided, uniform | 288 | 247 | 535 | 725 |
| Guided, shuffled identities | 311 | 287 | 598 | 741 |
| Plain, online schedule | 305 | 259 | 564 | **759** |
| Guided, online schedule | 307 | 311 | **618** | 746 |

The targeted schedule gained 20 joint answers over the shuffled control (+1.77 points, 73 gains and 53 losses, paired interval 0 to +3.62). It lost by four on one seed. **63 of the 83 additional correct pairs over fixed guided training survived shuffling.** The ordering and repetition pattern alone may matter substantially. This control also permutes other examples during review sweeps, so it cannot quantify the effect of individual review choices in isolation. With online scheduling on both sides, the guided recipe gained 54 over plain (+4.77 points, +2.39 to +7.16), but the plain recipe won after pooling. The loss changes the measurements that guide later practice. These comparisons are exploratory on reused problems and one architecture.

**Decision.** Retain conventional training as a control and keep adaptive training optional. Use explicit composition if the domain supplies the structure. For decoder-only tasks, compare complete pairs, individual accuracy and preservation per model. A stronger follow-up would fix the ordinary slots, randomize only the reviewed identities within stage, and repeat on new problem families and more seeds before using the gate to select a recipe automatically.

## Training budget and integrity

Local Apple M4 Max with 64 GiB unified memory, Python 3.12.2, MLX 0.32.5 and mlx-lm 0.32.2. Model snapshots Qwen3-1.7B `70d244c` and SmolLM3-3B `a07cc9a`. Seeds 3407 and 3413. Each run starts from the original weights with a new low-rank adapter (884,736 or 1,179,648 parameters respectively). Training and final checks run locally. No external judge or API calls. Three standard CE pilots per model (seed 43, 24 epochs, depth/rate 2/0.001, 4/0.001 and 4/0.0004) were separate checks. The main rate was fixed at 0.00065 with cosine decay to a 5% floor, AdamW, global gradient clipping at 1, and an epoch-end relative adapter norm cap of 0.04. No per-method hyperparameter searches.

| Work per model | Runs | Updates per run | Paired presentations per run | Qwen3 seconds | SmolLM3 seconds |
|---|---:|---:|---:|---:|---:|
| Language pilots | 3 | 408 | 3,216 | 78.7 | 108.8 |
| Language main | 6 | 1,088 | 8,576 | 530.5 | 855.1 |
| Longer chains | 8 | 512 | 4,096 | 219.3 | 343.2 |

The main trials made 21,248 updates over 336,896 directional presentations. All 28 runs ended with perfect teaching-pair accuracy. This is strong evidence that the transfer failures survived acquisition. It does not prove a globally optimal training recipe. Timings above include per-run model setup, statistics at every epoch and branch readouts through development scoring, excluding the final file write. Language fits per method across seeds (plain, hard, guided) took 182.1, 180.8, 167.5 seconds on Qwen3 and 298.8, 279.1, 277.1 on SmolLM3. Chain fits (plain, hard, guided, adaptive) took 59.0, 53.6, 55.8, 50.8 and 87.8, 83.7, 91.9, 79.9 seconds. Equal examples and optimizer steps, same architecture and observation budget within each test. Actual wall times varied on the shared laptop. No speed superiority claim.

Shared language setup and model readout cost 5.4 + 19.6 and 8.2 + 25.3 seconds respectively. Chain setup and readout cost 7.9 + 54.1 and 16.1 + 65.5 seconds. Language selector and full CPU scoring added about 2.8 seconds per model. The audit records preprocessing separately where timed. These timings exclude source acquisition, packaging, failed checks and manual engineering time. Frozen-prefix caching reduces per-run work and assumes adaptation only in the last four blocks. Do not extrapolate to uncached training.

**Numerical checks.** An initial comparison mixed shapes on the Qwen3 direct and cached paths. Matching batch size and right padding yielded exact logits and greedy-token equality on the checked native forwards. We also corrected an offset in the extraction check for an incomplete final block before training any chain model. All language reloads reproduced development decisions. The chain development checks at batch size 32 instead of 20 showed three changed decisions across 48 full and ablated matrices. Replaying the original shape reproduced all 48 matrices exactly, including the ablations. A secondary held-out replay changed 34 of 9,056 individual decisions on Qwen3 and 19 of 9,056 on SmolLM3. Adaptive versus plain paired counts became 715 versus 735 and 618 versus 533. The ordering held.

**Integration check.** Run `make_lesson.py` through the regular MLX Evolve path with 17 updates, a digit keypad and exact stopped answers. The first Qwen3 attempt stopped before training because the example required EOS on newline-completion protection prompts. Switched the example to its intended line mode, which accepts a newline or EOS, with thresholds unchanged. Qwen3 gained eight and lost six validation answers, so the round rolled back. SmolLM3 gained nine and lost zero, yet solved no complete validation pair. The final gate blocked both exports. Both saved decisions were recounted from 224 held-out records apiece. These are integration checks, not evidence about convergence of full-vocabulary fine-tuning. No research checkpoint was approved for serving.

The post-hoc SmolLM3 mechanism check added six 512-update fits (two exact repeats and four controls), 248.5 seconds for fitting and 30.7 seconds for readout. The numerical sensitivity checks added 17.8 and 22.0 seconds. The separate generation checks took 54.8 and 109.9 seconds. The 28 main runs, six pilots and six mechanism fits together used 26,768 optimizer updates. The two integration checks added 34.
