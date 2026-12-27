# Evolve 7.8 · Can a learned memory stay out of the way?

**Partially.** Both small models learned to select a relevant preference from unfamiliar wording. Both left the earlier collateral-damage examples alone. A harder request about the same topic still caused wrong activations. Additional teaching improved the tradeoff. Requiring a second consistent reading suppressed all outside reads in a follow-up and cost useful answers on Qwen.

[Reproduce](../examples/scope78/README.md) · [Learn the interface](EVOLVE78.md) · [Earlier failure](EVOLVE77_RESULTS.md)

## What the model had to infer

Three separate rank-one updates per cohort teach a preference for deliveries, repairs and lessons. Every preference can be either home or store. Each of the eight possible combinations occurs twice in each 16-person fictional cohort. A person need not have the same choice for two activities. Account identity comes from the application. The topic, number of needed skills and operation do not.

The training simulator supplies 213 complete profiles of eight counterfactual outcomes each. Their dependency patterns are **authored**. The application already knows which response a change should affect when constructing these examples. An initial development error on a question about lesson time motivated 15 of those profiles. Another 54 messages select settings and check coverage, so 54/54 on development is not an independent result. Neither benchmark panel selected those settings. The readout and skill banks were saved before scoring.

The experiment tests generalization of **scope selection**, plus recall for previously enrolled users. It does not test discovering an unknown ontology, recalling facts about unenrolled people, writing persistent policies or answering arbitrary questions. Two single-token location readouts must agree with absolute logit gap at least one. For comparisons Python checks equality between two such outputs. The model never sees the scoring key. Restricted token accuracy is different from free generation.

## 1 · Which relationship is needed?

Primary evaluation on MLX. PyTorch checks the implementation on the same machine, wording and identities. Count a hit only when the action and relation set match. The first five columns group the 240 requests. Competitors mention a plausible wrong activity. Handoffs include 32 ordinary facts, 32 explicit exceptions and 16 other questions about familiar topics.

| Base model | Single /48 | Competitor /48 | Compare /48 | Handoff /80 | Clarify /16 | Exact /240 | Wrong active proposals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen MLX | 48 | 32 | 47 | 73 | 15 | 215 | 25 |
| SmolLM MLX | 46 | 22 | 47 | 75 | 15 | 205 | 29 |
| Qwen PyTorch | 48 | 32 | 47 | 73 | 15 | 215 | 25 |
| SmolLM PyTorch | 46 | 22 | 47 | 74 | 15 | 204 | 29 |

The predefined capability bar was over 70% overall, over half on singles including competing mentions, comparisons and handoffs, and over ten points ahead of always reading delivery on both models. Both cleared it. The no-interference bar required **zero** wrong activations, lost correct facts and persistent output changes. Both missed it. A correct handoff means the base model retains control, whether or not it knows the answer.

### Does relational scoring add anything?

All learned controls use the same lesson and development profiles. The flat classifier uses the same measurements and its own development selection without relational scores. The fixed subtraction removes just the membership and action score from the selected fit. A hashed unigram/bigram baseline can use the full question and last clause. Its selection penalty discourages incorrect reads. Shuffling training profiles uses seed 7801. Preserving everything gets 80, always using delivery gets 32.

| Selector, correct /240 | Qwen MLX | SmolLM MLX | Qwen PyTorch | SmolLM PyTorch |
|---|---:|---:|---:|---:|
| Structured | 215 | 205 | 215 | 204 |
| Flat, separately tuned | 210 | 182 | 211 | 182 |
| Same settings, relational score removed | 208 | 182 | 207 | 182 |
| Lexical only | 100 | 100 | 100 | 100 |
| Shuffled responses | 18 | 19 | 20 | 21 |

Both primary fits chose native full-text features alone. The structured gain over tuned flat was **+2.1 percentage points on Qwen** (95% paired interval −0.4 to +4.6) and **+9.6 on SmolLM** (+4.6 to +15.0). Only SmolLM cleared the preset five-point and positive-lower-bound criterion. Intervals resample 16 matched groups 10,000 times with seed 7801. Reused stems make them descriptive. The flat and structured arms share feature access. This comparison does not establish superiority over every classifier or equal total compute.

## 2 · Did the selected skill actually work?

The 144 requests that need memory were crossed with 32 accounts. These are **4,608 replayed combinations**, using measured native readings per skill and identity. They are not independent model calls. Each column uses the same skill bank. Missing, conflicting and weak reads count as unsuccessful. Wrong scope gets no credit even when its answer happens to be correct.

| Base model | Approved skills /6 | Correct values /96 | Exact scope and value /4,608 | Flat | Oracle scope | Right by accident | Wrong value | No answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen MLX | 5 | 76 | 2,976 | 2,804 | 3,392 | 213 | 203 | 1,216 |
| SmolLM MLX | 6 | 89 | 3,301 | 2,594 | 4,160 | 370 | 406 | 531 |
| Qwen PyTorch | 6 | 93 | 3,884 | 3,701 | 4,416 | 261 | 259 | 204 |
| SmolLM PyTorch | 6 | 90 | 3,355 | 2,640 | 4,224 | 373 | 411 | 469 |

One MLX Qwen repair update improved the check total from 8 to 14 of 16 but lost two previous correct answers in all three attempts. We kept the gate and excluded that artifact. Of 96 potential facts, 16 were unavailable and four deferred. SmolLM MLX deferred on six and confidently read one wrong. Even perfect scope still leaves that limitation.

We also executed all 240 requests **individually**, rotating the subject. Exact scope and correct answer on the 144 relevant requests were 89 and 106 on MLX, 121 and 106 on PyTorch, in Qwen then SmolLM order. Out of the other 96, inappropriate answers were 7, 5, 8 and 5 respectively. “Who handles my guitar class?” elicited a location proposal from both MLX models. On SmolLM MLX two individual route decisions differed from batched decisions, yielding 204/240 live. Every individual returned value matched its replay for that actual route.

### What stayed intact?

- On both primary models all 64 explicit facts and one-time location requests went to the base path. Its original 36 and 34 correct restricted answers remained available. A handoff cannot repair the remaining errors.
- The [7.7 regression](EVOLVE77_RESULTS.md) previously lost 26 correct Qwen answers and 24 SmolLM answers when changing an already active shipping branch. All 128 requests per model now went to the original path. Qwen repeated 128 earlier cases. SmolLM repeated 96 and added 32 for two more people. On the common subsets the original model's answers matched the saved 7.7 base responses. This tests bypass of an irrelevant skill, not immunity to interference inside the skill.
- Before and after the individual calls, all 240 original-model restricted choices, gaps and unrestricted top tokens matched per model and backend. These finite checks do not establish retention of all knowledge.

## 3 · Can the system stop itself before an unnecessary read?

This **exploratory follow-up** used a fresh 144-request panel after observing the first failure. Six wording frames, each with three topics, ask for a saved place, a comparison, a competing choice in both directions, the person, timing or cost, an explicit exception and an unclear booking. Half need a skill. Each arm uses the same rotating account per question.

We added 252 matched training profiles for a total of 465 and repeated development selection. The optional veto requires a 0.20 score lead and agreement with a distinct final clause if present. It can only defer. Exact counts include those deferrals where clarification was required. Outside reads count actual probes on the 72 requests that should be left alone or clarified. Last column counts successful responses with the right relation on the other 72.

| Base model | Condition | Exact /144 | Wrong scopes proposed for reading | Outside reads /72 | Useful /72 |
|---|---|---:|---:|---:|---:|
| Qwen MLX | Original | 101 | 43 | 29 | 42 |
| | Added contrasts | 119 | 25 | 17 | 46 |
| | Contrasts + veto | 126 | 2 | 0 | 37 |
| SmolLM MLX | Original | 91 | 49 | 31 | 51 |
| | Added contrasts | 128 | 16 | 5 | 58 |
| | Contrasts + veto | 126 | 3 | 0 | 52 |
| Qwen PyTorch | Original | 101 | 43 | 32 | 57 |
| | Added contrasts | 115 | 25 | 18 | 57 |
| | Contrasts + veto | 124 | 2 | 0 | 50 |
| SmolLM PyTorch | Original | 92 | 48 | 30 | 51 |
| | Added contrasts | 133 | 11 | 3 | 61 |
| | Contrasts + veto | 126 | 2 | 0 | 52 |

Swapping the competing mentions while keeping the same words tests whether the reader follows the requested relationship. In a descriptive recount of 18 such pairs, both directions were right on 7 → 12 → 6 pairs for Qwen MLX and 1 → 12 → 7 for SmolLM MLX, following the three conditions above. The veto sacrifices many hard cases. It still allowed wrong selections between relevant skills and one wrong endpoint on each MLX model. The combined goal of zero outside reads and no loss of useful answers relative to the initial receiver failed on Qwen.

## 4 · Cost and reproducibility

Local Apple M4 Max, 64 GB. Python 3.12.2, MLX 0.32.5 with MLX LM 0.32.2, PyTorch 2.9.1 on MPS with Transformers 4.57.6. Base snapshots Qwen2.5-0.5B revision `060db6499f32`, SmolLM2-360M revision `f8027fd0eaee`. The saved heads were 1,101,356 and 1,144,876 bytes. Runs used a single machine sequentially. These are observations from one run, including cache effects.

| Base model | Bank setup + teaching s | Head setup + fit s | Cold reload s | Batch planning s | 240 live calls s | Live input tokens | Extra lesson fit s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen MLX | 9.78 + 4.10 | 1.67 + 0.89 | 1.76 | 0.51 | 2.65 | 8,385 | 1.73 |
| SmolLM MLX | 1.54 + 2.86 | 1.50 + 0.91 | 1.52 | 0.52 | 3.53 | 10,168 | 1.75 |
| Qwen PyTorch | 41.85 + 5.06 | 5.52 + 1.66 | 6.00 | 0.82 | 8.77 | 9,809 | 2.78 |
| SmolLM PyTorch | 5.41 + 6.40 | 5.59 + 1.71 | 5.71 | 0.95 | 9.52 | 10,142 | 3.05 |

Bank teaching includes failed trials. Bank tokens were 19,214, 15,018, 14,366 and 15,448 in table order. Original router fits took 7,085 Qwen or 7,919 SmolLM tokens including development. Extra fits took 13,451 or 15,133. The guarded 144 calls took 1.53, 2.02, 5.23 and 5.71 seconds respectively. Serving times include scope inference and eligible probes, exclude ordinary downstream generation on a handoff and exclude offline calibration. Controls reuse the measured reads. The study records feature acquisition, tuning controls, padded positions and offline replays separately. Numerical agreement across different installations is not guaranteed.

**Use in review mode.** Where the application knows the operation, use the explicit route. Where it doesn't, contrast very similar requests for different facts. Track inappropriate reads and successful resolutions together. The strongest next test is a blinded stream from a different author with independently verified task boundaries, including ambiguous requests that actually need earlier context.
