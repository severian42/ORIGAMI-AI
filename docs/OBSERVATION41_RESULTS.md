# Evolve 4.1 · What does combining imperfect measurements buy us?

**On the 72-system internal challenge, synchronized observation discovery solved 68 clean and 64 noisy systems.** A strong spectral alternative achieved the same counts on the same cases. Breaking synchronization reduced solves to 11 in each condition. The evidence supports joint measurements and follow-up experiments. It does not establish an exclusive advantage for the Boolean search algorithm.

[How it works](OBSERVATION41.md) · [Reproduce locally](../examples/observation41/README.md) · [Generated systems](../examples/observation41/systems.py)

## What the learner knew

Three buttons, eight sensor names and prices, a resettable simultaneous observation endpoint and a spending cap. A separate task endpoint became available for attaching a binary readout after discovery. The learner got no state count, generator identity, intermediate state, meaning of the indicators, or noise setting. The worker and generator ran in separate processes. Both are from this project. This is an internally controlled test, with no claim of an outside audit.

The primary study used a fresh draw after development on a six-state ring and a small pilot. Each system has 4–10 reachable states. The six groups use different sensor laws. We tested each system with clean signals and with a 4% random flip of each informative latent signal before encoding. Random masking is present even in the clean condition. The noisy condition reuses the underlying systems. Comparisons share random draws by word and repetition.

An experiment costs `1 + floor(length/10)` for reset plus one or two units per sensor, or 64 units for a trusted task label. Each fit had 8,200 units including failed experiments and internal checks. The default library budget is 7,200. The final evaluator used additional access after sealing the batch. Prices are simulated. Equal allowances do not imply equal time or equal actual spend.

## The primary task

Each accepted program had to predict all 256 unseen command sequences correctly and implement the correct task for **every finite command sequence**. The 128 length-36 and 128 length-64 sequences were checked for overlap with the observation log. A separate product traversal checked every reachable pair of simulator and learned states. Matching outputs on that set imply agreement after any finite word by induction. An independent implementation using partition refinement on the union of the two graphs confirmed the results. Only the evaluator had the true tables. This is a finite check on these systems. The public API still enforces its horizon.

| Observation mechanism | Clean | Noisy |
|---|---:|---:|
| One informative port | 11/12 | 11/12 |
| Pair with a shared random offset | 11/12 | 11/12 |
| Three-way parity, every proper subset uninformative | 12/12 | 10/12 |
| Other balanced three-input Boolean rules | 10/12 | 9/12 |
| Two pairs describing different parts of the state | 12/12 | 11/12 |
| Two differently priced encodings of the same signal | 12/12 | 12/12 |
| **Solved** | **68/72** | **64/72** |
| Admitted but incorrect | 2 | 2 |
| Declined | 2 | 6 |

In the triple group, two fresh fair bits are drawn and the third is their parity combined with the hidden signal. Any two readings have the same uniform distribution for both signal values. The three together recover the measured bit exactly. Other Boolean sources can have marginal information. Eight additional refusal controls, four noise-only and four delayed task changes, were all declined. They are excluded from the table.

## Which parts helped?

Each entry below counts exact task solves. A decline earns zero. The last columns are total observation units and trusted labels across 72 fits, including refusals. A cheap refusal may leave much of the budget unused.

| Strategy | Clean | Noisy | Units clean / noisy | Labels clean / noisy |
|---|---:|---:|---:|---:|
| Joint Boolean search | 68 | 64 | 343,910 / 438,898 | 2,202 / 2,159 |
| Spectral search over the same tuples | 68 | 64 | 343,910 / 437,624 | 2,202 / 2,159 |
| No price preference in rule selection | 68 | 63 | 345,368 / 445,053 | 2,202 / 2,158 |
| Parity rules only | 58 | 55 | 314,301 / 393,403 | 1,837 / 1,796 |
| At most two ports per rule | 46 | 45 | 284,601 / 344,039 | 1,470 / 1,464 |
| Single ports only | 11 | 11 | 196,668 / 207,922 | 366 / 366 |
| Independent sample per port | 11 | 11 | 196,668 / 207,440 | 366 / 366 |
| No separating follow-up sequences | 3 | 3 | 176,531 / 201,939 | 84 / 84 |
| Learn directly from paid task answers | 45 | 45 | 518,150 / 518,150 | 7,917 / 7,917 |
| Direct with early stopping | 39 | 39 | 387,972 / 387,972 | 5,921 / 5,921 |

The spectral arm estimates a centered normalized association between repeated tuples and partitions by the leading eigenvector. It shares the rest of the acquisition, state learning and verification pipeline. The direct controls run an active finite-table learner with the same fee cap, reserving 24 task checks. One continues looking for counterexamples while funds allow, the other stops after 16 new consistent probes. They do not receive the sensors. This comparison tests the value of using cheaper measurements at these prices. It cannot separate that access advantage from the algorithm.

- The prespecified feasibility threshold was 75% clean. Superiority required at least five points over the strongest rival and a positive lower paired 95% bound. Feasibility passed. Superiority failed. Both paired intervals against the spectral method were exactly zero on these cases.
- Against direct learning the paired gains were 31.9 points clean and 26.4 noisy, with 95% intervals of 19.4–44.4 and 13.9–38.9 points. Against independently sampled ports the gains were 79.2 and 73.6 points. Intervals use 10,000 resamples of systems within generator groups. Individual sequences are correlated.
- Joint fitting including local callback and process communication took 0.84 / 1.50 seconds in aggregate on an Apple M4 Max, compared with 0.76 / 1.42 for spectral search and 0.27 / 0.28 for direct learning. These synthetic timings exclude external evaluation and startup. There is no CPU speed claim.

## Can the model investigate an unknown starting state?

After fitting, the learner got access to fresh copies of the same unknown starting condition. It could use only sensor readings and experiments. Each diagnosis had its own 64-unit cap. The evaluator tried every true state three times with paired draws. The table includes all 1,437 opportunities in each condition. A refused model leaves its opportunities unanswered.

| Diagnostic plan on the same fitted models | Correct clean | Correct noisy | Actual spend clean / noisy |
|---|---:|---:|---:|
| Planned follow-up experiments | 1,395 | 1,290 | 8,973 / 31,158 |
| Greedy information gain per cost | 1,395 | 1,281 | 9,594 / 32,979 |
| Current readings only | 240 | 234 | 5,643 / 19,937 |

The adaptive plan answered incorrectly 3 times clean and 4 times noisy. It left 39 and 143 unanswered, including 39 and 123 unavailable because fitting declined. An unresolved snapshot abstains rather than guessing. Under noise the mean paired machine-level difference versus greedy had a 95% interval of −0.3 to +1.4 points. The strong result is the value of experimenting beyond the first reading. The small difference between planning strategies is inconclusive.

## Two separate follow-ups

**Without target labels.** An exploratory rerun on these same systems omitted the task endpoint entirely. We enumerated possible clean sensor tuples for each true signal and required a one-to-one mapping to learned signatures, allowing renaming. We then checked the signature dynamics on every reachable pair of states. Of 72 clean systems, 71 were admitted, 71 had the right instantaneous relation and 68 had exact observable dynamics. With noise those counts were 70, 69 and 66. Total spend was 196,656 and 295,341 sensor units. No trusted answers were used in fitting. These are different outputs from a user-defined task. Physical hidden coordinates are not identifiable in general.

**What slipped through verification.** Two programs passed the 24 internal checks but disagreed with the simulator on rare paths, in both conditions. System 22 predicted zero on `v w v v` when the answer was one. System 48 predicted one on `w u u u u` when the answer was zero. We added an optional check of alternate paths after seeing these failures. It caught all four admissions and passed 132 correct fits at the cost of **25,418 extra trusted calls and 1,653,130 additional units**. That retrospective audit is outside the original budgets. It cannot be counted as a perfect gate on new systems.

The [buffer example](../examples/observation41/buffer_demo.py) uses a real Python queue behind a simulated sensor interface. The same discovered rules and transitions solved two questions, 243 compositions each. All eight unknown starts were diagnosed correctly for each task. The oldest-bit question cost 24 units in total and the majority question cost 60. This is an illustration, not an independent domain benchmark.

## Evidence boundary

[Receipt checks](../examples/observation41/check.py) replayed 451,443 logged measurements across 1,448 fits, checked 215,296 admitted predictions and recounted 8,136 attempted diagnoses across methods. They reuse the generator. Reproducibility is separate from external validity. A useful next test would use a separately authored device with repeatable nuisance signals, costly resets and an observation law outside the present three-input search space.
