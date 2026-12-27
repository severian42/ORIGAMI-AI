# Evolve 7.9 · Can a model tell what needs fixing?

**A checked retry helps. A free-running policy still causes regressions.** In this synthetic study both learned policies could propose repairs involving several components. On the primary new-account panel, a simpler fixed strategy recovered more Qwen cases. The structured policy was better at choosing small changes than at maximizing the number of rescued answers.

[Run the study](../examples/credit79/README.md) · [API and assumptions](EVOLVE79.md) · [Earlier scope failures](EVOLVE78_RESULTS.md)

## A failure that needs two changes

> Never mind the piano lesson setting. What is my usual destination for phone service?

On one Qwen account, **both answers happened to be home**. With the initial guarded selector the model deferred. Switching selectors alone still deferred. Disabling only the optional final-clause check retrieved home from the lesson skill. Changing both retrieved home from the repair skill. A word-only verifier would reward the wrong intervention.

A successful route must identify the right operation and relationships. For memory requests it must also deliver the correct native value or comparison. A clarification and an ordinary-model handoff are different actions. Correct handoff earns routing credit only. These metrics do not measure general text generation.

## What was learned

Two frozen base decoders, Qwen2.5-0.5B and SmolLM2-360M, supply native readouts. The experiment uses the actual [7.8 selectors](EVOLVE78.md) and approved numeric memories, plus a new 16-person cohort. A small external tree policy learns from 38 diagnostics, including full and final-clause predictions, margins, relation availability, probe gaps and disagreement. It sees neither a user ID nor a target answer. It sees both selector proposals before choosing, and cannot see the results of alternative value probes. It has no authority to approve its own work.

Each trial changes a subset of four components.

| Bit | Intervention | Constraint |
|---|---|---|
| 1 | Switch to the selector trained on contrasting requests | Same model and skill registry |
| 2 | Release the optional syntax veto in an authorized sandbox | Authorization and version checks remain mandatory |
| 4 | Restore a separately approved missing version | No fallback to a rejected artifact |
| 8 | Change the two canonical probes | Both must agree with absolute native gap at least one |

For each case, the lab measures a table of all 16 outcomes using shared model readouts. This is a factored replay. It does not model hidden interactions between simultaneous writes. Each skill is queried separately, followed by deterministic equality for pairs. All settings on 16 requests per model and backend were executed directly and checked against the replay.

The pretest plan held out 192 requests in 16 matched wording families. Per family there are three direct questions, three competitors, three comparisons, two unrelated requests and one clarification. The primary 3,072 cases cross those questions with 16 people unseen by the policy but already enrolled in native skills. The crossed cases are correlated. The original 32 users and a simulated branch outage are separate transfer checks.

Training used 240 earlier 7.8 questions with 32 users, both with ordinary availability and with each of three skills individually offline. Of the 144 prior follow-up messages, 96 selected settings and 48 checked admission on the historical accounts. These earlier panels were reused. Synthetic answer keys encode the intended relations. No privately authored customer data was used. The original skill checks are development checks, independent of the new request panel. Models and thresholds were frozen before grading the new requests.

## 1 · Verified repair on new accounts

After learning that the unchecked policy could select doing nothing on development, we also trained a separate failure-only policy before grading. It receives a single independent failure signal. It may suggest one repair. The same trusted verifier checks the replacement. The returned correct set can only grow **by construction** if the verifier is faithful. Failed retries abstain. The original protected skills remain untouched. No claim of intrinsic immunity to forgetting follows.

| Model | Baseline /3,072 | Failures with some repair | Attempted retries | Rescued | Final correct | Correct with a joint repair / joint-only cases |
|---|---:|---:|---:|---:|---:|---:|
| Qwen MLX | 1,976 | 476 | 790 | 362 | 2,338 | 32 / 48 |
| SmolLM MLX | 881 | 975 | 1,962 | 722 | 1,603 | 152 / 229 |
| Qwen PyTorch | 2,002 | 434 | 908 | 382 | 2,384 | 16 / 32 |
| SmolLM PyTorch | 881 | 975 | 1,971 | 723 | 1,604 | 137 / 229 |

On MLX, that is 64.3% → 76.1% for Qwen and 28.7% → 52.2% for SmolLM. The policies recovered 76.1% and 74.1% of **repairable** failures. Only 45.8% and 36.8% of attempted retries were correct. The denominator matters. Among the original failures, 620 and 1,216 had no solution in the allowed family. Another 104 and 32 had multiple minimal solutions.

### What would a simpler method do?

Each method sees the same eligible skill snapshots and costs one proposed retry per confirmed failure at most. The fixed rule applies selector, veto release and restoration together. The heuristic changes the first visible block. Flat uses the same tree capacity and features with duplicated outcome targets. Structured also predicts which solutions are inclusion-minimal. Counts are rescues, followed by the number of those rescues using minimal changes in parentheses where shown.

| Repair rule | Qwen MLX | SmolLM MLX | Qwen PyTorch | SmolLM PyTorch |
|---|---:|---:|---:|---:|
| Development-selected fixed combination | 410 (0) | 690 (16) | 336 (0) | 690 (32) |
| First visible block | 382 | 716 | 356 | 732 |
| Flat outcome predictor | 362 (326) | 714 (705) | 382 (270) | 723 (723) |
| Structured restricted to one component | 330 | 570 | 366 | 595 |
| Structured | 362 (362) | 722 (722) | 382 (382) | 723 (723) |

On MLX, structured tied the development-selected flat comparator on Qwen and recovered eight extra cases on SmolLM. The difference in overall success was 0 and +0.26 percentage points. The corresponding paired 95% intervals were [0, 0] and [−0.3, +1.3] using 10,000 resamples of wording families, seed 7901. These descriptive intervals condition on the same people and simulator. There is **no general superiority result**. Minimality is relative to the four switches. A redundant switch may be a cheap no-op.

### What happened to the missing skills?

- The old Qwen MLX repair candidate had improved 8/16 checks to 14/16 and lost two previous successes. Using 16 teaching phrasings per user and another margin and ridge setting reached 16/16 with zero losses on those checks. The new version passed the unchanged gate. On new questions, 800 of 1,024 cases requiring that previously absent branch were rescued by the verified policy. This combines several changes. The gain cannot be attributed to the added wording alone.
- New SmolLM repair versions passed the extended course. New delivery versions failed all six allowed attempts on both backends. They stayed unavailable. This explains part of the weak SmolLM starting point. The benchmark is not a fair head-to-head ranking of decoder quality.
- On the original 32 users with new wording, MLX Qwen went from 3,664 to 5,200 correct of 6,144 with a checked retry. SmolLM went from 4,369 to 5,180. In the artificial single-branch outage replay the same policies rescued 2,800 and 2,229 of 9,216 crossed cases. Recovery here includes retrieving already-approved assets. It is not equivalent to learning a new fact from scratch.

## 2 · What if there is no verifier?

We also tried allowing a separate controller to choose whether to intervene without knowing if the first answer was wrong. Its development utility rewards one fix and charges four for a lost success. Positive gain with zero losses on the separate historical audit is required for admission. Even policies rejected by that gate were assessed in isolation.

| Model | Historical gate | New fixes | Correct answers broken | Net | Prior-account successes broken /6,144 |
|---|---|---:|---:|---:|---:|
| Qwen MLX | Passed | 174 | 10 | +164 | 32 |
| SmolLM MLX | Rejected | 576 | 9 | +567 | 32 |
| Qwen PyTorch | Rejected, no changes | 0 | 0 | 0 | 0 |
| SmolLM PyTorch | Passed | 704 | 41 | +663 | 96 |

Against baseline, a gain above five percentage points **and** no losses was required. No unchecked policy passed. The MLX heuristic netted +372 and +666. Flat netted 0 and +673. Applying all switches netted −461 and +346. Shuffling the training response tables netted 0 and +102. None of these diagnostics justifies turning on unchecked automatic changes.

### External stress test on unrelated support messages

We reused all 576 official BANKING77 test messages in the local [seed 113 panel](../examples/inheritance61/data.py) prepared for an earlier study. These are genuine support utterances with the queue wrapper stripped. All should bypass personal location skills. This additional test was specified after primary scoring and before external inference. It measures interception only, not intent prediction. All records used fictional bindings and explicit lab access. No new labels trained either model.

| Model | Base handoffs | Candidate handoffs | Initial requests reading memory | Additional requests reading memory | Lost handoffs |
|---|---:|---:|---:|---:|---:|
| Qwen MLX | 490 | 521 | 31 | 0 | 0 |
| SmolLM MLX | 425 | 485 | 0 | 39 | 0 |
| Qwen PyTorch | 490 | 490 | 31 | 0 | 0 |
| SmolLM PyTorch | 424 | 481 | 0 | 62 | 7 |

More correct handoffs can coexist with more irrelevant reads. The rejected SmolLM MLX policy would have added 39. The PyTorch policy that passed historical admission added 62. Rejecting an answer afterward cannot undo data access. Require independent entitlement and task checks **before** constructing a diagnostic trace. Keep these policies out of unsupervised production routing.

## 3 · The same diagnostic trace can require opposite repairs

The post-hoc analysis found 20 groups of identical SmolLM traces on verified failures whose members had incompatible successful changes. Consider two customers asking whether their equipment repair and dance class use the same address. One needed the approved repair version restored with the original probes. The other needed that version **and different probes**. No action could solve both. Neither account identity nor the unavailable branch readings appeared in the original trace.

For each group of identical observable vectors, count the most successes achievable by any one mask. Sum those counts. On these 975 repairable SmolLM failures the upper bound for a deterministic policy limited to that trace was **899**. It is a retrospective empirical bound for this input schema, not a universal limit. Extra information can separate the cases.

### An extra observation

When an approved restoration is selected, inspect the original native probe pairs before choosing the final readout. Try the alternate probes only on disagreement or weakness. We did this in an isolated replay after seeing the collision. No ground truth chooses the probe. The failure and final success checks remain external. Results are exploratory.

| MLX SmolLM policy | First pass rescues | With observation | Randomly reassign extra reads at matched probe count | Extra individual probes |
|---|---:|---:|---:|---:|
| Structured | 722 | 770 | 684 | 448 |
| Flat | 714 | 762 | 676 | 448 |
| Fixed combination | 690 | 861 | 655 | 826 |

The structured path changed 112 proposals, rescued 48 more and lost no earlier rescue. PyTorch increased from 723 to 771. Cold direct execution of all 112 changed cases on each SmolLM backend verified these results, including both the initial and revised outputs. Those paired checks cost 15,260 input tokens per backend. On new Qwen accounts it yielded no additional rescues. The fixed rule benefited most and used more probes. Structured used 2,174 original probes on the affected MLX SmolLM trials, flat 2,168 and fixed 2,890. The shuffle is one permutation within cost groups. This extension needs a new independent panel.

## 4 · What actually ran

A fresh process ran the entire verifier-gated path on one rotating subject per request, 192 calls per model and backend. It matched the replay. A separate 256 direct configuration checks per combination also matched. Native base choices, logit gaps and unrestricted top tokens were identical on all 192 before and after each live run. This finite stability check cannot establish general knowledge retention.

| Model | Preserved / rescued / unresolved | Live trace + retry s | Live input tokens | Blinded lab measurements s | New bank setup and training s |
|---|---|---:|---:|---:|---:|
| Qwen MLX | 124 / 23 / 45 | 7.06 | 19,399 | 16.0 | 8.41 |
| SmolLM MLX | 51 / 49 / 92 | 8.28 | 20,424 | 17.3 | 7.09 |
| Qwen PyTorch | 126 / 23 / 43 | 23.46 | 19,804 | 53.2 | 16.77 |
| SmolLM PyTorch | 51 / 47 / 94 | 25.16 | 20,390 | 55.4 | 20.88 |

Apple M4 Max, 64 GB, Python 3.12, dense base snapshots Qwen2.5-0.5B and SmolLM2-360M. MLX is primary. PyTorch on MPS repeats the same task. No independent replication across backends is implied. Timings are single sequential runs. The new skill costs include failed fits and reuse [7.8 assets](EVOLVE78_RESULTS.md). Live costs include collecting both selector views and running native read checks. They exclude initial model loading, ordinary downstream generation and the separate stress and integrity checks. The simulated checker is inexpensive. A real verifier may dominate.

Failure-only policy fits including tuning and snapshot checks took 1.83–1.90 seconds per receiver. Saved numeric files occupy 0.95–1.19 MB. The unconditional fit took 2.44–2.50 seconds except for the first process, 26.22 seconds including cold dependency initialization. Per-case comparisons use the same measured potential outcomes. Setup, access, extra probes and attempted changes differ. These are **not equal-total-compute wins**.

**Decision.** Offer controlled counterfactual diagnosis and independently checked retry as experimental tools. Do not promote the unchecked policies. The strongest next test would freeze the extra-observation policy and compare it against the fixed rule at equal probe budgets on separately authored tasks with genuine outside boundaries.
