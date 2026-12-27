# Evolve 6 | Does learning compound?

**The first controlled experiment failed the compounding test.** Inheriting the adapter with the closest hidden-state relationships helped on some tasks. Reusing a recent adapter, rehearsing an earlier pair without its weights, and even disturbing the parent assignments all produced more mastered skills. A prompt was a strong competitor.

[Reproduction scripts](../examples/continual60/README.md) · [API and gating contract](EVOLVE60.md)

## What we measured

Nine skills per job, two local base checkpoints, two runs per checkpoint. Each job followed the same nine skills in one of two opposite orders. Qwen2.5-0.5B and SmolLM2-360M ran sequentially on one M4 Max. Seed 101 accompanied the forward order, 307 the reverse. Differences between orders can include seed effects.

The simulated tasks were making pickup decisions, extracting labeled document fields and writing tiny arithmetic programs. Each skill supplied six teaching pairs, four practice pairs, four development pairs, six three-request probe groups and six qualification pairs. Every probe group includes an irrelevant detail change and a meaningful change. At most three groups per contender slate were reviewed. All probe predictions cost compute. A separate process tested ten additional pairs with different wording and distractors per skill. The qualification panel never selects the winner. Each external pair counts only when both requests are correct. The scripts check dispatch effects, exact extracted text and exact program answers. A separate fixed interpreter checks program behavior on 15 integers. No generated code or live transactions are executed.

The first three lessons commission the system. The table covers the six subsequent lessons in four runs, giving **24 later attempts, 240 pair exposures, 480 request exposures**. All four runs together include 180 distinct external requests and 720 exposures. The templates, authors and tasks are shared. No independent field or human replication is implied.

## Results after the release gate

| Candidate strategy | Pairs before approval | Pairs served / 240 | Mastered / 24 | Wrong dispatch writes | Estimated seconds per mastery |
|---|---:|---:|---:|---:|---:|
| Geometry-guided weights + rehearsal | 154 | 94 | 7 | 5 | 33.02 |
| Fresh recursive start | 144 | 83 | 7 | 2 | 33.05 |
| First eligible parent | 152 | 84 | 7 | 13 | 32.86 |
| Most recent eligible parent | 163 | 106 | 10 | 2 | 23.10 |
| Shuffle eligible associations | 176 | 115 | 10 | 9 | 23.02 |
| Inherit weights only | 140 | 69 | 5 | 2 | 46.23 |
| Rehearse without inheriting weights | 166 | 107 | 10 | 7 | 23.15 |
| Supervised LoRA | 144 | 78 | 7 | 2 | 30.94 |
| Supervised LoRA with replay | 151 | 86 | 7 | 3 | 30.92 |

Each training branch competes against the original, four demonstrations and a frozen ridge readout. The first two columns measure the chosen candidate before and after applying approval and fallback on the **same external requests**. The primary geometry policy was physically reloaded through the serving API. Alternative decisions use the recorded predictions under identical qualification rules. Six of the rival policies were prespecified for the main cost comparison. Weights only and rehearsal only are attribution controls.

**Transparent baselines matter.** With no approval filter, four demonstrations solved 127 pairs with four wrong writes. A grammar designed for this simulator solved all 240 with zero wrong writes. The bare model answered only 1/480 later requests correctly. These are unusually strict output formats for small base checkpoints. Zero previously correct answers lost in that comparison is weak evidence. An application with authoritative structured data should retain a good parser.

| Later pair exposures | Qwen / 120 | SmolLM2 / 120 |
|---|---:|---:|
| Geometry-guided | 49 | 45 |
| Reset | 43 | 40 |
| Latest eligible | 57 | 49 |
| Shuffled | 61 | 54 |
| Rehearsal only | 63 | 44 |

## The decision rule

Before training, we required at least 20% lower estimated cost per mastered later skill than the best eligible comparison, positive savings on both checkpoints, a growing advantage over reset and the fixed anchor on both checkpoints, a positive lower bound for growth versus reset, unchanged protected routes and no increase in unintended writes versus the strongest cost competitor. Mastery required approval, at least 8/10 complete external pairs, no newly lost correct base answer and no wrong external dispatch write. A failed skill still costs time.

The candidate cost **43.4% more** per mastery than the lowest estimated comparator. The difference in the advantage over reset between the first and last thirds averaged +3.33 percentage points. A descriptive paired bootstrap over the six skills occurring at both ends gave a 95% interval from −2.5 to +12.5 points. Qwen's change was −1.67 points and SmolLM2's was +8.33. The same authors and repeated templates limit inference. The separation between 23.02 and 23.10 seconds has no practical interpretation here.

Each branch had three rounds of 14 updates, batch 8, rank 8, depth 4, learning rate 0.001 and a seven-token generation budget. All nine strategies ran for each skill, 13,608 updates altogether. The four recorded jobs took 792.1 seconds and the reload/evaluation processes took another 71.5 seconds. The estimates charge each policy for its own branch and all shared overhead, subtracting only other measured training branches. This includes prompts, probe acquisition, setup, qualification, earlier tasks, rejected work, scoring all candidates, and reload. Conventional branches skip self-practice and optimize cross-entropy, with reference diagnostics still computed. Wall times include local system activity. This is a matched update cap with shared-cost accounting. It is not an equal wall-time throughput trial or a claim about human labeling cost.

## Where the capability came from

- The primary learner selected a parent for all 24 later attempts. Among those attempts, its own practice process recorded 179 distinct within-lesson verified answers and 1,554 paired rehearsal draws from the practice archive. The archive is distinct from the two teacher rows reused from the parent.
- Six later choices changed when we added active review. Fixed order, random review, committee disagreement, active review and no review **all served 94 pairs**. Before qualification, no review reached 165 compared with 154 for active review. There is no demonstrated active selection advantage.
- Across all 36 lesson attempts the main gate approved 18 routes, including eight trained adapters. Five of the seven later masteries came from prompts or readouts. Both trained masteries came from Qwen's arithmetic operation ordering task, repeated in both orders. SmolLM2 passed the internal check for this same task and solved zero external pairs in both orders.
- The original bypass retained 40/40 correct copy-task exposures. Reloading the installed package reproduced all 720 served outputs. Forcing an approved candidate onto unrelated earlier routes lost 308 of 384 previously correct answer exposures. Explicit routing is doing real preservation work.
- The primary served system had five wrong simulated writes on later skills and seven across the full sequence. Internal approval is insufficient for live actions. Validate the proposed action against current state and request, default to review, and prefer a simpler trusted incumbent when it performs better.

## Product decision

Expose explicit history choices. The example starter uses the most recent eligible parent. Treat geometric matching as experimental. A hidden direction can identify a shared distinction while losing the orientation of the action needed to use it. This study establishes no causal explanation for why particular transfers failed. After scoring we reran the recent-parent strategy by itself in the forward order, pausing and resuming after three lessons. Its adapter identifiers, development scores, choices, qualification answers and 360 served answers matched the corresponding study branches on both checkpoints. The two runs took 33.7 and 32.9 seconds through audit. This is a reproducibility check on previously used data.

A strong follow-up would predict whether an inherited update actually helps the target receiver on a disjoint diagnostic panel, then compare an unchanged deployable incumbent with a guarded upgrade on independently authored cases. Never tune on these external rows.
