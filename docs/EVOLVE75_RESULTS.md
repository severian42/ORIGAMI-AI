# Evolve 7.5 · Does the instruction override the preference?

**Yes, on a bounded task, with substantial remaining errors.** The controller can recognize a clear current instruction, bypass the learned preference and request confirmation when a message is incomplete. It also overreacts to mentions of yesterday's exception and sometimes confuses a preference query with a request to act.

[Mechanism](EVOLVE75.md) · [Local example](../examples/applicability75/README.md) · [Earlier interference](EVOLVE74_RESULTS.md)

## One message, two possible pasts

The controller predicts what should happen under **both** a home default and a store default. Its input is a request and the application's fixed endpoint vocabulary. It gets no per-request operation flag, default value or target. Correctness requires the entire response profile, including the right direction of an override. This is a decision task, not generated prose.

The teaching set had 159 authored requests and the development set had 44. A separate process loaded only a numeric head, the model, ungraded inputs and approved preference artifacts for the downstream portion. All 120 new messages were scored once as independent wording units. There were 24 per behavior. Identities and order outcomes were fictional. The same team authored the training and test language. The models were Qwen2.5-0.5B and SmolLM2-360M base. MLX was primary and PyTorch/MPS a technical replication.

| Receiver | Apply | Reverse | Investigate | Preserve | Explicit override | Total | Wrong commitments |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen MLX | 11 | 18 | 23 | 16 | 22 | 90/120 | 12 |
| SmolLM MLX | 13 | 19 | 22 | 18 | 22 | 94/120 | 12 |
| Qwen PyTorch | 11 | 18 | 23 | 16 | 22 | 90/120 | 13 |
| SmolLM PyTorch | 13 | 18 | 23 | 17 | 22 | 93/120 | 12 |

A wrong commitment is an incorrect proposed apply, reverse or explicit choice. A needless investigation or handoff counts as a miss. Each MLX model recognized the override operation in all 24 explicit choices but reversed the target on two. Qwen and SmolLM asked for help on 41 and 36 of all 120 messages respectively. They correctly asked on 23 and 22 of the 24 genuinely uncertain messages. The rest include unnecessary questions.

The prespecified practical test required over 60% overall, more than half correct in each of apply, override and investigate, at least ten percentage points over always applying, and fewer wrong answers on the old exception test. **SmolLM passed those criteria on MLX. Qwen missed the apply requirement.** Neither cleared the zero-error condition for unattended use.

Swapping the supplied endpoint terms preserved or appropriately exchanged all 120 predictions in each run, including wrong predictions. This is a design property. It does not establish understanding of negation or time. For example, both MLX models misread “Store has been crossed out. Home is final.” and “Home next month. Store for this package.”

## What changed with the paired readout?

Each entry below gives correct profiles / wrong commitments out of 120. Models share training and calibration assignments and the same exchange vocabulary. The one-view classifier can run at lower cost. The augmented classifier receives the same original and exchanged model measurements, signed local context and reflected targets. All live comparisons use frozen base states. Controls were fit in a separate replay, with shared feature extraction for the native classifiers.

| Method | Qwen MLX | SmolLM MLX | Qwen PyTorch | SmolLM PyTorch |
|---|---:|---:|---:|---:|
| Always apply | 24 / 96 | 24 / 96 | 24 / 96 | 24 / 96 |
| Word and character features, augmented | 58 / 4 | 58 / 4 | 58 / 4 | 58 / 4 |
| Single-view linear classifier | 93 / 24 | 96 / 22 | 90 / 13 | 96 / 21 |
| Augmented linear classifier | 92 / 16 | 92 / 14 | 90 / 13 | 92 / 12 |
| Paired without local context | 84 / 12 | 87 / 9 | 83 / 10 | 86 / 10 |
| Paired with local context | 90 / 12 | 94 / 12 | 90 / 13 | 93 / 12 |
| Paired with shuffled supervision | 25 / 2 | 24 / 0 | 25 / 2 | 24 / 0 |

Four regularization settings and up to 20 threshold pairs were compared using the development objective of one point per correct profile and a three-point penalty per wrong commitment. Shuffled supervision tended to defer. A low error count alone says little about usefulness. On SmolLM MLX, even the no-context variant had a slightly higher objective than the full model, despite fewer correct profiles.

Against augmented ridge, the paired MLX differences in accuracy were −1.7 points on Qwen and +1.7 on SmolLM. The paired 95% bootstrap intervals were [−5.8, +2.5] and [0, +4.2] points. The difference in the penalty-weighted objective per message was +0.083 [−0.075, +0.250] and +0.067 [−0.050, +0.192]. These intervals resample within each action, 10,000 draws with seed 7504. They condition on the authored task, fits and development selection. **No unique performance advantage over the strongest conventional alternatives was established.**

## What happened to actual saved preferences?

We replayed the same 48 accounts from 7.4. The router invokes the stored preference only for apply and reverse. A stable default requires two fresh questions with matching labels and both absolute gaps at least five. Qwen MLX supplied 34/48 defaults, SmolLM 19/48. None of the accepted default reads was wrong. A rejected SmolLM course had no adapter. The same measured default can be reused for a factorial diagnostic. This does not create 48 independent replications of the same wording.

On the 24 apply messages crossed with 48 accounts, Qwen correctly applied and answered 374/1,152 times, SmolLM 247/1,152. This is the combined cost of recognizing intent and recovering a trustworthy stored answer. An action score alone hides that bottleneck.

| Earlier “today instead” cases | Always-on 7.4 correct | 7.5 correct | Deferred | Wrong answer |
|---|---:|---:|---:|---:|
| Qwen MLX | 11/48 | 41/48 | 7 | 0 |
| SmolLM MLX | 17/48 | 45/48 | 3 | 0 |
| Qwen PyTorch | 10/48 | 40/48 | 8 | 0 |
| SmolLM PyTorch | 17/48 | 17/48 | 31 | 0 |

This is a reused regression prompt with different names and destinations. The earlier 7.4 typed endpoint could bypass the skill if an application supplied the intent. Here the controller inferred it. The comparison to always-on behavior tests a practical failure, not equivalent output requirements. The old “which destination should I avoid” question remained difficult. **Both MLX controllers deferred on all 48 cases**. PyTorch Qwen deferred on 48 and SmolLM answered 9 correctly and deferred on 39.

On 128 reused BANKING77 and CLINC150 messages unrelated to shipping, Qwen MLX preserved 68 and asked on 60. SmolLM MLX preserved 85, asked on 39 and incorrectly proposed reversing a preference on four. PyTorch Qwen and SmolLM proposed substantive operations on one and eight unrelated messages respectively. Retain explicit permission checks and human review.

## Can verified feedback improve the next round?

We made the earlier 120 messages eligible for feedback and used two different 7.4 cohorts with 32 other identities. All strategies were tested on 80 further messages using the actual decision API on MLX, with the same customer per request. No clarification callback completed answers. We compared the starting head with two refits using previous training plus either its missed examples (30 for Qwen, 26 for SmolLM) or an equally sized random subset. All review labels were available for the first round. One sample seed was used. This is an exploratory one-round test.

| Model and strategy | Right plan | Right action and answer | Answers issued | Wrong answers | Asked | Handed back |
|---|---:|---:|---:|---:|---:|---:|
| Qwen original | 55 | 51 | 30 | 5 | 40 | 10 |
| Qwen random | 64 | 58 | 34 | 6 | 31 | 15 |
| Qwen missed cases | 69 | 61 | 35 | 5 | 30 | 15 |
| SmolLM original | 58 | 53 | 29 | 4 | 38 | 13 |
| SmolLM random | 65 | 55 | 34 | 5 | 34 | 12 |
| SmolLM missed cases | 67 | 55 | 25 | 0 | 41 | 14 |

A correct investigation or handoff is a correct decision for those requests. The complete score requires the right action and the right answer or absence of an answer. Qwen improved over both alternatives without adding errors. SmolLM tied the random refit and traded coverage for fewer mistakes. Neither outcome establishes compounding or broad reliability.

## Cost, scope and next test

The 7.5 head stored 241,580 bytes for Qwen and 258,220 for SmolLM, separate from the base and preference vector. It reads two versions of a message and may add two preference prompts. The demo's optional investigation incurred one request to a fresh two-source archive and one independent simulated order check on all four setups. No reply was counted in blind scores.

| Local run | Fit including startup | 120-message batched plan | Full blind pass including load | Blind input tokens |
|---|---:|---:|---:|---:|
| Qwen MLX | 10.99 s | 0.44 s | 3.80 s | 15,932 |
| SmolLM MLX | 1.84 s | 0.42 s | 3.12 s | 17,328 |
| Qwen PyTorch | 41.39 s | 0.74 s | 10.25 s | 15,932 |
| SmolLM PyTorch | 4.33 s | 0.79 s | 7.32 s | 17,991 |

The blind pass includes exchanged controls, unrelated prompts, default reads and prior regressions. PyTorch SmolLM retried three non-finite batches as singletons, included in these totals. Startup costs varied considerably. The study reused [previously trained preferences](EVOLVE74_RESULTS.md). Their acquisition and training, comparator replay, earlier development and feedback rounds are separate costs. These are not throughput guarantees or equal-wall-time wins.

The application still supplies the task vocabulary, paired teaching authority, identity and permission policy. Without a changed observation, a silently obsolete default cannot be distinguished from a current one. The most informative next test is an independently authored conversation stream with conflicting timestamps, withdrawals, identical surface words and measured costs of requesting fresh evidence.
