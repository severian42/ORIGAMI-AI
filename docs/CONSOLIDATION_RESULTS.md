# What did one Qwen3-4B adapter retain?

**One fixed adapter correctly answered 232 of 240 outside prompts.** It covered the four original tasks and two new ones. It kept all 155 correct answers from the earlier named skills on those four tasks, and corrected three of their five mistakes. Every prompt used the same adapter without a skill name.

The [protocol](../examples/consolidate/PLAN.md) required both consecutive updates to pass. **No policy achieved that.** The relational run rejected the first attempt and then learned the six-skill curriculum from the original parent. That is useful recovery, with no evidence of compounding from that first attempt.

## Why check four answers at a time?

A grocery assistant has to distinguish reading the list from changing it. Ask both questions again in a different form. One wrong call fails the whole scenario. Each skill had ten scenarios. The full panel contained 60 scenarios and 240 short answers.

| Starting state or training policy | First update | Second update | Retained answers / 240 | Complete scenarios / 60 | Corrections / losses vs initial adapter | Old named successes lost / 155 | Time in seconds |
|---|---|---|---:|---:|---:|---:|---:|
| Frozen Qwen3-4B | — | — | 80 | 0 | — | — | — |
| Earlier shared starting point | — | — | 168 | 28 | — | — | — |
| Equal pair weights | Block | Pass | 220 | 43 | 54 / 2 | 10 | 188 |
| Mean answer loss | Block | Pass | 220 | 43 | 54 / 2 | 10 | 190 |
| Worst token alone | Block | Pass | 231 | 53 | 64 / 1 | 1 | 197 |
| Priorities rotated across tasks | Pass | Block | 207 | 39 | 48 / 9 | 13 | 178 |
| **Relational plus worst token** | **Block** | **Pass** | **232** | **54** | **65 / 1** | **0** | **187** |

The original single adapter is the latest approved native SVG update in the [earlier Qwen course](PROGRESSIVE.md). Named skills use their separate approved adapters or reader with the task provided by the caller. They supply another reference for old answers. No named route is called to decide which adapter to use in the shared prediction. The rotated control retained the first update when the second broke an incumbent shopping answer. Its blocked second proposal would have scored 219/240. Rejected weights never seeded a lesson.

## Where the change happened

| Task | Initial correct / 40 | Relational correct / 40 | Complete scenarios before → after | Correct answers lost vs initial adapter |
|---|---:|---:|---:|---:|
| Python expressions | 40 | 40 | 10 → 10 | 0 |
| Shopping list | 35 | 38 | 6 → 8 | 0 |
| SVG shapes | 40 | 40 | 10 → 10 | 0 |
| Shipment JSON | 0 | 40 | 0 → 10 | 0 |
| Calendar | 30 | 40 | 2 → 10 | 0 |
| To-do list | 23 | 34 | 0 → 6 | 1 |

Ten of the eleven additional complete scenarios over balanced replay came from one task, shipment JSON. Balanced replay got 30/40 individual JSON answers right and zero complete scenarios. **Answer accuracy alone would have hidden this failure.** The relational run improved on worst-token weighting in shopping and JSON and lost one scenario on the to-do task. The held-out gain over that strong control was one scenario. The prespecified advantage test failed. The descriptive 95% paired bootstrap interval for the difference was −2 to +4 scenarios against worst-token weighting and 0 to +31 against equal weighting. Six tasks and a single order provide little precision.

In the second relational fit the decision margin supplied the larger risk on 117 of 216 pair presentations. The mean training weight was 1.52 for shipment JSON and 0.52 for Python, relative to a batch mean of one. This shows how attention to weak opposing answers affected the update. It does not isolate a distinct learning mechanism or demonstrate a new general reasoning capability.

## What passed and what escaped

The second relational proposal improved the qualification count from 17/36 to 35/36. The model kept every previously correct answer on the supplied qualification prompts and both sets of ordinary controls. A single formerly correct to-do answer still broke on the independent panel. A retrospective run of the additional [transfer veto](ADAPTIVE_CONSOLIDATION.md) would have withheld all five second proposals. This extra test was developed during the study and applied afterward. It did not alter the original acceptance rules. Use new private scenarios before deployment.

## Scope and cost

The study used one local Qwen3-4B on MLX, a frozen base and a rank-eight adapter in four blocks with 1,327,104 trainable parameters. Each policy consumed 72 optimizer updates across two stages and 33,296 fit positions. Generation consumed 28,324–29,162 positions per policy including outside probes. The times include proposal fitting, checks and probe generation. They exclude the one-time original course, data preparation and separate cold verification. Reference decoding took another 132 seconds in total. The five cold reload checks took 40–42 seconds each. The measured MLX peak was approximately 9.4 GB. Work was matched for training, with different decoding costs. These timings describe this run only.

Three task types use paired utterances from CLINC150 in controlled wrappers. The other tasks use generated transformations. The fourth phrasing was withheld from fitting. The controller used externally supplied labels, one fixed order and one seed schedule. It cannot establish reliable behavior on arbitrary datasets, new models or open-ended generation. [Reproduce the study](../examples/consolidate/README.md).

## Could it learn a seventh skill?

The [separate continuation](../examples/consolidate/CONTINUATION.md) reproduced the approved six-skill weights and their full training trace. The next lesson added reminder read/change requests. For each of the four original tasks, four of twelve teaching pairs were replaced with complete verified attempts from the active course. This gave both branches the same 16 practice pairs, including model-generated answers. The original labeled tasks and verifiers still supplied the standard of correctness.

The controller chose inheritance at epoch one with 28/28 correct development answers. Starting with a fresh adapter reached 26/28 at epoch three. Only the selected adapter entered qualification. It got 5/6 reminders right but lost two previously correct calendar answers and one to-do answer. **It was rejected.** The parent answered all 280 outside prompts identically on a fresh load.

| State | Outside answers / 280 | Complete scenarios / 70 | Reminder answers / 40 | Complete reminder scenarios / 10 | Old successes lost |
|---|---:|---:|---:|---:|---:|
| Parent, retained | 247 | 53 | 16 | 0 | 0 |
| Inherited candidate, rejected | 261 | 52 | 34 | 4 | 11 |
| Fresh candidate, never nominated | 265 | 57 | 35 | 5 | 4 |

The inherited candidate gained 14 answers overall while **losing one whole scenario on net**. On shipment JSON it got all 20 familiar requests right. Under the changed phrasing, it always emitted `{"sent":false}`, including for all ten dispatched parcels. The output was valid JSON. The distinction between the two statuses disappeared in that wording. This accounted for ten of the eleven lost answers. The continuation qualification questions missed this specific failure. They rejected the proposal for different reasons.

A fresh adapter did better on this outside panel but also broke old answers. It cannot be substituted after seeing the results. The retention gate worked here. The development ranking did not identify the better transferable state. Selecting between two branches consumed 72 optimizer steps, 40,944 fit positions and about 216 seconds including optional probes. Reproducing the six-skill parent took another 66 seconds. The full continuation including cold replay took 327 seconds.

The next test should predict when an old relationship will fail under a new arrangement using independent development transformations. Reserve the final wording for an outside check. The observed failure pattern makes this a concrete preservation problem. Using these same examples again would test memorization of a known regression.

## What did the first weight update contribute?

Only the shuffled-priority run passed stage one. The control repeated its second fit from the earlier SVG adapter using identical teaching pairs, order and budget. The comparison concerns proposed answers before rollback. Neither version replaces any approved model.

| Shuffled policy, second lesson | Start again / 240 | Carry forward / 240 | Corrected by inheritance | Broken by inheritance | Complete with inheritance / 60 |
|---|---:|---:|---:|---:|---:|
| Development-selected epochs | 229 | 219 | 1 | 11 | 43 |
| Both fixed to the final epoch | 229 | 229 | 8 | 8 | 49 |

Development chose epoch 3 when restarting and epoch 2 when inheriting. The fixed-epoch replay matched the original parameter identifiers before scoring. This counterfactual isolates one prior update within a single control policy. It cannot determine whether the same effect holds for other tasks or weighting rules.
