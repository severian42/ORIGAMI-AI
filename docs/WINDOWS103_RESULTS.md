# Can Evolve catch a new skill before it fades?

**Qwen3-4B · Apple MLX · 10.3** · [Use the feature](WINDOWS103.md) · [Plan](../examples/windows103/PLAN.md) · [Reproduce](../examples/windows103/README.md) · [Per-skill counts](../benchmarks/windows103.json)

**It caught a useful intermediate adapter. It did not establish reliable mastery without forgetting.** On shuffle 1032 both the adaptive rule and lowest training loss found step 19. Fixed epoch selection never approved a candidate. The new adapter answered 255 of 280 outside requests correctly, up from 226, with memory disconnected. It also broke one previously correct calendar answer. We would keep the parent for an application that requires zero regressions.

## The window both selectors missed

<picture>
  <source media="(max-width: 620px)" srcset="art/missed-window-mobile.svg">
  <img src="art/missed-window.svg" width="100%" alt="Additional Qwen3-4B replay. The nominated step 19 lost one earlier answer. Steps 20, 21 and 22 kept all 222. Step 24 lost one and step 36 lost four.">
</picture>

This [diagnostic](../examples/windows103/NEIGHBORS.md) was specified **after** seeing the export decisions, before opening outside labels. All 36 adapter identifiers matched the original run. All 280 outputs at step 19 matched the approved adapter. We generated 2,800 responses in a separate 521-second replay. Some local package tests overlapped this diagnostic and the cold reloads. Their durations are descriptive only.

| Step | Correct / 280 | Families / 70 | Earlier losses / 222 | Reminders / 40 | Reminder families / 10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 255 | 50 | 2 | 33 | 6 |
| 16 | 253 | 45 | 4 | 33 | 3 |
| 17 | 253 | 45 | 4 | 33 | 3 |
| 18 | 253 | 45 | 4 | 33 | 3 |
| 19 | 255 | 47 | 1 | 33 | 3 |
| 20 | 257 | 49 | 0 | 34 | 5 |
| 21 | 261 | 53 | 0 | 35 | 6 |
| 22 | 268 | 60 | 0 | 35 | 6 |
| 24 | 266 | 58 | 1 | 36 | 7 |
| 36 | 264 | 57 | 4 | 35 | 6 |

At step 22 the adapter preserved every earlier correct answer on this panel. It also fixed ten JSON records, one shopping response and 31 reminders relative to the parent. Five reminder requests remained wrong. We sampled specific steps. We cannot locate the first or last safe step on this run, and these scores cannot authorize a replacement.

**Why did we miss it?** The current rule requires every old training pair in the next batch to clear a 50% token-support threshold. At steps 20, 21 and 22 the weakest old token scored 12.9%, 34.9% and 9.3% respectively. That alone made all three ineligible. At step 22 the weak training token came from an SVG example, yet every one of the 40 outside SVG requests was correct. The lowest mean training loss also occurred earlier in the epoch. A low token probability on a different example is an imperfect measure of a skill.

## Why unchanged accuracy can be misleading

<picture>
  <source media="(max-width: 620px)" srcset="art/calendar-swap-mobile.svg">
  <img src="art/calendar-swap.svg" width="100%" alt="The calendar score stayed at 36/40. One previously incorrect cancellation became correct. One previously correct lookup became an edit.">
</picture>

The parent got **222 of 240** old requests right. Step 19 kept **221 of those 222** and fixed another. For reminders it went from **4 to 33 of 40**. All 29 net extra answers came from reminders. Only three of ten reminder families were entirely correct. On the alternate presentation across all skills, 107/140 became 128/140. These are selections of command strings and synthetic outputs. No operations were executed.

The old calendar lookup asked whether an appointment had already been added. The new prediction requested an edit. A real assistant should require separate authorization to make changes. This example shows why an application gate should check individual actions even when a model passes its training checks.

## What counts as a win?

All methods used **the same relational rehearsal**. We changed when to take the three snapshots that face development evaluation. The endpoint control used steps 12, 24 and 36. The other two selected one interior step per epoch by either paired training support or lowest mean training loss. The [controller](WINDOWS103.md#how-the-selection-works) describes fallback, ties and costs.

Each outside family contains a pair of opposite requests in two presentations. A family counts only if all four answers are right. Each shuffle gets 70 families. In the primary outcome a blocked run keeps the six-skill parent and gets its actual score. An internally approved run gets its outside score, even if that reveals damage. Outside answers cannot select another candidate.

| Selector | Internal passes | Retained families / 70 by shuffle | Mean answers / 280 | Earlier losses by shuffle | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Epoch boundary | 0/3 | 43, 43, 43 | 226.0 | 0, 0, 0 | 184.5 |
| Lowest training loss | 1/3 | 43, 47, 43 | 235.7 | 0, 1, 0 | 195.9 |
| Adaptive windows | 1/3 | 43, 47, 43 | 235.7 | 0, 1, 0 | 190.6 |

Adaptive windows gained **0, 4 and 0 families** against fixed checkpoints. The mean gain of 1.33 cleared one requirement. It won only once, lost an earlier answer, and improved complete reminder families on only one shuffle. The [predeclared test](../examples/windows103/PLAN.md) required at least two wins, new reminder families on at least two shuffles and zero earlier losses. Against lowest loss, the differences were **0, 0, 0**. Both methods approved the very same weights, with identical outside answers.

Resampling seven whole skills together across paired shuffles gave a 95% sensitivity range of 0 to 3.33 families against epoch selection and 0 to 0 against lowest loss. This uses 20,000 draws with seed 103. It describes sensitivity to these seven tasks. Three orderings of one model on a shared panel cannot measure uncertainty across models or domains.

## What the gate accepted and rejected

The table shows **proposals**, including rejected candidates. Asterisks mark the development winner among three nominees. Earlier losses count newly incorrect answers among 222 prior successes. The parent had 226 correct, 43 families, 4 reminder answers and zero complete reminder families. No arm used fallback in the primary study.

| Shuffle | Rule | Steps | Audit / 42 | Outside / 280 | Families / 70 | Reminders / 40 | Reminder families / 10 | Earlier losses | Gate | Decode positions | Seconds |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1031 | epoch | 12\* 24 36 | 39 | 252 | 45 | 34 | 5 | 5 | Blocked | 29485 | 170.8 |
| 1031 | adaptive | 11\* 21 35 | 41 | 255 | 48 | 35 | 6 | 3 | Blocked | 29486 | 178.4 |
| 1031 | loss | 11 19\* 32 | 40 | 251 | 44 | 32 | 3 | 5 | Blocked | 29486 | 181.3 |
| 1032 | epoch | 12\* 24 36 | 39 | 255 | 50 | 33 | 6 | 2 | Blocked | 29509 | 197.6 |
| 1032 | adaptive | 11 19\* 32 | 42 | 255 | 47 | 33 | 3 | 1 | Passed | 32712 | 198.5 |
| 1032 | loss | 2 19\* 30 | 42 | 255 | 47 | 33 | 3 | 1 | Passed | 32710 | 217.5 |
| 1033 | epoch | 12 24 36\* | 41 | 251 | 47 | 30 | 3 | 6 | Blocked | 29507 | 185.1 |
| 1033 | adaptive | 7 23 34\* | 41 | 253 | 45 | 33 | 3 | 4 | Blocked | 29495 | 194.8 |
| 1033 | loss | 7 23 31\* | 41 | 257 | 50 | 35 | 6 | 1 | Blocked | 29482 | 189.0 |

Every one of the nine proposed adapters lost at least one earlier answer on the outside panel. Seven rejections illustrate a useful safeguard, but these dependent runs do not estimate the gate's general false-accept rate. The transfer veto mattered on 1031. The adaptive candidate scored 41/42 on the audit, then lost a to-do answer and failed to gain a complete reminder family in the transfer check.

## Where the data and compute went

- **One starting point.** A frozen Qwen3-4B base, the same six-skill LoRA adapter, rank eight, four adapted blocks and fresh AdamW state. The new skill separates reminder lookup from modification. We used 12 opposing training pairs for each skill, including four archived practice pairs each for shopping, Python, JSON and SVG. The remaining earlier skills were calendar and to-do commands.
- **Independent checks.** The same development panel of 28 responses selected one checkpoint per run. Each winner faced 42 audit prompts, 56 transfer prompts and eight protected controls. No audit retries. Training never read the outside answer key. All decisions and four cold reloads completed before scoring. All 1,120 reloaded responses matched the stored outputs exactly, including the repeated step 19 adapter. This checks reproducibility, not correctness.
- **Outside panel.** Four command tasks used fresh CLINC150 test utterances. Three generated tasks covered Python arithmetic, parcel JSON and SVG shapes. A second presentation reused the underlying request with changed wording or format. The study uses our own splits and checks. It is not a CLINC150 leaderboard result. See [panel construction](../examples/windows103/study.py) and [earlier course](CONSOLIDATION_RESULTS.md).
- **Training budget.** Each run took 36 updates at learning rate 0.0003, one opposing pair per skill per batch. Training positions per run were 20,778, 20,820 and 20,792 by shuffle, with 7,406 vocabulary rows each. For every shuffle all 36 adapter digests, batches, training traces, starting answers and position counts matched across selectors. We rotated execution order. The epoch control paid the same snapshot and hashing overhead. The ordinary API without windows omits that work.
- **Real cost.** The nine serial runs took 1,713 seconds in total on one 64 GB M4 Max with MLX 0.32.5 and MLX-LM 0.32.2. Each ran within 600 seconds, including loading, verification, outside generation and any qualified export. Peak MLX allocation was about 9.38 GB. The separate cold reload audit took another 205 seconds. A previously trained parent and prepared panels were shared inputs. Generated lengths and export checks differed. The training and development budgets were matched. Total FLOPs and wall time were not identical.

Run `python examples/windows103/recount.py` from the repository to recompute the retained outcomes from per-skill counts. The [full replay](../examples/windows103/README.md) also checks training identities, private decisions, the outside key and cold predictions. Raw prompts, answers and model artifacts stay local.

## Did the original block repair survive?

This [separate diagnostic](../examples/windows103/REVISIT.md) repeated the earlier Homeostasis run with nine identical post-repair states. The controller independently nominated steps **3, 19 and 28**. All scored 28/28 on development. The first won the tie, before the first repair at step 4. We therefore cannot credit the later repairs or say how step 28 would have performed outside.

Step 3 passed internally with 41/42 on the audit. It answered 253/280 correctly outside with 48/70 complete families and 34/40 reminder answers. It lost **three** earlier answers, two shopping requests and one calendar request. This run used 106,992 training and probe positions, 19,334 vocabulary rows and 32,663 decode positions in about 304 seconds. Its extra checks exclude it from the primary comparison.

## Recommendation

Keep endpoint selection as the default. Use windows to study a specific failure with a trusted checker, a frozen parent and a separate application veto. No study weights ship. The most useful next test is to replace a single worst-token veto with repeated measurements on a small, fixed set of old and new requests. Charge for those measurements and compare with simple delayed selection on a new, sealed course. This replay does not justify hardcoding step 22 or a delay.
