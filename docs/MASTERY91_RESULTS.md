# Did a local model get better at learning the next skill?

**SmolLM benefited from prior learning. Qwen did not show a net family gain. Neither model demonstrated compounding under the full predeclared test.** All of the previously approved routes replayed unchanged. The route a caller selects matters.

[Run the assistant](../examples/mastery91/README.md) · [Design your own checks](MASTERY91.md) · [Scoring code](../examples/mastery91/results.py)

## One decision, twelve ways to get it wrong

The model first learns to prioritize a current permission over an old one. Later it has to work out, for example, whether “send” or “skip” enables receipts and which request applies. A family includes both polarities, paraphrases, unrelated details, agreeing records and conflicting records with the authoritative instruction in both positions. Each prompt goes to the model separately. One miss fails the family. Unavailable skills fail every family and contribute withheld requests, reported separately.

The primary result covers six later settings in each of two lesson orders. Each setting has eight families of new requests. The framework supplies the setting and a chosen route. This is a controlled, artificial task, with a shared two-label vocabulary and template structure.

| Frozen base | First skill only | Latest approved adapter | Latest + adaptive rehearsal |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B | **66/96** | **66/96** | 65/96 |
| SmolLM2-360M | 24/96 | 45/96 | **57/96** |
| Both | 90/192 | 111/192 | **122/192** |

The strongest history control always starts from the same approved permission skill. A model that only needs to learn the first task once should be hard to beat under this control. A separate weight-only arm tests what happens when the most recent approved native state is inherited without adaptive sampling.

## Was the advantage real, and did it grow?

| Paired contrast | Whole-family gain | 95% interval | First three scored stages | Last three |
| --- | ---: | ---: | ---: | ---: |
| Adaptive minus first skill | +16.67 pp | +10.42 to +20.09 | +21.88 pp | +11.46 pp |
| Latest minus first skill | +10.94 pp | +1.25 to +17.86 | +16.67 pp | +5.21 pp |
| Adaptive minus latest | +5.73 pp | −0.52 to +13.54 | +5.21 pp | +6.25 pp |

The adaptive advantage over the first skill was positive in both orders (+17.71 and +15.63 points). It shrank as the course progressed. The additional advantage over weight inheritance was concentrated in one order (+12.50 and −1.04 points). The interval for that contrast crosses zero.

The rehearsal rule emphasized a development weakness in six later SmolLM lessons in forward order and one Qwen lesson in reverse order. The other two courses had no such emphasis. Tied development errors leave sampling uniform. Two courses were therefore identical to weight inheritance at every native checkpoint. Four adaptive later lessons ended with the inherited adapter identity unchanged. Reusing an existing solution can be useful without constituting a new update.

| Later lessons, both models | Active | Correct | Wrong | Withheld | Dev pairs before → after | Newly acquired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First skill only | 21/24 | 1,837 | 179 | 288 | 13 → 283 | 270 |
| Latest | 21/24 | 1,882 | 134 | 288 | 210 → 284 | 76 |
| Adaptive | 22/24 | 1,995 | 117 | 192 | 205 → 284 | 82 |

There are 2,304 scored requests and 288 development pairs per row. A newly acquired pair was incomplete at the start and complete at the end. This penalizes strong initial states. All three methods ended near the ceiling on development. The planned criterion still required more newly acquired pairs than the first-skill control. It failed. These observations support better starting states on this course and leave the rate of learning unresolved.

## Which relationships survived?

| Adaptive, later stages | Unfamiliar wording | Correct reversal | Ignore distractors and old records | Priority × intent | All twelve |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 77/96 | 77/96 | 65/96 | 70/96 | 65/96 |
| SmolLM | 84/96 | 84/96 | 57/96 | 61/96 | 57/96 |

These tests overlap. Composition requires solving both conflicting pairs when priority changes. The scores show behavior on those interventions. They cannot establish internal reuse of an earlier computation. With the fourth action pair withheld from the setting’s own course, the adaptive route solved 16/48 families, versus 106/144 using the three familiar pairs. Individual words can occur in other settings. On the two external template groups the adaptive results were 67/96 and 55/96.

**What coverage explains.** On SmolLM, the adaptive course gained 36 families and lost three relative to first-skill initialization. Of its net 33 extra families, 17 came from newly available routes. On the common active routes it solved 40/72 versus 24/72. Against uniform inheritance, the common-route result was 51/88 versus 45/88. Of 24 incorrect requests corrected on that comparison, four other correct answers broke. Another 94 correct and two incorrect answers came from previously unavailable routes.

Qwen gained 14 and lost 15 families compared with first-skill initialization. On the common active routes it improved from 57/80 to 65/80, but two rejected routes cost nine complete families and withheld 192 requests. Common-route comparisons condition on approval and are descriptive. The headline includes all withheld requests.

**What the gate added.** Across 126 lesson attempts, 110 qualified, all as native adapters. Removing the family check from the recorded candidates would have admitted 15 more. A sixteenth candidate also failed the original no-regression check. This comparison cannot predict what later training from those rejected parents would do. Four of the 22 approved adaptive routes in the scored window passed fewer than four of their eight external families. Qualification is fallible.

## What was preserved?

Earlier routes reproduced 11,088 qualification responses during training. Cold reload reproduced all 2,640 approved responses, including 24 original errors. Reverse-order switching reproduced external outputs. Bypassing the adapters preserved all 224 of 224 correctly answered copy probes across the fourteen streams. These are repetitions of 16 prompts per model. Forcing later adaptive routes onto unrelated copy requests lost 13 of 352 previously correct responses, all on Qwen.

### What if only the latest adapter is available?

This supplemental test was specified while training was in progress, before the external audit. It compares the earlier approved route with the last approved native adapter on exactly the same earlier prompts. The scorer verifies that restoring the earlier route reproduces the original answers. The latest skill itself is excluded. This is an interference diagnostic on earlier approved routes.

| Adaptive history, external questions | Correct with routes | Correct with latest | Previously right → wrong | Previously wrong → right | Complete families broken |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 1,266/1,344 | 1,288/1,344 | 43 | 65 | 15/83 |
| SmolLM | 1,405/1,536 | 1,431/1,536 | 57 | 83 | 14/66 |
| Both | 2,671/2,880 | 2,719/2,880 | 100 | 148 | 29/149 |

On the earlier qualification questions, forcing the final adapter broke 20 of 716 previously correct decisions and fixed 3. On the external questions, restoration recovered every changed answer. One of 30 earlier routes already had the same native state as the last route. No promotion was changed. Across all 14 histories this diagnostic took 174.3 seconds.

These results establish preservation through explicit routing on this panel. A single always-on adapter still interfered with earlier skills. Old external answers here come from remounting earlier checkpoints after training. The held-out prompts were never used as live retention gates.

## Protocol and limits

- Local MLX on Apple Silicon. Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` and SmolLM2-360M revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. Both are base models. One training seed (41). No model downloads or outside judges in the experiment.
- The course first teaches permission, then backups, comments, receipts, sharing, synchronization, guest access, indexing and alerts. Reverse order reverses just the eight settings. Two warmup settings precede the six scored stages. Qualification uses two families and requires at least one complete family plus the ordinary gates. The public default for an enabled gate is all families. The untuned external panel is separate from qualification.
- Three matched histories × two models × two orders. Two supplementary fresh-start runs in forward order only. Across all eight forward post-foundation settings and both models, complete families were 28/128 fresh, 61/128 first skill, 74/128 latest and 86/128 adaptive.
- Each model-course uses nine lessons, 96 optimizer updates per lesson, batch eight, rank eight, depth four, three rounds, learning rate 0.0012 and a five-token output cap. Each lesson has 108 teach, 12 practice, 24 development and 24 qualification requests. Zero acquisition probes. The held-out audit uses eight more 12-request families per lesson. The full 12,096 external slots include 1,536 withheld. The number of external slots happens to equal the number of optimizer updates.
- Training including setup, replay and rejected candidates took 810.9 seconds in total. Cold audits took 147.8 seconds. Mean training seconds per course were 57.89 first skill, 58.20 latest and 58.22 adaptive. The corresponding totals of training token positions were 681,220, 681,172 and 681,300 over four courses each. This matches updates and examples, with small differences in token work and time. Process startup, final offline verification, pilots, packaging and supplemental tests are separate.
- Six development iterations on permission and two excluded settings adjusted prompts, learning rate, length and training budget. An early offline verifier naming error was repaired before external scoring. The first Qwen course was rerun from scratch. All nine native identifiers, qualification responses, development flags and decisions matched the original records. The failed attempt and pilots are excluded from timed comparisons.
- The decision rule and tasks were frozen before assessment. The paired interval uses 10,000 skill-cluster resamples (seed 9101), retaining both models and orders together. There are eight distinct skills, unequal appearances after warmup, shared templates and linked learning histories. The interval describes this panel. There is no independent seed replication. A separate recount using the raw yes/no outputs reproduced all 126 lesson scores and model contrasts.

**Next discriminating test.** Match starting competence, evaluate at multiple update budgets on additional independently authored tasks and repeat across seeds. Measure examples to reach a fixed external standard. That separates an inherited head start from becoming more efficient at acquiring a genuinely new skill.
