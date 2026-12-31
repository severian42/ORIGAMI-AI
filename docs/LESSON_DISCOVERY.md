# Ask for the example that can settle it

Two offices share a recurring meeting. Their clocks say 09:00 and 14:00. The export lost the setting that says which office owns the meeting. Next week looks exactly the same under either rule.

Ask for an occurrence **after one clock changes**. If the series now reads 09:00 and 15:00, the first office probably owns it. If it reads 08:00 and 14:00, the second office does. Predict a different date before you accept either rule. A rescheduled occurrence might fool you once.

## Run the local example

This API is experimental. The example uses artificial times and scores and needs no model or network.

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/discover_lessons.py
~~~

The [example](../examples/discover_lessons.py) accepts two consistent schedules and refuses a third that changes policy. It selects an eligible pair for practice. It never changes a model.

## Connect your source

Use authoritative metadata first when available. Otherwise, supply a finite table for each stage. Each row is a plausible rule. Each column is a new input that your application is allowed to investigate. Each cell predicts what that rule would produce. Keep the actual records behind the two callbacks.

~~~python
from origami.evolve import discover_lesson

def recover(lookup_occurrence, check_other_date):
    return discover_lesson(
        probes={
            "west": {"next": [9, 14], "spring": [9, 15]},
            "east": {"next": [9, 14], "spring": [8, 14]},
        },
        checks={"west": {"summer": [9, 15]}, "east": {"summer": [8, 14]}},
        observe=lookup_occurrence,
        confirm=check_other_date,
        costs={"next": 1, "spring": 2, "summer": 1},
        budget=3,
        max_probes=1,
    )
~~~

The [investigator](INVESTIGATOR.md) chooses a probe that separates the rules. Each callback receives only the chosen input ID. It should return a short typed outcome such as a list of integers. Use identical units and field order in both tables. A confirmation input must separate the tentative rule from every original alternative. With several such inputs, the cheapest wins and ties use the ID. Discovery reserves enough budget for the most expensive required check among the testable rules. This conservative reservation can defer an investigation you could have afforded in hindsight. Budget counts declared read costs, including failed reads. The host must bound actual work and enforce access restrictions.

A returned `LessonDecision` contains `status`, `rule`, `discovery` (attempted IDs), `confirmation` (ID or `None`), and `spent`. Only use its rule when `verified` is true. Every failed decision withholds the label.

| Observed status | What to do |
| --- | --- |
| `verified` | Preserve the source records and proposed label for practice. |
| `ambiguous`, `no_check` | Find another measurement. Existing evidence cannot settle the choice. |
| `budget_exhausted` | Stop. The read allowance or the discovery count ran out. |
| `contradiction`, `disagreement` | Revisit the rule set or check if the policy changed. |
| `reader_error`, `check_error`, `invalid_answer`, `invalid_check` | Inspect the source and the value encoding. No automatic retry occurs. |

Tables must cover identical rule names with different IDs for discovery and confirmation. Different IDs alone cannot guarantee independent evidence. Verify that they refer to separate underlying events and prevent the checker from seeing the proposed rule. Never use its own prediction as an answer. A finite check cannot rule out an omitted policy.

## Teach only what this model needs

Call `origami.evolve.select_lessons` using the [scored example](../examples/discover_lessons.py). Keep inputs in an identical, explicit family order throughout. Each family contains two confirmed examples requiring different actions. The host owns the mapping from verified observations to the two correct actions and must keep the source IDs and observations for review.

| Input | Shape or role |
| --- | --- |
| `evidence` | Two trusted decisions per family. Excludes failed decisions and repeated rules. |
| `strata` | One nonempty group name per family. Select at most one family in each group. |
| `actions` | Scores shaped [family, 2 requests, 2 presentations, action vocabulary]. |
| `results` | Scores shaped [family, 2 requests, outcome vocabulary]. |
| `answers` | Two distinct action indices per family. |
| `outcomes` | One distinct verified result index per action in each family. |
| `limit` | Maximum families to return. |

The returned tuple contains practice indexes, prioritizing wrong or tied relative order, then fewer correct choices, fewer correct results, weaker margins and input order. A large allowance can include mastered items. This is a ranking heuristic. It does not establish which lesson will cause a gain. Score each presentation alone. Do not use final test failures to select lessons.

Pass selected, independently labeled practice cases into a custom trainer. [Verified outcomes](VERIFIED_OUTCOMES.md) describes how to link operation and outcome predictions in MLX or PyTorch. Recheck on other entities and wording without the verifier or teaching example. Preserve previously correct answers individually. Selection, training, confirmation and deployment remain separate decisions. These helpers add no default hooks to the training or serving path.

## What the local test found

A schedule that reveals the rule to an investigator can still be a poor lesson for a model. In an experimental two-clock task, the investigator recovered and confirmed 384 of 384 practice schedules. Random dates confirmed 191. A fixed date several months later tied the investigator because of the seasonal structure of the task.

The two students chose different examples in 44 of 96 practice slots. After 20 fits including controls, neither LFM3-1.7B nor SmolLM3-3B mastered a previously unresolved comparison across two question formats and both time consequences. Both lost previously correct answers. We kept the original weights active.

A separate replay used published [W3C working-group schedules](https://www.w3.org/groups/wg/css/calendar/) and [OpenDev recurrence rules](https://meetings.opendev.org/irc-meetings.ical). Copying the most recent observed times could solve the first replay. An exploratory second check required a new clock difference on 15 W3C series and 15 constructed reversals. The investigator and a simple fixed-clock rule solved all 30. The trained models did not reliably transfer that ability. The prompts were constructed from calendar records, and the set of candidate rules was supplied. Treat this feature as a way to obtain and test practice evidence. It provides no guarantee of generalization.
