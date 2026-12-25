# Evolve 3.0 transfer study

**The learned policy changed what the model practiced. It failed to improve learning on the six transfer tasks.** All 12 learned-policy runs narrowed the six supplied rules to the right one. The final model still returned a constant code on 10 runs. On the held-out format no learned-policy adapter qualified for release.

## Primary results

Each row covers 12 trials across six synthetic skills, two seeds each, with 12 complementary pairs per trial. The released column uses the original model whenever export was blocked. The base got zero complete pairs. Branch counts describe model behavior before applying the export decision. Only three of the 84 transfer trials qualified.

| Strategy | Validation curve | Branch pairs /144 | Accepted /12 | Released pairs /144 | Training and audit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned mixture | .549 | 8 | 0 | 0 | 60.7 |
| Strongest source-selected fixed | .592 | 31 | 1 | 12 | 60.9 |
| Initial mixture without history | .557 | 13 | 1 | 9 | 60.7 |
| Uncertainty alone | .468 | 12 | 0 | 0 | 58.9 |
| Learned, base model reviews practice | .573 | 15 | 0 | 0 | 60.2 |
| Learned, profile features removed | .563 | 17 | 1 | 11 | 60.6 |
| Random review with learned loss and rehearsal | .555 | 15 | 0 | 0 | 60.8 |

The primary difference was **−1 released pair per 12** for learned versus fixed. One skill accounted for the whole difference. The two-sided sign-flip p-value was 1.00. The raw branch difference was −1.92 pairs per 12 (p = .25). There is no demonstrated transfer advantage. With six related tasks, the result also cannot establish that one method is generally worse. No arm lost a previously correct protected answer on the final panels, even before applying the export gate. That covers a small, repeated set of coding and arithmetic examples.

### Where the feedback helped and where it broke

- On the four sources, fixed relational review averaged .685 validation utility, the default blend .667, and uncertainty .617. The previous mixture, evaluated prospectively on each next source, averaged .641. Source performance did not improve monotonically.
- The outer loop increased the weight on decision value from .317 to .413, lowered uncertainty from .383 to .216, and moved the paired loss coefficient from .233 to .311. Paired rehearsal remained selected. Against the initial mixture, nine of 12 ordered review sequences changed, including eight changes in the actual set.
- Across transfer runs, four of 12 learned policies isolated the right hypothesis in two questions and all 12 did so by six. Uncertainty and the ablation without profile features also isolated it by six when replayed against the table. By then the inquiry budget had largely removed the advantage of choosing early separators. The six candidate rules came from the benchmark designer.
- Retained updates passed 24 of 36 validation steps. Five trials reached all eight validation pairs and then zero of 12 test pairs. All learned-policy trials failed both accuracy floors. The adapter was routed on for every final target. Its 152 of 288 correct individual answers concealed only eight fully correct pairs. Identifying the relation in the controller and expressing it in the receiver are different accomplishments.
- The source stage cost 864 updates over 16 runs and 68.0 seconds of reported run time. Each transfer arm consumed 648 updates, 72 verified reviews and 85,680 decode positions. Fit positions varied from 209,616 to 210,168. All 100 runs together took about 492 seconds in this local session, including setup and recounts in the driver. We matched update and review budgets. Actual work varied. The fixed comparator can be chosen using only the 12 expert runs (51.0 seconds). A direct uncertainty baseline needs no source fitting.

The fixed comparator itself uses the supplied relational profiles. Its result is evidence to keep that baseline available. It does not isolate a unique benefit from ORIG. The random and feature-removal controls share the learned training settings.

## Diagnostic follow-up · The separator mattered

After opening the results we replayed all 12 learned-policy trials. Each retained adapter identifier matched the original and all 288 answers in the original test layout matched exactly. We evaluated the same IDs, facts and labels under all eight combinations of the word `record`, a field separator and a final period. The second line `Code: ` was unchanged.

| First line, abbreviated | Correct pairs /144 |
| --- | ---: |
| `Studio record 500: facts.` (primary) | 8 |
| `Studio record 500: facts` | 34 |
| `Studio record 500 \| facts.` | 91 |
| `Studio record 500 \| facts` | 72 |
| `Studio 500: facts.` | 16 |
| `Studio 500: facts` | 36 |
| `Studio 500 \| facts.` | 74 |
| `Studio 500 \| facts` (teaching layout) | 100 |

Changing only the separator from `: ` to ` | ` recovered 85 pairs and lost two. This edit includes the space before the vertical bar. Of the 144 pairs, 105 worked in at least one layout and **none worked in every layout**. Document, the parity task, never produced a complete pair even with the original layout. Format dependence explains a large part of the failure, with a separate unresolved learning problem on parity. This post-hoc analysis used 648 additional updates and 88.6 seconds of run time. It does not change any original decision.

Run `python examples/recursive/format_check.py "$MODEL" runs/three-loops runs/layouts --backend mlx` for this diagnostic. Never use its repeated evaluation examples to select an adapter. For a future evaluation, withhold entire layouts and reward stability across separate development formats before scoring fresh tasks.

## How to read the comparison

This is a small controlled transfer study. A skill maps three named binary fields to a code. The initial teaching pairs show only unanimous fields. Several different rules explain all those examples. The learner has to decide which conflicting records deserve a label. Each pair reverses every field. Both codes must be generated correctly, including the stop condition. The new record format and IDs are held out. The underlying eight input configurations repeat, so the 144 pair presentations are **not** 144 independent tests of generalization.

- **Model and setup** — SmolLM2-360M snapshot `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`, MLX on Apple Silicon, frozen base, fresh rank-8 adapters at depth four. The separate Build pilot was used only for setup. A rehearsal set limited to arithmetic let an update break a coding answer, correctly triggering rejection. The locked comparison used all 44 bundled anchors.
- **Development** — Mailbox, Panel, Shipment and Concert. Source validation alone compared three experts per skill plus the previous mixture. This fourth prospective measurement did not update the expert weights. The strongest fixed reference had access to exactly the same expert archive. The learned method spent four additional monitoring runs relative to fitting the three fixed experts alone.
- **Transfer** — Studio, Library, Recipe, Gallery, Document and Garden. Seeds 42 and 73, shuffled arm order within each skill and seed. The final two target rules, parity and a majority with the middle bit inverted, were absent as source teaching objectives. They were among the six explicit alternatives in the probe table throughout. We tested learning which proposed rule fits, not inventing the rule vocabulary.
- **Matching** — Each run gets four initial pairs, a 12-pair practice pool, six verified pair reviews across three rounds, 54 updates, batch eight, learning rate 0.00075, identical guards and a 12-pair final target panel. The original model supplies the no-change result in every audit. Each branch also faces six coding and six arithmetic questions. These are the same protected questions across trials. No arm gets more updates. Execution time, position counts, generation lengths and the cost of recipe search can differ.
- **Scoring** — The primary outcome is complete pairs after the release decision. A blocked adapter scores the original model's answers. A retained branch may improve without passing the 80% individual and 70% pair floors, drift and preservation gates. Validation curve is mean retained utility over all rounds. A correct base answer lost after deployment counts as a regression.
- **Decision rule frozen before source and transfer runs** — Require at least two extra released pairs per skill and seed on average over tuned fixed, positive mean difference at each seed, two-sided paired sign-flip p below 0.05 over the six skill totals, no deployed protected losses, and an advantage over the history-free mixture. Ties fail. Other contrasts are diagnostic. The exact sign-flip calculation assumes exchangeable signs under the null. Six related synthetic skills on one checkpoint limit inference beyond this test.

## Reproduce

Follow the [local study and model-free recount commands](RECURSIVE.md#run-the-transfer-study). Inspect [skills.py](../examples/recursive/skills.py) for the complete rule family and splits, [study.py](../examples/recursive/study.py) for the trial schedule and [recount.py](../examples/recursive/recount.py) for scoring. Use a new transfer panel for further tuning. The local run directory contains prompts, checkpoints and per-item predictions. Do not publish it by accident.
