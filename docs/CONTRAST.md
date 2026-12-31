# Did the model hear the difference?

[Verify the consequence](VERIFIED_OUTCOMES.md) of choosing an action. Ask for the result on unseen inputs as an independent prompt before calling the distinction learned.

A shipping team asks two questions about the same deliveries.

- **How many deliveries arrived?** Count the records.
- **How many units arrived in total?** Sum the quantities.

Move the menu above the question. Both answers should stay put. Change what you are measuring. The answer should change. An instruction that makes “sum” more likely everywhere can fix the second request and break the first one.

That is the idea behind *Music in the Bits*. Listen for what survives a change of arrangement and what changes when you actually change the melody. In Evolve we can test those two claims separately, before we teach a strategy to the model.

## Try it in a minute

Run the [offline example](../examples/contrast.py).

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/contrast.py
~~~

The fixture scores two requests in two formats. A simulated instruction takes accuracy from 2/4 to 4/4. Look at the two margins. They stay exactly the same. The initial model already reacted to the request. Moving a decision boundary made that reaction usable. This perfectly constructed example is a unit check.

## Diagnose an actual strategy

After [strategy discovery](HARNESS.md), score bare and guided prompts from a separate diagnostic panel. Keep the same order of requests and the same column for each action. Remap menu positions before comparing. Treat each request as a fresh input. Do not concatenate the two questions or let a solver see references.

~~~python
from origami.evolve.harness_scores import strategy_shift

# Two rows of practice scores, each with three possible actions.
shift, share = strategy_shift([[5, 0, 1], [3, 2, 0]],
                              [[3, 2, 1], [1, 4, 0]])
print(shift, share)  # (-2.0, 2.0, 0.0) 1.0
~~~

For each row, subtract bare logits from guided logits, then remove the mean over actions. The mean of these vectors is the common shift. The fraction of squared change it explains is between zero and one. An unchanged relative score gives `None`. A large share motivates a calibration control. It does **not** give a percentage of accuracy gains or prove what the model was thinking. Fit any control on practice data only. Try formatting alone, wording alone and a misleading cue. Freeze the choice before evaluating.

## Make a teaching example

For a family, take two independently verified requests about the same object that need distinct actions. Collect two meaning-preserving presentations of each. Check the references again if paraphrasing might change intent. Use independent requests with new entities for evaluation. Keep the four rows together when splitting a dataset.

~~~python
from origami.evolve import contrast_profile

# [family, request, presentation, action]. Labels use zero-based action indices.
scores = [[[[5, 0, 1], [5, 0, 1]], [[3, 2, 0], [3, 1, 0]]]]
case = contrast_profile(scores, [[0, 1]])[0]
print(case.margins, case.correct, case.diagnosis)
~~~

| Outcome | What to investigate |
| --- | --- |
| `preserve` | All four decisions have a unique correct winner. Include these among the cases an update must preserve. |
| `check_readout` | The relative preference changes in the right direction in both formats. Check action bias and competing answers. |
| `check_view` | Only one format shows the right direction. Inspect the other presentation, ordering and truncation. |
| `check_distinction` | Neither format shifts in the required direction. Check the references and whether the prompt contains the separating evidence. |

These are debugging suggestions. A score shift can come from a shortcut, and a third action can still win. No diagnosis grants deployment permission.

## Teach the distinction in a custom trainer

For requests A and B with correct actions a and b, write `d(x) = score(x,a) - score(x,b)`. Compute `D = (d(A) - d(B)) / 2` separately in each presentation. A fixed action bias shared by the requests cancels. The auxiliary loss averages `log(1 + (exp(-D₁) + exp(-D₂)) / 2)` over families. The more reversed direction receives the stronger gradient.

Supply raw differentiable action logits, floating point values with a consistent action axis, and CPU integer references shaped `[families, 2]`. Keep the usual supervised loss on all actions. The caller owns the training loop, rehearsal and validation. This optional term is available to custom trainers. Installing it changes no Evolve defaults.

~~~python
from origami.evolve import contrast_loss

def objective(scores, answers, ordinary_loss, *, backend, weight):
    # backend can be "mlx", "hf" or "torch". Keep the tensor on its backend.
    return ordinary_loss + weight * contrast_loss(scores, answers, backend=backend)
~~~

Use `contrast_profile` on detached CPU scores when scoring candidate checkpoints. Compare against the same supervised examples and ordinary augmentation. Swap the second request between families with the same reference actions as a control. Never fit on the audit set. Evaluate the saved adapter on fresh requests with no supporting strategy, competing request or trained calibration at inference. Count previously correct answers lost, including on unrelated protected tasks. Keep a rollback point.

These helpers require a finite set of aligned action scores. Open-ended text needs its own verifier and scoring model. See the [tests](../tests/test_contrast.py) for gradient and invariance checks on both backends.

## Preserve the shared preference during training

One danger is that both requests move toward the same answer. A balanced course can change a model's expectation of what people usually ask. On a different mix of reports, that can make a useful distinction harder to act on.

With the same bare inputs, capture the parent model's action scores before any updates. `contrast_anchor` measures the change from that frozen reference, removes irrelevant shifts shared by all actions, and averages the two requests within each presentation before squaring. If one request moves up and its opposite moves down by the same amount, the penalty is zero. Use `mode="individual"` as the stricter control. Both modes detach the parent.

~~~python
from origami.evolve import contrast_anchor, contrast_loss

def lesson(scores, original, answers, ordinary_loss, *, backend):
    # Coefficients from one experiment. Validate on your own development data.
    contrast = contrast_loss(scores, answers, backend=backend)
    anchor = contrast_anchor(scores, original, backend=backend, mode="common")
    return ordinary_loss + 0.75 * contrast + 0.5 * anchor
~~~

This objective can also preserve a bad bias. Run the individual control and the ordinary loss alone, track damage directly and revert if necessary. A family that reverses both answers can pay zero anchoring cost. Keep the supervised targets.

## Evidence from one local model

In a reporting pilot we asked an 8-bit LFM3-1.7B to select one of six operations. We used a supplied field on [WikiSQL](https://github.com/salesforce/WikiSQL) and omitted the field on [Spider](https://yale-lily.github.io/spider). We scored the action indicated by the reference query. This is one part of database assistance, with no SQL generation.

The [previous strategy](HARNESS.md#what-happened-on-a-local-model) changed both the answer layout and two operation names. About 79% of the squared relative score change was shared across the earlier 360 requests. On 60 separate development pairs, layout plus calibration alone solved 33 pairs. The full strategy solved 29. The wording did not earn the credit on this check.

We trained rank-eight adapters on the last four blocks using 240 same-field pairs and selected checkpoints on 60 disjoint pages. All four training conditions used the same 120 updates, batches and two seeds. Paired training adds `contrast_loss` to supervision, replay and view consistency. The crossed control swaps question partners between different tables with the same labels. Cold evaluation used separate bare prompts with neither the strategy nor a correction vector.

| Method | All four decisions on 240 fresh pages | Both wordings of 152 external queries | Previously correct science answers lost |
| --- | ---: | ---: | ---: |
| Parent | 62 | 128 | 0 |
| Keyword rule | 109 | 135 | Outside its scope |
| Ordinary augmentation | 68, 63 | 110, 101 | 2, 2 |
| View consistency | 65, 61 | 108, 104 | 2, 2 |
| Crossed partners | 66, 64 | 108, 107 | 2, 2 |
| Paired training | 68, 64 | 113, 102 | 2, 2 |

The parent ordered the actions correctly in both layouts on 185 pages but got all four answers right on just 62. Both paired models newly solved some pages (22 and 23) and lost others (16 and 21). Every new success came from pages where the parent already had the ordering. Neither run mastered any of the other 55. Counting those transitions tells us more about what changed than accuracy alone.

The paired improvement over ordinary augmentation was 0.21 percentage points with a 95% paired page bootstrap interval from −1.88 to +2.29 points. The change in both-wording success against the parent was −13.49 points, with a database bootstrap interval from −22.85 to −6.01. We averaged seeds inside each unit before 10,000 resamples. These intervals omit variation across training runs. Full uncached replay changed the parent’s external count from 128 to 127. Both paired candidates failed preservation. Keep these objectives experimental.

### What anchoring repaired

We repeated the check on 180 additional WikiSQL pages and 240 SQL pairs from 81 other [Spider databases](https://huggingface.co/datasets/xlangai/spider). We reserved those questions from its training split for evaluation only. The common penalty raised complete report cases from 47 for the parent to 58 and 59. Both runs solved 189 external pairs, above the unanchored 164 and 138, below the parent's 198. Individual anchoring scored 191 and 201. One common run lost a previously correct science answer. On the 32 pages where the parent lacked the ordering, neither common run achieved all four correct answers. This check supports measuring and protecting shared preferences. It gives no evidence of an advantage over protecting individual preferences.

Use these tools to **decide what a lesson needs to fix**. If the distinction is present, first investigate how the model turns evidence into a choice. If it is missing, identify a fact that should change the decision, independently verify it and test on fresh examples before retaining any update.
