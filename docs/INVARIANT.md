# Will the answer survive a change of format?

A reviewer writes “A surprise hit.” Your model picks **B** when the choices are A = negative and B = positive. Swap them and **A** becomes correct. Move the options above the review. Does it still work?

[Measured results](INVARIANT_RESULTS.md) · [Sentiment example](../examples/invariant/lesson.py) · [Training and diagnostics](../src/origami/evolve/invariant.py)

Evolve 3.1 treats a verified decision as the unit of learning. It generates several presentations, keeps track of which answer each one requires, and can reject a proposed update if it loses an entire previously reliable case. This is an opt-in workflow for **binary decisions**. A human or external verifier still supplies the correct meaning. Changing the wording of a legal clause, the premise of an inference or a causal direction may require a new answer key.

## Try it with no model

~~~python
from origami.evolve import FormatCase, format_rows, order_readout

review = FormatCase("r1", "A surprise hit.", "Sentiment?",
                    ("negative", "positive"), 1)
examples = format_rows([review])     # four layouts × both orders
for row in examples[:2]:
    print(row["prompt"], row["answer"])

# Illustrative logit(A) minus logit(B) in the original and reversed prompts.
evidence, bias = order_readout([1.0, 3.0])
print(evidence, bias)                # -1.0, +2.0
~~~

In this example the model favors A twice. Reversing the options reveals support for the **second original option**. The preference for A is strong enough to hide it in a single response. Trying both orders costs two evaluations. A zero contrast gives no preference.

## Run your own task

Install this checkout with `python -m pip install ".[apple]"` on Apple Silicon or `python -m pip install ".[evolve]"` for PyTorch. Use a local checkpoint with single-token A and B answers. Start with the included synthetic task to learn the API.

~~~python
from origami import RSI
from origami.evolve.tasks import example_spec

task = RSI.invariant(**example_spec())
print(len(task.lesson()["lessons"]))
~~~

Replace the demo with your [binary task records and protection panels](RSI.md). Keep entire source families in one split. For example a record might be `{"id":"r1","split":"teach","text":"A surprise hit.","answer":"positive","group":"movie-1"}`. Supply `teach`, `practice`, `calibration`, `reference`, `validation` and `test`. The supervised path does not discover labels from practice. Supply a trusted chat wrapper or use the plain completion format for a compatible checkpoint.

~~~python
# records, protection, model_path and wrap come from your application.
task = RSI.invariant(records, instruction="What is the sentiment?",
                     labels=("negative", "positive"), wrap=wrap,
                     protection=protection)
decision = task.run(model_path, backend="mlx", out="review-trial", records=True,
                    settings={"rounds": 1, "batch": 16, "steps": 16,
                              "format_objective": "augment"})
print(decision["accepted"], decision["report"]["format_audit"])
task.verify_run("review-trial")
~~~

Choose `backend="hf"` for PyTorch. Use a fresh output directory per trial. Records include private prompts. A blocked decision means keep the original model. A recount checks the local evidence and arithmetic. It cannot validate the truth of the labels.

The [runnable sentiment lesson](../examples/invariant/lesson.py) uses Qwen3 chat formatting, 32 SST-2 training cases, separate validation and test cases, and the bundled example protection panels. Use real protected skills before deployment. Run from the repository root after [preparing the pinned datasets](INVARIANT_RESULTS.md#reproduce).

~~~sh
python examples/invariant/lesson.py "$QWEN" prepared trial --backend mlx --objective augment
~~~

For the CLI, add `"teaching_layouts":["lines","inline","list","short"]` to a binary spec as a top-level field. The default audit layouts are `last`, `first` and `bracket`. The engine checks that their names are separate. A custom renderer receives the text, instruction, current choice ordering and layout name. Check its meanings and ensure different names actually use different presentations.

~~~sh
origami rsi inspect task.json
origami rsi run task.json --model "$MODEL" --backend hf --out trial-hf \
  --format-objective relational --format-weight 0.35 --records
origami rsi verify task.json trial-hf
~~~

The normal CLI blocking exit code is 2. Check the decision before using any adapter. The final gate requires the same case IDs in all views. Its `correct` count requires every **stopped response** on both orders in every layout to match. The default `min_pairs` is 0.70. Losing any previously complete case also vetoes export. Ordinary preservation and validation checks still apply. Use fresh final layouts to test transfer if you examined validation behavior on the built-in audit layouts.

## What the training step does

The default for existing Evolve tasks stays `off`. Calling `RSI.invariant` explicitly selects the experimental `relational` loss unless you override it. All five choices use supervised pairs, batches divisible by four, no generated candidates and the same rehearsal machinery.

| Objective | What changes |
| --- | --- |
| `random` | Shuffle augmented pairs independently and train with cross-entropy. |
| `augment` | Group two layouts of a case per step, keeping both orders. This is the matched control. |
| `consistency` | Penalize symmetric binary KL between the two layouts at each ordering. |
| `worst` | Apply an extra softplus penalty to the weakest of the four correct-answer margins. |
| `relational` | Use the better order-averaged margin to set the target for all four answers. |

For a layout let `a` and `b` be the two gold-minus-alternative logits after realigning the answer key. The order average is `s = (a+b)/2`. The absolute order effect is `d = |a-b|/2`. The weaker margin is exactly `s-d`. This is a two-point decomposition. It makes no claim about which neuron or mechanism caused that pattern.

For two layouts the detached target is `t = 1 + 2 tanh(clip(max(s₁,s₂), 0, 100)/2)`. The extra loss averages `softplus(t-m)` over the four signed margins `m`. The target cannot receive gradient. The model can use strong evidence from one view to demand a larger margin in the other. It can also be confidently wrong, which is why all four terms use externally verified labels. The default multiplier is 0.35. Review `formats` in the training report for case count, coverage, mean signal, position effect, layout difference and weak margin. The shuffled arm has no matched layout pairs, so its layout difference has no within-case interpretation.

`format_diagnostics(margins, correct, greedy)` expects raw A-minus-B logits of shape `[cases, layouts, 2]`, original gold indices `[cases]` and greedy output indices `[cases, layouts, 2]` using 0 for A, 1 for B and 2 for any other token. It partitions first-token failures by whether evidence is weak or reversed in any view, an order effect or tie can overwhelm it, or another token wins. `two_read` is a separate forced-choice diagnostic. The training benchmark uses first tokens. The export decision uses complete answers.

The workflow automates data rendering, margin measurement, supervised adaptation and verification within a given task. It does not infer arbitrary valid paraphrases, tune the verifier or train across tasks. See [the earlier three-loop experiment](RECURSIVE.md) for learning a strategy from other skills.
