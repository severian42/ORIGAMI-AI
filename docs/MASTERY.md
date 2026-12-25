# Receiver-Guided Relational Mastery · Evolve 3.4

**Can the model use a relationship in both directions? Can it combine the pieces on its own?** A “yes” to the first question can hide a “no” to the second. A receiver is the part of the system that turns evidence into the answer your application consumes. You can test the model's decoder, a separate readout or a solver. Track which one answered.

[Evidence and limits](MASTERY_RESULTS.md) · [Run the demo](../examples/mastery/demo.py) · [Reproduce the research](../examples/mastery/README.md) · [Integration tests](../tests/test_mastery.py)

## The two-minute experiment

From a matching source checkout, install with `python -m pip install .` and run `python examples/mastery/demo.py`. A simulated instrument reports nine anonymous direction symbols. You know which readings cancel. You don't know what two readings together mean.

~~~text
Before review None 48 possible maps
a c -> a   maps left 8
a g -> t   maps left 2
a k -> c   maps left 1
New path ['g', 'g', 'c', 't'] -> n
~~~

The demo contains an independent answer function. The planner sees only its responses. Changing the answer function can change which question comes next. This example exercises the external solver and uses no language model.

## Teach a reversible distinction to a local model

[Build a complete lesson from StepGame](../examples/mastery/README.md#use-the-normal-evolve-workflow) or bring your own checked pairs.

Suppose `left` and `right` describe what part A looks like from B and what B looks like from A. Record a checked prompt and its reversed version under one `pair` ID. Use independent tests and examples of skills that must survive training. The [lesson format](LESSONS.md) covers all required panels.

~~~python
from origami import RSI

lesson = RSI.from_json("my-reversible-lesson.json").lesson()
task = RSI.mastery(lesson, weight=1.0)
result = task.run(
    model_path, backend="mlx", out="attempt-01", records=True
)
for step in result["report"]["rounds"]:
    print(step["mastery"]["teaching"], step["mastery"]["next"])
    print(step["promoted"], step["reasons"])
print(result["accepted"])
print(task.verify_run("attempt-01")["integrity"])
~~~

Use `backend="hf"` for PyTorch. Install the `apple` or `evolve` extra respectively. The CLI equivalent for the objective is `origami rsi run my-reversible-lesson.json --model MODEL --out attempt-02 --mode supervised --rehearsal paired --receiver-weight 1 --records`. Keep projection and preservation settings in the lesson when comparing recipes. The Python factory defaults to step projection unless round projection is on, and to preserving earlier target hits. Explicit lesson settings take priority.

- Use consistent reverse labels and distinct initial answer tokens. The same answer must always have the same reverse and first token. The supervised lesson path requires different answers within a pair, up to 128 distinct labels. Use the lower-level loss for self-reversing labels such as “overlap”.
- `RSI.mastery` switches to paired supervised rehearsal. Supply verified teaching rows. Discovery, simultaneous curriculum or format objectives, selective routing and other pair penalties are incompatible with this option. For a matched control, use the same settings with `receiver_weight=0` in the original lesson.
- Training adds a first-token term to full completion training and protected rehearsal. Measure exact stopped answers on the taught rows and validation prompts. `action` is a one-round diagnosis. Fewer than 95% complete teaching pairs suggests `rehearse`. Otherwise a fully paired validation panel with at least 75% complete pairs suggests `compose_new`, and weaker evidence suggests `compose_known`. `next` always says `preserve` for a rejected round. Export still requires the ordinary final audit. A validation panel measures novel formats only if you supply them.
- `verify_run` audits the saved decision and held-out records. Validation of teaching summaries checks counts and action consistency. It does not rerun model inference or authenticate the teacher. Keep private evidence local.

## What changes in the gradient?

Let `f` and `b` be class logits from the two prompts. Use a known involution `I` to put the reverse classes in the forward order. For the forward answer `y`, compute

~~~text
a[k] = f[k]    − f[y]
c[k] = b[I(k)] − b[I(y)]
loss = log sum_k exp(max(a[k], c[k]))
~~~

For every competitor, the maximum dominates both directional margins. Exponential, summation and log preserve this ordering. The loss therefore bounds each directional cross-entropy, including their maximum, **within the declared label set**. Equality holds if all the worse margins are on one side. If one prompt confuses north with east and the other confuses it with west, both errors can contribute gradients in one update. This inequality makes no promise about held-out accuracy, unrelated vocabulary or forgotten skills.

`reciprocal_loss(scores, targets, inverse, backend="hf")` also runs on MLX with `backend="mlx"`. Pass floating scores shaped `[pairs, 2, classes]`, integer forward targets shaped `[pairs]` and a permutation of integer indices that reverses itself. Keep targets and scores on the same device.

## Pool the views with any trainer

Use two genuine predictions of the same situation, with the roles reversed. Supply the same fixed class order to both prompts.

~~~python
from origami.evolve import reciprocal_readout

# Class order is left, center, right. Each row holds two direction scores.
r = reciprocal_readout([[[3., 0., 1.], [1., 0., 4.]]], [2, 1, 0])
print(r["classes"].tolist())       # [[0, 2]]
print(r["agree"].tolist())         # [True]
print(r["weak_margin"].tolist())   # [2.0]
~~~

This NumPy receiver adds forward logits and inverse-aligned reverse logits. A tie returns two -1s. The margin is the smaller of the two original margins on the chosen answer. A nonpositive value flags a tie or disagreement on at least one prompt. This is a diagnostic, not a probability. Pooling can double single-answer inference work. Avoid it when swapping roles also changes the facts or the task.

## Choose what to rehearse

For a custom training loop, import `MasterySchedule` from `origami.evolve`. Initialize with one integer difficulty stage per pair. The first `sweep()` returns shuffled indices. At the end of a sweep, score **every** training pair in both directions. For each answer, subtract the largest competing logit from its correct logit. Supply those margins in the original order to `sweep(margins)`.

The first stage below 95% complete correctness sets the review frontier. Up to one quarter of the next sweep goes to mistakes at or below it. Priority is the softplus of the negative weaker margin divided by one plus past exposures. The rest favors least-used groups. Each sweep has the original length, a group occurs at most twice and ties in the measured scores count as failures. Inspect `receipt` and `uses`. Charge these measurements to your budget. This scheduler is separate from the standard paired sampler in `RSI.mastery`.

## Pay for observations only when they can change an answer

~~~python
from origami.evolve import MasteryGate, RelationSpace

inverse = dict(a="i", i="a", k="n", n="k", c="g", g="c", t="e", e="t", w="w")
session = RelationSpace.compass(inverse).session()
print(session.alternatives(["a", "c"]))   # One witness ID per possible answer
gate = MasteryGate()
# history comes from your loop. verify(path) must return a checked symbol or None.
decision = gate.advance(history, session, verify, budget=3, novel=True,
                        protected_losses=lost_count)
if decision["action"] == "ready":
    print(session.compose(["g", "g", "c", "t"]))
~~~

Each chronological history row has `train` and `dev` dictionaries with `n` pairs, `pairs` jointly correct and `correct` individual hits. Supply `dev["weak"]` as mean worse-side cross-entropy. The gate requires two consecutive qualifying checkpoints by default. `observe` scores the latest window. `select` returns a zero-based index and decision, preferring the higher gate, development pair rate, individual hits, teaching pairs, then lower weak loss and the earliest tie. Restore the selected weights and truncate history to that checkpoint before using `advance`. Caller-supplied protected losses block further review. The gate is a review policy, never a deployment authorization.

A session can also run independently. `ask()` picks a separating question. `observe(path, answer)` narrows the possibilities. `teach(verify, budget=3, policy="greedy")` automates that exchange. A deferral consumes one review. A contradiction blocks future answers. `compose` returns `None` when unresolved. `compile` requires one surviving encoding and supports right-padded integer paths with `-1` in `code.names` order. The sum is quantized once, at the end.

**Scope.** Supply candidate maps for a complete signed grid of dimension 1–3, up to 512 maps, or use the specialized nine-symbol constructor. Arbitrary languages, rotations by unknown continuous angles and noncommutative actions require different models. The bounded minimax search handles at most 64 maps and 64 probes, eight levels and 20,000 search states. Use greedy for larger sets. Limit a session to 512 observations and individual paths to 256 steps. With custom targets, agreement can hold on those targets while other questions remain undecided. No consistency check can guarantee a fallible verifier picked the right world.
