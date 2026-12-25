# Evolve 3.6 · Adaptive Receiver Engineering

Your support bot always picks queue A. Is it copying the wrong field, reading scores through a biased answer slot, or missing the skill? Before spending a fine-tuning budget, give it two versions of a question with a known relationship between their answers.

A **receiver** is the part of your system that turns model output into a decision. Here that includes the wording, allowed tokens and how two sets of scores are combined. A **calibration** can change any of these except the allowed token vocabulary. This is a reversible experiment for paired classification.

| Decision | What changes for the next prediction | Does the original model change? |
|---|---|---|
| Preserve | Keep each original decision | No |
| Calibrate | Use a different template or transform the paired scores | No |
| Train | Temporarily use a selected adapter, optionally with calibration | The adapter is removed after each call |

**An untrained final choice can still cost a training run.** Look at `updates_spent` as well as `choice.updates`. Choose `ReceiverPolicy(max_updates=0)` if a single gradient update is too expensive. See [how often we could actually skip training](RECEIVER36_RESULTS.md).

![How a paired readout removes a fixed answer-slot preference](art/receiver36.svg)

These invented scores come from the offline demo. Aligning identities before averaging cancels a fixed slot preference. This example uses standard two-view averaging. The real-data comparison also tests whether a learned correction adds anything.

## Try it locally

From a matching checkout, run the [known-answer demonstration](../examples/receiver36/demo.py) with the base install. Then pick one of the model commands. The [queue example](../examples/receiver36/local.py) creates its own artificial tickets. It needs a supported local checkpoint directory and the corresponding `apple` or `evolve` extra.

~~~sh
python examples/receiver36/demo.py
python examples/receiver36/local.py "$MODEL" --backend mlx
python examples/receiver36/local.py "$MODEL" --backend hf --device cpu
~~~

## Use your own problem

Create a row with a stable source ID, two prompts `x` and the forward label index `y`. Optionally add `alt` with two more prompts asking the same two questions in a different format. Use the same ordering everywhere. For example, change just the queue assignment to create a counterfactual.

~~~python
ticket = {
    "id": "support-41",
    "x": ["Case 41. Assigned queue A. Queue:", "Case 41. Assigned queue B. Queue:"],
    "alt": ["Case 41 goes to A. Route to", "Case 41 goes to B. Route to"],
    "y": 0,
}
~~~

`labels=[" A"," B"]` and `inverse=[1,0]` mean that changing the queue reverses the answer index. A different valid example is swapping the two answer options of one review. For a three-way spatial task, left and right may swap while center stays fixed. Use `inverse=[2,1,0]`. The inverse must undo itself. Avoid changing unrelated facts, using the original answer in a reasoning prompt, or manufacturing pairs that are ambiguous.

Start with disjoint `teach`, `dev` and `fresh` lists. Keep every version of one source in the same split. Use independent truth for both directions. `protected` is an optional separate list of checked, existing skills sharing this label vocabulary. Keep a second independent test of unrelated skills outside the experiment.

~~~python
from origami.evolve import Evolve, EvolveConfig, ReceiverPolicy

cfg = EvolveConfig(batch=4, rank=4, depth=2, candidates=0, tokens=6)
plan = ReceiverPolicy(max_updates=128, sufficient=0.90, min_gain=0.02)
with Evolve(model_directory, backend="mlx", config=cfg, max_weight_gb=8) as model:
    trial = model.engineer_receiver(
        train=teach, development=dev, protected=protected,
        labels=[" A", " B"], inverse=[1, 0],
        epochs=(1, 2, 4), policy=plan,
    )
    trial.verify()
    print(trial.explain())
    print(trial.report["choice"], trial.report["updates_spent"])
    print(trial.report["diagnostics"], trial.work)
    questions = [{"id": r["id"], trial.form: r[trial.form]} for r in fresh]
    result = trial.predict(questions)
    print(result["rows"][0], result["work"])
~~~

Use `backend="hf"` for Hugging Face models through PyTorch. No external service, generative judge or retriever is required. An output row contains the ID, two integer indices and two token strings. Ties yield `-1` and `None`. For a pooled decision, the two outputs follow from one aligned estimate. They do not constitute independent verification.

### Limits and cost

* Use a fresh `Evolve` session without auxiliary objectives, routing or projection settings. The session must remain open for `predict`. Keep calls serial. The trial restores the initial fold and work counters on success and exceptions. It keeps its own costs in `trial.work`. The base weights remain frozen.
* Use 2–64 distinct single-token labels. Include leading spaces deliberately. Check your tokenizer for unknown tokens. Train and development each need 2–512 source pairs. Optional protection and individual prediction calls support up to 512 each. Distinct IDs and normalized prompts are required. The library cannot detect all semantic duplicates. Only fresh prompts are accepted for prediction.
* The batch size counts individual prompts. Use an even batch. When training is enabled, use complete batches of pairs. With 64 teaching rows and batch 16, eight epochs cost 64 updates. Specify one to four increasing checkpoint epochs from 1 to 128. The requested final epoch must fit the cap. A zero cap disables trial training. The configured epochs replace ordinary `fit` round settings. Snapshot storage is limited to 512 MiB. Optimizer, model, logits, evidence and workspace memory are additional.
* Training uses ordinary paired cross-entropy with AdamW, gradient clipping, a cosine learning-rate schedule and a relative adapter norm limit. When two templates are provided, each training source alternates wording across passes. The controller evaluates both wordings at each checkpoint. The final call uses only the selected wording and asks both directions.
* A protected success requires both original prompts to be strictly correct. A trained checkpoint losing any such success is ineligible. A nonempty protection panel with no initial successes raises an error. These checks cover **unrouted** behavior. Do not apply a calibrated mapping to unrelated queries. It may change answers. Check retained skills with fresh inputs before considering deployment.
* There is no automatic export, background weight update, refit or serving approval. A trial is local to an open session. Ordinary [Evolve promotion requirements](RSI.md) still apply to deployable skills.

## How the choice is made

1. Measure original answers and alternative wordings. For each pair, align reverse scores with forward answer identities using the inverse permutation. Fit score transforms on the teaching rows only.
2. Compare receivers on development sources. Rank by correct individual answers, then correct complete pairs, then earlier checkpoint, template and method. A tie in token scores fails that item.
3. A proposed change must beat the incumbent by at least `min_gain` and by **more than one paired standard error**. For each source the credit is 0, 0.5 or 1. The standard error uses the sample standard deviation of per-source credit differences divided by the square root of the source count. This is a selection heuristic. It is not a confidence guarantee after searching many alternatives.
4. Keep the original if calibration fails that gate. When the chosen frozen option already reaches `sufficient`, training is never opened. Otherwise try the declared trajectory, charge every step, and make the strongest eligible trained option pass the same gate against the selected frozen behavior. `sufficient=None` requests the full comparison.
5. Read the selected checkpoint, the total budget spent and the evidence separately. A preserved decision may mean the model was already adequate, the evidence was weak, the budget was zero or the eligible candidates failed. `results` lists the development counts and protected losses for each candidate. `training_gate` is absent as a measurement when no trained option was eligible.

### What is being fit?

For each wording, the ordinary menu includes independent raw logits, averaging aligned logits, using just the forward or reverse direction to reconstruct both labels, subtracting the teaching mean per slot, and a joint ridge classifier on the two centered logit vectors. Averaging aligned logits is standard two-view ensembling.

There is a precise reason the two-letter example works. If both calls add the same slot bias vector `h` and `P` reverses the labels, aligned averaging adds `(h + P h) / 2`. With a two-label swap, both entries of that vector are equal. Adding one constant to both scores leaves their ranking unchanged. With three or more labels, the average can differ between permutation orbits. A bias toward a fixed center class survives a left/right swap. Question-dependent biases can survive as well. The [regression tests](../tests/test_receiver36.py) check the identity and a counterexample. This identity explains cancellation of a particular nuisance, with no guarantee that the remaining information is sufficient.

Let `a` and `b` be the two aligned logits with their class means removed. The extra ORIGAMI candidate keeps the shared estimate and fits a correction for what the views disagree about.

~~~text
p = softmax((a + b) / 2)
d = (softmax(a) − softmax(b)) / 2
features = concatenate(d, d × p, d × d)
target = one_hot(correct) − p
scores = p + standardized_features @ ridge_weights
~~~

Products are coordinatewise. Standardization uses teaching means and standard deviations with floor 0.01. Prediction clips standardized coordinates to ±6. The ridge penalty is 0.25 times the teaching count. Use scores for ranking only. They need not be probabilities. The [implementation](../src/origami/evolve/receiver.py) also includes a conventional nonlinear comparator using two probability vectors and their elementwise product. The correction is a candidate, never an assumption that every model needs it.

### Rule names

| `ReceiverPolicy(rule=...)` | Purpose |
|---|---|
| `adaptive` | Full menu with paired improvement gates |
| `conventional` | Empirical development leader without the residual candidate |
| `interaction` | Conventional selector with a product-feature ridge candidate |
| `no_residual` | Same gates as adaptive, ordinary menu only |
| `ungated` | Full menu, no paired improvement gate |
| `shifted` | Negative control, mispair reverse inputs only when fitting the residual |
| `preserve`, `pool`, `frozen` | Frozen references, fixed raw, fixed ensemble or gated calibration |
| `plain` | Original form and raw scoring with trained checkpoint selection and baseline fallback |

Use `sufficient=None` to compare selectors at equal training work. Include early stopping when measuring the cost of actual use.

## Supply your own logits

`ReceiverFrame(checkpoint, keys, targets, scores, protected, updates, parent)` binds a checkpoint to an ordered set of paired sources. Put teaching rows first. Scores have shape `[sources, wordings, 2, classes]`. Targets are forward integer labels. Provide zero updates and no parent for the reference. Use the same IDs, targets, guard names, class order and shapes throughout a run.

~~~python
report = plan.run(reference, calibration_size=len(teach), inverse=[1, 0], trials=stream)
choice = report["choice"]
predictions = plan.predict(
    report, new_scores, checkpoint=choice["checkpoint"], form=choice["form"]
)
~~~

`stream` is a lazy iterator of up to 16 linked checkpoints with strictly increasing cumulative update counts. The caller owns the actual training budget, snapshot identity and rollback in this low-level interface. Use a fresh iterator over recorded frames for `plan.verify(report, reference, trials=recorded)`. `new_scores` must be `[sources, 2, classes]` from the selected wording and checkpoint. IDs and replay detect accidental changes. They cannot authenticate a data source or prove a different optimizer did the declared work. Keep reports private.

[Run the experiments](../examples/receiver36/README.md) · [Evidence](RECEIVER36_RESULTS.md) · [Python signatures](SYMBOLS.md)
