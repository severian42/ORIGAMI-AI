# Adaptive relational rehearsal

A small collection of successful retries can distort the next training round. Suppose three draws come from just one verified retry. With replacement, the same example fills all three slots. If every retry says “right,” drawing distinct prompts can still reinforce “right” at the expense of “left.”

In Evolve 1.9, a verified discovery can earn its place by arriving with its opposite. A prompt that has no verified partner can stay in the archive while teaching examples fill the batch. No answer is fabricated to complete a pair.

## Start with a controlled run

Install with `python -m pip install "origami-local[evolve]"`. Use a dense local decoder, or add `--download` and substitute `smollm2-135m`. These flags work with the bundled incident task.

~~~sh
origami evolve run --model ./model --rehearsal adaptive --project --out practice --predictions
origami evolve run --model ./model --rehearsal uniform --project --out control --predictions
~~~

Read each `index.html` locally. In **From attempts to a new skill**, choose a round. Compare lesson rows, practice rows, eligible pairs and peak uses of one practice prompt. Look for a branch that improves both sides together. Under **Force adapter on**, inspect how many old answers were saved by bypassing the adapter. Exit 2 means the audit blocked export. A report can exist without a deployable skill. The optional predictions file contains private text.

For the Python API, see the [runnable example](../examples/generative/rehearsal.py). From a checkout you can read a report with just the base package.

~~~sh
python examples/generative/rehearsal.py --report practice/report.json
~~~

## Bring your own contrast

Give each pair of teaching examples the same `pair` string. Both answers must be distinct and diverge in token space. Use an even batch of at least four. Supply paired discovery prompts in a [lesson](LESSONS.md), or pass `discovery_pairs` alongside `questions` to `Evolve.fit` and `preflight`. Each ID appears twice. Provide your own trusted verifier. Group IDs describe which prompts to compare, without identifying a correct response. Give the practice set, calibration, training anchors, validation and final tests distinct prompts.

If IDs are absent, Evolve looks for an unambiguous one-token substitution seen with the same two answer strings in paired lessons. All remaining prompt tokens must match within the discovery pair. Conflicting rules, ambiguous partners, equal answers and missing endpoints are excluded. This heuristic can still associate unrelated prompts. Prefer explicit IDs, particularly for longer edits, variable answers and tokenization changes. An archive with no complete pairs reverts entirely to teaching examples in paired and adaptive mode. Check the report before attributing gains to recursive learning. With `candidates=0` the job is supervised.

| Rehearsal | What gets a practice slot |
| --- | --- |
| `legacy` (default) | Existing retry-weighted sampling with replacement. The `frontier` fraction applies only here. |
| `uniform` | Distinct verified rows drawn uniformly per batch. The practice rows may be unpaired. |
| `paired` | Complete verified pairs, preferring the least exposed. |
| `adaptive` | Complete pairs with coverage, weakness priority and a variable practice budget. |

The three new modes require paired teaching examples. They reserve at least half of an even batch for whole teaching pairs, cycling the lesson bank if necessary. Practice never repeats the same prompt within a batch. They keep protected anchor draws separate from task sampling. The existing `policy` setting controls the protection loss independently. The optional `counterfactual` loss applies to complete pairs only.

## What adapts

At the first divergent answer token, let the correct alternatives be u on prompt A and v on B. Using the same teacher-forced logits already computed for training, define

~~~text
a = logit(A,u) − logit(A,v)
b = logit(B,v) − logit(B,u)
weak margin = min(a,b) = (a+b)/2 − |a−b|/2
~~~

High average separation can hide one wrong direction. Among pairs with equal exposure, the sampler prefers higher sigmoid of the negative weak margin. A new pair starts at 0.5. It refreshes a pair's priority after observing it. This is a local training signal. A good margin on two tokens cannot ensure that a whole answer is correct.

Let L be the number of teaching pairs, A the number of complete practice pairs and B the number of task rows per batch. Each step credits the sampler with

~~~text
min(floor(B/4), A) × min(1, A/L) / (1 + pressure)
~~~

Take the integer part in pairs, carry the fraction forward and fill other slots with trusted pairs. Pressure starts at zero. After an update's forward pass, it becomes 75% previous pressure plus 25% of the square root of `paired_drift` on the current protected anchor pair. The drift measures changes from the frozen model in both the interaction and shared answer bias. No validation labels enter this calculation. The pressure, priorities and counters reset each round. Verified discoveries persist. This is a heuristic for exposure and interference. It does not estimate a causal gain per example.

## Keep the size constraint separate

`--project` or `EvolveConfig(project=True)` is independent of rehearsal and off by default. At the end of each training round, measure the actual relative Frobenius norm of the effective LoRA update across the selected projections. If it exceeds the configured limit, scale every B factor by `0.99 × limit / measured_norm`, then measure again. A remains unchanged. Since the update is linear in B, this preserves the effective update direction. The report shows the proposed and evaluated sizes. Only the evaluated candidate enters validation. Norm, drift, paired consistency, protected-answer and export gates still apply. No per-step bound is implied.

For a different optimizer trajectory, use `--step-projection` or `EvolveConfig(step_projection=True)` **instead of** `--project`. After each AdamW step, measure the same effective norm, contract only when needed and recheck the bound. Keep the optimizer moments within the round. A later gradient now sees the constrained model. This adds matrix operations and device synchronization at every step. Workbench reports the peak proposal before contraction, the contraction count and the evaluated norm. Limits on the matrix norm cannot guarantee correct answers. All validation and export checks still run.

~~~sh
origami evolve run --model ./model --rehearsal adaptive --step-projection --out bounded
~~~

Start with the lesson’s original learning rate. For a controlled comparison, override it with `--lr` in **both** conditions. Use validation alone to choose settings. Reserve an unseen audit for that choice. Repeatedly choosing winners based on audit results turns the audit into development data.

## What the controls showed

On a synthetic two-direction cue task, the existing retry sampler failed six search runs. With adaptive rehearsal and end-of-round projection all six passed. Uniform sampling with end-of-round projection also passed all six. The six runs crossed three adapter seeds with two protection policies on one base. On 12 independently initialized cue models, one adaptive run passed with the same round constraint. Most kept the base model. This supports a fix for concentrated rehearsal on a specific checkpoint. It does not establish general superiority over simpler controls.

After development on those models we tested 12 **different** initializations, with 72 optimizer steps per arm. At a fixed learning rate of 0.004 for this small decoder, adaptive rehearsal with per-step projection passed 9/12 exports and scored 82.3% on 360 separate cue prompts per model. End-of-round projection passed 2/12 and scored 57.6%. Blocked models kept their original behavior in both scores. No previously correct answers were lost on two separate protected skills, but 14 previously correct target cues broke. Uniform search with the same step control scored 77.8%, fixed pairs 78.1% and lessons alone 76.7%. Search had additional costs. The clearest result is the timing of the norm constraint. A universal advantage from the adaptive sampler remains unproven. Do not copy this learning rate to a different model without validation.

In a separate smoke test on the bundled synthetic alert lesson with SmolLM2-135M, both adaptive and uniform sampling with projection scored 128/128 and kept all 114 previously correct answers. Forcing either adapter on lost 15. Use these as engineering checks. Prefer the simpler control when it ties. On a new application, include lessons alone and the original model, keep evaluation separate and count search time as well as optimizer steps.
