# Teach the model when a relationship applies

A report used to link **(24, 77)** to **(24, 78)**. The first column matched. The new export turns **(11, 93)** into **(93, 11)**, so the first column moved to the right.

For a new record **(32, 65)**, the options are **A (32, 61)** and **B (28, 65)**.

| Request | What the receiver needs to do | Expected result |
|---|---|---|
| Keep the original position | Apply the old match | A |
| Use the other position | Invert the choice | B |
| Track the original key through the export | Combine the match with the column movement | B |
| Track the other key through the export | Invert the combined comparison | A |
| Choose the larger first number | Leave this decision to the existing model | No edit |

Several requests happen to agree. A single correct answer tells you very little about which rule the model used. Switch the old match, exchange the columns and reverse the answer order independently. All eight answers together expose the difference.

## Try the offline example

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/relational_policy.py
~~~

The [example](../examples/relational_policy.py) uses artificial states. It learns three kinds of request and two contexts, then tries a combination absent from teaching. The package provides the effect learner, policy and bounded write. The caller provides independent verification, model-specific activation capture, the instruction boundaries and the candidate comparisons.

## Teach through consequences

For each practice instruction, obtain a row of binary answers to the same controlled counterfactual trials. Use an independent verifier such as a database query. Label 0 is the candidate favored by a positive signal. Each column of `trial_signs` is a proposed relation, with values +1 and -1 over the trials. For column movement the two proposed relations are the original preference and that preference times the orientation of the export.

~~~python
from origami.evolve import RelationalPolicy, response_codes

effects = response_codes(trial_signs, verified_answers)
policy = RelationalPolicy.fit(
    intent_vectors, context_vectors, trial_signs, verified_answers
)
~~~

* `trial_signs` has shape `[trials, channels]`. Supply 1–16 balanced, linearly independent channels over at most 4,096 trials.
* `verified_answers` has shape `[requests, trials]` with integer 0 or 1 labels. Supply at most 1,024 requests. Both vector arrays have one row per request. Use a stable encoder for each axis. Cache repeated clauses exactly.
* Row zero is an active reference. Vary the intent while retaining its context. Then vary the context while retaining its intent. Every clause must be connected to this reference. Additional cross-checks must agree. Hold back fully independent combinations to assess transfer.
* A positive code uses a one-based channel number. A negative code reverses it. Zero means the labels have zero measured correlation with all supplied channels on this balanced panel. A hidden interaction may still exist. Partial agreement or inconsistent evidence raises an error. Keep the original behavior if verification fails.

The fit learns two centered kernel ridge classifiers. One estimates a multiplier for the request. The other estimates the channel and its reference sign. Their product predicts the effect. This assumes that changing the instruction has a consistent meaning across contexts. Test that assumption with contradictory examples. If the operation changes meaning across domains, this factorization can fail.

## Use with a frozen model

~~~python
from origami.evolve import mapped_signals

# transform is a separately verified RelationalTransform.
preference, previous_scope = transform.scores(fields, decision_states)
signals = mapped_signals(preference, before_export, after_export)
plan = policy.decide(intents, contexts, signals, margin=validated_margin)
new_states = policy.apply(
    decision_states, transform.direction, plan, dose=validated_dose
)
~~~

Both export arrays have shape `[batch, 2, width]`. The cosine between the two before/after difference vectors gives the signed orientation. The first output is the clipped preference. The second multiplies it by that orientation. Identical correspondence values give zero mapped evidence. Use separate validation for malformed, missing or unsupported schemas. Use authoritative metadata directly when available.

This policy replaces the old scope decision in the experiment. The snippet deliberately reads the raw preference, so any required external permission or application restrictions must still be enforced by the caller. Each decision records its signed effect, write, margin and reason. A low class margin, a suppressed instruction or weak channel causes zero displacement. A margin is a score gap, not a calibrated probability.

Use `apply_mlx` for MLX decision states with a NumPy direction. Both backends return new states. Insert them at the same decision token and layer used during calibration, then run the remaining layers and the original output head. The largest allowed dose is 0.25 of the state norm before rounding. Start at zero. Keep the unedited path available and verify that rollback works. The public API does not train or modify the pretrained checkpoint.

[How to calibrate the underlying transformation](RELATIONAL_TRANSFORM.md) · [Regression tests](../tests/test_relational_policy.py)

## What has actually worked?

In a local study, each model encoded the request and layout instruction separately. Its existing matching transformation stayed frozen. A second signed signal measured whether two columns changed places. A new policy learned the sign and choice of channel from independently verified outcomes. The training examples included an inverse under fixed positions and a normal match after remapping. They excluded the combination of inverse and remapping.

The test used 32 distinct WikiSQL pages, eight previously unused wording sets, real cell values and constructed requests. All eight counterfactual versions of a request had to produce the correct next letter. LFM3 had an empty JSON answer field as a prefix. SmolLM3 used a plain reply. Both selected from their full vocabulary. These are one-token decisions on a custom test.

| Complete pages | LFM3 | SmolLM3 |
|---|---:|---:|
| Apply | 25/32 | 12/32 |
| Invert | 26/32 | 20/32 |
| Follow a column movement | 22/32 | 24/32 |
| Invert after column movement | 27/32 | 27/32 |
| All four on one page | 18/32 | 11/32 |

The models made zero changes on the 256 separate numerical comparison prompts per model. On active requests they lost 13 and 62 previously correct answers respectively. A word and character feature baseline with the same composition rule won on SmolLM3. A single classifier over joint instructions failed the unseen combination on both models. The policy is experimental. The learned behavior depends on the attached controller, a supplied pair of signals, and the ability to separate the clauses. Neither system met all transfer and preservation criteria.
