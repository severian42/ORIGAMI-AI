# Learn how a verified example should change the next answer

A meeting moved from **09 / 14** to **09 / 15** in two offices. Another call used to start at **11 / 16**. Should it become **11 / 17** or **10 / 16**? The first example holds the first clock fixed. Change the example to **08 / 14** and the second choice becomes correct. Swap the choices and the decision should reverse again.

If the recurrence rule is available, read it. A direct equality check solves this particular structured example. The point of this experiment is to learn which comparisons matter from examples, check whether the model can use that signal and measure the harm from applying it to the wrong question.

## Try it locally

The [example](../examples/relational_transform.py) runs on artificial vectors with a known two-output receiver. It fits the operation, tries previously unseen values and checks that an unrelated state is untouched.

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/relational_transform.py
~~~

Use [lesson discovery](LESSON_DISCOVERY.md) or another independent source to verify training outcomes first. Keep both the training data and any fitted activations private.

## Use a real model

This opt-in class works at the activation level. Your code selects the model, layer and field positions. Each training row needs a binary target and the same ordered set of fields. Keep both answer orders and the opposing demonstrations together during splitting.

~~~python
from origami.evolve import RelationalTransform

op = RelationalTransform.fit(
    early_fields, decision_states, binary_answers, margin_gradients,
    protected=other_decision_states,
)
preference, relevance = op.scores(fresh_fields, fresh_states)
edited = op.apply(fresh_fields, fresh_states, dose=validated_dose)
~~~

* Capture early field activations with shape `[n, slots, d]` and later decision-token activations with shape `[n, h]`. Use between 2 and 16 ordered slots. Validate the layout before calling the adapter.
* Differentiate the model's first candidate logit minus its second, through the remaining layers, with respect to each decision state. Pass those per-example gradients as an `[n, h]` array. The first candidate is class 0. Include both labels. Fit the scope control on protected states `[m, h]` from competing tasks. Include examples that look similar but require a different decision. Keep `n + m` at most 2,048. The fit uses NumPy and a dense solve.
* At inference, supply only fresh fields and states. A positive preference favors class 0. Relevance is a signed score for applying this change. Neither is a probability. Replace only the decision position in a copy of the hidden tensor, cast to the model dtype and run the remaining blocks and normal output head. For native MLX arrays call `apply_mlx` instead of `apply`. The outputs are float32 on MLX and float64 on NumPy. Recompute with the original state to check rollback.
* Keep the original path for missing fields, unsupported layouts, ambiguous evidence or failed validation. The internal threshold does not know whether your column order is correct. Do not install an unverified transformation as a default.

## What is learned?

Center and normalize the field vectors. Compute all distinct pairwise cosines and subtract their training means to get a vector e. A ridge fit learns a linear term and interactions between comparisons. Its binary preference is eᵀw + eᵀQe. Setting `order=1` removes Q. A separate linear fit estimates the scope from decision states. The normalized mean of unit margin gradients gives one shared direction into the receiver.

The update is zero unless the scope score exceeds `threshold` (default 0) and absolute preference exceeds `minimum` (default 0.1). Otherwise the displacement along that direction is the current state norm times `dose` times the preference clipped to [-1, 1]. With `fixed=True`, only the sign of a passing preference controls the shift. The maximum relative change is 0.25 before native rounding. That bound limits displacement. It gives no guarantee about the answer.

Start with zero, test both signs and choose the smallest useful dose on practice and development cases. A larger step can reverse a correct answer. Track the model's actual output and every previously correct answer separately. Check held-out cases and full-vocabulary output, even if preference scores look perfect. Freeze the base, field order, tokenizer, layer positions, adapter and thresholds together. Removing the adapter removes its learned parameters.

[Regression tests](../tests/test_relational_transform.py) cover the interaction, unseen coordinates, sign conventions, abstention, numerical bounds and MLX agreement.

## What the model checks showed

A local MLX study used two frozen models and a learned residual adapter. It read ten numeric tokens in order after the first block, updated the decision token before the last two blocks, then compared the original A and B logits. The practice labels came from verified calendar changes. Each case required both governing rules in both option orders. A hit on three of four counted as failure.

The initial development-selected scaling passed all 12 development cases but mastered only 55 of 94 practice cases on LFM3 and 54 on SmolLM3. An additional calibration using practice and development selected a fixed dose of 0.075 and 0.05 respectively. These doses belong to those specific model, layer and task combinations.

| Complete cases with fixed dose | LFM3 | SmolLM3 |
|---|---:|---:|
| Verified practice | 94/94 | 94/94 |
| Calendar transfer | 25/25 | 25/25 |
| Links between report rows | 94/96 | 20/96 |
| Same reports with the example moved | 3/96 | 0/96 |
| Both “same field” and “other field” on additional pages | 0/48 | 0/48 |

These are custom questions over calendar rules and real table cells. They do not measure official benchmark performance. The adapter was external to the base weights. The base alone and an attempt to transfer the skill into ordinary LoRA solved zero complete cases on both main transfer sets. Substituting token identity for early activations matched or exceeded the scores in the original field order. There is no evidence here that contextual geometry was necessary. Unrestricted first-token generation also failed the four-way criterion on both main transfer sets.

The ordinary science and report checks all fell outside the numeric input contract, so the transform left them alone. On the closer one-word challenge, changing “same” to “other” cost LFM3 95 and SmolLM3 88 previously correct answers. **Keep this opt-in.** Use explicit domain constraints and counterexamples before trusting a transformation. A good average or a correct internal preference alone cannot authorize deployment.

A follow-up check ranked the learned products of comparisons. Both adapters put the same eight products at the top. They link the field preserved in the demonstration with the corresponding match in each candidate. Removing them reduced calendar mastery from 25 to 1 case for each model. Removing the next eight left both at 25. This intervention explains the fitted adapter's behavior on this panel. It does not establish that a pretrained network already used that circuit.
