# Evolve 7.2 · Relational Concept Grounding

[Try the local example](../examples/grounding72/README.md) · [Read the evidence and failure cases](EVOLVE72_RESULTS.md) · [How to teach the underlying operator](EVOLVE71.md)

**When would you trust a change to a model's answer?** Imagine an agent checking delivery complaints. A correct judgment depends on both the service requested and the delivery that occurred. A repair might work because the agent understood “collect in store” better, because it interpreted “picked up” better, or because the description of a successful delivery was ambiguous.

`ConceptGrounder` tests these possibilities against verified examples. It learns small, task-specific maps over a frozen local model, tries an intervention in the model's attention and reads back the output. Each request can bypass the intervention. An answer that survives a rewrite can still hide a conceptual mistake. With two aligned restatements the controller also requires the input concepts and **each** outcome concept to stay consistent.

## What the developer supplies

1. Open a [LatentComposer](EVOLVE70.md), teach the three skills, fit a [RelationalOperator](EVOLVE71.md) and run `composer.calibrate()`. Choose a task with two input roles and 2–8 possible outputs. Answer keys must be distinct, round-tripping single tokens. The descriptions attached to those keys can be sentences.
2. For each role, group descriptions that an independent source has established are interchangeable **for this task**. A refund and a reversal might belong together for a sentiment classifier and apart for a ledger. Provide at least two texts per group, 2–64 groups per role, at most 512 descriptions per role. Supply 4–4,096 verified text triples linking the groups. Each left and right group needs at least two distinct partners. Every outcome needs support. A pair cannot have two different outcomes.
3. Keep unrelated skills outside this receiver. Provide disjoint development, confirmation and protection cases with independently checked answers. The library cannot determine whether a label was trustworthy or whether the original model saw a prompt during pretraining.

~~~python
from origami import ConceptGrounder

# op is your fitted RelationalOperator. The caller owns the evidence.
review = ConceptGrounder(op)
summary = review.fit(
    request_groups, event_groups, outcome_groups, verified_triples,
    equivalent=equivalent,  # (role, representative, text) -> bool
    verify=check_triple,     # (left, right, outcome_text) -> bool
)
trace = review.inspect(request, event, descriptions)
print(trace["original"], trace["proposal"], trace["diagnosis"])
print(trace["concepts"], trace["evidence"])

gate = review.calibrate(development, confirmation, protected, verify=check_case)
print(gate)
decision = review.decide(request, event, descriptions)
print(decision["action"], decision["answer"])
review.disable()
~~~

The [working shipping script](../examples/grounding72/demo.py) supplies every input. `equivalent` receives `left`, `right` or `outcome` and checks each member against its group's first item. `check_case(left, right, descriptions, expected_token)` checks the primary case and every supplied restatement. All callbacks must return literal `True` for accepted observations. Keep verification separate from predictions. A second opinion from the same model cannot certify the answer.

### Two modes

- **One wording** uses rows `(left, right, descriptions, correct_key)`. Development chooses a strict support cutoff at least 0.90 and above every observed wrong change. These scores measure agreement and concentration, not calibrated correctness. The single-input experiment failed the general preservation target.
- **Corroborated** adds a fifth field `[(left2, right2, descriptions2), (left3, right3, descriptions3)]`. Pass that same shape as `witnesses=` to `inspect` or `decide`. Descriptions must use the same keys and correspond to the same alternatives. Require distinct language and independent evidence that roles and meanings are aligned. Mispaired restatements can be harmful. The rule requires a common supported proposal **and** identical unique winning concept indices in every role over all three views. It uses a binary agreement gate. It never requests or fabricates the two extra descriptions itself.

Use 3–512 distinct primary questions per verification split. Keep even the answer wording separate across splits and separate from teaching. Different questions within a split can reuse a roster. Repeated normalized or token-equivalent descriptions within one observation fail closed. Submission order fixes the receiver layout. The controller requires at least three changes, all correct, on development and again on independent confirmation. The protection set must contain a previously correct answer. Any incorrect change there vetoes activation. A calibrated gate is an empirical permission for that exact layout, evidence mode and layer selection. Test it again on a final unused set before relying on it.

`decide(..., protect=True)`, disabled gates and scope mismatches use the original operator. An abstaining original may return `None`. For active reviews `trace` is the proposed native readout and `initial` the original one. For bypasses `trace` comes from the original operator. `disable()` immediately revokes permission. Recalibration starts disabled. A successful refit also disables permission. Changed skills or operator weights invalidate the binding. Fit and audit again after reopening a model. There is no implicit disk cache of private prompts or approval.

## What is measured and changed

| Stage | Operation | Limit |
|---|---|---|
| Measurement | Read three frozen feature depths and existing projected skill coordinates. Compare with verified groups using centered cosine, ridge and latent similarity. | The groups are supplied. They can conflate distinct meanings. |
| Inverse reconstruction | Fit bounded corrections to group centroids using verified responses in different contexts. | Verified links constrain observable directions only. |
| Synthesis | Mix corrected prototypes by soft group weights and apply the original continuous operator to construct an outcome. | No change to language-model or 7.1 operator weights. |
| Receiver | Temporarily write the predicted query and description keys to calibrated attention sites. Read the vocabulary winner and restore hooks. | The decoder selects a label from a bounded task. This does not audit free-form reasoning. |
| Verification | Test 16 direct variants, compare the native proposal with simpler predictors, check supplied restatements and apply permission. | The counterfactuals are direct scores. Only original and full proposal use native reads. |

For one left group let `a` denote its measured centroid. For each verified partner `z`, the separately affine 7.1 operator satisfies `F(x,z) = J_z x + c_z`. Compute `c_z = F(0,z)` and column `i` of `J_z` by subtracting `c_z` from `F(e_i,z)`. Stack those matrices as `A` and corresponding target centroids minus offsets as `b`. Compute

~~~text
λ = max(1e-8, 0.04 trace(AᵀA))
δ = solve(AᵀA + λI, Aᵀ(b − Aa))
a' = a + δ / max(1, ‖δ‖ / 0.65)
~~~

The ridge step has no component in the null space of `A`. Radial clipping preserves that fact. Alternate left and right for three passes with fixed original anchors. Each pass is conditional on current partners. There is no claim of global optimality or monotone joint loss. Aligned operators with absolute differences are excluded. The mixed scores use 0.76 ridge, 0.14 centered cosine and 0.10 projected cosine before a softmax with multiplier 15. Conventional neighborhood completion uses co-observed partner responses, independently of that inverse solve.

### Reading a diagnosis

`counterfactuals[mask]` gives candidate cosines in `names` order. Add 1 for grounded outcome descriptions, 2 for replacing the left representation, 4 for the right, 8 for applying the learned inverse correction. Mask 0 is the original direct geometry and 15 is the full proposal. The reported paths are inclusion-minimal sets that reach the proposed token. For example, two separate paths mean either change was sufficient under this probe. A receiver-only path means the original direct ranking already preferred that token. These observations cannot uniquely locate the original cause. A trusted operator restore in the fault test is an external intervention.

### Cost and deployment

An authorized request evaluates two native routes and six source descriptions for a four-way decision, or eighteen source descriptions in corroborated mode. Only the primary description set goes through both native routes. The direct variants reuse those features. Budget for verification calls, additional descriptions, two model reads, and fitting before activation. Use a separate private directory for any output traces. They may contain sensitive data. Start with `inspect`. Preserve when authorization fails. Keep a simple baseline with the same evidence.
