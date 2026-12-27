# Evolve 7.9 · Relational Credit Assignment

**Which change actually fixes the failure?** A model can choose the wrong relationship, read the right one badly, have no approved skill for it or decline a valid answer. Changing all four components makes the cause hard to see. The new tools measure what a change fixes, predict a small repair on the next failure and put a verifier between experimentation and use.

[Offline example](../examples/credit79/README.md) · [Measured results and limitations](EVOLVE79_RESULTS.md) · [Source](../src/origami/evolve/credit79.py)

## Diagnose an observed failure

```python
from origami import repair_credit

credit = repair_credit(
    ("selector", "readout"),
    [False, False, False, True],
)
assert credit.status == "joint"
assert credit.necessary == ("selector", "readout")
```

Choose one to five bounded interventions. Each position in the outcome list is a bit mask. Zero means replay the original configuration. Bit j applies the j-th change. The four values above represent the original, selector alone, readout alone and both. Use literal Boolean judgments from a trusted check on the same example. Include the intended operation, relationship and value if a lucky answer could mask the wrong cause.

| `RepairCredit` field | Interpretation |
|---|---|
| `status` | preserve, single, joint, ambiguous, unresolved or incomplete |
| `alternatives` | All inclusion-minimal sufficient sets, potentially several |
| `necessary` | Changes common to all sufficient sets, empty when unresolved |
| `reversals` | Successful configurations that fail when one further component changes |

For a finite list of interventions let V(S) indicate verified success with exactly S active. A minimal repair satisfies V(S) = 1 and V(T) = 0 for **every** proper subset T. Inspecting only one-step removals is insufficient when an additional change can undo a prior success. Every sufficient set in this finite family contains a minimal one. The intersection of those minimal sets therefore gives precisely the components that all available successful repairs need. This is relative to the candidate menu, fixed context, verifier and snapshot. It cannot recover a unique cause inside the model.

When any entry is `None`, the function reports incomplete. Mark unsupported trials unknown. An actual trial with a missing authorized skill and no valid answer may count as a measured failure. Reset state between interventions. Include updated prompts, guard effects and costs. Check the factored replay against actual joint calls if reusing measurements. Do not assume additivity.

## Learn a policy

```python
from origami import CreditPolicy

def learn(components, fields, receiver_id, teaching, development, holdout):
    policy = CreditPolicy(components, features=fields, receiver=receiver_id)
    x, y, families = teaching
    tuning = policy.fit(x, y, groups=families, checks=development)
    check_x, check_y = holdout
    audit = policy.audit(check_x, check_y)
    return policy, tuning, audit
```

Use a numeric matrix of diagnostics collected **before** choosing the change. Give the columns names and pin their order. Examples include selector agreement, requested skill availability and disagreement between existing probes. Hide the test answer, the effect of each repair and the success verdict from those features. Supply one complete verified Boolean table per training row. Split by independent units such as customer and wording family. `checks` is a triple of development diagnostics, tables and group IDs. The library checks training and development group IDs for collisions. Callers own the grouping and separation of the final audit. Supply at least 16 teaching rows. Batches are limited to 65,536 rows and 256 features.

The default model fits 24 small extremely randomized trees of depth at most eight on two tasks, predicting each change set's verified outcome and whether that set is minimal. Development selects the weight of minimality and a preference for no change, penalizing each loss four times as much as rewarding a gain. `structured=False` duplicates the success targets, keeping the same tree budget without teaching minimality. Per-component costs default to 0.015 score units. These are relative preferences, not seconds or probabilities. Install the `demo` extra to fit. No scikit-learn runtime is needed for a saved policy.

`policy.predict(traces)` returns integer masks. `policy.subset(int(mask))` gives the change names. `singles=True` restricts proposals to at most one change. Inspect `policy.audit` on held-out verified profiles. It accepts only positive net learning with zero observed losses. It cannot promise future preservation. A failed policy is still available for laboratory inspection. Neither fitting nor saving promotes it to a service.

## Execute one verified repair

Train the failure-only policy on **confirmed failures**, including cases with no solution. A separate unchecked controller would need data about previous successes too. Keep their identities distinct in your deployment registry.

```python
def try_one(policy, diagnostics, sandbox, check):
    return policy.repair(
        diagnostics,
        attempt=lambda changes: sandbox.replay_from_original(changes),
        verify=check,
    )
```

Your application implements the two callbacks. The policy computes a proposal without labels. The empty tuple requests a baseline attempt. Reuse a cached original answer if it belongs to this exact snapshot and request. The checker should return literal `True`, `False` or `None`. Only a confirmed failure permits a single proposed retry. A verified original is preserved. An unknown outcome, no proposal or unverified replacement produces `investigate` and no answer. Callback errors propagate. No callback should mutate a production object or perform an irreversible action. The library cannot undo arbitrary callback side effects.

`policy.save(path)` writes a numeric JSON snapshot once and returns its digest. To restore, recreate the policy with matching receiver, names, features and costs, then call `policy.load(path, sha256=trusted_digest)`. Pin the model, tokenizer, skill registry, authorization scope and measurement schema in the receiver ID. Obtain trusted digests outside the candidate folder. A saved predictor and a verified new skill are different assets.

## Deployment limits

- Require task and identity permission **before computing the trace**. A verifier can reject an answer after a read. It cannot retract access to sensitive data.
- An optional semantic veto may be experimentally disabled inside a permitted sandbox. Never include authorization, version checks, protected skill tests or independent verification as bypassable actions.
- Revalidate any durable edit on disjoint examples, including all protected tasks and newly affected operations. Roll back the entire candidate on failure. One successful repair confers no permission to rewrite a model.
- The example fits a small external policy using neural diagnostics. No training of the decoder to perform introspection is implied. The new skill fits are separate reversible weight updates to frozen decoders.
