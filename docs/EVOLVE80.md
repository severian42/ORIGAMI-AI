# Evolve 8.0 · Autonomous Learning Diagnosis

**Which observation would change the repair?** [Credit assignment](EVOLVE79.md) asks what worked when we tried several changes in a controlled lab. Diagnosis learns how to spend a small evidence budget on the next failure. It can decide to skip a probe, inspect a different source depending on what it finds, or decline to propose a repair.

[Five-minute example](../examples/diagnosis80/README.md) · [Evidence and limitations](EVOLVE80_RESULTS.md) · [Implementation](../src/origami/evolve/diagnosis80.py)

## The question that mattered

Two test accounts asked Qwen the exact same question.

> Are the two locations equal in my session with the music tutor and tracked delivery settings?

Both original answers were deferrals. Both accounts genuinely had matching locations. For one account the normal pair of readings of the lesson setting agreed confidently. For the other it failed the consistency check. Keeping the first reading and changing the second account's lesson readout fixed both requests. Swapping those two repairs fixed neither. The controller saw a consistency code, never the saved locations or the expected answer.

The receiver here is the part of the application turning a particular model's readings into a decision. The useful observation depends on the repairs that receiver can actually execute. A signal with a lot of variability can be worthless if it never changes which repair succeeds.

## A complete local example

In this teaching fixture the historical checks switch between two recommendations depending on whether two records agree. Either record alone has zero predictive advantage. A planner looking two observations ahead can discover the interaction.

```python
from origami import DiagnosisPolicy

policy = DiagnosisPolicy(
    receiver="returns-v1",
    probes={"receipt": 1, "carrier": 1},
    repairs={"pickup": [], "refund": []},
    budget=2,
)
observed = [[0, 0], [0, 1], [1, 0], [1, 1]] * 2
verified = [[a != b, a == b] for a, b in observed]
policy.fit(
    ["return"] * 8, observed, verified,
    groups=[f"ticket{i}" for i in range(8)],
)
signals = {"receipt": 0, "carrier": 1}
out = policy.repair(
    "closed", context=lambda: "return",
    observe=signals.get,
    attempt=lambda name: name,
    verify=lambda answer: answer == "pickup",
    authorize=lambda stage, name: True,
)
assert out["action"] == "repair"
assert out["diagnosis"].probes == ("receipt", "carrier")
```

This toy checker has a known answer and the callbacks only produce suggestions. Never let a trial initiate a payment, modify a record or write to the deployed model. In an application, run the trial on an isolated snapshot, check the result independently, and discard the snapshot even on errors. Persistent updates must go through your normal acceptance tests.

## From a model to a policy

1. **Define failure.** Collect independently confirmed failures of one version of your receiver. Include failures where every intervention failed. Keep successful requests in separate retention checks. A checker can use a trusted record, executable contract or independent review. If it already gives you the answer directly, use that cheaper path.
2. **Build a small menu.** A probe could return evidence of agreement between two native readouts. Another could inspect a permissioned customer record. A repair could switch a reader or combine two available scores. Declare prerequisites, for example `repairs={"runner": [], "fusion": ["semantic", "lexical"]}`. Ensure the corresponding executor only reads the evidence it earned.
3. **Measure the response profile.** In the offline lab hold the request fixed and evaluate each allowed repair from the same state. Record one Boolean per repair, including relationship and value correctness when both matter. Probe and repair column order follows dictionary insertion order. The trainer needs complete rows. Unknown outcomes must never be treated as negative labels. Log exclusions and account for selection bias.
4. **Fit and validate.** Choose context bins from information already available at failure time. Give repeated variants of the same teaching example a shared group ID. Split related items together. Compare against the simplest safe retry, fixed observations and greedy acquisition. Explicitly measure verifier errors and total cost on fresh traffic.
5. **Serve in shadow first.** Scope the receiver ID to the exact model, scoring version, probe semantics and repair code. Check permission, budget and evidence freshness again at the actual data source. Record attempted and rejected repairs. Leave the approved path in place until a separate evaluation warrants promotion.

## What gets optimized

For each initial context and sequence of observed results, restrict historical profiles to matching rows. Let the stopping value be the largest observed success fraction among currently executable repairs minus `minimum`, floored at zero. Below the support threshold, defer. The adaptive planner compares stopping with each affordable observation.

```text
probe value = sum over outcomes (observed frequency × best child value)
              − price × probe cost
state value = max(stop value, best probe value)
```

The tree uses empirical conditional frequencies. Each **row** has equal weight. Distinct groups count toward support only. The planner assumes reusable, stable measurements. It optimizes the fitted table, with a depth limit of three. This provides no guarantee on future examples or changing observations. The greedy alternative considers only the immediate benefit. A fixed schedule always tries the specified probes when supported. Adaptive ties prefer stopping, then registration order. Repair ties follow registration order.

## API and limits

| Operation | Contract |
|---|---|
| `DiagnosisPolicy(receiver=..., probes=..., repairs=..., budget=2)` | 1–8 named observations with positive integer costs up to 100. 1–32 repairs with named prerequisites. Total diagnostic budget 0–100. A probe can appear once per path. |
| `fit(contexts, observations, success, groups=...)` | 1–65,536 rows. Up to 256 initial context IDs. Integer observation codes 0–31. Boolean success matrix. Default `price=0.01`, `min_groups=2`, `minimum=0`. Modes `adaptive`, `greedy`, `fixed` with an optional fixed schedule. Search stops with an error above 50,000 state visits. |
| `diagnose(context, observe=..., authorize=...)` | Low-level proposal only. Caller owns confirmation of failure and context access. Returns a frozen `Diagnosis` with repair name or `None`, ordered probes, amount spent, group support and reason. |
| `repair(original, context=..., observe=..., attempt=..., verify=..., authorize=...)` | Returns a dictionary with `action`, `answer` and `diagnosis`. A literal Python `True` preserves the original, a literal `False` opens diagnosis. Anything else defers. One candidate can be released only after a literal `True` check. On deferral the action is `investigate` and answer is `None`. |
| `save(path)` and `load(path, sha256=...)` | Save once. Keep the returned digest separately. Recreate the same receiver, ordered schema and budget, then call `load` on that instance. Maximum 8 MiB. The digest binds bytes, not the trustworthiness of the producer. |

The authorizer receives `(stage, name)`. Stages are `request`, `context`, `probe`, `repair` and `return`. The first two names are `None`. An explicit permission denial raises `PermissionError`. Unseen contexts, unseen outcomes, unavailable observations (`None`) and insufficient support trigger deferral. An unavailable attempted probe consumes its cost. Malformed codes and callback errors propagate. Use request-local state and fail closed. The library cannot sandbox arbitrary Python callbacks or enforce a cost an executor misreports.

**Budget boundary.** The policy charges observation slots. You must also log original inference, context preparation, computation inside each action, verifier cost, cache misses, failed probes and any refit. Keep terminal costs comparable or explicitly account for them in your application. The example measures terminal reads separately. A fixed observation cap alone does not equalize computation.

The external controller learns which **offered** observations to acquire. The experiment kept both pretrained networks frozen. It provides no autonomous verifier, new evidence generator, permission grant, deployment approval or proof of permanent learning inside the LLM.
