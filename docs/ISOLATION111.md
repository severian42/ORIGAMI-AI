# Predictive interference isolation

**Next step** · After isolation and before qualification, optionally [discover which additional verdicts to buy](ACTIVE112.md). Reserve a new pool and a distinct final test.

**What if a useful update is too strong for just a few questions?** Evolve 11.1 can measure how much of a shared yes/no correction each question needs. It tries a single strength first. If two answers require incompatible settings, it can learn a different strength from the hidden state of each prompt.

[Results](ISOLATION111_RESULTS.md) · [Runnable example](../examples/isolation111/demo.py) · [Study protocol](../examples/isolation111/PLAN.md) · [NEXUS setup](NEXUS11.md)

## Run the smallest example

From the matching source archive in a virtual environment, run

~~~bash
python -m pip install origami-local==11.4.0
python examples/isolation111/demo.py
~~~

A toy device measures which integer is larger. A second sensor encodes the same relation with reversed polarity. The old decision rule handles that sensor, while the learned correction overwrites it. The demo makes this failure visible, isolates it and reloads an approved receiver. This is a controlled engineering check. Both real language models failed the independent gate.

## Use it after learning

Start with a [Nexus session](NEXUS11.md) that has registered a separate protection panel and learned at least one update. Save a private checkpoint before the experiment. Reserve three distinct sets of scenarios for teaching, calibrating and final qualification. Give the verifier both sides of each claim. Use groups that keep related variants together, even when they have different text.

~~~python
# model is an existing Nexus session. The application owns verify(prompt, answer).
repairs = [{
    "skill": "inventory", "group": "calibration-72", "role": "repair",
    "cases": [
        {"prompt": "Reorder below 7. Stock 6. Order?", "answer": "yes"},
        {"prompt": "Reorder below 7. Stock 7. Order?", "answer": "no"},
    ],
}]
receipt = model.isolate(repairs)
print(receipt["evidence"])
if receipt["decision"] == "isolate":
    print(model.explain("Reorder below 12. Stock 12. Order?"))
    audit = model.qualify(fresh_tests)
    if audit["passed"]:
        pin = model.save("receiver.json", serving=True)
    else:
        print(audit["reasons"])
        model.undo()
~~~

- Use an iterable of complete repair groups. Each needs two opposite binary answers and a unique group. The application must accept the given answer and reject its opposite. Reused prompts, reused groups and test rows are refused. Text normalization cannot detect paraphrase leakage.
- Provide at least four new **test** groups for every historical skill, repair skill and separate protection skill. Change the wording and roles. Include unrelated requests. Use a verifier independent of model confidence.
- An isolation pass consumes one remaining lesson on acceptance and two reads per new pair. All earlier check and protection observations are reused. Total calibration is capped at 256 pairs and 4,194,304 pair × width entries. Set the per-operation read budget before learning. A 132-pair test needs at least 264 reads.
- Both the inherited vector and the frozen model stay intact. Use **decide** for the answer and **explain** for the signed base margin, proposed margin, crossing strength, chosen strength and applied margin. Each call reads once. Neither requires a paired input, task name or verifier. A switch is a sensitivity measurement. It cannot tell you which endpoint is true.
- Calibration includes the old gates, so they cease to count as independent evidence. A successful receipt means the finite constraints were met. An abstention leaves the existing receiver unchanged and reserves the failed repair evidence. No new candidate is eligible on that basis.
- Isolation is terminal for this revision. Undo before more learning, another isolation pass or a text-course handoff. Keep the last independently approved serving revision outside the experiment. Undo restores the previous decision function, which may itself be unapproved. Failed qualification blocks export but does not switch a running session automatically.
- Approval requires zero lost correct answers against **both** frozen and full endpoints, plus a gain in complete pairs over frozen on every consolidated skill. The gate covers the default decision rule with no memory and zero abstention threshold. Revalidate changes in decoding, labels, context, weights or use of memory.
- Save private journals separately. They contain examples. A serving export omits prompts and contains the original vector, scalar or direction, and binding metadata. Protect the digest separately. Restoring a private journal replays the computations and needs the same reader, verifier, budget and numerical environment. It does not restore export authority. An isolated artifact uses a new format so older loaders cannot silently drop its control.

## What is actually learned?

Let x be the unit final representation, b the frozen yes-minus-no token score, and d the inner product of x with the shared NEXUS vector. The controlled margin is **b + α(x)d**. A positive sign selects yes, a negative sign selects no and zero abstains. The score is interpolated before the decision. This operates on a frozen model's binary readout. It does not alter attention, recurrent state, vocabulary logits for arbitrary text or checkpoint weights.

For a fixed panel, when the full correction gains an answer, the crossing t = −b/d is a strict lower bound on α. When it loses an answer, t is a strict upper bound. If both ends are correct the entire segment is correct. If neither end is correct the segment cannot repair it. These statements follow because correctness requires a strictly positive signed affine margin. A frozen tie that becomes correct requires α > 0. An endpoint tie that loses a success requires α < 1.

With both kinds of switches present, a common α exists exactly when **the largest gain threshold is below the smallest loss threshold**. The two extremal rows witness impossibility otherwise. Missing lower or upper constraints use 0 or 1 as search limits. The implementation uses an interior midpoint and rescores every row. No gain means abstention. This is a finite-panel result in real arithmetic. It assumes strict binary scoring, a fixed vector and the specified observations.

When a scalar cannot separate the panel, fit

~~~text
α(x) = clip(0.5 + c + (x − μ)ᵀv, 0, 1)
D    = unit within-pair differences, one row per pair
M    = I + 4 Dᵀ(DDᵀ + 0.1 I)⁻¹ D
cost = (c² + vᵀ M⁻¹ v) / 2
~~~

The fit centers on the calibration mean μ. Require the unclipped strength to be at least 0.8t + 0.2 for a fix and at most 0.8t for a risk. This leaves a fifth of the distance toward the correct endpoint. Clipping preserves those inequalities. The metric discounts movement along observed contrast directions. Compare it with M = I and with partners rotated by one group to test what true pairing adds.

The bounded active-set solver works in the smaller space of disputed answers. Singular systems, numerical failures and exhausted search can abstain even when some solution exists. A separate study script recovers the multipliers from the primal solution and checks feasibility, nonnegativity and stationarity. Inference stores just a bias and, if needed, one more direction. A correct fit alone gives **no safety bound on an unseen prompt**.
