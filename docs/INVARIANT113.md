# Evolve 11.3 · Will a correction survive a rewrite?

A monthly pass is valid through Friday. “Can I use it Friday?” and “Does it still work on the final day?” need the same answer. Change Friday to Saturday and the answer should flip. A system that always replies yes looks perfectly consistent across wordings and still fails the job.

NEXUS lets your application offer several expressions of one fact, choose which facts to verify and learn **one shared adjustment** from the result. At inference it sees one question. It never needs the other phrasings to vote. You supply the groups and the verifier. It does not infer semantic equivalence from arbitrary text.

[Study and limits](INVARIANT113_RESULTS.md) · [Runnable positive control](../examples/invariant113/demo.py) · [Reproduction](../examples/invariant113/README.md)

## Try it in this checkout

~~~bash
python -m pip install origami-local==11.3.0
python examples/invariant113/demo.py
python examples/invariant113/recount.py
~~~

The first example exposes the same measurement through two simulated sensors. Its representation includes a known sign feature by construction. The original correction helps one sensor and hurts the other. The example checks that two verdicts can teach the receiver both choices, that new cases work after export, and that undo restores the private session. The second command displays the aggregate results on actual frozen models.

## Integrate it

Start with a [private NEXUS session](NEXUS11.md). Teach the skill, protect existing skills and [calibrate the previous receiver](ISOLATION111.md) with independent repair pairs. Use a fresh session budget large enough for each phase. For example, the study uses `Budget(reads=2048, discovery_reviews=8)`.

Provide two to four *unlabelled* expressions per incident. Maintain a trusted source of truth. A review may ask a person, consult a checked record or run a deterministic calculation. Each verdict must pass your session's `verify(prompt, answer)` and the opposite must fail on **every** expression. Return a Python boolean. If two phrases refer to different events with the same answer, the check cannot discover your grouping error.

~~~python
def refine(session, groups, confirmed, held_out, destination):
    # session.isolate(...) must have succeeded on separate repair evidence.
    # confirmed looks up a single application outcome or returns None.
    receipt = session.discover_views(
        groups, review=lambda views: confirmed(views[0]), limit=8
    )
    if receipt["decision"] == "abstain":
        return receipt, None

    try:
        audit = session.qualify(held_out)
        if audit["passed"]:
            return audit, session.save(destination, serving=True)
    except Exception:
        session.undo()
        raise
    session.undo()
    return audit, None
~~~

Here is one entry in `groups`. Do not include the opposing case in that tuple.

~~~python
incident = (
    "Pass P5 is valid through Friday. Can it be used on Friday?",
    "The last day of P5 is Friday. Is Friday admission covered?",
)
~~~

Here is one **different** opposing pair in `held_out`. The two lists of views use matching templates. A complete success requires four correct decisions.

~~~python
pair = {
    "role": "test", "skill": "admission", "group": "P8-boundary",
    "cases": [
        {"answer": "yes", "views": [
            "P8 covers Monday inclusive. May I enter that Monday?",
            "Can I get in on Monday with P8 if Monday is the last day?",
        ]},
        {"answer": "no", "views": [
            "P8 covers Monday inclusive. May I enter the following Tuesday?",
            "Can I get in on Tuesday with P8 if yesterday was the last day?",
        ]},
    ],
}
~~~

Use at least four independent pairs per skill. Include every historical skill and the guard. New skills need two to four phrasings per case. Historical controls can use one. At least four pairs overall must have multiple phrasings. Keep the entire pool, including unselected inputs, out of testing. The library rejects repeated normalized strings. Your split must also exclude the same underlying transaction, even if its text changed.

## Interpret a decision

- `receipt["trace"]` gives zero-based indices, verdicts and how many disputed views require the full or frozen side. A refusal uses a review. `protection` reports old losses, movement on old disagreements and whether either endpoint could supply the reviewed answer. Failure or no useful change leaves the receiver alone.
- `audit["across_views"][skill]` counts opposing pairs solved by the prior and candidate, fixes, losses and unreachable pairs. `opposite_actions` counts individual cases where one phrasing needs the frozen side and another needs the learned side. A pair can contain two such cases. `audit["scores"]` also checks each answer separately. A failed export cannot be saved for serving. A private journal contains prompts and labels. Treat it as sensitive.
- `session.explain(prompt)` reports the frozen, proposed and applied yes-minus-no margins, switch point and strength. The 11.2 linear review range is specific to its interpolator. This simultaneous inequality fit has a different response to changed labels.
- A successful session can save a pinned, prompt-free receiver for a compatible model. Use `restore(path, sha256=pin)` on a new compatible session and `decide(prompt)` on individual inputs. No base weights change. Verification covers binary decisions. It cannot certify an unrestricted generation or future retention.

## What changes internally

Let x be the normalized frozen representation, b the frozen yes-minus-no margin, w the existing decision vector and d = x·w. With h = [1,x], the new score is

~~~text
b + d × clip(h·(θ + Δ), 0, 1)
~~~

The prior strength parameters θ are shared across inputs. For a disputed view the answer flips at −b/d. A verified label y ∈ {−1,+1} requires

~~~text
y × sign(d) × (h·(θ + Δ) + b/d) ≥ 0.05
~~~

Only strict disagreements enter the inequalities. The switch lies in (0,1), so clipping preserves the required side. Both endpoints wrong makes a correction impossible for this family. A tie is a failed decision. A reachable failure, including a one-sided tie after fitting, vetoes the update.

Stack earlier switch and tie rows into A. Fit the minimum of ‖Δ‖² + 8‖CΔ‖² subject to AΔ = 0 and all the reviewed inequalities. Rows of C are h times d/√(d² + 0.25), centered within each incident. This charges variation of the **added signed motion before clipping**. It is a soft preference, not a proof of invariance. The implementation projects into the permissible subspace, solves a support-sized system and checks the constrained fit. For a fixed measured prompt, a correct answer at both endpoints stays correct for every admissible strength.

To choose a review, simulate the two possible verdicts using regularized equality fits. Estimate the effect on other disputed decisions with a clipped linear approximation to the sign switch. Average predicted effects within an incident before squaring. Opposite changes cancel. Add a small variance reduction term and repeat after observing each verdict. These are hypothetical displacements, not probabilities of a correct answer. The final constrained fit can differ from the simulation.

The pass is terminal on the current isolation revision. Undo before another attempt and use new evidence. Per call, the tighter limits apply across the configured read and review counts, 256 incidents, 768 strings, 500,000 characters, 4,194,304 feature entries and 32 reviews. Independent qualification expands each opposing pair into two reads per phrasing. Journal replay rechecks the pool and needs the original reader and stable verifier. Keep an external cost ledger for retries and model calls.
