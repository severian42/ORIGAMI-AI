# Evolve 6.6 · Relational Consequence Verification

**Before merging two memories, ask what would turn out differently if you were wrong.** A borrowed bike and a donated bike can both be ridden. One entry in the inventory distinguishes them. Must the recipient give it back?

`ConsequenceVerifier` uses a frozen local decoder to choose what to check. A separate observer reads your inventory, executes a rule or asks an authorized reviewer. One confirmed disagreement can veto a proposed equivalence. All other outcomes leave the question open.

[Measured limits](EVOLVE66_RESULTS.md) · [Run the demo](../examples/consequence66/demo.py) · [Study and recount](../examples/consequence66/README.md)

## First use

From this checkout install `python -m pip install '.[apple]'` for MLX or `python -m pip install '.[hf]'` for PyTorch. Use a supported local dense causal decoder with two distinct single-token labels after a space. Set `labels=("Yes", "No")` if those fit your tokenizer better. See [Evolve](EVOLVE.md) for local model requirements.

~~~python
from origami import Consequence, ConsequenceVerifier

pair = ("Noor donated a bicycle to Ted.", "Noor lent a bicycle to Ted.")
checks = [
    Consequence("use", "Ted can use the bike.", "Ted cannot use the bike."),
    Consequence("keep", "Ted owns the bike.", "Ted must return the bike."),
]

# Replace this tiny example with an independent inventory lookup.
inventory = {pair[0]: {"use": True, "keep": True},
             pair[1]: {"use": True, "keep": False}}

def observe(left, right, question):
    return tuple(inventory.get(x, {}).get(question.key) for x in (left, right))

with ConsequenceVerifier("/path/to/model", backend="mlx") as reader:
    result = reader.verify(*pair, checks, observe, budget=2)
    print(result["status"], result["witness"], result["spent"])
    # distinguished keep (one or two credits, depending on the ranking)
    if result["witness"] is not None:
        print(result["steps"][-1]["observed"])
    assert reader.replay(result, observe)
~~~

A supervised [6.5 reader](EVOLVE65.md) can propose a link first. Align the participant roles to the link being tested. For a proposed reversal, swap the roles in the comparison or use a consequence that ignores participant order. Keep both records separate when `distinguished`. On `unresolved`, keep the old decision pending independent review. These methods never update a model, merge memory or promote a skill.

## What the observer promises

- A key uniquely identifies a question. Both statements face the same test. Choose meaningful alternatives and make the missing-data convention explicit. A missing field in an open record generally means unknown.
- Return two Python booleans in statement order. True picks the first effect, false picks the second. Use `None` on either side for missing evidence. Unknowns spend credit. They cannot certify a difference. Exceptions stop the run. Keep an external accounting log for charged lookups that raise.
- Supply 1–12 distinct probes. Each may include a short shared `context` and integer `cost` from 1 to 100. Inputs are printable single lines. The reader rejects sequences longer than 256 tokens or the model's context. Budget is 0–1200 observation credits. An entire pair costs one question's credits. No test repeats. Lower key wins an exact tie.
- `preview` returns the first affordable proposal, competing scores and an optional relative forecast `if_different`. This forecast assumes the outcomes differ. It does not establish that premise. `measure` returns the full panel without any checks. Each call, including `verify` and `replay`, runs the decoder anew on every supplied question, even at zero review budget.
- The receipt includes raw scores, text, a model profile, calibration digest, decisions and actual observations. Keep it private. JSON round trips work. Replay remeasures exactly before rechecking the observer. It needs the same model, backend, calibration and numerical behavior, and spends the review cost again. Use trusted records and read-only observers. A digest checks consistency. It cannot authenticate a source or make a bad observer reliable.

## How the receiver works

Each premise gets six sequences per question. Two answer prompts use opposite option orders. Two forward prompts score each outcome after the premise. Two inverse prompts score the premise after each outcome. Teacher forcing scores a token only from its preceding prefix. The decoder runs with trainable Evolve blocks disabled. There are no gradients or generated programs.

The profile contains four signed coordinates.

1. Half the difference between the two A-minus-B logit margins, which cancels a constant label preference.
2. The difference in **mean** outcome token log likelihood after the premise.
3. The difference in **summed** premise log likelihood after the two outcomes. The target tokens are identical for both readings.
4. Difference in word-set Jaccard similarity to the premise.

Optional `reader.calibrate([(premise, probe, first_is_correct), ...])` fits five small logistic readouts on 8–1024 distinct trusted triples. One sees all four coordinates. Four see one each. RMS normalization, no intercept, ridge penalty 4. Fit on separate examples and keep the session open. A successful new fit replaces the old readout. The fallback coefficients are hand set. Scores from either route can be miscalibrated after a domain shift.

For each question, let d be the difference between the two statements' logits for one readout. The adaptive score is the weighted mean of tanh(|d|/4) divided by credit cost. Initial weights in the order joint, label, forward, inverse, overlap are 0.40, 0.15, 0.15, 0.25, 0.05. After an inconclusive check, each known outcome multiplies the corresponding readout weight by the probability assigned to the observation, followed by normalization. This is a local mixture heuristic. Readouts and observations can be correlated. Weights reset for each comparison.

Try `policy="independent"` with calibration. It ranks by p(1−q)+q(1−p) per credit using the joint readout's two scores. This simpler strategy performed well in the controlled study. It assumes independent outcomes for ranking and can spend checks on uncertainty. Other useful policies are `static` (no feedback), `pooled` (absolute probability gap), `contrast` (absolute logit gap), `forward`, `inverse`, `surface` and `order`. They use the same panel. The non-mixture comparison policies use the joint readout for their paired forecasts so that the ranking comparison holds prediction fixed.

## Construct a new test input

Suppose two services decide if a product is eligible. The service descriptions mention an increase in quality requirements but omit the threshold. Supply the candidate dimensions. The reader ranks them once. For each dimension it constructs midpoint inputs using the previous pass/fail responses. The observer receives a fourth argument, the integer point.

~~~python
rating = Consequence("rating", "The minimum rating rose.",
                     "The minimum rating stayed the same.")

def services(left, right, axis, point):
    # Stand-ins for two read-only service calls
    return point >= 17, point >= 18

with ConsequenceVerifier("/path/to/model", backend="hf") as reader:
    result = reader.discover("Standard terms apply.", "Buyers must be happier.",
                             [rating], services, low=0, high=31, budget=5)
    print(result["witness"])  # ['rating', 17]
~~~

Use ordered integer axes, unit costs, with other inputs fixed. Both services must fail at the low endpoint and pass at the high endpoint, and each must be monotone. You provide these assumptions. They are not inferred. When both pass, move the high endpoint down. When both fail, move the low endpoint up. An unknown abandons that axis. For distinct integer thresholds on an inspected axis, at most ceil(log2(high − low)) paired midpoint checks suffice given complete, consistent observations. Equal responses keep both thresholds inside the same shrinking interval. An interval of width one can contain only one threshold. A missed axis or nonmonotone exception can escape. The result stays unresolved without an actual disagreement.

[SQLite example](../examples/consequence66/sqlite_probe.py) · [Escalation and cost limits](EVOLVE66_RESULTS.md)

## Save an audited rule for the next change

For a service you check repeatedly, learn the **last failing and first passing values** once per axis. An integer cutoff has a useful property. If its old value is t, a stricter threshold disagrees at t. A looser one disagrees at t−1. Two concrete inputs cover both directions, regardless of how far the cutoff moved. This result assumes deterministic monotone responses with all other fields held fixed. An isolated exception away from that pair can escape.

~~~python
# Reuse rating and services above. Capture uses the old service alone.
prior = ConsequenceVerifier.capture_boundaries(
    "Standard terms apply.", [rating],
    lambda rule, axis, point: point >= 17, budget=6,
)

with ConsequenceVerifier("/path/to/model", backend="hf") as reader:
    check = reader.discover("Standard terms apply.", "Buyers must be happier.",
                            [rating], services, boundaries=prior, budget=2)
    print(prior["spent"], check["spent"], check["witness"])
~~~

Capture requires 1–12 distinct unit-cost axes and a boolean reader. Reserve ceil(log2(high − low)) + 1 credits per axis. This covers bisection and checking an unobserved edge if the boundary touches an endpoint. Missing observations or lack of a confirmed adjacent pair abort capture. Keep the returned snapshot private and bind the reference text to a specific service version. Use identical axes, order, reference and range on reuse. Discovery reconstructs the snapshot from its history before spending new credits. It queries both current services and refuses a stale baseline at a tested point. Unknowns can leave an axis unresolved. Replay rechecks the live pairs and reconstructs setup from the snapshot, without repeating the old service's full search.

[Measured setup and reuse costs](EVOLVE66_RESULTS.md#what-if-we-already-audited-the-old-service)
