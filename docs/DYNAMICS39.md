# Evolve 3.9 · Compositional Relational Dynamics

Imagine a simulator with three buttons called `zir`, `pel` and `vak`. You can reset it, press a sequence and read one light at the end. You cannot inspect intermediate state. Can you predict the light for a sequence you have never tried?

```text
pel → zir     light on              zir → pel     light off
```

`discover_dynamics` selects short experiments, infers a small reversible program and checks it against two independent panels you supply. Its NumPy interpreter runs without a language model. The optional language layer reads **already separated steps** from a frozen model. The distinction matters when a known operation is expressed in unfamiliar words.

[Try it](../examples/dynamics39/README.md) · [Study and limitations](DYNAMICS39_RESULTS.md) · [Implementation](../src/origami/evolve/dynamics.py)

## Can I use it?

Good fit: testing a deterministic simulator, learning a toy control protocol, checking a sequence puzzle or diagnosing whether a small reversible model explains observed behavior. Each experiment starts at the same state and returns the same binary property. Use an isolated simulator for active queries. A callback may be called many times on arbitrary short sequences.

The search assumes **two or three discrete commands**, two integer state coordinates starting at zero, a signed permutation of the axes plus a shift of −1, 0 or 1 on each axis, and a final check that the first coordinate is positive. It tries both multiplication orders. It cannot infer arbitrary programs, undo overwrites, fit stochastic dynamics, segment free text or update an LLM's weights. Even a consistent fit can be wrong outside this family.

## First run

From a 3.9 source checkout, run `python -m pip install .` in a fresh environment and then `python examples/dynamics39/local.py`. This example includes a small simulator. The following is the public API for your own checker.

```python
from origami.evolve import discover_dynamics

receiver = discover_dynamics(
    ["zir", "pel", "vak"],
    query=check,                # check(tuple_of_commands) -> 0 or 1
    verification=unseen_cases,
    protected=regressions,
    budget=32,
)
print(receiver.explain())
if receiver.accepted:
    print(receiver.report["program"])
    print(receiver.predict(["pel", "zir"], trace=True))
    print(receiver.distinctions())
```

- Each panel is a list of `{"steps": ["pel", ...], "y": 1}` records. Use 8–4,096 distinct sequences per panel with both outcomes. Keep panels disjoint and independent. A repeated sequence is rejected. The tool cannot check whether two different examples share a hidden source.
- Active mode selects distinct nonempty sequences up to length five and spends at most `budget` checks (1–128, default 32). Use longer sequences on both audit panels. The budget covers discovery queries only. **Count the labels for verification and protection separately.**
- For offline data use `observations=rows` in place of `query`. Supply 1–4,096 unique labeled sequences up to length 16. Each sequence restarts at the origin. The audit panels can have shorter sequences in this mode.
- The program must be identifiable and get **every** verification and protected outcome right. Otherwise `accepted` is false, `report["program"]` is `None`, and prediction abstains. Use an existing trusted solution or ask for new evidence. Ambiguity, inconsistent observations and failed panels have separate explanations.
- Prediction accepts a list or tuple of up to 256 known symbols. Unknown canonical symbols raise `ValueError`. A valid empty sequence starts and ends at the origin. `trace=True` shows states in **evaluation order**, reversed for a reverse program. The coordinate is an internal value, without a physical calibration. Two compatible programs may use different axes.
- `report` includes the numerical symbol indices of each teaching sequence, responses, survivors and time. Treat it as private. `verify()` detects record changes. It does not certify an external oracle. No trained weights are exported.

## Why the calculation works

Each action has the homogeneous form

```text
         [ R  t ]                     [ x ]
    T =  [ 0  1 ]                h =  [ y ]
                                      [ 1 ]
```

There are eight signed permutations `R` and nine shifts `t`. Three commands and two directions give `2 × 72³ = 746,496` candidate programs. The code has no built-in correspondence between button names and matrices. It evaluates the endpoint test and discards every incompatible program.

In active mode each round samples up to 384 remaining candidates and up to 64 possible questions. The chosen question splits the sampled answers as close to evenly as possible. This is a version of query by committee. The heuristic picks the question. **Every surviving program** is checked against the true reply. If no question changes the evidence, the budget still applies.

### How can two programs be equivalent?

Each program's first coordinate is a scalar matrix product of dimension three. A reversed product is expressible in forward order by transposing all matrices and exchanging the initial and final vectors. Their difference is therefore a single linear representation of dimension at most six using block diagonal matrices. This argument concerns coordinates, before thresholding.

Start with the span of its initial vector and extend by multiplying by every symbol. If a span ever stops growing it is invariant. Otherwise it gains at least one dimension per step and reaches its full dimension by length five. Thus if the difference vanishes for **all** words of lengths zero through five, the final linear functional annihilates the entire reachable span. The coordinate agrees for every finite word.

This is why the library can keep one of several compatible programs. The implementation uses integer arithmetic for this test. A sample can refute agreement, but acceptance requires checking the entire surviving set. The proof is a mathematical argument about this representation class. It does not establish membership of the real system. Two programs agreeing only in sign may still be rejected by the stronger coordinate check.

## Give the buttons names

There are two separate interfaces.

### If a simulator can try an unfamiliar phrase

```python
from origami.evolve import resolve_commands

aliases = resolve_commands(
    receiver, ["clockwise", "a step"], probe=probe, budget=64
)
print(aliases.report["checks"])
print(aliases.predict(["clockwise", "a step"]))
```

The checker `probe(prefix, phrase, suffix)` must execute the phrase between two tuples of canonical commands and return an endpoint bit. The resolver asks which of 72 possible transformations the phrase implements. It asks again with different contexts. Both tests must uniquely identify the same existing action. It assumes the phrase has a fixed effect in the recovered program's coordinate system. This is stronger than assuming a similar-sounding name.

The budget is shared across up to 256 phrases, with a maximum of 32 probes per distinct phrase. The returned table reuses verified mappings. Unlisted, ambiguous, over-budget or unconfirmed expressions yield `answer=None`. These extra checks convey information. Keep their cost separate from inference without access to a checker.

### If only the training panels have a checker

```python
from origami.evolve import Evolve

with Evolve(model_path, backend="mlx", max_weight_gb=8) as model:
    reader = model.bind_dynamics(
        receiver, train=phrases, development=dev,
        verification=verify, protected=protect, probe=probe
    )
    print(reader.report["decision"])
    print(reader.predict(["yaw to starboard", "walk one tile"]))
```

For PyTorch use `backend="hf", device="cpu"`. Supply four disjoint lists of 6–256 new expressions each. Every panel must cover the alphabet. Avoid duplicates after tokenization. The mechanism assumes each phrase corresponds to a known operation. It infers the training identities using the shortest **number** of distinguishing tests found among contexts of up to four other steps. Different out-of-family actions could give the same replies.

The reader compares frozen final-token, average and joint vectors with two targets. One target is the command identity. The other is its pattern of terminal effects over many prefix/suffix contexts. Development accuracy chooses the receiver. Use at least 80% verification accuracy and preserve every protected phrase or the reader refuses new expressions. Exact command names still work. Prediction makes no checker calls. Each call reads distinct new expressions once and composes their mapped operations. The model stays frozen and the reader expires with the session.

See [the complete dual-backend example](../examples/dynamics39/local.py). Both tested language readers rejected their proposed mappings on the full experiment. A simulator can help when available. Otherwise honor abstentions.
